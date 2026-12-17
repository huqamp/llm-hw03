"""Run comparable LoRA experiments and generate predictions with the best dev adapter."""

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from predict import read_jsonl
from score import score

VARIANTS = (("lora_r8", "lora", 8), ("lora_r16", "lora", 16), ("qlora_r16", "qlora", 16))
COLUMNS = ("name", "trainable_params", "train_minutes", "peak_memory_gb", "dev_accuracy")
HERE = Path(__file__).resolve().parent


def run(script, *arguments):
    subprocess.run([sys.executable, str(HERE / script), *map(str, arguments)], check=True)


def evaluate(data, results, train_examples):
    dev = read_jsonl(data / "dev.jsonl")
    records = []
    for name, method, rank in VARIANTS:
        directory = results / name
        metrics_path = directory / "train_metrics.json"
        if not metrics_path.exists():
            print(f"Training {name}", flush=True)
            with tempfile.TemporaryDirectory(prefix=f"{name}-", dir=results) as pending:
                training = Path(pending) / "run"
                run(
                    "train.py", "--train", data / "train.jsonl", "--output", training,
                    "--method", method, "--rank", rank, "--train-examples", train_examples,
                )
                training.replace(directory)
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics["train_examples"] != train_examples:
            raise ValueError(f"Results in {directory} use a different training subset.")
        predictions = directory / "dev_answers.jsonl"
        if not predictions.exists():
            print(f"Evaluating {name} on dev", flush=True)
            run(
                "predict.py", "--adapter", directory / "adapter", "--input", data / "dev.jsonl",
                "--output", predictions, "--raw-output", directory / "dev_raw.jsonl",
            )
        evaluation = score(read_jsonl(predictions), dev)
        if evaluation["missing"] or evaluation["duplicates"] or evaluation["extra_ids"]:
            raise ValueError(f"Incomplete or invalid prediction IDs in {predictions}.")
        print(
            f"{name}: dev exact match {evaluation['accuracy']:.4f}, "
            f"valid JSON {evaluation['valid_share']:.4f}",
            flush=True,
        )
        records.append({
            "name": name,
            "trainable_params": metrics["trainable_params"],
            "train_minutes": round(metrics["train_minutes"], 3),
            "peak_memory_gb": round(metrics["peak_memory_gb"], 3),
            "dev_accuracy": round(evaluation["accuracy"], 6),
        })
        with (results / "experiments.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(records)
    return max(records, key=lambda record: record["dev_accuracy"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--train-examples", default=640, type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    best = evaluate(args.data, args.output, args.train_examples)
    winner = args.output / best["name"]
    (args.output / "best_variant.txt").write_text(best["name"] + "\n", encoding="utf-8")
    run(
        "score.py", "--pred", winner / "dev_answers.jsonl", "--ref", args.data / "dev.jsonl",
        "--errors", args.output / "dev_errors.jsonl",
    )
    for filename, adapter in (("test_answers_base.jsonl", "none"), ("test_answers.jsonl", winner / "adapter")):
        destination = args.output / filename
        if not destination.exists():
            run("predict.py", "--adapter", adapter, "--input", args.data / "test_inputs.jsonl", "--output", destination)
    print(f"Finished. Best variant: {best['name']}", flush=True)


if __name__ == "__main__":
    main()
