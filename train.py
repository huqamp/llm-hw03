"""Train a Qwen3.5 tool-calling LoRA or QLoRA adapter on the course train split."""

import argparse
import json
import math
import random
import time
from pathlib import Path

from predict import MODEL_ID, load_tokenizer, messages_for, read_jsonl

ATTENTION_LAYERS = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
]


def no_tool_example(row):
    if len(row["answers"]) != 1:
        return None
    target = row["answers"][0]["name"]
    tools = [tool for tool in row["tools"] if tool["name"] != target]
    if not tools or len(tools) == len(row["tools"]):
        return None
    return {**row, "id": f"{row['id']}_no_tool", "tools": tools, "answers": []}


def encode_example(row, tokenizer):
    prompt_ids = tokenizer.apply_chat_template(
        messages_for(row), tokenize=True, add_generation_prompt=True, enable_thinking=False,
        return_dict=False,
    )
    answer = json.dumps(row["answers"], ensure_ascii=False)
    answer_ids = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
    return prompt_ids + answer_ids, len(answer_ids)


def training_examples(rows, tokenizer, num_examples, max_length, seed):
    generator = random.Random(seed)
    shuffled = rows.copy()
    generator.shuffle(shuffled)
    positive = []
    negative = []
    for row in shuffled:
        encoded = encode_example(row, tokenizer)
        if len(encoded[0]) > max_length:
            continue
        positive.append(encoded)
        missing = no_tool_example(row)
        if missing:
            negative.append(encode_example(missing, tokenizer))
        if len(positive) == num_examples:
            break
    if len(positive) != num_examples:
        raise ValueError(f"Could only fit {len(positive)} examples within --max-length.")
    num_negatives = round(num_examples / 4)
    if len(negative) < num_negatives:
        raise ValueError(f"Only {len(negative)} usable no-tool examples for {num_negatives} requested.")
    examples = positive + generator.sample(negative, num_negatives)
    generator.shuffle(examples)
    return examples, num_negatives


def train(args):
    import torch
    import torch.nn.functional as functional
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig, get_cosine_schedule_with_warmup

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required. Colab T4 is the course reference.")
    torch.manual_seed(args.seed)
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} already contains results. Choose a new output directory.")
    output.mkdir(parents=True, exist_ok=True)

    tokenizer = load_tokenizer()
    examples, num_negatives = training_examples(
        read_jsonl(args.train), tokenizer, args.train_examples, args.max_length, args.seed
    )
    if args.method == "qlora":
        quantization = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, quantization_config=quantization, device_map={"": 0}, dtype=torch.float16,
        )
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    else:
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to("cuda")

    model = get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM", r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
            target_modules="all-linear" if args.targets == "all" else ATTENTION_LAYERS,
        ),
    )
    model.train()
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    trainable_params = sum(parameter.numel() for parameter in parameters)
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate)
    total_steps = math.ceil(len(examples) / args.accumulate)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, total_steps // 20), total_steps)
    scaler = torch.amp.GradScaler("cuda")
    print(
        f"{torch.cuda.get_device_name(0)} | {args.method} r={args.rank} | "
        f"{trainable_params:,} parameters | {len(examples)} examples ({num_negatives} no-tool) | "
        f"{total_steps} steps",
        flush=True,
    )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    running_loss = 0.0
    for step, start in enumerate(range(0, len(examples), args.accumulate), 1):
        batch = examples[start : start + args.accumulate]
        optimizer.zero_grad(set_to_none=True)
        for ids, answer_length in batch:
            input_ids = torch.tensor([ids], device="cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                # Keep the preceding prompt position and the answer positions.
                logits = model(
                    input_ids=input_ids, use_cache=False, logits_to_keep=answer_length + 1,
                ).logits
                loss = functional.cross_entropy(
                    logits[0, :-1], input_ids[0, -answer_length:],
                )
            running_loss += loss.detach().item() / len(batch)
            scaler.scale(loss / len(batch)).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        if torch.isfinite(norm):
            scheduler.step()
        if step == 1 or step % 10 == 0 or step == total_steps:
            average = running_loss / step
            if not math.isfinite(average):
                raise RuntimeError(f"Nonfinite training loss at step {step}.")
            print(f"step {step}/{total_steps} | mean loss {average:.4f}", flush=True)

    torch.cuda.synchronize()
    stats = {
        **vars(args),
        "trainable_params": trainable_params,
        "train_minutes": (time.perf_counter() - started) / 60,
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9,
        "train_rows": len(examples),
        "no_tool_rows": num_negatives,
        "mean_loss": running_loss / total_steps,
        "gpu": torch.cuda.get_device_name(0),
    }
    model.save_pretrained(output / "adapter", safe_serialization=True)
    (output / "train_metrics.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="data/train.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--method", choices=["lora", "qlora"], default="lora")
    parser.add_argument("--targets", choices=["all", "attention"], default="all")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--train-examples", type=int, default=640, help="Original examples before augmentation.")
    parser.add_argument("--max-length", type=int, default=1536)
    parser.add_argument("--accumulate", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.rank, args.train_examples, args.max_length, args.accumulate, args.learning_rate) <= 0:
        parser.error("Rank, lengths, example count, accumulation and learning rate must be positive.")
    train(args)


if __name__ == "__main__":
    main()
