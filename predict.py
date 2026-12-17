"""Generate reproducible JSON tool calls from base Qwen or a PEFT adapter."""

import argparse
import json
import re
from pathlib import Path

MODEL_ID = "Qwen/Qwen3.5-0.8B"
SYSTEM_PROMPT = (
    "Select the tools needed to fulfill the user request. Use only the provided tools "
    "and keep argument types consistent with their descriptions. Return only a JSON array. "
    'Each item must be an object with "name" and "arguments", where "arguments" is a JSON object. '
    "Return [] if the request cannot be fulfilled with the available tools."
)
JSON_FENCE = re.compile(r"\x60{3}(?:json)?\s*(.*?)\s*\x60{3}", re.IGNORECASE | re.DOTALL)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".part")
    with pending.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    pending.replace(path)


def messages_for(row):
    query = row["query"]
    tools = json.dumps(row["tools"], ensure_ascii=False)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Request: {query}\nAvailable tools: {tools}"},
    ]


def load_tokenizer():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def parse_calls(text):
    text = text.strip()
    fence = JSON_FENCE.fullmatch(text)
    if fence:
        text = fence.group(1)
    try:
        calls = json.loads(text)
    except (json.JSONDecodeError, RecursionError):
        return None
    if not isinstance(calls, list):
        return None
    for call in calls:
        if not (
            isinstance(call, dict)
            and set(call) == {"name", "arguments"}
            and isinstance(call["name"], str)
            and isinstance(call["arguments"], dict)
        ):
            return None
    return calls


def predict(rows, adapter, batch_size, max_new_tokens):
    import torch
    from tqdm.auto import tqdm
    from transformers import AutoModelForCausalLM

    tokenizer = load_tokenizer()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device)
    if adapter != "none":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload(safe_merge=True)
    model.eval()

    prompts = [
        tokenizer.apply_chat_template(
            messages_for(row), tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        for row in rows
    ]
    ordered_indices = sorted(range(len(rows)), key=lambda index: len(prompts[index]))
    raw_responses = [""] * len(rows)
    for start in tqdm(range(0, len(rows), batch_size), desc="Generating"):
        indices = ordered_indices[start : start + batch_size]
        inputs = tokenizer(
            [prompts[index] for index in indices],
            add_special_tokens=False,
            padding=True,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            tokens = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        replies = tokenizer.batch_decode(tokens[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)
        for index, reply in zip(indices, replies, strict=True):
            raw_responses[index] = reply
    return raw_responses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, help="Adapter directory or Hub ID, or none.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--raw-output")
    parser.add_argument("--batch-size", default=12, type=int)
    parser.add_argument("--max-new-tokens", default=256, type=int)
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_new_tokens < 1:
        parser.error("--batch-size and --max-new-tokens must be positive.")

    rows = read_jsonl(args.input)
    replies = predict(rows, args.adapter, args.batch_size, args.max_new_tokens)
    write_jsonl(
        args.output,
        ({"id": row["id"], "calls": parse_calls(reply)} for row, reply in zip(rows, replies, strict=True)),
    )
    if args.raw_output:
        write_jsonl(
            args.raw_output,
            ({"id": row["id"], "text": reply} for row, reply in zip(rows, replies, strict=True)),
        )


if __name__ == "__main__":
    main()
