#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import torch
from transformers import AutoProcessor, AyaVisionForConditionalGeneration, BitsAndBytesConfig

VALID = {"P", "Q", "B", "N", "U"}

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Invalid JSON at {path}:{line_no}") from exc
    return rows

def parse_answer(text: str, expected_labels: list[str]) -> dict[str, str] | None:
    candidates = [text.strip()]
    candidates = [match.group(0) for match in re.finditer(r"\{[\s\S]*?\}", text)] + candidates
    aliases = {
        "1": "P", "2": "Q", "BOTH": "B", "NEITHER": "N",
        "NONE": "N", "UNCERTAIN": "U", "UNKNOWN": "U",
    }
    for candidate in candidates:
        try:
            obj = json.loads(candidate)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        normalized = {}
        valid = True
        for label in expected_labels:
            if label not in obj:
                valid = False
                break
            value = aliases.get(str(obj[label]).strip().upper(), str(obj[label]).strip().upper())
            if value not in VALID:
                valid = False
                break
            normalized[label] = value
        if valid:
            return normalized
    return None

def build_prompt(row: dict[str, Any], retry: bool = False) -> str:
    meanings = {
        str(item["label"]): str(item["reference_translation"])
        for item in row["meaning_references"]
    }
    candidate_text = "\n".join(
        f"{item['label']}: {item['translation']}"
        for item in row["candidates"]
    )
    expected = [str(item) for item in row["expected_labels"]]
    example = {label: ("P" if i % 2 == 0 else "Q") for i, label in enumerate(expected)}
    retry_text = ""
    if retry:
        retry_text = "\nYour previous answer was invalid. Return exactly one JSON object and nothing else."

    return f"""You are evaluating semantic sense realization in machine translation.

The English source is intentionally ambiguous or pun-based. Two official target-language references express two different intended meanings. Determine which meaning each generated translation expresses.

Labels:
- P: clearly expresses Meaning P.
- Q: clearly expresses Meaning Q.
- B: clearly expresses both meanings.
- N: expresses neither meaning, mistranslates the crucial distinction, or omits it.
- U: genuinely impossible to determine.

Rules:
- Judge semantic meaning, not exact wording, spelling, fluency, or grammar.
- Accept valid synonyms and paraphrases.
- Use the English source only as context.
- Do not infer an intended image or gold answer; no image is provided.
- Judge every candidate independently.
- Return JSON only, with exactly the listed candidate labels.

Source language: English
Target language: {row['target_language']}
English source: {row['source']}

Meaning P reference translation:
{meanings['P']}

Meaning Q reference translation:
{meanings['Q']}

Generated candidate translations:
{candidate_text}

Required JSON keys:
{json.dumps(expected, ensure_ascii=False)}

Format example only:
{json.dumps(example, ensure_ascii=False)}
Determine the actual values yourself.
{retry_text}"""

@torch.inference_mode()
def generate(model: Any, processor: Any, prompt: str, max_new_tokens: int) -> str:
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = {
        key: value.to(model.device) if torch.is_tensor(value) else value
        for key, value in inputs.items()
    }
    input_length = inputs["input_ids"].shape[1]
    generated = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        num_beams=1,
        use_cache=True,
    )
    new_tokens = generated[:, input_length:]
    return processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-path", default="/path/to/models/Aya-Vision-8B")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()

    if args.num_shards <= 0 or not 0 <= args.shard_id < args.num_shards:
        raise ValueError("Invalid shard configuration")

    all_rows = read_jsonl(Path(args.input))
    rows = [
        row for index, row in enumerate(all_rows)
        if index % args.num_shards == args.shard_id
    ]
    if args.limit > 0:
        rows = rows[:args.limit]

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    completed = {}
    if output_path.exists():
        for row in read_jsonl(output_path):
            completed[str(row["judge_id"])] = row

    print(f"[ALL INPUT] {len(all_rows)}")
    print(f"[SHARD] {args.shard_id}/{args.num_shards}")
    print(f"[SHARD INPUT] {len(rows)}")
    print(f"[RESUME] {len(completed)}")
    print(f"[MODEL] {args.model_path}")
    print(f"[OUTPUT] {output_path}")

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True)
    model = AyaVisionForConditionalGeneration.from_pretrained(
        args.model_path,
        quantization_config=quantization,
        device_map="auto",
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    model.eval()

    for local_index, row in enumerate(rows, 1):
        judge_id = str(row["judge_id"])
        if judge_id in completed:
            print(f"[SKIP {local_index}/{len(rows)}] {judge_id}")
            continue

        expected = [str(item) for item in row["expected_labels"]]
        raw = generate(model, processor, build_prompt(row), args.max_new_tokens)
        labels = parse_answer(raw, expected)
        retried = False

        if labels is None:
            retried = True
            raw_retry = generate(model, processor, build_prompt(row, retry=True), args.max_new_tokens)
            labels = parse_answer(raw_retry, expected)
            raw = raw + "\n[RETRY]\n" + raw_retry

        if labels is None:
            labels = {label: "U" for label in expected}
            status = "invalid_fallback_uncertain"
        else:
            status = "ok"

        output = {
            "judge_id": judge_id,
            "index": int(row["index"]),
            "language": str(row["language"]),
            "expected_labels": expected,
            "labels": labels,
            "status": status,
            "retried": retried,
            "raw_judge_output": raw,
        }
        with output_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(output, ensure_ascii=False) + "\n")
            handle.flush()

        counts = {value: list(labels.values()).count(value) for value in ["P", "Q", "B", "N", "U"]}
        print(f"[{local_index}/{len(rows)}] {judge_id} status={status} labels={counts}")

    print("[DONE] Aya UNPIE semantic judging completed.")

if __name__ == "__main__":
    main()
