#!/usr/bin/env python
import argparse
import json
import re
from pathlib import Path

import torch
from transformers import (
    AutoProcessor,
    AyaVisionForConditionalGeneration,
    BitsAndBytesConfig,
)

VALID = {"1", "0", "U"}


def read_jsonl(path):
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def normalize_value(value):
    value = str(value).strip().upper()

    if value in {"TRUE", "CORRECT", "YES"}:
        return "1"
    if value in {"FALSE", "INCORRECT", "NO"}:
        return "0"
    if value in {"UNCERTAIN", "UNKNOWN"}:
        return "U"
    return value


def parse_answer(text, expected_labels):
    text = text.strip()

    candidates = [text]
    matches = re.findall(r"\{[^{}]*\}", text, flags=re.DOTALL)
    candidates = matches + candidates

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

            value = normalize_value(obj[label])
            if value not in VALID:
                valid = False
                break

            normalized[label] = value

        if valid and set(normalized) == set(expected_labels):
            return normalized

    return None


def build_prompt(row, retry=False):
    expected_labels = row["expected_labels"]

    candidate_text = "\n".join(
        f"{item['label']}: {item['translation']}"
        for item in row["candidates"]
    )

    label_text = ", ".join(expected_labels)
    key_example = ", ".join(
        f'"{label}":"1|0|U"'
        for label in expected_labels
    )

    retry_instruction = ""
    if retry:
        retry_instruction = (
            "\nYour previous response could not be parsed. "
            "Return exactly one JSON object, without Markdown or explanation."
        )

    return f"""You are evaluating lexical-sense correctness in machine translation.

The English source contains one specified ambiguous verb. Its gold sense comes from the official VerSe/OntoNotes annotation. For every candidate translation, determine whether it expresses that gold verb sense in this sentence.

Rules:
- 1: the translation clearly expresses the specified gold verb sense, including a valid synonym or paraphrase.
- 0: it expresses a different verb sense, mistranslates the relevant action, or omits that action.
- U: use only when the relevant verb sense is genuinely impossible to determine.
- Judge only the specified verb sense, not general fluency or stylistic quality.
- The human reference provides semantic guidance and is not an exact-string requirement.
- Judge every displayed candidate independently.
- Candidates have already been deduplicated: each distinct translation appears exactly once.
- Do not infer any relationship between candidate labels and translation systems.
- Return JSON only, with exactly these keys: {label_text}.

Source language: English
Target language: {row['target_language']}
English source: {row['source']}
Ambiguous verb: {row['ambiguous_verb']}
Gold sense number: {row['gold_sense_num']}
Gold sense definition: {row['gold_sense_definition']}

Gold sense examples:
{row['gold_sense_examples']}

Human reference translation:
{row['human_reference_translation']}

Candidate translations:
{candidate_text}

Required JSON schema:
{{{key_example}}}

Replace each 1|0|U placeholder with exactly one label: "1", "0", or "U".
Do not include an explanation.
{retry_instruction}"""


@torch.inference_mode()
def generate(model, processor, prompt, max_new_tokens):
    messages = [{
        "role": "user",
        "content": [{"type": "text", "text": prompt}],
    }]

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
    return processor.batch_decode(
        new_tokens,
        skip_special_tokens=True,
    )[0].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument(
        "--model-path",
        default="/path/to/models/Aya-Vision-8B",
    )
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    args = ap.parse_args()

    rows = read_jsonl(args.input)
    if args.limit > 0:
        rows = rows[:args.limit]

    for row in rows:
        expected = row.get("expected_labels")
        actual = [item["label"] for item in row["candidates"]]
        assert expected == actual, row["judge_id"]
        assert 1 <= len(expected) <= 6, row["judge_id"]

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    completed = {}
    if output_path.exists():
        for row in read_jsonl(output_path):
            completed[row["judge_id"]] = row

    print(f"[INPUT] {len(rows)}", flush=True)
    print(f"[RESUME] {len(completed)}", flush=True)
    print(f"[MODEL] {args.model_path}", flush=True)
    print(f"[OUTPUT] {output_path}", flush=True)

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    processor = AutoProcessor.from_pretrained(
        args.model_path,
        local_files_only=True,
    )

    model = AyaVisionForConditionalGeneration.from_pretrained(
        args.model_path,
        quantization_config=quantization,
        device_map="auto",
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    model.eval()

    for position, row in enumerate(rows, start=1):
        judge_id = row["judge_id"]
        expected_labels = row["expected_labels"]

        if judge_id in completed:
            print(
                f"[SKIP {position}/{len(rows)}] {judge_id}",
                flush=True,
            )
            continue

        prompt = build_prompt(row, retry=False)
        raw = generate(
            model,
            processor,
            prompt,
            args.max_new_tokens,
        )
        labels = parse_answer(raw, expected_labels)
        retried = False

        if labels is None:
            retried = True
            retry_prompt = build_prompt(row, retry=True)
            raw_retry = generate(
                model,
                processor,
                retry_prompt,
                args.max_new_tokens,
            )
            labels = parse_answer(raw_retry, expected_labels)
            raw = raw + "\n[RETRY]\n" + raw_retry

        if labels is None:
            labels = {label: "U" for label in expected_labels}
            status = "invalid_fallback_uncertain"
        else:
            status = "ok"

        output = {
            "judge_id": judge_id,
            "index": row["index"],
            "language": row["language"],
            "expected_labels": expected_labels,
            "labels": labels,
            "status": status,
            "retried": retried,
            "raw_judge_output": raw,
        }

        with output_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(output, ensure_ascii=False) + "\n")

        counts = {
            value: list(labels.values()).count(value)
            for value in ["1", "0", "U"]
        }

        print(
            f"[{position}/{len(rows)}] {judge_id} "
            f"unique={len(expected_labels)} "
            f"status={status} labels={counts}",
            flush=True,
        )

    print("[DONE] Aya deduplicated sense judging completed.", flush=True)


if __name__ == "__main__":
    main()
