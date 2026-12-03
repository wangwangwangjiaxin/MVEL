#!/usr/bin/env python3
"""
Add explicit adaptive-Pco strength fields to teacher-audited prior-conflict rows.

The source rows already contain:
    teacher_prior_margin = NLL(text-prior candidate) - NLL(visual candidate)

This script deterministically annotates:
    teacher_prior_strength_raw    = teacher_prior_margin
    teacher_prior_strength_capped = min(teacher_prior_margin, strength_cap)

It never overwrites the original PCO files.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
    return rows


def write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def summarize(values):
    if not values:
        return {
            "count": 0,
            "mean": None,
            "min": None,
            "max": None,
        }

    return {
        "count": len(values),
        "mean": sum(values) / len(values),
        "min": min(values),
        "max": max(values),
    }


def enrich_row(row, split_name, strength_cap):
    out = dict(row)

    sample_id = out.get("sample_id", "<unknown>")
    pos = out.get("positive_candidate_id")
    neg = out.get("negative_candidate_id")
    prior = out.get("teacher_prior_candidate_id")

    if pos == prior:
        raise ValueError(
            f"{split_name}:{sample_id}: positive candidate equals text prior"
        )

    if neg != prior:
        raise ValueError(
            f"{split_name}:{sample_id}: negative candidate is not text prior"
        )

    if "teacher_prior_margin" not in out:
        raise KeyError(
            f"{split_name}:{sample_id}: missing teacher_prior_margin"
        )

    raw_strength = float(out["teacher_prior_margin"])

    if not math.isfinite(raw_strength):
        raise ValueError(
            f"{split_name}:{sample_id}: non-finite teacher_prior_margin="
            f"{raw_strength}"
        )

    if raw_strength < 0:
        raise ValueError(
            f"{split_name}:{sample_id}: negative teacher_prior_margin="
            f"{raw_strength}"
        )

    capped_strength = min(raw_strength, strength_cap)

    out["teacher_prior_strength_raw"] = raw_strength
    out["teacher_prior_strength_capped"] = capped_strength
    out["teacher_prior_strength_cap"] = strength_cap
    out["pco_adaptive_schema_version"] = "v2_margin_strength_cap"
    out["pco_adaptive_margin_formula"] = (
        "margin_side + beta * min(teacher_prior_margin, strength_cap)"
    )

    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-input", required=True)
    parser.add_argument("--dev-input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--strength-cap", type=float, default=2.0)
    args = parser.parse_args()

    train_input = Path(args.train_input)
    dev_input = Path(args.dev_input)
    output_dir = Path(args.output_dir)

    if args.strength_cap <= 0:
        raise ValueError("--strength-cap must be positive")

    for path in [train_input, dev_input]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing input: {path}")

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory already exists and is not empty: {output_dir}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_jsonl(train_input)
    dev_rows = load_jsonl(dev_input)

    enriched_train = [
        enrich_row(row, "train", args.strength_cap)
        for row in train_rows
    ]
    enriched_dev = [
        enrich_row(row, "dev", args.strength_cap)
        for row in dev_rows
    ]

    train_out = output_dir / "pco_train_adaptive_margin_ge_0p20.jsonl"
    dev_out = output_dir / "pco_dev_adaptive_margin_ge_0p20.jsonl"

    write_jsonl(train_out, enriched_train)
    write_jsonl(dev_out, enriched_dev)

    def split_audit(rows):
        raw = [float(row["teacher_prior_strength_raw"]) for row in rows]
        capped = [float(row["teacher_prior_strength_capped"]) for row in rows]

        return {
            "rows": len(rows),
            "raw_strength": summarize(raw),
            "capped_strength": summarize(capped),
            "rows_clipped_at_cap": sum(
                int(value > args.strength_cap)
                for value in raw
            ),
            "all_positive_differs_from_prior": all(
                row["positive_candidate_id"]
                != row["teacher_prior_candidate_id"]
                for row in rows
            ),
            "all_negative_equals_prior": all(
                row["negative_candidate_id"]
                == row["teacher_prior_candidate_id"]
                for row in rows
            ),
        }

    summary = {
        "protocol": "pco_adaptive_strength_annotation_v2",
        "strength_cap": args.strength_cap,
        "adaptive_margin_formula": (
            "margin_side + beta * min(teacher_prior_margin, strength_cap)"
        ),
        "source_train": str(train_input.resolve()),
        "source_train_sha256": sha256_file(train_input),
        "source_dev": str(dev_input.resolve()),
        "source_dev_sha256": sha256_file(dev_input),
        "output_train": str(train_out.resolve()),
        "output_train_sha256": sha256_file(train_out),
        "output_dev": str(dev_out.resolve()),
        "output_dev_sha256": sha256_file(dev_out),
        "train": split_audit(enriched_train),
        "dev": split_audit(enriched_dev),
    }

    summary_path = output_dir / "pco_adaptive_strength_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("=" * 100)
    print("[DONE] PCO adaptive-strength v2 annotation completed.")
    print("=" * 100)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
