#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

AUDIT_DIR = ROOT / "outputs/prior_conflict_teacher_audit_v1"
OUT_DIR = ROOT / "data/protocol_v2_priorconflict"

THRESHOLD = 0.20
PRIOR_MARGIN_CAP = 2.0


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def validate_row(row):
    prior_id = row["teacher_prior_candidate_id"]
    positive_id = row["positive_candidate_id"]
    negative_id = row["negative_candidate_id"]

    if prior_id not in {"cand_a", "cand_b"}:
        raise ValueError(f"Invalid teacher prior: {prior_id}")

    if positive_id == prior_id:
        raise ValueError(
            f"{row['sample_id']}: positive candidate equals text prior"
        )

    if negative_id != prior_id:
        raise ValueError(
            f"{row['sample_id']}: negative candidate is not text prior"
        )

    if row["teacher_prior_margin"] < THRESHOLD:
        raise ValueError(
            f"{row['sample_id']}: row below threshold unexpectedly retained"
        )


def enrich(rows, split):
    enriched = []

    for row in rows:
        if row["teacher_prior_margin"] < THRESHOLD:
            continue

        item = dict(row)
        item["mvel_protocol"] = "mvel_priorconflict_v2"
        item["pco_confidence_threshold"] = THRESHOLD
        item["teacher_prior_strength_raw"] = item["teacher_prior_margin"]
        item["teacher_prior_strength_capped"] = min(
            item["teacher_prior_margin"],
            PRIOR_MARGIN_CAP,
        )
        item["pco_margin_rule"] = (
            "m_pco + beta * teacher_prior_strength_capped"
        )
        item["training_objective"] = (
            "confidence_filtered_text_prior_conflict_override"
        )
        item["loss_role"] = "L_PCO"
        item["split"] = split

        validate_row(item)
        enriched.append(item)

    return enriched


def summarize(rows):
    priors = Counter(row["teacher_prior_candidate_id"] for row in rows)
    sides = Counter(row["image_side"] for row in rows)
    margins = [row["teacher_prior_margin"] for row in rows]

    return {
        "n_rows": len(rows),
        "prior_candidate_counts": dict(priors),
        "conflict_side_counts": dict(sides),
        "mean_prior_margin": sum(margins) / len(margins) if margins else 0.0,
        "min_prior_margin": min(margins) if margins else 0.0,
        "max_prior_margin": max(margins) if margins else 0.0,
        "mean_capped_prior_strength": (
            sum(row["teacher_prior_strength_capped"] for row in rows) / len(rows)
            if rows else 0.0
        ),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_all = read_jsonl(
        AUDIT_DIR / "prior_conflict_train_all_confident_pairs.jsonl"
    )
    dev_all = read_jsonl(
        AUDIT_DIR / "prior_conflict_dev_all_confident_pairs.jsonl"
    )

    train = enrich(train_all, "train")
    dev = enrich(dev_all, "dev")

    if len(train) != 111:
        raise RuntimeError(f"Expected 111 train rows at threshold 0.20, got {len(train)}")

    if len(dev) != 29:
        raise RuntimeError(f"Expected 29 dev rows at threshold 0.20, got {len(dev)}")

    train_path = OUT_DIR / "pco_train_margin_ge_0p20.jsonl"
    dev_path = OUT_DIR / "pco_dev_margin_ge_0p20.jsonl"

    write_jsonl(train_path, train)
    write_jsonl(dev_path, dev)

    manifest = {
        "protocol": "mvel_priorconflict_v2",
        "source_protocol": "mvel_clean_zhtrain_commute_test_v1",
        "teacher": {
            "model": "Qwen3-VL-8B-Instruct + SFT-only checkpoint-700",
            "mode": "no-image candidate NLL",
            "source_interface": (
                "evaluate/translation_generation.py::sequence_nll"
                "(image_path=None)"
            ),
        },
        "vcr_data": {
            "train": str(ROOT / "data/protocol_v1/tier2_eq_train.jsonl"),
            "dev": str(ROOT / "data/protocol_v1/tier2_eq_dev.jsonl"),
            "definition": "paired fixed-margin visual counterfactual ranking",
        },
        "pco_data": {
            "threshold": THRESHOLD,
            "prior_margin_cap": PRIOR_MARGIN_CAP,
            "train": str(train_path),
            "dev": str(dev_path),
            "definition": (
                "confidence-filtered conflict sides where frozen no-image "
                "SFT prior disagrees with image-grounded gold sense"
            ),
        },
        "train_summary": summarize(train),
        "dev_summary": summarize(dev),
        "expected_loss": {
            "L_PCO": (
                "ReLU(m_pco + beta * capped_teacher_prior_strength + "
                "NLL(visual_gold|image) - NLL(text_prior|image))"
            )
        },
    }

    write_json(OUT_DIR / "protocol_manifest.json", manifest)

    lines = [
        "# MVEL Prior-Conflict Protocol v2",
        "",
        f"- Teacher confidence threshold: `{THRESHOLD}`",
        f"- Teacher prior-strength cap: `{PRIOR_MARGIN_CAP}`",
        "",
        "## Train",
        f"- Rows: {len(train)}",
        f"- Prior cand_a / cand_b: "
        f"{manifest['train_summary']['prior_candidate_counts']}",
        f"- Conflict side a / b: "
        f"{manifest['train_summary']['conflict_side_counts']}",
        f"- Mean prior margin: "
        f"{manifest['train_summary']['mean_prior_margin']:.6f}",
        "",
        "## Dev",
        f"- Rows: {len(dev)}",
        f"- Prior cand_a / cand_b: "
        f"{manifest['dev_summary']['prior_candidate_counts']}",
        f"- Conflict side a / b: "
        f"{manifest['dev_summary']['conflict_side_counts']}",
        f"- Mean prior margin: "
        f"{manifest['dev_summary']['mean_prior_margin']:.6f}",
        "",
        "## Balanced audit examples",
        "",
    ]

    for prior_id in ["cand_a", "cand_b"]:
        examples = [
            row for row in train
            if row["teacher_prior_candidate_id"] == prior_id
        ][:8]

        lines.append(f"### Teacher prior = {prior_id}")
        lines.append("")

        for row in examples:
            lines.extend([
                f"- Pair: `{row['pair_id']}`",
                f"  - Source: {row['src_text']}",
                f"  - Image side: `{row['image_side']}`",
                f"  - Visual gold: {row['positive_text']}",
                f"  - Text prior: {row['teacher_prior_text']}",
                f"  - Prior margin: `{row['teacher_prior_margin']:.6f}`",
                "",
            ])

    (OUT_DIR / "protocol_audit.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("=" * 100)
    print("[DONE] MVEL prior-conflict protocol v2 finalized.")
    print("[TRAIN]", train_path)
    print("[DEV]", dev_path)
    print("[MANIFEST]", OUT_DIR / "protocol_manifest.json")
    print("[AUDIT]", OUT_DIR / "protocol_audit.md")
    print("=" * 100)


if __name__ == "__main__":
    main()
