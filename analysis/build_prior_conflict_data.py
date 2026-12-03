#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build true text-prior conflict data for MVEL.

Frozen teacher:
    Qwen3-VL-8B + L_gen SFT-only checkpoint-700

Teacher interface:
    Reuses evaluate/translation_generation.py::sequence_nll
    with image_path=None.

For each VIDA Tier2 pair:
    1) Score candidate_a and candidate_b without an image.
    2) Determine the teacher's actual text-only prior.
    3) Identify the image side whose visual gold sense conflicts with that prior.
    4) Write one conflict row per confident pair.

No CoMMuTE data is read or used.
"""

import argparse
import csv
import gc
import importlib.util
import json
from collections import Counter
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
ENGINE_PATH = ROOT / "evaluate/translation_generation.py"


def load_module(module_path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def threshold_tag(value: float) -> str:
    return f"{value:.3f}".replace(".", "p")


def get_side_fields(pair, side: str):
    if side == "a":
        return {
            "image_side": "a",
            "image_path": pair["image_a"],
            "positive_text": pair["positive_a"],
            "negative_text": pair["negative_a"],
            "positive_candidate_id": "cand_a",
            "negative_candidate_id": "cand_b",
        }

    if side == "b":
        return {
            "image_side": "b",
            "image_path": pair["image_b"],
            "positive_text": pair["positive_b"],
            "negative_text": pair["negative_b"],
            "positive_candidate_id": "cand_b",
            "negative_candidate_id": "cand_a",
        }

    raise ValueError(f"Unknown image side: {side}")


def score_pair_noimage(engine, model, processor, device, pair, max_side):
    prompt = pair["prompt"]
    candidate_a = pair["candidate_a"]
    candidate_b = pair["candidate_b"]

    # This deliberately reuses the frozen project NLL implementation
    # with image_path=None.
    with torch.inference_mode():
        nll_a, _ = engine.sequence_nll(
            model=model,
            processor=processor,
            prompt=prompt,
            target=candidate_a,
            image_path=None,
            device=device,
            max_side=max_side,
        )
        nll_b, _ = engine.sequence_nll(
            model=model,
            processor=processor,
            prompt=prompt,
            target=candidate_b,
            image_path=None,
            device=device,
            max_side=max_side,
        )

    # sequence_nll from evaluate/translation_generation.py
    # already returns Python float values.
    return float(nll_a), float(nll_b)


def process_split(
    split_name,
    rows,
    engine,
    model,
    processor,
    device,
    max_side,
    tie_epsilon,
):
    prior_records = []
    conflict_records = []

    for idx, pair in enumerate(rows, start=1):
        pair_id = pair["pair_id"]

        nll_a, nll_b = score_pair_noimage(
            engine=engine,
            model=model,
            processor=processor,
            device=device,
            pair=pair,
            max_side=max_side,
        )

        difference = abs(nll_a - nll_b)

        if difference <= tie_epsilon:
            prior_candidate_id = "tie"
            prior_text = None
            conflict_side = None
            conflict_exists = False
        elif nll_a < nll_b:
            prior_candidate_id = "cand_a"
            prior_text = pair["candidate_a"]
            conflict_side = "b"
            conflict_exists = True
        else:
            prior_candidate_id = "cand_b"
            prior_text = pair["candidate_b"]
            conflict_side = "a"
            conflict_exists = True

        pair_record = {
            "pair_id": pair_id,
            "split": split_name,
            "src_text": pair["src_text"],
            "prompt": pair["prompt"],
            "candidate_a": pair["candidate_a"],
            "candidate_b": pair["candidate_b"],
            "teacher_model": "Qwen3-VL-8B SFT-only checkpoint-700",
            "teacher_interface": (
                "evaluate/translation_generation.py::sequence_nll"
                "(image_path=None)"
            ),
            "teacher_noimage_nll_cand_a": nll_a,
            "teacher_noimage_nll_cand_b": nll_b,
            "teacher_prior_candidate_id": prior_candidate_id,
            "teacher_prior_text": prior_text,
            "teacher_prior_margin": difference,
            "teacher_tie_epsilon": tie_epsilon,
            "conflict_exists": conflict_exists,
            "conflict_image_side": conflict_side,
            "source_dataset": pair.get("source_dataset"),
            "source_subset": pair.get("source_subset"),
            "target_language": pair.get("target_language"),
            "protocol_version": pair.get("protocol_version"),
            "mvel_protocol": pair.get("mvel_protocol"),
        }
        prior_records.append(pair_record)

        if conflict_exists:
            side = get_side_fields(pair, conflict_side)

            if side["positive_candidate_id"] == prior_candidate_id:
                raise AssertionError(
                    f"Invalid conflict construction for {pair_id}: "
                    f"positive candidate equals text prior."
                )

            conflict_record = {
                "sample_id": f"{pair_id}_prior_conflict_{conflict_side}",
                "pair_id": pair_id,
                "split": split_name,
                "src_text": pair["src_text"],
                "prompt": pair["prompt"],
                **side,
                "teacher_model": "Qwen3-VL-8B SFT-only checkpoint-700",
                "teacher_prior_candidate_id": prior_candidate_id,
                "teacher_prior_text": prior_text,
                "teacher_prior_margin": difference,
                "teacher_noimage_nll_cand_a": nll_a,
                "teacher_noimage_nll_cand_b": nll_b,
                "teacher_tie_epsilon": tie_epsilon,
                "training_objective": "text_prior_conflict_override",
                "loss_role": "L_PCO",
                "data_tier": "tier3_true_text_prior_conflict",
                "quality_tag": "teacher_measured_prior_conflict",
                "source_dataset": pair.get("source_dataset"),
                "source_subset": pair.get("source_subset"),
                "target_language": pair.get("target_language"),
                "protocol_version": pair.get("protocol_version"),
                "mvel_protocol": pair.get("mvel_protocol"),
                "parent_tier2_file": f"tier2_eq_{split_name}.jsonl",
                "parent_loss_role": pair.get("loss_role"),
            }
            conflict_records.append(conflict_record)

        if idx % 10 == 0 or idx == len(rows):
            print(
                f"[{split_name}] {idx}/{len(rows)} "
                f"pair_id={pair_id} "
                f"prior={prior_candidate_id} "
                f"margin={difference:.6f} "
                f"conflict_side={conflict_side}"
            )

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return prior_records, conflict_records


def summarize_thresholds(split_name, conflict_rows, thresholds):
    records = []

    for threshold in thresholds:
        kept = [
            row for row in conflict_rows
            if row["teacher_prior_margin"] >= threshold
        ]

        prior_counts = Counter(
            row["teacher_prior_candidate_id"]
            for row in kept
        )

        side_counts = Counter(
            row["image_side"]
            for row in kept
        )

        records.append({
            "split": split_name,
            "threshold": threshold,
            "n_conflict_rows": len(kept),
            "n_prior_cand_a": prior_counts.get("cand_a", 0),
            "n_prior_cand_b": prior_counts.get("cand_b", 0),
            "n_conflict_side_a": side_counts.get("a", 0),
            "n_conflict_side_b": side_counts.get("b", 0),
            "mean_prior_margin": (
                sum(row["teacher_prior_margin"] for row in kept) / len(kept)
                if kept else 0.0
            ),
            "min_prior_margin": (
                min(row["teacher_prior_margin"] for row in kept)
                if kept else 0.0
            ),
            "max_prior_margin": (
                max(row["teacher_prior_margin"] for row in kept)
                if kept else 0.0
            ),
        })

    return records


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model-path",
        default="/path/to/models/Qwen3-VL-8B",
    )
    parser.add_argument(
        "--adapter-path",
        default=(
            "runs/"
            "aaai_v1_8b_sftonly_lr5e6_step1000_v1/checkpoint-700"
        ),
    )
    parser.add_argument(
        "--tier2-train",
        default=(
            "data/protocol_v1/"
            "tier2_eq_train.jsonl"
        ),
    )
    parser.add_argument(
        "--tier2-dev",
        default=(
            "data/protocol_v1/"
            "tier2_eq_dev.jsonl"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=(
            "outputs/"
            "prior_conflict_teacher_audit_v1"
        ),
    )
    parser.add_argument("--max-side", type=int, default=448)
    parser.add_argument("--tie-epsilon", type=float, default=1e-8)
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.0, 0.05, 0.10, 0.20, 0.30, 0.50],
    )
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-dev", type=int, default=0)

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_rows = read_jsonl(Path(args.tier2_train))
    dev_rows = read_jsonl(Path(args.tier2_dev))

    if args.limit_train > 0:
        train_rows = train_rows[:args.limit_train]
    if args.limit_dev > 0:
        dev_rows = dev_rows[:args.limit_dev]

    print("=" * 100)
    print("[PRIOR TEACHER]")
    print("model_path:", args.model_path)
    print("adapter_path:", args.adapter_path)
    print("max_side:", args.max_side)
    print("tie_epsilon:", args.tie_epsilon)
    print("thresholds:", args.thresholds)
    print("train_pairs:", len(train_rows))
    print("dev_pairs:", len(dev_rows))
    print("=" * 100)

    engine = load_module(ENGINE_PATH, "mvel_final_engine")

    model, processor, device = engine.load_model(
        model_path=args.model_path,
        adapter_path=args.adapter_path,
    )
    model.eval()

    print("[MODEL DEVICE]", device)

    train_prior, train_conflicts = process_split(
        split_name="train",
        rows=train_rows,
        engine=engine,
        model=model,
        processor=processor,
        device=device,
        max_side=args.max_side,
        tie_epsilon=args.tie_epsilon,
    )

    dev_prior, dev_conflicts = process_split(
        split_name="dev",
        rows=dev_rows,
        engine=engine,
        model=model,
        processor=processor,
        device=device,
        max_side=args.max_side,
        tie_epsilon=args.tie_epsilon,
    )

    write_jsonl(output_dir / "text_prior_train_pairs.jsonl", train_prior)
    write_jsonl(output_dir / "text_prior_dev_pairs.jsonl", dev_prior)

    write_jsonl(
        output_dir / "prior_conflict_train_all_confident_pairs.jsonl",
        train_conflicts,
    )
    write_jsonl(
        output_dir / "prior_conflict_dev_all_confident_pairs.jsonl",
        dev_conflicts,
    )

    threshold_records = []
    for split_name, conflict_rows in [
        ("train", train_conflicts),
        ("dev", dev_conflicts),
    ]:
        for threshold in args.thresholds:
            kept = [
                row for row in conflict_rows
                if row["teacher_prior_margin"] >= threshold
            ]

            out_name = (
                f"prior_conflict_{split_name}_"
                f"margin_ge_{threshold_tag(threshold)}.jsonl"
            )
            write_jsonl(output_dir / out_name, kept)

        threshold_records.extend(
            summarize_thresholds(
                split_name=split_name,
                conflict_rows=conflict_rows,
                thresholds=args.thresholds,
            )
        )

    csv_path = output_dir / "prior_conflict_threshold_audit.csv"
    fieldnames = [
        "split",
        "threshold",
        "n_conflict_rows",
        "n_prior_cand_a",
        "n_prior_cand_b",
        "n_conflict_side_a",
        "n_conflict_side_b",
        "mean_prior_margin",
        "min_prior_margin",
        "max_prior_margin",
    ]

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(threshold_records)

    summary = {
        "protocol": "real_text_prior_conflict_v1",
        "teacher_model": "Qwen3-VL-8B SFT-only checkpoint-700",
        "teacher_interface": (
            "evaluate/translation_generation.py::sequence_nll"
            "(image_path=None)"
        ),
        "model_path": args.model_path,
        "adapter_path": args.adapter_path,
        "max_side": args.max_side,
        "tie_epsilon": args.tie_epsilon,
        "thresholds": args.thresholds,
        "train_pairs_scored": len(train_prior),
        "dev_pairs_scored": len(dev_prior),
        "train_conflict_rows_before_threshold": len(train_conflicts),
        "dev_conflict_rows_before_threshold": len(dev_conflicts),
        "threshold_audit_csv": str(csv_path),
        "outputs": {
            "train_pair_priors": str(output_dir / "text_prior_train_pairs.jsonl"),
            "dev_pair_priors": str(output_dir / "text_prior_dev_pairs.jsonl"),
            "train_conflicts_all": str(
                output_dir / "prior_conflict_train_all_confident_pairs.jsonl"
            ),
            "dev_conflicts_all": str(
                output_dir / "prior_conflict_dev_all_confident_pairs.jsonl"
            ),
        },
    }

    write_json(output_dir / "prior_conflict_build_summary.json", summary)

    print("=" * 100)
    print("[DONE] Prior-conflict teacher audit completed.")
    print("[OUTPUT]", output_dir)
    print("[SUMMARY]", output_dir / "prior_conflict_build_summary.json")
    print("[THRESHOLDS]", csv_path)
    print("=" * 100)

    del model, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
