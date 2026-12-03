#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

RUNS = {
    ("Qwen3-VL-4B", "SFT"): ROOT / "outputs/unpie_qwen4b_common607_v1/qwen3vl4b_sftonly_ckpt300_common607_v1/unpie_rank_freegen_predictions.jsonl",
    ("Qwen3-VL-4B", "MVEL"): ROOT / "outputs/unpie_qwen4b_common607_v1/qwen3vl4b_fullmvel_ckpt800_common607_v1/unpie_rank_freegen_predictions.jsonl",
    ("Qwen3-VL-8B", "SFT"): ROOT / "outputs/unpie_qwen8b_common607_v1/qwen3vl8b_sftonly_ckpt700_common607_v1/unpie_rank_freegen_predictions.jsonl",
    ("Qwen3-VL-8B", "MVEL"): ROOT / "outputs/unpie_qwen8b_common607_v1/qwen3vl8b_fullmvel_ckpt800_common607_v1/unpie_rank_freegen_predictions.jsonl",
    ("InternVL3-8B", "SFT"): ROOT / "outputs/unpie_internvl_common607_v1/internvl3_8b_sftonly_ckpt100_unpie_common607_v1/unpie_rank_freegen_predictions.jsonl",
    ("InternVL3-8B", "MVEL"): ROOT / "outputs/unpie_internvl_common607_v1/internvl3_8b_fullpco_ckpt800_unpie_common607_v1/unpie_rank_freegen_predictions.jsonl",
}

LABELS = list("ABCDEF")
LANGUAGE_NAMES = {"de": "German", "fr": "French", "ko": "Korean"}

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

def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

def normalize_translation(text: Any) -> str:
    value = unicodedata.normalize("NFKC", str(text))
    return re.sub(r"\s+", " ", value).strip().casefold()

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(ROOT / "outputs/unpie_semantic_judge_v1"))
    parser.add_argument("--seed", type=int, default=20260719)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    row_maps = {}
    reference_ids = None

    for run_key, path in RUNS.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        rows = read_jsonl(path)
        if len(rows) != 3642:
            raise RuntimeError(f"{path}: expected 3642 rows, found {len(rows)}")
        ids = [str(row["row_id"]) for row in rows]
        if len(ids) != len(set(ids)):
            raise RuntimeError(f"{path}: duplicate row_id")
        if reference_ids is None:
            reference_ids = ids
        elif ids != reference_ids:
            raise RuntimeError(f"{path}: row ordering/IDs differ")
        row_maps[run_key] = {str(row["row_id"]): row for row in rows}

    assert reference_ids is not None
    blind_rows, key_rows = [], []
    original_slots = unique_slots = 0
    candidate_count_distribution = Counter()

    for index, row_id in enumerate(reference_ids):
        aligned = {run_key: mapping[row_id] for run_key, mapping in row_maps.items()}
        first = next(iter(aligned.values()))
        invariant_fields = [
            "pair_id", "target_lang", "image_side", "source_text",
            "candidate_translation1", "candidate_translation2",
            "correct_sense", "split",
        ]
        for field in invariant_fields:
            values = {json.dumps(row.get(field), ensure_ascii=False, sort_keys=True) for row in aligned.values()}
            if len(values) != 1:
                raise RuntimeError(f"{row_id}: alignment mismatch for {field}")

        pair_id = str(first["pair_id"])
        lang = str(first["target_lang"])
        side = int(first["image_side"])
        source = str(first["source_text"])
        ref1 = str(first["candidate_translation1"])
        ref2 = str(first["candidate_translation2"])

        task_seed = int(hashlib.sha256(f"{args.seed}|{pair_id}|{lang}|{side}".encode()).hexdigest()[:16], 16)
        rng = random.Random(task_seed)

        if rng.random() < 0.5:
            meanings = [("P", 1, ref1), ("Q", 2, ref2)]
        else:
            meanings = [("P", 2, ref2), ("Q", 1, ref1)]

        grouped = {}
        original_slots += len(aligned)

        for (backbone, method), row in aligned.items():
            prediction = str(row.get("prediction", "")).strip()
            if not prediction:
                raise RuntimeError(f"Empty prediction: {backbone}/{method}/{row_id}")
            normalized = normalize_translation(prediction)
            grouped.setdefault(normalized, {
                "translation": prediction,
                "normalized_translation": normalized,
                "slots": [],
            })
            grouped[normalized]["slots"].append({
                "backbone": backbone,
                "method": method,
                "row_id": row_id,
                "pair_id": pair_id,
                "target_lang": lang,
                "image_side": side,
                "split": str(row["split"]),
                "correct_sense": int(row["correct_sense"]),
                "rank_pred_sense": int(row["rank_pred_sense"]),
                "rank_correct": bool(row["rank_correct"]),
                "prediction": prediction,
            })

        unique_candidates = list(grouped.values())
        rng.shuffle(unique_candidates)
        if not 1 <= len(unique_candidates) <= 6:
            raise RuntimeError(f"{row_id}: unexpected unique candidate count {len(unique_candidates)}")

        unique_slots += len(unique_candidates)
        candidate_count_distribution[len(unique_candidates)] += 1

        candidates, label_map = [], {}
        for label, candidate in zip(LABELS, unique_candidates):
            candidates.append({"label": label, "translation": candidate["translation"]})
            label_map[label] = candidate

        judge_id = f"unpie_semantic_{lang}_{pair_id}_side{side}"
        blind_rows.append({
            "judge_id": judge_id,
            "index": index,
            "pair_id": pair_id,
            "language": lang,
            "target_language": LANGUAGE_NAMES[lang],
            "image_side": side,
            "source": source,
            "meaning_references": [
                {"label": label, "reference_translation": reference}
                for label, _, reference in meanings
            ],
            "candidates": candidates,
            "expected_labels": [item["label"] for item in candidates],
        })
        key_rows.append({
            "judge_id": judge_id,
            "index": index,
            "pair_id": pair_id,
            "language": lang,
            "image_side": side,
            "meaning_map": {label: sense for label, sense, _ in meanings},
            "label_map": label_map,
        })

    if len(blind_rows) != 3642:
        raise RuntimeError(f"Expected 3642 judge tasks, found {len(blind_rows)}")

    blind_path = output_dir / "blind_judge_input_v1.jsonl"
    key_path = output_dir / "private_judge_key_v1.jsonl"
    audit_path = output_dir / "build_audit_v1.json"

    write_jsonl(blind_path, blind_rows)
    write_jsonl(key_path, key_rows)

    audit = {
        "protocol": "UNPIE semantic judge v1",
        "seed": args.seed,
        "judge_tasks": len(blind_rows),
        "original_prediction_slots": original_slots,
        "unique_prediction_slots": unique_slots,
        "removed_duplicate_slots": original_slots - unique_slots,
        "deduplication_rate": (original_slots - unique_slots) / original_slots,
        "unique_candidates_per_task": dict(sorted(candidate_count_distribution.items())),
        "languages": dict(Counter(row["language"] for row in blind_rows)),
        "meaning_P_canonical_sense": dict(Counter(row["meaning_map"]["P"] for row in key_rows)),
        "runs": {f"{k[0]}|{k[1]}": str(v) for k, v in RUNS.items()},
    }
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("=" * 100)
    print("UNPIE DEDUPLICATED BLIND SEMANTIC INPUT CREATED")
    print("=" * 100)
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    print("[WRITE]", blind_path)
    print("[WRITE]", key_path)
    print("[WRITE]", audit_path)

if __name__ == "__main__":
    main()
