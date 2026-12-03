#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

METRICS = ["RankESCA", "RankSwitch", "FreeGenESCA", "FreeGenSwitch", "Joint"]
BACKBONES = ["Qwen3-VL-4B", "Qwen3-VL-8B", "InternVL3-8B"]
METHODS = ["SFT", "MVEL"]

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

def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"No rows to write: {path}")
    fieldnames, seen = [], set()
    for row in rows:
        for key in row:
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

def mean_bool(rows: list[dict[str, Any]], key: str) -> float:
    return float(np.mean([float(bool(row[key])) for row in rows])) if rows else float("nan")

def scope_filter(records, scope_type, scope_value):
    if scope_type == "all":
        return records
    if scope_type == "language":
        return [row for row in records if row["target_lang"] == scope_value]
    if scope_type == "split":
        return [row for row in records if row["split"] == scope_value]
    raise ValueError((scope_type, scope_value))

def cluster_values(records, backbone, method, scope_type, scope_value, metric):
    selected = [
        row for row in scope_filter(records, scope_type, scope_value)
        if row["backbone"] == backbone and row["method"] == method
    ]
    grouped = defaultdict(list)
    for row in selected:
        grouped[str(row["pair_id"])].append(float(bool(row[metric])))
    return {pair_id: float(np.mean(values)) for pair_id, values in grouped.items()}

def bootstrap_ci(diffs: np.ndarray, iterations: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(diffs)
    samples = []
    remaining = iterations
    while remaining > 0:
        batch = min(500, remaining)
        indices = rng.integers(0, n, size=(batch, n))
        samples.append(diffs[indices].mean(axis=1))
        remaining -= batch
    values = np.concatenate(samples)
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)

def signflip_pvalue(diffs: np.ndarray, iterations: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    observed = abs(float(diffs.mean()))
    extreme = 0
    done = 0
    while done < iterations:
        batch = min(500, iterations - done)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(batch, len(diffs)))
        permuted = (signs * diffs).mean(axis=1)
        extreme += int(np.sum(np.abs(permuted) >= observed - 1e-15))
        done += batch
    return float((extreme + 1) / (iterations + 1))

def holm_adjust(rows):
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[(row["scope_type"], row["scope_value"], row["metric"])].append(index)
    for indices in groups.values():
        ordered = sorted(indices, key=lambda idx: float(rows[idx]["p_value"]))
        m = len(ordered)
        running = 0.0
        for rank, idx in enumerate(ordered):
            adjusted = min(1.0, (m - rank) * float(rows[idx]["p_value"]))
            running = max(running, adjusted)
            rows[idx]["p_holm"] = running

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--blind-input", required=True)
    parser.add_argument("--private-key", required=True)
    parser.add_argument("--judgments", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap-iters", type=int, default=20000)
    parser.add_argument("--permutation-iters", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=20260712)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    blind_rows = read_jsonl(Path(args.blind_input))
    key_rows = read_jsonl(Path(args.private_key))
    judgments = read_jsonl(Path(args.judgments))

    blind_by_id = {str(row["judge_id"]): row for row in blind_rows}
    key_by_id = {str(row["judge_id"]): row for row in key_rows}
    judgment_by_id = {str(row["judge_id"]): row for row in judgments}

    expected_ids = set(blind_by_id)
    if set(key_by_id) != expected_ids:
        raise RuntimeError("Private-key IDs do not match blind input")
    if set(judgment_by_id) != expected_ids:
        raise RuntimeError(
            f"Judgment ID mismatch: expected={len(expected_ids)}, got={len(judgment_by_id)}"
        )

    scored_rows = []
    class_counts = Counter()
    status_counts = Counter()

    ordered_ids = sorted(expected_ids, key=lambda item: int(blind_by_id[item]["index"]))
    for judge_id in ordered_ids:
        key = key_by_id[judge_id]
        judgment = judgment_by_id[judge_id]
        status_counts[str(judgment["status"])] += 1
        labels = judgment["labels"]
        meaning_map = {str(k): int(v) for k, v in key["meaning_map"].items()}

        for candidate_label, candidate_info in key["label_map"].items():
            semantic_label = str(labels.get(candidate_label, "U")).upper()
            class_counts[semantic_label] += 1
            pred_sense = meaning_map.get(semantic_label)

            for slot in candidate_info["slots"]:
                output = dict(slot)
                output.update({
                    "judge_id": judge_id,
                    "candidate_label": candidate_label,
                    "semantic_label": semantic_label,
                    "semantic_pred_sense": pred_sense,
                    "semantic_resolved": pred_sense is not None,
                    "freegen_correct": (
                        pred_sense is not None
                        and pred_sense == int(slot["correct_sense"])
                    ),
                    "judge_status": str(judgment["status"]),
                    "judge_retried": bool(judgment.get("retried")),
                })
                scored_rows.append(output)

    if len(scored_rows) != 6 * 3642:
        raise RuntimeError(f"Expected {6 * 3642} scored rows, found {len(scored_rows)}")

    grouped = defaultdict(list)
    for row in scored_rows:
        grouped[
            (row["backbone"], row["method"], row["pair_id"], row["target_lang"])
        ].append(row)

    pair_records = []
    for (backbone, method, pair_id, lang), rows in sorted(grouped.items()):
        if len(rows) != 2:
            raise RuntimeError(
                f"Expected two image sides for {backbone}/{method}/{pair_id}/{lang}, got {len(rows)}"
            )
        rows.sort(key=lambda row: int(row["image_side"]))
        split_values = {str(row["split"]) for row in rows}
        if len(split_values) != 1:
            raise RuntimeError("Split mismatch within pair")

        rank_esca = all(bool(row["rank_correct"]) for row in rows)
        rank_switch = {int(row["rank_pred_sense"]) for row in rows} == {1, 2}
        freegen_esca = all(bool(row["freegen_correct"]) for row in rows)
        semantic_predictions = [row["semantic_pred_sense"] for row in rows]
        freegen_switch = (
            all(value in {1, 2} for value in semantic_predictions)
            and set(semantic_predictions) == {1, 2}
        )

        pair_records.append({
            "backbone": backbone,
            "method": method,
            "pair_id": pair_id,
            "target_lang": lang,
            "split": next(iter(split_values)),
            "RankESCA": rank_esca,
            "RankSwitch": rank_switch,
            "FreeGenESCA": freegen_esca,
            "FreeGenSwitch": freegen_switch,
            "Joint": bool(rank_esca and freegen_esca),
            "rank_success_freegen_failure": bool(rank_esca and not freegen_esca),
            "unresolved_rows": sum(not bool(row["semantic_resolved"]) for row in rows),
        })

    scopes = [
        ("all", "all"),
        ("language", "de"),
        ("language", "fr"),
        ("language", "ko"),
        ("split", "homographic"),
        ("split", "heterographic"),
    ]
    summary_rows = []

    for backbone in BACKBONES:
        for method in METHODS:
            base = [
                row for row in pair_records
                if row["backbone"] == backbone and row["method"] == method
            ]
            for scope_type, scope_value in scopes:
                selected = scope_filter(base, scope_type, scope_value)
                rank_esca = mean_bool(selected, "RankESCA")
                freegen_esca = mean_bool(selected, "FreeGenESCA")
                joint = mean_bool(selected, "Joint")
                conditional_success = joint / rank_esca if rank_esca > 0 else float("nan")

                summary_rows.append({
                    "backbone": backbone,
                    "method": method,
                    "scope_type": scope_type,
                    "scope_value": scope_value,
                    "n_pair_language_records": len(selected),
                    "n_source_pair_clusters": len({row["pair_id"] for row in selected}),
                    "RankESCA": rank_esca,
                    "RankSwitch": mean_bool(selected, "RankSwitch"),
                    "FreeGenESCA": freegen_esca,
                    "FreeGenSwitch": mean_bool(selected, "FreeGenSwitch"),
                    "Joint": joint,
                    "P_FreeGen_success_given_Rank_success": conditional_success,
                    "P_FreeGen_failure_given_Rank_success": (
                        1.0 - conditional_success if math.isfinite(conditional_success)
                        else float("nan")
                    ),
                    "mean_unresolved_rows_per_pair_language": (
                        float(np.mean([row["unresolved_rows"] for row in selected]))
                        if selected else float("nan")
                    ),
                })

    significance_rows = []
    for scope_index, (scope_type, scope_value) in enumerate(scopes):
        for metric_index, metric in enumerate(METRICS):
            for backbone_index, backbone in enumerate(BACKBONES):
                sft = cluster_values(pair_records, backbone, "SFT", scope_type, scope_value, metric)
                mvel = cluster_values(pair_records, backbone, "MVEL", scope_type, scope_value, metric)
                if set(sft) != set(mvel):
                    raise RuntimeError(f"Cluster mismatch for {backbone}/{scope_type}/{scope_value}/{metric}")

                cluster_ids = sorted(sft)
                sft_values = np.array([sft[item] for item in cluster_ids], dtype=float)
                mvel_values = np.array([mvel[item] for item in cluster_ids], dtype=float)
                diffs = mvel_values - sft_values

                seed_offset = args.seed + scope_index * 10000 + metric_index * 1000 + backbone_index * 100
                ci_low, ci_high = bootstrap_ci(diffs, args.bootstrap_iters, seed_offset + 1)
                p_value = signflip_pvalue(diffs, args.permutation_iters, seed_offset + 2)

                significance_rows.append({
                    "backbone": backbone,
                    "scope_type": scope_type,
                    "scope_value": scope_value,
                    "metric": metric,
                    "n_source_pair_clusters": len(cluster_ids),
                    "SFT": float(sft_values.mean()),
                    "MVEL": float(mvel_values.mean()),
                    "delta_MVEL_minus_SFT": float(diffs.mean()),
                    "bootstrap_ci95_low": ci_low,
                    "bootstrap_ci95_high": ci_high,
                    "p_value": p_value,
                    "bootstrap_iterations": args.bootstrap_iters,
                    "permutation_iterations": args.permutation_iters,
                    "seed": seed_offset,
                })

    holm_adjust(significance_rows)

    write_jsonl(output_dir / "unpie_semantic_scored_rows.jsonl", scored_rows)
    write_csv(output_dir / "unpie_semantic_pair_records.csv", pair_records)
    write_csv(output_dir / "unpie_semantic_summary.csv", summary_rows)
    write_csv(output_dir / "unpie_semantic_significance.csv", significance_rows)

    audit = {
        "protocol": "UNPIE semantic judge + source-pair cluster inference v1",
        "strict_policy": "Only P/Q mapped to canonical senses count; B/N/U are incorrect",
        "judge_tasks": len(blind_rows),
        "scored_prediction_slots": len(scored_rows),
        "pair_language_records": len(pair_records),
        "source_pairs": len({row["pair_id"] for row in pair_records}),
        "judgment_status_counts": dict(status_counts),
        "judgment_class_counts_unique_candidates": dict(class_counts),
        "resolved_slot_rate": float(np.mean([bool(row["semantic_resolved"]) for row in scored_rows])),
        "bootstrap_iterations": args.bootstrap_iters,
        "permutation_iterations": args.permutation_iters,
        "seed": args.seed,
        "holm_family": "Three backbone SFT-vs-MVEL tests within each scope and metric",
    }
    (output_dir / "unpie_semantic_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("=" * 120)
    print("UNPIE SEMANTIC RESULTS — OVERALL")
    print("=" * 120)
    for row in summary_rows:
        if row["scope_type"] != "all":
            continue
        print(
            row["backbone"], row["method"],
            {key: round(100 * float(row[key]), 3) for key in [
                "RankESCA", "RankSwitch", "FreeGenESCA",
                "FreeGenSwitch", "Joint",
                "P_FreeGen_failure_given_Rank_success",
            ]}
        )

    print("\n" + "=" * 120)
    print("OVERALL PAIRED SOURCE-PAIR INFERENCE")
    print("=" * 120)
    for row in significance_rows:
        if row["scope_type"] != "all":
            continue
        print(
            row["backbone"], row["metric"],
            f"delta={100 * float(row['delta_MVEL_minus_SFT']):+.3f}pp",
            f"CI=[{100 * float(row['bootstrap_ci95_low']):+.3f}, {100 * float(row['bootstrap_ci95_high']):+.3f}]",
            f"p={float(row['p_value']):.6g}",
            f"p_holm={float(row['p_holm']):.6g}",
        )

    print("\n[AUDIT]", json.dumps(audit, ensure_ascii=False, indent=2))
    print("[WRITE]", output_dir)

if __name__ == "__main__":
    main()
