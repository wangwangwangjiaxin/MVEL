#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

GREEDY = {
    ("SFT-only", "normal"): ROOT / "outputs/final_test_langstrict_v3/qwen3vl8b_sftonly_ckpt700_langstrict_v3",
    ("MVEL", "normal"): ROOT / "outputs/final_test_langstrict_v3/8b_fullpco_lam050_beta015_ckpt800_langstrict_v3",
    ("SFT-only", "swap"): ROOT / "outputs/paired_swap_true_langstrict_v3/qwen3vl8b_sftonly_ckpt700_swap_true_langstrict_v3",
    ("MVEL", "swap"): ROOT / "outputs/paired_swap_true_langstrict_v3/qwen3vl8b_fullpco_ckpt800_swap_true_langstrict_v3",
}

BEAM = {
    ("SFT-only", "normal"): ROOT / "outputs/beam4_robustness_qwen8_v1/normal_sft",
    ("MVEL", "normal"): ROOT / "outputs/beam4_robustness_qwen8_v1/normal_mvel",
    ("SFT-only", "swap"): ROOT / "outputs/beam4_robustness_qwen8_v1/swap_sft",
    ("MVEL", "swap"): ROOT / "outputs/beam4_robustness_qwen8_v1/swap_mvel",
}

OUTPUT_DIR = ROOT / "outputs/beam4_robustness_qwen8_v1/analysis"
N_PAIRS = 456
BOOTSTRAP_REPS = 20000
PERMUTATION_REPS = 100000
SEED = 20260721


def read_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"No rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def get_pair_id(row: dict[str, Any]) -> str:
    value = str(row.get("pair_id", "")).strip()
    if not value:
        raise RuntimeError(f"Missing pair_id in row: {row}")
    return value


def load_rank_map(directory: Path, condition: str) -> dict[str, int]:
    if condition == "normal":
        path = directory / "commute_rank_details.json"
    else:
        path = directory / "commute_rank_paired_swap_details.json"

    obj = read_json(path)
    details = obj["details"] if isinstance(obj, dict) and "details" in obj else obj
    if not isinstance(details, list):
        raise RuntimeError(f"Invalid rank detail format: {path}")

    result: dict[str, int] = {}
    for row in details:
        pair_id = get_pair_id(row)
        if condition == "normal":
            success = int(bool(row["ESCA"]))
        else:
            # True swap visual-follow Rank requires both sides to reverse
            # relative to the original candidate labels.
            success = int((not bool(row["ok_a"])) and (not bool(row["ok_b"])))
        result[pair_id] = success

    if len(result) != N_PAIRS:
        raise RuntimeError(f"{path}: expected {N_PAIRS} pairs, found {len(result)}")
    return result


def load_freegen_map(directory: Path, condition: str) -> dict[str, int]:
    if condition == "normal":
        path = directory / "formal_metrics/commute_freegen_scored_predictions.jsonl"
        success_key = "ok"
    else:
        path = directory / "paired_swap_scored_predictions.jsonl"
        success_key = "visual_follow_ok"

    grouped: dict[str, list[int]] = defaultdict(list)
    for row in read_jsonl(path):
        if success_key not in row:
            raise RuntimeError(f"Missing {success_key} in {path}")
        grouped[get_pair_id(row)].append(int(bool(row[success_key])))

    invalid = {pair_id: values for pair_id, values in grouped.items() if len(values) != 2}
    if invalid:
        raise RuntimeError(f"{path}: pairs do not have exactly two rows: {list(invalid.items())[:10]}")

    result = {pair_id: int(all(values)) for pair_id, values in grouped.items()}
    if len(result) != N_PAIRS:
        raise RuntimeError(f"{path}: expected {N_PAIRS} pairs, found {len(result)}")
    return result


def load_translation_metrics(directory: Path, condition: str) -> tuple[float, float]:
    if condition == "normal":
        summary_path = directory / "formal_metrics/formal_language_aware_test_summary.csv"
        with summary_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        selected = [
            row for row in rows
            if row["test_set"] == "CoMMuTE-freegen" and row["lang"] == "all"
        ]
        if len(selected) != 1:
            raise RuntimeError(f"Cannot find aggregate CoMMuTE FreeGen row: {summary_path}")
        return float(selected[0]["BLEU"]), float(selected[0]["chrF++"])

    summary = read_json(directory / "paired_swap_summary.json")
    metrics = summary["free_generation"]["visual_follow_all"]
    return (
        float(metrics["BLEU_macro_de_fr_cs"]),
        float(metrics["chrF++_macro_de_fr_cs"]),
    )


def load_cell(directory: Path, condition: str) -> dict[str, Any]:
    rank = load_rank_map(directory, condition)
    freegen = load_freegen_map(directory, condition)
    if set(rank) != set(freegen):
        raise RuntimeError(f"Rank/FreeGen pair mismatch: {directory}")

    joint = {pair_id: int(rank[pair_id] and freegen[pair_id]) for pair_id in rank}
    bleu, chrf = load_translation_metrics(directory, condition)

    return {
        "rank_map": rank,
        "freegen_map": freegen,
        "joint_map": joint,
        "rank": 100.0 * sum(rank.values()) / N_PAIRS,
        "freegen": 100.0 * sum(freegen.values()) / N_PAIRS,
        "joint": 100.0 * sum(joint.values()) / N_PAIRS,
        "BLEU": bleu,
        "chrF++": chrf,
    }


def paired_stats(
    treatment: dict[str, int],
    baseline: dict[str, int],
    rng: np.random.Generator,
) -> dict[str, Any]:
    pair_ids = sorted(treatment)
    if pair_ids != sorted(baseline):
        raise RuntimeError("Treatment and baseline pair IDs differ")

    t = np.asarray([treatment[pair_id] for pair_id in pair_ids], dtype=np.int8)
    b = np.asarray([baseline[pair_id] for pair_id in pair_ids], dtype=np.int8)
    diff = t.astype(np.float64) - b.astype(np.float64)
    observed = float(diff.mean())

    bootstrap_values = np.empty(BOOTSTRAP_REPS, dtype=np.float64)
    position = 0
    while position < BOOTSTRAP_REPS:
        chunk = min(2000, BOOTSTRAP_REPS - position)
        indices = rng.integers(0, len(diff), size=(chunk, len(diff)))
        bootstrap_values[position:position + chunk] = diff[indices].mean(axis=1)
        position += chunk

    ci_low, ci_high = np.percentile(bootstrap_values, [2.5, 97.5])

    extreme = 0
    completed = 0
    while completed < PERMUTATION_REPS:
        chunk = min(5000, PERMUTATION_REPS - completed)
        signs = rng.choice(np.asarray([-1.0, 1.0]), size=(chunk, len(diff)))
        permuted = (signs * diff).mean(axis=1)
        extreme += int(np.sum(np.abs(permuted) >= abs(observed) - 1e-15))
        completed += chunk

    raw_p = (extreme + 1) / (PERMUTATION_REPS + 1)
    gains = int(np.sum((t == 1) & (b == 0)))
    losses = int(np.sum((t == 0) & (b == 1)))
    ties = len(t) - gains - losses

    return {
        "delta_pp": 100.0 * observed,
        "ci_low_pp": 100.0 * ci_low,
        "ci_high_pp": 100.0 * ci_high,
        "gains": gains,
        "losses": losses,
        "ties": ties,
        "raw_p": raw_p,
    }


def holm_adjust(values: list[float]) -> list[float]:
    count = len(values)
    order = sorted(range(count), key=lambda index: values[index])
    adjusted = [1.0] * count
    running = 0.0
    for rank, index in enumerate(order):
        candidate = (count - rank) * values[index]
        running = max(running, candidate)
        adjusted[index] = min(1.0, running)
    return adjusted


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cells: dict[tuple[str, str, str], dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []

    for decoding, path_map in [("Greedy", GREEDY), ("Beam-4", BEAM)]:
        for method in ["SFT-only", "MVEL"]:
            for condition in ["normal", "swap"]:
                directory = path_map[(method, condition)]
                cell = load_cell(directory, condition)
                cells[(decoding, method, condition)] = cell

                summary_rows.append({
                    "decoding": decoding,
                    "method": method,
                    "condition": "Matched Image" if condition == "normal" else "Paired-Image Swap",
                    "Rank_ESCA": f"{cell['rank']:.6f}",
                    "FreeGen_ESCA": f"{cell['freegen']:.6f}",
                    "Joint_Success": f"{cell['joint']:.6f}",
                    "BLEU": f"{cell['BLEU']:.6f}",
                    "chrF++": f"{cell['chrF++']:.6f}",
                    "source_dir": str(directory),
                })

                for pair_id in sorted(cell["rank_map"]):
                    pair_rows.append({
                        "decoding": decoding,
                        "method": method,
                        "condition": condition,
                        "pair_id": pair_id,
                        "rank": cell["rank_map"][pair_id],
                        "freegen": cell["freegen_map"][pair_id],
                        "joint": cell["joint_map"][pair_id],
                    })

    write_csv(OUTPUT_DIR / "beam4_robustness_summary.csv", summary_rows)
    write_csv(OUTPUT_DIR / "beam4_pair_level_outcomes.csv", pair_rows)

    rng = np.random.default_rng(SEED)
    significance_rows: list[dict[str, Any]] = []

    for condition in ["normal", "swap"]:
        sft = cells[("Beam-4", "SFT-only", condition)]
        mvel = cells[("Beam-4", "MVEL", condition)]
        for metric, field in [("FreeGen", "freegen_map"), ("Joint", "joint_map")]:
            result = paired_stats(mvel[field], sft[field], rng)
            significance_rows.append({
                "condition": "Matched Image" if condition == "normal" else "Paired-Image Swap",
                "metric": metric,
                **result,
            })

    adjusted = holm_adjust([float(row["raw_p"]) for row in significance_rows])
    for row, adjusted_p in zip(significance_rows, adjusted):
        row["holm4_p"] = adjusted_p
        row["significant_0p05"] = adjusted_p < 0.05

    write_csv(
        OUTPUT_DIR / "beam4_mvel_vs_sft_significance.csv",
        significance_rows,
    )

    report = [
        "# Qwen3-VL-8B Beam-4 robustness",
        "",
        "## Absolute results",
        "",
        "| Decoding | Method | Condition | Rank | FreeGen | Joint | BLEU | chrF++ |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        report.append(
            "| {decoding} | {method} | {condition} | {Rank_ESCA} | {FreeGen_ESCA} | "
            "{Joint_Success} | {BLEU} | {chrF++} |".format(**row)
        )

    report.extend([
        "",
        "## Beam-4 MVEL versus SFT-only",
        "",
        "| Condition | Metric | Delta (pp) | 95% CI | G/L/T | Raw p | Holm-4 p |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for row in significance_rows:
        report.append(
            "| {condition} | {metric} | {delta_pp:.3f} | "
            "[{ci_low_pp:.3f}, {ci_high_pp:.3f}] | "
            "{gains}/{losses}/{ties} | {raw_p:.6g} | {holm4_p:.6g} |".format(**row)
        )

    report.extend([
        "",
        "Rank is reused from the official teacher-forced evaluation because it is independent of FreeGen decoding.",
        "",
        "All pair-level inference uses the same 456 CoMMuTE pairs.",
    ])

    report_path = OUTPUT_DIR / "beam4_robustness_report.md"
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")

    print("=" * 100)
    print("[BEAM-4 ROBUSTNESS SUMMARY]")
    print("=" * 100)
    for row in summary_rows:
        print(
            row["decoding"],
            row["method"],
            row["condition"],
            "Rank=" + row["Rank_ESCA"],
            "FreeGen=" + row["FreeGen_ESCA"],
            "Joint=" + row["Joint_Success"],
            "BLEU=" + row["BLEU"],
            "chrF++=" + row["chrF++"],
        )

    print()
    print("[SIGNIFICANCE]")
    for row in significance_rows:
        print(
            row["condition"],
            row["metric"],
            f"delta={row['delta_pp']:.3f}",
            f"CI=[{row['ci_low_pp']:.3f}, {row['ci_high_pp']:.3f}]",
            f"G/L/T={row['gains']}/{row['losses']}/{row['ties']}",
            f"raw_p={row['raw_p']:.6g}",
            f"holm4_p={row['holm4_p']:.6g}",
        )

    print()
    print("[OUTPUT]", report_path)


if __name__ == "__main__":
    main()
