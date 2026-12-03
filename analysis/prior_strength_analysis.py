#!/usr/bin/env python3

import csv
import importlib.util
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = (
    ROOT
    / "outputs"
    / "prior_strength_bucket_qwen8_true_langstrict_v3"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

SCORER_PATH = (
    ROOT / "evaluate/translation_scoring.py"
)

PRIOR_PATH = (
    ROOT
    / "outputs/posttraining_intervention_v1"
    / "qwen3vl8b_sftonly_ckpt700"
    / "text/commute_rank_details.json"
)

NORMAL_RUNS = {
    "Full PCO": (
        ROOT
        / "outputs/final_test_langstrict_v3"
        / "8b_fullpco_lam050_beta015_ckpt800_langstrict_v3"
    ),
    "Fixed Conflict": (
        ROOT
        / "outputs/final_test_langstrict_v3"
        / "8b_fixed_conflict_lam050_ckpt800_langstrict_v3"
    ),
}

SWAP_RUNS = {
    "Full PCO": (
        ROOT
        / "outputs/paired_swap_true_langstrict_v3"
        / "qwen3vl8b_fullpco_ckpt800_swap_true_langstrict_v3"
    ),
    "Fixed Conflict": (
        ROOT
        / "outputs/paired_swap_true_langstrict_v3"
        / "qwen3vl8b_fixed_conflict_lam050_ckpt800_swap_true_langstrict_v3"
    ),
}

METRICS = [
    "rank_ESCA",
    "freegen_ESCA",
    "joint_success",
]

METRIC_LABELS = {
    "rank_ESCA": "Rank ESCA",
    "freegen_ESCA": "FreeGen ESCA",
    "joint_success": "Joint Success",
}

BUCKET_ORDER = ["Low", "Medium", "High"]

N_BOOTSTRAP = 20_000
RANDOM_SEED = 20260712
BOOTSTRAP_CHUNK = 2_000


def parse_bool(value):
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {
        "1", "true", "yes", "y", "t"
    }


def read_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path):
    rows = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()

            if not line:
                continue

            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Invalid JSONL {path}:{line_no}: {exc}"
                )

    return rows


def details_list(path):
    obj = read_json(path)
    rows = obj.get("details") if isinstance(obj, dict) else obj

    if not isinstance(rows, list):
        raise TypeError(f"{path}: no details list")

    rows = [
        row for row in rows
        if parse_bool(row.get("swapped_ok", True))
    ]

    return rows


def load_official_infer():
    spec = importlib.util.spec_from_file_location(
        "scorer94",
        SCORER_PATH,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Cannot import scorer: {SCORER_PATH}"
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module.infer_commute_prediction


INFER_FREEGEN = load_official_infer()


def load_prior():
    rows = details_list(PRIOR_PATH)

    if len(rows) != 456:
        raise RuntimeError(
            f"Prior file: expected 456 pairs, got {len(rows)}"
        )

    output = {}

    for row in rows:
        pair_id = str(row["pair_id"])

        if pair_id in output:
            raise RuntimeError(
                f"Duplicate prior pair: {pair_id}"
            )

        margin_a = abs(float(row["margin_a"]))
        margin_b = abs(float(row["margin_b"]))

        if abs(margin_a - margin_b) > 1e-12:
            raise RuntimeError(
                f"{pair_id}: side prior mismatch "
                f"{margin_a} vs {margin_b}"
            )

        output[pair_id] = {
            "pair_id": pair_id,
            "lang": str(row["lang"]),
            "delta_T": margin_a,
        }

    return output


def load_normal(run_dir):
    corrected = (
        run_dir / "commute_rank_details_swapped_ok456.json"
    )
    original = run_dir / "commute_rank_details.json"
    rank_path = corrected if corrected.exists() else original

    rank_rows = details_list(rank_path)

    if len(rank_rows) != 456:
        raise RuntimeError(
            f"{rank_path}: expected 456 pairs, "
            f"got {len(rank_rows)}"
        )

    free_path = run_dir / "commute_freegen_predictions.jsonl"
    raw_free_rows = read_jsonl(free_path)

    if len(raw_free_rows) != 912:
        raise RuntimeError(
            f"{free_path}: expected 912 rows, "
            f"got {len(raw_free_rows)}"
        )

    rank_map = {
        str(row["pair_id"]): row
        for row in rank_rows
    }

    free_grouped = defaultdict(list)

    for row in raw_free_rows:
        scored = dict(row)
        scored.update(INFER_FREEGEN(row))
        free_grouped[str(row["pair_id"])].append(scored)

    if set(rank_map) != set(free_grouped):
        raise RuntimeError(
            f"{run_dir}: normal Rank/FreeGen IDs differ"
        )

    output = {}

    for pair_id in sorted(rank_map):
        rank = rank_map[pair_id]
        free = free_grouped[pair_id]

        if len(free) != 2:
            raise RuntimeError(
                f"{pair_id}: expected 2 FreeGen rows"
            )

        rank_success = parse_bool(
            rank.get(
                "ESCA",
                parse_bool(rank.get("ok_a"))
                and parse_bool(rank.get("ok_b")),
            )
        )

        free_success = all(
            parse_bool(row["ok"])
            for row in free
        )

        output[pair_id] = {
            "rank_ESCA": int(rank_success),
            "freegen_ESCA": int(free_success),
            "joint_success": int(
                rank_success and free_success
            ),
        }

    return output


def swap_rank_success(row):
    for key in (
        "visual_follow_ESCA",
        "visual_follow_esca",
        "vf_ESCA",
    ):
        if key in row:
            return parse_bool(row[key])

    for key_a, key_b in (
        ("visual_follow_ok_a", "visual_follow_ok_b"),
        ("vf_ok_a", "vf_ok_b"),
    ):
        if key_a in row and key_b in row:
            return (
                parse_bool(row[key_a])
                and parse_bool(row[key_b])
            )

    # In the paired-swap files, ok_a/ok_b evaluate
    # the original sense. Following the counterpart image
    # therefore means both original-sense decisions are false.
    return (
        not parse_bool(row.get("ok_a"))
        and not parse_bool(row.get("ok_b"))
    )


def load_swap(run_dir):
    rank_path = (
        run_dir / "commute_rank_paired_swap_details.json"
    )
    free_path = (
        run_dir / "paired_swap_scored_predictions.jsonl"
    )

    rank_rows = details_list(rank_path)
    free_rows = read_jsonl(free_path)

    if len(rank_rows) != 456:
        raise RuntimeError(
            f"{rank_path}: expected 456 pairs, "
            f"got {len(rank_rows)}"
        )

    if len(free_rows) != 912:
        raise RuntimeError(
            f"{free_path}: expected 912 rows, "
            f"got {len(free_rows)}"
        )

    rank_map = {
        str(row["pair_id"]): row
        for row in rank_rows
    }

    free_grouped = defaultdict(list)

    for row in free_rows:
        free_grouped[str(row["pair_id"])].append(row)

    if set(rank_map) != set(free_grouped):
        raise RuntimeError(
            f"{run_dir}: swap Rank/FreeGen IDs differ"
        )

    output = {}

    for pair_id in sorted(rank_map):
        rank_success = swap_rank_success(
            rank_map[pair_id]
        )

        free = free_grouped[pair_id]

        if len(free) != 2:
            raise RuntimeError(
                f"{pair_id}: expected 2 swap FreeGen rows"
            )

        free_success = all(
            parse_bool(row["visual_follow_ok"])
            for row in free
        )

        output[pair_id] = {
            "rank_ESCA": int(rank_success),
            "freegen_ESCA": int(free_success),
            "joint_success": int(
                rank_success and free_success
            ),
        }

    return output


def percentile_ci(values):
    return tuple(
        float(x)
        for x in np.quantile(values, [0.025, 0.975])
    )


def paired_bootstrap_ci(
    full_values,
    fixed_values,
    rng,
):
    full_values = np.asarray(
        full_values,
        dtype=np.float64,
    )
    fixed_values = np.asarray(
        fixed_values,
        dtype=np.float64,
    )

    if len(full_values) != len(fixed_values):
        raise RuntimeError("Bootstrap arrays differ")

    n = len(full_values)
    chunks = []
    remaining = N_BOOTSTRAP

    while remaining > 0:
        current = min(BOOTSTRAP_CHUNK, remaining)

        indices = rng.integers(
            0,
            n,
            size=(current, n),
        )

        diff = (
            full_values[indices].mean(axis=1)
            - fixed_values[indices].mean(axis=1)
        )

        chunks.append(diff)
        remaining -= current

    return percentile_ci(np.concatenate(chunks))


def independent_high_low_bootstrap(
    high_diff,
    low_diff,
    rng,
):
    high_diff = np.asarray(
        high_diff,
        dtype=np.float64,
    )
    low_diff = np.asarray(
        low_diff,
        dtype=np.float64,
    )

    chunks = []
    remaining = N_BOOTSTRAP

    while remaining > 0:
        current = min(BOOTSTRAP_CHUNK, remaining)

        high_indices = rng.integers(
            0,
            len(high_diff),
            size=(current, len(high_diff)),
        )
        low_indices = rng.integers(
            0,
            len(low_diff),
            size=(current, len(low_diff)),
        )

        contrast = (
            high_diff[high_indices].mean(axis=1)
            - low_diff[low_indices].mean(axis=1)
        )

        chunks.append(contrast)
        remaining -= current

    return percentile_ci(np.concatenate(chunks))


def exact_paired_signflip_p(full_values, fixed_values):
    full_values = np.asarray(
        full_values,
        dtype=np.int64,
    )
    fixed_values = np.asarray(
        fixed_values,
        dtype=np.int64,
    )

    differences = full_values - fixed_values
    wins = int(np.sum(differences > 0))
    losses = int(np.sum(differences < 0))
    discordant = wins + losses

    if discordant == 0:
        return 1.0, wins, losses, len(differences)

    tail = min(wins, losses)

    probability = sum(
        math.comb(discordant, k)
        for k in range(tail + 1)
    ) / (2 ** discordant)

    p_value = min(1.0, 2.0 * probability)
    ties = len(differences) - discordant

    return p_value, wins, losses, ties


def holm_adjust(rows):
    groups = defaultdict(list)

    for index, row in enumerate(rows):
        groups[
            (row["condition"], row["metric"])
        ].append(index)

    for indices in groups.values():
        ordered = sorted(
            indices,
            key=lambda i: rows[i]["p_exact_raw"],
        )

        m = len(ordered)
        running = 0.0

        for position, index in enumerate(ordered):
            raw = rows[index]["p_exact_raw"]
            adjusted = min(
                1.0,
                (m - position) * raw,
            )
            running = max(running, adjusted)
            rows[index]["p_holm"] = running


def sig_label(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


print("=" * 160)
print("LOAD PRIOR STRENGTH")
print("=" * 160)

prior = load_prior()
pair_ids = sorted(prior)

delta_values = np.array(
    [prior[pair_id]["delta_T"] for pair_id in pair_ids],
    dtype=np.float64,
)

q1, q2 = np.quantile(
    delta_values,
    [1 / 3, 2 / 3],
    method="linear",
)

for pair_id in pair_ids:
    delta = prior[pair_id]["delta_T"]

    if delta <= q1:
        bucket = "Low"
    elif delta <= q2:
        bucket = "Medium"
    else:
        bucket = "High"

    prior[pair_id]["bucket"] = bucket

bucket_counts = Counter(
    row["bucket"]
    for row in prior.values()
)

print(f"pairs: {len(prior)}")
print(f"q1: {q1:.8f}")
print(f"q2: {q2:.8f}")
print(f"bucket counts: {dict(bucket_counts)}")

print()
print("LANGUAGE COUNTS BY BUCKET")

for bucket in BUCKET_ORDER:
    counts = Counter(
        row["lang"]
        for row in prior.values()
        if row["bucket"] == bucket
    )
    print(bucket, dict(counts))


print()
print("=" * 160)
print("LOAD FULL AND FIXED RESULTS")
print("=" * 160)

normal = {
    method: load_normal(path)
    for method, path in NORMAL_RUNS.items()
}

swap = {
    method: load_swap(path)
    for method, path in SWAP_RUNS.items()
}

for condition_name, condition_data in (
    ("normal_matched_image", normal),
    ("swap_visual_follow", swap),
):
    for method, data in condition_data.items():
        if set(data) != set(prior):
            raise RuntimeError(
                f"{condition_name}/{method}: "
                "pair IDs differ from prior file"
            )

        print(
            f"[OK] {condition_name} | "
            f"{method} | 456 pairs"
        )


rng = np.random.default_rng(RANDOM_SEED)
result_rows = []
trend_rows = []


print()
print("=" * 160)
print("PRIOR-STRENGTH BUCKET RESULTS")
print("=" * 160)

for condition, data in (
    ("normal_matched_image", normal),
    ("swap_visual_follow", swap),
):
    full = data["Full PCO"]
    fixed = data["Fixed Conflict"]

    print()
    print("-" * 160)
    print(condition)
    print("-" * 160)

    for metric in METRICS:
        bucket_diff_vectors = {}

        print()
        print(METRIC_LABELS[metric])

        for bucket in BUCKET_ORDER:
            ids = [
                pair_id
                for pair_id in pair_ids
                if prior[pair_id]["bucket"] == bucket
            ]

            full_values = np.array(
                [full[pair_id][metric] for pair_id in ids],
                dtype=np.int64,
            )
            fixed_values = np.array(
                [fixed[pair_id][metric] for pair_id in ids],
                dtype=np.int64,
            )

            full_score = float(full_values.mean())
            fixed_score = float(fixed_values.mean())
            difference = full_score - fixed_score

            ci_low, ci_high = paired_bootstrap_ci(
                full_values,
                fixed_values,
                rng,
            )

            p_value, wins, losses, ties = (
                exact_paired_signflip_p(
                    full_values,
                    fixed_values,
                )
            )

            bucket_diff_vectors[bucket] = (
                full_values - fixed_values
            )

            result_rows.append({
                "condition": condition,
                "metric": metric,
                "metric_label": METRIC_LABELS[metric],
                "bucket": bucket,
                "n_pairs": len(ids),
                "delta_T_min": min(
                    prior[x]["delta_T"] for x in ids
                ),
                "delta_T_max": max(
                    prior[x]["delta_T"] for x in ids
                ),
                "full_value": full_score,
                "fixed_value": fixed_score,
                "difference": difference,
                "difference_pp": 100.0 * difference,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "ci_low_pp": 100.0 * ci_low,
                "ci_high_pp": 100.0 * ci_high,
                "p_exact_raw": p_value,
                "p_holm": None,
                "full_win_pairs": wins,
                "fixed_win_pairs": losses,
                "tie_pairs": ties,
            })

            print(
                f"  {bucket:6s} "
                f"n={len(ids):3d}  "
                f"Full={100*full_score:6.2f}%  "
                f"Fixed={100*fixed_score:6.2f}%  "
                f"Δ={100*difference:+6.2f} pp  "
                f"95% CI=[{100*ci_low:+.2f}, "
                f"{100*ci_high:+.2f}]  "
                f"p={p_value:.6f}"
            )

        high_diff = bucket_diff_vectors["High"]
        low_diff = bucket_diff_vectors["Low"]

        high_low = (
            float(high_diff.mean())
            - float(low_diff.mean())
        )

        hl_low, hl_high = independent_high_low_bootstrap(
            high_diff,
            low_diff,
            rng,
        )

        trend_rows.append({
            "condition": condition,
            "metric": metric,
            "metric_label": METRIC_LABELS[metric],
            "low_difference": float(low_diff.mean()),
            "medium_difference": float(
                bucket_diff_vectors["Medium"].mean()
            ),
            "high_difference": float(high_diff.mean()),
            "high_minus_low": high_low,
            "high_minus_low_pp": 100.0 * high_low,
            "high_minus_low_ci_low": hl_low,
            "high_minus_low_ci_high": hl_high,
            "high_minus_low_ci_low_pp": 100.0 * hl_low,
            "high_minus_low_ci_high_pp": 100.0 * hl_high,
            "monotonic_non_decreasing": bool(
                low_diff.mean()
                <= bucket_diff_vectors["Medium"].mean()
                <= high_diff.mean()
            ),
        })

        print(
            f"  High−Low treatment effect: "
            f"{100*high_low:+.2f} pp  "
            f"95% CI=[{100*hl_low:+.2f}, "
            f"{100*hl_high:+.2f}]"
        )


holm_adjust(result_rows)

for row in result_rows:
    row["significance_holm"] = sig_label(
        row["p_holm"]
    )


pair_csv = OUT_DIR / "pair_prior_strength_buckets.csv"
result_csv = OUT_DIR / "bucket_full_vs_fixed_results.csv"
trend_csv = OUT_DIR / "bucket_high_low_trend_results.csv"
json_path = OUT_DIR / "prior_strength_bucket_results.json"
md_path = OUT_DIR / "prior_strength_bucket_report.md"
paper_path = OUT_DIR / "prior_strength_primary_for_paper.txt"


with pair_csv.open(
    "w",
    encoding="utf-8",
    newline="",
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "pair_id",
            "lang",
            "delta_T",
            "bucket",
        ],
    )
    writer.writeheader()

    for pair_id in pair_ids:
        writer.writerow(prior[pair_id])


with result_csv.open(
    "w",
    encoding="utf-8",
    newline="",
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(result_rows[0].keys()),
    )
    writer.writeheader()
    writer.writerows(result_rows)


with trend_csv.open(
    "w",
    encoding="utf-8",
    newline="",
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(trend_rows[0].keys()),
    )
    writer.writeheader()
    writer.writerows(trend_rows)


with json_path.open("w", encoding="utf-8") as f:
    json.dump(
        {
            "protocol": (
                "Qwen3-VL-8B prior-strength tertile "
                "analysis: Full PCO vs Fixed Conflict"
            ),
            "prior_definition": (
                "delta_T = abs(NLL(y_a|T)-NLL(y_b|T)) "
                "= abs(margin_a) from text-only "
                "SFT-only checkpoint-700"
            ),
            "q1": float(q1),
            "q2": float(q2),
            "bucket_counts": dict(bucket_counts),
            "n_bootstrap": N_BOOTSTRAP,
            "holm_scope": (
                "Three prior-strength buckets within "
                "each condition and metric"
            ),
            "bucket_results": result_rows,
            "trend_results": trend_rows,
        },
        f,
        ensure_ascii=False,
        indent=2,
    )


md_lines = [
    "# Qwen3-VL-8B Prior-Strength Bucket Analysis",
    "",
    f"- Low: delta_T <= {q1:.6f}",
    f"- Medium: {q1:.6f} < delta_T <= {q2:.6f}",
    f"- High: delta_T > {q2:.6f}",
    f"- Counts: {dict(bucket_counts)}",
    "",
    "## Full PCO − Fixed Conflict",
    "",
    "| Condition | Metric | Bucket | n | Full | Fixed | Delta (pp) | 95% CI | Exact p | Holm p | Sig. |",
    "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
]

for row in result_rows:
    md_lines.append(
        f"| {row['condition']} "
        f"| {row['metric_label']} "
        f"| {row['bucket']} "
        f"| {row['n_pairs']} "
        f"| {100*row['full_value']:.2f} "
        f"| {100*row['fixed_value']:.2f} "
        f"| {row['difference_pp']:+.2f} "
        f"| [{row['ci_low_pp']:+.2f}, "
        f"{row['ci_high_pp']:+.2f}] "
        f"| {row['p_exact_raw']:.6f} "
        f"| {row['p_holm']:.6f} "
        f"| {row['significance_holm']} |"
    )

md_lines.extend([
    "",
    "## High-minus-Low Treatment-Effect Contrast",
    "",
    "| Condition | Metric | Low Delta | Medium Delta | High Delta | High-Low (pp) | 95% CI | Monotonic |",
    "|---|---|---:|---:|---:|---:|---:|---:|",
])

for row in trend_rows:
    md_lines.append(
        f"| {row['condition']} "
        f"| {row['metric_label']} "
        f"| {100*row['low_difference']:+.2f} "
        f"| {100*row['medium_difference']:+.2f} "
        f"| {100*row['high_difference']:+.2f} "
        f"| {row['high_minus_low_pp']:+.2f} "
        f"| [{row['high_minus_low_ci_low_pp']:+.2f}, "
        f"{row['high_minus_low_ci_high_pp']:+.2f}] "
        f"| {row['monotonic_non_decreasing']} |"
    )

md_path.write_text(
    "\n".join(md_lines) + "\n",
    encoding="utf-8",
)


paper_lines = [
    "=" * 160,
    "PRIOR-STRENGTH PRIMARY RESULTS",
    "=" * 160,
    f"q1={q1:.8f}",
    f"q2={q2:.8f}",
    f"bucket_counts={dict(bucket_counts)}",
]

for condition in (
    "normal_matched_image",
    "swap_visual_follow",
):
    paper_lines.append("")
    paper_lines.append(f"[{condition}]")

    for row in result_rows:
        if row["condition"] != condition:
            continue

        paper_lines.append(
            f"{row['metric_label']} | "
            f"{row['bucket']} | "
            f"n={row['n_pairs']} | "
            f"Full={100*row['full_value']:.2f}% | "
            f"Fixed={100*row['fixed_value']:.2f}% | "
            f"Delta={row['difference_pp']:+.2f} pp | "
            f"95% CI=[{row['ci_low_pp']:+.2f}, "
            f"{row['ci_high_pp']:+.2f}] | "
            f"p_exact={row['p_exact_raw']:.6f} | "
            f"p_Holm={row['p_holm']:.6f} | "
            f"{row['significance_holm']}"
        )

    paper_lines.append("")
    paper_lines.append("High-minus-Low contrasts:")

    for row in trend_rows:
        if row["condition"] != condition:
            continue

        paper_lines.append(
            f"{row['metric_label']} | "
            f"Low={100*row['low_difference']:+.2f} pp | "
            f"Medium={100*row['medium_difference']:+.2f} pp | "
            f"High={100*row['high_difference']:+.2f} pp | "
            f"High-Low={row['high_minus_low_pp']:+.2f} pp | "
            f"95% CI=["
            f"{row['high_minus_low_ci_low_pp']:+.2f}, "
            f"{row['high_minus_low_ci_high_pp']:+.2f}] | "
            f"monotonic={row['monotonic_non_decreasing']}"
        )

paper_path.write_text(
    "\n".join(paper_lines) + "\n",
    encoding="utf-8",
)


print()
print("=" * 160)
print("PRIMARY RESULTS")
print("=" * 160)
print(paper_path.read_text(encoding="utf-8"))

print("=" * 160)
print("[SAVED]")
print("=" * 160)
print(pair_csv)
print(result_csv)
print(trend_csv)
print(json_path)
print(md_path)
print(paper_path)
