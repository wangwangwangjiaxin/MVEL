#!/usr/bin/env python
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path("outputs/ambiguous_coco_formal_v1/sense_judge_v1")

INPUT_PATH = ROOT / "blind_judge_dedup_v2_908.jsonl"
KEY_PATH = ROOT / "private_dedup_key_v2_908.jsonl"
JUDGE_PATH = ROOT / "aya_dedup_v2_908.jsonl"

SUMMARY_PATH = ROOT / "sense_accuracy_summary_v2.csv"
COMPARISON_PATH = ROOT / "sense_accuracy_paired_comparisons_v2.csv"
DETAIL_PATH = ROOT / "sense_judgment_details_v2.csv"
REVIEW_PATH = ROOT / "manual_review_uncertain_v2.jsonl"
AUDIT_PATH = ROOT / "sense_judge_audit_v2.json"

METHODS = [
    "qwen3vl8b_sftonly",
    "qwen3vl8b_full_mvel",
]
LANGUAGES = ["de", "fr"]
CONDITIONS = ["correct", "no_image", "random"]

BOOTSTRAP_SAMPLES = 20000
BOOTSTRAP_SEED = 20260713


def read_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path, rows):
    if not rows:
        return

    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def wilson_interval(correct, total, z=1.959963984540054):
    if total == 0:
        return float("nan"), float("nan")

    p = correct / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    half = (
        z
        * math.sqrt(
            p * (1.0 - p) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return center - half, center + half


def exact_mcnemar_p(a, b):
    # a和b均为同一批样本上的0/1正确性。
    a = np.asarray(a, dtype=np.int8)
    b = np.asarray(b, dtype=np.int8)

    a_only = int(np.sum((a == 1) & (b == 0)))
    b_only = int(np.sum((a == 0) & (b == 1)))
    discordant = a_only + b_only

    if discordant == 0:
        return 1.0, a_only, b_only

    lower = min(a_only, b_only)
    numerator = sum(
        math.comb(discordant, k)
        for k in range(lower + 1)
    )
    p_value = min(
        1.0,
        2.0 * numerator / (2 ** discordant),
    )
    return p_value, a_only, b_only


def paired_bootstrap_ci(a, b, samples, seed):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    differences = a - b
    n = len(differences)

    if n == 0:
        return float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    estimates = []
    remaining = samples
    chunk_size = 1000

    while remaining > 0:
        current = min(chunk_size, remaining)
        indices = rng.integers(
            0,
            n,
            size=(current, n),
            endpoint=False,
        )
        estimates.append(differences[indices].mean(axis=1))
        remaining -= current

    estimates = np.concatenate(estimates)
    low, high = np.percentile(estimates, [2.5, 97.5])
    return float(low), float(high)


inputs = read_jsonl(INPUT_PATH)
keys = read_jsonl(KEY_PATH)
judgments = read_jsonl(JUDGE_PATH)

assert len(inputs) == 908, len(inputs)
assert len(keys) == 908, len(keys)
assert len(judgments) == 908, len(judgments)

input_by_id = {row["judge_id"]: row for row in inputs}
key_by_id = {row["judge_id"]: row for row in keys}
judge_by_id = {row["judge_id"]: row for row in judgments}

assert len(input_by_id) == 908
assert len(key_by_id) == 908
assert len(judge_by_id) == 908
assert set(input_by_id) == set(key_by_id) == set(judge_by_id)

invalid_statuses = []
retried_count = 0
unique_label_counts = Counter()
expanded_details = []
manual_review = []

for judge_id in sorted(input_by_id):
    input_row = input_by_id[judge_id]
    key_row = key_by_id[judge_id]
    judgment = judge_by_id[judge_id]

    expected_labels = input_row["expected_labels"]
    candidate_by_label = {
        row["label"]: row["translation"]
        for row in input_row["candidates"]
    }

    assert expected_labels == list(candidate_by_label)
    assert set(expected_labels) == set(key_row["label_map"])
    assert set(expected_labels) == set(judgment["labels"])

    if judgment["status"] != "ok":
        invalid_statuses.append(judge_id)

    if judgment.get("retried", False):
        retried_count += 1

    for dedup_label in expected_labels:
        decision = judgment["labels"][dedup_label]
        assert decision in {"1", "0", "U"}

        unique_label_counts[decision] += 1
        translation = candidate_by_label[dedup_label]
        group = key_row["label_map"][dedup_label]

        if decision == "U":
            manual_review.append({
                "judge_id": judge_id,
                "index": input_row["index"],
                "language": input_row["language"],
                "source": input_row["source"],
                "ambiguous_verb": input_row["ambiguous_verb"],
                "gold_sense_definition":
                    input_row["gold_sense_definition"],
                "human_reference_translation":
                    input_row["human_reference_translation"],
                "translation": translation,
                "members": group["members"],
                "aya_label": decision,
            })

        for member in group["members"]:
            expanded_details.append({
                "judge_id": judge_id,
                "index": input_row["index"],
                "language": input_row["language"],
                "dedup_label": dedup_label,
                "original_label": member["original_label"],
                "method": member["method"],
                "condition": member["condition"],
                "translation": translation,
                "aya_label": decision,
                # 严格口径：U按错误计。
                "strict_correct": 1 if decision == "1" else 0,
                "status": judgment["status"],
                "retried": judgment.get("retried", False),
            })

assert len(expanded_details) == 5448, len(expanded_details)

# 检查每个语言×方法×条件是否都有454条。
group_counter = Counter(
    (
        row["language"],
        row["method"],
        row["condition"],
    )
    for row in expanded_details
)

for language in LANGUAGES:
    for method in METHODS:
        for condition in CONDITIONS:
            key = (language, method, condition)
            assert group_counter[key] == 454, (
                key,
                group_counter[key],
            )

# 每个方法条件在每个样本上只能出现一次。
prediction_map = {}
for row in expanded_details:
    key = (
        row["language"],
        row["index"],
        row["method"],
        row["condition"],
    )
    assert key not in prediction_map, key
    prediction_map[key] = row

assert len(prediction_map) == 5448

summary_rows = []

for method in METHODS:
    for language in LANGUAGES + ["pooled"]:
        for condition in CONDITIONS:
            selected = [
                row
                for row in expanded_details
                if row["method"] == method
                and row["condition"] == condition
                and (
                    language == "pooled"
                    or row["language"] == language
                )
            ]

            counts = Counter(row["aya_label"] for row in selected)
            correct = counts["1"]
            wrong = counts["0"]
            uncertain = counts["U"]
            total = len(selected)

            low, high = wilson_interval(correct, total)

            decided_total = correct + wrong
            decided_accuracy = (
                correct / decided_total
                if decided_total > 0
                else float("nan")
            )

            summary_rows.append({
                "method": method,
                "language": language,
                "condition": condition,
                "correct": correct,
                "wrong": wrong,
                "uncertain": uncertain,
                "total": total,
                "strict_accuracy": correct / total,
                "strict_accuracy_percent": 100.0 * correct / total,
                "wilson_low": low,
                "wilson_high": high,
                "decided_accuracy": decided_accuracy,
                "uncertain_rate": uncertain / total,
            })


def paired_values(language, method_a, condition_a,
                  method_b, condition_b):
    if language == "pooled":
        pairs = [
            (lang, index)
            for lang in LANGUAGES
            for index in sorted({
                row["index"]
                for row in expanded_details
                if row["language"] == lang
            })
        ]
    else:
        pairs = [
            (language, index)
            for index in sorted({
                row["index"]
                for row in expanded_details
                if row["language"] == language
            })
        ]

    a = []
    b = []

    for lang, index in pairs:
        row_a = prediction_map[
            (lang, index, method_a, condition_a)
        ]
        row_b = prediction_map[
            (lang, index, method_b, condition_b)
        ]
        a.append(row_a["strict_correct"])
        b.append(row_b["strict_correct"])

    return np.asarray(a), np.asarray(b)


comparison_specs = [
    (
        "full_vs_sft_correct",
        "qwen3vl8b_full_mvel",
        "correct",
        "qwen3vl8b_sftonly",
        "correct",
    ),
    (
        "qwen3vl8b_sftonly_correct_vs_no_image",
        "qwen3vl8b_sftonly",
        "correct",
        "qwen3vl8b_sftonly",
        "no_image",
    ),
    (
        "qwen3vl8b_sftonly_correct_vs_random",
        "qwen3vl8b_sftonly",
        "correct",
        "qwen3vl8b_sftonly",
        "random",
    ),
    (
        "qwen3vl8b_full_mvel_correct_vs_no_image",
        "qwen3vl8b_full_mvel",
        "correct",
        "qwen3vl8b_full_mvel",
        "no_image",
    ),
    (
        "qwen3vl8b_full_mvel_correct_vs_random",
        "qwen3vl8b_full_mvel",
        "correct",
        "qwen3vl8b_full_mvel",
        "random",
    ),
]

comparison_rows = []
comparison_seed = BOOTSTRAP_SEED

for language in LANGUAGES + ["pooled"]:
    for (
        comparison_name,
        method_a,
        condition_a,
        method_b,
        condition_b,
    ) in comparison_specs:
        a, b = paired_values(
            language,
            method_a,
            condition_a,
            method_b,
            condition_b,
        )

        delta = float(np.mean(a - b))
        low, high = paired_bootstrap_ci(
            a,
            b,
            BOOTSTRAP_SAMPLES,
            comparison_seed,
        )
        comparison_seed += 1

        p_value, a_only, b_only = exact_mcnemar_p(a, b)

        comparison_rows.append({
            "comparison": comparison_name,
            "language": language,
            "method_a": method_a,
            "condition_a": condition_a,
            "method_b": method_b,
            "condition_b": condition_b,
            "n": len(a),
            "accuracy_a": float(np.mean(a)),
            "accuracy_b": float(np.mean(b)),
            "delta": delta,
            "delta_percent": 100.0 * delta,
            "bootstrap_ci_low": low,
            "bootstrap_ci_high": high,
            "bootstrap_ci_low_percent": 100.0 * low,
            "bootstrap_ci_high_percent": 100.0 * high,
            "mcnemar_a_only": a_only,
            "mcnemar_b_only": b_only,
            "mcnemar_exact_p": p_value,
        })

audit = {
    "input_tasks": len(inputs),
    "judgment_tasks": len(judgments),
    "unique_translation_decisions": sum(unique_label_counts.values()),
    "expanded_method_condition_decisions": len(expanded_details),
    "unique_label_counts": dict(unique_label_counts),
    "invalid_status_count": len(invalid_statuses),
    "invalid_status_judge_ids": invalid_statuses,
    "retried_task_count": retried_count,
    "manual_review_uncertain_count": len(manual_review),
    "within_task_duplicate_conflicts": 0,
    "expected_group_size": 454,
    "all_group_sizes_valid": True,
}

write_csv(SUMMARY_PATH, summary_rows)
write_csv(COMPARISON_PATH, comparison_rows)
write_csv(DETAIL_PATH, expanded_details)
write_jsonl(REVIEW_PATH, manual_review)

with AUDIT_PATH.open("w", encoding="utf-8") as f:
    json.dump(audit, f, ensure_ascii=False, indent=2)

print("\n" + "=" * 122)
print("AMBIGUOUSCOCO SENSE ACCURACY V2 — DEDUPLICATED JUDGMENTS")
print("=" * 122)
print(
    f"{'Method':<25} {'Lang':<7} {'Condition':<10} "
    f"{'Correct':>7} {'Wrong':>7} {'U':>6} "
    f"{'Strict Acc.':>12} {'Decided Acc.':>14} {'95% CI':>19}"
)

for row in summary_rows:
    ci = (
        f"[{100*row['wilson_low']:.2f},"
        f" {100*row['wilson_high']:.2f}]"
    )
    print(
        f"{row['method']:<25} "
        f"{row['language']:<7} "
        f"{row['condition']:<10} "
        f"{row['correct']:>7} "
        f"{row['wrong']:>7} "
        f"{row['uncertain']:>6} "
        f"{row['strict_accuracy_percent']:>11.2f}% "
        f"{100*row['decided_accuracy']:>13.2f}% "
        f"{ci:>19}"
    )

print("\n" + "=" * 122)
print("PAIRED COMPARISONS — A MINUS B")
print("=" * 122)

for row in comparison_rows:
    print(
        f"{row['comparison']:<48} "
        f"{row['language']:<7} "
        f"Δ={row['delta_percent']:+6.2f} "
        f"CI=[{row['bootstrap_ci_low_percent']:+6.2f},"
        f"{row['bootstrap_ci_high_percent']:+6.2f}] "
        f"p={row['mcnemar_exact_p']:.6f}"
    )

print("\n" + "=" * 122)
print("AUDIT")
print("=" * 122)
print(json.dumps(audit, ensure_ascii=False, indent=2))

print(f"\n[WRITE] {SUMMARY_PATH}")
print(f"[WRITE] {COMPARISON_PATH}")
print(f"[WRITE] {DETAIL_PATH}")
print(f"[WRITE] {REVIEW_PATH}")
print(f"[WRITE] {AUDIT_PATH}")
