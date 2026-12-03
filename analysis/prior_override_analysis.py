#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs/direct_prior_override_qwen8_v1"

PRIOR_PATH = (
    ROOT
    / "outputs/posttraining_intervention_v1"
    / "qwen3vl8b_sftonly_ckpt700"
    / "text/commute_rank_details.json"
)

RUNS = {
    ("SFT-only", "matched"): (
        ROOT
        / "outputs/final_test_langstrict_v3"
        / "qwen3vl8b_sftonly_ckpt700_langstrict_v3"
    ),
    ("Fixed PCO", "matched"): (
        ROOT
        / "outputs/final_test_langstrict_v3"
        / "8b_fixed_conflict_lam050_ckpt800_langstrict_v3"
    ),
    ("MVEL", "matched"): (
        ROOT
        / "outputs/final_test_langstrict_v3"
        / "8b_fullpco_lam050_beta015_ckpt800_langstrict_v3"
    ),
    ("SFT-only", "swap"): (
        ROOT
        / "outputs/paired_swap_true_langstrict_v3"
        / "qwen3vl8b_sftonly_ckpt700_swap_true_langstrict_v3"
    ),
    ("Fixed PCO", "swap"): (
        ROOT
        / "outputs/paired_swap_true_langstrict_v3"
        / "qwen3vl8b_fixed_conflict_lam050_ckpt800_swap_true_langstrict_v3"
    ),
    ("MVEL", "swap"): (
        ROOT
        / "outputs/paired_swap_true_langstrict_v3"
        / "qwen3vl8b_fullpco_ckpt800_swap_true_langstrict_v3"
    ),
}

METHODS = ["SFT-only", "Fixed PCO", "MVEL"]
CONDITIONS = ["matched", "swap"]
MODES = ["Rank", "FreeGen"]
CATEGORIES = ["Override", "Retention"]
SUBSETS = ["all_unique_prior", "strong_prior_0p20"]

N_EXPECTED_PAIRS = 456
STRONG_THRESHOLD = 0.20
N_BOOTSTRAP = 20_000
N_PERMUTATIONS = 100_000
RANDOM_SEED = 20260721


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y", "t"}


def read_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                rows.append(json.loads(text))
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Invalid JSONL {path}:{line_no}") from exc
    return rows


def details_list(path: Path) -> list[dict[str, Any]]:
    obj = read_json(path)
    rows = obj.get("details") if isinstance(obj, dict) else obj
    if not isinstance(rows, list):
        raise RuntimeError(f"No details list in {path}")
    rows = [row for row in rows if parse_bool(row.get("swapped_ok", True))]
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"No rows to write: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def candidate_letter(candidate_id: Any) -> str:
    text = str(candidate_id).strip().lower()
    if text in {"a", "cand_a", "candidate_a", "option_a"}:
        return "a"
    if text in {"b", "cand_b", "candidate_b", "option_b"}:
        return "b"
    raise RuntimeError(f"Unrecognized candidate identifier: {candidate_id!r}")


def load_prior() -> dict[str, dict[str, Any]]:
    rows = details_list(PRIOR_PATH)
    if len(rows) != N_EXPECTED_PAIRS:
        raise RuntimeError(
            f"{PRIOR_PATH}: expected {N_EXPECTED_PAIRS} pairs, found {len(rows)}"
        )

    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        pair_id = str(row["pair_id"])
        if pair_id in result:
            raise RuntimeError(f"Duplicate prior pair: {pair_id}")

        margin_a = float(row["margin_a"])
        margin_b = float(row["margin_b"])
        delta_t = abs(margin_a)

        if abs(abs(margin_a) - abs(margin_b)) > 1e-12:
            raise RuntimeError(
                f"{pair_id}: inconsistent text-only margins {margin_a} vs {margin_b}"
            )

        # In CoMMuTE side-a scoring, margin_a = NLL(candidate_b)-NLL(candidate_a).
        # Hence margin_a > 0 means candidate a is preferred, and margin_a < 0 means b.
        if margin_a > 1e-12:
            prior_candidate = "a"
        elif margin_a < -1e-12:
            prior_candidate = "b"
        else:
            prior_candidate = "tie"

        result[pair_id] = {
            "pair_id": pair_id,
            "lang": str(row["lang"]),
            "margin_a": margin_a,
            "margin_b": margin_b,
            "delta_T": delta_t,
            "prior_candidate": prior_candidate,
        }

    return result


def rank_path(run_dir: Path, condition: str) -> Path:
    if condition == "matched":
        corrected = run_dir / "commute_rank_details_swapped_ok456.json"
        original = run_dir / "commute_rank_details.json"
        return corrected if corrected.exists() else original
    return run_dir / "commute_rank_paired_swap_details.json"


def load_rank_sides(run_dir: Path, condition: str) -> dict[str, dict[str, Any]]:
    path = rank_path(run_dir, condition)
    rows = details_list(path)
    if len(rows) != N_EXPECTED_PAIRS:
        raise RuntimeError(f"{path}: expected 456 pairs, found {len(rows)}")

    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        pair_id = str(row["pair_id"])
        if condition == "matched":
            # Slot a contains image a and targets candidate a; slot b analogously.
            result[pair_id] = {
                "a": {
                    "visual_candidate": "a",
                    "success": int(parse_bool(row["ok_a"])),
                },
                "b": {
                    "visual_candidate": "b",
                    "success": int(parse_bool(row["ok_b"])),
                },
            }
        else:
            # Under true swap, slot a contains image b and slot b contains image a.
            # ok_a/ok_b still score the original pre-swap senses, so visual-follow
            # correctness is their logical negation.
            result[pair_id] = {
                "a": {
                    "visual_candidate": "b",
                    "success": int(not parse_bool(row["ok_a"])),
                },
                "b": {
                    "visual_candidate": "a",
                    "success": int(not parse_bool(row["ok_b"])),
                },
            }
    return result


def freegen_path(run_dir: Path, condition: str) -> Path:
    if condition == "matched":
        return run_dir / "formal_metrics/commute_freegen_scored_predictions.jsonl"
    return run_dir / "paired_swap_scored_predictions.jsonl"


def load_freegen_sides(run_dir: Path, condition: str) -> dict[str, dict[str, Any]]:
    path = freegen_path(run_dir, condition)
    rows = read_jsonl(path)
    if len(rows) != N_EXPECTED_PAIRS * 2:
        raise RuntimeError(f"{path}: expected 912 rows, found {len(rows)}")

    result: dict[str, dict[str, Any]] = defaultdict(dict)
    for row in rows:
        pair_id = str(row["pair_id"])
        slot = str(row["image_side"]).strip().lower()
        if slot not in {"a", "b"}:
            raise RuntimeError(f"{path}: invalid image_side={slot!r}")

        if condition == "matched":
            visual_candidate = candidate_letter(row["gold_candidate_id"])
            success = int(parse_bool(row["ok"]))
        else:
            visual_candidate = candidate_letter(
                row.get("swapped_gold_candidate_id", row["gold_candidate_id"])
            )
            gold_candidate = candidate_letter(row["gold_candidate_id"])
            if visual_candidate != gold_candidate:
                raise RuntimeError(
                    f"{pair_id}/{slot}: swapped and gold candidate IDs disagree"
                )
            success = int(parse_bool(row["visual_follow_ok"]))

        if slot in result[pair_id]:
            raise RuntimeError(f"Duplicate FreeGen slot: {pair_id}/{slot}")

        result[pair_id][slot] = {
            "visual_candidate": visual_candidate,
            "success": success,
        }

    if len(result) != N_EXPECTED_PAIRS:
        raise RuntimeError(f"{path}: expected 456 pairs, found {len(result)}")

    invalid = {
        pair_id: sorted(sides)
        for pair_id, sides in result.items()
        if set(sides) != {"a", "b"}
    }
    if invalid:
        raise RuntimeError(f"Missing FreeGen sides: {list(invalid.items())[:10]}")

    return dict(result)


def category_outcomes(
    side_map: dict[str, dict[str, Any]],
    prior: dict[str, dict[str, Any]],
) -> dict[str, dict[str, int]]:
    output: dict[str, dict[str, int]] = {}
    for pair_id, prior_row in prior.items():
        prior_candidate = prior_row["prior_candidate"]
        if prior_candidate == "tie":
            continue

        aligned: list[int] = []
        conflict: list[int] = []
        for slot in ("a", "b"):
            row = side_map[pair_id][slot]
            if row["visual_candidate"] == prior_candidate:
                aligned.append(int(row["success"]))
            else:
                conflict.append(int(row["success"]))

        if len(aligned) != 1 or len(conflict) != 1:
            raise RuntimeError(
                f"{pair_id}: expected one aligned and one conflict side; "
                f"got aligned={aligned}, conflict={conflict}"
            )

        output[pair_id] = {
            "Override": conflict[0],
            "Retention": aligned[0],
        }
    return output


def bootstrap_and_permutation(
    treatment: np.ndarray,
    baseline: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, Any]:
    if treatment.shape != baseline.shape:
        raise RuntimeError("Paired arrays differ in shape")
    if treatment.ndim != 1:
        raise RuntimeError("Paired arrays must be one-dimensional")

    diff = treatment.astype(np.float64) - baseline.astype(np.float64)
    observed = float(diff.mean())

    bootstrap_values = np.empty(N_BOOTSTRAP, dtype=np.float64)
    completed = 0
    while completed < N_BOOTSTRAP:
        chunk = min(2_000, N_BOOTSTRAP - completed)
        indices = rng.integers(0, len(diff), size=(chunk, len(diff)))
        bootstrap_values[completed : completed + chunk] = diff[indices].mean(axis=1)
        completed += chunk

    ci_low, ci_high = np.percentile(bootstrap_values, [2.5, 97.5])

    extreme = 0
    completed = 0
    while completed < N_PERMUTATIONS:
        chunk = min(5_000, N_PERMUTATIONS - completed)
        signs = rng.choice(np.asarray([-1.0, 1.0]), size=(chunk, len(diff)))
        permuted = (signs * diff).mean(axis=1)
        extreme += int(np.sum(np.abs(permuted) >= abs(observed) - 1e-15))
        completed += chunk

    permutation_p = (extreme + 1) / (N_PERMUTATIONS + 1)

    gains = int(np.sum((treatment == 1) & (baseline == 0)))
    losses = int(np.sum((treatment == 0) & (baseline == 1)))
    ties = int(len(diff) - gains - losses)

    # Exact two-sided paired sign test over discordant outcomes.
    discordant = gains + losses
    if discordant == 0:
        exact_p = 1.0
    else:
        smaller = min(gains, losses)
        lower_tail = sum(math.comb(discordant, k) for k in range(smaller + 1))
        exact_p = min(1.0, 2.0 * lower_tail / (2.0 ** discordant))

    return {
        "delta_pp": 100.0 * observed,
        "ci_low_pp": 100.0 * float(ci_low),
        "ci_high_pp": 100.0 * float(ci_high),
        "gains": gains,
        "losses": losses,
        "ties": ties,
        "permutation_p": permutation_p,
        "exact_paired_sign_p": exact_p,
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


def subset_pair_ids(
    prior: dict[str, dict[str, Any]],
    subset: str,
) -> list[str]:
    ids = [
        pair_id
        for pair_id, row in prior.items()
        if row["prior_candidate"] != "tie"
    ]
    if subset == "strong_prior_0p20":
        ids = [
            pair_id
            for pair_id in ids
            if prior[pair_id]["delta_T"] >= STRONG_THRESHOLD
        ]
    return sorted(ids)


def audit_pair_esca(
    rank_sides: dict[str, dict[str, Any]],
    freegen_sides: dict[str, dict[str, Any]],
) -> dict[str, float]:
    pair_ids = sorted(rank_sides)
    if pair_ids != sorted(freegen_sides):
        raise RuntimeError("Rank and FreeGen pair IDs differ")

    rank_pair = []
    freegen_pair = []
    joint_pair = []
    for pair_id in pair_ids:
        rank_ok = int(
            rank_sides[pair_id]["a"]["success"]
            and rank_sides[pair_id]["b"]["success"]
        )
        freegen_ok = int(
            freegen_sides[pair_id]["a"]["success"]
            and freegen_sides[pair_id]["b"]["success"]
        )
        rank_pair.append(rank_ok)
        freegen_pair.append(freegen_ok)
        joint_pair.append(rank_ok and freegen_ok)

    return {
        "Rank_ESCA": 100.0 * float(np.mean(rank_pair)),
        "FreeGen_ESCA": 100.0 * float(np.mean(freegen_pair)),
        "Joint_Success": 100.0 * float(np.mean(joint_pair)),
    }


def format_or(retention: float, override: float) -> str:
    return f"{override:.2f}/{retention:.2f}"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for path in [PRIOR_PATH, *RUNS.values()]:
        if not path.exists():
            raise FileNotFoundError(path)

    prior = load_prior()
    n_ties = sum(row["prior_candidate"] == "tie" for row in prior.values())
    n_unique = N_EXPECTED_PAIRS - n_ties
    n_strong = sum(
        row["prior_candidate"] != "tie" and row["delta_T"] >= STRONG_THRESHOLD
        for row in prior.values()
    )

    print("=" * 100)
    print("[DIRECT PRIOR-CONFLICT OVERRIDE ANALYSIS]")
    print(f"Total pairs: {N_EXPECTED_PAIRS}")
    print(f"Unique text-only prior: {n_unique}")
    print(f"Exact text-only ties excluded from directional analysis: {n_ties}")
    print(f"Strong-prior pairs (delta_T >= {STRONG_THRESHOLD:.2f}): {n_strong}")
    print("=" * 100)

    outcomes: dict[tuple[str, str, str], dict[str, dict[str, int]]] = {}
    aggregate_audit: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []

    for method in METHODS:
        for condition in CONDITIONS:
            run_dir = RUNS[(method, condition)]
            rank_sides = load_rank_sides(run_dir, condition)
            freegen_sides = load_freegen_sides(run_dir, condition)

            aggregate = audit_pair_esca(rank_sides, freegen_sides)
            aggregate_audit.append({
                "method": method,
                "condition": condition,
                **{key: f"{value:.6f}" for key, value in aggregate.items()},
                "run_dir": str(run_dir),
            })

            rank_outcomes = category_outcomes(rank_sides, prior)
            freegen_outcomes = category_outcomes(freegen_sides, prior)
            outcomes[(method, condition, "Rank")] = rank_outcomes
            outcomes[(method, condition, "FreeGen")] = freegen_outcomes

            for pair_id in sorted(rank_outcomes):
                pair_rows.append({
                    "pair_id": pair_id,
                    "lang": prior[pair_id]["lang"],
                    "delta_T": prior[pair_id]["delta_T"],
                    "prior_candidate": prior[pair_id]["prior_candidate"],
                    "method": method,
                    "condition": condition,
                    "rank_override": rank_outcomes[pair_id]["Override"],
                    "rank_retention": rank_outcomes[pair_id]["Retention"],
                    "freegen_override": freegen_outcomes[pair_id]["Override"],
                    "freegen_retention": freegen_outcomes[pair_id]["Retention"],
                })

    write_csv(OUT_DIR / "aggregate_metric_audit.csv", aggregate_audit)
    write_csv(OUT_DIR / "pair_level_direct_prior_override.csv", pair_rows)

    absolute_rows: list[dict[str, Any]] = []
    for subset in SUBSETS:
        pair_ids = subset_pair_ids(prior, subset)
        for condition in CONDITIONS:
            for mode in MODES:
                for method in METHODS:
                    data = outcomes[(method, condition, mode)]
                    override = 100.0 * np.mean(
                        [data[pair_id]["Override"] for pair_id in pair_ids]
                    )
                    retention = 100.0 * np.mean(
                        [data[pair_id]["Retention"] for pair_id in pair_ids]
                    )
                    absolute_rows.append({
                        "subset": subset,
                        "n_pairs": len(pair_ids),
                        "condition": condition,
                        "mode": mode,
                        "method": method,
                        "override_accuracy": f"{override:.6f}",
                        "retention_accuracy": f"{retention:.6f}",
                        "override_minus_retention_pp": f"{override - retention:.6f}",
                    })

    write_csv(OUT_DIR / "direct_prior_override_absolute.csv", absolute_rows)

    rng = np.random.default_rng(RANDOM_SEED)
    comparison_rows: list[dict[str, Any]] = []

    for subset in SUBSETS:
        pair_ids = subset_pair_ids(prior, subset)
        subset_rows: list[dict[str, Any]] = []

        for condition in CONDITIONS:
            for mode in MODES:
                for category in CATEGORIES:
                    treatment_map = outcomes[("MVEL", condition, mode)]
                    treatment = np.asarray(
                        [treatment_map[pair_id][category] for pair_id in pair_ids],
                        dtype=np.int8,
                    )

                    for reference in ["SFT-only", "Fixed PCO"]:
                        baseline_map = outcomes[(reference, condition, mode)]
                        baseline = np.asarray(
                            [baseline_map[pair_id][category] for pair_id in pair_ids],
                            dtype=np.int8,
                        )

                        stats = bootstrap_and_permutation(
                            treatment=treatment,
                            baseline=baseline,
                            rng=rng,
                        )

                        subset_rows.append({
                            "subset": subset,
                            "n_pairs": len(pair_ids),
                            "condition": condition,
                            "mode": mode,
                            "category": category,
                            "comparison": f"MVEL - {reference}",
                            "mvel_accuracy": f"{100.0 * treatment.mean():.6f}",
                            "reference_accuracy": f"{100.0 * baseline.mean():.6f}",
                            **stats,
                        })

        # One conservative Holm family of 16 predeclared directional comparisons
        # within each subset (2 conditions x 2 modes x 2 categories x 2 references).
        adjusted = holm_adjust(
            [float(row["permutation_p"]) for row in subset_rows]
        )
        for row, adjusted_p in zip(subset_rows, adjusted):
            row["holm16_p"] = adjusted_p
            row["significant_0p05"] = adjusted_p < 0.05

        comparison_rows.extend(subset_rows)

    write_csv(OUT_DIR / "direct_prior_override_comparisons.csv", comparison_rows)

    # Compact table for the primary all-unique-prior analysis.
    abs_index = {
        (row["subset"], row["condition"], row["mode"], row["method"]): row
        for row in absolute_rows
    }

    table_rows: list[dict[str, str]] = []
    for condition in CONDITIONS:
        for mode in MODES:
            row = {
                "Condition": "Matched" if condition == "matched" else "Swap",
                "Mode": mode,
            }
            for method in METHODS:
                abs_row = abs_index[("all_unique_prior", condition, mode, method)]
                row[method] = format_or(
                    retention=float(abs_row["retention_accuracy"]),
                    override=float(abs_row["override_accuracy"]),
                )
            table_rows.append(row)

    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Condition & Mode & SFT-only & Fixed PCO & MVEL \\",
        r"\midrule",
    ]
    for row in table_rows:
        tex_lines.append(
            f"{row['Condition']} & {row['Mode']} & "
            f"{row['SFT-only']} & {row['Fixed PCO']} & "
            f"\\textbf{{{row['MVEL']}}} \\\\"
        )
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Direct text-prior override analysis on Qwen3-VL-8B. Each entry reports Override/Retention accuracy (\%). Override evaluates the image side whose target conflicts with the frozen Stage-I text-only preference, while Retention evaluates the aligned side. Exact text-only ties are excluded.}",
        r"\label{tab:direct_prior_override}",
        r"\end{table}",
    ])
    (OUT_DIR / "direct_prior_override_table.tex").write_text(
        "\n".join(tex_lines) + "\n",
        encoding="utf-8",
    )

    primary_comparisons = [
        row
        for row in comparison_rows
        if row["subset"] == "all_unique_prior"
    ]

    report = [
        "# Direct Prior-Conflict Override Analysis",
        "",
        f"- Total CoMMuTE pairs: {N_EXPECTED_PAIRS}",
        f"- Unique Stage-I text-only priors: {n_unique}",
        f"- Exact text-only ties excluded: {n_ties}",
        f"- Strong-prior subset (delta_T >= {STRONG_THRESHOLD:.2f}): {n_strong}",
        "",
        "Each pair contributes one prior-aligned image side and one prior-conflict image side.",
        "Override accuracy measures success on the conflict side; retention accuracy measures success on the aligned side.",
        "",
        "## Primary absolute results (Override / Retention)",
        "",
        "| Condition | Mode | SFT-only | Fixed PCO | MVEL |",
        "|---|---|---:|---:|---:|",
    ]
    for row in table_rows:
        report.append(
            f"| {row['Condition']} | {row['Mode']} | {row['SFT-only']} | "
            f"{row['Fixed PCO']} | {row['MVEL']} |"
        )

    report.extend([
        "",
        "## Primary MVEL comparisons",
        "",
        "| Condition | Mode | Category | Comparison | Delta (pp) | 95% CI | Holm-16 p |",
        "|---|---|---|---|---:|---:|---:|",
    ])
    for row in primary_comparisons:
        report.append(
            f"| {'Matched' if row['condition']=='matched' else 'Swap'} | "
            f"{row['mode']} | {row['category']} | {row['comparison']} | "
            f"{row['delta_pp']:+.3f} | "
            f"[{row['ci_low_pp']:+.3f}, {row['ci_high_pp']:+.3f}] | "
            f"{row['holm16_p']:.6g} |"
        )

    report.extend([
        "",
        "## Interpretation guard",
        "",
        "A strong mechanism-supporting pattern is: higher override accuracy for MVEL, especially relative to Fixed PCO, without a material retention loss. FreeGen override may improve less than Rank override; that outcome is consistent with the paper's remaining decision-to-generation bottleneck.",
    ])

    report_path = OUT_DIR / "direct_prior_override_report.md"
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")

    metadata = {
        "analysis": "direct_prior_override_qwen8_v1",
        "prior_definition": (
            "Stage-I text-only candidate preference from margin_a; "
            "margin_a>0 => candidate a, margin_a<0 => candidate b"
        ),
        "total_pairs": N_EXPECTED_PAIRS,
        "unique_prior_pairs": n_unique,
        "tie_pairs_excluded": n_ties,
        "strong_prior_threshold": STRONG_THRESHOLD,
        "strong_prior_pairs": n_strong,
        "bootstrap_replicates": N_BOOTSTRAP,
        "permutation_replicates": N_PERMUTATIONS,
        "random_seed": RANDOM_SEED,
        "holm_family": (
            "16 predeclared comparisons separately within each subset: "
            "2 conditions x 2 modes x 2 categories x 2 references"
        ),
        "prior_path": str(PRIOR_PATH),
        "run_paths": {
            f"{method}|{condition}": str(path)
            for (method, condition), path in RUNS.items()
        },
    }
    write_json(OUT_DIR / "direct_prior_override_metadata.json", metadata)

    print()
    print("[PRIMARY ABSOLUTE RESULTS: Override / Retention]")
    for row in table_rows:
        print(
            row["Condition"],
            row["Mode"],
            f"SFT={row['SFT-only']}",
            f"Fixed={row['Fixed PCO']}",
            f"MVEL={row['MVEL']}",
        )

    print()
    print("[PRIMARY COMPARISONS]")
    for row in primary_comparisons:
        print(
            row["condition"],
            row["mode"],
            row["category"],
            row["comparison"],
            f"delta={row['delta_pp']:+.3f}",
            f"CI=[{row['ci_low_pp']:+.3f}, {row['ci_high_pp']:+.3f}]",
            f"holm16_p={row['holm16_p']:.6g}",
        )

    print()
    print("[OUTPUT]", report_path)


if __name__ == "__main__":
    main()
