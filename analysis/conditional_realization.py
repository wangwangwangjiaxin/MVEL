#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Five-backbone conditional realization analysis for the MVEL paper.

Computes, on the canonical CoMMuTE native evaluation:
  - P(F | R) = Joint / Rank for SFT-only and MVEL
  - 155-cluster bootstrap CIs for each method and their difference
  - 155-cluster method-swap permutation test for the difference
  - Holm correction across the five backbones
  - Four-state distributions:
        Rank=1, FreeGen=1
        Rank=1, FreeGen=0
        Rank=0, FreeGen=1
        Rank=0, FreeGen=0
  - CSV, JSON, Markdown, and LaTeX outputs

The script reuses the canonical file resolution and outcome loaders from:
  analysis/commute_clustered_significance.py
"""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
V6_SCRIPT = ROOT / "analysis/commute_clustered_significance.py"
RESOLVED_JSON = (
    ROOT
    / "outputs/statistics/commute_native_clustered_five_backbones_v6"
    / "resolved_result_files.json"
)
OUT = (
    ROOT
    / "outputs/analysis"
    / "conditional_realization_five_backbones_v1"
)

N_BOOTSTRAP = 20_000
N_PERMUTATION = 100_000
SEED = 20260725

BACKBONES = [
    "Qwen3-VL-4B",
    "Qwen3-VL-8B",
    "InternVL3-8B",
    "Aya-Vision-8B",
    "Gemma-3-12B-IT",
]

STATE_NAMES = [
    "Rank=1 & FreeGen=1",
    "Rank=1 & FreeGen=0",
    "Rank=0 & FreeGen=1",
    "Rank=0 & FreeGen=0",
]


def fail(message: str) -> None:
    raise RuntimeError(message)


def load_module(path: Path, name: str) -> Any:
    if not path.is_file():
        fail(f"Missing module: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        fail(f"Cannot import module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_json(path: Path) -> Any:
    if not path.is_file():
        fail(f"Missing JSON: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        fail(f"No rows to write: {path}")
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def percentile_ci(values: np.ndarray) -> tuple[float, float]:
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def holm_adjust(named_p: dict[str, float]) -> dict[str, float]:
    ordered = sorted(named_p.items(), key=lambda item: item[1])
    m = len(ordered)
    adjusted: dict[str, float] = {}
    running_max = 0.0

    for index, (name, p_value) in enumerate(ordered):
        candidate = min(1.0, (m - index) * p_value)
        running_max = max(running_max, candidate)
        adjusted[name] = running_max

    return adjusted


def safe_ratio(numerator: np.ndarray | float, denominator: np.ndarray | float) -> np.ndarray | float:
    numerator_arr = np.asarray(numerator, dtype=np.float64)
    denominator_arr = np.asarray(denominator, dtype=np.float64)
    result = np.full(np.broadcast_shapes(numerator_arr.shape, denominator_arr.shape), np.nan, dtype=np.float64)
    np.divide(
        numerator_arr,
        denominator_arr,
        out=result,
        where=denominator_arr > 0,
    )
    if result.ndim == 0:
        return float(result)
    return result


def build_cluster_indices(
    pair_ids: list[str],
    pair_to_cluster: dict[str, str],
    cluster_ids: list[str],
) -> list[np.ndarray]:
    pair_index = {pair_id: index for index, pair_id in enumerate(pair_ids)}
    result: list[np.ndarray] = []

    for cluster_id in cluster_ids:
        indices = [
            pair_index[pair_id]
            for pair_id in pair_ids
            if pair_to_cluster[pair_id] == cluster_id
        ]
        if not indices:
            fail(f"Empty cluster: {cluster_id}")
        result.append(np.asarray(indices, dtype=np.int64))

    if sum(len(indices) for indices in result) != len(pair_ids):
        fail("Cluster membership does not cover all canonical pair rows")

    return result


def aggregate_by_cluster(
    values: np.ndarray,
    cluster_indices: list[np.ndarray],
) -> np.ndarray:
    return np.asarray(
        [float(values[indices].sum()) for indices in cluster_indices],
        dtype=np.float64,
    )


def state_matrix(rank: np.ndarray, freegen: np.ndarray) -> np.ndarray:
    return np.column_stack(
        [
            (rank == 1) & (freegen == 1),
            (rank == 1) & (freegen == 0),
            (rank == 0) & (freegen == 1),
            (rank == 0) & (freegen == 0),
        ]
    ).astype(np.float64)


def bootstrap_analysis(
    sft_rank: np.ndarray,
    sft_free: np.ndarray,
    mvel_rank: np.ndarray,
    mvel_free: np.ndarray,
    cluster_indices: list[np.ndarray],
    rng: np.random.Generator,
) -> dict[str, Any]:
    n_clusters = len(cluster_indices)

    sft_joint = sft_rank * sft_free
    mvel_joint = mvel_rank * mvel_free

    sft_rank_c = aggregate_by_cluster(sft_rank, cluster_indices)
    sft_joint_c = aggregate_by_cluster(sft_joint, cluster_indices)
    mvel_rank_c = aggregate_by_cluster(mvel_rank, cluster_indices)
    mvel_joint_c = aggregate_by_cluster(mvel_joint, cluster_indices)

    cluster_sizes = np.asarray(
        [len(indices) for indices in cluster_indices],
        dtype=np.float64,
    )

    sft_states = state_matrix(sft_rank, sft_free)
    mvel_states = state_matrix(mvel_rank, mvel_free)
    sft_state_c = np.vstack(
        [aggregate_by_cluster(sft_states[:, column], cluster_indices) for column in range(4)]
    ).T
    mvel_state_c = np.vstack(
        [aggregate_by_cluster(mvel_states[:, column], cluster_indices) for column in range(4)]
    ).T

    boot_sft_pfr_parts: list[np.ndarray] = []
    boot_mvel_pfr_parts: list[np.ndarray] = []
    boot_delta_parts: list[np.ndarray] = []
    boot_sft_state_parts: list[np.ndarray] = []
    boot_mvel_state_parts: list[np.ndarray] = []
    boot_state_delta_parts: list[np.ndarray] = []

    batch_size = 500
    completed = 0

    while completed < N_BOOTSTRAP:
        size = min(batch_size, N_BOOTSTRAP - completed)
        sampled = rng.integers(0, n_clusters, size=(size, n_clusters))

        sampled_sft_rank = sft_rank_c[sampled].sum(axis=1)
        sampled_sft_joint = sft_joint_c[sampled].sum(axis=1)
        sampled_mvel_rank = mvel_rank_c[sampled].sum(axis=1)
        sampled_mvel_joint = mvel_joint_c[sampled].sum(axis=1)

        sft_pfr = safe_ratio(sampled_sft_joint, sampled_sft_rank)
        mvel_pfr = safe_ratio(sampled_mvel_joint, sampled_mvel_rank)

        sampled_rows = cluster_sizes[sampled].sum(axis=1)
        sampled_sft_states = sft_state_c[sampled].sum(axis=1) / sampled_rows[:, None]
        sampled_mvel_states = mvel_state_c[sampled].sum(axis=1) / sampled_rows[:, None]

        boot_sft_pfr_parts.append(np.asarray(sft_pfr))
        boot_mvel_pfr_parts.append(np.asarray(mvel_pfr))
        boot_delta_parts.append(np.asarray(mvel_pfr) - np.asarray(sft_pfr))
        boot_sft_state_parts.append(sampled_sft_states)
        boot_mvel_state_parts.append(sampled_mvel_states)
        boot_state_delta_parts.append(sampled_mvel_states - sampled_sft_states)

        completed += size

    boot_sft_pfr = np.concatenate(boot_sft_pfr_parts)
    boot_mvel_pfr = np.concatenate(boot_mvel_pfr_parts)
    boot_delta = np.concatenate(boot_delta_parts)
    boot_sft_states = np.vstack(boot_sft_state_parts)
    boot_mvel_states = np.vstack(boot_mvel_state_parts)
    boot_state_delta = np.vstack(boot_state_delta_parts)

    return {
        "cluster_aggregates": {
            "sft_rank": sft_rank_c,
            "sft_joint": sft_joint_c,
            "mvel_rank": mvel_rank_c,
            "mvel_joint": mvel_joint_c,
            "cluster_sizes": cluster_sizes,
        },
        "pfr": {
            "sft_ci": percentile_ci(100.0 * boot_sft_pfr),
            "mvel_ci": percentile_ci(100.0 * boot_mvel_pfr),
            "delta_ci": percentile_ci(100.0 * boot_delta),
        },
        "states": {
            "sft_ci": [
                percentile_ci(100.0 * boot_sft_states[:, index])
                for index in range(4)
            ],
            "mvel_ci": [
                percentile_ci(100.0 * boot_mvel_states[:, index])
                for index in range(4)
            ],
            "delta_ci": [
                percentile_ci(100.0 * boot_state_delta[:, index])
                for index in range(4)
            ],
        },
    }


def permutation_p_value(
    cluster_aggregates: dict[str, np.ndarray],
    observed_delta: float,
    rng: np.random.Generator,
) -> float:
    sft_rank = cluster_aggregates["sft_rank"]
    sft_joint = cluster_aggregates["sft_joint"]
    mvel_rank = cluster_aggregates["mvel_rank"]
    mvel_joint = cluster_aggregates["mvel_joint"]

    rank_difference = mvel_rank - sft_rank
    joint_difference = mvel_joint - sft_joint

    sft_rank_total = float(sft_rank.sum())
    sft_joint_total = float(sft_joint.sum())
    mvel_rank_total = float(mvel_rank.sum())
    mvel_joint_total = float(mvel_joint.sum())

    extreme = 0
    completed = 0
    n_clusters = len(sft_rank)
    batch_size = 1000

    while completed < N_PERMUTATION:
        size = min(batch_size, N_PERMUTATION - completed)
        swap = rng.integers(0, 2, size=(size, n_clusters), dtype=np.int8).astype(np.float64)

        perm_sft_rank = sft_rank_total + swap @ rank_difference
        perm_sft_joint = sft_joint_total + swap @ joint_difference
        perm_mvel_rank = mvel_rank_total - swap @ rank_difference
        perm_mvel_joint = mvel_joint_total - swap @ joint_difference

        perm_sft_pfr = safe_ratio(perm_sft_joint, perm_sft_rank)
        perm_mvel_pfr = safe_ratio(perm_mvel_joint, perm_mvel_rank)
        perm_delta = np.asarray(perm_mvel_pfr) - np.asarray(perm_sft_pfr)

        extreme += int(np.sum(np.abs(perm_delta) >= abs(observed_delta) - 1e-15))
        completed += size

    return float((extreme + 1) / (N_PERMUTATION + 1))


def format_p(value: float) -> str:
    if value < 0.001:
        return f"{value:.2e}"
    return f"{value:.4f}"


def latex_escape(text: str) -> str:
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    v6 = load_module(V6_SCRIPT, "mvel_commute_v6")
    resolved = read_json(RESOLVED_JSON)
    pair_to_cluster, cluster_ids = v6.load_cluster_map()
    pair_ids = sorted(pair_to_cluster)

    if len(pair_ids) != 456:
        fail(f"Expected 456 canonical pair rows, found {len(pair_ids)}")
    if len(cluster_ids) != 155:
        fail(f"Expected 155 clusters, found {len(cluster_ids)}")

    cluster_indices = build_cluster_indices(pair_ids, pair_to_cluster, cluster_ids)

    rng_boot = np.random.default_rng(SEED)
    rng_perm = np.random.default_rng(SEED + 1)

    summary_rows: list[dict[str, Any]] = []
    state_rows: list[dict[str, Any]] = []
    state_delta_rows: list[dict[str, Any]] = []
    json_results: dict[str, Any] = {}
    raw_p_values: dict[str, float] = {}

    for backbone in BACKBONES:
        if backbone not in resolved:
            fail(f"Missing backbone in resolved mapping: {backbone}")

        loaded: dict[str, dict[str, Any]] = {}

        for method in ["SFT", "MVEL"]:
            info = resolved[backbone][method]
            rank = v6.load_rank_outcomes(Path(info["rank_path"]))
            freegen = v6.load_freegen_outcomes(Path(info["free_path"]))

            rank_array = np.asarray([rank[pair_id] for pair_id in pair_ids], dtype=np.float64)
            free_array = np.asarray([freegen[pair_id] for pair_id in pair_ids], dtype=np.float64)
            joint_array = rank_array * free_array

            point = v6.point_metrics(pair_ids, rank, freegen)
            expected = tuple(float(value) for value in info["metrics"])

            if any(abs(a - b) > 1e-9 for a, b in zip(point, expected)):
                fail(
                    f"Point-estimate mismatch for {backbone}/{method}: "
                    f"loaded={point}, resolved={expected}"
                )

            loaded[method] = {
                "rank": rank_array,
                "free": free_array,
                "joint": joint_array,
                "rank_n": int(rank_array.sum()),
                "free_n": int(free_array.sum()),
                "joint_n": int(joint_array.sum()),
                "pfr": float(safe_ratio(joint_array.sum(), rank_array.sum())),
                "states": state_matrix(rank_array, free_array),
                "rank_path": info["rank_path"],
                "free_path": info["free_path"],
            }

        observed_delta = loaded["MVEL"]["pfr"] - loaded["SFT"]["pfr"]

        bootstrap = bootstrap_analysis(
            loaded["SFT"]["rank"],
            loaded["SFT"]["free"],
            loaded["MVEL"]["rank"],
            loaded["MVEL"]["free"],
            cluster_indices,
            rng_boot,
        )

        raw_p = permutation_p_value(
            bootstrap["cluster_aggregates"],
            observed_delta,
            rng_perm,
        )
        raw_p_values[backbone] = raw_p

        summary_rows.append({
            "Backbone": backbone,
            "Pairs": len(pair_ids),
            "Clusters": len(cluster_ids),
            "SFT Rank successes": loaded["SFT"]["rank_n"],
            "SFT Joint successes": loaded["SFT"]["joint_n"],
            "SFT P(F|R) (%)": 100.0 * loaded["SFT"]["pfr"],
            "SFT 95% CI low": bootstrap["pfr"]["sft_ci"][0],
            "SFT 95% CI high": bootstrap["pfr"]["sft_ci"][1],
            "MVEL Rank successes": loaded["MVEL"]["rank_n"],
            "MVEL Joint successes": loaded["MVEL"]["joint_n"],
            "MVEL P(F|R) (%)": 100.0 * loaded["MVEL"]["pfr"],
            "MVEL 95% CI low": bootstrap["pfr"]["mvel_ci"][0],
            "MVEL 95% CI high": bootstrap["pfr"]["mvel_ci"][1],
            "Delta (pp)": 100.0 * observed_delta,
            "Delta 95% CI low": bootstrap["pfr"]["delta_ci"][0],
            "Delta 95% CI high": bootstrap["pfr"]["delta_ci"][1],
            "Permutation raw p": raw_p,
            "Holm p": None,
        })

        backbone_json: dict[str, Any] = {
            "inputs": {
                "SFT": {
                    "rank_path": loaded["SFT"]["rank_path"],
                    "free_path": loaded["SFT"]["free_path"],
                },
                "MVEL": {
                    "rank_path": loaded["MVEL"]["rank_path"],
                    "free_path": loaded["MVEL"]["free_path"],
                },
            },
            "conditional_realization": {
                "SFT": {
                    "rank_successes": loaded["SFT"]["rank_n"],
                    "joint_successes": loaded["SFT"]["joint_n"],
                    "P_F_given_R_percent": 100.0 * loaded["SFT"]["pfr"],
                    "ci95": list(bootstrap["pfr"]["sft_ci"]),
                },
                "MVEL": {
                    "rank_successes": loaded["MVEL"]["rank_n"],
                    "joint_successes": loaded["MVEL"]["joint_n"],
                    "P_F_given_R_percent": 100.0 * loaded["MVEL"]["pfr"],
                    "ci95": list(bootstrap["pfr"]["mvel_ci"]),
                },
                "delta_percentage_points": 100.0 * observed_delta,
                "delta_ci95": list(bootstrap["pfr"]["delta_ci"]),
                "permutation_raw_p": raw_p,
                "holm_p": None,
            },
            "four_states": {},
        }

        for method in ["SFT", "MVEL"]:
            state_counts = loaded[method]["states"].sum(axis=0).astype(int)
            state_percentages = 100.0 * state_counts / len(pair_ids)
            method_ci = bootstrap["states"][method.lower() + "_ci"]

            backbone_json["four_states"][method] = {}

            for index, state_name in enumerate(STATE_NAMES):
                state_rows.append({
                    "Backbone": backbone,
                    "Method": method,
                    "State": state_name,
                    "Count": int(state_counts[index]),
                    "Percent": float(state_percentages[index]),
                    "95% CI low": method_ci[index][0],
                    "95% CI high": method_ci[index][1],
                })
                backbone_json["four_states"][method][state_name] = {
                    "count": int(state_counts[index]),
                    "percent": float(state_percentages[index]),
                    "ci95": list(method_ci[index]),
                }

        sft_state_pct = 100.0 * loaded["SFT"]["states"].mean(axis=0)
        mvel_state_pct = 100.0 * loaded["MVEL"]["states"].mean(axis=0)

        backbone_json["four_state_deltas"] = {}

        for index, state_name in enumerate(STATE_NAMES):
            delta = float(mvel_state_pct[index] - sft_state_pct[index])
            delta_ci = bootstrap["states"]["delta_ci"][index]

            state_delta_rows.append({
                "Backbone": backbone,
                "State": state_name,
                "SFT (%)": float(sft_state_pct[index]),
                "MVEL (%)": float(mvel_state_pct[index]),
                "Delta (pp)": delta,
                "Delta 95% CI low": delta_ci[0],
                "Delta 95% CI high": delta_ci[1],
            })
            backbone_json["four_state_deltas"][state_name] = {
                "SFT_percent": float(sft_state_pct[index]),
                "MVEL_percent": float(mvel_state_pct[index]),
                "delta_percentage_points": delta,
                "delta_ci95": list(delta_ci),
            }

        json_results[backbone] = backbone_json

    holm = holm_adjust(raw_p_values)

    for row in summary_rows:
        row["Holm p"] = holm[row["Backbone"]]
        json_results[row["Backbone"]]["conditional_realization"]["holm_p"] = holm[row["Backbone"]]

    write_csv(OUT / "conditional_realization_summary.csv", summary_rows)
    write_csv(OUT / "four_state_distribution.csv", state_rows)
    write_csv(OUT / "four_state_delta_bootstrap.csv", state_delta_rows)

    audit = {
        "protocol": {
            "evaluation": "CoMMuTE native opposing-image pair evaluation",
            "definition": "P(F|R) = number of pairs with Rank=1 and FreeGen=1 divided by number of pairs with Rank=1",
            "point_estimate_unit": "456 language-specific ambiguity pairs",
            "resampling_unit": "155 source-image clusters",
            "bootstrap_resamples": N_BOOTSTRAP,
            "permutation_method": "independently swap the complete SFT/MVEL outcome vectors within each source-image cluster",
            "permutation_draws": N_PERMUTATION,
            "permutation_test": "two-sided absolute difference in P(F|R)",
            "holm_family": "five backbones for the conditional-realization comparison",
            "seed": SEED,
            "source_script": str(V6_SCRIPT),
            "resolved_file_map": str(RESOLVED_JSON),
        },
        "results": json_results,
    }
    write_json(OUT / "conditional_realization_analysis.json", audit)

    md_lines = [
        "# Conditional realization after visual decision formation",
        "",
        "| Backbone | SFT P(F\\|R) | MVEL P(F\\|R) | Delta (pp) | 95% CI for delta | Raw p | Holm p |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        md_lines.append(
            f"| {row['Backbone']} | "
            f"{row['SFT P(F|R) (%)']:.2f} | "
            f"{row['MVEL P(F|R) (%)']:.2f} | "
            f"{row['Delta (pp)']:+.2f} | "
            f"[{row['Delta 95% CI low']:.2f}, {row['Delta 95% CI high']:.2f}] | "
            f"{format_p(row['Permutation raw p'])} | "
            f"{format_p(row['Holm p'])} |"
        )
    md_lines.extend([
        "",
        "Positive delta means that MVEL increases the probability that FreeGen succeeds conditional on Rank success.",
        "",
    ])
    (OUT / "conditional_realization_table.md").write_text(
        "\n".join(md_lines),
        encoding="utf-8",
    )

    latex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Backbone & SFT & MVEL & $\Delta$ & 95\% CI \\",
        r"\midrule",
    ]
    for row in summary_rows:
        latex_lines.append(
            f"{latex_escape(row['Backbone'])} & "
            f"{row['SFT P(F|R) (%)']:.2f} & "
            f"{row['MVEL P(F|R) (%)']:.2f} & "
            f"{row['Delta (pp)']:+.2f} & "
            f"[{row['Delta 95% CI low']:.2f}, {row['Delta 95% CI high']:.2f}] \\\\"
        )
    latex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Conditional realization rate $P(F\mid R)$ on native CoMMuTE. Confidence intervals are obtained by resampling 155 source--image clusters. Positive $\Delta$ favors MVEL.}",
        r"\label{tab:conditional_realization}",
        r"\end{table}",
        "",
    ])
    (OUT / "conditional_realization_table.tex").write_text(
        "\n".join(latex_lines),
        encoding="utf-8",
    )

    print("=" * 100)
    print("CONDITIONAL REALIZATION SUMMARY")
    print("=" * 100)
    for row in summary_rows:
        print(
            f"{row['Backbone']:<20} "
            f"SFT={row['SFT P(F|R) (%)']:.2f}  "
            f"MVEL={row['MVEL P(F|R) (%)']:.2f}  "
            f"delta={row['Delta (pp)']:+.2f}  "
            f"CI=[{row['Delta 95% CI low']:.2f}, {row['Delta 95% CI high']:.2f}]  "
            f"raw_p={format_p(row['Permutation raw p'])}  "
            f"holm_p={format_p(row['Holm p'])}"
        )

    print("\n[OUTPUT]", OUT)
    for path in sorted(OUT.iterdir()):
        print("  ", path)


if __name__ == "__main__":
    main()
