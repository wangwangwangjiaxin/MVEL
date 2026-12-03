#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

OUT = (
    ROOT
    / "outputs/statistics/"
    / "native_revision_core_analysis_v1"
)

CLUSTER_CSV = (
    ROOT
    / "outputs/audits/"
    / "commute_swap_redundancy_clusters_v1/"
    / "cross_language_source_image_clusters.csv"
)

DATAEFF_PAIR_CSV = (
    ROOT
    / "outputs/"
    / "aaai_matched_seed_dataeff_final_analysis_v2/"
    / "pair_level_outcomes.csv"
)

PRIOR_RANK = (
    ROOT
    / "outputs/posttraining_intervention_v1/"
    / "qwen3vl8b_sftonly_ckpt700/"
    / "text/commute_rank_details.json"
)

N_PAIRS = 456
N_CLUSTERS = 155
BOOTSTRAP_REPS = 20_000
PERMUTATION_REPS = 100_000
BASE_RANDOM_SEED = 20260725

METRICS = ["rank", "freegen", "joint"]
BIN_ORDER = ["Low", "Medium", "High"]
LANG_ORDER = ["de", "fr", "cs"]

MATRIX_TO_RUN = {
    "20260705": "A",
    "20260706": "B",
    "20260707": "C",
}

ACTUAL_STAGE1_SEED = {
    "A": "42",
    "B": "20260706",
    "C": "20260707",
}

ABLATION_PATHS = {
    "SFT-only": {
        "rank": (
            ROOT
            / "outputs/final_test_langstrict_v3/"
            / "qwen3vl8b_sftonly_ckpt700_langstrict_v3/"
            / "commute_rank_details.json"
        ),
        "freegen": (
            ROOT
            / "outputs/final_test_langstrict_v3/"
            / "qwen3vl8b_sftonly_ckpt700_langstrict_v3/"
            / "formal_metrics/"
            / "commute_freegen_scored_predictions.jsonl"
        ),
    },
    "VCR only": {
        "rank": (
            ROOT
            / "outputs/final_test_langstrict_v3/"
            / "8b_gvcr_lam125_ckpt800_langstrict_v3/"
            / "commute_rank_details.json"
        ),
        "freegen": (
            ROOT
            / "outputs/final_test_langstrict_v3/"
            / "8b_gvcr_lam125_ckpt800_langstrict_v3/"
            / "formal_metrics/"
            / "commute_freegen_scored_predictions.jsonl"
        ),
    },
    "PCO only": {
        "rank": (
            ROOT
            / "outputs/final_test_langstrict_v3/"
            / "8b_pco_only_lam050_beta015_ckpt800_langstrict_v3/"
            / "commute_rank_details.json"
        ),
        "freegen": (
            ROOT
            / "outputs/final_test_langstrict_v3/"
            / "8b_pco_only_lam050_beta015_ckpt800_langstrict_v3/"
            / "formal_metrics/"
            / "commute_freegen_scored_predictions.jsonl"
        ),
    },
    "VCR + Fixed PCO": {
        "rank": (
            ROOT
            / "outputs/final_test_langstrict_v3/"
            / "8b_fixed_conflict_lam050_ckpt800_langstrict_v3/"
            / "commute_rank_details.json"
        ),
        "freegen": (
            ROOT
            / "outputs/final_test_langstrict_v3/"
            / "8b_fixed_conflict_lam050_ckpt800_langstrict_v3/"
            / "formal_metrics/"
            / "commute_freegen_scored_predictions.jsonl"
        ),
    },
    "Full MVEL": {
        "rank": (
            ROOT
            / "outputs/final_test_langstrict_v3/"
            / "8b_fullpco_lam050_beta015_ckpt800_langstrict_v3/"
            / "commute_rank_details.json"
        ),
        "freegen": (
            ROOT
            / "outputs/final_test_langstrict_v3/"
            / "8b_fullpco_lam050_beta015_ckpt800_langstrict_v3/"
            / "formal_metrics/"
            / "commute_freegen_scored_predictions.jsonl"
        ),
    },
}

SFT_RUN_PATHS = {
    "A": {
        "rank": (
            ROOT
            / "outputs/final_test_langstrict_v3/"
            / "qwen3vl8b_sftonly_ckpt700_langstrict_v3/"
            / "commute_rank_details.json"
        ),
        "freegen": (
            ROOT
            / "outputs/final_test_langstrict_v3/"
            / "qwen3vl8b_sftonly_ckpt700_langstrict_v3/"
            / "formal_metrics/"
            / "commute_freegen_scored_predictions.jsonl"
        ),
    },
    "B": {
        "rank": (
            ROOT
            / "outputs/final_test_langstrict_v3/"
            / "8b_sftonly_seed20260706_ckpt700_langstrict_v3/"
            / "commute_rank_details.json"
        ),
        "freegen": (
            ROOT
            / "outputs/final_test_langstrict_v3/"
            / "8b_sftonly_seed20260706_ckpt700_langstrict_v3/"
            / "formal_metrics/"
            / "commute_freegen_scored_predictions.jsonl"
        ),
    },
    "C": {
        "rank": (
            ROOT
            / "outputs/final_test_langstrict_v3/"
            / "8b_sftonly_seed20260707_ckpt700_langstrict_v3/"
            / "commute_rank_details.json"
        ),
        "freegen": (
            ROOT
            / "outputs/final_test_langstrict_v3/"
            / "8b_sftonly_seed20260707_ckpt700_langstrict_v3/"
            / "formal_metrics/"
            / "commute_freegen_scored_predictions.jsonl"
        ),
    },
}


def fail(message: str) -> None:
    raise RuntimeError(message)


def stable_seed(text: str) -> int:
    digest = hashlib.sha256(
        f"{BASE_RANDOM_SEED}|{text}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big")


def bool_value(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value

    if isinstance(value, (int, float)) and value in {0, 1}:
        return bool(value)

    if isinstance(value, str):
        normalized = value.strip().lower()

        if normalized in {"true", "1", "yes"}:
            return True

        if normalized in {"false", "0", "no"}:
            return False

    return None


def read_json(path: Path) -> Any:
    if not path.is_file():
        fail(f"Missing JSON file: {path}")

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Invalid JSON: {path}") from exc


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        fail(f"Missing JSONL file: {path}")

    rows: list[dict] = []

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                row = json.loads(line)
            except Exception as exc:
                raise RuntimeError(
                    f"Invalid JSONL row: {path}:{line_number}"
                ) from exc

            if not isinstance(row, dict):
                fail(
                    f"Non-object JSONL row: "
                    f"{path}:{line_number}"
                )

            rows.append(row)

    return rows


def detail_rows(path: Path) -> list[dict]:
    obj = read_json(path)

    if isinstance(obj, list):
        rows = obj

    elif isinstance(obj, dict):
        rows = (
            obj.get("details")
            or obj.get("rows")
            or obj.get("tier2_details")
        )

        if not isinstance(rows, list):
            candidate_lists = [
                value
                for value in obj.values()
                if isinstance(value, list)
                and value
                and all(isinstance(item, dict) for item in value)
            ]

            if len(candidate_lists) == 1:
                rows = candidate_lists[0]

    else:
        rows = None

    if not isinstance(rows, list):
        fail(f"Cannot identify detail rows in {path}")

    return rows


def load_cluster_mapping() -> pd.DataFrame:
    if not CLUSTER_CSV.is_file():
        fail(f"Missing cluster mapping: {CLUSTER_CSV}")

    frame = pd.read_csv(CLUSTER_CSV, dtype=str)

    frame.columns = [
        str(column).strip()
        for column in frame.columns
    ]

    if "pair_id" not in frame.columns:
        fail(
            f"Cluster CSV lacks pair_id; "
            f"columns={list(frame.columns)}"
        )

    frame["pair_id"] = frame["pair_id"].astype(str).str.strip()

    cluster_candidates = [
        column
        for column in frame.columns
        if column != "pair_id"
        and frame[column].notna().all()
        and frame[column].astype(str).nunique() == N_CLUSTERS
    ]

    preferred = [
        column
        for column in cluster_candidates
        if "cluster" in column.lower()
    ]

    if preferred:
        cluster_column = preferred[0]
    elif len(cluster_candidates) == 1:
        cluster_column = cluster_candidates[0]
    else:
        fail(
            "Could not uniquely identify the 155-cluster column. "
            f"Candidates={cluster_candidates}"
        )

    output = frame[["pair_id", cluster_column]].copy()

    output = output.rename(
        columns={cluster_column: "cluster_id"}
    )

    output["cluster_id"] = (
        output["cluster_id"].astype(str).str.strip()
    )

    if output["pair_id"].duplicated().any():
        fail("Duplicate pair_id values in cluster mapping")

    if len(output) != N_PAIRS:
        fail(
            f"Expected {N_PAIRS} cluster rows, "
            f"found {len(output)}"
        )

    if output["cluster_id"].nunique() != N_CLUSTERS:
        fail(
            f"Expected {N_CLUSTERS} clusters, found "
            f"{output['cluster_id'].nunique()}"
        )

    output["lang"] = (
        output["pair_id"]
        .str.extract(r"^commute_pair_([a-z]{2})_")[0]
    )

    if output["lang"].isna().any():
        fail("Could not derive language from some pair_id values")

    print(
        f"[CLUSTER MAP] pair column=pair_id, "
        f"cluster column={cluster_column}, "
        f"pairs={len(output)}, "
        f"clusters={output['cluster_id'].nunique()}"
    )

    return output


def load_rank_map(
    path: Path,
    valid_pair_ids: set[str],
) -> dict[str, int]:
    result: dict[str, int] = {}

    for index, row in enumerate(detail_rows(path)):
        pair_id = str(row.get("pair_id", "")).strip()

        if not pair_id:
            fail(f"Missing pair_id in {path}:{index}")

        if pair_id not in valid_pair_ids:
            continue

        if pair_id in result:
            fail(f"Duplicate Rank pair_id in {path}: {pair_id}")

        success = bool_value(row.get("ESCA"))

        if success is None:
            ok_a = bool_value(row.get("ok_a"))
            ok_b = bool_value(row.get("ok_b"))

            if ok_a is not None and ok_b is not None:
                success = ok_a and ok_b

        if success is None:
            fail(
                f"Cannot determine Rank outcome in {path}; "
                f"keys={sorted(row.keys())}"
            )

        result[pair_id] = int(success)

    missing = valid_pair_ids - set(result)

    if missing:
        fail(
            f"{path} is missing {len(missing)} canonical pairs: "
            f"{sorted(missing)[:10]}"
        )

    if len(result) != N_PAIRS:
        fail(
            f"{path}: expected {N_PAIRS} valid Rank pairs, "
            f"found {len(result)}"
        )

    return result


def load_freegen_map(
    path: Path,
    valid_pair_ids: set[str],
) -> dict[str, int]:
    grouped: dict[str, list[int]] = defaultdict(list)

    for index, row in enumerate(read_jsonl(path)):
        pair_id = str(row.get("pair_id", "")).strip()

        if not pair_id:
            fail(f"Missing pair_id in {path}:{index}")

        if pair_id not in valid_pair_ids:
            continue

        success = bool_value(row.get("ok"))

        if success is None:
            fail(
                f"Missing formally scored `ok` field in "
                f"{path}:{index}"
            )

        grouped[pair_id].append(int(success))

    if set(grouped) != valid_pair_ids:
        missing = valid_pair_ids - set(grouped)
        fail(
            f"{path} lacks {len(missing)} canonical pairs: "
            f"{sorted(missing)[:10]}"
        )

    bad = {
        pair_id: len(values)
        for pair_id, values in grouped.items()
        if len(values) != 2
    }

    if bad:
        fail(
            f"{path} does not have exactly two rows per pair: "
            f"{list(bad.items())[:10]}"
        )

    return {
        pair_id: int(all(values))
        for pair_id, values in grouped.items()
    }


def combine_outcomes(
    rank: Mapping[str, int],
    freegen: Mapping[str, int],
) -> pd.DataFrame:
    if set(rank) != set(freegen):
        fail("Rank and FreeGen pair sets differ")

    rows = []

    for pair_id in sorted(rank):
        rank_value = int(rank[pair_id])
        free_value = int(freegen[pair_id])

        rows.append({
            "pair_id": pair_id,
            "rank": rank_value,
            "freegen": free_value,
            "joint": rank_value * free_value,
        })

    return pd.DataFrame(rows)


def load_method_files(
    rank_path: Path,
    freegen_path: Path,
    valid_pair_ids: set[str],
) -> pd.DataFrame:
    rank = load_rank_map(rank_path, valid_pair_ids)
    freegen = load_freegen_map(
        freegen_path,
        valid_pair_ids,
    )

    return combine_outcomes(rank, freegen)


def verify_pair_frame(
    frame: pd.DataFrame,
    valid_pair_ids: set[str],
    name: str,
) -> None:
    required = {
        "pair_id",
        "rank",
        "freegen",
        "joint",
    }

    missing_columns = required - set(frame.columns)

    if missing_columns:
        fail(
            f"{name} lacks columns: "
            f"{sorted(missing_columns)}"
        )

    if len(frame) != N_PAIRS:
        fail(
            f"{name}: expected {N_PAIRS} rows, "
            f"found {len(frame)}"
        )

    if set(frame["pair_id"]) != valid_pair_ids:
        fail(f"{name}: pair set does not match canonical set")

    expected_joint = (
        frame["rank"].astype(int)
        * frame["freegen"].astype(int)
    )

    if not np.array_equal(
        expected_joint.to_numpy(),
        frame["joint"].astype(int).to_numpy(),
    ):
        fail(f"{name}: joint != rank AND freegen")


def holm_adjust(p_values: Iterable[float]) -> list[float]:
    values = [float(value) for value in p_values]
    count = len(values)
    order = sorted(range(count), key=lambda index: values[index])

    adjusted = [1.0] * count
    running = 0.0

    for rank, index in enumerate(order):
        candidate = min(
            1.0,
            (count - rank) * values[index],
        )

        running = max(running, candidate)
        adjusted[index] = running

    return adjusted


def add_holm(
    frame: pd.DataFrame,
    group_columns: list[str],
    p_column: str = "raw_p",
    output_column: str = "holm_p",
) -> pd.DataFrame:
    result = frame.copy()
    result[output_column] = np.nan

    for _, indices in result.groupby(
        group_columns,
        dropna=False,
    ).groups.items():
        index_list = list(indices)

        adjusted = holm_adjust(
            result.loc[index_list, p_column].tolist()
        )

        result.loc[index_list, output_column] = adjusted

    return result


def clustered_mean_test(
    pair_frame: pd.DataFrame,
    value_column: str,
    cluster_map: pd.DataFrame,
    tag: str,
) -> dict[str, float | int]:
    frame = pair_frame[
        ["pair_id", value_column]
    ].merge(
        cluster_map[["pair_id", "cluster_id"]],
        on="pair_id",
        how="inner",
        validate="one_to_one",
    )

    if frame.empty:
        fail(f"No rows supplied to clustered test: {tag}")

    grouped = (
        frame.groupby("cluster_id")[value_column]
        .agg(["sum", "count"])
        .reset_index()
    )

    cluster_sums = grouped["sum"].to_numpy(
        dtype=np.float64
    )
    cluster_sizes = grouped["count"].to_numpy(
        dtype=np.float64
    )

    observed = (
        float(frame[value_column].mean())
    )

    bootstrap_rng = np.random.default_rng(
        stable_seed(f"bootstrap|{tag}")
    )

    number_of_clusters = len(grouped)

    bootstrap_indices = bootstrap_rng.integers(
        0,
        number_of_clusters,
        size=(BOOTSTRAP_REPS, number_of_clusters),
    )

    bootstrap_numerators = (
        cluster_sums[bootstrap_indices].sum(axis=1)
    )

    bootstrap_denominators = (
        cluster_sizes[bootstrap_indices].sum(axis=1)
    )

    bootstrap_means = (
        bootstrap_numerators
        / bootstrap_denominators
    )

    ci_low, ci_high = np.quantile(
        bootstrap_means,
        [0.025, 0.975],
    )

    permutation_rng = np.random.default_rng(
        stable_seed(f"permutation|{tag}")
    )

    extreme = 0
    completed = 0
    batch_size = 2_000

    while completed < PERMUTATION_REPS:
        current = min(
            batch_size,
            PERMUTATION_REPS - completed,
        )

        signs = permutation_rng.integers(
            0,
            2,
            size=(current, number_of_clusters),
            dtype=np.int8,
        )

        signs = signs * 2 - 1

        permuted = (
            signs.astype(np.float64)
            @ cluster_sums
        ) / float(frame.shape[0])

        extreme += int(
            np.sum(
                np.abs(permuted)
                >= abs(observed) - 1e-15
            )
        )

        completed += current

    p_value = (
        extreme + 1
    ) / (
        PERMUTATION_REPS + 1
    )

    return {
        "n_pairs": int(len(frame)),
        "n_clusters": int(number_of_clusters),
        "delta": observed,
        "delta_pp": 100.0 * observed,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "ci95_low_pp": 100.0 * float(ci_low),
        "ci95_high_pp": 100.0 * float(ci_high),
        "raw_p": float(p_value),
    }


def comparison_frame(
    treatment: pd.DataFrame,
    baseline: pd.DataFrame,
    metric: str,
) -> pd.DataFrame:
    left = treatment[["pair_id", metric]].rename(
        columns={metric: "treatment"}
    )

    right = baseline[["pair_id", metric]].rename(
        columns={metric: "baseline"}
    )

    result = left.merge(
        right,
        on="pair_id",
        how="inner",
        validate="one_to_one",
    )

    result["difference"] = (
        result["treatment"]
        - result["baseline"]
    )

    return result


def point_metrics(
    frame: pd.DataFrame,
) -> dict[str, float]:
    return {
        metric: 100.0 * float(frame[metric].mean())
        for metric in METRICS
    }


def build_ablation(
    cluster_map: pd.DataFrame,
    valid_pair_ids: set[str],
) -> dict[str, pd.DataFrame]:
    print()
    print("=" * 110)
    print("A. SIX-METHOD NATIVE ABLATION")
    print("=" * 110)

    method_frames: dict[str, pd.DataFrame] = {}

    for method, paths in ABLATION_PATHS.items():
        frame = load_method_files(
            paths["rank"],
            paths["freegen"],
            valid_pair_ids,
        )

        verify_pair_frame(
            frame,
            valid_pair_ids,
            method,
        )

        method_frames[method] = frame

    dataeff = pd.read_csv(
        DATAEFF_PAIR_CSV,
        dtype={
            "stage1_seed": str,
            "condition": str,
            "method": str,
            "pair_id": str,
        },
    )

    genreplay = dataeff[
        (dataeff["stage1_seed"].astype(str) == "20260705")
        & (pd.to_numeric(
            dataeff["k"],
            errors="coerce",
        ) == 0)
        & (
            dataeff["method"]
            .astype(str)
            .str.lower()
            == "genreplay"
        )
        & (
            dataeff["condition"]
            .astype(str)
            .str.lower()
            == "normal"
        )
    ][
        [
            "pair_id",
            "rank",
            "freegen",
            "joint",
        ]
    ].copy()

    for metric in METRICS:
        genreplay[metric] = (
            pd.to_numeric(
                genreplay[metric],
                errors="raise",
            ).astype(int)
        )

    verify_pair_frame(
        genreplay,
        valid_pair_ids,
        "GenReplay",
    )

    method_frames["GenReplay"] = genreplay

    method_order = [
        "SFT-only",
        "GenReplay",
        "VCR only",
        "PCO only",
        "VCR + Fixed PCO",
        "Full MVEL",
    ]

    point_rows = []

    for method in method_order:
        metrics = point_metrics(method_frames[method])

        row = {
            "method": method,
            **metrics,
        }

        point_rows.append(row)

        print(
            f"{method:<20} "
            f"Rank={metrics['rank']:6.2f}  "
            f"FreeGen={metrics['freegen']:6.2f}  "
            f"Joint={metrics['joint']:6.2f}"
        )

    points = pd.DataFrame(point_rows)

    vs_sft_rows = []

    for treatment_name in method_order[1:]:
        for metric in METRICS:
            pair_diff = comparison_frame(
                method_frames[treatment_name],
                method_frames["SFT-only"],
                metric,
            )

            stats = clustered_mean_test(
                pair_diff.rename(
                    columns={"difference": "value"}
                ),
                "value",
                cluster_map,
                (
                    f"ablation_vs_sft|"
                    f"{treatment_name}|{metric}"
                ),
            )

            vs_sft_rows.append({
                "family": "method_vs_sft",
                "treatment": treatment_name,
                "baseline": "SFT-only",
                "metric": metric,
                "baseline_score": (
                    100.0
                    * method_frames["SFT-only"][metric].mean()
                ),
                "treatment_score": (
                    100.0
                    * method_frames[treatment_name][metric].mean()
                ),
                **stats,
            })

    vs_sft = add_holm(
        pd.DataFrame(vs_sft_rows),
        ["metric"],
    )

    full_rows = []

    for baseline_name in [
        "GenReplay",
        "VCR only",
        "PCO only",
        "VCR + Fixed PCO",
    ]:
        for metric in METRICS:
            pair_diff = comparison_frame(
                method_frames["Full MVEL"],
                method_frames[baseline_name],
                metric,
            )

            stats = clustered_mean_test(
                pair_diff.rename(
                    columns={"difference": "value"}
                ),
                "value",
                cluster_map,
                (
                    f"full_vs_ablation|"
                    f"{baseline_name}|{metric}"
                ),
            )

            full_rows.append({
                "family": "full_vs_ablation",
                "treatment": "Full MVEL",
                "baseline": baseline_name,
                "metric": metric,
                "baseline_score": (
                    100.0
                    * method_frames[baseline_name][metric].mean()
                ),
                "treatment_score": (
                    100.0
                    * method_frames["Full MVEL"][metric].mean()
                ),
                **stats,
            })

    full_vs_ablation = add_holm(
        pd.DataFrame(full_rows),
        ["metric"],
    )

    pair_rows = []

    for method in method_order:
        part = method_frames[method].copy()
        part.insert(0, "method", method)
        pair_rows.append(part)

    all_pairs = pd.concat(
        pair_rows,
        ignore_index=True,
    )

    points.to_csv(
        OUT / "ablation_native_points.csv",
        index=False,
    )

    vs_sft.to_csv(
        OUT / "ablation_native_vs_sft_clustered.csv",
        index=False,
    )

    full_vs_ablation.to_csv(
        OUT / "ablation_full_vs_components_clustered.csv",
        index=False,
    )

    all_pairs.to_csv(
        OUT / "ablation_native_pair_outcomes.csv",
        index=False,
    )

    return {
        "points": points,
        "vs_sft": vs_sft,
        "full_vs_ablation": full_vs_ablation,
        "method_frames": method_frames,
    }


def build_data_efficiency(
    cluster_map: pd.DataFrame,
    valid_pair_ids: set[str],
) -> dict[str, pd.DataFrame]:
    print()
    print("=" * 110)
    print("B. THREE-INITIALIZATION NATIVE DATA EFFICIENCY")
    print("=" * 110)

    matrix = pd.read_csv(
        DATAEFF_PAIR_CSV,
        dtype={
            "stage1_seed": str,
            "condition": str,
            "method": str,
            "pair_id": str,
        },
    )

    matrix = matrix[
        matrix["condition"].astype(str).str.lower()
        == "normal"
    ].copy()

    for metric in METRICS:
        matrix[metric] = pd.to_numeric(
            matrix[metric],
            errors="raise",
        ).astype(int)

    states: dict[tuple[str, str], pd.DataFrame] = {}

    for matrix_label, run in MATRIX_TO_RUN.items():
        for k in [0, 32, 64, 124]:
            part = matrix[
                (
                    matrix["stage1_seed"].astype(str)
                    == matrix_label
                )
                & (
                    pd.to_numeric(
                        matrix["k"],
                        errors="coerce",
                    )
                    == k
                )
            ][
                [
                    "pair_id",
                    "rank",
                    "freegen",
                    "joint",
                ]
            ].copy()

            setting = f"K{k}"

            verify_pair_frame(
                part,
                valid_pair_ids,
                f"Run {run} {setting}",
            )

            states[(run, setting)] = part

        sft = load_method_files(
            SFT_RUN_PATHS[run]["rank"],
            SFT_RUN_PATHS[run]["freegen"],
            valid_pair_ids,
        )

        verify_pair_frame(
            sft,
            valid_pair_ids,
            f"Run {run} Stage-I SFT",
        )

        states[(run, "Stage-I SFT")] = sft

    per_run_rows = []

    setting_order = [
        "Stage-I SFT",
        "K0",
        "K32",
        "K64",
        "K124",
    ]

    for run in ["A", "B", "C"]:
        for setting in setting_order:
            frame = states[(run, setting)]

            row = {
                "run": run,
                "matrix_label": {
                    "A": "20260705",
                    "B": "20260706",
                    "C": "20260707",
                }[run],
                "actual_stage1_seed": (
                    ACTUAL_STAGE1_SEED[run]
                ),
                "setting": setting,
            }

            row.update(point_metrics(frame))
            per_run_rows.append(row)

    per_run = pd.DataFrame(per_run_rows)

    mean_rows = []

    for setting in setting_order:
        part = per_run[
            per_run["setting"] == setting
        ]

        row: dict[str, Any] = {
            "setting": setting,
            "n_runs": len(part),
        }

        for metric in METRICS:
            row[f"{metric}_mean"] = (
                float(part[metric].mean())
            )

            row[f"{metric}_sample_sd"] = (
                float(part[metric].std(ddof=1))
            )

        mean_rows.append(row)

    mean_sd = pd.DataFrame(mean_rows)

    print(mean_sd.to_string(index=False))

    comparison_families = {
        "K124_vs_K0": ("K124", "K0"),
        "K124_vs_SFT": ("K124", "Stage-I SFT"),
        "K32_vs_SFT": ("K32", "Stage-I SFT"),
        "K64_vs_SFT": ("K64", "Stage-I SFT"),
    }

    test_rows = []

    for family, (
        treatment_setting,
        baseline_setting,
    ) in comparison_families.items():
        for run in ["A", "B", "C"]:
            for metric in METRICS:
                treatment = states[
                    (run, treatment_setting)
                ]

                baseline = states[
                    (run, baseline_setting)
                ]

                pair_diff = comparison_frame(
                    treatment,
                    baseline,
                    metric,
                )

                stats = clustered_mean_test(
                    pair_diff.rename(
                        columns={"difference": "value"}
                    ),
                    "value",
                    cluster_map,
                    (
                        f"dataeff|{family}|"
                        f"{run}|{metric}"
                    ),
                )

                test_rows.append({
                    "family": family,
                    "run": run,
                    "matrix_label": {
                        "A": "20260705",
                        "B": "20260706",
                        "C": "20260707",
                    }[run],
                    "actual_stage1_seed": (
                        ACTUAL_STAGE1_SEED[run]
                    ),
                    "treatment": treatment_setting,
                    "baseline": baseline_setting,
                    "metric": metric,
                    "baseline_score": (
                        100.0 * baseline[metric].mean()
                    ),
                    "treatment_score": (
                        100.0 * treatment[metric].mean()
                    ),
                    **stats,
                })

    tests = add_holm(
        pd.DataFrame(test_rows),
        ["family"],
    )

    mean_index = mean_sd.set_index("setting")

    recovery_rows = []

    for metric in METRICS:
        k0 = float(
            mean_index.loc["K0", f"{metric}_mean"]
        )

        k64 = float(
            mean_index.loc["K64", f"{metric}_mean"]
        )

        k124 = float(
            mean_index.loc["K124", f"{metric}_mean"]
        )

        denominator = k124 - k0

        recovery = (
            float("nan")
            if denominator == 0
            else 100.0 * (k64 - k0) / denominator
        )

        recovery_rows.append({
            "metric": metric,
            "K0": k0,
            "K64": k64,
            "K124": k124,
            "full_gain_over_K0": denominator,
            "K64_gain_over_K0": k64 - k0,
            "K64_recovery_percent": recovery,
        })

    recovery = pd.DataFrame(recovery_rows)

    print()
    print("K64 recovery relative to K0 -> K124:")
    print(recovery.to_string(index=False))

    pair_output_rows = []

    for (run, setting), frame in states.items():
        part = frame.copy()

        part.insert(
            0,
            "actual_stage1_seed",
            ACTUAL_STAGE1_SEED[run],
        )

        part.insert(0, "setting", setting)
        part.insert(0, "run", run)

        pair_output_rows.append(part)

    pair_output = pd.concat(
        pair_output_rows,
        ignore_index=True,
    )

    per_run.to_csv(
        OUT / "dataeff_native_points_per_run.csv",
        index=False,
    )

    mean_sd.to_csv(
        OUT / "dataeff_native_mean_sample_sd.csv",
        index=False,
    )

    tests.to_csv(
        OUT / "dataeff_native_clustered_comparisons.csv",
        index=False,
    )

    recovery.to_csv(
        OUT / "dataeff_native_k64_recovery.csv",
        index=False,
    )

    pair_output.to_csv(
        OUT / "dataeff_native_pair_outcomes.csv",
        index=False,
    )

    figure_settings = [
        "Stage-I SFT",
        "K0",
        "K32",
        "K64",
        "K124",
    ]

    x = np.arange(len(figure_settings))

    figure, axis = plt.subplots(figsize=(6.8, 4.5))

    labels = {
        "rank": "Rank",
        "freegen": "FreeGen",
        "joint": "Joint",
    }

    for metric in METRICS:
        values = [
            float(
                mean_index.loc[
                    setting,
                    f"{metric}_mean",
                ]
            )
            for setting in figure_settings
        ]

        errors = [
            float(
                mean_index.loc[
                    setting,
                    f"{metric}_sample_sd",
                ]
            )
            for setting in figure_settings
        ]

        axis.errorbar(
            x,
            values,
            yerr=errors,
            marker="o",
            linewidth=1.6,
            capsize=3,
            label=labels[metric],
        )

    axis.set_xticks(x)

    axis.set_xticklabels(
        [
            "SFT",
            "K=0",
            "K=32",
            "K=64",
            "K=124",
        ]
    )

    axis.set_ylabel("Pair-level accuracy (%)")
    axis.set_xlabel("Number of calibration pairs")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    figure.tight_layout()

    figure.savefig(
        OUT / "native_data_efficiency_errorbars.pdf",
        bbox_inches="tight",
    )

    figure.savefig(
        OUT / "native_data_efficiency_errorbars.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(figure)

    return {
        "per_run": per_run,
        "mean_sd": mean_sd,
        "tests": tests,
        "recovery": recovery,
    }


def derive_prior_strength(
    valid_pair_ids: set[str],
) -> pd.DataFrame:
    rows = []

    for index, row in enumerate(detail_rows(PRIOR_RANK)):
        pair_id = str(row.get("pair_id", "")).strip()

        if not pair_id or pair_id not in valid_pair_ids:
            continue

        margin_a = row.get("margin_a")
        margin_b = row.get("margin_b")

        if margin_a is None or margin_b is None:
            fail(
                f"Missing margin_a/margin_b in "
                f"{PRIOR_RANK}:{index}"
            )

        delta_a = abs(float(margin_a))
        delta_b = abs(float(margin_b))

        if not math.isclose(
            delta_a,
            delta_b,
            rel_tol=0.0,
            abs_tol=1e-7,
        ):
            fail(
                f"Text-only strengths differ for {pair_id}: "
                f"{delta_a} vs {delta_b}"
            )

        delta = 0.5 * (delta_a + delta_b)

        if delta <= 0.47916667 + 1e-10:
            prior_bin = "Low"

        elif delta <= 1.10156250 + 1e-10:
            prior_bin = "Medium"

        else:
            prior_bin = "High"

        language = pair_id.split("_")[2]

        rows.append({
            "pair_id": pair_id,
            "lang": language,
            "delta_t": delta,
            "prior_bin": prior_bin,
        })

    frame = pd.DataFrame(rows)

    if len(frame) != N_PAIRS:
        fail(
            f"Expected {N_PAIRS} prior rows, "
            f"found {len(frame)}"
        )

    if frame["pair_id"].duplicated().any():
        fail("Duplicate pair_id in prior-strength data")

    counts = (
        frame["prior_bin"]
        .value_counts()
        .reindex(BIN_ORDER)
        .to_dict()
    )

    expected = {
        "Low": 152,
        "Medium": 156,
        "High": 148,
    }

    if counts != expected:
        fail(
            f"Prior-bin counts do not match frozen protocol: "
            f"got={counts}, expected={expected}"
        )

    language_counts = pd.crosstab(
        frame["prior_bin"],
        frame["lang"],
    ).reindex(
        index=BIN_ORDER,
        columns=LANG_ORDER,
        fill_value=0,
    )

    print()
    print("[PRIOR BIN COUNTS]")
    print(language_counts)
    print(f"Total: {counts}")

    return frame


def clustered_contrast_test(
    pair_frame: pd.DataFrame,
    value_column: str,
    group_column: str,
    high_value: str,
    low_value: str,
    cluster_map: pd.DataFrame,
    tag: str,
    equal_language_weight: bool = False,
) -> dict[str, float | int]:
    frame = pair_frame.merge(
        cluster_map[
            ["pair_id", "cluster_id", "lang"]
        ],
        on="pair_id",
        how="inner",
        validate="one_to_one",
        suffixes=("", "_cluster"),
    )

    if "lang_cluster" in frame.columns:
        if "lang" in frame.columns:
            if not (
                frame["lang"].astype(str)
                == frame["lang_cluster"].astype(str)
            ).all():
                fail(f"Language mismatch in {tag}")
        else:
            frame["lang"] = frame["lang_cluster"]

    all_cluster_ids = sorted(
        cluster_map["cluster_id"].unique()
    )

    cluster_index = {
        cluster_id: index
        for index, cluster_id
        in enumerate(all_cluster_ids)
    }

    number_of_clusters = len(all_cluster_ids)

    if equal_language_weight:
        languages = LANG_ORDER

        high_sums = np.zeros(
            (len(languages), number_of_clusters),
            dtype=np.float64,
        )

        low_sums = np.zeros_like(high_sums)
        high_sizes = np.zeros_like(high_sums)
        low_sizes = np.zeros_like(high_sums)

        for language_index, language in enumerate(languages):
            language_part = frame[
                frame["lang"] == language
            ]

            for row in language_part.itertuples():
                cluster_position = cluster_index[
                    row.cluster_id
                ]

                if getattr(row, group_column) == high_value:
                    high_sums[
                        language_index,
                        cluster_position,
                    ] += float(getattr(row, value_column))

                    high_sizes[
                        language_index,
                        cluster_position,
                    ] += 1

                elif getattr(row, group_column) == low_value:
                    low_sums[
                        language_index,
                        cluster_position,
                    ] += float(getattr(row, value_column))

                    low_sizes[
                        language_index,
                        cluster_position,
                    ] += 1

        high_total_sizes = high_sizes.sum(axis=1)
        low_total_sizes = low_sizes.sum(axis=1)

        if np.any(high_total_sizes == 0) or np.any(
            low_total_sizes == 0
        ):
            fail(f"Empty language/bin cell in {tag}")

        observed_by_language = (
            high_sums.sum(axis=1) / high_total_sizes
            - low_sums.sum(axis=1) / low_total_sizes
        )

        observed = float(observed_by_language.mean())

        bootstrap_rng = np.random.default_rng(
            stable_seed(f"bootstrap|{tag}")
        )

        bootstrap_indices = bootstrap_rng.integers(
            0,
            number_of_clusters,
            size=(BOOTSTRAP_REPS, number_of_clusters),
        )

        bootstrap_values = np.empty(
            BOOTSTRAP_REPS,
            dtype=np.float64,
        )

        for replicate in range(BOOTSTRAP_REPS):
            indices = bootstrap_indices[replicate]

            language_contrasts = []

            for language_index in range(len(languages)):
                high_denominator = (
                    high_sizes[
                        language_index,
                        indices,
                    ].sum()
                )

                low_denominator = (
                    low_sizes[
                        language_index,
                        indices,
                    ].sum()
                )

                if (
                    high_denominator == 0
                    or low_denominator == 0
                ):
                    language_contrasts = []
                    break

                high_mean = (
                    high_sums[
                        language_index,
                        indices,
                    ].sum()
                    / high_denominator
                )

                low_mean = (
                    low_sums[
                        language_index,
                        indices,
                    ].sum()
                    / low_denominator
                )

                language_contrasts.append(
                    high_mean - low_mean
                )

            bootstrap_values[replicate] = (
                np.nan
                if not language_contrasts
                else float(np.mean(language_contrasts))
            )

        bootstrap_values = bootstrap_values[
            np.isfinite(bootstrap_values)
        ]

        if len(bootstrap_values) < BOOTSTRAP_REPS * 0.99:
            fail(
                f"Too many invalid bootstrap replicates in {tag}"
            )

        ci_low, ci_high = np.quantile(
            bootstrap_values,
            [0.025, 0.975],
        )

        cluster_contributions = np.zeros(
            number_of_clusters,
            dtype=np.float64,
        )

        for language_index in range(len(languages)):
            cluster_contributions += (
                high_sums[language_index]
                / high_total_sizes[language_index]
                - low_sums[language_index]
                / low_total_sizes[language_index]
            ) / len(languages)

    else:
        high_sums = np.zeros(
            number_of_clusters,
            dtype=np.float64,
        )

        low_sums = np.zeros_like(high_sums)
        high_sizes = np.zeros_like(high_sums)
        low_sizes = np.zeros_like(high_sums)

        for row in frame.itertuples():
            cluster_position = cluster_index[
                row.cluster_id
            ]

            group_value = getattr(row, group_column)
            value = float(getattr(row, value_column))

            if group_value == high_value:
                high_sums[cluster_position] += value
                high_sizes[cluster_position] += 1

            elif group_value == low_value:
                low_sums[cluster_position] += value
                low_sizes[cluster_position] += 1

        high_total_size = high_sizes.sum()
        low_total_size = low_sizes.sum()

        if high_total_size == 0 or low_total_size == 0:
            fail(f"Empty contrast group in {tag}")

        observed = float(
            high_sums.sum() / high_total_size
            - low_sums.sum() / low_total_size
        )

        bootstrap_rng = np.random.default_rng(
            stable_seed(f"bootstrap|{tag}")
        )

        bootstrap_indices = bootstrap_rng.integers(
            0,
            number_of_clusters,
            size=(BOOTSTRAP_REPS, number_of_clusters),
        )

        high_numerators = (
            high_sums[bootstrap_indices].sum(axis=1)
        )

        low_numerators = (
            low_sums[bootstrap_indices].sum(axis=1)
        )

        high_denominators = (
            high_sizes[bootstrap_indices].sum(axis=1)
        )

        low_denominators = (
            low_sizes[bootstrap_indices].sum(axis=1)
        )

        valid = (
            (high_denominators > 0)
            & (low_denominators > 0)
        )

        bootstrap_values = (
            high_numerators[valid]
            / high_denominators[valid]
            - low_numerators[valid]
            / low_denominators[valid]
        )

        ci_low, ci_high = np.quantile(
            bootstrap_values,
            [0.025, 0.975],
        )

        cluster_contributions = (
            high_sums / high_total_size
            - low_sums / low_total_size
        )

    permutation_rng = np.random.default_rng(
        stable_seed(f"permutation|{tag}")
    )

    extreme = 0
    completed = 0
    batch_size = 2_000

    while completed < PERMUTATION_REPS:
        current = min(
            batch_size,
            PERMUTATION_REPS - completed,
        )

        signs = permutation_rng.integers(
            0,
            2,
            size=(current, number_of_clusters),
            dtype=np.int8,
        )

        signs = signs * 2 - 1

        permuted = (
            signs.astype(np.float64)
            @ cluster_contributions
        )

        extreme += int(
            np.sum(
                np.abs(permuted)
                >= abs(observed) - 1e-15
            )
        )

        completed += current

    p_value = (
        extreme + 1
    ) / (
        PERMUTATION_REPS + 1
    )

    return {
        "delta": observed,
        "delta_pp": 100.0 * observed,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "ci95_low_pp": 100.0 * float(ci_low),
        "ci95_high_pp": 100.0 * float(ci_high),
        "raw_p": float(p_value),
        "n_clusters": number_of_clusters,
    }


def build_prior_strength(
    cluster_map: pd.DataFrame,
    valid_pair_ids: set[str],
    ablation: dict[str, Any],
) -> dict[str, pd.DataFrame]:
    print()
    print("=" * 110)
    print("C. NATIVE TEXT-PRIOR-STRENGTH ANALYSIS")
    print("=" * 110)

    prior = derive_prior_strength(valid_pair_ids)

    full = ablation["method_frames"]["Full MVEL"]
    fixed = ablation["method_frames"][
        "VCR + Fixed PCO"
    ]

    merged = prior.merge(
        full.rename(
            columns={
                "rank": "full_rank",
                "freegen": "full_freegen",
                "joint": "full_joint",
            }
        ),
        on="pair_id",
        how="inner",
        validate="one_to_one",
    ).merge(
        fixed.rename(
            columns={
                "rank": "fixed_rank",
                "freegen": "fixed_freegen",
                "joint": "fixed_joint",
            }
        ),
        on="pair_id",
        how="inner",
        validate="one_to_one",
    )

    for metric in METRICS:
        merged[f"difference_{metric}"] = (
            merged[f"full_{metric}"]
            - merged[f"fixed_{metric}"]
        )

    bin_rows = []

    for metric in METRICS:
        for prior_bin in BIN_ORDER:
            part = merged[
                merged["prior_bin"] == prior_bin
            ].copy()

            stats = clustered_mean_test(
                part[
                    [
                        "pair_id",
                        f"difference_{metric}",
                    ]
                ].rename(
                    columns={
                        f"difference_{metric}": "value"
                    }
                ),
                "value",
                cluster_map,
                f"prior_bin|{metric}|{prior_bin}",
            )

            bin_rows.append({
                "metric": metric,
                "prior_bin": prior_bin,
                "n_pairs": len(part),
                "full_score": (
                    100.0
                    * part[f"full_{metric}"].mean()
                ),
                "fixed_score": (
                    100.0
                    * part[f"fixed_{metric}"].mean()
                ),
                **stats,
            })

    bin_stats = add_holm(
        pd.DataFrame(bin_rows),
        ["metric"],
    )

    language_rows = []

    for metric in METRICS:
        for language in LANG_ORDER:
            for prior_bin in BIN_ORDER:
                part = merged[
                    (merged["lang"] == language)
                    & (
                        merged["prior_bin"]
                        == prior_bin
                    )
                ].copy()

                stats = clustered_mean_test(
                    part[
                        [
                            "pair_id",
                            f"difference_{metric}",
                        ]
                    ].rename(
                        columns={
                            f"difference_{metric}": "value"
                        }
                    ),
                    "value",
                    cluster_map,
                    (
                        f"prior_language_bin|"
                        f"{metric}|{language}|{prior_bin}"
                    ),
                )

                language_rows.append({
                    "metric": metric,
                    "lang": language,
                    "prior_bin": prior_bin,
                    "n_pairs": len(part),
                    "full_score": (
                        100.0
                        * part[f"full_{metric}"].mean()
                    ),
                    "fixed_score": (
                        100.0
                        * part[f"fixed_{metric}"].mean()
                    ),
                    **stats,
                })

    language_stats = pd.DataFrame(language_rows)

    contrast_rows = []

    for metric in METRICS:
        raw_stats = clustered_contrast_test(
            merged[
                [
                    "pair_id",
                    "lang",
                    "prior_bin",
                    f"difference_{metric}",
                ]
            ].rename(
                columns={
                    f"difference_{metric}": "value"
                }
            ),
            "value",
            "prior_bin",
            "High",
            "Low",
            cluster_map,
            f"prior_high_low_raw|{metric}",
            equal_language_weight=False,
        )

        contrast_rows.append({
            "contrast_type": "raw_high_minus_low",
            "metric": metric,
            **raw_stats,
        })

        standardized_stats = clustered_contrast_test(
            merged[
                [
                    "pair_id",
                    "lang",
                    "prior_bin",
                    f"difference_{metric}",
                ]
            ].rename(
                columns={
                    f"difference_{metric}": "value"
                }
            ),
            "value",
            "prior_bin",
            "High",
            "Low",
            cluster_map,
            (
                f"prior_high_low_language_standardized|"
                f"{metric}"
            ),
            equal_language_weight=True,
        )

        contrast_rows.append({
            "contrast_type": (
                "equal_language_weight_high_minus_low"
            ),
            "metric": metric,
            **standardized_stats,
        })

    contrasts = add_holm(
        pd.DataFrame(contrast_rows),
        ["contrast_type"],
    )

    merged.to_csv(
        OUT / "prior_strength_native_pair_outcomes.csv",
        index=False,
    )

    bin_stats.to_csv(
        OUT / "prior_strength_native_clustered_bins.csv",
        index=False,
    )

    language_stats.to_csv(
        OUT / "prior_strength_native_by_language_bin.csv",
        index=False,
    )

    contrasts.to_csv(
        OUT
        / "prior_strength_native_high_low_contrasts.csv",
        index=False,
    )

    print()
    print("[NATIVE BIN STATISTICS]")
    print(
        bin_stats[
            [
                "metric",
                "prior_bin",
                "n_pairs",
                "delta_pp",
                "ci95_low_pp",
                "ci95_high_pp",
                "holm_p",
            ]
        ].to_string(index=False)
    )

    print()
    print("[HIGH-LOW CONTRASTS]")
    print(
        contrasts[
            [
                "contrast_type",
                "metric",
                "delta_pp",
                "ci95_low_pp",
                "ci95_high_pp",
                "holm_p",
            ]
        ].to_string(index=False)
    )

    return {
        "pair_outcomes": merged,
        "bin_stats": bin_stats,
        "language_stats": language_stats,
        "contrasts": contrasts,
    }


def format_p(value: float) -> str:
    if value < 0.0001:
        return "<0.0001"

    return f"{value:.6f}"


def write_report(
    ablation: dict[str, Any],
    dataeff: dict[str, Any],
    prior: dict[str, Any],
) -> None:
    lines = []

    lines.append(
        "MVEL NATIVE REVISION CORE ANALYSIS"
    )

    lines.append("=" * 88)

    lines.append(
        f"Point estimates: {N_PAIRS} language-specific pairs"
    )

    lines.append(
        f"Uncertainty: {N_CLUSTERS} source-image clusters"
    )

    lines.append(
        f"Bootstrap: {BOOTSTRAP_REPS}"
    )

    lines.append(
        f"Permutation: {PERMUTATION_REPS}"
    )

    lines.append("")

    lines.append(
        "A. SIX-METHOD NATIVE ABLATION"
    )

    lines.append("-" * 88)

    for row in ablation["points"].itertuples():
        lines.append(
            f"{row.method:<20} "
            f"Rank={row.rank:.2f} "
            f"FreeGen={row.freegen:.2f} "
            f"Joint={row.joint:.2f}"
        )

    lines.append("")
    lines.append("Full MVEL versus ablations:")

    for row in ablation[
        "full_vs_ablation"
    ].itertuples():
        lines.append(
            f"  {row.metric:<7} vs {row.baseline:<18} "
            f"delta={row.delta_pp:+.2f} "
            f"CI=[{row.ci95_low_pp:+.2f},"
            f"{row.ci95_high_pp:+.2f}] "
            f"Holm p={format_p(row.holm_p)}"
        )

    lines.append("")
    lines.append(
        "B. THREE-INITIALIZATION NATIVE DATA EFFICIENCY"
    )

    lines.append("-" * 88)

    lines.append(
        "Actual Stage-I seeds: "
        "A=42, B=20260706, C=20260707"
    )

    for row in dataeff["mean_sd"].itertuples():
        lines.append(
            f"{row.setting:<12} "
            f"Rank={row.rank_mean:.2f}±"
            f"{row.rank_sample_sd:.2f} "
            f"FreeGen={row.freegen_mean:.2f}±"
            f"{row.freegen_sample_sd:.2f} "
            f"Joint={row.joint_mean:.2f}±"
            f"{row.joint_sample_sd:.2f}"
        )

    lines.append("")

    mean_index = (
        dataeff["mean_sd"].set_index("setting")
    )

    for baseline in ["K0", "Stage-I SFT"]:
        lines.append(
            f"K124 mean gains over {baseline}:"
        )

        for metric in METRICS:
            gain = (
                mean_index.loc[
                    "K124",
                    f"{metric}_mean",
                ]
                - mean_index.loc[
                    baseline,
                    f"{metric}_mean",
                ]
            )

            lines.append(
                f"  {metric:<7} {gain:+.2f} pp"
            )

    lines.append("")

    for row in dataeff["recovery"].itertuples():
        lines.append(
            f"K64 recovery for {row.metric}: "
            f"{row.K64_recovery_percent:.1f}%"
        )

    lines.append("")
    lines.append(
        "C. NATIVE PRIOR-STRENGTH ANALYSIS"
    )

    lines.append("-" * 88)

    for row in prior["bin_stats"].itertuples():
        lines.append(
            f"{row.metric:<7} {row.prior_bin:<6} "
            f"delta={row.delta_pp:+.2f} "
            f"CI=[{row.ci95_low_pp:+.2f},"
            f"{row.ci95_high_pp:+.2f}] "
            f"Holm p={format_p(row.holm_p)}"
        )

    lines.append("")
    lines.append("High-minus-Low contrasts:")

    for row in prior["contrasts"].itertuples():
        lines.append(
            f"  {row.contrast_type:<40} "
            f"{row.metric:<7} "
            f"delta={row.delta_pp:+.2f} "
            f"CI=[{row.ci95_low_pp:+.2f},"
            f"{row.ci95_high_pp:+.2f}] "
            f"Holm p={format_p(row.holm_p)}"
        )

    lines.append("")
    lines.append("OUTPUT FILES")
    lines.append("-" * 88)

    for path in sorted(OUT.iterdir()):
        if path.is_file():
            lines.append(path.name)

    report = "\n".join(lines) + "\n"

    (OUT / "MANUSCRIPT_NUMBERS.txt").write_text(
        report,
        encoding="utf-8",
    )

    print()
    print("=" * 110)
    print(report)


def main() -> None:
    if OUT.exists() and any(OUT.iterdir()):
        fail(
            f"Output directory exists and is non-empty: {OUT}"
        )

    OUT.mkdir(parents=True, exist_ok=True)

    cluster_map = load_cluster_mapping()
    valid_pair_ids = set(cluster_map["pair_id"])

    required_paths = [
        CLUSTER_CSV,
        DATAEFF_PAIR_CSV,
        PRIOR_RANK,
    ]

    for paths in ABLATION_PATHS.values():
        required_paths.extend(
            [paths["rank"], paths["freegen"]]
        )

    for paths in SFT_RUN_PATHS.values():
        required_paths.extend(
            [paths["rank"], paths["freegen"]]
        )

    missing = [
        str(path)
        for path in required_paths
        if not path.is_file()
    ]

    if missing:
        fail(
            "Missing required files:\n"
            + "\n".join(missing)
        )

    ablation = build_ablation(
        cluster_map,
        valid_pair_ids,
    )

    dataeff = build_data_efficiency(
        cluster_map,
        valid_pair_ids,
    )

    prior = build_prior_strength(
        cluster_map,
        valid_pair_ids,
        ablation,
    )

    audit = {
        "protocol": (
            "mvel_native_revision_core_analysis_v1"
        ),
        "point_estimate_pairs": N_PAIRS,
        "source_image_clusters": N_CLUSTERS,
        "bootstrap_reps": BOOTSTRAP_REPS,
        "permutation_reps": PERMUTATION_REPS,
        "base_random_seed": BASE_RANDOM_SEED,
        "actual_stage1_seeds": ACTUAL_STAGE1_SEED,
        "matrix_labels": MATRIX_TO_RUN,
        "prior_thresholds": {
            "low_max": 0.47916667,
            "medium_max": 1.10156250,
        },
        "prior_expected_counts": {
            "Low": 152,
            "Medium": 156,
            "High": 148,
        },
        "cluster_csv": str(CLUSTER_CSV),
        "dataeff_pair_csv": str(DATAEFF_PAIR_CSV),
        "prior_rank_file": str(PRIOR_RANK),
    }

    (OUT / "analysis_audit.json").write_text(
        json.dumps(
            audit,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    write_report(
        ablation,
        dataeff,
        prior,
    )

    print(f"[DONE] {OUT}")


if __name__ == "__main__":
    main()
