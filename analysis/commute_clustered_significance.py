#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

CLUSTER_CSV = (
    ROOT
    / "outputs/audits/commute_swap_redundancy_clusters_v1"
    / "cross_language_source_image_clusters.csv"
)

FREEGEN_INPUT = ROOT / "data/eval_inputs/commute_freegen_test.jsonl"

OUT = (
    ROOT
    / "outputs/statistics"
    / "commute_native_clustered_five_backbones_v6"
)

N_BOOTSTRAP = 20_000
N_PERMUTATION = 100_000
SEED = 20260725


# Expected native opposing-image results from the current paper.
# These assertions prevent accidental use of old, invalid, or swap outputs.
CONFIGS: dict[str, dict[str, Any]] = {
    "Qwen3-VL-4B": {
        "SFT": {
            "expected": (37.06, 32.02, 21.71),
            "dirs": [
                ROOT
                / "outputs/final_test_langstrict_v3"
                / "qwen3vl4b_sftonly_ckpt300_langstrict_v3",
            ],
        },
        "MVEL": {
            "expected": (45.18, 39.69, 28.29),
            "dirs": [
                ROOT
                / "outputs/final_test_langstrict_v3"
                / "4b_fullpco_lam050_beta015_ckpt800_langstrict_v3",
            ],
        },
    },
    "Qwen3-VL-8B": {
        "SFT": {
            "expected": (35.53, 33.33, 22.15),
            "dirs": [
                ROOT
                / "outputs/final_test_langstrict_v3"
                / "qwen3vl8b_sftonly_ckpt700_langstrict_v3",
            ],
        },
        "MVEL": {
            "expected": (52.41, 39.69, 31.80),
            "dirs": [
                ROOT
                / "outputs/final_test_langstrict_v3"
                / "8b_fullpco_lam050_beta015_ckpt800_langstrict_v3",
            ],
        },
    },
    "InternVL3-8B": {
        "SFT": {
            "expected": (35.31, 25.44, 14.04),
            "dirs": [
                ROOT
                / "outputs/final_test_langstrict_v3"
                / "internvl3_8b_sftonly_ckpt100_langstrict_v3",
                ROOT
                / "outputs/final_test"
                / "internvl3_8b_sftonly_ckpt100_selected",
            ],
        },
        "MVEL": {
            "expected": (51.32, 32.89, 22.15),
            "dirs": [
                ROOT
                / "outputs/final_test"
                / "internvl3_8b_fullpco_lam050_beta015_ckpt800_stage2_langstrict_v3",
            ],
        },
    },
    "Aya-Vision-8B": {
        "SFT": {
            "expected": (40.79, 36.62, 27.19),
            "dirs": [
                ROOT
                / "outputs/additional_backbones_sft_commute_v1"
                / "aya_vision_8b"
                / "normal",
            ],
        },
        "MVEL": {
            "expected": (50.66, 46.27, 35.09),
            "dirs": [
                ROOT
                / "outputs/additional_backbones_full_commute_v1"
                / "aya_vision_8b_ckpt800"
                / "normal",
            ],
        },
    },
    "Gemma-3-12B-IT": {
        "SFT": {
            "expected": (46.49, 41.67, 33.11),
            "dirs": [
                ROOT
                / "outputs/additional_backbones_sft_commute_v1"
                / "gemma3_12b_it"
                / "normal",
            ],
        },
        "MVEL": {
            "expected": (64.25, 51.10, 44.08),
            "dirs": [
                ROOT
                / "outputs/additional_backbones_full_commute_v1"
                / "gemma3_12b_it_ckpt800"
                / "normal",
            ],
        },
    },
}


def fail(message: str) -> None:
    raise RuntimeError(message)


def read_json(path: Path) -> Any:
    if not path.is_file():
        fail(f"Missing JSON: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        fail(f"Missing JSONL: {path}")

    rows: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                fail(f"Invalid JSON at {path}:{line_no}: {exc}")

    return rows


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def infer_side(row: dict[str, Any]) -> str:
    side = str(row.get("image_side", "")).strip().lower()

    if side in {"a", "b"}:
        return side

    query_id = str(row.get("query_id", ""))

    match = re.search(r"_img_([ab])(?:_|$)", query_id)

    if match:
        return match.group(1)

    fail(
        "Could not determine image side for row: "
        + json.dumps(row, ensure_ascii=False)[:1000]
    )


def normalized_string(value: Any) -> str:
    text = "" if value is None else str(value)
    text = unicodedata.normalize("NFKC", text)
    text = text.lower()
    text = re.sub(r"\s+", "", text)
    return text


def character_ngram_counter(
    text: str,
    n: int,
) -> Counter[str]:
    if len(text) < n:
        return Counter()

    return Counter(
        text[index:index + n]
        for index in range(len(text) - n + 1)
    )


def counter_f1(
    left: Counter[str],
    right: Counter[str],
) -> float:
    left_total = sum(left.values())
    right_total = sum(right.values())

    if left_total == 0 or right_total == 0:
        return 0.0

    overlap = sum(
        min(count, right.get(key, 0))
        for key, count in left.items()
    )

    precision = overlap / left_total
    recall = overlap / right_total

    if precision + recall == 0:
        return 0.0

    return 2.0 * precision * recall / (precision + recall)


def candidate_similarity(
    prediction: str,
    candidate: str,
) -> float:
    prediction = normalized_string(prediction)
    candidate = normalized_string(candidate)

    scores = []

    for n in range(1, 7):
        scores.append(
            counter_f1(
                character_ngram_counter(prediction, n),
                character_ngram_counter(candidate, n),
            )
        )

    return float(np.mean(scores))


def prediction_text(row: dict[str, Any]) -> str:
    for key in [
        "prediction",
        "pred_text",
        "generated_text",
        "generation",
        "pred",
        "target_text",
    ]:
        value = row.get(key)

        if value not in [None, ""]:
            return str(value)

    fail(
        "No prediction field found in row: "
        + json.dumps(row, ensure_ascii=False)[:1000]
    )


def build_freegen_reference_index() -> dict[tuple[str, str], dict[str, Any]]:
    rows = read_jsonl(FREEGEN_INPUT)
    result: dict[tuple[str, str], dict[str, Any]] = {}

    for row in rows:
        pair_id = str(row.get("pair_id", ""))
        side = infer_side(row)
        key = (pair_id, side)

        if key in result:
            fail(f"Duplicate FreeGen reference key: {key}")

        result[key] = row

    if len(result) != 912:
        fail(
            "Expected 912 FreeGen reference rows, found "
            f"{len(result)}"
        )

    return result


FREE_REFERENCE = build_freegen_reference_index()


def canonical_valid_pair_ids() -> set[str]:
    if not CLUSTER_CSV.is_file():
        fail(f"Missing canonical cluster CSV: {CLUSTER_CSV}")

    valid: set[str] = set()

    with CLUSTER_CSV.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as f:
        reader = csv.DictReader(f)

        for row in reader:
            pair_id = str(row.get("pair_id", "")).strip()

            if not pair_id:
                fail(
                    f"Missing pair_id in canonical cluster CSV: "
                    f"{CLUSTER_CSV}"
                )

            valid.add(pair_id)

    if len(valid) != 456:
        fail(
            "Expected 456 canonical CoMMuTE pair_ids, "
            f"found {len(valid)}"
        )

    return valid


CANONICAL_VALID_PAIR_IDS = canonical_valid_pair_ids()


def load_rank_outcomes(
    path: Path,
) -> dict[str, int]:
    obj = read_json(path)

    if isinstance(obj, dict):
        details = obj.get("details", obj)
    elif isinstance(obj, list):
        details = obj
    else:
        fail(
            f"Unsupported Rank JSON top-level type in {path}: "
            f"{type(obj).__name__}"
        )

    if not isinstance(details, list):
        fail(f"Rank details are not a list: {path}")

    raw_pair_ids: list[str] = []
    result: dict[str, int] = {}

    for row in details:
        pair_id = str(row.get("pair_id", "")).strip()

        if not pair_id:
            fail(f"Missing pair_id in {path}")

        raw_pair_ids.append(pair_id)

        # The historical CoMMuTE exports contain 458 raw
        # entries for some InternVL runs. The formal protocol
        # retains only the 456 pair_ids in the canonical
        # source-image cluster mapping.
        if pair_id not in CANONICAL_VALID_PAIR_IDS:
            continue

        if pair_id in result:
            fail(
                f"Duplicate valid Rank pair_id in {path}: "
                f"{pair_id}"
            )

        if "ESCA" in row:
            success = bool(row["ESCA"])
        elif "ok_a" in row and "ok_b" in row:
            success = (
                bool(row["ok_a"])
                and bool(row["ok_b"])
            )
        else:
            fail(
                "Cannot determine Rank ESCA from row in "
                f"{path}: {row}"
            )

        result[pair_id] = int(success)

    raw_unique = set(raw_pair_ids)
    excluded = sorted(
        raw_unique - CANONICAL_VALID_PAIR_IDS
    )
    missing = sorted(
        CANONICAL_VALID_PAIR_IDS - set(result)
    )

    if missing:
        fail(
            f"Rank file {path} is missing "
            f"{len(missing)} canonical pairs: "
            f"{missing[:20]}"
        )

    if len(result) != 456:
        fail(
            f"Expected 456 valid Rank pairs in {path}, "
            f"found {len(result)}"
        )

    if len(raw_unique) not in {456, 458}:
        print(
            f"[WARN] Rank file has {len(raw_unique)} raw "
            f"unique pair_ids: {path}"
        )

    if excluded:
        print(
            f"[FILTER] {path}: raw={len(raw_unique)}, "
            f"valid={len(result)}, excluded={len(excluded)}"
        )
        print(
            "[FILTERED PAIRS] "
            + ", ".join(excluded)
        )

    return result


def load_freegen_outcomes(
    path: Path,
) -> dict[str, int]:
    rows = read_jsonl(path)

    row_results: dict[tuple[str, str], int] = {}

    for row in rows:
        pair_id = str(row.get("pair_id", "")).strip()

        if not pair_id:
            continue

        side = infer_side(row)
        key = (pair_id, side)

        if key not in FREE_REFERENCE:
            continue

        reference = FREE_REFERENCE[key]

        merged = dict(reference)
        merged.update(row)

        # Prefer the audited result from an existing formally
        # scored file. Re-run the fixed verifier only for raw
        # generation files that do not contain an `ok` field.
        if "ok" in row and row.get("ok") is not None:
            value = row.get("ok")

            if isinstance(value, bool):
                official_ok = int(value)
            elif isinstance(value, (int, float)):
                official_ok = int(value != 0)
            elif isinstance(value, str):
                normalized = value.strip().lower()

                if normalized in {"true", "1", "yes"}:
                    official_ok = 1
                elif normalized in {"false", "0", "no"}:
                    official_ok = 0
                else:
                    fail(
                        f"Unrecognized string-valued ok field "
                        f"for {key} in {path}: {value!r}"
                    )
            else:
                fail(
                    f"Unsupported ok field type for {key} "
                    f"in {path}: {type(value).__name__}"
                )

            row_results[key] = official_ok
            continue

        prediction = prediction_text(merged)

        option_a = str(merged.get("option_a", ""))
        option_b = str(merged.get("option_b", ""))

        option_a_id = str(merged.get("option_a_id", ""))
        option_b_id = str(merged.get("option_b_id", ""))
        gold_candidate_id = str(
            merged.get("gold_candidate_id", "")
        )

        if not all([
            option_a,
            option_b,
            option_a_id,
            option_b_id,
            gold_candidate_id,
        ]):
            fail(
                "Incomplete candidate metadata for "
                f"{key} in {path}"
            )

        score_a = candidate_similarity(
            prediction,
            option_a,
        )
        score_b = candidate_similarity(
            prediction,
            option_b,
        )

        # Exact ties are assigned to option A, matching the
        # fixed verifier documented in the supplement.
        pred_candidate_id = (
            option_a_id
            if score_a >= score_b
            else option_b_id
        )

        row_results[key] = int(
            pred_candidate_id == gold_candidate_id
        )

    if len(row_results) != 912:
        fail(
            f"Expected 912 usable FreeGen rows in {path}, "
            f"found {len(row_results)}"
        )

    pair_results: dict[str, int] = {}

    pair_ids = sorted({
        pair_id
        for pair_id, _ in row_results
    })

    for pair_id in pair_ids:
        key_a = (pair_id, "a")
        key_b = (pair_id, "b")

        if key_a not in row_results or key_b not in row_results:
            fail(f"Incomplete FreeGen pair: {pair_id}")

        pair_results[pair_id] = int(
            row_results[key_a] == 1
            and row_results[key_b] == 1
        )

    if len(pair_results) != 456:
        fail(
            "Expected 456 FreeGen pairs in "
            f"{path}, found {len(pair_results)}"
        )

    return pair_results


def find_rank_files(directory: Path) -> list[Path]:
    candidates = []

    direct = directory / "commute_rank_details.json"

    if direct.is_file():
        candidates.append(direct)

    candidates.extend(
        sorted(directory.rglob("commute_rank_details.json"))
    )

    unique = []
    seen = set()

    for path in candidates:
        resolved = str(path.resolve())

        if resolved not in seen:
            seen.add(resolved)
            unique.append(path)

    return unique


def find_freegen_files(directory: Path) -> list[Path]:
    candidates: list[Path] = []

    preferred = [
        directory
        / "formal_metrics"
        / "commute_freegen_scored_predictions.jsonl",
        directory
        / "commute_freegen_scored_predictions.jsonl",
        directory
        / "commute_freegen_predictions.jsonl",
    ]

    for path in preferred:
        if path.is_file():
            candidates.append(path)

    candidates.extend(
        sorted(
            directory.rglob(
                "*freegen*predictions*.jsonl"
            )
        )
    )

    unique = []
    seen = set()

    for path in candidates:
        lowered = str(path).lower()

        if "swap" in lowered:
            continue

        resolved = str(path.resolve())

        if resolved not in seen:
            seen.add(resolved)
            unique.append(path)

    return unique


def point_metrics(
    pair_ids: list[str],
    rank: dict[str, int],
    freegen: dict[str, int],
) -> tuple[float, float, float]:
    rank_array = np.array(
        [rank[pair_id] for pair_id in pair_ids],
        dtype=np.float64,
    )
    free_array = np.array(
        [freegen[pair_id] for pair_id in pair_ids],
        dtype=np.float64,
    )
    joint_array = rank_array * free_array

    return (
        100.0 * float(rank_array.mean()),
        100.0 * float(free_array.mean()),
        100.0 * float(joint_array.mean()),
    )


def matches_expected(
    metrics: tuple[float, float, float],
    expected: tuple[float, float, float],
    tolerance: float = 0.015,
) -> bool:
    return all(
        abs(got - target) <= tolerance
        for got, target in zip(metrics, expected)
    )


def resolve_method(
    backbone: str,
    method: str,
    spec: dict[str, Any],
    canonical_pair_ids: list[str],
) -> dict[str, Any]:
    expected = tuple(spec["expected"])
    attempted = []

    for directory in spec["dirs"]:
        directory = Path(directory)

        if not directory.is_dir():
            attempted.append({
                "directory": str(directory),
                "status": "MISSING_DIRECTORY",
            })
            continue

        rank_files = find_rank_files(directory)
        free_files = find_freegen_files(directory)

        if not rank_files:
            attempted.append({
                "directory": str(directory),
                "status": "NO_RANK_FILE",
            })
            continue

        if not free_files:
            attempted.append({
                "directory": str(directory),
                "status": "NO_FREEGEN_FILE",
            })
            continue

        for rank_path in rank_files:
            try:
                rank = load_rank_outcomes(rank_path)
            except Exception as exc:
                attempted.append({
                    "directory": str(directory),
                    "rank_path": str(rank_path),
                    "status": "RANK_LOAD_FAILED",
                    "error": repr(exc),
                })
                continue

            if set(rank) != set(canonical_pair_ids):
                attempted.append({
                    "directory": str(directory),
                    "rank_path": str(rank_path),
                    "status": "RANK_PAIR_SET_MISMATCH",
                })
                continue

            for free_path in free_files:
                try:
                    freegen = load_freegen_outcomes(
                        free_path
                    )
                except Exception as exc:
                    attempted.append({
                        "directory": str(directory),
                        "rank_path": str(rank_path),
                        "free_path": str(free_path),
                        "status": "FREEGEN_LOAD_FAILED",
                        "error": repr(exc),
                    })
                    continue

                if set(freegen) != set(canonical_pair_ids):
                    attempted.append({
                        "directory": str(directory),
                        "rank_path": str(rank_path),
                        "free_path": str(free_path),
                        "status": "FREEGEN_PAIR_SET_MISMATCH",
                    })
                    continue

                metrics = point_metrics(
                    canonical_pair_ids,
                    rank,
                    freegen,
                )

                attempted.append({
                    "directory": str(directory),
                    "rank_path": str(rank_path),
                    "free_path": str(free_path),
                    "metrics": metrics,
                    "expected": expected,
                    "status": (
                        "MATCH"
                        if matches_expected(
                            metrics,
                            expected,
                        )
                        else "POINT_ESTIMATE_MISMATCH"
                    ),
                })

                if matches_expected(metrics, expected):
                    return {
                        "backbone": backbone,
                        "method": method,
                        "directory": str(directory),
                        "rank_path": str(rank_path),
                        "free_path": str(free_path),
                        "metrics": metrics,
                        "expected": expected,
                        "rank": rank,
                        "freegen": freegen,
                        "attempted": attempted,
                    }

    diagnostic_path = (
        OUT
        / "resolution_failures"
        / f"{backbone}_{method}.json"
    )

    write_json(
        diagnostic_path,
        {
            "backbone": backbone,
            "method": method,
            "expected": expected,
            "attempted": attempted,
        },
    )

    fail(
        f"Could not resolve exact {backbone} {method} "
        f"result. Diagnostic: {diagnostic_path}"
    )


def load_cluster_map() -> tuple[
    dict[str, str],
    list[str],
]:
    if not CLUSTER_CSV.is_file():
        fail(f"Missing cluster mapping: {CLUSTER_CSV}")

    pair_to_cluster: dict[str, str] = {}

    with CLUSTER_CSV.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as f:
        reader = csv.DictReader(f)

        for row in reader:
            pair_id = str(row["pair_id"])
            cluster_id = str(row["cluster_id"])

            if pair_id in pair_to_cluster:
                fail(f"Duplicate pair in cluster map: {pair_id}")

            pair_to_cluster[pair_id] = cluster_id

    if len(pair_to_cluster) != 456:
        fail(
            "Expected 456 pair mappings, found "
            f"{len(pair_to_cluster)}"
        )

    cluster_ids = sorted(set(pair_to_cluster.values()))

    if len(cluster_ids) != 155:
        fail(
            "Expected 155 source-image clusters, found "
            f"{len(cluster_ids)}"
        )

    return pair_to_cluster, cluster_ids


def holm_adjust(
    p_values: list[float],
) -> list[float]:
    count = len(p_values)
    order = np.argsort(p_values)

    adjusted = np.zeros(count, dtype=np.float64)
    running_max = 0.0

    for rank, original_index in enumerate(order):
        multiplier = count - rank
        candidate = min(
            1.0,
            multiplier * p_values[original_index],
        )
        running_max = max(running_max, candidate)
        adjusted[original_index] = running_max

    return adjusted.tolist()


def clustered_statistics(
    pair_ids: list[str],
    pair_to_cluster: dict[str, str],
    cluster_ids: list[str],
    sft_rank: dict[str, int],
    sft_free: dict[str, int],
    mvel_rank: dict[str, int],
    mvel_free: dict[str, int],
    rng: np.random.Generator,
) -> dict[str, Any]:
    sft_rank_array = np.array(
        [sft_rank[pair_id] for pair_id in pair_ids],
        dtype=np.float64,
    )
    sft_free_array = np.array(
        [sft_free[pair_id] for pair_id in pair_ids],
        dtype=np.float64,
    )
    sft_joint_array = (
        sft_rank_array * sft_free_array
    )

    mvel_rank_array = np.array(
        [mvel_rank[pair_id] for pair_id in pair_ids],
        dtype=np.float64,
    )
    mvel_free_array = np.array(
        [mvel_free[pair_id] for pair_id in pair_ids],
        dtype=np.float64,
    )
    mvel_joint_array = (
        mvel_rank_array * mvel_free_array
    )

    sft_matrix = np.column_stack([
        sft_rank_array,
        sft_free_array,
        sft_joint_array,
    ])

    mvel_matrix = np.column_stack([
        mvel_rank_array,
        mvel_free_array,
        mvel_joint_array,
    ])

    difference = mvel_matrix - sft_matrix

    cluster_index = {
        cluster_id: index
        for index, cluster_id in enumerate(cluster_ids)
    }

    cluster_sums = np.zeros(
        (len(cluster_ids), 3),
        dtype=np.float64,
    )
    cluster_sizes = np.zeros(
        len(cluster_ids),
        dtype=np.float64,
    )

    for row_index, pair_id in enumerate(pair_ids):
        cluster_id = pair_to_cluster[pair_id]
        index = cluster_index[cluster_id]

        cluster_sums[index] += difference[row_index]
        cluster_sizes[index] += 1.0

    if int(cluster_sizes.sum()) != 456:
        fail(
            "Cluster sizes do not sum to 456: "
            f"{cluster_sizes.sum()}"
        )

    observed = difference.mean(axis=0)

    bootstrap_values = np.empty(
        (N_BOOTSTRAP, 3),
        dtype=np.float64,
    )

    bootstrap_chunk = 2_000

    for start in range(
        0,
        N_BOOTSTRAP,
        bootstrap_chunk,
    ):
        end = min(
            N_BOOTSTRAP,
            start + bootstrap_chunk,
        )
        size = end - start

        sampled_clusters = rng.integers(
            0,
            len(cluster_ids),
            size=(size, len(cluster_ids)),
        )

        sampled_sums = cluster_sums[
            sampled_clusters
        ].sum(axis=1)

        sampled_sizes = cluster_sizes[
            sampled_clusters
        ].sum(axis=1)

        bootstrap_values[start:end] = (
            sampled_sums
            / sampled_sizes[:, None]
        )

    ci_low = np.percentile(
        bootstrap_values,
        2.5,
        axis=0,
    )
    ci_high = np.percentile(
        bootstrap_values,
        97.5,
        axis=0,
    )

    exceed_count = np.zeros(3, dtype=np.int64)

    permutation_chunk = 5_000

    for start in range(
        0,
        N_PERMUTATION,
        permutation_chunk,
    ):
        end = min(
            N_PERMUTATION,
            start + permutation_chunk,
        )
        size = end - start

        signs = rng.choice(
            np.array([-1.0, 1.0]),
            size=(size, len(cluster_ids)),
            replace=True,
        )

        permuted_statistics = (
            signs @ cluster_sums
        ) / len(pair_ids)

        exceed_count += np.sum(
            np.abs(permuted_statistics)
            >= np.abs(observed)[None, :],
            axis=0,
        )

    raw_p = (
        exceed_count.astype(np.float64) + 1.0
    ) / (N_PERMUTATION + 1.0)

    names = ["Rank", "FreeGen", "Joint"]
    result: dict[str, Any] = {}

    for metric_index, metric_name in enumerate(names):
        result[metric_name] = {
            "SFT": (
                100.0
                * float(
                    sft_matrix[:, metric_index].mean()
                )
            ),
            "MVEL": (
                100.0
                * float(
                    mvel_matrix[:, metric_index].mean()
                )
            ),
            "delta": (
                100.0
                * float(observed[metric_index])
            ),
            "ci_low": (
                100.0
                * float(ci_low[metric_index])
            ),
            "ci_high": (
                100.0
                * float(ci_high[metric_index])
            ),
            "raw_p": float(raw_p[metric_index]),
            "wins": int(
                np.sum(
                    difference[:, metric_index] > 0
                )
            ),
            "losses": int(
                np.sum(
                    difference[:, metric_index] < 0
                )
            ),
            "ties": int(
                np.sum(
                    difference[:, metric_index] == 0
                )
            ),
        }

    return result


def format_p(value: float) -> str:
    if value < 0.0001:
        return "<0.0001"
    return f"{value:.6f}"


def main() -> None:
    if OUT.exists() and any(OUT.iterdir()):
        fail(
            "Output directory already exists and is "
            f"non-empty: {OUT}"
        )

    OUT.mkdir(parents=True, exist_ok=True)

    pair_to_cluster, cluster_ids = load_cluster_map()
    pair_ids = sorted(pair_to_cluster)

    resolved: dict[str, dict[str, Any]] = {}

    print("=" * 110)
    print("RESOLVING EXACT FIVE-BACKBONE RESULT FILES")
    print("=" * 110)

    for backbone, methods in CONFIGS.items():
        resolved[backbone] = {}

        for method in ["SFT", "MVEL"]:
            result = resolve_method(
                backbone,
                method,
                methods[method],
                pair_ids,
            )

            resolved[backbone][method] = result

            print(
                f"{backbone:20s} {method:4s} "
                f"Rank={result['metrics'][0]:.2f} "
                f"FreeGen={result['metrics'][1]:.2f} "
                f"Joint={result['metrics'][2]:.2f}"
            )
            print(f"  Rank: {result['rank_path']}")
            print(f"  Free: {result['free_path']}")

    resolution_json = {}

    for backbone, methods in resolved.items():
        resolution_json[backbone] = {}

        for method, result in methods.items():
            resolution_json[backbone][method] = {
                key: value
                for key, value in result.items()
                if key not in {
                    "rank",
                    "freegen",
                    "attempted",
                }
            }

    write_json(
        OUT / "resolved_result_files.json",
        resolution_json,
    )

    rng = np.random.default_rng(SEED)

    all_results: dict[str, Any] = {}

    print()
    print("=" * 110)
    print(
        "SOURCE-IMAGE-CLUSTERED BOOTSTRAP AND "
        "PERMUTATION TESTS"
    )
    print("=" * 110)
    print(
        f"language-specific pairs={len(pair_ids)}, "
        f"source-image clusters={len(cluster_ids)}, "
        f"bootstrap={N_BOOTSTRAP}, "
        f"permutation={N_PERMUTATION}"
    )

    for backbone in CONFIGS:
        sft = resolved[backbone]["SFT"]
        mvel = resolved[backbone]["MVEL"]

        stats = clustered_statistics(
            pair_ids=pair_ids,
            pair_to_cluster=pair_to_cluster,
            cluster_ids=cluster_ids,
            sft_rank=sft["rank"],
            sft_free=sft["freegen"],
            mvel_rank=mvel["rank"],
            mvel_free=mvel["freegen"],
            rng=rng,
        )

        all_results[backbone] = stats

    # Holm correction across the five backbones,
    # separately for Rank, FreeGen, and Joint.
    for metric in ["Rank", "FreeGen", "Joint"]:
        raw_values = [
            all_results[backbone][metric]["raw_p"]
            for backbone in CONFIGS
        ]

        adjusted_values = holm_adjust(raw_values)

        for backbone, adjusted in zip(
            CONFIGS,
            adjusted_values,
        ):
            all_results[backbone][metric][
                "holm_p"
            ] = float(adjusted)

    rows = []

    for backbone in CONFIGS:
        for metric in ["Rank", "FreeGen", "Joint"]:
            item = all_results[backbone][metric]

            rows.append({
                "backbone": backbone,
                "metric": metric,
                "SFT": item["SFT"],
                "MVEL": item["MVEL"],
                "delta": item["delta"],
                "ci_low": item["ci_low"],
                "ci_high": item["ci_high"],
                "wins": item["wins"],
                "losses": item["losses"],
                "ties": item["ties"],
                "raw_p": item["raw_p"],
                "holm_p": item["holm_p"],
            })

    csv_path = (
        OUT
        / "commute_native_clustered_significance.csv"
    )

    with csv_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        fieldnames = list(rows[0].keys())
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)

    full_json = {
        "protocol": {
            "evaluation": (
                "CoMMuTE native opposing-image "
                "pair evaluation"
            ),
            "point_estimate_unit": (
                "456 language-specific ambiguity pairs"
            ),
            "resampling_unit": (
                "155 unique source-image clusters"
            ),
            "bootstrap_resamples": N_BOOTSTRAP,
            "permutation_sign_flips": N_PERMUTATION,
            "random_seed": SEED,
            "holm_families": (
                "five backbones separately within "
                "each of Rank, FreeGen, and Joint"
            ),
            "swap_visual_follow_status": (
                "removed as an independent result "
                "because it is an exact row permutation "
                "of the native evaluation"
            ),
        },
        "resolved_files": resolution_json,
        "results": all_results,
    }

    write_json(
        OUT
        / "commute_native_clustered_significance.json",
        full_json,
    )

    print()

    for backbone in CONFIGS:
        print(backbone)

        for metric in ["Rank", "FreeGen", "Joint"]:
            item = all_results[backbone][metric]

            print(
                f"  {metric:7s}: "
                f"{item['SFT']:6.2f} -> "
                f"{item['MVEL']:6.2f}  "
                f"delta={item['delta']:+6.2f}  "
                f"95% CI=[{item['ci_low']:+6.2f}, "
                f"{item['ci_high']:+6.2f}]  "
                f"raw p={format_p(item['raw_p'])}  "
                f"Holm p={format_p(item['holm_p'])}"
            )

    manuscript_lines = [
        "CoMMuTE native clustered statistics",
        "=" * 72,
        (
            "Point estimates use 456 language-specific "
            "pairs; uncertainty uses 155 unique "
            "source-image clusters."
        ),
        "",
    ]

    for backbone in CONFIGS:
        manuscript_lines.append(backbone)

        for metric in ["Rank", "FreeGen", "Joint"]:
            item = all_results[backbone][metric]

            manuscript_lines.append(
                f"  {metric}: "
                f"{item['SFT']:.2f} -> "
                f"{item['MVEL']:.2f}; "
                f"delta {item['delta']:+.2f}; "
                f"95% CI "
                f"[{item['ci_low']:+.2f}, "
                f"{item['ci_high']:+.2f}]; "
                f"Holm p={item['holm_p']:.6g}"
            )

        manuscript_lines.append("")

    all_holm = [
        all_results[backbone][metric]["holm_p"]
        for backbone in CONFIGS
        for metric in ["Rank", "FreeGen", "Joint"]
    ]

    manuscript_lines.extend([
        (
            "All 15 native backbone-metric gains "
            f"Holm-significant at p<0.05: "
            f"{all(value < 0.05 for value in all_holm)}"
        ),
        (
            "All 15 native backbone-metric gains "
            f"Holm-significant at p<0.01: "
            f"{all(value < 0.01 for value in all_holm)}"
        ),
    ])

    manuscript_path = OUT / "MANUSCRIPT_NUMBERS.txt"

    manuscript_path.write_text(
        "\n".join(manuscript_lines) + "\n",
        encoding="utf-8",
    )

    print()
    print("=" * 110)
    print(f"[OUTPUT] {csv_path}")
    print(
        "[OUTPUT] "
        f"{OUT / 'commute_native_clustered_significance.json'}"
    )
    print(
        "[OUTPUT] "
        f"{OUT / 'resolved_result_files.json'}"
    )
    print(f"[OUTPUT] {manuscript_path}")
    print("=" * 110)


if __name__ == "__main__":
    main()
