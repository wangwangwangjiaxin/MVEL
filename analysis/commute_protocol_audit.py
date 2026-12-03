#!/usr/bin/env python3
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]

NORMAL_RANK = ROOT / "data/eval_inputs/commute_rank_test.jsonl"
NORMAL_FREEGEN = ROOT / "data/eval_inputs/commute_freegen_test.jsonl"

SWAP_ROOT = ROOT / "data/analysis_controls/commute_paired_swap_v1"
SWAP_RANK = SWAP_ROOT / "commute_rank_paired_swap.jsonl"
SWAP_FREEGEN = SWAP_ROOT / "commute_freegen_paired_swap.jsonl"

OUT = ROOT / "outputs/audits/commute_swap_redundancy_clusters_v1"

QWEN8_RUNS = {
    "Qwen3-VL-8B_SFT": {
        "normal_rank": ROOT / "outputs/final_test_langstrict_v3/qwen3vl8b_sftonly_ckpt700_langstrict_v3/commute_rank_details.json",
        "normal_free": ROOT / "outputs/final_test_langstrict_v3/qwen3vl8b_sftonly_ckpt700_langstrict_v3/formal_metrics/commute_freegen_scored_predictions.jsonl",
        "swap_rank": ROOT / "outputs/paired_swap_true_langstrict_v3/qwen3vl8b_sftonly_ckpt700_swap_true_langstrict_v3/commute_rank_paired_swap_details.json",
        "swap_free": ROOT / "outputs/paired_swap_true_langstrict_v3/qwen3vl8b_sftonly_ckpt700_swap_true_langstrict_v3/paired_swap_scored_predictions.jsonl",
    },
    "Qwen3-VL-8B_MVEL": {
        "normal_rank": ROOT / "outputs/final_test_langstrict_v3/8b_fullpco_lam050_beta015_ckpt800_langstrict_v3/commute_rank_details.json",
        "normal_free": ROOT / "outputs/final_test_langstrict_v3/8b_fullpco_lam050_beta015_ckpt800_langstrict_v3/formal_metrics/commute_freegen_scored_predictions.jsonl",
        "swap_rank": ROOT / "outputs/paired_swap_true_langstrict_v3/qwen3vl8b_fullpco_ckpt800_swap_true_langstrict_v3/commute_rank_paired_swap_details.json",
        "swap_free": ROOT / "outputs/paired_swap_true_langstrict_v3/qwen3vl8b_fullpco_ckpt800_swap_true_langstrict_v3/paired_swap_scored_predictions.jsonl",
    },
}


def fail(message: str) -> None:
    raise RuntimeError(message)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        fail(f"Missing JSONL: {path}")
    rows = []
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


def read_json(path: Path) -> Any:
    if not path.is_file():
        fail(f"Missing JSON: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def normalize_text(value: Any) -> str:
    text = "" if value is None else str(value)
    return " ".join(text.strip().split()).casefold()


_hash_cache: dict[str, str] = {}
_missing_images: set[str] = set()


def image_sha256(path_value: Any) -> str:
    raw = "" if path_value is None else str(path_value)
    if raw in _hash_cache:
        return _hash_cache[raw]

    path = Path(raw)
    if not path.is_file():
        _missing_images.add(raw)
        value = f"MISSING::{raw}"
        _hash_cache[raw] = value
        return value

    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    value = digest.hexdigest()
    _hash_cache[raw] = value
    return value


def first_value(row: dict[str, Any], keys: list[str]) -> str:
    for key in keys:
        value = row.get(key)
        if value not in [None, ""]:
            return str(value)
    return ""


def build_free_index(rows: list[dict[str, Any]], valid_pairs: set[str]) -> dict[tuple[str, str], dict[str, Any]]:
    result = {}
    for row in rows:
        pair_id = str(row.get("pair_id", ""))
        side = str(row.get("image_side", ""))
        if pair_id not in valid_pairs:
            continue
        key = (pair_id, side)
        if key in result:
            fail(f"Duplicate FreeGen key: {key}")
        result[key] = row
    return result


def rank_details(path: Path) -> dict[str, dict[str, Any]]:
    obj = read_json(path)
    details = obj.get("details", obj)
    if not isinstance(details, list):
        fail(f"Rank details are not a list: {path}")
    result = {}
    for row in details:
        pair_id = str(row.get("pair_id", ""))
        if pair_id in result:
            fail(f"Duplicate rank pair_id in {path}: {pair_id}")
        result[pair_id] = row
    return result


def almost_equal(a: Any, b: Any, tol: float = 1e-8) -> tuple[bool, float]:
    try:
        af = float(a)
        bf = float(b)
    except (TypeError, ValueError):
        return False, math.inf
    diff = abs(af - bf)
    return diff <= tol, diff


def canonical_free(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        normalize_text(row.get("lang")),
        normalize_text(row.get("target_language")),
        normalize_text(row.get("src_text")),
        image_sha256(row.get("image_path")),
        normalize_text(row.get("gold_candidate_id")),
        normalize_text(row.get("correct_translation")),
        normalize_text(row.get("option_a_id")),
        normalize_text(row.get("option_b_id")),
        normalize_text(row.get("option_a")),
        normalize_text(row.get("option_b")),
        normalize_text(row.get("prompt")),
    )


def main() -> None:
    if OUT.exists() and any(OUT.iterdir()):
        fail(f"Output directory already exists and is non-empty: {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)

    for path in [NORMAL_RANK, NORMAL_FREEGEN, SWAP_RANK, SWAP_FREEGEN]:
        if not path.is_file():
            fail(f"Required input missing: {path}")

    normal_rank_all = read_jsonl(NORMAL_RANK)
    normal_rank = [
        row for row in normal_rank_all
        if row.get("swapped_ok", True) is True
    ]
    normal_free = read_jsonl(NORMAL_FREEGEN)
    swap_rank = read_jsonl(SWAP_RANK)
    swap_free = read_jsonl(SWAP_FREEGEN)

    normal_rank_by_id = {
        str(row["pair_id"]): row
        for row in normal_rank
    }
    swap_rank_by_id = {
        str(row["pair_id"]): row
        for row in swap_rank
    }

    valid_pairs = set(normal_rank_by_id)

    if len(normal_rank_all) != 458:
        fail(f"Expected 458 raw normal Rank rows, found {len(normal_rank_all)}")
    if len(normal_rank_by_id) != 456:
        fail(f"Expected 456 valid normal Rank pairs, found {len(normal_rank_by_id)}")
    if len(swap_rank_by_id) != 456:
        fail(f"Expected 456 swap Rank pairs, found {len(swap_rank_by_id)}")
    if set(swap_rank_by_id) != valid_pairs:
        fail("Normal and swap Rank pair_id sets differ")

    normal_free_idx = build_free_index(normal_free, valid_pairs)
    swap_free_idx = build_free_index(swap_free, valid_pairs)

    if len(normal_free_idx) != 912:
        fail(f"Expected 912 normal FreeGen rows, found {len(normal_free_idx)}")
    if len(swap_free_idx) != 912:
        fail(f"Expected 912 swap FreeGen rows, found {len(swap_free_idx)}")

    rank_mismatches = []
    rank_canonical_normal = []
    rank_canonical_swap = []

    fixed_rank_fields = [
        "pair_id",
        "lang",
        "target_language",
        "src_text",
        "correct_a",
        "correct_b",
        "incorrect_a",
        "incorrect_b",
        "wrong_a",
        "wrong_b",
    ]

    for pair_id in sorted(valid_pairs):
        normal = normal_rank_by_id[pair_id]
        swap = swap_rank_by_id[pair_id]

        for field in fixed_rank_fields:
            if normal.get(field) != swap.get(field):
                rank_mismatches.append({
                    "pair_id": pair_id,
                    "field": field,
                    "normal": normal.get(field),
                    "swap": swap.get(field),
                })

        expected = {
            "swap_image_a_equals_normal_image_b": (
                swap.get("image_a") == normal.get("image_b")
            ),
            "swap_image_b_equals_normal_image_a": (
                swap.get("image_b") == normal.get("image_a")
            ),
        }

        if "original_image_a" in swap:
            expected["original_image_a_matches"] = (
                swap.get("original_image_a") == normal.get("image_a")
            )
        if "original_image_b" in swap:
            expected["original_image_b_matches"] = (
                swap.get("original_image_b") == normal.get("image_b")
            )

        for check_name, passed in expected.items():
            if not passed:
                rank_mismatches.append({
                    "pair_id": pair_id,
                    "field": check_name,
                    "normal": {
                        "image_a": normal.get("image_a"),
                        "image_b": normal.get("image_b"),
                    },
                    "swap": {
                        "image_a": swap.get("image_a"),
                        "image_b": swap.get("image_b"),
                    },
                })

        common = (
            normalize_text(normal.get("lang")),
            normalize_text(normal.get("target_language")),
            normalize_text(normal.get("src_text")),
        )

        normal_a = common + (
            image_sha256(normal.get("image_a")),
            normalize_text(normal.get("correct_a")),
            normalize_text(normal.get("incorrect_a")),
        )
        normal_b = common + (
            image_sha256(normal.get("image_b")),
            normalize_text(normal.get("correct_b")),
            normalize_text(normal.get("incorrect_b")),
        )

        rank_canonical_normal.extend([normal_a, normal_b])

        # visual-follow interpretation:
        # swapped side-a contains original image-b and therefore supports target-b;
        # swapped side-b contains original image-a and therefore supports target-a.
        swap_a = common + (
            image_sha256(swap.get("image_a")),
            normalize_text(normal.get("correct_b")),
            normalize_text(normal.get("incorrect_b")),
        )
        swap_b = common + (
            image_sha256(swap.get("image_b")),
            normalize_text(normal.get("correct_a")),
            normalize_text(normal.get("incorrect_a")),
        )

        rank_canonical_swap.extend([swap_a, swap_b])

    free_mismatches = []

    for pair_id in sorted(valid_pairs):
        for swap_side, normal_counterpart_side in [("a", "b"), ("b", "a")]:
            swap_row = swap_free_idx[(pair_id, swap_side)]
            counterpart = normal_free_idx[
                (pair_id, normal_counterpart_side)
            ]
            original = normal_free_idx[(pair_id, swap_side)]

            counterpart_fields = [
                "lang",
                "target_language",
                "src_text",
                "image_path",
                "gold_candidate_id",
                "correct_translation",
                "option_a",
                "option_b",
                "option_a_id",
                "option_b_id",
                "prompt",
            ]

            for field in counterpart_fields:
                if swap_row.get(field) != counterpart.get(field):
                    free_mismatches.append({
                        "pair_id": pair_id,
                        "swap_side": swap_side,
                        "normal_counterpart_side": normal_counterpart_side,
                        "field": field,
                        "swap": swap_row.get(field),
                        "expected_from_normal_counterpart": counterpart.get(field),
                    })

            optional_counterpart_checks = {
                "swapped_image_path": counterpart.get("image_path"),
                "swapped_gold_candidate_id": counterpart.get("gold_candidate_id"),
                "swapped_correct_translation": counterpart.get("correct_translation"),
            }

            for field, expected_value in optional_counterpart_checks.items():
                if field in swap_row and swap_row.get(field) != expected_value:
                    free_mismatches.append({
                        "pair_id": pair_id,
                        "swap_side": swap_side,
                        "field": field,
                        "swap": swap_row.get(field),
                        "expected": expected_value,
                    })

            optional_original_checks = {
                "original_image_path": original.get("image_path"),
                "original_gold_candidate_id": original.get("gold_candidate_id"),
                "original_correct_translation": original.get("correct_translation"),
            }

            for field, expected_value in optional_original_checks.items():
                if field in swap_row and swap_row.get(field) != expected_value:
                    free_mismatches.append({
                        "pair_id": pair_id,
                        "swap_side": swap_side,
                        "field": field,
                        "swap": swap_row.get(field),
                        "expected": expected_value,
                    })

    normal_free_counter = Counter(
        canonical_free(row)
        for row in normal_free_idx.values()
    )
    swap_free_counter = Counter(
        canonical_free(row)
        for row in swap_free_idx.values()
    )

    rank_counter_equal = (
        Counter(rank_canonical_normal)
        == Counter(rank_canonical_swap)
    )
    free_counter_equal = (
        normal_free_counter == swap_free_counter
    )

    # ------------------------------------------------------------------
    # Cross-language source/image cluster audit
    # ------------------------------------------------------------------
    cluster_rows = []
    clusters: dict[tuple[str, tuple[str, str]], list[dict[str, Any]]] = defaultdict(list)
    source_groups: dict[str, list[str]] = defaultdict(list)
    image_pair_groups: dict[tuple[str, str], list[str]] = defaultdict(list)

    for pair_id in sorted(valid_pairs):
        row = normal_rank_by_id[pair_id]

        src_key = normalize_text(row.get("src_text"))
        image_hashes = tuple(sorted([
            image_sha256(row.get("image_a")),
            image_sha256(row.get("image_b")),
        ]))
        cluster_key = (src_key, image_hashes)

        clusters[cluster_key].append(row)
        source_groups[src_key].append(pair_id)
        image_pair_groups[image_hashes].append(pair_id)

    for index, (cluster_key, rows) in enumerate(
        sorted(clusters.items(), key=lambda item: item[0]),
        start=1,
    ):
        src_key, image_hashes = cluster_key
        cluster_id = f"cluster_{index:04d}"

        for row in sorted(rows, key=lambda x: str(x["pair_id"])):
            cluster_rows.append({
                "cluster_id": cluster_id,
                "pair_id": row["pair_id"],
                "lang": row.get("lang", ""),
                "target_language": row.get("target_language", ""),
                "src_text": row.get("src_text", ""),
                "image_a": row.get("image_a", ""),
                "image_b": row.get("image_b", ""),
                "image_hash_1": image_hashes[0],
                "image_hash_2": image_hashes[1],
                "cluster_n_language_pairs": len(rows),
                "cluster_languages": "|".join(
                    sorted({
                        str(item.get("lang", ""))
                        for item in rows
                    })
                ),
            })

    cluster_csv = OUT / "cross_language_source_image_clusters.csv"
    with cluster_csv.open("w", encoding="utf-8", newline="") as f:
        fieldnames = list(cluster_rows[0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(cluster_rows)

    cluster_size_distribution = Counter(
        len(rows) for rows in clusters.values()
    )

    # ------------------------------------------------------------------
    # Existing Qwen3-VL-8B deterministic-output audit
    # ------------------------------------------------------------------
    output_run_audits = {}

    for run_name, paths in QWEN8_RUNS.items():
        if not all(path.is_file() for path in paths.values()):
            output_run_audits[run_name] = {
                "status": "SKIPPED_MISSING_FILE",
                "paths": {
                    key: str(path)
                    for key, path in paths.items()
                },
            }
            continue

        normal_rank_details = rank_details(paths["normal_rank"])
        swap_rank_details = rank_details(paths["swap_rank"])

        rank_pred_equal = 0
        rank_pred_total = 0
        nll_diffs = []

        for pair_id in sorted(
            set(normal_rank_details) & set(swap_rank_details)
        ):
            normal = normal_rank_details[pair_id]
            swap = swap_rank_details[pair_id]

            checks = [
                (normal.get("pred_b"), swap.get("pred_a")),
                (normal.get("pred_a"), swap.get("pred_b")),
            ]

            for left, right in checks:
                rank_pred_total += 1
                rank_pred_equal += int(left == right)

            nll_checks = [
                (normal.get("nll_pos_b"), swap.get("nll_neg_a")),
                (normal.get("nll_neg_b"), swap.get("nll_pos_a")),
                (normal.get("nll_pos_a"), swap.get("nll_neg_b")),
                (normal.get("nll_neg_a"), swap.get("nll_pos_b")),
            ]

            for left, right in nll_checks:
                ok, diff = almost_equal(left, right)
                if math.isfinite(diff):
                    nll_diffs.append(diff)

        normal_scored = build_free_index(
            read_jsonl(paths["normal_free"]),
            valid_pairs,
        )
        swap_scored = build_free_index(
            read_jsonl(paths["swap_free"]),
            valid_pairs,
        )

        prediction_equal = 0
        candidate_equal = 0
        free_total = 0

        for pair_id in sorted(valid_pairs):
            for swap_side, normal_side in [("a", "b"), ("b", "a")]:
                swap_row = swap_scored[(pair_id, swap_side)]
                normal_row = normal_scored[(pair_id, normal_side)]

                swap_prediction = first_value(
                    swap_row,
                    ["prediction", "pred_text", "pred", "target_text"],
                )
                normal_prediction = first_value(
                    normal_row,
                    ["prediction", "pred_text", "pred", "target_text"],
                )

                free_total += 1
                prediction_equal += int(
                    swap_prediction == normal_prediction
                )
                candidate_equal += int(
                    swap_row.get("pred_candidate_id")
                    == normal_row.get("pred_candidate_id")
                )

        output_run_audits[run_name] = {
            "status": "COMPLETE",
            "rank_prediction_exact_n": rank_pred_equal,
            "rank_prediction_total_n": rank_pred_total,
            "rank_prediction_exact_rate": (
                rank_pred_equal / rank_pred_total
                if rank_pred_total else None
            ),
            "rank_nll_max_abs_difference": (
                max(nll_diffs) if nll_diffs else None
            ),
            "rank_nll_mean_abs_difference": (
                sum(nll_diffs) / len(nll_diffs)
                if nll_diffs else None
            ),
            "freegen_prediction_exact_n": prediction_equal,
            "freegen_prediction_total_n": free_total,
            "freegen_prediction_exact_rate": (
                prediction_equal / free_total
                if free_total else None
            ),
            "freegen_candidate_exact_n": candidate_equal,
            "freegen_candidate_exact_rate": (
                candidate_equal / free_total
                if free_total else None
            ),
            "paths": {
                key: str(path)
                for key, path in paths.items()
            },
        }

    rank_is_permutation = (
        len(rank_mismatches) == 0
        and rank_counter_equal
    )
    free_is_permutation = (
        len(free_mismatches) == 0
        and free_counter_equal
    )

    report = {
        "inputs": {
            "normal_rank_raw_rows": len(normal_rank_all),
            "normal_rank_valid_pairs": len(normal_rank_by_id),
            "normal_freegen_rows": len(normal_free_idx),
            "swap_rank_pairs": len(swap_rank_by_id),
            "swap_freegen_rows": len(swap_free_idx),
            "normal_rank": str(NORMAL_RANK),
            "normal_freegen": str(NORMAL_FREEGEN),
            "swap_rank": str(SWAP_RANK),
            "swap_freegen": str(SWAP_FREEGEN),
        },
        "swap_structure_audit": {
            "rank_mismatch_count": len(rank_mismatches),
            "freegen_mismatch_count": len(free_mismatches),
            "rank_canonical_multiset_equal": rank_counter_equal,
            "freegen_canonical_multiset_equal": free_counter_equal,
            "rank_swap_is_row_permutation": rank_is_permutation,
            "freegen_swap_is_row_permutation": free_is_permutation,
            "delete_swap_as_independent_main_result": (
                rank_is_permutation and free_is_permutation
            ),
            "rank_mismatches_first_100": rank_mismatches[:100],
            "freegen_mismatches_first_100": free_mismatches[:100],
        },
        "image_hash_audit": {
            "unique_image_paths_hashed": len(_hash_cache),
            "missing_image_count": len(_missing_images),
            "missing_images": sorted(_missing_images),
        },
        "cross_language_cluster_audit": {
            "n_language_specific_pairs": len(valid_pairs),
            "n_unique_normalized_sources": len(source_groups),
            "n_unique_image_pairs": len(image_pair_groups),
            "n_unique_source_image_clusters": len(clusters),
            "n_multilingual_source_image_clusters": sum(
                len(rows) > 1 for rows in clusters.values()
            ),
            "cluster_size_distribution": {
                str(size): count
                for size, count in sorted(
                    cluster_size_distribution.items()
                )
            },
            "requires_source_clustered_statistics": any(
                len(rows) > 1 for rows in clusters.values()
            ),
            "cluster_csv": str(cluster_csv),
        },
        "existing_qwen8_output_equivalence": output_run_audits,
    }

    report_path = OUT / "commute_swap_redundancy_cluster_audit.json"
    write_json(report_path, report)

    decision_txt = OUT / "DECISION.txt"
    decision_txt.write_text(
        "\n".join([
            "CoMMuTE matched-vs-swap visual-follow audit",
            "============================================================",
            f"Rank canonical row permutation: {rank_is_permutation}",
            f"FreeGen canonical row permutation: {free_is_permutation}",
            f"Delete swap as independent main result: {rank_is_permutation and free_is_permutation}",
            f"Unique source-image clusters: {len(clusters)}",
            f"Language-specific pairs: {len(valid_pairs)}",
            f"Requires source-clustered statistics: {report['cross_language_cluster_audit']['requires_source_clustered_statistics']}",
            f"Missing images: {len(_missing_images)}",
            "",
            "Full JSON:",
            str(report_path),
            "",
            "Cluster mapping:",
            str(cluster_csv),
        ]) + "\n",
        encoding="utf-8",
    )

    print("=" * 100)
    print("COMMUTE SWAP REDUNDANCY AND CROSS-LANGUAGE CLUSTER AUDIT")
    print("=" * 100)
    print(f"Normal Rank raw / valid: {len(normal_rank_all)} / {len(normal_rank_by_id)}")
    print(f"Normal / swap FreeGen rows: {len(normal_free_idx)} / {len(swap_free_idx)}")
    print(f"Rank structural mismatches: {len(rank_mismatches)}")
    print(f"FreeGen structural mismatches: {len(free_mismatches)}")
    print(f"Rank canonical multiset equal: {rank_counter_equal}")
    print(f"FreeGen canonical multiset equal: {free_counter_equal}")
    print(f"DELETE SWAP AS INDEPENDENT MAIN RESULT: {rank_is_permutation and free_is_permutation}")
    print("-" * 100)
    print(f"Language-specific pairs: {len(valid_pairs)}")
    print(f"Unique normalized sources: {len(source_groups)}")
    print(f"Unique image pairs: {len(image_pair_groups)}")
    print(f"Unique source-image clusters: {len(clusters)}")
    print(f"Multilingual clusters: {sum(len(rows) > 1 for rows in clusters.values())}")
    print(f"Cluster size distribution: {dict(sorted(cluster_size_distribution.items()))}")
    print(f"REQUIRES SOURCE-CLUSTERED STATISTICS: {report['cross_language_cluster_audit']['requires_source_clustered_statistics']}")
    print("-" * 100)

    for run_name, audit in output_run_audits.items():
        print(run_name)
        print(json.dumps(audit, ensure_ascii=False, indent=2))

    print("-" * 100)
    print(f"[OUTPUT] {report_path}")
    print(f"[OUTPUT] {cluster_csv}")
    print(f"[OUTPUT] {decision_txt}")
    print("=" * 100)


if __name__ == "__main__":
    main()
