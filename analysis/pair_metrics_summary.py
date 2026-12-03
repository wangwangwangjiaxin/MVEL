#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def read_jsonl(path: Path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True)
    parser.add_argument("--normal-dir", type=Path, required=True)
    args = parser.parse_args()

    rank_path = args.normal_dir / "commute_rank_details.json"
    free_path = (
        args.normal_dir
        / "formal_metrics"
        / "commute_freegen_scored_predictions.jsonl"
    )

    rank_obj = json.loads(
        rank_path.read_text(encoding="utf-8")
    )
    rank_rows = (
        rank_obj["details"]
        if isinstance(rank_obj, dict)
        else rank_obj
    )

    rank_by_pair = {
        str(row["pair_id"]): bool(row["ESCA"])
        for row in rank_rows
    }

    free_by_pair = defaultdict(list)
    for row in read_jsonl(free_path):
        free_by_pair[str(row["pair_id"])].append(
            bool(row["ok"])
        )

    pair_ids = sorted(
        set(rank_by_pair) & set(free_by_pair)
    )

    if len(pair_ids) != 456:
        raise RuntimeError(
            f"Expected 456 common pairs, found {len(pair_ids)}"
        )

    invalid = {
        pair_id: len(free_by_pair[pair_id])
        for pair_id in pair_ids
        if len(free_by_pair[pair_id]) != 2
    }
    if invalid:
        raise RuntimeError(
            f"FreeGen rows per pair are not all two: {invalid}"
        )

    counts = {
        "R1F1": 0,
        "R1F0": 0,
        "R0F1": 0,
        "R0F0": 0,
    }

    pair_rows = []

    for pair_id in pair_ids:
        rank_ok = rank_by_pair[pair_id]
        free_ok = all(free_by_pair[pair_id])
        joint_ok = rank_ok and free_ok

        counts[f"R{int(rank_ok)}F{int(free_ok)}"] += 1

        pair_rows.append(
            {
                "pair_id": pair_id,
                "rank": int(rank_ok),
                "freegen": int(free_ok),
                "joint": int(joint_ok),
            }
        )

    n_pairs = len(pair_ids)
    rank_n = counts["R1F1"] + counts["R1F0"]
    free_n = counts["R1F1"] + counts["R0F1"]
    joint_n = counts["R1F1"]

    summary = {
        "method": args.method,
        "condition": "normal_matched_image",
        "n_pairs": n_pairs,
        "rank_success_n": rank_n,
        "freegen_success_n": free_n,
        "joint_success_n": joint_n,
        "Rank_ESCA": rank_n / n_pairs,
        "FreeGen_ESCA": free_n / n_pairs,
        "Joint_Success": joint_n / n_pairs,
        "P_FreeGen_given_Rank": (
            joint_n / rank_n if rank_n else None
        ),
        "Rank_FreeGen_Gap": (
            rank_n - free_n
        ) / n_pairs,
        **counts,
    }

    json_path = args.normal_dir / "normal_pair_metrics.json"
    csv_path = args.normal_dir / "normal_pair_metrics.csv"
    pair_path = args.normal_dir / "normal_pair_outcomes.csv"

    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )

    with csv_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(summary.keys()),
        )
        writer.writeheader()
        writer.writerow(summary)

    with pair_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "pair_id",
                "rank",
                "freegen",
                "joint",
            ],
        )
        writer.writeheader()
        writer.writerows(pair_rows)

    print(
        "[NORMAL]",
        json.dumps(summary, ensure_ascii=False),
    )
    print("[DONE]", json_path)
    print("[DONE]", csv_path)
    print("[DONE]", pair_path)


if __name__ == "__main__":
    main()
