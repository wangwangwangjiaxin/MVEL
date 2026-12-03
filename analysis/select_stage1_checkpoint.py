#!/usr/bin/env python3

import argparse
import csv
import json
import re
from pathlib import Path


def flatten(obj, prefix=""):
    output = {}

    if isinstance(obj, dict):
        for key, value in obj.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            output.update(flatten(value, child))
    else:
        output[prefix] = obj

    return output


def numeric_items(flat):
    result = {}

    for key, value in flat.items():
        if isinstance(value, bool):
            continue

        try:
            result[key] = float(value)
        except (TypeError, ValueError):
            continue

    return result


def pick_metric(values, token_groups, forbidden=()):
    lowered = {
        key: key.lower().replace("-", "_")
        for key in values
    }

    for tokens in token_groups:
        matches = []

        for key, normalized in lowered.items():
            if all(token in normalized for token in tokens):
                if any(token in normalized for token in forbidden):
                    continue
                matches.append(key)

        if matches:
            matches.sort(key=lambda item: (len(item), item))
            key = matches[0]
            return key, values[key]

    raise KeyError(
        "Metric not found. Available numeric fields:\n"
        + "\n".join(sorted(values))
    )


def load_rows(directory, model_tag):
    directory = Path(directory)

    files = sorted(
        directory.rglob(
            "*dev_freegen_vida3am_summary.json"
        )
    )

    rows = []

    for path in files:
        match = re.search(r"checkpoint-(\d+)", path.name)

        if match is None:
            continue

        step = int(match.group(1))

        data = json.loads(path.read_text(encoding="utf-8"))
        values = numeric_items(flatten(data))

        esca_key, esca = pick_metric(
            values,
            [
                ("vida", "freegen", "esca"),
                ("vida", "esca"),
                ("freegen", "esca"),
            ],
            forbidden=("rank",),
        )

        bleu_key, bleu = pick_metric(
            values,
            [
                ("3am", "bleu"),
                ("threeam", "bleu"),
            ],
            forbidden=("vida",),
        )

        rows.append(
            {
                "model_tag": model_tag,
                "checkpoint": f"checkpoint-{step}",
                "checkpoint_step": step,
                "vida_freegen_esca": esca,
                "threeam_bleu": bleu,
                "vida_esca_source_key": esca_key,
                "threeam_bleu_source_key": bleu_key,
                "summary_path": str(path),
            }
        )

    rows.sort(key=lambda row: row["checkpoint_step"])

    expected = list(range(100, 1001, 100))
    found = [row["checkpoint_step"] for row in rows]

    if found != expected:
        raise RuntimeError(
            f"{model_tag}: expected checkpoints {expected}, "
            f"found {found}"
        )

    return rows


def choose_best(rows):
    return sorted(
        rows,
        key=lambda row: (
            -row["vida_freegen_esca"],
            -row["threeam_bleu"],
            row["checkpoint_step"],
        ),
    )[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--aya-freegen-dir", required=True)
    parser.add_argument("--gemma-freegen-dir", required=True)
    parser.add_argument("--aya-run-dir", required=True)
    parser.add_argument("--gemma-run-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    aya_rows = load_rows(
        args.aya_freegen_dir,
        "aya_vision_8b",
    )
    gemma_rows = load_rows(
        args.gemma_freegen_dir,
        "gemma3_12b_it",
    )

    aya_best = choose_best(aya_rows)
    gemma_best = choose_best(gemma_rows)

    aya_best["adapter_path"] = str(
        Path(args.aya_run_dir) / aya_best["checkpoint"]
    )
    gemma_best["adapter_path"] = str(
        Path(args.gemma_run_dir) / gemma_best["checkpoint"]
    )

    all_rows = aya_rows + gemma_rows

    csv_path = output_dir / "stage1_full_dev_all_checkpoints.csv"

    with open(csv_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(all_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(all_rows)

    result = {
        "protocol": "stage1_vida3am_full_dev_selection_v1",
        "selection_data": {
            "vida_paired_dev_pairs": 31,
            "threeam_dev_rows": 200,
            "threeam_dev_file": (
                "data/"
                "protocol_v2_priorconflict/"
                "3am_dev_selection_200_seed20260705.jsonl"
            ),
            "commute_test_used": False,
        },
        "selection_rule": (
            "maximize VIDA FreeGen ESCA; "
            "tie-break by higher 3AM BLEU; "
            "then earlier checkpoint"
        ),
        "aya_vision_8b": aya_best,
        "gemma3_12b_it": gemma_best,
    }

    result_path = output_dir / "stage1_best_checkpoints.json"
    result_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    (output_dir / "BEST_AYA_STAGE1_CHECKPOINT.txt").write_text(
        aya_best["adapter_path"] + "\n",
        encoding="utf-8",
    )
    (output_dir / "BEST_GEMMA_STAGE1_CHECKPOINT.txt").write_text(
        gemma_best["adapter_path"] + "\n",
        encoding="utf-8",
    )

    print("=" * 100)
    print(
        "[AYA BEST]",
        aya_best["checkpoint"],
        "VIDA FreeGen ESCA=",
        aya_best["vida_freegen_esca"],
        "3AM BLEU=",
        aya_best["threeam_bleu"],
    )
    print(aya_best["adapter_path"])

    print("=" * 100)
    print(
        "[GEMMA BEST]",
        gemma_best["checkpoint"],
        "VIDA FreeGen ESCA=",
        gemma_best["vida_freegen_esca"],
        "3AM BLEU=",
        gemma_best["threeam_bleu"],
    )
    print(gemma_best["adapter_path"])

    print("[DONE]", result_path)


if __name__ == "__main__":
    main()
