#!/usr/bin/env python3
import csv
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/mainbody_choice_diagnosis_v1"
ANALYSIS_DIR = BASE / "analysis_semantic_switch_v1"

MODELS = [
    ("qwen3vl_4b", "Qwen3-VL-4B"),
    ("qwen3vl_8b", "Qwen3-VL-8B"),
    ("aya_vision_8b", "Aya-Vision-8B"),
    ("internvl3_8b", "InternVL3-8B"),
    ("gemma3_12b_it", "Gemma-3-12B-IT"),
]

CONDITIONS = [
    ("correct_image", "Correct Image / Choice"),
    ("no_image", "No Image / Choice"),
    ("swapped_image", "Swapped Image / Choice"),
]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    rows = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    return rows


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def rate(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def selected_candidate_id(row):
    label = row.get("pred_label")

    if label == "A":
        return row["option_a_id"]

    if label == "B":
        return row["option_b_id"]

    return None


def selected_visual_candidate_id(row):
    return row.get("visual_expected_candidate_id")


def same_float(a, b, eps=1e-12):
    return abs(float(a) - float(b)) <= eps


def summarize_condition(model_id, model_name, condition, condition_label):
    out_dir = BASE / model_id / condition
    predictions_path = out_dir / "choice_predictions.jsonl"
    old_summary_path = out_dir / "choice_summary.json"

    if not predictions_path.is_file():
        raise FileNotFoundError(predictions_path)

    if not old_summary_path.is_file():
        raise FileNotFoundError(old_summary_path)

    rows = read_jsonl(predictions_path)
    old_summary = read_json(old_summary_path)

    if len(rows) != 912:
        raise RuntimeError(
            f"{model_name}/{condition}: expected 912 rows, got {len(rows)}"
        )

    pair_rows = defaultdict(dict)

    for row in rows:
        pair_id = row["pair_id"]
        side = row["image_side"]

        if side in pair_rows[pair_id]:
            raise RuntimeError(
                f"{model_name}/{condition}: duplicate {pair_id}/{side}"
            )

        pair_rows[pair_id][side] = row

    if len(pair_rows) != 456:
        raise RuntimeError(
            f"{model_name}/{condition}: expected 456 pairs, "
            f"got {len(pair_rows)}"
        )

    parsed_rows = 0
    row_correct = 0
    visual_follow_rows = 0
    visual_follow_rows_eligible = 0

    for row in rows:
        selected = selected_candidate_id(row)

        if selected is not None:
            parsed_rows += 1

        if row.get("pred_label") == row.get("gold_label"):
            row_correct += 1

        visual_expected = selected_visual_candidate_id(row)

        if visual_expected in {"cand_a", "cand_b"}:
            visual_follow_rows_eligible += 1

            if selected == visual_expected:
                visual_follow_rows += 1

    esca_count = 0
    label_switch_count = 0
    semantic_switch_count = 0
    parsed_pair_count = 0
    visual_follow_pair_count = 0
    visual_follow_pair_eligible = 0

    pair_audits = []

    for pair_id in sorted(pair_rows):
        pair = pair_rows[pair_id]

        if set(pair) != {"a", "b"}:
            raise RuntimeError(
                f"{model_name}/{condition}: incomplete pair {pair_id}: "
                f"{sorted(pair)}"
            )

        row_a = pair["a"]
        row_b = pair["b"]

        label_a = row_a.get("pred_label")
        label_b = row_b.get("pred_label")

        candidate_a = selected_candidate_id(row_a)
        candidate_b = selected_candidate_id(row_b)

        parsed_pair = (
            candidate_a in {"cand_a", "cand_b"}
            and candidate_b in {"cand_a", "cand_b"}
        )

        if parsed_pair:
            parsed_pair_count += 1

        esca = bool(
            parsed_pair
            and label_a == row_a["gold_label"]
            and label_b == row_b["gold_label"]
        )

        label_switch = bool(
            parsed_pair
            and label_a != label_b
        )

        semantic_switch = bool(
            parsed_pair
            and candidate_a != candidate_b
        )

        visual_expected_a = selected_visual_candidate_id(row_a)
        visual_expected_b = selected_visual_candidate_id(row_b)

        visual_pair_eligible = (
            visual_expected_a in {"cand_a", "cand_b"}
            and visual_expected_b in {"cand_a", "cand_b"}
        )

        visual_pair_follow = bool(
            parsed_pair
            and visual_pair_eligible
            and candidate_a == visual_expected_a
            and candidate_b == visual_expected_b
        )

        if esca:
            esca_count += 1

        if label_switch:
            label_switch_count += 1

        if semantic_switch:
            semantic_switch_count += 1

        if visual_pair_eligible:
            visual_follow_pair_eligible += 1

        if visual_pair_follow:
            visual_follow_pair_count += 1

        pair_audits.append({
            "model_id": model_id,
            "model_name": model_name,
            "condition": condition,
            "pair_id": pair_id,
            "lang": row_a["lang"],
            "pred_label_a": label_a,
            "pred_label_b": label_b,
            "selected_candidate_a": candidate_a,
            "selected_candidate_b": candidate_b,
            "gold_label_a": row_a["gold_label"],
            "gold_label_b": row_b["gold_label"],
            "gold_candidate_a": row_a["gold_candidate_id"],
            "gold_candidate_b": row_b["gold_candidate_id"],
            "visual_expected_candidate_a": visual_expected_a,
            "visual_expected_candidate_b": visual_expected_b,
            "parsed_pair": parsed_pair,
            "ESCA": esca,
            "label_switch": label_switch,
            "semantic_switch": semantic_switch,
            "visual_pair_follow": visual_pair_follow,
        })

    result = {
        "model_id": model_id,
        "model_name": model_name,
        "condition": condition,
        "setting": condition_label,
        "n_rows": len(rows),
        "n_pairs": len(pair_rows),
        "parse_rate": rate(parsed_rows, len(rows)),
        "RowAcc": rate(row_correct, len(rows)),
        "ESCA": rate(esca_count, len(pair_rows)),
        "label_switch_rate_legacy": rate(
            label_switch_count,
            len(pair_rows),
        ),
        "semantic_switch_rate": rate(
            semantic_switch_count,
            len(pair_rows),
        ),
        "semantic_switch_count": semantic_switch_count,
        "parsed_pair_rate": rate(
            parsed_pair_count,
            len(pair_rows),
        ),
        "visual_follow_row_accuracy": (
            rate(
                visual_follow_rows,
                visual_follow_rows_eligible,
            )
            if visual_follow_rows_eligible
            else None
        ),
        "visual_follow_pair_rate": (
            rate(
                visual_follow_pair_count,
                visual_follow_pair_eligible,
            )
            if visual_follow_pair_eligible
            else None
        ),
        "old_summary_path": str(old_summary_path),
    }

    old_choice = old_summary["choice"]

    checks = {
        "parse_rate": old_choice["parse_rate"],
        "RowAcc": old_choice["RowAcc"],
        "ESCA": old_choice["ESCA"],
        "label_switch_rate_legacy": old_choice["Switch"],
    }

    for field, old_value in checks.items():
        new_value = result[field]

        if not same_float(new_value, old_value):
            raise RuntimeError(
                f"{model_name}/{condition}: original metric mismatch "
                f"for {field}: recomputed={new_value}, old={old_value}"
            )

    return result, pair_audits


def fmt(value):
    if value is None:
        return "-"

    return f"{float(value):.4f}"


def main():
    if ANALYSIS_DIR.exists():
        raise FileExistsError(
            f"Analysis directory already exists: {ANALYSIS_DIR}"
        )

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=False)

    summaries = []
    all_pair_audits = []

    for model_id, model_name in MODELS:
        for condition, condition_label in CONDITIONS:
            summary, pair_audits = summarize_condition(
                model_id=model_id,
                model_name=model_name,
                condition=condition,
                condition_label=condition_label,
            )

            summaries.append(summary)
            all_pair_audits.extend(pair_audits)

    if len(summaries) != 15:
        raise RuntimeError(
            f"Expected 15 model-condition summaries, got {len(summaries)}"
        )

    if len(all_pair_audits) != 5 * 3 * 456:
        raise RuntimeError(
            f"Unexpected pair-audit rows: {len(all_pair_audits)}"
        )

    write_json(
        ANALYSIS_DIR / "semantic_switch_corrected_summary.json",
        {
            "analysis_version": "mainbody_choice_semantic_switch_v1",
            "definition": {
                "legacy_label_switch": (
                    "Whether predicted A/B letters differ across image sides. "
                    "Retained only for audit; invalid as semantic switch when "
                    "option ordering differs across sides."
                ),
                "semantic_switch": (
                    "Whether the selected candidate identity "
                    "(cand_a versus cand_b) differs across image sides after "
                    "mapping each predicted A/B label through that row's "
                    "option_a_id and option_b_id."
                ),
                "unmodified_metrics": [
                    "parse_rate",
                    "RowAcc",
                    "ESCA",
                    "visual_follow_row_accuracy",
                    "visual_follow_pair_rate",
                ],
            },
            "summaries": summaries,
        },
    )

    write_jsonl(
        ANALYSIS_DIR / "semantic_switch_pair_audit.jsonl",
        all_pair_audits,
    )

    with (ANALYSIS_DIR / "semantic_switch_corrected_table.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model_id",
                "model_name",
                "condition",
                "setting",
                "n_rows",
                "n_pairs",
                "parse_rate",
                "RowAcc",
                "ESCA",
                "label_switch_rate_legacy",
                "semantic_switch_rate",
                "semantic_switch_count",
                "parsed_pair_rate",
                "visual_follow_row_accuracy",
                "visual_follow_pair_rate",
                "old_summary_path",
            ],
        )

        writer.writeheader()
        writer.writerows(summaries)

    lines = []
    lines.append("# Mainbody Choice Diagnosis: Semantic Switch Correction")
    lines.append("")
    lines.append(
        "Semantic Switch maps each predicted A/B label back to its selected "
        "candidate identity (`cand_a` or `cand_b`) before comparing the two "
        "image sides. The previous label-level Switch is retained only as an "
        "audit field."
    )
    lines.append("")
    lines.append(
        "| Model | Setting | Row Acc | ESCA | "
        "Legacy Label Switch | Semantic Switch | "
        "Visual-Follow Pair |"
    )
    lines.append(
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |"
    )

    for row in summaries:
        lines.append(
            f"| {row['model_name']} | {row['setting']} | "
            f"{fmt(row['RowAcc'])} | "
            f"{fmt(row['ESCA'])} | "
            f"{fmt(row['label_switch_rate_legacy'])} | "
            f"{fmt(row['semantic_switch_rate'])} | "
            f"{fmt(row['visual_follow_pair_rate'])} |"
        )

    (ANALYSIS_DIR / "semantic_switch_corrected_table.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("=" * 120)
    print("MAINBODY_CHOICE_SEMANTIC_SWITCH_CORRECTION_COMPLETE")
    print("analysis_dir:", ANALYSIS_DIR)
    print("summary_json:", (
        ANALYSIS_DIR / "semantic_switch_corrected_summary.json"
    ))
    print("table_csv:", (
        ANALYSIS_DIR / "semantic_switch_corrected_table.csv"
    ))
    print("table_md:", (
        ANALYSIS_DIR / "semantic_switch_corrected_table.md"
    ))
    print("pair_audit:", (
        ANALYSIS_DIR / "semantic_switch_pair_audit.jsonl"
    ))
    print()
    print(
        "| Model | Setting | Row Acc | ESCA | "
        "Legacy Label Switch | Semantic Switch | "
        "Visual-Follow Pair |"
    )
    print(
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |"
    )

    for row in summaries:
        print(
            f"| {row['model_name']} | {row['setting']} | "
            f"{fmt(row['RowAcc'])} | "
            f"{fmt(row['ESCA'])} | "
            f"{fmt(row['label_switch_rate_legacy'])} | "
            f"{fmt(row['semantic_switch_rate'])} | "
            f"{fmt(row['visual_follow_pair_rate'])} |"
        )

    print("=" * 120)


if __name__ == "__main__":
    main()
