#!/usr/bin/env python3
import csv
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

CHOICE_BASE = ROOT / "outputs/mainbody_choice_diagnosis_v1"
FORMAL_BASE = ROOT / "outputs/frozen_diagnosis_v1"
OUT_DIR = ROOT / "outputs/diagnosis_transmission_language_analysis_v1"

MODELS = [
    ("qwen3vl_4b", "Qwen3-VL-4B"),
    ("qwen3vl_8b", "Qwen3-VL-8B"),
    ("aya_vision_8b", "Aya-Vision-8B"),
    ("internvl3_8b", "InternVL3-8B"),
    ("gemma3_12b_it", "Gemma-3-12B-IT"),
]

LANGS = ["de", "fr", "cs"]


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


def write_csv(path, rows):
    if not rows:
        raise RuntimeError(f"No rows to write: {path}")

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def rate(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def as_bool(value):
    if isinstance(value, bool):
        return value

    if isinstance(value, (int, float)):
        return bool(value)

    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "y", "t"}:
            return True
        if normalized in {"false", "0", "no", "n", "f", ""}:
            return False

    raise ValueError(f"Cannot parse bool from {value!r}")


def fmt(value):
    if value is None:
        return "-"
    return f"{float(value):.4f}"


def selected_candidate_id(row):
    label = row.get("pred_label")

    if label == "A":
        return row["option_a_id"]

    if label == "B":
        return row["option_b_id"]

    return None


def build_choice_pairs(rows, model_name, condition):
    if len(rows) != 912:
        raise RuntimeError(
            f"{model_name}/{condition}: expected 912 rows, got {len(rows)}"
        )

    grouped = defaultdict(dict)

    for row in rows:
        pair_id = row["pair_id"]
        side = row["image_side"]

        if side in grouped[pair_id]:
            raise RuntimeError(
                f"{model_name}/{condition}: duplicate {pair_id}/{side}"
            )

        grouped[pair_id][side] = row

    if len(grouped) != 456:
        raise RuntimeError(
            f"{model_name}/{condition}: expected 456 pairs, got {len(grouped)}"
        )

    pair_metrics = {}

    for pair_id, pair in grouped.items():
        if set(pair) != {"a", "b"}:
            raise RuntimeError(
                f"{model_name}/{condition}: incomplete pair {pair_id}"
            )

        row_a = pair["a"]
        row_b = pair["b"]

        if row_a["lang"] != row_b["lang"]:
            raise RuntimeError(
                f"{model_name}/{condition}: inconsistent language in {pair_id}"
            )

        pred_a = row_a.get("pred_label")
        pred_b = row_b.get("pred_label")

        selected_a = selected_candidate_id(row_a)
        selected_b = selected_candidate_id(row_b)

        parsed_pair = (
            selected_a in {"cand_a", "cand_b"}
            and selected_b in {"cand_a", "cand_b"}
        )

        esca = bool(
            parsed_pair
            and pred_a == row_a["gold_label"]
            and pred_b == row_b["gold_label"]
        )

        semantic_switch = bool(
            parsed_pair
            and selected_a != selected_b
        )

        visual_a = row_a.get("visual_expected_candidate_id")
        visual_b = row_b.get("visual_expected_candidate_id")

        visual_follow_eligible = (
            visual_a in {"cand_a", "cand_b"}
            and visual_b in {"cand_a", "cand_b"}
        )

        visual_follow = bool(
            parsed_pair
            and visual_follow_eligible
            and selected_a == visual_a
            and selected_b == visual_b
        )

        pair_metrics[pair_id] = {
            "pair_id": pair_id,
            "lang": row_a["lang"],
            "row_a_correct": bool(pred_a == row_a["gold_label"]),
            "row_b_correct": bool(pred_b == row_b["gold_label"]),
            "row_correct_count": int(pred_a == row_a["gold_label"]) + int(
                pred_b == row_b["gold_label"]
            ),
            "parsed_pair": parsed_pair,
            "ESCA": esca,
            "semantic_switch": semantic_switch,
            "visual_follow_eligible": visual_follow_eligible,
            "visual_follow": visual_follow,
        }

    return pair_metrics


def build_freegen_pairs(rows, model_name):
    if len(rows) != 912:
        raise RuntimeError(
            f"{model_name}/freegen: expected 912 rows, got {len(rows)}"
        )

    grouped = defaultdict(dict)

    for row in rows:
        pair_id = row["pair_id"]
        side = row["image_side"]

        if side in grouped[pair_id]:
            raise RuntimeError(
                f"{model_name}/freegen: duplicate {pair_id}/{side}"
            )

        grouped[pair_id][side] = row

    if len(grouped) != 456:
        raise RuntimeError(
            f"{model_name}/freegen: expected 456 pairs, got {len(grouped)}"
        )

    pair_metrics = {}

    for pair_id, pair in grouped.items():
        if set(pair) != {"a", "b"}:
            raise RuntimeError(
                f"{model_name}/freegen: incomplete pair {pair_id}"
            )

        row_a = pair["a"]
        row_b = pair["b"]

        if row_a["lang"] != row_b["lang"]:
            raise RuntimeError(
                f"{model_name}/freegen: inconsistent language in {pair_id}"
            )

        ok_a = as_bool(row_a["ok"])
        ok_b = as_bool(row_b["ok"])

        pair_metrics[pair_id] = {
            "pair_id": pair_id,
            "lang": row_a["lang"],
            "row_correct_count": int(ok_a) + int(ok_b),
            "ESCA": bool(ok_a and ok_b),
        }

    return pair_metrics


def build_rank_pairs(rank_obj, model_name):
    details = rank_obj.get("details")

    if not isinstance(details, list):
        raise RuntimeError(f"{model_name}/rank: missing details list")

    if len(details) != 456:
        raise RuntimeError(
            f"{model_name}/rank: expected 456 details, got {len(details)}"
        )

    pair_metrics = {}

    for item in details:
        pair_id = item["pair_id"]

        if pair_id in pair_metrics:
            raise RuntimeError(
                f"{model_name}/rank: duplicate {pair_id}"
            )

        pair_metrics[pair_id] = {
            "pair_id": pair_id,
            "lang": item["lang"],
            "ESCA": as_bool(item["ESCA"]),
            "Switch": as_bool(item["Switch"]),
            "margin_a": float(item["margin_a"]),
            "margin_b": float(item["margin_b"]),
        }

    return pair_metrics


def matrix(choice_or_rank_pairs, freegen_pairs, label, model_name, lang=None):
    if lang is None:
        ids = sorted(choice_or_rank_pairs)
    else:
        ids = sorted(
            pair_id
            for pair_id, item in choice_or_rank_pairs.items()
            if item["lang"] == lang
        )

    if not ids:
        raise RuntimeError(
            f"{model_name}/{label}: no pairs for lang={lang}"
        )

    counts = {
        "decision1_freegen1": 0,
        "decision1_freegen0": 0,
        "decision0_freegen1": 0,
        "decision0_freegen0": 0,
    }

    for pair_id in ids:
        if pair_id not in freegen_pairs:
            raise RuntimeError(
                f"{model_name}/{label}: FreeGen missing {pair_id}"
            )

        decision_ok = choice_or_rank_pairs[pair_id]["ESCA"]
        freegen_ok = freegen_pairs[pair_id]["ESCA"]

        if decision_ok and freegen_ok:
            counts["decision1_freegen1"] += 1
        elif decision_ok and not freegen_ok:
            counts["decision1_freegen0"] += 1
        elif not decision_ok and freegen_ok:
            counts["decision0_freegen1"] += 1
        else:
            counts["decision0_freegen0"] += 1

    total = sum(counts.values())

    if total != len(ids):
        raise RuntimeError(
            f"{model_name}/{label}: matrix total mismatch"
        )

    decision_success = (
        counts["decision1_freegen1"]
        + counts["decision1_freegen0"]
    )

    freegen_success = (
        counts["decision1_freegen1"]
        + counts["decision0_freegen1"]
    )

    return {
        "n_pairs": total,
        **counts,
        "decision_ESCA": rate(decision_success, total),
        "freegen_ESCA": rate(freegen_success, total),
        "gap": rate(decision_success - freegen_success, total),
        "conditional_transmission_failure": rate(
            counts["decision1_freegen0"],
            decision_success,
        ),
    }


def aggregate_choice(pair_metrics, lang=None):
    values = list(pair_metrics.values())

    if lang is not None:
        values = [item for item in values if item["lang"] == lang]

    if not values:
        raise RuntimeError(f"Choice aggregation empty for lang={lang}")

    n_pairs = len(values)
    n_rows = 2 * n_pairs

    return {
        "n_pairs": n_pairs,
        "RowAcc": rate(
            sum(item["row_correct_count"] for item in values),
            n_rows,
        ),
        "ESCA": rate(
            sum(int(item["ESCA"]) for item in values),
            n_pairs,
        ),
        "SemanticSwitch": rate(
            sum(int(item["semantic_switch"]) for item in values),
            n_pairs,
        ),
        "VisualFollowPair": (
            rate(
                sum(
                    int(item["visual_follow"])
                    for item in values
                    if item["visual_follow_eligible"]
                ),
                sum(
                    int(item["visual_follow_eligible"])
                    for item in values
                ),
            )
            if any(item["visual_follow_eligible"] for item in values)
            else None
        ),
    }


def aggregate_freegen(pair_metrics, lang=None):
    values = list(pair_metrics.values())

    if lang is not None:
        values = [item for item in values if item["lang"] == lang]

    if not values:
        raise RuntimeError(f"FreeGen aggregation empty for lang={lang}")

    n_pairs = len(values)
    n_rows = 2 * n_pairs

    return {
        "n_pairs": n_pairs,
        "RowAcc": rate(
            sum(item["row_correct_count"] for item in values),
            n_rows,
        ),
        "ESCA": rate(
            sum(int(item["ESCA"]) for item in values),
            n_pairs,
        ),
    }


def aggregate_rank(pair_metrics, lang=None):
    values = list(pair_metrics.values())

    if lang is not None:
        values = [item for item in values if item["lang"] == lang]

    if not values:
        raise RuntimeError(f"Rank aggregation empty for lang={lang}")

    n_pairs = len(values)

    return {
        "n_pairs": n_pairs,
        "ESCA": rate(
            sum(int(item["ESCA"]) for item in values),
            n_pairs,
        ),
        "Switch": rate(
            sum(int(item["Switch"]) for item in values),
            n_pairs,
        ),
        "Margin": (
            sum(
                (item["margin_a"] + item["margin_b"]) / 2.0
                for item in values
            )
            / n_pairs
        ),
    }


def main():
    if OUT_DIR.exists():
        raise FileExistsError(
            f"Analysis directory already exists: {OUT_DIR}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=False)

    global_rows = []
    language_rows = []
    integrity = []

    for model_id, model_name in MODELS:
        choice_correct_rows = read_jsonl(
            CHOICE_BASE / model_id / "correct_image" / "choice_predictions.jsonl"
        )
        choice_text_rows = read_jsonl(
            CHOICE_BASE / model_id / "no_image" / "choice_predictions.jsonl"
        )
        choice_swapped_rows = read_jsonl(
            CHOICE_BASE / model_id / "swapped_image" / "choice_predictions.jsonl"
        )

        freegen_rows = read_jsonl(
            FORMAL_BASE / model_id / "matched_image"
            / "commute_freegen_scored_predictions.jsonl"
        )
        rank_obj = read_json(
            FORMAL_BASE / model_id / "matched_image"
            / "commute_rank_details.json"
        )

        choice_correct = build_choice_pairs(
            choice_correct_rows,
            model_name,
            "correct_image",
        )
        choice_text = build_choice_pairs(
            choice_text_rows,
            model_name,
            "no_image",
        )
        choice_swapped = build_choice_pairs(
            choice_swapped_rows,
            model_name,
            "swapped_image",
        )
        freegen = build_freegen_pairs(freegen_rows, model_name)
        rank = build_rank_pairs(rank_obj, model_name)

        expected_ids = set(choice_correct)

        for name, data in [
            ("choice_text", choice_text),
            ("choice_swapped", choice_swapped),
            ("freegen", freegen),
            ("rank", rank),
        ]:
            if set(data) != expected_ids:
                raise RuntimeError(
                    f"{model_name}: pair-set mismatch for {name}"
                )

        correct_agg = aggregate_choice(choice_correct)
        text_agg = aggregate_choice(choice_text)
        swapped_agg = aggregate_choice(choice_swapped)
        freegen_agg = aggregate_freegen(freegen)
        rank_agg = aggregate_rank(rank)

        choice_matrix = matrix(
            choice_correct,
            freegen,
            "choice_to_freegen",
            model_name,
        )
        rank_matrix = matrix(
            rank,
            freegen,
            "rank_to_freegen",
            model_name,
        )

        global_rows.append({
            "model_id": model_id,
            "model_name": model_name,
            "n_pairs": correct_agg["n_pairs"],
            "choice_correct_RowAcc": correct_agg["RowAcc"],
            "choice_correct_ESCA": correct_agg["ESCA"],
            "choice_correct_SemanticSwitch": correct_agg["SemanticSwitch"],
            "choice_noimage_RowAcc": text_agg["RowAcc"],
            "choice_noimage_ESCA": text_agg["ESCA"],
            "choice_noimage_SemanticSwitch": text_agg["SemanticSwitch"],
            "choice_swapped_RowAcc_original_gold": swapped_agg["RowAcc"],
            "choice_swapped_ESCA_original_gold": swapped_agg["ESCA"],
            "choice_swapped_SemanticSwitch": swapped_agg["SemanticSwitch"],
            "choice_swapped_VisualFollowPair": swapped_agg["VisualFollowPair"],
            "freegen_matched_RowAcc": freegen_agg["RowAcc"],
            "freegen_matched_ESCA": freegen_agg["ESCA"],
            "choice_to_freegen_11": choice_matrix["decision1_freegen1"],
            "choice_to_freegen_10": choice_matrix["decision1_freegen0"],
            "choice_to_freegen_01": choice_matrix["decision0_freegen1"],
            "choice_to_freegen_00": choice_matrix["decision0_freegen0"],
            "choice_to_freegen_conditional_failure": (
                choice_matrix["conditional_transmission_failure"]
            ),
            "rank_matched_ESCA": rank_agg["ESCA"],
            "rank_matched_Switch": rank_agg["Switch"],
            "rank_matched_Margin": rank_agg["Margin"],
            "rank_to_freegen_11": rank_matrix["decision1_freegen1"],
            "rank_to_freegen_10": rank_matrix["decision1_freegen0"],
            "rank_to_freegen_01": rank_matrix["decision0_freegen1"],
            "rank_to_freegen_00": rank_matrix["decision0_freegen0"],
            "rank_to_freegen_conditional_failure": (
                rank_matrix["conditional_transmission_failure"]
            ),
        })

        integrity.append({
            "model_id": model_id,
            "model_name": model_name,
            "pair_count": len(expected_ids),
            "pair_set_alignment": "passed",
            "choice_correct_esca_recomputed": correct_agg["ESCA"],
            "freegen_esca_recomputed": freegen_agg["ESCA"],
            "rank_esca_recomputed": rank_agg["ESCA"],
        })

        for lang in LANGS:
            correct_lang = aggregate_choice(choice_correct, lang)
            text_lang = aggregate_choice(choice_text, lang)
            swapped_lang = aggregate_choice(choice_swapped, lang)
            freegen_lang = aggregate_freegen(freegen, lang)
            rank_lang = aggregate_rank(rank, lang)

            choice_lang_matrix = matrix(
                choice_correct,
                freegen,
                "choice_to_freegen",
                model_name,
                lang=lang,
            )
            rank_lang_matrix = matrix(
                rank,
                freegen,
                "rank_to_freegen",
                model_name,
                lang=lang,
            )

            language_rows.append({
                "model_id": model_id,
                "model_name": model_name,
                "lang": lang,
                "n_pairs": correct_lang["n_pairs"],
                "choice_correct_RowAcc": correct_lang["RowAcc"],
                "choice_correct_ESCA": correct_lang["ESCA"],
                "choice_correct_SemanticSwitch": (
                    correct_lang["SemanticSwitch"]
                ),
                "choice_noimage_RowAcc": text_lang["RowAcc"],
                "choice_noimage_ESCA": text_lang["ESCA"],
                "choice_noimage_SemanticSwitch": (
                    text_lang["SemanticSwitch"]
                ),
                "choice_swapped_ESCA_original_gold": swapped_lang["ESCA"],
                "choice_swapped_SemanticSwitch": (
                    swapped_lang["SemanticSwitch"]
                ),
                "choice_swapped_VisualFollowPair": (
                    swapped_lang["VisualFollowPair"]
                ),
                "freegen_matched_RowAcc": freegen_lang["RowAcc"],
                "freegen_matched_ESCA": freegen_lang["ESCA"],
                "choice_to_freegen_11": (
                    choice_lang_matrix["decision1_freegen1"]
                ),
                "choice_to_freegen_10": (
                    choice_lang_matrix["decision1_freegen0"]
                ),
                "choice_to_freegen_01": (
                    choice_lang_matrix["decision0_freegen1"]
                ),
                "choice_to_freegen_00": (
                    choice_lang_matrix["decision0_freegen0"]
                ),
                "choice_to_freegen_conditional_failure": (
                    choice_lang_matrix["conditional_transmission_failure"]
                ),
                "rank_matched_ESCA": rank_lang["ESCA"],
                "rank_matched_Switch": rank_lang["Switch"],
                "rank_matched_Margin": rank_lang["Margin"],
                "rank_to_freegen_11": (
                    rank_lang_matrix["decision1_freegen1"]
                ),
                "rank_to_freegen_10": (
                    rank_lang_matrix["decision1_freegen0"]
                ),
                "rank_to_freegen_01": (
                    rank_lang_matrix["decision0_freegen1"]
                ),
                "rank_to_freegen_00": (
                    rank_lang_matrix["decision0_freegen0"]
                ),
                "rank_to_freegen_conditional_failure": (
                    rank_lang_matrix["conditional_transmission_failure"]
                ),
            })

    write_csv(OUT_DIR / "global_five_model_summary.csv", global_rows)
    write_csv(OUT_DIR / "languagewise_five_model_summary.csv", language_rows)
    write_json(OUT_DIR / "integrity_audit.json", integrity)

    pooled_by_lang = []

    for lang in LANGS:
        rows = [item for item in language_rows if item["lang"] == lang]

        def pooled_rate(numer_key, denom_key):
            numerator = sum(float(item[numer_key]) for item in rows)
            denominator = sum(float(item[denom_key]) for item in rows)
            return rate(numerator, denominator)

        n_pairs = sum(int(item["n_pairs"]) for item in rows)

        choice_11 = sum(int(item["choice_to_freegen_11"]) for item in rows)
        choice_10 = sum(int(item["choice_to_freegen_10"]) for item in rows)
        choice_01 = sum(int(item["choice_to_freegen_01"]) for item in rows)
        choice_00 = sum(int(item["choice_to_freegen_00"]) for item in rows)

        rank_11 = sum(int(item["rank_to_freegen_11"]) for item in rows)
        rank_10 = sum(int(item["rank_to_freegen_10"]) for item in rows)
        rank_01 = sum(int(item["rank_to_freegen_01"]) for item in rows)
        rank_00 = sum(int(item["rank_to_freegen_00"]) for item in rows)

        pooled_by_lang.append({
            "lang": lang,
            "n_pair_model_cases": n_pairs,
            "choice_correct_ESCA_macro": sum(
                item["choice_correct_ESCA"] for item in rows
            ) / len(rows),
            "choice_noimage_ESCA_macro": sum(
                item["choice_noimage_ESCA"] for item in rows
            ) / len(rows),
            "choice_swapped_VisualFollow_macro": sum(
                item["choice_swapped_VisualFollowPair"] for item in rows
            ) / len(rows),
            "freegen_ESCA_macro": sum(
                item["freegen_matched_ESCA"] for item in rows
            ) / len(rows),
            "choice_to_freegen_11": choice_11,
            "choice_to_freegen_10": choice_10,
            "choice_to_freegen_01": choice_01,
            "choice_to_freegen_00": choice_00,
            "choice_to_freegen_conditional_failure": rate(
                choice_10,
                choice_11 + choice_10,
            ),
            "rank_ESCA_macro": sum(
                item["rank_matched_ESCA"] for item in rows
            ) / len(rows),
            "rank_to_freegen_11": rank_11,
            "rank_to_freegen_10": rank_10,
            "rank_to_freegen_01": rank_01,
            "rank_to_freegen_00": rank_00,
            "rank_to_freegen_conditional_failure": rate(
                rank_10,
                rank_11 + rank_10,
            ),
        })

    write_csv(OUT_DIR / "languagewise_pooled_summary.csv", pooled_by_lang)

    lines = []
    lines.append("# MVEL Diagnostic Post-analysis")
    lines.append("")
    lines.append(
        "This directory is generated from existing saved predictions only. "
        "No model inference was rerun."
    )
    lines.append("")
    lines.append("## 1. Choice → FreeGen Pair-level Transmission")
    lines.append("")
    lines.append(
        "| Model | Choice=1, FreeGen=1 | Choice=1, FreeGen=0 | "
        "Choice=0, FreeGen=1 | Choice=0, FreeGen=0 | "
        "P(FreeGen=0 \\| Choice=1) |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")

    for item in global_rows:
        lines.append(
            f"| {item['model_name']} | "
            f"{item['choice_to_freegen_11']} | "
            f"{item['choice_to_freegen_10']} | "
            f"{item['choice_to_freegen_01']} | "
            f"{item['choice_to_freegen_00']} | "
            f"{fmt(item['choice_to_freegen_conditional_failure'])} |"
        )

    lines.append("")
    lines.append("## 2. Language-wise Pooled Results")
    lines.append("")
    lines.append(
        "| Lang | Pair-model cases | Choice ESCA | No-image Choice ESCA | "
        "Swapped Visual-Follow | FreeGen ESCA | "
        "Choice→FreeGen failure | Rank ESCA | Rank→FreeGen failure |"
    )
    lines.append(
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )

    for item in pooled_by_lang:
        lines.append(
            f"| {item['lang']} | "
            f"{item['n_pair_model_cases']} | "
            f"{fmt(item['choice_correct_ESCA_macro'])} | "
            f"{fmt(item['choice_noimage_ESCA_macro'])} | "
            f"{fmt(item['choice_swapped_VisualFollow_macro'])} | "
            f"{fmt(item['freegen_ESCA_macro'])} | "
            f"{fmt(item['choice_to_freegen_conditional_failure'])} | "
            f"{fmt(item['rank_ESCA_macro'])} | "
            f"{fmt(item['rank_to_freegen_conditional_failure'])} |"
        )

    lines.append("")
    lines.append("## 3. Output Files")
    lines.append("")
    lines.append("- `global_five_model_summary.csv`: one row per model.")
    lines.append(
        "- `languagewise_five_model_summary.csv`: one row per model-language."
    )
    lines.append(
        "- `languagewise_pooled_summary.csv`: pooled language-level results."
    )
    lines.append(
        "- `integrity_audit.json`: pair-set alignment and recomputed metrics."
    )

    (OUT_DIR / "diagnostic_postanalysis.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("=" * 130)
    print("DIAGNOSTIC_TRANSMISSION_AND_LANGUAGE_ANALYSIS_COMPLETE")
    print("output_dir:", OUT_DIR)
    print("global_csv:", OUT_DIR / "global_five_model_summary.csv")
    print("language_csv:", OUT_DIR / "languagewise_five_model_summary.csv")
    print("pooled_language_csv:", OUT_DIR / "languagewise_pooled_summary.csv")
    print("report_md:", OUT_DIR / "diagnostic_postanalysis.md")
    print()
    print("========== CHOICE → FREEGEN PAIR-LEVEL MATRIX ==========")
    print(
        "| Model | Choice=1/FreeGen=1 | Choice=1/FreeGen=0 | "
        "Choice=0/FreeGen=1 | Choice=0/FreeGen=0 | "
        "P(FreeGen=0 | Choice=1) |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: |")

    for item in global_rows:
        print(
            f"| {item['model_name']} | "
            f"{item['choice_to_freegen_11']} | "
            f"{item['choice_to_freegen_10']} | "
            f"{item['choice_to_freegen_01']} | "
            f"{item['choice_to_freegen_00']} | "
            f"{fmt(item['choice_to_freegen_conditional_failure'])} |"
        )

    print()
    print("========== LANGUAGE-WISE POOLED RESULTS ==========")
    print(
        "| Lang | Cases | Choice ESCA | No-img ESCA | "
        "Swapped Follow | FreeGen ESCA | Choice Failure | "
        "Rank ESCA | Rank Failure |"
    )
    print(
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )

    for item in pooled_by_lang:
        print(
            f"| {item['lang']} | "
            f"{item['n_pair_model_cases']} | "
            f"{fmt(item['choice_correct_ESCA_macro'])} | "
            f"{fmt(item['choice_noimage_ESCA_macro'])} | "
            f"{fmt(item['choice_swapped_VisualFollow_macro'])} | "
            f"{fmt(item['freegen_ESCA_macro'])} | "
            f"{fmt(item['choice_to_freegen_conditional_failure'])} | "
            f"{fmt(item['rank_ESCA_macro'])} | "
            f"{fmt(item['rank_to_freegen_conditional_failure'])} |"
        )

    print()
    print("========== INTEGRITY ==========")
    for item in integrity:
        print(
            f"{item['model_name']}: "
            f"pairs={item['pair_count']} | "
            f"alignment={item['pair_set_alignment']} | "
            f"Choice ESCA={fmt(item['choice_correct_esca_recomputed'])} | "
            f"FreeGen ESCA={fmt(item['freegen_esca_recomputed'])} | "
            f"Rank ESCA={fmt(item['rank_esca_recomputed'])}"
        )

    print("=" * 130)


if __name__ == "__main__":
    main()
