#!/usr/bin/env python3
import argparse
import csv
import gc
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path):
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_external_module(module_name, path):
    spec = importlib.util.spec_from_file_location(module_name, str(path))

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import module: {path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    return module


def build_paired_swap_inputs(rank_source, freegen_source, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rank_out = output_dir / "commute_rank_paired_swap.jsonl"
    freegen_out = output_dir / "commute_freegen_paired_swap.jsonl"
    manifest_out = output_dir / "paired_swap_manifest.json"

    if rank_out.exists() and freegen_out.exists() and manifest_out.exists():
        manifest = json.loads(manifest_out.read_text(encoding="utf-8"))
        print(
            "[REUSE] paired-swap inputs already exist:",
            output_dir,
        )
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return rank_out, freegen_out, manifest

    rank_rows = read_jsonl(rank_source)
    freegen_rows = read_jsonl(freegen_source)

    valid_pair_ids = {
        row["pair_id"]
        for row in rank_rows
        if row.get("swapped_ok", True) is True
    }

    swap_rank_rows = []

    for row in rank_rows:
        if row.get("pair_id") not in valid_pair_ids:
            continue

        output = dict(row)

        output["original_image_a"] = row["image_a"]
        output["original_image_b"] = row["image_b"]

        # Keep original candidate labels. Only swap visual input.
        output["image_a"] = row["image_b"]
        output["image_b"] = row["image_a"]

        output["control_type"] = "paired_image_swap_ranking"
        output["swap_definition"] = (
            "image_a and image_b are exchanged within the same "
            "CoMMuTE pair while candidates remain unchanged."
        )

        swap_rank_rows.append(output)

    free_by_pair = defaultdict(dict)

    for row in freegen_rows:
        pair_id = row["pair_id"]

        if pair_id in valid_pair_ids:
            free_by_pair[pair_id][row["image_side"]] = row

    for pair_id in sorted(valid_pair_ids):
        sides = set(free_by_pair[pair_id].keys())

        if sides != {"a", "b"}:
            raise ValueError(
                f"Pair {pair_id} must contain sides a/b, got {sorted(sides)}"
            )

    swap_freegen_rows = []

    for row in freegen_rows:
        pair_id = row["pair_id"]

        if pair_id not in valid_pair_ids:
            continue

        side = row["image_side"]
        other_side = "b" if side == "a" else "a"
        partner = free_by_pair[pair_id][other_side]

        if row["src_text"] != partner["src_text"]:
            raise ValueError(
                f"Source mismatch inside pair {pair_id}"
            )

        swapped_gold_id = partner["gold_candidate_id"]
        candidate_ids = {
            row["option_a_id"],
            row["option_b_id"],
        }

        if swapped_gold_id not in candidate_ids:
            raise ValueError(
                f"Swapped candidate id {swapped_gold_id} is absent "
                f"from original options for {row['query_id']}"
            )

        output = dict(row)

        output["original_image_path"] = row["image_path"]
        output["original_image_side"] = row["image_side"]
        output["original_gold_candidate_id"] = row["gold_candidate_id"]
        output["original_correct_translation"] = row["correct_translation"]

        output["swapped_image_path"] = partner["image_path"]
        output["swapped_image_side"] = partner["image_side"]
        output["swapped_gold_candidate_id"] = swapped_gold_id
        output["swapped_correct_translation"] = partner["correct_translation"]

        # The image actually supplied to the model.
        output["image_path"] = partner["image_path"]

        # Main fields are set to the target sense associated with
        # the swapped input image. Original labels remain preserved above.
        output["gold_candidate_id"] = swapped_gold_id
        output["correct_translation"] = partner["correct_translation"]

        output["control_type"] = "paired_image_swap_free_generation"
        output["swap_definition"] = (
            "The paired counterpart image is supplied. "
            "gold_candidate_id and correct_translation correspond "
            "to the supplied image; original labels are retained "
            "for original-sense scoring."
        )

        swap_freegen_rows.append(output)

    manifest = {
        "control": "CoMMuTE paired-image swap",
        "rank_source": str(rank_source),
        "freegen_source": str(freegen_source),
        "n_valid_pairs": len(valid_pair_ids),
        "n_rank_pairs": len(swap_rank_rows),
        "n_freegen_rows": len(swap_freegen_rows),
        "definition": (
            "Within each pair, image_a and image_b are exchanged. "
            "The ranking candidates remain fixed. In FreeGen, "
            "both original-sense labels and swapped-image labels "
            "are retained for dual scoring."
        ),
    }

    write_jsonl(rank_out, swap_rank_rows)
    write_jsonl(freegen_out, swap_freegen_rows)
    write_json(manifest_out, manifest)

    print("[DONE]", rank_out)
    print("[DONE]", freegen_out)
    print("[DONE]", manifest_out)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))

    return rank_out, freegen_out, manifest


def summarize_rank(details, visual_follow=False):
    row_correct = 0
    row_total = 0
    esca_count = 0
    switch_count = 0
    margins = []

    for row in details:
        if visual_follow:
            ok_a = not bool(row["ok_a"])
            ok_b = not bool(row["ok_b"])
            margin_a = -float(row["margin_a"])
            margin_b = -float(row["margin_b"])
        else:
            ok_a = bool(row["ok_a"])
            ok_b = bool(row["ok_b"])
            margin_a = float(row["margin_a"])
            margin_b = float(row["margin_b"])

        row_correct += int(ok_a) + int(ok_b)
        row_total += 2
        esca_count += int(ok_a and ok_b)
        switch_count += int(bool(row["Switch"]))
        margins.extend([margin_a, margin_b])

    return {
        "n_rows": row_total,
        "n_pairs": len(details),
        "RowAcc": row_correct / max(row_total, 1),
        "ESCA": esca_count / max(len(details), 1),
        "Switch": switch_count / max(len(details), 1),
        "Margin": sum(margins) / max(len(margins), 1),
    }


def summarize_freegen(rows, ok_key):
    by_pair = defaultdict(list)

    for row in rows:
        by_pair[row["pair_id"]].append(row)

    row_correct = 0
    esca_count = 0
    switch_count = 0

    for pair_id, pair_rows in by_pair.items():
        if len(pair_rows) != 2:
            raise ValueError(
                f"CoMMuTE pair {pair_id} has {len(pair_rows)} rows, expected 2"
            )

        row_correct += sum(int(bool(row[ok_key])) for row in pair_rows)
        esca_count += int(all(bool(row[ok_key]) for row in pair_rows))

        predicted_ids = {
            row["pred_candidate_id"]
            for row in pair_rows
        }

        switch_count += int(len(predicted_ids) >= 2)

    return {
        "n_rows": len(rows),
        "n_pairs": len(by_pair),
        "RowAcc": row_correct / max(len(rows), 1),
        "ESCA": esca_count / max(len(by_pair), 1),
        "Switch": switch_count / max(len(by_pair), 1),
    }


def safe_mean(values):
    values = [float(value) for value in values if value != ""]

    if not values:
        return ""

    return sum(values) / len(values)


def score_outputs(rank_detail_path, freegen_prediction_path, output_dir):
    scorer = load_external_module(
        "mvel_final_scorer",
        ROOT / "evaluate/translation_scoring.py",
    )

    rank_obj = json.loads(
        Path(rank_detail_path).read_text(encoding="utf-8")
    )
    rank_details = rank_obj["details"]

    rank_original = summarize_rank(
        rank_details,
        visual_follow=False,
    )
    rank_visual_follow = summarize_rank(
        rank_details,
        visual_follow=True,
    )

    raw_predictions = read_jsonl(freegen_prediction_path)
    scored_predictions = []

    for row in raw_predictions:
        decision = scorer.infer_commute_prediction(row)

        output = dict(row)
        output.update(decision)

        output["original_sense_ok"] = (
            output["pred_candidate_id"]
            == output["original_gold_candidate_id"]
        )

        output["visual_follow_ok"] = (
            output["pred_candidate_id"]
            == output["gold_candidate_id"]
        )

        scored_predictions.append(output)

    free_original_all = summarize_freegen(
        scored_predictions,
        "original_sense_ok",
    )
    free_visual_all = summarize_freegen(
        scored_predictions,
        "visual_follow_ok",
    )

    by_lang = defaultdict(list)

    for row in scored_predictions:
        by_lang[row["lang"]].append(row)

    per_language = {}

    for lang in sorted(by_lang):
        lang_rows = by_lang[lang]

        translation = scorer.score_translation(
            lang_rows,
            lang,
        )

        per_language[lang] = {
            "translation_under_swapped_image": translation,
            "original_sense": summarize_freegen(
                lang_rows,
                "original_sense_ok",
            ),
            "visual_follow": summarize_freegen(
                lang_rows,
                "visual_follow_ok",
            ),
        }

    macro_bleu = safe_mean([
        per_language[lang]["translation_under_swapped_image"]["BLEU"]
        for lang in sorted(per_language)
    ])
    macro_chrf = safe_mean([
        per_language[lang]["translation_under_swapped_image"]["chrF++"]
        for lang in sorted(per_language)
    ])

    result_rows = []

    def add_result(
        evaluation,
        target,
        lang,
        aggregation,
        metrics,
        bleu="",
        chrf="",
    ):
        result_rows.append({
            "evaluation": evaluation,
            "target": target,
            "lang": lang,
            "aggregation": aggregation,
            "n_rows": metrics.get("n_rows", ""),
            "n_pairs": metrics.get("n_pairs", ""),
            "BLEU": bleu,
            "chrF++": chrf,
            "RowAcc": metrics.get("RowAcc", ""),
            "ESCA": metrics.get("ESCA", ""),
            "Switch": metrics.get("Switch", ""),
            "Margin": metrics.get("Margin", ""),
        })

    add_result(
        "CoMMuTE-rank-paired-swap",
        "original_sense",
        "all",
        "micro",
        rank_original,
    )
    add_result(
        "CoMMuTE-rank-paired-swap",
        "visual_follow",
        "all",
        "micro",
        rank_visual_follow,
    )

    for lang in sorted(per_language):
        add_result(
            "CoMMuTE-freegen-paired-swap",
            "original_sense",
            lang,
            "per-language",
            per_language[lang]["original_sense"],
        )

        translation = per_language[lang][
            "translation_under_swapped_image"
        ]

        add_result(
            "CoMMuTE-freegen-paired-swap",
            "visual_follow",
            lang,
            "per-language",
            per_language[lang]["visual_follow"],
            bleu=translation["BLEU"],
            chrf=translation["chrF++"],
        )

    add_result(
        "CoMMuTE-freegen-paired-swap",
        "original_sense",
        "all",
        "micro decision",
        free_original_all,
    )
    add_result(
        "CoMMuTE-freegen-paired-swap",
        "visual_follow",
        "all",
        "micro decision; macro BLEU/chrF++ over de/fr/cs",
        free_visual_all,
        bleu=macro_bleu,
        chrf=macro_chrf,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    write_jsonl(
        output_dir / "paired_swap_scored_predictions.jsonl",
        scored_predictions,
    )

    summary = {
        "control": "CoMMuTE paired-image swap",
        "ranking": {
            "original_sense": rank_original,
            "visual_follow": rank_visual_follow,
        },
        "free_generation": {
            "original_sense_all": free_original_all,
            "visual_follow_all": {
                **free_visual_all,
                "BLEU_macro_de_fr_cs": macro_bleu,
                "chrF++_macro_de_fr_cs": macro_chrf,
            },
            "per_language": per_language,
        },
        "interpretation": {
            "original_sense": (
                "Score predictions against the original image-side meaning. "
                "A low score is expected when the model follows the swapped image."
            ),
            "visual_follow": (
                "Score predictions against the meaning associated with the "
                "actually supplied swapped image. Higher values indicate "
                "causal visual following."
            ),
        },
    }

    write_json(
        output_dir / "paired_swap_summary.json",
        summary,
    )

    csv_path = output_dir / "paired_swap_summary.csv"

    fieldnames = [
        "evaluation",
        "target",
        "lang",
        "aggregation",
        "n_rows",
        "n_pairs",
        "BLEU",
        "chrF++",
        "RowAcc",
        "ESCA",
        "Switch",
        "Margin",
    ]

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(result_rows)

    print("[DONE]", output_dir / "paired_swap_scored_predictions.jsonl")
    print("[DONE]", output_dir / "paired_swap_summary.json")
    print("[DONE]", csv_path)

    print("\n[KEY RESULTS]")
    print(
        "Rank original ESCA:",
        f"{rank_original['ESCA']:.6f}",
    )
    print(
        "Rank visual-follow ESCA:",
        f"{rank_visual_follow['ESCA']:.6f}",
    )
    print(
        "FreeGen original ESCA:",
        f"{free_original_all['ESCA']:.6f}",
    )
    print(
        "FreeGen visual-follow ESCA:",
        f"{free_visual_all['ESCA']:.6f}",
    )


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--model-path",
        default="/path/to/models/Qwen3-VL-4B",
    )
    ap.add_argument("--adapter-path", default="")
    ap.add_argument("--method-name", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--output-dir", required=True)

    ap.add_argument(
        "--rank-source",
        default=(
            ""
            "data/eval_inputs/commute_rank_test.jsonl"
        ),
    )
    ap.add_argument(
        "--freegen-source",
        default=(
            ""
            "data/eval_inputs/commute_freegen_test.jsonl"
        ),
    )
    ap.add_argument(
        "--swap-data-dir",
        default=(
            ""
            "data/analysis_controls/commute_paired_swap_v1"
        ),
    )

    ap.add_argument("--max-side", type=int, default=448)
    ap.add_argument("--max-new-tokens", type=int, default=96)

    args = ap.parse_args()

    rank_input, freegen_input, manifest = build_paired_swap_inputs(
        rank_source=args.rank_source,
        freegen_source=args.freegen_source,
        output_dir=args.swap_data_dir,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rank_detail_path = output_dir / "commute_rank_paired_swap_details.json"
    freegen_pred_path = output_dir / "commute_freegen_paired_swap_predictions.jsonl"

    metadata = {
        "method_name": args.method_name,
        "run_name": args.run_name,
        "checkpoint": args.checkpoint,
        "model_path": args.model_path,
        "adapter_path": args.adapter_path.strip() or None,
        "control": "CoMMuTE paired-image swap",
        "max_side": args.max_side,
        "max_new_tokens": args.max_new_tokens,
        "paired_swap_manifest": manifest,
    }

    write_json(output_dir / "metadata.json", metadata)

    need_rank = not rank_detail_path.exists()
    need_freegen = not freegen_pred_path.exists()

    if need_rank or need_freegen:
        qwen = load_external_module(
            "mvel_qwen_final_generator",
            ROOT / "evaluate/commute_generation.py",
        )

        model, processor, device = qwen.load_model(
            model_path=args.model_path,
            adapter_path=args.adapter_path.strip() or None,
        )

        if need_rank:
            rank_rows = read_jsonl(rank_input)

            summary, details = qwen.evaluate_commute_rank(
                model=model,
                processor=processor,
                rows=rank_rows,
                device=device,
                use_image=True,
                max_side=args.max_side,
            )

            write_json(
                rank_detail_path,
                {
                    "summary": summary,
                    "details": details,
                    "control": "paired_image_swap",
                },
            )

            print("[DONE]", rank_detail_path)
        else:
            print("[REUSE]", rank_detail_path)

        if need_freegen:
            freegen_rows = read_jsonl(freegen_input)
            valid_pair_ids = {
                row["pair_id"]
                for row in read_jsonl(rank_input)
            }

            predictions = qwen.generate_commute_freegen(
                model=model,
                processor=processor,
                rows=freegen_rows,
                valid_pair_ids=valid_pair_ids,
                device=device,
                use_image=True,
                max_side=args.max_side,
                max_new_tokens=args.max_new_tokens,
            )

            write_jsonl(
                freegen_pred_path,
                predictions,
            )

            print("[DONE]", freegen_pred_path)
        else:
            print("[REUSE]", freegen_pred_path)

        del model, processor
        gc.collect()

        if qwen.torch.cuda.is_available():
            qwen.torch.cuda.empty_cache()

    else:
        print("[REUSE] generation outputs already complete.")

    score_outputs(
        rank_detail_path=rank_detail_path,
        freegen_prediction_path=freegen_pred_path,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    main()
