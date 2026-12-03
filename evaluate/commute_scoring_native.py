#!/usr/bin/env python3

import argparse
import csv
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE_SCORER = (
    ROOT / "evaluate/translation_scoring.py"
)

FIELDS = [
    "method",
    "run_name",
    "checkpoint",
    "test_set",
    "lang",
    "translation_aggregation",
    "decision_aggregation",
    "n_rows",
    "n_pairs",
    "BLEU",
    "chrF++",
    "RowAcc",
    "ESCA",
    "Switch",
    "Margin",
    "BLEU_tokenizer",
]


def load_base_module():
    if not BASE_SCORER.is_file():
        raise FileNotFoundError(
            f"Missing base scorer: {BASE_SCORER}"
        )

    spec = importlib.util.spec_from_file_location(
        "mvel_score_language_aware",
        BASE_SCORER,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Cannot import scorer: {BASE_SCORER}"
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Score only CoMMuTE Rank and FreeGen with the "
            "existing language-aware scoring functions."
        )
    )

    parser.add_argument("--method", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--checkpoint", required=True)

    parser.add_argument(
        "--commute-rank-details",
        required=True,
    )
    parser.add_argument(
        "--commute-freegen-pred",
        required=True,
    )
    parser.add_argument(
        "--commute-input",
        default=str(
            ROOT
            / "data/eval_inputs/commute_freegen_test.jsonl"
        ),
    )

    parser.add_argument("--output-dir", required=True)

    args = parser.parse_args()
    base = load_base_module()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rank_path = Path(args.commute_rank_details)
    freegen_path = Path(args.commute_freegen_pred)
    input_path = Path(args.commute_input)

    for path in [rank_path, freegen_path, input_path]:
        if not path.is_file():
            raise FileNotFoundError(
                f"Required input does not exist: {path}"
            )

    summary_rows = []

    # ---------------------------------------------------------
    # CoMMuTE Rank
    # ---------------------------------------------------------
    rank_details = base.load_rank_details(rank_path)
    rank_metrics = base.score_rank_details(rank_details)

    base.add_row(
        summary_rows,
        method=args.method,
        run_name=args.run_name,
        checkpoint=args.checkpoint,
        test_set="CoMMuTE-rank",
        lang="all",
        translation_aggregation="",
        decision_aggregation=(
            "micro over swapped_ok pairs"
        ),
        n_rows=rank_metrics.get(
            "n_rows",
            2 * int(rank_metrics["n_pairs"]),
        ),
        n_pairs=rank_metrics["n_pairs"],
        RowAcc=rank_metrics["RowAcc"],
        ESCA=rank_metrics["ESCA"],
        Switch=rank_metrics["Switch"],
        Margin=rank_metrics["Margin"],
    )

    # ---------------------------------------------------------
    # CoMMuTE FreeGen
    # ---------------------------------------------------------
    input_rows = base.read_jsonl(input_path)

    input_by_query_id = {
        str(row["query_id"]): row
        for row in input_rows
        if row.get("query_id") is not None
    }

    freegen_rows = base.read_jsonl(freegen_path)

    for row in freegen_rows:
        query_id = str(row.get("query_id", ""))
        source = input_by_query_id.get(query_id, {})

        for key in [
            "pair_id",
            "lang",
            "target_language",
            "image_side",
            "correct_translation",
            "option_a",
            "option_b",
            "option_a_id",
            "option_b_id",
            "gold_candidate_id",
            "gold_label",
        ]:
            if row.get(key) in [None, ""] and source.get(
                key
            ) not in [None, ""]:
                row[key] = source[key]

        if row.get("reference") in [None, ""]:
            row["reference"] = (
                source.get("correct_translation")
                or source.get("reference")
                or row.get("correct_translation")
                or ""
            )

    freegen_micro, freegen_scored = (
        base.score_commute_decisions(freegen_rows)
    )

    per_language = []

    for lang in ["de", "fr", "cs"]:
        lang_rows = [
            row
            for row in freegen_scored
            if row.get("lang") == lang
        ]

        if not lang_rows:
            raise RuntimeError(
                f"No CoMMuTE FreeGen rows for lang={lang}"
            )

        translation = base.score_translation(
            lang_rows,
            lang,
        )

        decision, _ = base.score_commute_decisions(
            lang_rows
        )

        per_language.append(
            {
                "lang": lang,
                "BLEU": translation["BLEU"],
                "chrF++": translation["chrF++"],
                "BLEU_tokenizer": (
                    translation["BLEU_tokenizer"]
                ),
            }
        )

        base.add_row(
            summary_rows,
            method=args.method,
            run_name=args.run_name,
            checkpoint=args.checkpoint,
            test_set="CoMMuTE-freegen",
            lang=lang,
            translation_aggregation="per-language",
            decision_aggregation="per-language",
            n_rows=decision["n_rows"],
            n_pairs=decision["n_pairs"],
            BLEU=translation["BLEU"],
            **{
                "chrF++": translation["chrF++"],
            },
            RowAcc=decision["RowAcc"],
            ESCA=decision["ESCA"],
            Switch=decision["Switch"],
            BLEU_tokenizer=(
                translation["BLEU_tokenizer"]
            ),
        )

    base.add_row(
        summary_rows,
        method=args.method,
        run_name=args.run_name,
        checkpoint=args.checkpoint,
        test_set="CoMMuTE-freegen",
        lang="all",
        translation_aggregation=(
            "macro over de/fr/cs"
        ),
        decision_aggregation=(
            "micro over all swapped_ok pairs"
        ),
        n_rows=freegen_micro["n_rows"],
        n_pairs=freegen_micro["n_pairs"],
        BLEU=base.safe_mean(
            [
                item["BLEU"]
                for item in per_language
            ]
        ),
        **{
            "chrF++": base.safe_mean(
                [
                    item["chrF++"]
                    for item in per_language
                ]
            ),
        },
        RowAcc=freegen_micro["RowAcc"],
        ESCA=freegen_micro["ESCA"],
        Switch=freegen_micro["Switch"],
        BLEU_tokenizer=(
            "per-language: de/fr/cs=13a"
        ),
    )

    scored_path = (
        output_dir
        / "commute_freegen_scored_predictions.jsonl"
    )

    base.write_jsonl(
        scored_path,
        freegen_scored,
    )

    summary_csv = (
        output_dir
        / "formal_language_aware_test_summary.csv"
    )
    summary_json = (
        output_dir
        / "formal_language_aware_test_summary.json"
    )
    audit_json = (
        output_dir
        / "formal_language_aware_test_audit.json"
    )

    with summary_csv.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=FIELDS,
        )
        writer.writeheader()

        for row in summary_rows:
            writer.writerow(
                {
                    field: row.get(field, "")
                    for field in FIELDS
                }
            )

    write_json(
        summary_json,
        {
            "protocol": "commute_only_langstrict_v3",
            "rows": summary_rows,
        },
    )

    audit = {
        "protocol": "commute_only_langstrict_v3",
        "method": args.method,
        "run_name": args.run_name,
        "checkpoint": args.checkpoint,
        "inputs": {
            "commute_rank_details": str(rank_path),
            "commute_freegen_predictions": str(
                freegen_path
            ),
            "commute_freegen_input": str(input_path),
        },
        "counts": {
            "rank_pairs": len(rank_details),
            "freegen_rows": len(freegen_rows),
            "freegen_scored_rows": len(
                freegen_scored
            ),
            "summary_rows": len(summary_rows),
        },
        "included_test_sets": [
            "CoMMuTE-rank",
            "CoMMuTE-freegen",
        ],
        "excluded_test_sets": [
            "3AM-test",
            "Multi30K-de",
            "Multi30K-fr",
            "Multi30K-cs",
        ],
    }

    write_json(audit_json, audit)

    test_sets = {
        row["test_set"]
        for row in summary_rows
    }

    if test_sets != {
        "CoMMuTE-rank",
        "CoMMuTE-freegen",
    }:
        raise RuntimeError(
            f"Unexpected test sets in summary: {test_sets}"
        )

    if len(summary_rows) != 5:
        raise RuntimeError(
            "Expected exactly five summary rows: "
            "Rank-all plus FreeGen de/fr/cs/all; "
            f"found {len(summary_rows)}"
        )

    print("[DONE]", scored_path)
    print("[DONE]", summary_csv)
    print("[DONE]", summary_json)
    print("[DONE]", audit_json)

    for row in summary_rows:
        print(
            row["test_set"],
            row["lang"],
            "BLEU=",
            row.get("BLEU", ""),
            "RowAcc=",
            row.get("RowAcc", ""),
            "ESCA=",
            row.get("ESCA", ""),
            "Switch=",
            row.get("Switch", ""),
            "Margin=",
            row.get("Margin", ""),
        )


if __name__ == "__main__":
    main()
