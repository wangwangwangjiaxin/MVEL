#!/usr/bin/env python3
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import sacrebleu


TOKENIZER_BY_LANG = {
    "zh": "zh",
    "de": "13a",
    "fr": "13a",
    "cs": "13a",
}


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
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


def char_ngrams(text, n):
    text = "".join(str(text).strip().split())

    if len(text) < n:
        return Counter()

    return Counter(
        text[index:index + n]
        for index in range(len(text) - n + 1)
    )


def char_f_score(prediction, reference, max_n=6):
    scores = []

    for n in range(1, max_n + 1):
        pred_ngrams = char_ngrams(prediction, n)
        ref_ngrams = char_ngrams(reference, n)

        if not pred_ngrams or not ref_ngrams:
            scores.append(0.0)
            continue

        overlap = sum((pred_ngrams & ref_ngrams).values())

        precision = overlap / max(sum(pred_ngrams.values()), 1)
        recall = overlap / max(sum(ref_ngrams.values()), 1)

        if precision + recall == 0:
            scores.append(0.0)
        else:
            scores.append(
                2 * precision * recall / (precision + recall)
            )

    return sum(scores) / max(len(scores), 1)


def score_translation(rows, lang):
    predictions = [row["prediction"] for row in rows]
    references = [row["reference"] for row in rows]

    tokenizer = TOKENIZER_BY_LANG.get(lang, "13a")

    bleu = sacrebleu.corpus_bleu(
        predictions,
        [references],
        tokenize=tokenizer,
    ).score

    chrf = sacrebleu.corpus_chrf(
        predictions,
        [references],
        word_order=2,
    ).score

    return {
        "BLEU": bleu,
        "chrF++": chrf,
        "BLEU_tokenizer": tokenizer,
        "n_rows": len(rows),
    }


def infer_commute_prediction(row):
    if "option_a" in row and "option_b" in row:
        sim_a = char_f_score(row["prediction"], row["option_a"])
        sim_b = char_f_score(row["prediction"], row["option_b"])

        pred_candidate_id = (
            row["option_a_id"]
            if sim_a >= sim_b
            else row["option_b_id"]
        )

        gold_candidate_id = row["gold_candidate_id"]

        return {
            "pred_candidate_id": pred_candidate_id,
            "gold_candidate_id": gold_candidate_id,
            "ok": pred_candidate_id == gold_candidate_id,
        }

    sim_pos = char_f_score(row["prediction"], row["positive_text"])
    sim_neg = char_f_score(row["prediction"], row["negative_text"])

    pred_candidate_id = (
        row["positive_candidate_id"]
        if sim_pos >= sim_neg
        else row["negative_candidate_id"]
    )

    gold_candidate_id = row["gold_candidate_id"]

    return {
        "pred_candidate_id": pred_candidate_id,
        "gold_candidate_id": gold_candidate_id,
        "ok": pred_candidate_id == gold_candidate_id,
    }


def score_commute_decisions(rows):
    by_pair = defaultdict(list)
    row_correct = 0

    scored_rows = []

    for row in rows:
        decision = infer_commute_prediction(row)

        output = dict(row)
        output.update(decision)

        scored_rows.append(output)
        by_pair[output["pair_id"]].append(output)
        row_correct += int(output["ok"])

    esca_count = 0
    switch_count = 0

    for pair_id, pair_rows in by_pair.items():
        if len(pair_rows) != 2:
            raise ValueError(
                f"CoMMuTE pair {pair_id} has {len(pair_rows)} rows, expected 2."
            )

        esca_count += int(all(row["ok"] for row in pair_rows))

        candidate_ids = [
            row["pred_candidate_id"]
            for row in pair_rows
        ]

        switch_count += int(len(set(candidate_ids)) >= 2)

    summary = {
        "n_rows": len(scored_rows),
        "n_pairs": len(by_pair),
        "RowAcc": row_correct / max(len(scored_rows), 1),
        "ESCA": esca_count / max(len(by_pair), 1),
        "Switch": switch_count / max(len(by_pair), 1),
    }

    return summary, scored_rows


def load_rank_details(path):
    obj = json.loads(Path(path).read_text(encoding="utf-8"))

    details = (
        (obj if isinstance(obj, list) else obj.get("details"))
        or obj.get("tier2_details")
    )

    if not details:
        raise ValueError(f"No rank detail rows in {path}")

    return details


def score_rank_details(details):
    row_correct = 0
    row_total = 0
    esca_count = 0
    switch_count = 0
    margins = []

    for row in details:
        row_correct += int(bool(row["ok_a"]))
        row_correct += int(bool(row["ok_b"]))
        row_total += 2

        esca_count += int(bool(row["ESCA"]))
        switch_count += int(bool(row["Switch"]))

        margins.append(float(row["margin_a"]))
        margins.append(float(row["margin_b"]))

    return {
        "n_rows": row_total,
        "n_pairs": len(details),
        "RowAcc": row_correct / max(row_total, 1),
        "ESCA": esca_count / max(len(details), 1),
        "Switch": switch_count / max(len(details), 1),
        "Margin": sum(margins) / max(len(margins), 1),
    }


def safe_mean(values):
    values = [float(value) for value in values if value is not None]
    return sum(values) / len(values) if values else ""


def add_row(rows, **kwargs):
    row = {
        "method": "",
        "run_name": "",
        "checkpoint": "",
        "test_set": "",
        "lang": "",
        "translation_aggregation": "",
        "decision_aggregation": "",
        "n_rows": "",
        "n_pairs": "",
        "BLEU": "",
        "chrF++": "",
        "RowAcc": "",
        "ESCA": "",
        "Switch": "",
        "Margin": "",
        "BLEU_tokenizer": "",
    }

    row.update(kwargs)
    rows.append(row)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--method", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--checkpoint", required=True)

    ap.add_argument("--commute-rank-details", required=True)
    ap.add_argument("--commute-freegen-pred", required=True)
    ap.add_argument("--threeam-pred", required=True)
    ap.add_argument("--multi30k-de-pred", required=True)
    ap.add_argument("--multi30k-fr-pred", required=True)
    ap.add_argument("--multi30k-cs-pred", required=True)

    ap.add_argument(
        "--commute-input",
        default="data/eval_inputs/commute_freegen_test.jsonl",
    )

    ap.add_argument("--output-dir", required=True)

    args = ap.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    result_rows = []
    audit = {
        "method": args.method,
        "run_name": args.run_name,
        "checkpoint": args.checkpoint,
        "tokenizer_by_lang": TOKENIZER_BY_LANG,
        "inputs": {},
    }

    # ---------------- CoMMuTE ranking ----------------
    rank_details = load_rank_details(args.commute_rank_details)
    rank_metrics = score_rank_details(rank_details)

    add_row(
        result_rows,
        method=args.method,
        run_name=args.run_name,
        checkpoint=args.checkpoint,
        test_set="CoMMuTE-rank",
        lang="all",
        translation_aggregation="",
        decision_aggregation="micro over swapped_ok pairs",
        n_rows=rank_metrics["n_rows"],
        n_pairs=rank_metrics["n_pairs"],
        RowAcc=rank_metrics["RowAcc"],
        ESCA=rank_metrics["ESCA"],
        Switch=rank_metrics["Switch"],
        Margin=rank_metrics["Margin"],
    )

    audit["inputs"]["commute_rank_details"] = args.commute_rank_details

    # ---------------- CoMMuTE FreeGen ----------------
    commute_input_rows = read_jsonl(args.commute_input)
    query_to_lang = {
        row["query_id"]: row["lang"]
        for row in commute_input_rows
    }

    commute_rows = read_jsonl(args.commute_freegen_pred)

    for row in commute_rows:
        if not row.get("lang"):
            row["lang"] = query_to_lang[row["query_id"]]

    commute_decision_micro, commute_scored = score_commute_decisions(commute_rows)

    by_lang = defaultdict(list)
    for row in commute_scored:
        by_lang[row["lang"]].append(row)

    per_lang_metrics = []

    for lang in sorted(by_lang):
        lang_rows = by_lang[lang]

        translation = score_translation(lang_rows, lang)
        decision, _ = score_commute_decisions(lang_rows)

        per_lang_metrics.append({
            "lang": lang,
            **translation,
            **decision,
        })

        add_row(
            result_rows,
            method=args.method,
            run_name=args.run_name,
            checkpoint=args.checkpoint,
            test_set="CoMMuTE-freegen",
            lang=lang,
            translation_aggregation="per-language",
            decision_aggregation="per-language",
            n_rows=translation["n_rows"],
            n_pairs=decision["n_pairs"],
            BLEU=translation["BLEU"],
            **{"chrF++": translation["chrF++"]},
            RowAcc=decision["RowAcc"],
            ESCA=decision["ESCA"],
            Switch=decision["Switch"],
            BLEU_tokenizer=translation["BLEU_tokenizer"],
        )

    add_row(
        result_rows,
        method=args.method,
        run_name=args.run_name,
        checkpoint=args.checkpoint,
        test_set="CoMMuTE-freegen",
        lang="all",
        translation_aggregation="macro over de/fr/cs",
        decision_aggregation="micro over all swapped_ok pairs",
        n_rows=commute_decision_micro["n_rows"],
        n_pairs=commute_decision_micro["n_pairs"],
        BLEU=safe_mean([item["BLEU"] for item in per_lang_metrics]),
        **{
            "chrF++": safe_mean(
                [item["chrF++"] for item in per_lang_metrics]
            )
        },
        RowAcc=commute_decision_micro["RowAcc"],
        ESCA=commute_decision_micro["ESCA"],
        Switch=commute_decision_micro["Switch"],
        BLEU_tokenizer="per-language: de/fr/cs=13a",
    )

    write_jsonl(
        output_dir / "commute_freegen_scored_predictions.jsonl",
        commute_scored,
    )

    audit["inputs"]["commute_freegen_predictions"] = args.commute_freegen_pred

    # ---------------- 3AM Chinese ----------------
    threeam_rows = read_jsonl(args.threeam_pred)
    threeam_metrics = score_translation(threeam_rows, "zh")

    add_row(
        result_rows,
        method=args.method,
        run_name=args.run_name,
        checkpoint=args.checkpoint,
        test_set="3AM-test",
        lang="zh",
        translation_aggregation="all test examples",
        decision_aggregation="",
        n_rows=threeam_metrics["n_rows"],
        BLEU=threeam_metrics["BLEU"],
        **{"chrF++": threeam_metrics["chrF++"]},
        BLEU_tokenizer=threeam_metrics["BLEU_tokenizer"],
    )

    audit["inputs"]["threeam_predictions"] = args.threeam_pred

    # ---------------- Multi30K ----------------
    for lang, path in [
        ("de", args.multi30k_de_pred),
        ("fr", args.multi30k_fr_pred),
        ("cs", args.multi30k_cs_pred),
    ]:
        rows = read_jsonl(path)
        metrics = score_translation(rows, lang)

        add_row(
            result_rows,
            method=args.method,
            run_name=args.run_name,
            checkpoint=args.checkpoint,
            test_set=f"Multi30K-{lang}",
            lang=lang,
            translation_aggregation="all test2016 examples",
            decision_aggregation="",
            n_rows=metrics["n_rows"],
            BLEU=metrics["BLEU"],
            **{"chrF++": metrics["chrF++"]},
            BLEU_tokenizer=metrics["BLEU_tokenizer"],
        )

        audit["inputs"][f"multi30k_{lang}_predictions"] = path

    fields = [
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

    summary_csv = output_dir / "formal_language_aware_test_summary.csv"
    summary_json = output_dir / "formal_language_aware_test_summary.json"
    audit_json = output_dir / "formal_language_aware_test_audit.json"

    with open(summary_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(result_rows)

    summary_json.write_text(
        json.dumps(result_rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    audit_json.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("[DONE]", summary_csv)
    print("[DONE]", summary_json)
    print("[DONE]", audit_json)
    print(summary_csv.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
