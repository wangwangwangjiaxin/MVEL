#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
BASE_SCRIPT = ROOT / "evaluate/commute_generation.py"


def load_base_module():
    if not BASE_SCRIPT.is_file():
        raise FileNotFoundError(BASE_SCRIPT)
    spec = importlib.util.spec_from_file_location("mvel_qwen_langstrict_v3", BASE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {BASE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Invalid JSON at {path}:{line_no}") from exc
    return rows


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text)).lower().strip()
    text = re.sub(r"\s+", "", text)
    return text


def ngram_counts(text: str, n: int) -> Counter[str]:
    if n <= 0 or len(text) < n:
        return Counter()
    return Counter(text[index:index + n] for index in range(len(text) - n + 1))


def ngram_f1(hypothesis: str, reference: str, n: int) -> float:
    hyp = ngram_counts(normalize_text(hypothesis), n)
    ref = ngram_counts(normalize_text(reference), n)
    if not hyp or not ref:
        return 0.0
    overlap = sum((hyp & ref).values())
    precision = overlap / max(sum(hyp.values()), 1)
    recall = overlap / max(sum(ref.values()), 1)
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def surface_similarity(hypothesis: str, reference: str) -> float:
    return sum(ngram_f1(hypothesis, reference, n) for n in range(1, 7)) / 6.0


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(str(row["pair_id"]), str(row["target_lang"]))].append(row)

    pair_records: list[dict[str, Any]] = []
    for (pair_id, lang), pair_rows in sorted(groups.items()):
        if len(pair_rows) != 2:
            raise RuntimeError(f"Expected two image rows for {pair_id}/{lang}; found {len(pair_rows)}")
        pair_rows.sort(key=lambda row: int(row["image_side"]))
        rank_both = all(bool(row["rank_correct"]) for row in pair_rows)
        free_both = all(bool(row["surface_freegen_correct"]) for row in pair_rows)
        rank_switch = len({int(row["rank_pred_sense"]) for row in pair_rows}) == 2
        free_switch = len({int(row["surface_freegen_pred_sense"]) for row in pair_rows}) == 2
        pair_records.append(
            {
                "pair_id": pair_id,
                "target_lang": lang,
                "split": str(pair_rows[0]["split"]),
                "rank_both": rank_both,
                "freegen_both_surface_probe": free_both,
                "joint_surface_probe": bool(rank_both and free_both),
                "rank_switch": rank_switch,
                "freegen_switch_surface_probe": free_switch,
            }
        )

    def metrics(subset: list[dict[str, Any]], pair_subset: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n_rows": len(subset),
            "n_pairs": len(pair_subset),
            "RankRowAcc": sum(bool(row["rank_correct"]) for row in subset) / max(len(subset), 1),
            "RankESCA": sum(bool(row["rank_both"]) for row in pair_subset) / max(len(pair_subset), 1),
            "RankSwitch": sum(bool(row["rank_switch"]) for row in pair_subset) / max(len(pair_subset), 1),
            "FreeGenRowAcc_surface_probe": (
                sum(bool(row["surface_freegen_correct"]) for row in subset) / max(len(subset), 1)
            ),
            "FreeGenESCA_surface_probe": (
                sum(bool(row["freegen_both_surface_probe"]) for row in pair_subset)
                / max(len(pair_subset), 1)
            ),
            "FreeGenSwitch_surface_probe": (
                sum(bool(row["freegen_switch_surface_probe"]) for row in pair_subset)
                / max(len(pair_subset), 1)
            ),
            "Joint_surface_probe": (
                sum(bool(row["joint_surface_probe"]) for row in pair_subset)
                / max(len(pair_subset), 1)
            ),
        }

    summary: dict[str, Any] = {
        "note": (
            "Rank metrics are formal candidate-NLL results. FreeGen metrics in this smoke run use "
            "the existing deterministic character 1-6 gram surface assignment only as a sanity "
            "probe; do not use them as the final UNPIE main-table scorer."
        ),
        "all": metrics(rows, pair_records),
        "by_language": {},
        "by_split": {},
    }

    for lang in sorted({str(row["target_lang"]) for row in rows}):
        row_subset = [row for row in rows if str(row["target_lang"]) == lang]
        pair_subset = [row for row in pair_records if str(row["target_lang"]) == lang]
        summary["by_language"][lang] = metrics(row_subset, pair_subset)

    for split in sorted({str(row["split"]) for row in rows}):
        row_subset = [row for row in rows if str(row["split"]) == split]
        pair_subset = [row for row in pair_records if str(row["split"]) == split]
        summary["by_split"][split] = metrics(row_subset, pair_subset)

    summary["pair_records"] = pair_records
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--method-name", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--max-side", type=int, default=448)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    model_path = Path(args.model_path)
    adapter_path = Path(args.adapter_path)
    input_path = Path(args.input_jsonl)
    output_dir = Path(args.output_dir)
    prediction_path = output_dir / "unpie_rank_freegen_predictions.jsonl"
    summary_path = output_dir / "unpie_smoke_summary.json"
    metadata_path = output_dir / "metadata.json"

    for path in (model_path, adapter_path):
        if not path.is_dir():
            raise FileNotFoundError(path)
    for path in (
        adapter_path / "adapter_config.json",
        adapter_path / "adapter_model.safetensors",
        input_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(input_path)
    if args.limit > 0:
        rows = rows[: args.limit]

    expected_row_ids = [str(row["row_id"]) for row in rows]
    if len(expected_row_ids) != len(set(expected_row_ids)):
        raise RuntimeError("Duplicate row_id values in input")

    completed: dict[str, dict[str, Any]] = {}
    if prediction_path.is_file() and not args.no_resume:
        for row in read_jsonl(prediction_path):
            completed[str(row["row_id"])] = row
    elif prediction_path.exists():
        prediction_path.unlink()

    metadata = {
        "protocol": "UNPIE Qwen Rank+FreeGen smoke v1",
        "method_name": args.method_name,
        "run_name": args.run_name,
        "checkpoint": args.checkpoint,
        "model_path": str(model_path.resolve()),
        "adapter_path": str(adapter_path.resolve()),
        "input_jsonl": str(input_path.resolve()),
        "input_rows": len(rows),
        "max_side": args.max_side,
        "max_new_tokens": args.max_new_tokens,
        "resume_completed_rows": len(completed),
    }
    write_json(metadata_path, metadata)

    base = load_base_module()
    model = None
    processor = None

    try:
        model, processor, device = base.load_model(
            model_path=str(model_path),
            adapter_path=str(adapter_path),
        )

        pending = [row for row in rows if str(row["row_id"]) not in completed]
        for index, row in enumerate(tqdm(pending, desc=args.run_name), 1):
            source = str(row["source_text"])
            target_language = str(row["target_language"])
            prompt = base.build_prompt(source, target_language)
            image_path = str(row["image_path"])
            candidate1 = str(row["candidate_translation1"])
            candidate2 = str(row["candidate_translation2"])
            gold_sense = int(row["correct_sense"])

            nll1, tokens1 = base.sequence_nll(
                model, processor, prompt, candidate1, image_path, device, args.max_side
            )
            nll2, tokens2 = base.sequence_nll(
                model, processor, prompt, candidate2, image_path, device, args.max_side
            )
            if not math.isfinite(nll1) or not math.isfinite(nll2):
                raise RuntimeError(f"Non-finite NLL at row {row['row_id']}: {nll1}, {nll2}")

            rank_pred_sense = 1 if nll1 < nll2 else 2
            prediction = base.generate_one(
                model=model,
                processor=processor,
                prompt=prompt,
                image_path=image_path,
                device=device,
                max_side=args.max_side,
                max_new_tokens=args.max_new_tokens,
            )

            sim1 = surface_similarity(prediction, candidate1)
            sim2 = surface_similarity(prediction, candidate2)
            surface_pred_sense = 1 if sim1 >= sim2 else 2

            output = dict(row)
            output.update(
                {
                    "method_name": args.method_name,
                    "run_name": args.run_name,
                    "checkpoint": args.checkpoint,
                    "prompt": prompt,
                    "nll_candidate1": nll1,
                    "nll_candidate2": nll2,
                    "tokens_candidate1": tokens1,
                    "tokens_candidate2": tokens2,
                    "rank_margin_gold_minus_other": (
                        (nll2 - nll1) if gold_sense == 1 else (nll1 - nll2)
                    ),
                    "rank_pred_sense": rank_pred_sense,
                    "rank_correct": bool(rank_pred_sense == gold_sense),
                    "prediction": prediction,
                    "surface_similarity_candidate1": sim1,
                    "surface_similarity_candidate2": sim2,
                    "surface_freegen_pred_sense": surface_pred_sense,
                    "surface_freegen_correct": bool(surface_pred_sense == gold_sense),
                }
            )
            append_jsonl(prediction_path, output)
            completed[str(row["row_id"])] = output

            if index % 20 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

        ordered = [completed[row_id] for row_id in expected_row_ids]
        summary = summarize(ordered)
        summary["metadata"] = metadata
        write_json(summary_path, summary)

        print("=" * 100)
        print("[UNPIE SMOKE COMPLETE]")
        print(json.dumps(summary["all"], ensure_ascii=False, indent=2))
        print("[DONE]", prediction_path)
        print("[DONE]", summary_path)

    finally:
        if model is not None:
            del model
        if processor is not None:
            del processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
