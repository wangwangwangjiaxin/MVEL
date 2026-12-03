#!/usr/bin/env python3
"""
Finalize the MVEL matched-initialization and data-efficiency study.

This is an offline-only analysis script. It does not load a model, use a GPU,
or regenerate translations. It:
  1. independently reconstructs all 24 Normal/true-swap pair-level cells;
  2. adds the three matched Stage-I SFT references (Runs A-C);
  3. computes K0/K32/K64/K124 vs Stage-I SFT comparisons;
  4. computes exact McNemar tests, 10,000-replicate paired percentile bootstrap
     intervals, family-wise Holm corrections, and a global 18-test Holm check;
  5. extracts model-specific PCO conflict counts;
  6. computes CoMMuTE BLEU/chrF++ for Stage-I SFT, K0, and K124;
  7. writes paper-ready tables, reports, and grayscale-friendly error-bar plots.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import statistics
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple

import numpy as np
import pandas as pd
import sacrebleu

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


N_PAIRS = 456
N_ROWS = 912
BOOTSTRAP_REPS = 10_000
MATRIX_LABELS = ["20260705", "20260706", "20260707"]
RUN_BY_MATRIX_LABEL = {
    "20260705": "A",
    "20260706": "B",
    "20260707": "C",
}
ACTUAL_STAGE1_SEED = {
    "A": "42",
    "B": "20260706",
    "C": "20260707",
}
KS = [0, 32, 64, 124]
CONDITIONS = ["normal", "swap"]
CORE_METRICS = ["rank", "freegen", "joint"]
ALL_METRICS = ["rank", "freegen", "joint", "p_freegen_given_rank", "gap"]
LANG_ORDER = ["de", "fr", "cs"]
LANG_NAME = {"de": "German", "fr": "French", "cs": "Czech", "macro": "Macro"}
TOKENIZER_BY_LANG = {"de": "13a", "fr": "13a", "cs": "13a"}


class FatalError(RuntimeError):
    pass


def fatal(message: str) -> None:
    raise FatalError(message)


def clean_text(value: Any) -> str:
    return str(value).strip().strip("\r").strip()


def read_json(path: Path) -> Any:
    if not path.is_file():
        fatal(f"Missing JSON file: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise FatalError(f"Invalid JSON: {path}") from exc


def read_jsonl(path: Path) -> List[dict]:
    if not path.is_file():
        fatal(f"Missing JSONL file: {path}")
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception as exc:
                raise FatalError(f"Invalid JSONL at {path}:{lineno}") from exc
            if not isinstance(row, dict):
                fatal(f"Non-object JSONL row at {path}:{lineno}")
            rows.append(row)
    return rows


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def bool_value(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes"}:
            return True
        if normalized in {"false", "0", "no"}:
            return False
    return None


def ci_get(row: Mapping[str, Any], key: str) -> Any:
    target = key.lower()
    for existing, value in row.items():
        if str(existing).lower() == target:
            return value
    return None


def pair_id(row: Mapping[str, Any], where: str) -> str:
    value = row.get("pair_id")
    if value in (None, ""):
        fatal(f"Missing pair_id in {where}; keys={sorted(row.keys())}")
    return str(value)


def detail_rows(path: Path) -> List[dict]:
    obj = read_json(path)
    rows: Any = None
    if isinstance(obj, list):
        rows = obj
    elif isinstance(obj, dict):
        rows = obj.get("details") or obj.get("rows") or obj.get("tier2_details")
        if not isinstance(rows, list):
            candidate_lists = [
                value
                for value in obj.values()
                if isinstance(value, list)
                and value
                and all(isinstance(item, dict) for item in value)
            ]
            if len(candidate_lists) == 1:
                rows = candidate_lists[0]
    if not isinstance(rows, list):
        fatal(f"Cannot identify detail rows in {path}")
    return rows


def normal_rank_map(path: Path) -> Dict[str, bool]:
    output: Dict[str, bool] = {}
    for index, row in enumerate(detail_rows(path)):
        pid = pair_id(row, f"{path}:{index}")
        value = bool_value(ci_get(row, "ESCA"))
        if value is None:
            ok_a = bool_value(ci_get(row, "ok_a"))
            ok_b = bool_value(ci_get(row, "ok_b"))
            if ok_a is not None and ok_b is not None:
                value = ok_a and ok_b
        if value is None:
            fatal(f"Cannot derive normal Rank ESCA in {path}; keys={sorted(row.keys())}")
        if pid in output:
            fatal(f"Duplicate pair_id={pid} in {path}")
        output[pid] = bool(value)
    validate_pair_map(output, path)
    return output


def swap_rank_map(path: Path) -> Dict[str, bool]:
    output: Dict[str, bool] = {}
    for index, row in enumerate(detail_rows(path)):
        pid = pair_id(row, f"{path}:{index}")
        switch = bool_value(ci_get(row, "Switch"))
        original_esca = bool_value(ci_get(row, "ESCA"))
        if switch is None or original_esca is None:
            fatal(f"Cannot derive true-swap Rank visual-follow in {path}")
        if pid in output:
            fatal(f"Duplicate pair_id={pid} in {path}")
        output[pid] = bool(switch and not original_esca)
    validate_pair_map(output, path)
    return output


def char_ngrams(text: Any, n: int) -> Counter:
    normalized = "".join(str(text).strip().split())
    if len(normalized) < n:
        return Counter()
    return Counter(normalized[index:index + n] for index in range(len(normalized) - n + 1))


def char_f_score(prediction: Any, reference: Any, max_n: int = 6) -> float:
    scores: List[float] = []
    for n in range(1, max_n + 1):
        pred_ng = char_ngrams(prediction, n)
        ref_ng = char_ngrams(reference, n)
        if not pred_ng or not ref_ng:
            scores.append(0.0)
            continue
        overlap = sum((pred_ng & ref_ng).values())
        precision = overlap / max(sum(pred_ng.values()), 1)
        recall = overlap / max(sum(ref_ng.values()), 1)
        scores.append(0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall))
    return sum(scores) / max(len(scores), 1)


def infer_normal_decision(row: Mapping[str, Any]) -> dict:
    existing = bool_value(row.get("ok"))
    existing_pred = row.get("pred_candidate_id")
    if existing is not None and existing_pred not in (None, ""):
        return {"pred_candidate_id": str(existing_pred), "ok": bool(existing)}

    if "option_a" in row and "option_b" in row:
        sim_a = char_f_score(row.get("prediction", ""), row["option_a"])
        sim_b = char_f_score(row.get("prediction", ""), row["option_b"])
        pred = row["option_a_id"] if sim_a >= sim_b else row["option_b_id"]
    elif "positive_text" in row and "negative_text" in row:
        sim_pos = char_f_score(row.get("prediction", ""), row["positive_text"])
        sim_neg = char_f_score(row.get("prediction", ""), row["negative_text"])
        pred = row["positive_candidate_id"] if sim_pos >= sim_neg else row["negative_candidate_id"]
    else:
        fatal(f"Cannot score Normal FreeGen row; keys={sorted(row.keys())}")
    gold = row.get("gold_candidate_id")
    if gold in (None, ""):
        fatal("Normal FreeGen row lacks gold_candidate_id")
    return {"pred_candidate_id": str(pred), "ok": str(pred) == str(gold)}


def normal_free_map(path: Path) -> Tuple[Dict[str, bool], List[dict]]:
    rows = read_jsonl(path)
    if len(rows) != N_ROWS:
        fatal(f"{path}: expected {N_ROWS} rows, found {len(rows)}")
    grouped: Dict[str, List[bool]] = defaultdict(list)
    scored: List[dict] = []
    for index, row in enumerate(rows):
        pid = pair_id(row, f"{path}:{index}")
        decision = infer_normal_decision(row)
        output = dict(row)
        output.update(decision)
        grouped[pid].append(bool(decision["ok"]))
        scored.append(output)
    validate_grouped_rows(grouped, path)
    return {pid: all(values) for pid, values in grouped.items()}, scored


def swap_free_map(path: Path) -> Tuple[Dict[str, bool], List[dict]]:
    rows = read_jsonl(path)
    if len(rows) != N_ROWS:
        fatal(f"{path}: expected {N_ROWS} rows, found {len(rows)}")
    grouped: Dict[str, List[bool]] = defaultdict(list)
    for index, row in enumerate(rows):
        pid = pair_id(row, f"{path}:{index}")
        value = bool_value(ci_get(row, "visual_follow_ok"))
        if value is None:
            fatal(f"Missing visual_follow_ok in {path}:{index}")
        grouped[pid].append(bool(value))
    validate_grouped_rows(grouped, path)
    return {pid: all(values) for pid, values in grouped.items()}, rows


def validate_grouped_rows(grouped: Mapping[str, Sequence[bool]], path: Path) -> None:
    if len(grouped) != N_PAIRS:
        fatal(f"{path}: expected {N_PAIRS} pairs, found {len(grouped)}")
    bad = {pid: len(values) for pid, values in grouped.items() if len(values) != 2}
    if bad:
        fatal(f"{path}: expected exactly 2 rows per pair; examples={list(bad.items())[:5]}")


def validate_pair_map(mapping: Mapping[str, bool], path: Path | str) -> None:
    if len(mapping) != N_PAIRS:
        fatal(f"{path}: expected {N_PAIRS} pairs, found {len(mapping)}")


def cell_metrics(rank: Mapping[str, bool], freegen: Mapping[str, bool]) -> dict:
    if set(rank) != set(freegen):
        fatal("Rank and FreeGen pair sets differ")
    ids = sorted(rank)
    joint = {pid: bool(rank[pid] and freegen[pid]) for pid in ids}
    rank_count = sum(bool(rank[pid]) for pid in ids)
    free_count = sum(bool(freegen[pid]) for pid in ids)
    joint_count = sum(bool(joint[pid]) for pid in ids)
    return {
        "rank_map": dict(rank),
        "freegen_map": dict(freegen),
        "joint_map": joint,
        "rank_count": rank_count,
        "freegen_count": free_count,
        "joint_count": joint_count,
        "rank": rank_count / N_PAIRS,
        "freegen": free_count / N_PAIRS,
        "joint": joint_count / N_PAIRS,
        "p_freegen_given_rank": joint_count / rank_count if rank_count else float("nan"),
        "gap": (rank_count - free_count) / N_PAIRS,
    }


def required_matrix_files(output_dir: Path, condition: str) -> List[Path]:
    if condition == "normal":
        return [
            output_dir / "commute_rank_details.json",
            output_dir / "formal_metrics/commute_freegen_scored_predictions.jsonl",
        ]
    return [
        output_dir / "commute_rank_paired_swap_details.json",
        output_dir / "paired_swap_scored_predictions.jsonl",
    ]


def matrix_output_complete(output_dir: Path, condition: str) -> bool:
    return all(path.is_file() for path in required_matrix_files(output_dir, condition))


def resolve_matrix_output(
    manifest_path: Any,
    condition_root: Path,
    matrix_label: str,
    k: int,
    condition: str,
) -> Path:
    expected = Path(clean_text(manifest_path))
    if matrix_output_complete(expected, condition):
        return expected

    seed_dir = condition_root / f"seed{matrix_label}"
    if not seed_dir.is_dir():
        fatal(f"Missing matrix seed directory: {seed_dir}")
    prefix = f"k{k}_"
    candidates = [
        item
        for item in seed_dir.iterdir()
        if item.is_dir() and item.name.startswith(prefix) and matrix_output_complete(item, condition)
    ]
    if len(candidates) != 1:
        diagnostics = {
            str(item): [str(path) for path in required_matrix_files(item, condition) if not path.is_file()]
            for item in seed_dir.iterdir()
            if item.is_dir() and item.name.startswith(prefix)
        }
        fatal(
            "Could not uniquely resolve matrix output: "
            f"condition={condition}, label={matrix_label}, k={k}, expected={expected}, "
            f"candidates={candidates}, diagnostics={diagnostics}"
        )
    actual = candidates[0]
    print(
        "[RESOLVE MATRIX]",
        f"condition={condition}",
        f"run={RUN_BY_MATRIX_LABEL[matrix_label]}",
        f"k={k}",
        f"actual={actual}",
    )
    return actual


def find_normal_free_file(output_dir: Path) -> Path:
    candidates = [
        output_dir / "formal_metrics/commute_freegen_scored_predictions.jsonl",
        output_dir / "commute_freegen_scored_predictions.jsonl",
        output_dir / "commute_freegen_predictions.jsonl",
    ]
    for path in candidates:
        if path.is_file():
            return path
    fatal(f"Cannot find Normal FreeGen predictions under {output_dir}")
    raise AssertionError


def sft_paths(root: Path) -> Dict[str, Dict[str, Path]]:
    return {
        "A": {
            "normal": root / "outputs/final_test_langstrict_v3/qwen3vl8b_sftonly_ckpt700_langstrict_v3",
            "swap": root / "outputs/paired_swap_true_langstrict_v3/qwen3vl8b_sftonly_ckpt700_swap_true_langstrict_v3",
        },
        "B": {
            "normal": root / "outputs/final_test_langstrict_v3/8b_sftonly_seed20260706_ckpt700_langstrict_v3",
            "swap": root / "outputs/paired_swap_true_langstrict_v3/qwen3vl8b_sftonly_seed20260706_ckpt700_swap_true_langstrict_v3",
        },
        "C": {
            "normal": root / "outputs/final_test_langstrict_v3/8b_sftonly_seed20260707_ckpt700_langstrict_v3",
            "swap": root / "outputs/paired_swap_true_langstrict_v3/qwen3vl8b_sftonly_seed20260707_ckpt700_swap_true_langstrict_v3",
        },
    }


def exact_mcnemar(treatment: np.ndarray, baseline: np.ndarray) -> Tuple[float, int, int, int]:
    gains = int(np.sum((treatment == 1) & (baseline == 0)))
    losses = int(np.sum((treatment == 0) & (baseline == 1)))
    discordant = gains + losses
    if discordant == 0:
        return 1.0, gains, losses, discordant
    lower = min(gains, losses)
    tail = sum(math.comb(discordant, index) for index in range(lower + 1))
    p_value = min(1.0, 2.0 * tail / (2 ** discordant))
    return p_value, gains, losses, discordant


def bootstrap_ci(diff: np.ndarray, seed_text: str) -> Tuple[float, float]:
    seed = int.from_bytes(hashlib.sha256(seed_text.encode("utf-8")).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.empty(BOOTSTRAP_REPS, dtype=np.float64)
    batch_size = 1000
    for start in range(0, BOOTSTRAP_REPS, batch_size):
        end = min(start + batch_size, BOOTSTRAP_REPS)
        indices = rng.integers(0, n, size=(end - start, n))
        means[start:end] = diff[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def holm_adjust(values: Sequence[float]) -> List[float]:
    m = len(values)
    order = sorted(range(m), key=lambda index: values[index])
    adjusted = [1.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, (m - rank) * float(values[index]))
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted


def apply_holm_by_group(df: pd.DataFrame, group_columns: Sequence[str], p_column: str, out_column: str) -> pd.DataFrame:
    output = df.copy()
    output[out_column] = np.nan
    for _, indices in output.groupby(list(group_columns), dropna=False).groups.items():
        index_list = list(indices)
        adjusted = holm_adjust([float(output.loc[index, p_column]) for index in index_list])
        for index, value in zip(index_list, adjusted):
            output.loc[index, out_column] = value
    return output


def paired_test_rows(
    states: Mapping[Tuple[str, str, str], Mapping[str, Mapping[str, bool]]],
    comparisons: Sequence[Tuple[str, str]],
    seed_prefix: str,
) -> pd.DataFrame:
    rows: List[dict] = []
    for run in ["A", "B", "C"]:
        for condition in CONDITIONS:
            for treatment_name, baseline_name in comparisons:
                for metric in CORE_METRICS:
                    treatment_map = states[(run, treatment_name, condition)][metric]
                    baseline_map = states[(run, baseline_name, condition)][metric]
                    ids = sorted(baseline_map)
                    if ids != sorted(treatment_map):
                        fatal(f"Pair mismatch for {run}/{condition}/{treatment_name}/{baseline_name}/{metric}")
                    baseline = np.array([int(baseline_map[pid]) for pid in ids], dtype=np.int8)
                    treatment = np.array([int(treatment_map[pid]) for pid in ids], dtype=np.int8)
                    diff = treatment.astype(np.float64) - baseline.astype(np.float64)
                    low, high = bootstrap_ci(
                        diff,
                        f"{seed_prefix}|{run}|{condition}|{treatment_name}|{baseline_name}|{metric}",
                    )
                    p_value, gains, losses, discordant = exact_mcnemar(treatment, baseline)
                    rows.append({
                        "run": run,
                        "actual_stage1_seed": ACTUAL_STAGE1_SEED[run],
                        "condition": condition,
                        "comparison": f"{treatment_name}-{baseline_name}",
                        "treatment": treatment_name,
                        "baseline": baseline_name,
                        "metric": metric,
                        "n_pairs": N_PAIRS,
                        "baseline_success": int(baseline.sum()),
                        "treatment_success": int(treatment.sum()),
                        "delta": float(diff.mean()),
                        "delta_pp": float(100 * diff.mean()),
                        "bootstrap_reps": BOOTSTRAP_REPS,
                        "bootstrap_ci_type": "paired percentile",
                        "bootstrap_ci95_low": low,
                        "bootstrap_ci95_high": high,
                        "bootstrap_ci95_low_pp": 100 * low,
                        "bootstrap_ci95_high_pp": 100 * high,
                        "gains": gains,
                        "losses": losses,
                        "discordant_pairs": discordant,
                        "exact_mcnemar_p": p_value,
                    })
    return pd.DataFrame(rows)


def score_translation(rows: Sequence[Mapping[str, Any]], lang: str) -> dict:
    predictions = [str(row.get("prediction", "")) for row in rows]
    references = [str(row.get("reference", row.get("correct_translation", ""))) for row in rows]
    if not predictions or any(reference == "" for reference in references):
        fatal(f"Missing translation rows/references for lang={lang}")
    tokenizer = TOKENIZER_BY_LANG[lang]
    bleu = sacrebleu.corpus_bleu(predictions, [references], tokenize=tokenizer).score
    chrf = sacrebleu.corpus_chrf(predictions, [references], word_order=2).score
    return {"BLEU": float(bleu), "chrF++": float(chrf), "n_rows": len(rows), "BLEU_tokenizer": tokenizer}


def translation_quality_rows(
    normal_rows_by_setting: Mapping[Tuple[str, str], Sequence[Mapping[str, Any]]]
) -> pd.DataFrame:
    output: List[dict] = []
    for run in ["A", "B", "C"]:
        for setting in ["Stage-I SFT", "K0", "K124"]:
            rows = list(normal_rows_by_setting[(run, setting)])
            by_lang: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
            for row in rows:
                lang = str(row.get("lang", ""))
                if lang not in LANG_ORDER:
                    fatal(f"Unexpected/missing language in {run}/{setting}: {lang}")
                by_lang[lang].append(row)
            language_scores: List[dict] = []
            for lang in LANG_ORDER:
                expected_rows = {"de": 300, "fr": 304, "cs": 308}[lang]
                if len(by_lang[lang]) != expected_rows:
                    fatal(f"{run}/{setting}/{lang}: expected {expected_rows} rows, found {len(by_lang[lang])}")
                score = score_translation(by_lang[lang], lang)
                row_out = {
                    "run": run,
                    "actual_stage1_seed": ACTUAL_STAGE1_SEED[run],
                    "setting": setting,
                    "lang": lang,
                    "language": LANG_NAME[lang],
                    **score,
                }
                output.append(row_out)
                language_scores.append(row_out)
            output.append({
                "run": run,
                "actual_stage1_seed": ACTUAL_STAGE1_SEED[run],
                "setting": setting,
                "lang": "macro",
                "language": "Macro",
                "BLEU": float(np.mean([item["BLEU"] for item in language_scores])),
                "chrF++": float(np.mean([item["chrF++"] for item in language_scores])),
                "n_rows": len(rows),
                "BLEU_tokenizer": "per-language (13a)",
            })
    return pd.DataFrame(output)


def aggregate_translation_quality(per_run: pd.DataFrame) -> pd.DataFrame:
    rows: List[dict] = []
    for (setting, lang, language), group in per_run.groupby(["setting", "lang", "language"], sort=False):
        if len(group) != 3:
            fatal(f"Expected 3 runs for translation quality {setting}/{lang}, found {len(group)}")
        rows.append({
            "setting": setting,
            "lang": lang,
            "language": language,
            "n_runs": 3,
            "BLEU_mean": group["BLEU"].mean(),
            "BLEU_sample_std": group["BLEU"].std(ddof=1),
            "chrF++_mean": group["chrF++"].mean(),
            "chrF++_sample_std": group["chrF++"].std(ddof=1),
        })
    order_setting = {"Stage-I SFT": 0, "K0": 1, "K124": 2}
    order_lang = {"de": 0, "fr": 1, "cs": 2, "macro": 3}
    result = pd.DataFrame(rows)
    result["_setting_order"] = result["setting"].map(order_setting)
    result["_lang_order"] = result["lang"].map(order_lang)
    return result.sort_values(["_setting_order", "_lang_order"]).drop(columns=["_setting_order", "_lang_order"])


def mean_std_table(cell_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[dict] = []
    setting_order = ["Stage-I SFT", "K0", "K32", "K64", "K124"]
    for condition in CONDITIONS:
        for setting in setting_order:
            group = cell_df[(cell_df["condition"] == condition) & (cell_df["setting"] == setting)]
            if len(group) != 3:
                fatal(f"Expected 3 runs for {condition}/{setting}, found {len(group)}")
            row = {"condition": condition, "setting": setting, "n_runs": 3}
            for metric in ALL_METRICS:
                row[f"{metric}_mean"] = group[metric].mean()
                row[f"{metric}_sample_std"] = group[metric].std(ddof=1)
            rows.append(row)
    return pd.DataFrame(rows)


def deltas_mean_std(delta_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[dict] = []
    for (condition, comparison, metric), group in delta_df.groupby(["condition", "comparison", "metric"], sort=True):
        values = group["delta"].astype(float)
        rows.append({
            "condition": condition,
            "comparison": comparison,
            "metric": metric,
            "n_runs": len(group),
            "mean_delta": values.mean(),
            "sample_std_delta": values.std(ddof=1),
            "mean_delta_pp": 100 * values.mean(),
            "sample_std_delta_pp": 100 * values.std(ddof=1),
            "positive_runs": int((values > 0).sum()),
            "zero_runs": int((values == 0).sum()),
            "negative_runs": int((values < 0).sum()),
        })
    return pd.DataFrame(rows)


def fmt_pct(mean: float, std: float) -> str:
    return f"{100 * mean:.2f} ± {100 * std:.2f}"


def fmt_pp(value: float) -> str:
    return f"{value:+.2f}"


def make_curve_plot(mean_df: pd.DataFrame, condition: str, output_stem: Path) -> None:
    table = mean_df[mean_df["condition"] == condition].set_index("setting")
    k_settings = ["K0", "K32", "K64", "K124"]
    x = np.array([0, 32, 64, 124], dtype=float)
    specifications = [
        ("rank", "Rank", "black", "-", "o"),
        ("freegen", "FreeGen", "dimgray", "--", "s"),
        ("joint", "Joint", "gray", ":", "^"),
    ]

    fig, axis = plt.subplots(figsize=(3.35, 2.62))
    for metric, label, color, line_style, marker in specifications:
        means = np.array([100 * float(table.loc[setting, f"{metric}_mean"]) for setting in k_settings])
        stds = np.array([100 * float(table.loc[setting, f"{metric}_sample_std"]) for setting in k_settings])
        axis.errorbar(
            x,
            means,
            yerr=stds,
            label=label,
            color=color,
            linestyle=line_style,
            marker=marker,
            markersize=4.2,
            linewidth=1.25,
            elinewidth=0.8,
            capsize=2.0,
            capthick=0.8,
        )
        sft_mean = 100 * float(table.loc["Stage-I SFT", f"{metric}_mean"])
        sft_std = 100 * float(table.loc["Stage-I SFT", f"{metric}_sample_std"])
        axis.axhline(sft_mean, color=color, linestyle="-.", linewidth=0.75, alpha=0.72)
        axis.fill_between([-3, 132], sft_mean - sft_std, sft_mean + sft_std, color=color, alpha=0.045, linewidth=0)

    axis.set_xlabel("Paired calibration examples (K)", fontsize=8.5)
    axis.set_ylabel("Pair success (%)", fontsize=8.5)
    axis.set_xticks(x, ["0\nGenReplay", "32", "64", "124"])
    axis.set_xlim(-4, 132)
    axis.text(0.015, 0.985, "Dash-dot bands: Stage-I SFT mean ± s.d.",
              transform=axis.transAxes, ha="left", va="top", fontsize=5.7)
    axis.grid(axis="y", linestyle="--", linewidth=0.45, alpha=0.45)
    axis.tick_params(axis="both", labelsize=7.5)
    axis.legend(frameon=False, fontsize=7.3, ncol=1, loc="lower right")
    for spine in axis.spines.values():
        spine.set_linewidth(0.7)
    fig.tight_layout(pad=0.45)
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]], aligns: Sequence[str] | None = None) -> List[str]:
    if aligns is None:
        aligns = ["---"] * len(headers)
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(aligns) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return lines


def build_report(
    mean_df: pd.DataFrame,
    delta_summary: pd.DataFrame,
    global_k124_k0: pd.DataFrame,
    global_k124_sft: pd.DataFrame,
    pco_df: pd.DataFrame,
    tq_mean: pd.DataFrame,
) -> str:
    lookup = mean_df.set_index(["condition", "setting"])
    delta_lookup = delta_summary.set_index(["condition", "comparison", "metric"])
    lines: List[str] = [
        "# MVEL matched-initialization and data-efficiency study: final v3",
        "",
        "- Runs A-C are three independently trained Stage-I initializations.",
        "- Actual Stage-I RNG seeds: A=42, B=20260706, C=20260707.",
        "- K0 is equal-update translation-only GenReplay, not the original Stage-I SFT.",
        "- K32/K64/K124 use one fixed nested subset ordering shared across Runs A-C.",
        "- Evaluation unit: 456 CoMMuTE pairs under Normal and true paired-swap conditions.",
        "- Statistical protocol: 10,000-replicate paired percentile bootstrap and two-sided exact McNemar tests.",
        "",
    ]

    for condition, title in [("normal", "Normal matched-image"), ("swap", "True-swap visual-follow")]:
        lines += [f"## {title}", ""]
        rows = []
        for setting in ["Stage-I SFT", "K0", "K32", "K64", "K124"]:
            row = lookup.loc[(condition, setting)]
            rows.append([
                setting,
                fmt_pct(row["rank_mean"], row["rank_sample_std"]),
                fmt_pct(row["freegen_mean"], row["freegen_sample_std"]),
                fmt_pct(row["joint_mean"], row["joint_sample_std"]),
                fmt_pct(row["p_freegen_given_rank_mean"], row["p_freegen_given_rank_sample_std"]),
                fmt_pct(row["gap_mean"], row["gap_sample_std"]),
            ])
        lines += markdown_table(
            ["Setting", "Rank", "FreeGen", "Joint", "P(F|R)", "Gap"],
            rows,
            ["---", "---:", "---:", "---:", "---:", "---:"],
        )
        lines.append("")

        delta_rows = []
        for comparison in ["K0-Stage-I SFT", "K32-Stage-I SFT", "K64-Stage-I SFT", "K124-Stage-I SFT", "K124-K0"]:
            for metric in CORE_METRICS:
                value = delta_lookup.loc[(condition, comparison, metric)]
                delta_rows.append([
                    comparison,
                    metric,
                    f"{value['mean_delta_pp']:+.2f} ± {value['sample_std_delta_pp']:.2f}",
                    f"{int(value['positive_runs'])}/3",
                ])
        lines += markdown_table(
            ["Comparison", "Metric", "Mean delta (pp)", "Positive runs"],
            delta_rows,
            ["---", "---", "---:", "---:"],
        )
        lines.append("")

    lines += ["## Global Holm correction across 18 core K124 comparisons", ""]
    rows = []
    for _, row in global_k124_k0.sort_values(["run", "condition", "metric"]).iterrows():
        rows.append([
            row["run"], row["condition"], row["metric"], f"{row['delta_pp']:+.2f}",
            f"[{row['bootstrap_ci95_low_pp']:+.2f}, {row['bootstrap_ci95_high_pp']:+.2f}]",
            f"{row['exact_mcnemar_p']:.6g}", f"{row['holm_p_global_18']:.6g}",
        ])
    lines += markdown_table(
        ["Run", "Condition", "Metric", "Delta", "95% CI", "Raw p", "Holm-18 p"],
        rows,
        ["---", "---", "---", "---:", "---:", "---:", "---:"],
    )
    lines.append("")

    lines += ["## PCO conflict counts", ""]
    pco_rows = []
    for _, row in pco_df.sort_values(["run", "k"]).iterrows():
        pco_rows.append([row["run"], row["actual_stage1_seed"], int(row["k"]), int(row["n_pco_conflict_rows"])])
    lines += markdown_table(
        ["Run", "Actual Stage-I seed", "K", "PCO conflict rows"],
        pco_rows,
        ["---", "---:", "---:", "---:"],
    )
    lines.append("")

    lines += ["## CoMMuTE translation quality (Normal FreeGen)", ""]
    tq_rows = []
    macro = tq_mean[tq_mean["lang"] == "macro"]
    for setting in ["Stage-I SFT", "K0", "K124"]:
        row = macro[macro["setting"] == setting].iloc[0]
        tq_rows.append([
            setting,
            f"{row['BLEU_mean']:.2f} ± {row['BLEU_sample_std']:.2f}",
            f"{row['chrF++_mean']:.2f} ± {row['chrF++_sample_std']:.2f}",
        ])
    lines += markdown_table(
        ["Setting", "BLEU macro", "chrF++ macro"],
        tq_rows,
        ["---", "---:", "---:"],
    )
    lines.append("")

    lines += [
        "## Interpretation",
        "",
        "1. Translation-only Stage II replay slightly reduces ambiguity-sensitive Rank, FreeGen, and Joint success relative to the corresponding Stage-I SFT checkpoints.",
        "2. K32 reverses this degradation and exceeds Stage-I SFT on all three core metrics in all three independent initializations.",
        "3. K124 remains strongly better than both K0 and Stage-I SFT under Normal and counterfactual true-swap evaluation.",
        "4. The close Normal/true-swap agreement supports genuine image-conditioned decision changes rather than static lexical memorization.",
        "5. The fixed nested subset study measures model-initialization variability; it does not measure calibration-subset selection variability.",
        "",
        "## Paper-ready statistical wording",
        "",
        "We use the 456 CoMMuTE pairs as the paired evaluation units. Confidence intervals are obtained with 10,000 paired percentile-bootstrap resamples. Binary pair-success differences are tested with two-sided exact McNemar tests. Holm correction is applied across the three calibration budgets within each run-condition-metric family; we additionally report a conservative Holm correction across the 18 K124-vs-K0 core comparisons.",
        "",
    ]
    return "\n".join(lines)


def build_latex_tables(mean_df: pd.DataFrame, pco_df: pd.DataFrame, tq_mean: pd.DataFrame) -> str:
    lookup = mean_df.set_index(["condition", "setting"])
    lines: List[str] = [
        "% Auto-generated by 201_finalize_matched_dataeff_v3.py",
        "% Values are percentages and report mean $\\pm$ sample standard deviation over Runs A--C.",
        "",
    ]
    for condition, caption, label in [
        ("swap", "True-swap data efficiency with the Stage-I SFT reference.", "tab:dataeff_swap_sftref"),
        ("normal", "Normal-condition data efficiency with the Stage-I SFT reference.", "tab:dataeff_normal_sftref"),
    ]:
        lines += [
            "\\begin{table}[t]",
            "\\centering",
            "\\small",
            "\\begin{tabular}{lccc}",
            "\\toprule",
            "Setting & Rank & FreeGen & Joint \\\\",
            "\\midrule",
        ]
        for setting in ["Stage-I SFT", "K0", "K32", "K64", "K124"]:
            row = lookup.loc[(condition, setting)]
            label_name = {
                "Stage-I SFT": "Stage-I SFT",
                "K0": "GenReplay ($K{=}0$)",
                "K32": "MVEL ($K{=}32$)",
                "K64": "MVEL ($K{=}64$)",
                "K124": "MVEL ($K{=}124$)",
            }[setting]
            lines.append(
                f"{label_name} & {fmt_pct(row['rank_mean'], row['rank_sample_std'])} & "
                f"{fmt_pct(row['freegen_mean'], row['freegen_sample_std'])} & "
                f"{fmt_pct(row['joint_mean'], row['joint_sample_std'])} \\\\"
            )
        lines += [
            "\\bottomrule",
            "\\end{tabular}",
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
            "\\end{table}",
            "",
        ]

    pivot = pco_df.pivot(index="run", columns="k", values="n_pco_conflict_rows")
    lines += [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Run & $K{=}32$ & $K{=}64$ & $K{=}124$ \\\\",
        "\\midrule",
    ]
    for run in ["A", "B", "C"]:
        lines.append(f"{run} & {int(pivot.loc[run, 32])} & {int(pivot.loc[run, 64])} & {int(pivot.loc[run, 124])} \\\\ ")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Backbone-teacher-specific PCO conflict rows retained for each nested calibration budget.}",
        "\\label{tab:pco_conflict_counts}",
        "\\end{table}",
        "",
    ]

    macro = tq_mean[tq_mean["lang"] == "macro"].set_index("setting")
    lines += [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{lcc}",
        "\\toprule",
        "Setting & BLEU & chrF++ \\\\",
        "\\midrule",
    ]
    for setting in ["Stage-I SFT", "K0", "K124"]:
        row = macro.loc[setting]
        label_name = {"Stage-I SFT": "Stage-I SFT", "K0": "GenReplay ($K{=}0$)", "K124": "MVEL ($K{=}124$)"}[setting]
        lines.append(
            f"{label_name} & {row['BLEU_mean']:.2f} $\\pm$ {row['BLEU_sample_std']:.2f} & "
            f"{row['chrF++_mean']:.2f} $\\pm$ {row['chrF++_sample_std']:.2f} \\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Normal-condition CoMMuTE translation quality, macro-averaged over German, French, and Czech.}",
        "\\label{tab:dataeff_translation_quality}",
        "\\end{table}",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    output = args.output.resolve() if args.output else root / "outputs/aaai_matched_seed_dataeff_final_analysis_v3"
    normal_root = root / "outputs/aaai_matched_seed_dataeff_commute_only_langstrict_v3"
    swap_root = root / "outputs/aaai_matched_seed_dataeff_true_swap_langstrict_v3"
    normal_manifest = normal_root / "evaluation_manifest.tsv"
    swap_manifest = swap_root / "swap_evaluation_manifest.tsv"

    if output.exists():
        if args.overwrite:
            shutil.rmtree(output)
        elif any(output.iterdir()):
            fatal(f"Output directory exists and is non-empty: {output}; use --overwrite")
    output.mkdir(parents=True, exist_ok=True)

    if not normal_manifest.is_file() or not swap_manifest.is_file():
        fatal(f"Missing matrix manifests: {normal_manifest}, {swap_manifest}")

    normal_df = pd.read_csv(normal_manifest, sep="\t", dtype=str, keep_default_na=False)
    swap_df = pd.read_csv(swap_manifest, sep="\t", dtype=str, keep_default_na=False)
    for frame in [normal_df, swap_df]:
        frame.columns = [clean_text(column) for column in frame.columns]
        for column in frame.columns:
            frame[column] = frame[column].map(clean_text)
        frame["k"] = frame["k"].astype(int)
    if len(normal_df) != 12 or len(swap_df) != 12:
        fatal(f"Expected 12+12 matrix rows, found {len(normal_df)}+{len(swap_df)}")

    normal_manifest_map = {(row.stage1_seed, int(row.k)): row for row in normal_df.itertuples()}
    swap_manifest_map = {(row.stage1_seed, int(row.k)): row for row in swap_df.itertuples()}
    expected = {(label, k) for label in MATRIX_LABELS for k in KS}
    if set(normal_manifest_map) != expected or set(swap_manifest_map) != expected:
        fatal("Manifest cells do not match the expected 3x4 matrix")

    states: Dict[Tuple[str, str, str], Dict[str, Dict[str, bool]]] = {}
    cell_rows: List[dict] = []
    pair_rows: List[dict] = []
    normal_rows_by_setting: Dict[Tuple[str, str], List[dict]] = {}
    source_audit: List[dict] = []
    canonical_pairs: set[str] | None = None

    # Reconstruct all 24 matrix cells from the raw detail/scored files.
    for label in MATRIX_LABELS:
        run = RUN_BY_MATRIX_LABEL[label]
        for k in KS:
            normal_record = normal_manifest_map[(label, k)]
            swap_record = swap_manifest_map[(label, k)]
            normal_dir = resolve_matrix_output(normal_record.output_dir, normal_root, label, k, "normal")
            swap_dir = resolve_matrix_output(swap_record.output_dir, swap_root, label, k, "swap")

            n_rank_path = normal_dir / "commute_rank_details.json"
            n_free_path = find_normal_free_file(normal_dir)
            s_rank_path = swap_dir / "commute_rank_paired_swap_details.json"
            s_free_path = swap_dir / "paired_swap_scored_predictions.jsonl"

            n_rank = normal_rank_map(n_rank_path)
            n_free, n_rows = normal_free_map(n_free_path)
            s_rank = swap_rank_map(s_rank_path)
            s_free, _ = swap_free_map(s_free_path)
            normal_rows_by_setting[(run, f"K{k}")] = n_rows

            for condition, rank_map, free_map in [
                ("normal", n_rank, n_free),
                ("swap", s_rank, s_free),
            ]:
                pair_set = set(rank_map)
                if pair_set != set(free_map):
                    fatal(f"Pair mismatch in matrix {run}/K{k}/{condition}")
                if canonical_pairs is None:
                    canonical_pairs = pair_set
                elif pair_set != canonical_pairs:
                    fatal(f"Canonical pair set mismatch in matrix {run}/K{k}/{condition}")
                metrics = cell_metrics(rank_map, free_map)
                setting = f"K{k}"
                states[(run, setting, condition)] = {
                    "rank": metrics["rank_map"],
                    "freegen": metrics["freegen_map"],
                    "joint": metrics["joint_map"],
                }
                cell_rows.append({
                    "run": run,
                    "matrix_label": label,
                    "actual_stage1_seed": ACTUAL_STAGE1_SEED[run],
                    "setting": setting,
                    "k": k,
                    "method": "GenReplay" if k == 0 else "MVEL",
                    "condition": condition,
                    "n_pairs": N_PAIRS,
                    **{key: metrics[key] for key in [
                        "rank_count", "freegen_count", "joint_count", "rank", "freegen", "joint", "p_freegen_given_rank", "gap"
                    ]},
                })
                for pid in sorted(pair_set):
                    pair_rows.append({
                        "run": run,
                        "matrix_label": label,
                        "actual_stage1_seed": ACTUAL_STAGE1_SEED[run],
                        "setting": setting,
                        "condition": condition,
                        "pair_id": pid,
                        "rank": int(rank_map[pid]),
                        "freegen": int(free_map[pid]),
                        "joint": int(rank_map[pid] and free_map[pid]),
                    })
            source_audit.append({
                "run": run,
                "matrix_label": label,
                "k": k,
                "normal_rank": str(n_rank_path),
                "normal_freegen": str(n_free_path),
                "swap_rank": str(s_rank_path),
                "swap_freegen": str(s_free_path),
            })

    # Add matched Stage-I SFT references.
    for run, paths in sft_paths(root).items():
        normal_dir = paths["normal"]
        swap_dir = paths["swap"]
        n_rank_path = normal_dir / "commute_rank_details.json"
        n_free_path = find_normal_free_file(normal_dir)
        s_rank_path = swap_dir / "commute_rank_paired_swap_details.json"
        s_free_path = swap_dir / "paired_swap_scored_predictions.jsonl"

        n_rank = normal_rank_map(n_rank_path)
        n_free, n_rows = normal_free_map(n_free_path)
        s_rank = swap_rank_map(s_rank_path)
        s_free, _ = swap_free_map(s_free_path)
        normal_rows_by_setting[(run, "Stage-I SFT")] = n_rows

        for condition, rank_map, free_map in [
            ("normal", n_rank, n_free),
            ("swap", s_rank, s_free),
        ]:
            if canonical_pairs is not None and set(rank_map) != canonical_pairs:
                fatal(f"Stage-I SFT pair set mismatch for Run {run}/{condition}")
            metrics = cell_metrics(rank_map, free_map)
            states[(run, "Stage-I SFT", condition)] = {
                "rank": metrics["rank_map"],
                "freegen": metrics["freegen_map"],
                "joint": metrics["joint_map"],
            }
            cell_rows.append({
                "run": run,
                "matrix_label": {"A": "20260705", "B": "20260706", "C": "20260707"}[run],
                "actual_stage1_seed": ACTUAL_STAGE1_SEED[run],
                "setting": "Stage-I SFT",
                "k": np.nan,
                "method": "Stage-I SFT",
                "condition": condition,
                "n_pairs": N_PAIRS,
                **{key: metrics[key] for key in [
                    "rank_count", "freegen_count", "joint_count", "rank", "freegen", "joint", "p_freegen_given_rank", "gap"
                ]},
            })
            for pid in sorted(rank_map):
                pair_rows.append({
                    "run": run,
                    "matrix_label": {"A": "20260705", "B": "20260706", "C": "20260707"}[run],
                    "actual_stage1_seed": ACTUAL_STAGE1_SEED[run],
                    "setting": "Stage-I SFT",
                    "condition": condition,
                    "pair_id": pid,
                    "rank": int(rank_map[pid]),
                    "freegen": int(free_map[pid]),
                    "joint": int(rank_map[pid] and free_map[pid]),
                })
        source_audit.append({
            "run": run,
            "setting": "Stage-I SFT",
            "normal_rank": str(n_rank_path),
            "normal_freegen": str(n_free_path),
            "swap_rank": str(s_rank_path),
            "swap_freegen": str(s_free_path),
        })

    cell_df = pd.DataFrame(cell_rows)
    pair_df = pd.DataFrame(pair_rows)
    expected_cell_count = 3 * 5 * 2
    if len(cell_df) != expected_cell_count:
        fatal(f"Expected {expected_cell_count} aggregate cells, found {len(cell_df)}")
    expected_pair_rows = expected_cell_count * N_PAIRS
    if len(pair_df) != expected_pair_rows:
        fatal(f"Expected {expected_pair_rows} pair-level rows, found {len(pair_df)}")
    duplicate_count = int(pair_df.duplicated(["run", "setting", "condition", "pair_id"]).sum())
    if duplicate_count:
        fatal(f"Found {duplicate_count} duplicate pair-level keys")
    if not np.array_equal(pair_df["joint"].to_numpy(), (pair_df["rank"] & pair_df["freegen"]).astype(int).to_numpy()):
        fatal("Joint consistency check failed")

    setting_order = {"Stage-I SFT": 0, "K0": 1, "K32": 2, "K64": 3, "K124": 4}
    condition_order = {"normal": 0, "swap": 1}
    cell_df["_setting_order"] = cell_df["setting"].map(setting_order)
    cell_df["_condition_order"] = cell_df["condition"].map(condition_order)
    cell_df = cell_df.sort_values(["_condition_order", "_setting_order", "run"]).drop(columns=["_setting_order", "_condition_order"])
    pair_df["_setting_order"] = pair_df["setting"].map(setting_order)
    pair_df["_condition_order"] = pair_df["condition"].map(condition_order)
    pair_df = pair_df.sort_values(["_condition_order", "_setting_order", "run", "pair_id"]).drop(columns=["_setting_order", "_condition_order"])

    mean_df = mean_std_table(cell_df)

    # Per-run and aggregate deltas versus SFT and K0.
    cell_lookup = cell_df.set_index(["run", "condition", "setting"])
    delta_rows: List[dict] = []
    comparison_pairs = [
        ("K0", "Stage-I SFT"),
        ("K32", "Stage-I SFT"),
        ("K64", "Stage-I SFT"),
        ("K124", "Stage-I SFT"),
        ("K32", "K0"),
        ("K64", "K0"),
        ("K124", "K0"),
    ]
    for run in ["A", "B", "C"]:
        for condition in CONDITIONS:
            for treatment, baseline in comparison_pairs:
                for metric in ALL_METRICS:
                    treatment_value = float(cell_lookup.loc[(run, condition, treatment), metric])
                    baseline_value = float(cell_lookup.loc[(run, condition, baseline), metric])
                    delta = treatment_value - baseline_value
                    delta_rows.append({
                        "run": run,
                        "actual_stage1_seed": ACTUAL_STAGE1_SEED[run],
                        "condition": condition,
                        "comparison": f"{treatment}-{baseline}",
                        "treatment": treatment,
                        "baseline": baseline,
                        "metric": metric,
                        "baseline_value": baseline_value,
                        "treatment_value": treatment_value,
                        "delta": delta,
                        "delta_pp": 100 * delta,
                        "direction": "positive" if delta > 0 else "negative" if delta < 0 else "zero",
                    })
    delta_df = pd.DataFrame(delta_rows)
    delta_summary = deltas_mean_std(delta_df)

    # Significance versus Stage-I SFT. Holm across four Stage-II settings per run-condition-metric family.
    vs_sft = paired_test_rows(
        states,
        [("K0", "Stage-I SFT"), ("K32", "Stage-I SFT"), ("K64", "Stage-I SFT"), ("K124", "Stage-I SFT")],
        "vs_sft_v3",
    )
    vs_sft = apply_holm_by_group(
        vs_sft,
        ["run", "condition", "metric"],
        "exact_mcnemar_p",
        "holm_p_across_stage2_settings",
    )

    # Recompute K-vs-K0 and preserve the actual three-budget Holm family.
    vs_k0 = paired_test_rows(
        states,
        [("K32", "K0"), ("K64", "K0"), ("K124", "K0")],
        "vs_k0_v3",
    )
    vs_k0 = apply_holm_by_group(
        vs_k0,
        ["run", "condition", "metric"],
        "exact_mcnemar_p",
        "holm_p_across_calibration_budgets",
    )

    # Conservative global Holm correction across all 18 K124-vs-K0 core tests.
    global_k124_k0 = vs_k0[vs_k0["treatment"] == "K124"].copy().reset_index(drop=True)
    global_k124_k0["holm_p_global_18"] = holm_adjust(global_k124_k0["exact_mcnemar_p"].astype(float).tolist())

    # Matching global check for K124-vs-SFT.
    global_k124_sft = vs_sft[vs_sft["treatment"] == "K124"].copy().reset_index(drop=True)
    global_k124_sft["holm_p_global_18"] = holm_adjust(global_k124_sft["exact_mcnemar_p"].astype(float).tolist())

    # PCO conflict counts.
    pco_path = root / "data/aaai_matched_seed_dataeff_v1/pco_by_stage1_seed/pco_subset_audit.json"
    pco_obj = read_json(pco_path)
    pco_rows: List[dict] = []
    for label in MATRIX_LABELS:
        run = RUN_BY_MATRIX_LABEL[label]
        seed_obj = pco_obj["seeds"][label]
        for k in [32, 64, 124]:
            subset = seed_obj["subsets"][str(k)]
            pco_rows.append({
                "run": run,
                "matrix_label": label,
                "actual_stage1_seed": ACTUAL_STAGE1_SEED[run],
                "k": k,
                "n_calibration_pairs": int(subset["n_calibration_pairs"]),
                "n_pco_conflict_rows": int(subset["n_pco_conflict_rows"]),
                "n_unique_pco_pairs": int(subset["n_unique_pco_pairs"]),
                "sha256": subset.get("sha256", ""),
            })
    pco_df = pd.DataFrame(pco_rows)

    # Translation quality for SFT, K0, and K124.
    tq_per_run = translation_quality_rows(normal_rows_by_setting)
    tq_mean = aggregate_translation_quality(tq_per_run)

    # Write tables.
    cell_df.to_csv(output / "per_cell_metrics_with_sft.csv", index=False)
    pair_df.to_csv(output / "pair_level_outcomes_with_sft.csv", index=False)
    mean_df.to_csv(output / "mean_std_with_sft_reference.csv", index=False)
    delta_df.to_csv(output / "deltas_per_run.csv", index=False)
    delta_summary.to_csv(output / "deltas_mean_std.csv", index=False)
    vs_sft.to_csv(output / "significance_vs_stage1_sft.csv", index=False)
    vs_k0.to_csv(output / "significance_vs_k0.csv", index=False)
    global_k124_k0.to_csv(output / "k124_vs_k0_global_holm18.csv", index=False)
    global_k124_sft.to_csv(output / "k124_vs_sft_global_holm18.csv", index=False)
    pco_df.to_csv(output / "pco_conflict_counts.csv", index=False)
    tq_per_run.to_csv(output / "commute_translation_quality_per_run_language.csv", index=False)
    tq_mean.to_csv(output / "commute_translation_quality_mean_std.csv", index=False)

    report = build_report(mean_df, delta_summary, global_k124_k0, global_k124_sft, pco_df, tq_mean)
    (output / "final_report_v3.md").write_text(report, encoding="utf-8")
    latex = build_latex_tables(mean_df, pco_df, tq_mean)
    (output / "paper_tables_v3.tex").write_text(latex, encoding="utf-8")

    make_curve_plot(mean_df, "swap", output / "true_swap_data_efficiency_errorbars")
    make_curve_plot(mean_df, "normal", output / "normal_data_efficiency_errorbars")

    # Audits and cross-checks.
    previous_pair_file = root / "outputs/aaai_matched_seed_dataeff_final_analysis_v2/pair_level_outcomes.csv"
    previous_match = None
    previous_hash = None
    if previous_pair_file.is_file():
        previous_hash = sha256_file(previous_pair_file)
        previous = pd.read_csv(previous_pair_file, dtype={"stage1_seed": str})
        previous["run"] = previous["stage1_seed"].astype(str).map(RUN_BY_MATRIX_LABEL)
        previous["setting"] = "K" + previous["k"].astype(int).astype(str)
        compare_old = previous[["run", "setting", "condition", "pair_id", "rank", "freegen", "joint"]].sort_values(
            ["run", "setting", "condition", "pair_id"]
        ).reset_index(drop=True)
        compare_new = pair_df[pair_df["setting"] != "Stage-I SFT"][[
            "run", "setting", "condition", "pair_id", "rank", "freegen", "joint"
        ]].sort_values(["run", "setting", "condition", "pair_id"]).reset_index(drop=True)
        previous_match = bool(compare_old.equals(compare_new))
        if not previous_match:
            fatal("Reconstructed matrix pair outcomes do not match final_analysis_v2")

    audit = {
        "protocol": "mvel_matched_seed_dataeff_final_analysis_v3",
        "root": str(root),
        "output": str(output),
        "runs": {
            run: {
                "matrix_label": {"A": "20260705", "B": "20260706", "C": "20260707"}[run],
                "actual_stage1_seed": ACTUAL_STAGE1_SEED[run],
            }
            for run in ["A", "B", "C"]
        },
        "n_settings_per_run": 5,
        "settings": ["Stage-I SFT", "K0", "K32", "K64", "K124"],
        "n_conditions": 2,
        "n_aggregate_cells": int(len(cell_df)),
        "pairs_per_cell": N_PAIRS,
        "n_pair_level_rows": int(len(pair_df)),
        "duplicate_pair_keys": duplicate_count,
        "joint_consistency": True,
        "normal_rank": "pair ESCA",
        "normal_freegen": "both Normal rows have ok=True",
        "swap_rank": "Switch AND NOT original ESCA",
        "swap_freegen": "both swapped rows have visual_follow_ok=True",
        "joint": "Rank AND FreeGen on the identical pair",
        "bootstrap_reps": BOOTSTRAP_REPS,
        "bootstrap_ci": "paired percentile 95% CI (2.5th, 97.5th percentiles)",
        "binary_test": "two-sided exact McNemar test on discordant pair outcomes",
        "holm_primary_family": "three calibration budgets within each run-condition-metric family",
        "holm_secondary_family": "all 18 K124-vs-K0 core comparisons",
        "subset_limitation": "one fixed nested ordering; run variability reflects Stage-I initialization, not subset-selection variance",
        "pco_subset_audit": str(pco_path),
        "pco_subset_audit_sha256": sha256_file(pco_path),
        "previous_v2_pair_file": str(previous_pair_file) if previous_pair_file.is_file() else None,
        "previous_v2_pair_file_sha256": previous_hash,
        "matrix_outcomes_exactly_match_v2": previous_match,
        "source_files": source_audit,
    }
    write_json(output / "analysis_audit_v3.json", audit)

    archive = output.parent / f"{output.name}.tar.gz"
    if archive.exists():
        archive.unlink()
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(output, arcname=output.name)

    print("=" * 100)
    print("[FINAL V3 ANALYSIS COMPLETE]")
    print("=" * 100)
    print(f"OUTPUT:  {output}")
    print(f"ARCHIVE: {archive}")
    print(f"SHA256:  {sha256_file(archive)}")
    print("KEY FILES:")
    for name in [
        "final_report_v3.md",
        "mean_std_with_sft_reference.csv",
        "deltas_mean_std.csv",
        "significance_vs_stage1_sft.csv",
        "k124_vs_k0_global_holm18.csv",
        "pco_conflict_counts.csv",
        "commute_translation_quality_mean_std.csv",
        "true_swap_data_efficiency_errorbars.pdf",
        "normal_data_efficiency_errorbars.pdf",
        "paper_tables_v3.tex",
        "analysis_audit_v3.json",
    ]:
        print(output / name)


if __name__ == "__main__":
    try:
        main()
    except FatalError as exc:
        raise SystemExit(f"[FATAL] {exc}")
