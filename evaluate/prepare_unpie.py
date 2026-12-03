#!/usr/bin/env python3
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1] / "data/unpie_prepared"
PAIR_INPUT = ROOT / "unpie_pairs_valid_images.jsonl"
ROW_INPUT = ROOT / "unpie_eval_rows.jsonl"
OUTPUT_DIR = ROOT / "official_eval_v1"

REQUIRED_LANGS = ("de", "fr", "ko")
LANG_ORDER = {lang: index for index, lang in enumerate(REQUIRED_LANGS)}
SMOKE_SEED = 20260718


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


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    for path in (PAIR_INPUT, ROW_INPUT):
        if not path.is_file():
            raise FileNotFoundError(path)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    pairs = read_jsonl(PAIR_INPUT)
    source_rows = read_jsonl(ROW_INPUT)

    strict_pairs: list[dict[str, Any]] = []
    required = set(REQUIRED_LANGS)

    for raw_pair in pairs:
        eligible = set(raw_pair.get("eligible_languages", []))
        if not required.issubset(eligible):
            continue

        pair = dict(raw_pair)
        for key in ("image1_path", "image2_path"):
            relative = Path(str(pair[key]))
            absolute = relative if relative.is_absolute() else (ROOT / relative)
            absolute = absolute.resolve()
            if not absolute.is_file():
                raise FileNotFoundError(f"Missing image for {pair['pair_id']}: {absolute}")
            pair[f"{key}_relative"] = str(relative)
            pair[key] = str(absolute)

        strict_pairs.append(pair)

    strict_pairs.sort(
        key=lambda row: (
            str(row["split"]),
            int(row["source_index"]),
            str(row["pair_id"]),
        )
    )
    strict_ids = {str(row["pair_id"]) for row in strict_pairs}

    strict_rows: list[dict[str, Any]] = []
    for raw_row in source_rows:
        if str(raw_row["pair_id"]) not in strict_ids:
            continue
        if str(raw_row["target_lang"]) not in required:
            continue

        row = dict(raw_row)
        relative = Path(str(row["image_path"]))
        absolute = relative if relative.is_absolute() else (ROOT / relative)
        absolute = absolute.resolve()
        if not absolute.is_file():
            raise FileNotFoundError(f"Missing row image: {absolute}")

        row["image_path_relative"] = str(relative)
        row["image_path"] = str(absolute)
        row["lang"] = str(row["target_lang"])
        row["reference"] = str(row["correct_translation"])
        strict_rows.append(row)

    strict_rows.sort(
        key=lambda row: (
            LANG_ORDER[str(row["target_lang"])],
            str(row["split"]),
            str(row["pair_id"]),
            int(row["image_side"]),
        )
    )

    pair_split_counts = Counter(str(row["split"]) for row in strict_pairs)
    lang_counts = Counter(str(row["target_lang"]) for row in strict_rows)
    side_counts = Counter(int(row["image_side"]) for row in strict_rows)

    expected_pairs = 607
    expected_split = {"homographic": 304, "heterographic": 303}
    expected_lang = {"de": 1214, "fr": 1214, "ko": 1214}
    expected_side = {1: 1821, 2: 1821}

    if len(strict_pairs) != expected_pairs:
        raise RuntimeError(f"Expected {expected_pairs} pairs, found {len(strict_pairs)}")
    if dict(pair_split_counts) != expected_split:
        raise RuntimeError(f"Unexpected split counts: {dict(pair_split_counts)}")
    if dict(lang_counts) != expected_lang:
        raise RuntimeError(f"Unexpected language counts: {dict(lang_counts)}")
    if dict(side_counts) != expected_side:
        raise RuntimeError(f"Unexpected side counts: {dict(side_counts)}")

    write_jsonl(OUTPUT_DIR / "unpie_pairs_common607.jsonl", strict_pairs)
    write_jsonl(OUTPUT_DIR / "unpie_eval_rows_common607.jsonl", strict_rows)

    for lang in REQUIRED_LANGS:
        write_jsonl(
            OUTPUT_DIR / f"unpie_eval_rows_common607_{lang}.jsonl",
            [row for row in strict_rows if row["target_lang"] == lang],
        )

    rng = random.Random(SMOKE_SEED)
    homo = [row for row in strict_pairs if row["split"] == "homographic"]
    hetero = [row for row in strict_pairs if row["split"] == "heterographic"]
    smoke_pairs = rng.sample(homo, 10) + rng.sample(hetero, 10)
    smoke_pairs.sort(key=lambda row: (str(row["split"]), str(row["pair_id"])))
    smoke_ids = {str(row["pair_id"]) for row in smoke_pairs}
    smoke_rows = [row for row in strict_rows if str(row["pair_id"]) in smoke_ids]

    write_jsonl(OUTPUT_DIR / "unpie_pairs_smoke20.jsonl", smoke_pairs)
    write_jsonl(OUTPUT_DIR / "unpie_eval_rows_smoke20.jsonl", smoke_rows)

    for lang in REQUIRED_LANGS:
        write_jsonl(
            OUTPUT_DIR / f"unpie_eval_rows_smoke20_{lang}.jsonl",
            [row for row in smoke_rows if row["target_lang"] == lang],
        )

    summary = {
        "protocol": "UNPIE common strict set v1",
        "required_languages": list(REQUIRED_LANGS),
        "pairs": len(strict_pairs),
        "pairs_by_split": dict(pair_split_counts),
        "rows_total": len(strict_rows),
        "rows_by_language": dict(lang_counts),
        "rows_by_image_side": {str(k): v for k, v in side_counts.items()},
        "smoke_seed": SMOKE_SEED,
        "smoke_pairs": len(smoke_pairs),
        "smoke_pairs_by_split": dict(Counter(row["split"] for row in smoke_pairs)),
        "smoke_rows": len(smoke_rows),
    }

    (OUTPUT_DIR / "unpie_common607_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("=" * 90)
    print("UNPIE OFFICIAL EVAL V1 CREATED")
    print("=" * 90)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\nFiles:")
    for path in sorted(OUTPUT_DIR.iterdir()):
        print(f"{path.name}\t{path.stat().st_size}")


if __name__ == "__main__":
    main()
