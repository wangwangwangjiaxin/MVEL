# -*- coding: utf-8 -*-
"""
Extract real qualitative cases for the MVEL supplementary material.

The script compares the formal Qwen3-VL-8B SFT-only and MVEL runs
under paired-image-swap visual-follow evaluation.

Outputs:
    qualitative_cases_v1/
        candidates.json
        candidates.csv
        index.html
        images/
        README.txt
    qualitative_cases_v1.zip
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]

SFT_DIR = (
    ROOT
    / "outputs/paired_swap_true_langstrict_v3"
    / "qwen3vl8b_sftonly_ckpt700_swap_true_langstrict_v3"
)

MVEL_DIR = (
    ROOT
    / "outputs/paired_swap_true_langstrict_v3"
    / "qwen3vl8b_fullpco_ckpt800_swap_true_langstrict_v3"
)

SFT_RANK = SFT_DIR / "commute_rank_paired_swap_details.json"
SFT_FREEGEN = SFT_DIR / "paired_swap_scored_predictions.jsonl"

MVEL_RANK = MVEL_DIR / "commute_rank_paired_swap_details.json"
MVEL_FREEGEN = MVEL_DIR / "paired_swap_scored_predictions.jsonl"

DEFAULT_OUT = ROOT / "qualitative_cases_v1"


LANGUAGE_NAMES = {
    "de": "German",
    "fr": "French",
    "cs": "Czech",
}


CATEGORY_NAMES = {
    "failure_to_joint": "Neither to Both",
    "failure_to_rank_only": "Neither to Rank-only",
    "retained_joint": "Both to Both",
    "persistent_failure": "Persistent failure",
}


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required file: {path}")
    return path


def load_json(path: Path) -> Any:
    require_file(path)
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    require_file(path)

    rows: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()

            if not line:
                continue

            row = json.loads(line)

            if not isinstance(row, dict):
                raise TypeError(
                    f"Expected JSON object at {path}:{line_no}"
                )

            rows.append(row)

    return rows


def bool_value(value: Any) -> bool:
    if isinstance(value, bool):
        return value

    if isinstance(value, (int, float)):
        return bool(value)

    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes"}:
            return True
        if normalized in {"false", "0", "no", ""}:
            return False

    return False


def load_rank_details(path: Path) -> dict[str, dict[str, Any]]:
    data = load_json(path)

    if not isinstance(data, dict):
        raise TypeError(f"Rank file must be a dictionary: {path}")

    details = data.get("details")

    if not isinstance(details, list):
        raise KeyError(f"Rank file has no list field 'details': {path}")

    output: dict[str, dict[str, Any]] = {}

    for row in details:
        if not isinstance(row, dict):
            continue

        pair_id = str(row.get("pair_id", "")).strip()

        if not pair_id:
            continue

        # Under the true paired-swap protocol, Switch is the
        # visual-follow pair-level success indicator.
        visual_follow_rank = bool_value(row.get("Switch"))

        output[pair_id] = {
            "pair_id": pair_id,
            "lang": str(row.get("lang", "")).strip().lower(),
            "src_text": str(row.get("src_text", "")).strip(),
            "visual_follow_rank": visual_follow_rank,
            "pred_a": row.get("pred_a"),
            "pred_b": row.get("pred_b"),
            "margin_a": row.get("margin_a"),
            "margin_b": row.get("margin_b"),
            "raw": row,
        }

    if len(output) != 456:
        raise RuntimeError(
            f"Expected 456 rank pairs in {path}, found {len(output)}"
        )

    return output


def side_sort_key(row: dict[str, Any]) -> tuple[str, str]:
    query_id = str(row.get("query_id", ""))
    image_side = str(row.get("image_side", ""))

    if "_img_a_" in query_id:
        return ("a", query_id)

    if "_img_b_" in query_id:
        return ("b", query_id)

    return (image_side, query_id)


def load_freegen_pairs(
    path: Path,
) -> dict[str, dict[str, Any]]:
    rows = load_jsonl(path)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in rows:
        pair_id = str(row.get("pair_id", "")).strip()

        if not pair_id:
            continue

        grouped[pair_id].append(row)

    if len(grouped) != 456:
        raise RuntimeError(
            f"Expected 456 FreeGen pairs in {path}, found {len(grouped)}"
        )

    output: dict[str, dict[str, Any]] = {}

    for pair_id, pair_rows in grouped.items():
        pair_rows = sorted(pair_rows, key=side_sort_key)

        if len(pair_rows) != 2:
            raise RuntimeError(
                f"Pair {pair_id} has {len(pair_rows)} FreeGen rows"
            )

        visual_follow = all(
            bool_value(row.get("visual_follow_ok"))
            for row in pair_rows
        )

        output[pair_id] = {
            "pair_id": pair_id,
            "visual_follow_freegen": visual_follow,
            "rows": pair_rows,
        }

    return output


def state_name(rank_ok: bool, freegen_ok: bool) -> str:
    if rank_ok and freegen_ok:
        return "Both"

    if rank_ok and not freegen_ok:
        return "Rank-only"

    if not rank_ok and freegen_ok:
        return "FreeGen-only"

    return "Neither"


def transition_category(
    sft_state: str,
    mvel_state: str,
) -> str | None:
    if sft_state == "Neither" and mvel_state == "Both":
        return "failure_to_joint"

    if sft_state == "Neither" and mvel_state == "Rank-only":
        return "failure_to_rank_only"

    if sft_state == "Both" and mvel_state == "Both":
        return "retained_joint"

    if mvel_state in {"Rank-only", "Neither"}:
        return "persistent_failure"

    return None


def clean_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def readability_score(case: dict[str, Any]) -> float:
    """
    Lower scores are preferred.

    Prefer:
    - short source sentences;
    - compact translations;
    - two nonempty model outputs;
    - MVEL outputs that differ across the two visual contexts.
    """
    source = case["src_text"]
    source_cost = len(source.split())

    text_lengths: list[int] = []
    missing_penalty = 0.0

    mvel_pred_ids: list[str] = []

    for side in case["sides"]:
        for key in (
            "correct_translation",
            "sft_prediction",
            "mvel_prediction",
        ):
            text = clean_text(side.get(key))
            text_lengths.append(len(text))

            if not text:
                missing_penalty += 100.0

        mvel_pred_ids.append(
            str(side.get("mvel_pred_candidate_id", ""))
        )

    output_cost = max(text_lengths or [0]) / 20.0

    # Reward visible image-conditioned switching.
    switch_bonus = (
        -2.0
        if len(set(mvel_pred_ids)) == 2
        and all(mvel_pred_ids)
        else 0.0
    )

    return source_cost + output_cost + missing_penalty + switch_bonus


def safe_filename(text: str) -> str:
    result = []

    for char in text:
        if char.isalnum() or char in {"-", "_"}:
            result.append(char)
        else:
            result.append("_")

    return "".join(result)


def copy_case_images(
    case: dict[str, Any],
    image_dir: Path,
) -> None:
    image_dir.mkdir(parents=True, exist_ok=True)

    for index, side in enumerate(case["sides"], start=1):
        source_value = side.get("image_path")

        if not source_value:
            side["local_image"] = ""
            continue

        source = Path(str(source_value))

        if not source.is_file():
            side["local_image"] = ""
            side["image_error"] = f"Missing server image: {source}"
            continue

        suffix = source.suffix.lower() or ".jpg"
        filename = (
            f"{safe_filename(case['category'])}_"
            f"{safe_filename(case['pair_id'])}_"
            f"side{index}{suffix}"
        )

        destination = image_dir / filename
        shutil.copy2(source, destination)

        side["local_image"] = f"images/{filename}"


def build_cases() -> list[dict[str, Any]]:
    sft_rank = load_rank_details(SFT_RANK)
    mvel_rank = load_rank_details(MVEL_RANK)

    sft_freegen = load_freegen_pairs(SFT_FREEGEN)
    mvel_freegen = load_freegen_pairs(MVEL_FREEGEN)

    common_ids = (
        set(sft_rank)
        & set(mvel_rank)
        & set(sft_freegen)
        & set(mvel_freegen)
    )

    if len(common_ids) != 456:
        raise RuntimeError(
            f"Expected 456 aligned pairs, found {len(common_ids)}"
        )

    cases: list[dict[str, Any]] = []

    for pair_id in sorted(common_ids):
        sr = sft_rank[pair_id]
        mr = mvel_rank[pair_id]
        sf = sft_freegen[pair_id]
        mf = mvel_freegen[pair_id]

        sft_state = state_name(
            sr["visual_follow_rank"],
            sf["visual_follow_freegen"],
        )

        mvel_state = state_name(
            mr["visual_follow_rank"],
            mf["visual_follow_freegen"],
        )

        category = transition_category(sft_state, mvel_state)

        if category is None:
            continue

        sft_rows = sf["rows"]
        mvel_rows = mf["rows"]

        sft_by_query = {
            str(row.get("query_id")): row
            for row in sft_rows
        }

        mvel_by_query = {
            str(row.get("query_id")): row
            for row in mvel_rows
        }

        query_ids = sorted(
            set(sft_by_query) & set(mvel_by_query)
        )

        if len(query_ids) != 2:
            continue

        sides: list[dict[str, Any]] = []

        for query_id in query_ids:
            sft_row = sft_by_query[query_id]
            mvel_row = mvel_by_query[query_id]

            sides.append({
                "query_id": query_id,
                "image_side": mvel_row.get("image_side"),
                "image_path": (
                    mvel_row.get("image_path")
                    or mvel_row.get("swapped_image_path")
                ),
                "correct_translation": (
                    mvel_row.get("correct_translation")
                    or mvel_row.get("reference")
                ),
                "option_a": mvel_row.get("option_a"),
                "option_b": mvel_row.get("option_b"),
                "gold_candidate_id": mvel_row.get(
                    "gold_candidate_id"
                ),
                "sft_prediction": sft_row.get("prediction"),
                "sft_pred_candidate_id": sft_row.get(
                    "pred_candidate_id"
                ),
                "sft_visual_follow_ok": bool_value(
                    sft_row.get("visual_follow_ok")
                ),
                "mvel_prediction": mvel_row.get("prediction"),
                "mvel_pred_candidate_id": mvel_row.get(
                    "pred_candidate_id"
                ),
                "mvel_visual_follow_ok": bool_value(
                    mvel_row.get("visual_follow_ok")
                ),
            })

        case = {
            "category": category,
            "category_name": CATEGORY_NAMES[category],
            "pair_id": pair_id,
            "lang": mr["lang"] or sr["lang"],
            "target_language": LANGUAGE_NAMES.get(
                mr["lang"] or sr["lang"],
                mr["lang"] or sr["lang"],
            ),
            "src_text": mr["src_text"] or sr["src_text"],
            "sft_state": sft_state,
            "mvel_state": mvel_state,
            "sft_rank_visual_follow": sr["visual_follow_rank"],
            "mvel_rank_visual_follow": mr["visual_follow_rank"],
            "sft_rank_pred_a": sr["pred_a"],
            "sft_rank_pred_b": sr["pred_b"],
            "mvel_rank_pred_a": mr["pred_a"],
            "mvel_rank_pred_b": mr["pred_b"],
            "sft_margin_a": sr["margin_a"],
            "sft_margin_b": sr["margin_b"],
            "mvel_margin_a": mr["margin_a"],
            "mvel_margin_b": mr["margin_b"],
            "sides": sides,
        }

        case["readability_score"] = readability_score(case)
        cases.append(case)

    return cases


def select_candidates(
    all_cases: list[dict[str, Any]],
    per_category: int,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for case in all_cases:
        grouped[case["category"]].append(case)

    selected: list[dict[str, Any]] = []

    for category in CATEGORY_NAMES:
        candidates = sorted(
            grouped.get(category, []),
            key=lambda item: (
                item["readability_score"],
                item["pair_id"],
            ),
        )

        # Round-robin by language so de/fr/cs are all represented
        # among the displayed candidates whenever possible.
        by_language: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for case in candidates:
            by_language[case["lang"]].append(case)

        category_selection: list[dict[str, Any]] = []

        while (
            len(category_selection) < per_category
            and any(by_language.values())
        ):
            for lang in ("de", "fr", "cs"):
                if (
                    by_language[lang]
                    and len(category_selection) < per_category
                ):
                    category_selection.append(
                        by_language[lang].pop(0)
                    )

        selected.extend(category_selection)

    return selected


def write_csv(
    path: Path,
    cases: list[dict[str, Any]],
) -> None:
    fields = [
        "category",
        "pair_id",
        "lang",
        "src_text",
        "sft_state",
        "mvel_state",
        "side",
        "correct_translation",
        "sft_prediction",
        "sft_visual_follow_ok",
        "mvel_prediction",
        "mvel_visual_follow_ok",
        "image_path",
    ]

    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()

        for case in cases:
            for side_index, side in enumerate(
                case["sides"],
                start=1,
            ):
                writer.writerow({
                    "category": case["category_name"],
                    "pair_id": case["pair_id"],
                    "lang": case["lang"],
                    "src_text": case["src_text"],
                    "sft_state": case["sft_state"],
                    "mvel_state": case["mvel_state"],
                    "side": side_index,
                    "correct_translation": side.get(
                        "correct_translation"
                    ),
                    "sft_prediction": side.get("sft_prediction"),
                    "sft_visual_follow_ok": side.get(
                        "sft_visual_follow_ok"
                    ),
                    "mvel_prediction": side.get("mvel_prediction"),
                    "mvel_visual_follow_ok": side.get(
                        "mvel_visual_follow_ok"
                    ),
                    "image_path": side.get("image_path"),
                })


def mark(ok: bool) -> str:
    return "✓" if ok else "✗"


def html_text(value: Any) -> str:
    return html.escape(clean_text(value))


def write_html(
    path: Path,
    cases: list[dict[str, Any]],
) -> None:
    sections: list[str] = []

    for category in CATEGORY_NAMES:
        category_cases = [
            case
            for case in cases
            if case["category"] == category
        ]

        cards: list[str] = []

        for case in category_cases:
            side_rows: list[str] = []

            for index, side in enumerate(case["sides"], start=1):
                local_image = str(side.get("local_image", ""))

                image_html = (
                    f'<img src="{html.escape(local_image)}" '
                    f'alt="{html.escape(case["pair_id"])}" />'
                    if local_image
                    else "<div class='missing'>Image missing</div>"
                )

                side_rows.append(
                    f"""
                    <tr>
                      <td class="side">Side {index}</td>
                      <td>{image_html}</td>
                      <td>{html_text(side.get("correct_translation"))}</td>
                      <td class="{'ok' if side.get('sft_visual_follow_ok') else 'bad'}">
                        {mark(bool(side.get('sft_visual_follow_ok')))}
                        {html_text(side.get("sft_prediction"))}
                      </td>
                      <td class="{'ok' if side.get('mvel_visual_follow_ok') else 'bad'}">
                        {mark(bool(side.get('mvel_visual_follow_ok')))}
                        {html_text(side.get("mvel_prediction"))}
                      </td>
                    </tr>
                    """
                )

            cards.append(
                f"""
                <article class="case">
                  <h3>{html_text(case["pair_id"])}
                      · {html_text(case["target_language"])}</h3>
                  <p><strong>Source:</strong>
                     {html_text(case["src_text"])}</p>
                  <p>
                    <strong>State:</strong>
                    SFT {html_text(case["sft_state"])}
                    → MVEL {html_text(case["mvel_state"])}
                    &nbsp; | &nbsp;
                    <strong>Rank:</strong>
                    SFT {mark(case["sft_rank_visual_follow"])}
                    / MVEL {mark(case["mvel_rank_visual_follow"])}
                  </p>
                  <table>
                    <thead>
                      <tr>
                        <th>Input</th>
                        <th>Swapped image</th>
                        <th>Image-supported target</th>
                        <th>SFT-only</th>
                        <th>MVEL</th>
                      </tr>
                    </thead>
                    <tbody>
                      {''.join(side_rows)}
                    </tbody>
                  </table>
                </article>
                """
            )

        sections.append(
            f"""
            <section>
              <h2>{html_text(CATEGORY_NAMES[category])}</h2>
              {''.join(cards)}
            </section>
            """
        )

    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>MVEL qualitative candidates</title>
<style>
body {{
  margin: 24px auto;
  max-width: 1500px;
  padding: 0 20px;
  font-family: Arial, sans-serif;
  color: #222;
}}
h1, h2, h3 {{ margin-bottom: 8px; }}
section {{ margin-top: 36px; }}
.case {{
  border: 1px solid #bbb;
  border-radius: 8px;
  padding: 16px;
  margin: 18px 0;
}}
table {{
  width: 100%;
  border-collapse: collapse;
  table-layout: fixed;
}}
th, td {{
  border: 1px solid #ccc;
  padding: 8px;
  vertical-align: top;
  overflow-wrap: anywhere;
}}
th {{ background: #f3f3f3; }}
img {{
  display: block;
  width: 220px;
  max-height: 180px;
  object-fit: contain;
  margin: 0 auto;
}}
.side {{ width: 55px; }}
.ok {{ background: #edf7ed; }}
.bad {{ background: #fff0f0; }}
.missing {{ color: #a00; font-weight: bold; }}
</style>
</head>
<body>
<h1>MVEL qualitative candidates</h1>
<p>
Formal Qwen3-VL-8B paired-image-swap visual-follow comparison:
SFT checkpoint 700 versus MVEL checkpoint 800.
</p>
{''.join(sections)}
</body>
</html>
"""

    path.write_text(document, encoding="utf-8")


def write_readme(
    path: Path,
    selected: list[dict[str, Any]],
    all_cases: list[dict[str, Any]],
) -> None:
    all_counts = Counter(case["category"] for case in all_cases)
    selected_counts = Counter(case["category"] for case in selected)

    lines = [
        "MVEL qualitative-case extraction",
        "",
        f"SFT rank: {SFT_RANK}",
        f"SFT FreeGen: {SFT_FREEGEN}",
        f"MVEL rank: {MVEL_RANK}",
        f"MVEL FreeGen: {MVEL_FREEGEN}",
        "",
        "Available category counts:",
    ]

    for category, display_name in CATEGORY_NAMES.items():
        lines.append(
            f"- {display_name}: {all_counts.get(category, 0)}"
        )

    lines.extend([
        "",
        "Exported candidate counts:",
    ])

    for category, display_name in CATEGORY_NAMES.items():
        lines.append(
            f"- {display_name}: {selected_counts.get(category, 0)}"
        )

    lines.extend([
        "",
        "Open index.html to inspect the cases.",
        "Final paper selection should contain four real cases:",
        "1. Neither -> Both",
        "2. Neither -> Rank-only",
        "3. Both -> Both",
        "4. Persistent failure",
        "",
        "German, French, and Czech should all be represented.",
    ])

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUT,
    )

    parser.add_argument(
        "--per-category",
        type=int,
        default=9,
        help="Number of readable candidates exported per category.",
    )

    args = parser.parse_args()

    output_dir = args.output_dir.resolve()

    if output_dir.exists():
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    image_dir = output_dir / "images"

    all_cases = build_cases()
    selected = select_candidates(
        all_cases,
        per_category=args.per_category,
    )

    for case in selected:
        copy_case_images(case, image_dir)

    with (output_dir / "candidates.json").open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            selected,
            handle,
            ensure_ascii=False,
            indent=2,
        )

    write_csv(output_dir / "candidates.csv", selected)
    write_html(output_dir / "index.html", selected)
    write_readme(
        output_dir / "README.txt",
        selected,
        all_cases,
    )

    archive_path = shutil.make_archive(
        str(output_dir),
        "zip",
        root_dir=output_dir.parent,
        base_dir=output_dir.name,
    )

    print("=" * 80)
    print("[DONE] Qualitative candidate extraction")
    print(f"[ALL CASES] {len(all_cases)}")
    print(f"[EXPORTED] {len(selected)}")
    print(f"[HTML] {output_dir / 'index.html'}")
    print(f"[JSON] {output_dir / 'candidates.json'}")
    print(f"[ZIP] {archive_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
