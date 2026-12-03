#!/usr/bin/env python3
from __future__ import annotations

import csv
import hashlib
import html
import json
import random
import re
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/human_audit_freegen_esca_v1'
ARCHIVE_DIR = ROOT / 'archives/human_audit_freegen_esca_v1'
SEED = 20260715

LANGS = ['de', 'fr', 'cs']
BACKBONES = ['qwen4b', 'qwen8b', 'internvl8b']
BACKBONE_NAMES = {
    'qwen4b': 'Qwen3-VL-4B',
    'qwen8b': 'Qwen3-VL-8B',
    'internvl8b': 'InternVL3-8B',
}
METHODS = ['sft', 'mvel']
METHOD_NAMES = {'sft': 'SFT-only', 'mvel': 'Full MVEL'}
CONDITIONS = ['normal', 'swap']
CONDITION_NAMES = {
    'normal': 'Matched Image',
    'swap': 'Paired-Image Swap',
}

RUN_DIRS: dict[tuple[str, str, str], Path] = {
    ('normal', 'qwen4b', 'sft'): ROOT / 'outputs/final_test_langstrict_v3/qwen3vl4b_sftonly_ckpt300_langstrict_v3',
    ('normal', 'qwen4b', 'mvel'): ROOT / 'outputs/final_test_langstrict_v3/4b_fullpco_lam050_beta015_ckpt800_langstrict_v3',
    ('normal', 'qwen8b', 'sft'): ROOT / 'outputs/final_test_langstrict_v3/qwen3vl8b_sftonly_ckpt700_langstrict_v3',
    ('normal', 'qwen8b', 'mvel'): ROOT / 'outputs/final_test_langstrict_v3/8b_fullpco_lam050_beta015_ckpt800_langstrict_v3',
    ('normal', 'internvl8b', 'sft'): ROOT / 'outputs/final_test_langstrict_v3/internvl3_8b_sftonly_ckpt100_langstrict_v3',
    ('normal', 'internvl8b', 'mvel'): ROOT / 'outputs/final_test/internvl3_8b_fullpco_lam050_beta015_ckpt800_stage2_langstrict_v3',
    ('swap', 'qwen4b', 'sft'): ROOT / 'outputs/paired_swap_true_langstrict_v3/qwen3vl4b_sftonly_ckpt300_swap_true_langstrict_v3',
    ('swap', 'qwen4b', 'mvel'): ROOT / 'outputs/paired_swap_true_langstrict_v3/qwen3vl4b_fullpco_ckpt800_swap_true_langstrict_v3',
    ('swap', 'qwen8b', 'sft'): ROOT / 'outputs/paired_swap_true_langstrict_v3/qwen3vl8b_sftonly_ckpt700_swap_true_langstrict_v3',
    ('swap', 'qwen8b', 'mvel'): ROOT / 'outputs/paired_swap_true_langstrict_v3/qwen3vl8b_fullpco_ckpt800_swap_true_langstrict_v3',
    ('swap', 'internvl8b', 'sft'): ROOT / 'outputs/paired_swap_true_langstrict_v3/internvl3_8b_sftonly_ckpt100_swap_true_langstrict_v3',
    ('swap', 'internvl8b', 'mvel'): ROOT / 'outputs/paired_swap_true_langstrict_v3/internvl3_8b_fullpco_ckpt800_swap_true_langstrict_v3',
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise TypeError(f'{path}:{line_no} is not a JSON object')
            rows.append(obj)
    return rows


def as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {'true', '1', 'yes'}:
            return True
        if v in {'false', '0', 'no'}:
            return False
    return None


def get_prediction(row: dict[str, Any]) -> str:
    for key in ('prediction', 'pred_text', 'pred', 'target_text', 'hypothesis'):
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    raise KeyError(f'No prediction field; available={sorted(row)}')


def get_slot(row: dict[str, Any]) -> str:
    query_id = str(row.get('query_id', ''))
    match = re.search(r'_img_([ab])(?:_|$)', query_id)
    if match:
        return match.group(1)
    for key in ('original_image_side', 'input_side', 'row_side', 'image_side'):
        value = str(row.get(key, '')).strip().lower()
        if value in {'a', 'b'}:
            return value
    raise KeyError(f'Cannot determine a/b slot for query_id={query_id!r}')


def get_auto_correct(row: dict[str, Any], condition: str) -> bool:
    keys = ('visual_follow_ok', 'ok') if condition == 'swap' else ('ok',)
    for key in keys:
        value = as_bool(row.get(key))
        if value is not None:
            return value
    pred_id = row.get('pred_candidate_id')
    gold_id = row.get('gold_candidate_id')
    if pred_id is not None and gold_id is not None:
        return str(pred_id) == str(gold_id)
    raise KeyError(
        f'No automatic correctness label for condition={condition}; '
        f'available={sorted(row)}'
    )


def get_wrong_translation(row: dict[str, Any]) -> str:
    gold_id = str(row.get('gold_candidate_id', ''))
    options = [
        (str(row.get('option_a_id', '')), str(row.get('option_a', '')).strip()),
        (str(row.get('option_b_id', '')), str(row.get('option_b', '')).strip()),
    ]
    for option_id, text in options:
        if text and option_id and option_id != gold_id:
            return text
    correct = str(row.get('correct_translation') or row.get('reference') or '').strip()
    for _option_id, text in options:
        if text and text != correct:
            return text
    return ''


def candidate_paths(run_dir: Path, condition: str) -> list[Path]:
    preferred: list[Path] = []
    if condition == 'normal':
        preferred.extend([
            run_dir / 'commute_freegen_predictions.jsonl',
            run_dir / 'formal_metrics/commute_freegen_predictions.jsonl',
        ])
        preferred.extend(sorted(run_dir.rglob('commute_freegen_predictions.jsonl')))
    else:
        preferred.extend([
            run_dir / 'paired_swap_scored_predictions.jsonl',
            run_dir / 'commute_freegen_paired_swap_predictions.jsonl',
            run_dir / 'formal_metrics/paired_swap_scored_predictions.jsonl',
        ])
        preferred.extend(sorted(run_dir.rglob('paired_swap_scored_predictions.jsonl')))
        preferred.extend(sorted(run_dir.rglob('commute_freegen_paired_swap_predictions.jsonl')))
    seen: set[Path] = set()
    result: list[Path] = []
    for path in preferred:
        identity = path.resolve() if path.exists() else path
        if identity not in seen:
            seen.add(identity)
            result.append(path)
    return result


def choose_source_file(run_dir: Path, condition: str) -> tuple[Path, list[dict[str, Any]]]:
    if not run_dir.is_dir():
        raise FileNotFoundError(f'Missing run directory: {run_dir}')
    failures: list[str] = []
    for path in candidate_paths(run_dir, condition):
        if not path.is_file():
            continue
        try:
            rows = read_jsonl(path)
            if len(rows) != 912:
                raise ValueError(f'expected 912 rows, found {len(rows)}')
            first = rows[0]
            for required in ('pair_id', 'lang', 'image_path', 'src_text'):
                if required not in first:
                    raise KeyError(f'missing {required}')
            _ = get_prediction(first)
            _ = get_slot(first)
            return path, rows
        except Exception as exc:
            failures.append(f'{path}: {exc}')
    raise RuntimeError(
        f'No usable FreeGen file in {run_dir}.\n' + '\n'.join(failures)
    )


def build_chrf_metric():
    try:
        from sacrebleu.metrics import CHRF  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            'sacrebleu is required to reproduce the existing chrF++ evaluator. '
            'Run this script with the Python environment in which the project dependencies are installed.'
        ) from exc
    return CHRF(char_order=6, word_order=2, beta=2)


CHRF_METRIC = None


def chrf_score(hypothesis: str, reference: str) -> float:
    global CHRF_METRIC
    if CHRF_METRIC is None:
        CHRF_METRIC = build_chrf_metric()
    return float(CHRF_METRIC.sentence_score(hypothesis, [reference]).score)


def normalize_rows(
    rows: list[dict[str, Any]],
    condition: str,
    backbone: str,
    method: str,
    source_file: Path,
) -> dict[tuple[str, str], dict[str, Any]]:
    normalized: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        pair_id = str(row['pair_id'])
        lang = str(row['lang']).strip().lower()
        if lang not in LANGS:
            continue
        slot = get_slot(row)
        key = (pair_id, slot)
        if key in normalized:
            raise ValueError(f'Duplicate row {key} in {source_file}')
        image_path = Path(str(row['image_path']))
        if not image_path.is_file():
            raise FileNotFoundError(f'Missing image: {image_path}')
        correct_translation = str(
            row.get('correct_translation') or row.get('reference') or ''
        ).strip()
        if not correct_translation:
            raise ValueError(f'Missing correct translation for {key} in {source_file}')
        wrong_translation = get_wrong_translation(row)
        if not wrong_translation:
            raise ValueError(f'Missing competing translation for {key} in {source_file}')
        prediction = get_prediction(row)
        score_correct = chrf_score(prediction, correct_translation)
        score_wrong = chrf_score(prediction, wrong_translation)
        normalized[key] = {
            'pair_id': pair_id,
            'slot': slot,
            'query_id': str(row.get('query_id', '')),
            'lang': lang,
            'target_language': str(row.get('target_language', '')),
            'source_sentence': str(row['src_text']).strip(),
            'image_path': str(image_path.resolve()),
            'generated_translation': prediction,
            'correct_translation_private': correct_translation,
            'wrong_translation_private': wrong_translation,
            'gold_candidate_id_private': str(row.get('gold_candidate_id', '')),
            'pred_candidate_id_private': str(row.get('pred_candidate_id', '')),
            'auto_correct_private': score_correct >= score_wrong,
            'auto_score_correct_private': score_correct,
            'auto_score_wrong_private': score_wrong,
            'auto_margin_private': score_correct - score_wrong,
            'auto_tie_private': score_correct == score_wrong,
            'auto_original_sense_ok_private': as_bool(row.get('original_sense_ok')),
            'condition': condition,
            'backbone': backbone,
            'method': method,
            'source_file': str(source_file),
        }
    if len(normalized) != 912:
        raise ValueError(
            f'{source_file} normalized to {len(normalized)} rows; expected 912'
        )
    return normalized


def complete_pairs(data: dict[tuple[str, str], dict[str, Any]], lang: str) -> set[str]:
    sides: dict[str, set[str]] = defaultdict(set)
    for (pair_id, slot), row in data.items():
        if row['lang'] == lang:
            sides[pair_id].add(slot)
    return {pair_id for pair_id, values in sides.items() if values == {'a', 'b'}}


def write_tsv(path: Path, rows: Iterable[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter='\t', extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def copy_annotation_image(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image, ImageOps  # type: ignore
        with Image.open(src) as image:
            image = ImageOps.exif_transpose(image)
            image.thumbnail((1024, 1024))
            if image.mode not in {'RGB', 'L'}:
                image = image.convert('RGB')
            elif image.mode == 'L':
                image = image.convert('RGB')
            image.save(dst, format='JPEG', quality=90, optimize=True)
    except Exception:
        shutil.copy2(src, dst)


def make_html(lang: str, annotator: str, rows: list[dict[str, Any]], out_path: Path) -> None:
    safe_data = json.dumps(
        [
            {
                'audit_id': r['audit_id'],
                'source_sentence': r['source_sentence'],
                'image_file': r['image_file'],
                'generated_translation': r['generated_translation'],
            }
            for r in rows
        ],
        ensure_ascii=False,
    ).replace('</', '<\\/')
    title = f'FreeGen ESCA Human Audit — {lang.upper()} — Annotator {annotator}'
    document = f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
body{{font-family:Arial,sans-serif;margin:0;background:#f3f5f7;color:#17202a}}
header{{position:sticky;top:0;background:#fff;border-bottom:1px solid #ccd3da;padding:14px 20px;z-index:5}}
main{{max-width:1000px;margin:20px auto;padding:0 18px 80px}}
.card{{background:white;border:1px solid #d7dde3;border-radius:12px;padding:20px;box-shadow:0 2px 8px rgba(0,0,0,.05)}}
.label{{font-size:12px;text-transform:uppercase;letter-spacing:.05em;color:#59636e;margin-top:16px}}
.text{{font-size:19px;line-height:1.5;white-space:pre-wrap}}
img{{display:block;max-width:100%;max-height:520px;margin:12px auto;border-radius:8px;border:1px solid #ccd3da}}
.options{{display:flex;gap:12px;flex-wrap:wrap;margin:18px 0}}
.options label{{padding:12px 16px;border:1px solid #aeb7c1;border-radius:8px;cursor:pointer;background:#fafbfc}}
textarea{{width:100%;min-height:72px;box-sizing:border-box}}
.controls{{display:flex;justify-content:space-between;gap:10px;margin-top:18px;flex-wrap:wrap}}
button{{padding:10px 16px;border:1px solid #7b8794;border-radius:8px;background:white;cursor:pointer}}
.primary{{background:#1f4e79;color:white;border-color:#1f4e79}}
.progress{{font-weight:bold}}
.note{{font-size:13px;color:#4d5965;line-height:1.45}}
</style>
</head>
<body>
<header>
<div class="progress" id="progress"></div>
<div class="note">Correct: the translation clearly expresses the meaning supported by the displayed image. Wrong: it expresses the competing meaning. Unclear: omitted, ambiguous, untranslated, or impossible to judge. Only Correct counts as 1.</div>
</header>
<main>
<div class="card">
<div class="label">Audit ID</div><div class="text" id="audit"></div>
<div class="label">English source</div><div class="text" id="source"></div>
<div class="label">Current input image</div><img id="image" alt="Current input image">
<div class="label">Generated {html.escape(lang.upper())} translation</div><div class="text" id="translation"></div>
<div class="label">Sense correctness</div>
<div class="options">
<label><input type="radio" name="label" value="Correct"> Correct</label>
<label><input type="radio" name="label" value="Wrong"> Wrong</label>
<label><input type="radio" name="label" value="Unclear"> Unclear</label>
</div>
<div class="label">Optional comment</div><textarea id="comment"></textarea>
<div class="controls">
<button id="prev">Previous</button>
<button id="next" class="primary">Save and next</button>
<button id="export">Export TSV</button>
</div>
</div>
</main>
<script>
const DATA = {safe_data};
const STORAGE = 'mvel_freegen_esca_{lang}_{annotator}_v1';
let state = JSON.parse(localStorage.getItem(STORAGE) || '{{}}');
let index = 0;
function saveCurrent(){{
  const row = DATA[index];
  const checked = document.querySelector('input[name="label"]:checked');
  state[row.audit_id] = {{label: checked ? checked.value : '', comment: document.getElementById('comment').value}};
  localStorage.setItem(STORAGE, JSON.stringify(state));
}}
function render(){{
  const row = DATA[index];
  document.getElementById('progress').textContent = `Item ${{index+1}} / ${{DATA.length}} — completed ${{Object.values(state).filter(x=>x.label).length}}`;
  document.getElementById('audit').textContent = row.audit_id;
  document.getElementById('source').textContent = row.source_sentence;
  document.getElementById('image').src = row.image_file;
  document.getElementById('translation').textContent = row.generated_translation;
  document.querySelectorAll('input[name="label"]').forEach(x=>x.checked=false);
  const saved = state[row.audit_id] || {{}};
  if(saved.label){{ const radio=document.querySelector(`input[name="label"][value="${{saved.label}}"]`); if(radio) radio.checked=true; }}
  document.getElementById('comment').value = saved.comment || '';
  window.scrollTo(0,0);
}}
document.getElementById('prev').onclick=()=>{{saveCurrent(); index=Math.max(0,index-1); render();}};
document.getElementById('next').onclick=()=>{{saveCurrent(); if(index<DATA.length-1) index++; render();}};
document.getElementById('export').onclick=()=>{{
  saveCurrent();
  const lines=['audit_id\\tsense_label\\tcomment'];
  for(const row of DATA){{
    const s=state[row.audit_id]||{{}};
    const clean=(s.comment||'').replace(/\\t/g,' ').replace(/\\r?\\n/g,' ');
    lines.push(`${{row.audit_id}}\\t${{s.label||''}}\\t${{clean}}`);
  }}
  const blob=new Blob([lines.join('\\n')+'\\n'],{{type:'text/tab-separated-values;charset=utf-8'}});
  const a=document.createElement('a'); a.href=URL.createObjectURL(blob); a.download='{lang}_annotator_{annotator}_results.tsv'; a.click(); URL.revokeObjectURL(a.href);
}};
render();
</script>
</body>
</html>'''
    out_path.write_text(document, encoding='utf-8')


def zip_tree(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    with zipfile.ZipFile(dst, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(src.rglob('*')):
            if path.is_file():
                zf.write(path, path.relative_to(src.parent))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)

    loaded: dict[tuple[str, str, str], dict[tuple[str, str], dict[str, Any]]] = {}
    source_manifest = []
    print('[1/7] Loading 12 existing FreeGen result sources')
    for spec in sorted(RUN_DIRS):
        condition, backbone, method = spec
        run_dir = RUN_DIRS[spec]
        source_file, rows = choose_source_file(run_dir, condition)
        loaded[spec] = normalize_rows(rows, condition, backbone, method, source_file)
        source_manifest.append({
            'condition': condition,
            'backbone': BACKBONE_NAMES[backbone],
            'method': METHOD_NAMES[method],
            'run_dir': str(run_dir),
            'source_file': str(source_file),
            'n_rows': len(rows),
        })
        print(f'  [OK] {condition:6s} {backbone:11s} {method:4s} -> {source_file}')

    print('[2/7] Building balanced random selection')
    selection = []
    rng = random.Random(SEED)
    for lang in LANGS:
        eligible: set[str] | None = None
        for spec, data in loaded.items():
            pairs = complete_pairs(data, lang)
            eligible = pairs if eligible is None else eligible & pairs
        assert eligible is not None
        if len(eligible) < 30:
            raise RuntimeError(f'Only {len(eligible)} fully aligned pairs for {lang}')
        chosen = rng.sample(sorted(eligible), 30)
        offset = 0
        for backbone in BACKBONES:
            backbone_pairs = chosen[offset:offset + 10]
            offset += 10
            for condition, pair_ids in (
                ('normal', backbone_pairs[:5]),
                ('swap', backbone_pairs[5:]),
            ):
                for pair_id in pair_ids:
                    selection.append({
                        'lang': lang,
                        'backbone': backbone,
                        'condition': condition,
                        'pair_id': pair_id,
                    })

    records = []
    print('[3/7] Extracting 360 anonymous translation outputs')
    for cell in selection:
        lang = cell['lang']
        backbone = cell['backbone']
        condition = cell['condition']
        pair_id = cell['pair_id']
        for slot in ('a', 'b'):
            sft = loaded[(condition, backbone, 'sft')][(pair_id, slot)]
            mvel = loaded[(condition, backbone, 'mvel')][(pair_id, slot)]
            for field in (
                'lang', 'source_sentence', 'image_path',
                'correct_translation_private', 'gold_candidate_id_private',
            ):
                if sft[field] != mvel[field]:
                    raise ValueError(
                        f'SFT/MVEL mismatch for {lang}/{backbone}/{condition}/{pair_id}/{slot}: '
                        f'{field}: {sft[field]!r} != {mvel[field]!r}'
                    )
            for method, row in (('sft', sft), ('mvel', mvel)):
                records.append({
                    **row,
                    'lang': lang,
                    'backbone': backbone,
                    'method': method,
                    'condition': condition,
                })

    if len(records) != 360:
        raise RuntimeError(f'Expected 360 outputs, found {len(records)}')

    id_rng = random.Random(SEED + 1)
    id_rng.shuffle(records)
    for index, record in enumerate(records, start=1):
        record['audit_id'] = f'AUDIT_{index:04d}'
        record['image_file'] = f'images/{record["audit_id"]}.jpg'

    private_dir = OUT / 'PRIVATE_DO_NOT_SHARE'
    private_dir.mkdir()
    public_fields = [
        'audit_id', 'source_sentence', 'image_file',
        'generated_translation', 'sense_label', 'comment',
    ]
    private_fields = [
        'audit_id', 'pair_id', 'slot', 'query_id', 'lang', 'target_language',
        'backbone', 'method', 'condition', 'source_sentence', 'image_path',
        'generated_translation', 'correct_translation_private',
        'wrong_translation_private', 'gold_candidate_id_private',
        'pred_candidate_id_private', 'auto_correct_private',
        'auto_score_correct_private', 'auto_score_wrong_private',
        'auto_margin_private', 'auto_tie_private',
        'auto_original_sense_ok_private', 'source_file',
    ]
    write_tsv(private_dir / 'audit_mapping_private.tsv', records, private_fields)
    write_tsv(private_dir / 'selection_manifest_private.tsv', selection,
              ['lang', 'backbone', 'condition', 'pair_id'])
    write_tsv(private_dir / 'source_manifest_private.tsv', source_manifest,
              ['condition', 'backbone', 'method', 'run_dir', 'source_file', 'n_rows'])

    print('[4/7] Creating three public language packages')
    for lang in LANGS:
        package = OUT / f'PUBLIC_{lang.upper()}_SHARE_WITH_ANNOTATORS'
        images_dir = package / 'images'
        images_dir.mkdir(parents=True)
        lang_rows = [r for r in records if r['lang'] == lang]
        if len(lang_rows) != 120:
            raise RuntimeError(f'{lang} has {len(lang_rows)} rows; expected 120')
        for row in lang_rows:
            copy_annotation_image(Path(row['image_path']), package / row['image_file'])

        for annotator, order_seed in (('A', SEED + 10 + LANGS.index(lang)),
                                      ('B', SEED + 20 + LANGS.index(lang))):
            ordered = list(lang_rows)
            random.Random(order_seed).shuffle(ordered)
            template_rows = [
                {
                    'audit_id': r['audit_id'],
                    'source_sentence': r['source_sentence'],
                    'image_file': r['image_file'],
                    'generated_translation': r['generated_translation'],
                    'sense_label': '',
                    'comment': '',
                }
                for r in ordered
            ]
            write_tsv(package / f'annotation_{annotator}.tsv', template_rows, public_fields)
            make_html(lang, annotator, ordered, package / f'annotation_{annotator}.html')

        readme = f'''FreeGen ESCA Human Audit — {lang.upper()}

This package contains 120 anonymized translations.
Open annotation_A.html or annotation_B.html in a browser. The two files contain the same items in different orders and are intended for independent annotators.

For each item, judge only whether the generated translation expresses the meaning supported by the displayed image:
- Correct: clearly expresses the image-supported meaning; synonyms and valid paraphrases count as correct.
- Wrong: clearly expresses the competing meaning or conflicts with the image-supported meaning.
- Unclear: the ambiguous content is omitted, remains ambiguous, is untranslated, is severely corrupted, or cannot be judged reliably.

Only Correct counts as 1 when human FreeGen ESCA is reconstructed. Do not try to identify the model, training method, or visual condition. No target-language reference translation is provided intentionally.

Use Export TSV after completing all items. Keep the exported audit_id unchanged.
'''
        (package / 'README.txt').write_text(readme, encoding='utf-8')

    counts = {
        'n_outputs': len(records),
        'n_pair_condition_cells': len(selection),
        'seed': SEED,
        'by_language': Counter(r['lang'] for r in records),
        'by_backbone': Counter(r['backbone'] for r in records),
        'by_method': Counter(r['method'] for r in records),
        'by_condition': Counter(r['condition'] for r in records),
        'auto_correct_rate_over_sample': sum(bool(r['auto_correct_private']) for r in records) / len(records),
        'auto_exact_ties_over_sample': sum(bool(r['auto_tie_private']) for r in records),
    }
    (private_dir / 'audit_summary_private.json').write_text(
        json.dumps(counts, ensure_ascii=False, indent=2, default=dict), encoding='utf-8'
    )

    print('[5/7] Verifying balance and anonymity')
    assert Counter(r['lang'] for r in records) == Counter({'de': 120, 'fr': 120, 'cs': 120})
    assert Counter(r['backbone'] for r in records) == Counter({'qwen4b': 120, 'qwen8b': 120, 'internvl8b': 120})
    assert Counter(r['method'] for r in records) == Counter({'sft': 180, 'mvel': 180})
    assert Counter(r['condition'] for r in records) == Counter({'normal': 180, 'swap': 180})
    for lang in LANGS:
        for backbone in BACKBONES:
            for condition in CONDITIONS:
                n = sum(
                    1 for r in records
                    if r['lang'] == lang and r['backbone'] == backbone and r['condition'] == condition
                )
                if n != 20:
                    raise AssertionError(f'Bad stratum {lang}/{backbone}/{condition}: {n}')
    for lang in LANGS:
        package = OUT / f'PUBLIC_{lang.upper()}_SHARE_WITH_ANNOTATORS'
        for tsv in (package / 'annotation_A.tsv', package / 'annotation_B.tsv'):
            with tsv.open('r', encoding='utf-8') as f:
                header = f.readline().rstrip('\n').split('\t')
            if header != public_fields:
                raise AssertionError(f'Unexpected public header in {tsv}: {header}')

    print('[6/7] Compressing public and private packages')
    public_zip_paths = []
    for lang in LANGS:
        package = OUT / f'PUBLIC_{lang.upper()}_SHARE_WITH_ANNOTATORS'
        zip_path = ARCHIVE_DIR / f'human_audit_freegen_esca_v1_{lang}_PUBLIC.zip'
        zip_tree(package, zip_path)
        public_zip_paths.append(zip_path)
    all_public = ARCHIVE_DIR / 'human_audit_freegen_esca_v1_ALL_PUBLIC.zip'
    with zipfile.ZipFile(all_public, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for lang in LANGS:
            package = OUT / f'PUBLIC_{lang.upper()}_SHARE_WITH_ANNOTATORS'
            for path in sorted(package.rglob('*')):
                if path.is_file():
                    zf.write(path, path.relative_to(OUT))
    private_zip = ARCHIVE_DIR / 'human_audit_freegen_esca_v1_PRIVATE_DO_NOT_SHARE.zip'
    zip_tree(private_dir, private_zip)

    checksums = []
    for path in [*public_zip_paths, all_public, private_zip]:
        checksums.append(f'{sha256(path)}  {path.name}')
    (ARCHIVE_DIR / 'SHA256SUMS.txt').write_text('\n'.join(checksums) + '\n', encoding='utf-8')

    print('[7/7] Complete')
    print(json.dumps(counts, ensure_ascii=False, indent=2, default=dict))
    for path in [*public_zip_paths, all_public, private_zip, ARCHIVE_DIR / 'SHA256SUMS.txt']:
        print(f'[OUTPUT] {path} ({path.stat().st_size / 1024 / 1024:.1f} MiB)')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'[FATAL] {type(exc).__name__}: {exc}', file=sys.stderr)
        raise
