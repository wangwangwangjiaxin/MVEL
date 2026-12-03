#!/usr/bin/env python3
import argparse
import csv
import json
import gc
from pathlib import Path
from collections import defaultdict, Counter

import torch
from PIL import Image
from tqdm import tqdm

from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
from peft import PeftModel


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_image_lowmem(path, max_side=448):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    m = max(w, h)
    if m > max_side:
        scale = max_side / float(m)
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BICUBIC)
    return img


def build_translate_prompt(src_text, target_language="Chinese"):
    return (
        "Translate the English sentence into the target language.\n"
        "Use the image only when it helps resolve an ambiguity in the source sentence.\n"
        "Do not explain. Output only the translation.\n\n"
        f"English source sentence: {src_text}\n"
        f"Target language: {target_language}\n"
        "Translation:"
    )


def build_user_messages(prompt, image_path=None):
    if image_path:
        return [{
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": prompt},
            ],
        }]
    return [{
        "role": "user",
        "content": [{"type": "text", "text": prompt}],
    }]


def load_model(model_path, adapter_path):
    model_path_lower = str(model_path).lower()

    if "aya-vision-8b" in model_path_lower:
        compute_dtype = torch.float16
        attn_implementation = "sdpa"
    elif "gemma-3-12b-it" in model_path_lower:
        compute_dtype = torch.float32
        attn_implementation = None
    else:
        compute_dtype = torch.bfloat16
        attn_implementation = None

    processor = AutoProcessor.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
    )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
    )

    model_kwargs = {
        "trust_remote_code": True,
        "local_files_only": True,
        "quantization_config": bnb_config,
        "torch_dtype": compute_dtype,
        "device_map": {"": 0},
        "low_cpu_mem_usage": True,
    }

    if attn_implementation is not None:
        model_kwargs["attn_implementation"] = attn_implementation

    base = AutoModelForImageTextToText.from_pretrained(
        model_path,
        **model_kwargs,
    )

    model = PeftModel.from_pretrained(
        base,
        adapter_path,
        is_trainable=False,
    )

    model.eval()
    device = next(model.parameters()).device

    model._mvel_compute_dtype = compute_dtype

    print(
        f"[RUNTIME] dtype={compute_dtype} "
        f"attn={attn_implementation} "
        f"device={device}",
        flush=True,
    )

    return model, processor, device


@torch.inference_mode()
def generate_one(model, processor, prompt, image_path, device, max_side=448, max_new_tokens=96):
    image = load_image_lowmem(image_path, max_side=max_side) if image_path else None

    messages = build_user_messages(prompt, image_path=image_path)
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    if image is not None:
        inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt")
    else:
        inputs = processor(text=[text], padding=True, return_tensors="pt")

    pixel_dtype = getattr(
        model,
        "_mvel_compute_dtype",
        torch.bfloat16,
    )

    inputs = {
        key: (
            value.to(device=device, dtype=pixel_dtype)
            if key == "pixel_values"
            else value.to(device=device)
        )
        if hasattr(value, "to")
        else value
        for key, value in inputs.items()
    }
    input_len = int(inputs["input_ids"].shape[1])

    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        num_beams=1,
        use_cache=True,
    )

    gen_ids = output_ids[0][input_len:]
    pred = processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    del inputs, output_ids, gen_ids
    if image is not None:
        del image

    return pred


def char_ngrams(s, n):
    s = "".join(str(s).strip().split())
    if len(s) < n:
        return Counter()
    return Counter(s[i:i+n] for i in range(len(s)-n+1))


def char_f_score(pred, ref, max_n=6):
    scores = []
    for n in range(1, max_n + 1):
        pg = char_ngrams(pred, n)
        rg = char_ngrams(ref, n)
        if not pg or not rg:
            scores.append(0.0)
            continue
        overlap = sum((pg & rg).values())
        p = overlap / max(sum(pg.values()), 1)
        r = overlap / max(sum(rg.values()), 1)
        if p + r == 0:
            scores.append(0.0)
        else:
            scores.append(2 * p * r / (p + r))
    return sum(scores) / max(len(scores), 1)


def corpus_bleu_chrf(preds, refs):
    try:
        import sacrebleu
        bleu = sacrebleu.corpus_bleu(preds, [refs], tokenize="zh").score
        chrf = sacrebleu.corpus_chrf(preds, [refs], word_order=2).score
        return bleu, chrf
    except Exception as e:
        avg_chrf_like = sum(char_f_score(p, r) for p, r in zip(preds, refs)) / max(len(preds), 1)
        return 0.0, avg_chrf_like * 100.0


def make_vida_freegen_rows(tier2_rows):
    out = []
    for r in tier2_rows:
        pair_id = r["pair_id"]
        prompt = r["prompt"]
        src = r.get("src_text", "")

        out.append({
            "dataset": "VIDA-dev",
            "query_id": f"{pair_id}_img_a_freegen",
            "pair_id": pair_id,
            "image_side": "a",
            "image_path": r["image_a"],
            "prompt": prompt,
            "src_text": src,
            "reference": r["positive_a"],
            "positive_text": r["positive_a"],
            "negative_text": r["negative_a"],
            "positive_candidate_id": "cand_a",
            "negative_candidate_id": "cand_b",
            "gold_candidate_id": "cand_a",
        })

        out.append({
            "dataset": "VIDA-dev",
            "query_id": f"{pair_id}_img_b_freegen",
            "pair_id": pair_id,
            "image_side": "b",
            "image_path": r["image_b"],
            "prompt": prompt,
            "src_text": src,
            "reference": r["positive_b"],
            "positive_text": r["positive_b"],
            "negative_text": r["negative_b"],
            "positive_candidate_id": "cand_b",
            "negative_candidate_id": "cand_a",
            "gold_candidate_id": "cand_b",
        })
    return out


def make_3am_freegen_rows(gen_rows):
    out = []
    for i, r in enumerate(gen_rows):
        src = r.get("source") or r.get("src_text")
        ref = r.get("target") or r.get("target_text")
        img = r.get("image") or r.get("image_path")
        prompt = r.get("prompt") or build_translate_prompt(src, r.get("target_language") or "Chinese")

        out.append({
            "dataset": "3AM-dev",
            "query_id": r.get("uid") or r.get("sample_id") or f"3am_dev_{i}",
            "image_path": img,
            "prompt": prompt,
            "src_text": src,
            "reference": ref,
        })
    return out


def score_vida_predictions(rows):
    preds = [r["prediction"] for r in rows]
    refs = [r["reference"] for r in rows]
    bleu, chrf = corpus_bleu_chrf(preds, refs)

    row_correct = 0
    by_pair = defaultdict(list)

    for r in rows:
        sim_pos = char_f_score(r["prediction"], r["positive_text"])
        sim_neg = char_f_score(r["prediction"], r["negative_text"])
        if sim_pos >= sim_neg:
            pred_candidate = r["positive_candidate_id"]
        else:
            pred_candidate = r["negative_candidate_id"]

        ok = pred_candidate == r["gold_candidate_id"]

        r["pred_candidate_id"] = pred_candidate
        r["ok"] = ok
        r["sim_positive"] = sim_pos
        r["sim_negative"] = sim_neg

        row_correct += int(ok)
        by_pair[r["pair_id"]].append(r)

    esca_count = 0
    switch_count = 0

    for pair_id, xs in by_pair.items():
        if xs and all(x["ok"] for x in xs):
            esca_count += 1
        pred_ids = [x["pred_candidate_id"] for x in xs]
        if len(set(pred_ids)) >= 2:
            switch_count += 1

    return {
        "vida_freegen_rows": len(rows),
        "vida_freegen_pairs": len(by_pair),
        "vida_BLEU": bleu,
        "vida_chrF++": chrf,
        "vida_RowAcc": row_correct / max(len(rows), 1),
        "vida_ESCA": esca_count / max(len(by_pair), 1),
        "vida_Switch": switch_count / max(len(by_pair), 1),
    }, rows


def score_3am_predictions(rows):
    preds = [r["prediction"] for r in rows]
    refs = [r["reference"] for r in rows]
    bleu, chrf = corpus_bleu_chrf(preds, refs)

    return {
        "gen3am_freegen_rows": len(rows),
        "gen3am_BLEU": bleu,
        "gen3am_chrF++": chrf,
    }, rows


def eval_one_checkpoint(args, ckpt_name):
    run_dir = Path(args.run_dir)
    ckpt_path = run_dir / ckpt_name

    if not (ckpt_path / "adapter_model.safetensors").exists():
        raise FileNotFoundError(f"missing adapter: {ckpt_path}/adapter_model.safetensors")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tier2_rows = load_jsonl(args.tier2_dev)
    gen_rows = load_jsonl(args.gen_dev)

    vida_rows = make_vida_freegen_rows(tier2_rows)
    gen3am_rows = make_3am_freegen_rows(gen_rows)

    print("=" * 100)
    print("[EVAL DEV FREEGEN]", run_dir.name, ckpt_name)
    print("[ADAPTER]", ckpt_path)
    print("[VIDA-dev FreeGen rows]", len(vida_rows))
    print("[3AM-dev FreeGen rows]", len(gen3am_rows))

    model, processor, device = load_model(args.model_path, str(ckpt_path))

    vida_pred_rows = []
    for r in tqdm(vida_rows, desc=f"VIDA-dev FreeGen {ckpt_name}"):
        pred = generate_one(
            model=model,
            processor=processor,
            prompt=r["prompt"],
            image_path=r["image_path"],
            device=device,
            max_side=args.max_side,
            max_new_tokens=args.max_new_tokens,
        )
        rr = dict(r)
        rr["prediction"] = pred
        vida_pred_rows.append(rr)

    gen3am_pred_rows = []
    for r in tqdm(gen3am_rows, desc=f"3AM-dev FreeGen {ckpt_name}"):
        pred = generate_one(
            model=model,
            processor=processor,
            prompt=r["prompt"],
            image_path=r["image_path"],
            device=device,
            max_side=args.max_side,
            max_new_tokens=args.max_new_tokens,
        )
        rr = dict(r)
        rr["prediction"] = pred
        gen3am_pred_rows.append(rr)

    vida_summary, vida_scored = score_vida_predictions(vida_pred_rows)
    gen3am_summary, gen3am_scored = score_3am_predictions(gen3am_pred_rows)

    summary = {
        "run_name": run_dir.name,
        "checkpoint": ckpt_name,
        **vida_summary,
        **gen3am_summary,
    }

    prefix = f"{run_dir.name}_{ckpt_name}_dev_freegen_vida3am"

    write_jsonl(out_dir / f"{prefix}_vida_predictions.jsonl", vida_scored)
    write_jsonl(out_dir / f"{prefix}_3am_predictions.jsonl", gen3am_scored)
    write_json(out_dir / f"{prefix}_summary.json", summary)

    with open(out_dir / f"{prefix}_summary.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary.keys()))
        w.writeheader()
        w.writerow(summary)

    print("[SUMMARY]")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("[DONE]", out_dir / f"{prefix}_summary.csv")

    del model, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/path/to/models/Qwen3-VL-4B")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--tier2-dev", default="data/protocol_v1/tier2_eq_dev.jsonl")
    ap.add_argument("--gen-dev", default="data/protocol_v1/3am_dev_lgen.jsonl")
    ap.add_argument("--output-dir", default="outputs/dev_freegen_vida3am_ckpt_eval")
    ap.add_argument("--max-side", type=int, default=448)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    args = ap.parse_args()

    for ckpt in args.checkpoints:
        eval_one_checkpoint(args, ckpt)


if __name__ == "__main__":
    main()
