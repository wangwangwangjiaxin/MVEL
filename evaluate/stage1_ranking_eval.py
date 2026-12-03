#!/usr/bin/env python3
import argparse
import csv
import json
import gc
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn.functional as F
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


def load_image_lowmem(path, max_side=448):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    m = max(w, h)
    if m > max_side:
        scale = max_side / float(m)
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BICUBIC)
    return img


def build_prompt(src_text, target_language="Chinese"):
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


def build_full_messages(prompt, target, image_path=None):
    msgs = build_user_messages(prompt, image_path=image_path)
    msgs.append({
        "role": "assistant",
        "content": [{"type": "text", "text": target}],
    })
    return msgs


def prepare_inputs_and_labels(processor, prompt, target, image_path, device, max_side=448):
    image = load_image_lowmem(image_path, max_side=max_side) if image_path else None

    prompt_messages = build_user_messages(prompt, image_path=image_path)
    full_messages = build_full_messages(prompt, target, image_path=image_path)

    prompt_text = processor.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    full_text = processor.apply_chat_template(
        full_messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    if image is not None:
        prompt_inputs = processor(text=[prompt_text], images=[image], padding=True, return_tensors="pt")
        full_inputs = processor(text=[full_text], images=[image], padding=True, return_tensors="pt")
    else:
        prompt_inputs = processor(text=[prompt_text], padding=True, return_tensors="pt")
        full_inputs = processor(text=[full_text], padding=True, return_tensors="pt")

    labels = full_inputs["input_ids"].clone()
    prompt_len = int(prompt_inputs["input_ids"].shape[1])
    labels[:, :prompt_len] = -100

    if processor.tokenizer.pad_token_id is not None:
        labels[labels == processor.tokenizer.pad_token_id] = -100

    full_inputs["labels"] = labels
    pixel_dtype = (
        torch.float16
        if processor.__class__.__name__ == "AyaVisionProcessor"
        else torch.float32
        if "Gemma" in processor.__class__.__name__
        else torch.bfloat16
    )

    full_inputs = {
        key: (
            value.to(device=device, dtype=pixel_dtype)
            if key == "pixel_values"
            else value.to(device=device)
        )
        if hasattr(value, "to")
        else value
        for key, value in full_inputs.items()
    }

    del prompt_inputs
    if image is not None:
        del image

    return full_inputs


@torch.inference_mode()
def sequence_nll(
    model,
    processor,
    prompt,
    target,
    image_path,
    device,
    max_side=448,
):
    inputs = prepare_inputs_and_labels(
        processor=processor,
        prompt=prompt,
        target=target,
        image_path=image_path,
        device=device,
        max_side=max_side,
    )

    labels = inputs.pop("labels")

    if labels.size(0) != 1:
        raise RuntimeError(
            f"Expected batch size 1, received {labels.size(0)}."
        )

    shifted_labels = labels[:, 1:]
    valid_mask = shifted_labels.ne(-100)
    token_count = int(valid_mask.sum().item())

    if token_count <= 0:
        raise RuntimeError("No valid target tokens.")

    valid_positions = torch.nonzero(
        valid_mask[0],
        as_tuple=False,
    ).flatten()

    expected_positions = torch.arange(
        shifted_labels.size(1) - token_count,
        shifted_labels.size(1),
        device=valid_positions.device,
    )

    if not torch.equal(valid_positions, expected_positions):
        raise RuntimeError(
            "Target labels are not a contiguous suffix."
        )

    keep_count = token_count + 1

    with torch.inference_mode():
        outputs = model(
            **inputs,
            use_cache=False,
            logits_to_keep=keep_count,
        )

        logits = outputs.logits

        if logits.size(1) != keep_count:
            raise RuntimeError(
                f"Unexpected logits length: {logits.size(1)} "
                f"!= {keep_count}"
            )

        active_logits = logits[:, :-1, :].contiguous()
        active_labels = shifted_labels[
            :,
            -token_count:,
        ].contiguous()

        loss = F.cross_entropy(
            active_logits.float().reshape(
                -1,
                active_logits.size(-1),
            ),
            active_labels.reshape(-1),
            reduction="mean",
        )

    if not torch.isfinite(loss).item():
        raise RuntimeError("Non-finite NLL detected.")

    result = float(loss.detach().cpu())

    del inputs
    del labels
    del outputs
    del logits
    del active_logits
    del active_labels

    return result, token_count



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


def eval_tier2(model, processor, rows, device, max_side):
    row_correct = 0
    row_total = 0
    esca_count = 0
    switch_count = 0
    margins = []
    details = []

    for r in tqdm(rows, desc="VIDA tier2 dev"):
        prompt = r["prompt"]

        nll_pos_a, _ = sequence_nll(model, processor, prompt, r["positive_a"], r["image_a"], device, max_side)
        nll_neg_a, _ = sequence_nll(model, processor, prompt, r["negative_a"], r["image_a"], device, max_side)

        nll_pos_b, _ = sequence_nll(model, processor, prompt, r["positive_b"], r["image_b"], device, max_side)
        nll_neg_b, _ = sequence_nll(model, processor, prompt, r["negative_b"], r["image_b"], device, max_side)

        ok_a = nll_pos_a < nll_neg_a
        ok_b = nll_pos_b < nll_neg_b

        pred_a = "cand_a" if ok_a else "cand_b"
        pred_b = "cand_b" if ok_b else "cand_a"

        switch = pred_a != pred_b
        esca = ok_a and ok_b

        margin_a = nll_neg_a - nll_pos_a
        margin_b = nll_neg_b - nll_pos_b

        row_correct += int(ok_a) + int(ok_b)
        row_total += 2
        esca_count += int(esca)
        switch_count += int(switch)
        margins.extend([margin_a, margin_b])

        details.append({
            "pair_id": r.get("pair_id"),
            "pred_a": pred_a,
            "pred_b": pred_b,
            "ok_a": ok_a,
            "ok_b": ok_b,
            "ESCA": esca,
            "Switch": switch,
            "nll_pos_a": nll_pos_a,
            "nll_neg_a": nll_neg_a,
            "nll_pos_b": nll_pos_b,
            "nll_neg_b": nll_neg_b,
            "margin_a": margin_a,
            "margin_b": margin_b,
        })

    return {
        "tier2_pairs": len(rows),
        "tier2_RowAcc": row_correct / max(row_total, 1),
        "tier2_ESCA": esca_count / max(len(rows), 1),
        "tier2_Switch": switch_count / max(len(rows), 1),
        "tier2_Margin": sum(margins) / max(len(margins), 1),
        "tier2_details": details,
    }


def eval_tier3(model, processor, rows, device, max_side):
    row_correct = 0
    margins = []
    by_pair = defaultdict(list)
    details = []

    for r in tqdm(rows, desc="VIDA tier3 dev"):
        prompt = r["prompt"]

        nll_pos, _ = sequence_nll(model, processor, prompt, r["positive_text"], r["image_path"], device, max_side)
        nll_neg, _ = sequence_nll(model, processor, prompt, r["negative_text"], r["image_path"], device, max_side)

        ok = nll_pos < nll_neg
        pred = r.get("positive_candidate_id") if ok else r.get("negative_candidate_id")
        margin = nll_neg - nll_pos

        row_correct += int(ok)
        margins.append(margin)

        by_pair[r["pair_id"]].append({
            "ok": ok,
            "pred": pred,
            "side": r.get("image_side"),
        })

        details.append({
            "sample_id": r.get("sample_id"),
            "pair_id": r.get("pair_id"),
            "image_side": r.get("image_side"),
            "pred": pred,
            "ok": ok,
            "nll_pos": nll_pos,
            "nll_neg": nll_neg,
            "margin": margin,
        })

    esca_count = 0
    switch_count = 0

    for pair_id, xs in by_pair.items():
        if xs and all(x["ok"] for x in xs):
            esca_count += 1
        preds = [x["pred"] for x in xs if x.get("pred")]
        if len(set(preds)) >= 2:
            switch_count += 1

    return {
        "tier3_rows": len(rows),
        "tier3_pairs": len(by_pair),
        "tier3_RowAcc": row_correct / max(len(rows), 1),
        "tier3_ESCA": esca_count / max(len(by_pair), 1),
        "tier3_Switch": switch_count / max(len(by_pair), 1),
        "tier3_Margin": sum(margins) / max(len(margins), 1),
        "tier3_details": details,
    }


def eval_gen_nll(model, processor, rows, device, max_side):
    total_loss = 0.0
    total_tok = 0
    used = 0
    sample_losses = []

    for r in tqdm(rows, desc="3AM full dev NLL"):
        prompt = r.get("prompt") or build_prompt(r.get("source") or r.get("src_text"), r.get("target_language") or "Chinese")
        target = r.get("target_text") or r.get("target")
        image = r.get("image_path") or r.get("image")

        nll, tok = sequence_nll(model, processor, prompt, target, image, device, max_side)
        if tok > 0:
            total_loss += nll * tok
            total_tok += tok
            used += 1
            sample_losses.append(nll)

    return {
        "gen_dev_rows": used,
        "gen_dev_tokens": total_tok,
        "gen_dev_token_NLL": total_loss / max(total_tok, 1),
        "gen_dev_sample_NLL": sum(sample_losses) / max(len(sample_losses), 1),
    }


def eval_one_checkpoint(args, ckpt_name):
    run_dir = Path(args.run_dir)
    ckpt_path = run_dir / ckpt_name

    if not (ckpt_path / "adapter_model.safetensors").exists():
        raise FileNotFoundError(f"missing adapter: {ckpt_path}/adapter_model.safetensors")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tier2_rows = load_jsonl(args.tier2_dev)
    tier3_rows = load_jsonl(args.tier3_dev)
    gen_rows = load_jsonl(args.gen_dev)

    print("=" * 100)
    print("[EVAL]", ckpt_name)
    print("[ADAPTER]", ckpt_path)
    print("[tier2_dev_pairs]", len(tier2_rows))
    print("[tier3_dev_rows]", len(tier3_rows))
    print("[gen_dev_rows]", len(gen_rows))

    model, processor, device = load_model(args.model_path, str(ckpt_path))

    tier2 = eval_tier2(model, processor, tier2_rows, device, args.max_side)
    tier3 = eval_tier3(model, processor, tier3_rows, device, args.max_side)
    gen = eval_gen_nll(model, processor, gen_rows, device, args.max_side)

    rec = {
        "run_name": run_dir.name,
        "checkpoint": ckpt_name,
        **{k: v for k, v in tier2.items() if k != "tier2_details"},
        **{k: v for k, v in tier3.items() if k != "tier3_details"},
        **gen,
    }

    detail_path = out_dir / f"{run_dir.name}_{ckpt_name}_official_details.json"
    write_json(detail_path, {
        "summary": rec,
        "tier2_details": tier2["tier2_details"],
        "tier3_details": tier3["tier3_details"],
    })

    one_json = out_dir / f"{run_dir.name}_{ckpt_name}_official_summary.json"
    write_json(one_json, rec)

    one_csv = out_dir / f"{run_dir.name}_{ckpt_name}_official_summary.csv"
    with open(one_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rec.keys()))
        w.writeheader()
        w.writerow(rec)

    print("[SUMMARY]")
    print(json.dumps(rec, ensure_ascii=False, indent=2))
    print("[DONE]", one_csv)
    print("[DONE]", one_json)
    print("[DONE]", detail_path)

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
    ap.add_argument("--tier3-dev", default="data/protocol_v1/tier3_deanchor_dev.jsonl")
    ap.add_argument("--gen-dev", default="data/protocol_v1/3am_dev_lgen.jsonl")
    ap.add_argument("--output-dir", default="outputs/dev_ckpt_eval")
    ap.add_argument("--max-side", type=int, default=448)
    args = ap.parse_args()

    for ckpt in args.checkpoints:
        eval_one_checkpoint(args, ckpt)


if __name__ == "__main__":
    main()
