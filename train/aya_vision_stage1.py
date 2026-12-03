#!/usr/bin/env python3
import os
import json
import time
import gc
import argparse
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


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
        nw = max(1, int(w * scale))
        nh = max(1, int(h * scale))
        img = img.resize((nw, nh), Image.BICUBIC)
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


def get_gen_fields(row):
    prompt = row.get("prompt")
    if not prompt:
        src = row.get("src_text") or row.get("source")
        target_language = row.get("target_language") or "Chinese"
        prompt = build_translate_prompt(src, target_language)

    target = row.get("target_text") or row.get("target")
    image_path = row.get("image_path") or row.get("image")

    if not target:
        raise ValueError(f"missing generation target fields: keys={sorted(row.keys())}")
    if not image_path:
        raise ValueError(f"missing generation image fields: keys={sorted(row.keys())}")

    return prompt, target, image_path


def build_user_messages(prompt, image_path=None):
    if image_path:
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
    else:
        return [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                ],
            }
        ]


def build_full_messages(prompt, target, image_path=None):
    msgs = build_user_messages(prompt, image_path=image_path)
    msgs.append({
        "role": "assistant",
        "content": [
            {"type": "text", "text": target}
        ],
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
        prompt_inputs = processor(
            text=[prompt_text],
            images=[image],
            padding=True,
            return_tensors="pt",
        )
        full_inputs = processor(
            text=[full_text],
            images=[image],
            padding=True,
            return_tensors="pt",
        )
    else:
        prompt_inputs = processor(
            text=[prompt_text],
            padding=True,
            return_tensors="pt",
        )
        full_inputs = processor(
            text=[full_text],
            padding=True,
            return_tensors="pt",
        )

    labels = full_inputs["input_ids"].clone()
    prompt_len = int(prompt_inputs["input_ids"].shape[1])
    labels[:, :prompt_len] = -100

    if processor.tokenizer.pad_token_id is not None:
        labels[labels == processor.tokenizer.pad_token_id] = -100

    full_inputs["labels"] = labels

    if "pixel_values" in full_inputs:
        full_inputs["pixel_values"] = full_inputs["pixel_values"].to(
            device=device,
            dtype=torch.float16,
        )

    full_inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in full_inputs.items()}

    del prompt_inputs
    if image is not None:
        del image
    gc.collect()

    return full_inputs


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
            "This memory-safe target-logit implementation expects "
            f"batch size 1, received {labels.size(0)}."
        )

    # labels[:, 1:] aligns with logits[:, :-1] in causal LM training.
    shifted_labels = labels[:, 1:]
    valid_mask = shifted_labels.ne(-100)
    token_count = int(valid_mask.sum().item())

    if token_count <= 0:
        raise RuntimeError(
            "No valid assistant target tokens were found."
        )

    # The assistant target must occupy one contiguous suffix.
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
            "Assistant labels are not a contiguous suffix. "
            f"valid_positions={valid_positions.tolist()[:20]}"
        )

    # To predict T target tokens, retain the final T+1 hidden positions:
    # the first T retained logits predict the final T target labels.
    keep_count = token_count + 1

    outputs = model(
        **inputs,
        use_cache=False,
        logits_to_keep=keep_count,
    )

    kept_logits = outputs.logits

    if kept_logits.size(1) != keep_count:
        raise RuntimeError(
            "Unexpected kept-logit sequence length: "
            f"received={kept_logits.size(1)} "
            f"expected={keep_count}"
        )

    active_logits = kept_logits[:, :-1, :].contiguous()
    active_labels = shifted_labels[:, -token_count:].contiguous()

    if active_logits.size(1) != token_count:
        raise RuntimeError(
            "Target-logit alignment failure: "
            f"logit_tokens={active_logits.size(1)} "
            f"label_tokens={token_count}"
        )

    loss = F.cross_entropy(
        active_logits.float().view(
            -1,
            active_logits.size(-1),
        ),
        active_labels.view(-1),
        reduction="mean",
    )

    if not torch.isfinite(loss).item():
        raise RuntimeError(
            f"Non-finite target NLL detected: {loss.item()}"
        )

    return loss, token_count



def eq_pair_loss(model, processor, pair, device, max_side, margin):
    prompt = pair["prompt"]

    nll_pos_a, _ = sequence_nll(
        model, processor, prompt, pair["positive_a"], pair["image_a"], device, max_side=max_side
    )
    nll_neg_a, _ = sequence_nll(
        model, processor, prompt, pair["negative_a"], pair["image_a"], device, max_side=max_side
    )

    nll_pos_b, _ = sequence_nll(
        model, processor, prompt, pair["positive_b"], pair["image_b"], device, max_side=max_side
    )
    nll_neg_b, _ = sequence_nll(
        model, processor, prompt, pair["negative_b"], pair["image_b"], device, max_side=max_side
    )

    loss_a = F.relu(margin + nll_pos_a - nll_neg_a)
    loss_b = F.relu(margin + nll_pos_b - nll_neg_b)
    loss_eq = 0.5 * (loss_a + loss_b)

    return loss_eq, {
        "eq_pair_id": pair.get("pair_id"),
        "nll_pos_a": float(nll_pos_a.detach().cpu()),
        "nll_neg_a": float(nll_neg_a.detach().cpu()),
        "nll_pos_b": float(nll_pos_b.detach().cpu()),
        "nll_neg_b": float(nll_neg_b.detach().cpu()),
    }


def deanchor_row_loss(model, processor, row, device, max_side, margin):
    prompt = row["prompt"]
    image_path = row["image_path"]
    pos_text = row["positive_text"]
    neg_text = row["negative_text"]

    nll_pos, _ = sequence_nll(
        model, processor, prompt, pos_text, image_path, device, max_side=max_side
    )
    nll_neg, _ = sequence_nll(
        model, processor, prompt, neg_text, image_path, device, max_side=max_side
    )

    loss_de = F.relu(margin + nll_pos - nll_neg)

    return loss_de, {
        "deanchor_sample_id": row.get("sample_id"),
        "deanchor_pair_id": row.get("pair_id"),
        "image_side": row.get("image_side"),
        "nll_pos": float(nll_pos.detach().cpu()),
        "nll_neg": float(nll_neg.detach().cpu()),
    }


def load_model_and_processor(args):
    print(f"[INFO] loading processor: {args.model_path}")
    processor = AutoProcessor.from_pretrained(
        args.model_path,
        trust_remote_code=True,
    )

    print("[INFO] loading model in 4-bit")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        quantization_config=bnb_config,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        device_map="auto",
    )

    model.config.use_cache = False
    # Disable PEFT's implicit/reentrant checkpointing setup.
    # We enable non-reentrant checkpointing explicitly after LoRA injection.
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=False,
    )

    allowed_suffixes = {
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    }

    language_lora_targets = [
        name
        for name, module in model.named_modules()
        if name.startswith("model.language_model.layers.")
        and name.rsplit(".", 1)[-1] in allowed_suffixes
        and "Linear4bit" in module.__class__.__name__
    ]

    expected_layers = int(model.config.text_config.num_hidden_layers)
    expected_target_count = expected_layers * len(allowed_suffixes)

    if len(language_lora_targets) != expected_target_count:
        raise RuntimeError(
            "Unexpected language LoRA target count: "
            f"found={len(language_lora_targets)} "
            f"expected={expected_target_count}"
        )

    forbidden_targets = [
        name
        for name in language_lora_targets
        if "vision" in name.lower()
        or "visual" in name.lower()
        or "projector" in name.lower()
    ]

    if forbidden_targets:
        raise RuntimeError(
            f"Visual modules entered LoRA targets: {forbidden_targets[:10]}"
        )

    print(
        f"[INFO] language_lora_targets={len(language_lora_targets)} "
        f"expected={expected_target_count}"
    )
    print(
        "[INFO] first_language_lora_targets=",
        language_lora_targets[:10],
    )

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=language_lora_targets,
    )

    model = get_peft_model(model, lora_config)

    # QLoRA + gradient checkpointing:
    # input embeddings must require gradients so checkpointed transformer
    # blocks can propagate gradients into the trainable LoRA parameters.
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    elif hasattr(model.base_model, "enable_input_require_grads"):
        model.base_model.enable_input_require_grads()
    else:
        raise RuntimeError(
            "Neither PEFT model nor base model supports "
            "enable_input_require_grads()."
        )

    try:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        print(
            "[INFO] gradient_checkpointing=enabled,"
            "use_reentrant=False"
        )
    except TypeError:
        model.gradient_checkpointing_enable()
        print(
            "[WARN] gradient checkpointing enabled with "
            "the library default"
        )

    model.config.use_cache = False
    model.print_trainable_parameters()
    model.train()

    try:
        device = next(model.parameters()).device
    except Exception:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[INFO] first_device={device}")
    return model, processor, device


def zero_like_loss(device):
    return torch.zeros((), device=device, dtype=torch.float32)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--model-path", default="/path/to/models/Aya-Vision-8B")

    ap.add_argument("--gen-train", default="data/protocol_v1/3am_train_lgen.jsonl")
    ap.add_argument("--eq-train", default="data/protocol_v1/tier2_eq_train.jsonl")
    ap.add_argument("--deanchor-train", default="data/protocol_v1/tier3_deanchor_train.jsonl")

    ap.add_argument("--gen-dev", default="data/protocol_v1/3am_dev_lgen.jsonl")
    ap.add_argument("--eq-dev", default="data/protocol_v1/tier2_eq_dev.jsonl")
    ap.add_argument("--deanchor-dev", default="data/protocol_v1/tier3_deanchor_dev.jsonl")

    ap.add_argument("--output-dir", default="runs/stage1_debug")

    ap.add_argument("--max-side", type=int, default=448)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--save-steps", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)

    ap.add_argument("--lambda-gen", type=float, default=1.0)
    ap.add_argument("--lambda-eq", type=float, default=0.05)
    ap.add_argument("--lambda-deanchor", type=float, default=0.2)
    ap.add_argument("--margin", type=float, default=0.2)

    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument("--lora-dropout", type=float, default=0.05)

    ap.add_argument("--debug-limit-gen", type=int, default=0)
    ap.add_argument("--debug-limit-eq", type=int, default=0)
    ap.add_argument("--debug-limit-deanchor", type=int, default=0)

    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "train_args.json", vars(args))

    gen_rows = load_jsonl(args.gen_train)
    eq_rows = load_jsonl(args.eq_train)
    de_rows = load_jsonl(args.deanchor_train)

    if args.debug_limit_gen > 0:
        gen_rows = gen_rows[:args.debug_limit_gen]
    if args.debug_limit_eq > 0:
        eq_rows = eq_rows[:args.debug_limit_eq]
    if args.debug_limit_deanchor > 0:
        de_rows = de_rows[:args.debug_limit_deanchor]

    print(f"[INFO] gen_rows={len(gen_rows)} eq_rows={len(eq_rows)} deanchor_rows={len(de_rows)}")
    assert gen_rows, "empty gen rows"
    if args.lambda_eq > 0:
        assert eq_rows, "empty eq rows while lambda_eq > 0"
    if args.lambda_deanchor > 0:
        assert de_rows, "empty deanchor rows while lambda_deanchor > 0"

    model, processor, device = load_model_and_processor(args)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    global_step = 0
    micro_step = 0
    t0 = time.time()

    train_log_path = out_dir / "train_log.jsonl"

    for epoch in range(args.epochs):
        random.shuffle(gen_rows)
        random.shuffle(eq_rows)
        random.shuffle(de_rows)

        active_lengths = [len(gen_rows)]
        if args.lambda_eq > 0:
            active_lengths.append(len(eq_rows))
        if args.lambda_deanchor > 0:
            active_lengths.append(len(de_rows))

        max_iters = max(active_lengths)

        pbar = tqdm(range(max_iters), desc=f"MVEL Stage-I train epoch {epoch}")
        for i in pbar:
            if args.max_steps > 0 and global_step >= args.max_steps:
                break

            gen_row = gen_rows[i % len(gen_rows)]
            eq_row = eq_rows[i % len(eq_rows)] if eq_rows else None
            de_row = de_rows[i % len(de_rows)] if de_rows else None

            try:
                gen_prompt, gen_target, gen_image = get_gen_fields(gen_row)

                loss_gen, tok_count = sequence_nll(
                    model=model,
                    processor=processor,
                    prompt=gen_prompt,
                    target=gen_target,
                    image_path=gen_image,
                    device=device,
                    max_side=args.max_side,
                )

                if args.lambda_eq > 0:
                    loss_eq, eq_info = eq_pair_loss(
                        model=model,
                        processor=processor,
                        pair=eq_row,
                        device=device,
                        max_side=args.max_side,
                        margin=args.margin,
                    )
                else:
                    loss_eq = zero_like_loss(device)
                    eq_info = {}

                if args.lambda_deanchor > 0:
                    loss_de, de_info = deanchor_row_loss(
                        model=model,
                        processor=processor,
                        row=de_row,
                        device=device,
                        max_side=args.max_side,
                        margin=args.margin,
                    )
                else:
                    loss_de = zero_like_loss(device)
                    de_info = {}

                loss = (
                    args.lambda_gen * loss_gen
                    + args.lambda_eq * loss_eq
                    + args.lambda_deanchor * loss_de
                )

                loss = loss / args.grad_accum
                loss.backward()

                # Fail fast on the first optimization cycle if the LoRA
                # parameters received no usable gradient.
                if global_step == 0:
                    trainable_gradients = [
                        parameter.grad
                        for parameter in model.parameters()
                        if parameter.requires_grad
                        and parameter.grad is not None
                    ]

                    if not trainable_gradients:
                        raise RuntimeError(
                            "No trainable LoRA parameter received a gradient."
                        )

                    all_finite = all(
                        torch.isfinite(gradient).all().item()
                        for gradient in trainable_gradients
                    )

                    if not all_finite:
                        raise RuntimeError(
                            "Non-finite gradient detected in trainable "
                            "LoRA parameters."
                        )

                    nonzero_gradient_tensors = sum(
                        int(torch.count_nonzero(gradient).item() > 0)
                        for gradient in trainable_gradients
                    )

                    if nonzero_gradient_tensors <= 0:
                        raise RuntimeError(
                            "All trainable LoRA gradients are zero."
                        )

                    print(
                        "[GRADIENT CHECK PASS] "
                        f"gradient_tensors={len(trainable_gradients)} "
                        f"nonzero_gradient_tensors="
                        f"{nonzero_gradient_tensors}",
                        flush=True,
                    )

                micro_step += 1

                if micro_step % args.grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        args.max_grad_norm
                    )
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                    global_step += 1

                    rec = {
                        "step": global_step,
                        "epoch": epoch,
                        "loss": float((loss * args.grad_accum).detach().cpu()),
                        "loss_gen": float(loss_gen.detach().cpu()),
                        "loss_eq": float(loss_eq.detach().cpu()),
                        "loss_deanchor": float(loss_de.detach().cpu()),
                        "target_tokens": tok_count,
                        "gen_id": gen_row.get("uid") or gen_row.get("sample_id"),
                        "eq_pair_id": eq_row.get("pair_id") if eq_row else None,
                        "deanchor_sample_id": de_row.get("sample_id") if de_row else None,
                        "eq_info": eq_info,
                        "de_info": de_info,
                        "elapsed_min": (time.time() - t0) / 60.0,
                    }

                    with open(train_log_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

                    if global_step % args.log_every == 0:
                        print(json.dumps(rec, ensure_ascii=False))

                    if global_step % args.save_steps == 0:
                        save_dir = out_dir / f"checkpoint-{global_step}"
                        save_dir.mkdir(parents=True, exist_ok=True)
                        model.save_pretrained(save_dir)
                        processor.save_pretrained(save_dir)
                        print(f"[SAVE] {save_dir}")

                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(
                        f"[FATAL OOM] step={global_step} "
                        f"micro={micro_step}: {e}",
                        flush=True,
                    )
                    optimizer.zero_grad(set_to_none=True)
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    raise RuntimeError(
                        "Fatal CUDA OOM: aborting run instead of "
                        "skipping a training sample."
                    ) from e
                raise

        if args.max_steps > 0 and global_step >= args.max_steps:
            break

    final_dir = out_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(final_dir)
    processor.save_pretrained(final_dir)

    summary = {
        "global_step": global_step,
        "output_dir": str(out_dir),
        "final_dir": str(final_dir),
        "train_log": str(train_log_path),
        "elapsed_min": (time.time() - t0) / 60.0,
        "protocol": "mvel_clean_zhtrain_commute_test_v1",
    }
    write_json(out_dir / "train_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
