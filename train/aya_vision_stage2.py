#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
MVEL Stage-2 training.

All modes start from the same L_gen SFT adapter checkpoint.

Loss:
    L_total = lambda_gen * L_gen
            + lambda_pair * L_pair_VCR
            + lambda_side * L_side

side_mode:
    generic_fixed : generic image-side VCR with fixed margin
    conflict_fixed: true prior-conflict rows with fixed margin
    pco_adaptive  : true prior-conflict rows with prior-strength-aware margin
    none          : no side auxiliary term

This script intentionally does not read CoMMuTE.
"""

import argparse
import gc
import hashlib
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
)
from peft import PeftModel, prepare_model_for_kbit_training


ROOT = Path(__file__).resolve().parents[1]


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_image_lowmem(path, max_side=448):
    image = Image.open(path).convert("RGB")
    width, height = image.size
    maximum = max(width, height)

    if maximum > max_side:
        scale = max_side / float(maximum)
        image = image.resize(
            (
                max(1, int(width * scale)),
                max(1, int(height * scale)),
            ),
            Image.BICUBIC,
        )

    return image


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
        source = row.get("src_text") or row.get("source")
        target_language = row.get("target_language") or "Chinese"
        prompt = build_translate_prompt(source, target_language)

    target = row.get("target_text") or row.get("target")
    image_path = row.get("image_path") or row.get("image")

    if not target:
        raise ValueError(f"Missing generation target: {sorted(row.keys())}")

    if not image_path:
        raise ValueError(f"Missing generation image: {sorted(row.keys())}")

    return prompt, target, image_path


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
        "content": [
            {"type": "text", "text": prompt},
        ],
    }]


def build_full_messages(prompt, target, image_path=None):
    messages = build_user_messages(prompt, image_path=image_path)
    messages.append({
        "role": "assistant",
        "content": [
            {"type": "text", "text": target},
        ],
    })
    return messages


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


def pair_vcr_loss(model, processor, pair, device, max_side, margin):
    prompt = pair["prompt"]

    nll_pos_a, _ = sequence_nll(
        model,
        processor,
        prompt,
        pair["positive_a"],
        pair["image_a"],
        device,
        max_side=max_side,
    )
    nll_neg_a, _ = sequence_nll(
        model,
        processor,
        prompt,
        pair["negative_a"],
        pair["image_a"],
        device,
        max_side=max_side,
    )

    nll_pos_b, _ = sequence_nll(
        model,
        processor,
        prompt,
        pair["positive_b"],
        pair["image_b"],
        device,
        max_side=max_side,
    )
    nll_neg_b, _ = sequence_nll(
        model,
        processor,
        prompt,
        pair["negative_b"],
        pair["image_b"],
        device,
        max_side=max_side,
    )

    hinge_a = F.relu(margin + nll_pos_a - nll_neg_a)
    hinge_b = F.relu(margin + nll_pos_b - nll_neg_b)

    loss = 0.5 * (hinge_a + hinge_b)

    return loss, {
        "pair_id": pair.get("pair_id"),
        "margin": margin,
        "nll_pos_a": float(nll_pos_a.detach().cpu()),
        "nll_neg_a": float(nll_neg_a.detach().cpu()),
        "nll_pos_b": float(nll_pos_b.detach().cpu()),
        "nll_neg_b": float(nll_neg_b.detach().cpu()),
        "hinge_a": float(hinge_a.detach().cpu()),
        "hinge_b": float(hinge_b.detach().cpu()),
    }


def build_generic_side_rows(pair_rows):
    rows = []

    for pair in pair_rows:
        rows.append({
            "sample_id": f"{pair['pair_id']}_generic_side_a",
            "pair_id": pair["pair_id"],
            "image_side": "a",
            "prompt": pair["prompt"],
            "image_path": pair["image_a"],
            "positive_text": pair["positive_a"],
            "negative_text": pair["negative_a"],
            "positive_candidate_id": "cand_a",
            "negative_candidate_id": "cand_b",
            "side_source": "generic_vcr",
        })

        rows.append({
            "sample_id": f"{pair['pair_id']}_generic_side_b",
            "pair_id": pair["pair_id"],
            "image_side": "b",
            "prompt": pair["prompt"],
            "image_path": pair["image_b"],
            "positive_text": pair["positive_b"],
            "negative_text": pair["negative_b"],
            "positive_candidate_id": "cand_b",
            "negative_candidate_id": "cand_a",
            "side_source": "generic_vcr",
        })

    return rows


def validate_pco_rows(rows):
    for row in rows:
        prior = row.get("teacher_prior_candidate_id")
        positive = row.get("positive_candidate_id")
        negative = row.get("negative_candidate_id")

        if prior not in {"cand_a", "cand_b"}:
            raise ValueError(
                f"{row.get('sample_id')}: invalid teacher prior {prior}"
            )

        if positive == prior:
            raise ValueError(
                f"{row.get('sample_id')}: positive candidate equals prior"
            )

        if negative != prior:
            raise ValueError(
                f"{row.get('sample_id')}: negative candidate is not prior"
            )


def side_loss(
    model,
    processor,
    row,
    device,
    max_side,
    side_mode,
    fixed_margin,
    beta,
):
    prompt = row["prompt"]
    image_path = row["image_path"]
    positive_text = row["positive_text"]
    negative_text = row["negative_text"]

    nll_pos, _ = sequence_nll(
        model,
        processor,
        prompt,
        positive_text,
        image_path,
        device,
        max_side=max_side,
    )
    nll_neg, _ = sequence_nll(
        model,
        processor,
        prompt,
        negative_text,
        image_path,
        device,
        max_side=max_side,
    )

    if side_mode == "pco_adaptive":
        required_strength_fields = (
            "teacher_prior_strength_raw",
            "teacher_prior_strength_capped",
        )

        missing_strength_fields = [
            key for key in required_strength_fields if key not in row
        ]

        if missing_strength_fields:
            raise KeyError(
                f"{row.get('sample_id', '<unknown>')}: "
                "pco_adaptive requires explicit prior-strength fields; "
                f"missing={missing_strength_fields}. "
                "Use adaptive_strength_v2 PCO rows."
            )

        raw_strength = float(row["teacher_prior_strength_raw"])
        capped_strength = float(row["teacher_prior_strength_capped"])

        if capped_strength <= 0.0:
            raise ValueError(
                f"{row.get('sample_id', '<unknown>')}: "
                "teacher_prior_strength_capped must be positive "
                "for pco_adaptive."
            )

        effective_margin = fixed_margin + beta * capped_strength

    elif side_mode in {"generic_fixed", "conflict_fixed"}:
        raw_strength = float(row.get("teacher_prior_strength_raw", 0.0))
        capped_strength = float(
            row.get("teacher_prior_strength_capped", 0.0)
        )
        effective_margin = fixed_margin

    else:
        raise ValueError(f"Unsupported side mode: {side_mode}")

    hinge = F.relu(effective_margin + nll_pos - nll_neg)

    return hinge, {
        "sample_id": row.get("sample_id"),
        "pair_id": row.get("pair_id"),
        "image_side": row.get("image_side"),
        "side_source": row.get("side_source") or row.get("data_tier"),
        "side_mode": side_mode,
        "positive_candidate_id": row.get("positive_candidate_id"),
        "negative_candidate_id": row.get("negative_candidate_id"),
        "teacher_prior_candidate_id": row.get("teacher_prior_candidate_id"),
        "teacher_prior_strength_raw": raw_strength,
        "teacher_prior_strength_capped": capped_strength,
        "effective_margin": effective_margin,
        "nll_positive": float(nll_pos.detach().cpu()),
        "nll_negative": float(nll_neg.detach().cpu()),
        "override_margin": float((nll_neg - nll_pos).detach().cpu()),
        "hinge": float(hinge.detach().cpu()),
    }



def _capture_rng_state():
    cpu_state = torch.get_rng_state()
    cuda_state = (
        torch.cuda.get_rng_state_all()
        if torch.cuda.is_available()
        else None
    )
    return cpu_state, cuda_state


def _restore_rng_state(state):
    cpu_state, cuda_state = state
    torch.set_rng_state(cpu_state)

    if cuda_state is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cuda_state)


def _release_graph_memory():
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _check_scalar_finite(value, name):
    value = float(value)

    if value != value or abs(value) == float("inf"):
        raise RuntimeError(f"Non-finite scalar {name}: {value}")


def _backward_hinge_exact_recompute(
    model,
    processor,
    prompt,
    positive_text,
    negative_text,
    image_path,
    device,
    max_side,
    effective_margin,
    gradient_scale,
):
    """
    Compute the hinge value without retaining a graph, then replay the
    exact positive and negative forwards one at a time for backward.

    RNG states are restored so LoRA dropout masks used for the backward
    replays match those used to determine whether the hinge is active.
    """

    positive_rng = _capture_rng_state()

    with torch.no_grad():
        positive_score, _ = sequence_nll(
            model=model,
            processor=processor,
            prompt=prompt,
            target=positive_text,
            image_path=image_path,
            device=device,
            max_side=max_side,
        )

    positive_value = float(positive_score.detach().cpu())
    del positive_score
    _release_graph_memory()

    negative_rng = _capture_rng_state()

    with torch.no_grad():
        negative_score, _ = sequence_nll(
            model=model,
            processor=processor,
            prompt=prompt,
            target=negative_text,
            image_path=image_path,
            device=device,
            max_side=max_side,
        )

    negative_value = float(negative_score.detach().cpu())
    del negative_score
    _release_graph_memory()

    after_scoring_rng = _capture_rng_state()

    _check_scalar_finite(positive_value, "positive_nll")
    _check_scalar_finite(negative_value, "negative_nll")

    hinge_value = max(
        0.0,
        float(effective_margin) + positive_value - negative_value,
    )

    _check_scalar_finite(hinge_value, "hinge")

    if hinge_value > 0.0 and float(gradient_scale) != 0.0:
        # Positive term: +gradient_scale * NLL_positive
        _restore_rng_state(positive_rng)

        positive_graph, _ = sequence_nll(
            model=model,
            processor=processor,
            prompt=prompt,
            target=positive_text,
            image_path=image_path,
            device=device,
            max_side=max_side,
        )

        positive_weighted = float(gradient_scale) * positive_graph

        if not bool(torch.isfinite(positive_weighted).item()):
            raise RuntimeError("Non-finite positive hinge component")

        positive_weighted.backward()

        del positive_weighted, positive_graph
        _release_graph_memory()

        # Negative term: -gradient_scale * NLL_negative
        _restore_rng_state(negative_rng)

        negative_graph, _ = sequence_nll(
            model=model,
            processor=processor,
            prompt=prompt,
            target=negative_text,
            image_path=image_path,
            device=device,
            max_side=max_side,
        )

        negative_weighted = -float(gradient_scale) * negative_graph

        if not bool(torch.isfinite(negative_weighted).item()):
            raise RuntimeError("Non-finite negative hinge component")

        negative_weighted.backward()

        del negative_weighted, negative_graph
        _release_graph_memory()

    # Preserve the RNG progression of the original two scoring forwards.
    _restore_rng_state(after_scoring_rng)

    return {
        "positive_nll": positive_value,
        "negative_nll": negative_value,
        "hinge": hinge_value,
        "override_margin": negative_value - positive_value,
    }


def _resolve_effective_side_margin(row, side_mode, fixed_margin, beta):
    if side_mode == "pco_adaptive":
        required = (
            "teacher_prior_strength_raw",
            "teacher_prior_strength_capped",
        )

        missing = [key for key in required if key not in row]

        if missing:
            raise KeyError(
                f"{row.get('sample_id', '<unknown>')}: "
                f"missing adaptive PCO fields: {missing}"
            )

        raw_strength = float(row["teacher_prior_strength_raw"])
        capped_strength = float(row["teacher_prior_strength_capped"])

        if raw_strength < 0.0 or capped_strength < 0.0:
            raise ValueError("Teacher prior strength must be non-negative")

        effective_margin = (
            float(fixed_margin)
            + float(beta) * capped_strength
        )

    elif side_mode in {"generic_fixed", "conflict_fixed"}:
        raw_strength = float(
            row.get("teacher_prior_strength_raw", 0.0)
        )
        capped_strength = float(
            row.get("teacher_prior_strength_capped", 0.0)
        )
        effective_margin = float(fixed_margin)

    else:
        raise ValueError(f"Unsupported side mode: {side_mode}")

    return effective_margin, raw_strength, capped_strength

def load_stage2_model(model_path, init_adapter):
    processor = AutoProcessor.from_pretrained(
        model_path,
        trust_remote_code=True,
    )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

    base = AutoModelForImageTextToText.from_pretrained(
        model_path,
        trust_remote_code=True,
        quantization_config=bnb_config,
        torch_dtype=torch.float16,
        device_map="auto",
        attn_implementation="sdpa",
    )

    base.config.use_cache = False
    base = prepare_model_for_kbit_training(base)

    model = PeftModel.from_pretrained(
        base,
        init_adapter,
        is_trainable=True,
    )

    # QLoRA + gradient checkpointing:
    # make the embedding output require gradients so checkpointed blocks
    # can propagate gradients to the trainable LoRA adapter.
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    elif hasattr(base, "enable_input_require_grads"):
        base.enable_input_require_grads()

    # Explicitly use non-reentrant checkpointing to avoid relying on
    # PyTorch's changing default behavior.
    checkpoint_target = (
        model
        if hasattr(model, "gradient_checkpointing_enable")
        else base
    )

    try:
        checkpoint_target.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        print("[INFO] gradient_checkpointing=enabled,use_reentrant=False")
    except TypeError:
        checkpoint_target.gradient_checkpointing_enable()
        print("[WARN] gradient_checkpointing enabled with library default")

    model.config.use_cache = False
    model.train()

    trainable_params = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    if trainable_params <= 0:
        raise RuntimeError("No trainable adapter parameters found.")

    device = next(model.parameters()).device

    print(f"[INFO] trainable_adapter_params={trainable_params}")
    print(f"[INFO] first_device={device}")

    return model, processor, device, trainable_params


def save_checkpoint(model, processor, output_dir, step):
    checkpoint_dir = output_dir / f"checkpoint-{step}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(checkpoint_dir)
    processor.save_pretrained(checkpoint_dir)
    print(f"[SAVE] {checkpoint_dir}")
    return checkpoint_dir


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model-path",
        default="/path/to/models/Aya-Vision-8B",
    )
    parser.add_argument(
        "--init-adapter",
        required=True,
    )

    parser.add_argument(
        "--gen-train",
        default="data/protocol_v1/3am_train_lgen.jsonl",
    )
    parser.add_argument(
        "--pair-train",
        default="data/protocol_v1/tier2_eq_train.jsonl",
    )
    parser.add_argument(
        "--pco-train",
        default=(
            "data/protocol_v2_priorconflict/"
            "pco_train_margin_ge_0p20.jsonl"
        ),
    )

    parser.add_argument("--output-dir", required=True)

    parser.add_argument(
        "--side-mode",
        choices=[
            "generic_fixed",
            "conflict_fixed",
            "pco_adaptive",
            "none",
        ],
        required=True,
    )

    parser.add_argument("--max-side", type=int, default=448)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)

    parser.add_argument("--lambda-gen", type=float, default=1.0)
    parser.add_argument("--lambda-pair", type=float, default=0.05)
    parser.add_argument("--lambda-side", type=float, default=0.10)

    parser.add_argument("--margin-vcr", type=float, default=0.20)
    parser.add_argument("--margin-side", type=float, default=0.20)
    parser.add_argument("--beta", type=float, default=0.10)

    parser.add_argument("--debug-limit-gen", type=int, default=0)
    parser.add_argument("--debug-limit-pair", type=int, default=0)
    parser.add_argument("--debug-limit-pco", type=int, default=0)

    args = parser.parse_args()

    if args.max_steps <= 0:
        raise ValueError("--max-steps must be positive")

    if args.side_mode == "none" and args.lambda_side != 0:
        raise ValueError(
            "side_mode=none requires --lambda-side 0"
        )

    init_adapter = Path(args.init_adapter)
    if not (init_adapter / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(
            f"Missing adapter_model.safetensors: {init_adapter}"
        )
    if not (init_adapter / "adapter_config.json").is_file():
        raise FileNotFoundError(
            f"Missing adapter_config.json: {init_adapter}"
        )

    output_dir = Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory already exists and is not empty: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    gen_rows = load_jsonl(args.gen_train)
    pair_rows = load_jsonl(args.pair_train)
    pco_rows = load_jsonl(args.pco_train)

    if args.debug_limit_gen > 0:
        gen_rows = gen_rows[:args.debug_limit_gen]
    if args.debug_limit_pair > 0:
        pair_rows = pair_rows[:args.debug_limit_pair]
    if args.debug_limit_pco > 0:
        pco_rows = pco_rows[:args.debug_limit_pco]

    if not gen_rows:
        raise ValueError("Generation training set is empty.")

    if args.lambda_pair > 0 and not pair_rows:
        raise ValueError("Pair VCR rows are empty while lambda_pair > 0.")

    generic_side_rows = build_generic_side_rows(pair_rows)

    if args.side_mode == "generic_fixed":
        side_rows = generic_side_rows
    elif args.side_mode in {"conflict_fixed", "pco_adaptive"}:
        validate_pco_rows(pco_rows)
        side_rows = pco_rows
    else:
        side_rows = []

    if args.lambda_side > 0 and not side_rows:
        raise ValueError(
            "Side rows are empty while lambda_side > 0."
        )

    if args.side_mode != "pco_adaptive" and args.beta != 0.10:
        print(
            "[WARN] beta is ignored unless side_mode=pco_adaptive. "
            f"Current beta={args.beta}"
        )

    provenance = {
        "protocol": "mvel_stage2_priorconflict_v1",
        "source_protocol": "mvel_priorconflict_v2",
        "model_path": args.model_path,
        "init_adapter": str(init_adapter.resolve()),
        "init_adapter_sha256": sha256_file(
            init_adapter / "adapter_model.safetensors"
        ),
        "side_mode": args.side_mode,
        "train_counts": {
            "gen_rows": len(gen_rows),
            "pair_rows": len(pair_rows),
            "generic_side_rows": len(generic_side_rows),
            "pco_rows": len(pco_rows),
            "active_side_rows": len(side_rows),
        },
        "loss_definition": {
            "pair_vcr": (
                "0.5 * [ReLU(m_vcr + NLL(pos_a|img_a) - NLL(neg_a|img_a)) "
                "+ ReLU(m_vcr + NLL(pos_b|img_b) - NLL(neg_b|img_b))]"
            ),
            "side": (
                "ReLU(effective_margin + NLL(visual_gold|image) "
                "- NLL(negative|image))"
            ),
            "adaptive_margin": (
                "margin_side + beta * teacher_prior_strength_capped"
            ),
        },
        "args": vars(args),
    }

    write_json(output_dir / "stage2_provenance.json", provenance)
    write_json(output_dir / "train_args.json", vars(args))

    print("=" * 100)
    print("[STAGE2 CONFIG]")
    print(json.dumps(provenance, ensure_ascii=False, indent=2))
    print("=" * 100)

    model, processor, device, trainable_params = load_stage2_model(
        model_path=args.model_path,
        init_adapter=str(init_adapter),
    )

    optimizer = torch.optim.AdamW(
        [
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad
        ],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    random.shuffle(gen_rows)
    random.shuffle(pair_rows)
    random.shuffle(side_rows)

    cycle_length = max(
        len(gen_rows),
        len(pair_rows) if args.lambda_pair > 0 else 1,
        len(side_rows) if args.lambda_side > 0 else 1,
    )

    train_log = output_dir / "train_log.jsonl"
    start_time = time.time()

    for step in tqdm(
        range(1, args.max_steps + 1),
        desc=f"Stage2 {args.side_mode}",
    ):
        if step > 1 and (step - 1) % cycle_length == 0:
            random.shuffle(gen_rows)
            random.shuffle(pair_rows)
            random.shuffle(side_rows)

        gen_row = gen_rows[(step - 1) % len(gen_rows)]

        pair_row = (
            pair_rows[(step - 1) % len(pair_rows)]
            if args.lambda_pair > 0
            else None
        )

        side_row = (
            side_rows[(step - 1) % len(side_rows)]
            if args.lambda_side > 0
            else None
        )

        optimizer.zero_grad(set_to_none=True)

        try:
            if step == 1:
                print(
                    "[LOWMEM] exact single-graph hinge recomputation enabled"
                )

            # ============================================================
            # 1. Translation replay: one graph, immediate backward
            # ============================================================
            gen_prompt, gen_target, gen_image = get_gen_fields(gen_row)

            loss_gen_graph, target_tokens = sequence_nll(
                model=model,
                processor=processor,
                prompt=gen_prompt,
                target=gen_target,
                image_path=gen_image,
                device=device,
                max_side=args.max_side,
            )

            loss_gen_value = float(
                loss_gen_graph.detach().cpu()
            )

            weighted_gen_graph = (
                args.lambda_gen * loss_gen_graph
            )

            if not bool(torch.isfinite(weighted_gen_graph).item()):
                raise RuntimeError(
                    f"Non-finite generation loss at step={step}"
                )

            weighted_gen_graph.backward()

            del weighted_gen_graph, loss_gen_graph
            _release_graph_memory()

            loss_gen = torch.tensor(
                loss_gen_value,
                device=device,
                dtype=torch.float32,
            )
            weighted_gen = torch.tensor(
                args.lambda_gen * loss_gen_value,
                device=device,
                dtype=torch.float32,
            )

            # ============================================================
            # 2. VCR: score/replay side A, release, then side B
            # ============================================================
            if pair_row is not None:
                prompt = pair_row["prompt"]

                pair_a = _backward_hinge_exact_recompute(
                    model=model,
                    processor=processor,
                    prompt=prompt,
                    positive_text=pair_row["positive_a"],
                    negative_text=pair_row["negative_a"],
                    image_path=pair_row["image_a"],
                    device=device,
                    max_side=args.max_side,
                    effective_margin=args.margin_vcr,
                    gradient_scale=0.5 * args.lambda_pair,
                )

                pair_b = _backward_hinge_exact_recompute(
                    model=model,
                    processor=processor,
                    prompt=prompt,
                    positive_text=pair_row["positive_b"],
                    negative_text=pair_row["negative_b"],
                    image_path=pair_row["image_b"],
                    device=device,
                    max_side=args.max_side,
                    effective_margin=args.margin_vcr,
                    gradient_scale=0.5 * args.lambda_pair,
                )

                loss_pair_value = 0.5 * (
                    pair_a["hinge"] + pair_b["hinge"]
                )

                loss_pair = torch.tensor(
                    loss_pair_value,
                    device=device,
                    dtype=torch.float32,
                )
                weighted_pair = torch.tensor(
                    args.lambda_pair * loss_pair_value,
                    device=device,
                    dtype=torch.float32,
                )

                pair_info = {
                    "pair_id": pair_row.get("pair_id"),
                    "margin": args.margin_vcr,
                    "nll_pos_a": pair_a["positive_nll"],
                    "nll_neg_a": pair_a["negative_nll"],
                    "nll_pos_b": pair_b["positive_nll"],
                    "nll_neg_b": pair_b["negative_nll"],
                    "hinge_a": pair_a["hinge"],
                    "hinge_b": pair_b["hinge"],
                }
            else:
                loss_pair = torch.zeros(
                    (),
                    device=device,
                    dtype=torch.float32,
                )
                weighted_pair = torch.zeros(
                    (),
                    device=device,
                    dtype=torch.float32,
                )
                pair_info = {}

            # ============================================================
            # 3. PCO: one positive/negative hinge at a time
            # ============================================================
            if side_row is not None:
                (
                    effective_margin,
                    raw_strength,
                    capped_strength,
                ) = _resolve_effective_side_margin(
                    row=side_row,
                    side_mode=args.side_mode,
                    fixed_margin=args.margin_side,
                    beta=args.beta,
                )

                side_result = _backward_hinge_exact_recompute(
                    model=model,
                    processor=processor,
                    prompt=side_row["prompt"],
                    positive_text=side_row["positive_text"],
                    negative_text=side_row["negative_text"],
                    image_path=side_row["image_path"],
                    device=device,
                    max_side=args.max_side,
                    effective_margin=effective_margin,
                    gradient_scale=args.lambda_side,
                )

                loss_side_value = side_result["hinge"]

                loss_side = torch.tensor(
                    loss_side_value,
                    device=device,
                    dtype=torch.float32,
                )
                weighted_side = torch.tensor(
                    args.lambda_side * loss_side_value,
                    device=device,
                    dtype=torch.float32,
                )

                side_info = {
                    "sample_id": side_row.get("sample_id"),
                    "pair_id": side_row.get("pair_id"),
                    "image_side": side_row.get("image_side"),
                    "side_source": side_row.get("side_source"),
                    "side_mode": args.side_mode,
                    "positive_candidate_id": side_row.get(
                        "positive_candidate_id"
                    ),
                    "negative_candidate_id": side_row.get(
                        "negative_candidate_id"
                    ),
                    "teacher_prior_candidate_id": side_row.get(
                        "teacher_prior_candidate_id"
                    ),
                    "teacher_prior_strength_raw": raw_strength,
                    "teacher_prior_strength_capped": capped_strength,
                    "effective_margin": effective_margin,
                    "nll_positive": side_result["positive_nll"],
                    "nll_negative": side_result["negative_nll"],
                    "override_margin": side_result["override_margin"],
                    "hinge": side_result["hinge"],
                }
            else:
                loss_side = torch.zeros(
                    (),
                    device=device,
                    dtype=torch.float32,
                )
                weighted_side = torch.zeros(
                    (),
                    device=device,
                    dtype=torch.float32,
                )
                side_info = {}

            # Detached scalar used only for logging.
            total_loss = (
                weighted_gen
                + weighted_pair
                + weighted_side
            )

            torch.nn.utils.clip_grad_norm_(
                [
                    parameter
                    for parameter in model.parameters()
                    if parameter.requires_grad
                ],
                args.max_grad_norm,
            )

            optimizer.step()

        except RuntimeError as exc:
            optimizer.zero_grad(set_to_none=True)

            if "out of memory" in str(exc).lower():
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise RuntimeError(
                    f"OOM at Stage-2 step={step}. "
                    "Stop and inspect memory; do not silently skip this step."
                ) from exc

            raise

        record = {
            "step": step,
            "side_mode": args.side_mode,
            "loss_total": float(total_loss.detach().cpu()),
            "loss_gen": float(loss_gen.detach().cpu()),
            "loss_pair_vcr": float(loss_pair.detach().cpu()),
            "loss_side": float(loss_side.detach().cpu()),
            "weighted_gen": float(weighted_gen.detach().cpu()),
            "weighted_pair_vcr": float(weighted_pair.detach().cpu()),
            "weighted_side": float(weighted_side.detach().cpu()),
            "target_tokens": target_tokens,
            "gen_id": gen_row.get("uid") or gen_row.get("sample_id"),
            "pair_info": pair_info,
            "side_info": side_info,
            "elapsed_min": (time.time() - start_time) / 60.0,
        }

        with open(train_log, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        if step % args.log_every == 0 or step == 1:
            print(json.dumps(record, ensure_ascii=False))

        if step % args.save_steps == 0:
            save_checkpoint(model, processor, output_dir, step)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    final_dir = output_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(final_dir)
    processor.save_pretrained(final_dir)

    final_adapter = final_dir / "adapter_model.safetensors"

    summary = {
        "protocol": "mvel_stage2_priorconflict_v1",
        "global_step": args.max_steps,
        "output_dir": str(output_dir),
        "final_dir": str(final_dir),
        "final_adapter_sha256": (
            sha256_file(final_adapter)
            if final_adapter.is_file()
            else None
        ),
        "train_log": str(train_log),
        "trainable_adapter_params": trainable_params,
        "elapsed_min": (time.time() - start_time) / 60.0,
    }

    write_json(output_dir / "train_summary.json", summary)

    print("=" * 100)
    print("[DONE] Stage-2 training completed.")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("=" * 100)


if __name__ == "__main__":
    main()
