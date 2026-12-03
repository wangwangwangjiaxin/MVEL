#!/usr/bin/env python3
import argparse
import copy
import gc
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from torchvision import transforms as T
from torchvision.transforms.functional import InterpolationMode

from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def read_jsonl(path):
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
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def append_jsonl(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def build_transform(image_size):
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def find_closest_aspect_ratio(
    aspect_ratio,
    target_ratios,
    width,
    height,
    image_size,
):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height

    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)

        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio

    return best_ratio


def dynamic_preprocess(
    image,
    min_num=1,
    max_num=1,
    image_size=448,
    use_thumbnail=False,
):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    target_ratios = set(
        (i, j)
        for n in range(min_num, max_num + 1)
        for i in range(1, n + 1)
        for j in range(1, n + 1)
        if i * j <= max_num and i * j >= min_num
    )
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    target_ratio = find_closest_aspect_ratio(
        aspect_ratio,
        target_ratios,
        orig_width,
        orig_height,
        image_size,
    )

    target_width = image_size * target_ratio[0]
    target_height = image_size * target_ratio[1]
    blocks = target_ratio[0] * target_ratio[1]

    resized_img = image.resize((target_width, target_height))
    processed_images = []

    grid_width = target_width // image_size

    for i in range(blocks):
        box = (
            (i % grid_width) * image_size,
            (i // grid_width) * image_size,
            ((i % grid_width) + 1) * image_size,
            ((i // grid_width) + 1) * image_size,
        )
        processed_images.append(resized_img.crop(box))

    if use_thumbnail and len(processed_images) != 1:
        processed_images.append(image.resize((image_size, image_size)))

    return processed_images


def load_pixel_values(image_path, image_size=448, max_tiles=1):
    image = Image.open(image_path).convert("RGB")
    transform = build_transform(image_size)

    tiles = dynamic_preprocess(
        image=image,
        image_size=image_size,
        min_num=1,
        max_num=max_tiles,
        use_thumbnail=False,
    )

    pixel_values = torch.stack([transform(tile) for tile in tiles])
    return pixel_values


def build_translate_prompt(source, target_language="Chinese"):
    return (
        "Translate the English sentence into the target language.\n"
        "Use the image only when it helps resolve an ambiguity in the source sentence.\n"
        "Do not explain. Output only the translation.\n\n"
        f"English source sentence: {source}\n"
        f"Target language: {target_language}\n"
        "Translation:"
    )


def get_gen_fields(row):
    source = row.get("src_text") or row.get("source")
    target = row.get("target_text") or row.get("target")
    image = row.get("image_path") or row.get("image")

    if not source:
        raise ValueError(f"Gen row missing source: {row}")
    if target is None:
        raise ValueError(f"Gen row missing target: {row}")
    if not image:
        raise ValueError(f"Gen row missing image: {row}")

    prompt = row.get("prompt") or build_translate_prompt(
        source,
        row.get("target_language") or "Chinese",
    )
    return prompt, target, image


def get_core_model(model):
    if hasattr(model, "get_base_model"):
        return model.get_base_model()
    return model


def build_question(prompt, image_path=None):
    if image_path:
        return "<image>\n" + prompt
    return prompt


def render_query(core_model, question, assistant_target, num_patches=0):
    template = copy.deepcopy(core_model.conv_template)
    template.messages = []
    template.system_message = core_model.system_message

    template.append_message(template.roles[0], question)
    template.append_message(template.roles[1], assistant_target)

    query = template.get_prompt()

    if num_patches > 0:
        image_tokens = (
            "<img>"
            + "<IMG_CONTEXT>" * core_model.num_image_token * num_patches
            + "</img>"
        )

        if "<image>" not in query:
            raise RuntimeError("InternVL image query does not contain <image> marker.")

        query = query.replace("<image>", image_tokens, 1)

    return query


def prepare_nll_inputs(
    model,
    tokenizer,
    prompt,
    target,
    image_path,
    device,
    image_size,
    max_tiles,
):
    core_model = get_core_model(model)

    if image_path:
        pixel_values = load_pixel_values(
            image_path=image_path,
            image_size=image_size,
            max_tiles=max_tiles,
        )

        # InternVL's visual backbone may remain float32 under 4-bit loading.
        # Match the image tensor to the actual vision encoder dtype/device.
        vision_param = next(core_model.vision_model.parameters())
        pixel_values = pixel_values.to(
            device=vision_param.device,
            dtype=vision_param.dtype,
        )

        num_patches = int(pixel_values.shape[0])
        question = build_question(prompt, image_path=image_path)
    else:
        pixel_values = None
        num_patches = 0
        question = build_question(prompt, image_path=None)

    prompt_query = render_query(
        core_model=core_model,
        question=question,
        assistant_target=None,
        num_patches=num_patches,
    )
    full_query = render_query(
        core_model=core_model,
        question=question,
        assistant_target=target,
        num_patches=num_patches,
    )

    prompt_inputs = tokenizer(prompt_query, return_tensors="pt")
    full_inputs = tokenizer(full_query, return_tensors="pt")

    input_ids = full_inputs["input_ids"].to(device)
    attention_mask = full_inputs["attention_mask"].to(device)

    if image_path:
        if core_model.img_context_token_id is None:
            raise RuntimeError(
                "InternVL img_context_token_id is None before multimodal forward."
            )

        expected_context_tokens = int(
            core_model.num_image_token * num_patches
        )
        actual_context_tokens = int(
            (input_ids == core_model.img_context_token_id).sum().item()
        )

        if actual_context_tokens != expected_context_tokens:
            raise RuntimeError(
                "InternVL image-token mismatch: "
                f"expected={expected_context_tokens}, "
                f"actual={actual_context_tokens}, "
                f"num_patches={num_patches}, "
                f"num_image_token={core_model.num_image_token}"
            )

    labels = input_ids.clone()
    prompt_len = int(prompt_inputs["input_ids"].shape[1])

    if prompt_len > labels.shape[1]:
        raise RuntimeError(
            f"Prompt token length exceeds full token length: "
            f"{prompt_len} > {labels.shape[1]}"
        )

    labels[:, :prompt_len] = -100

    if tokenizer.pad_token_id is not None:
        labels[labels == tokenizer.pad_token_id] = -100

    image_flags = None
    if pixel_values is not None:
        image_flags = torch.ones(
            (pixel_values.shape[0], 1),
            dtype=torch.long,
            device=device,
        )

    del prompt_inputs, full_inputs

    return {
        "pixel_values": pixel_values,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "image_flags": image_flags,
    }


def sequence_nll(
    model,
    tokenizer,
    prompt,
    target,
    image_path,
    device,
    image_size,
    max_tiles,
):
    inputs = prepare_nll_inputs(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        target=target,
        image_path=image_path,
        device=device,
        image_size=image_size,
        max_tiles=max_tiles,
    )

    valid = inputs["labels"][:, 1:] != -100
    token_count = int(valid.sum().item())

    if inputs["pixel_values"] is not None:
        outputs = model(
            pixel_values=inputs["pixel_values"],
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            image_flags=inputs["image_flags"],
            labels=inputs["labels"],
            use_cache=False,
            return_dict=True,
        )
    else:
        core_model = get_core_model(model)
        outputs = core_model.language_model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            labels=inputs["labels"],
            use_cache=False,
            return_dict=True,
        )

    loss = outputs.loss

    if loss is None:
        raise RuntimeError("InternVL forward returned loss=None.")

    del outputs, valid
    for value in inputs.values():
        if torch.is_tensor(value):
            del value
    gc.collect()

    return loss, token_count


def eq_pair_loss(
    model,
    tokenizer,
    pair,
    device,
    image_size,
    max_tiles,
    margin,
):
    prompt = pair["prompt"]

    nll_pos_a, _ = sequence_nll(
        model, tokenizer, prompt, pair["positive_a"], pair["image_a"],
        device, image_size, max_tiles,
    )
    nll_neg_a, _ = sequence_nll(
        model, tokenizer, prompt, pair["negative_a"], pair["image_a"],
        device, image_size, max_tiles,
    )
    nll_pos_b, _ = sequence_nll(
        model, tokenizer, prompt, pair["positive_b"], pair["image_b"],
        device, image_size, max_tiles,
    )
    nll_neg_b, _ = sequence_nll(
        model, tokenizer, prompt, pair["negative_b"], pair["image_b"],
        device, image_size, max_tiles,
    )

    loss_a = F.relu(margin + nll_pos_a - nll_neg_a)
    loss_b = F.relu(margin + nll_pos_b - nll_neg_b)
    loss_eq = 0.5 * (loss_a + loss_b)

    info = {
        "pair_id": pair.get("pair_id"),
        "nll_pos_a": float(nll_pos_a.detach().cpu()),
        "nll_neg_a": float(nll_neg_a.detach().cpu()),
        "nll_pos_b": float(nll_pos_b.detach().cpu()),
        "nll_neg_b": float(nll_neg_b.detach().cpu()),
    }

    return loss_eq, info


def deanchor_row_loss(
    model,
    tokenizer,
    row,
    device,
    image_size,
    max_tiles,
    margin,
):
    nll_pos, _ = sequence_nll(
        model,
        tokenizer,
        row["prompt"],
        row["positive_text"],
        row["image_path"],
        device,
        image_size,
        max_tiles,
    )
    nll_neg, _ = sequence_nll(
        model,
        tokenizer,
        row["prompt"],
        row["negative_text"],
        row["image_path"],
        device,
        image_size,
        max_tiles,
    )

    loss = F.relu(margin + nll_pos - nll_neg)

    info = {
        "sample_id": row.get("sample_id"),
        "pair_id": row.get("pair_id"),
        "image_side": row.get("image_side"),
        "nll_pos": float(nll_pos.detach().cpu()),
        "nll_neg": float(nll_neg.detach().cpu()),
    }

    return loss, info


def load_model_and_tokenizer(args):
    print(f"[INFO] loading tokenizer: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        use_fast=False,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("[INFO] loading InternVL in 4-bit")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    model = AutoModel.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map="auto",
    )

    model.config.use_cache = False
    if hasattr(model, "language_model"):
        model.language_model.config.use_cache = False

    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type=None,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    # InternVLChatModel.forward() has a custom multimodal signature
    # and does not accept the standard CausalLM inputs_embeds argument.
    # task_type=None makes PEFT use the generic wrapper and preserve
    # pixel_values / image_flags / input_ids / labels unchanged.
    model = get_peft_model(model, lora_config)

    # Direct training calls InternVLChatModel.forward() rather than model.chat().
    # Therefore the image-context token id must be initialized explicitly.
    core_model = get_core_model(model)
    img_context_token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")

    if img_context_token_id is None:
        raise RuntimeError("Cannot resolve InternVL <IMG_CONTEXT> token id.")

    if (
        tokenizer.unk_token_id is not None
        and img_context_token_id == tokenizer.unk_token_id
    ):
        raise RuntimeError(
            "InternVL tokenizer maps <IMG_CONTEXT> to unk_token_id. "
            "The local tokenizer/model files are inconsistent."
        )

    core_model.img_context_token_id = img_context_token_id

    # With k-bit training and gradient checkpointing, the frozen token embedding
    # output must require gradients so LoRA layers in the language backbone
    # receive a valid backward path.
    def _make_inputs_require_grad(module, inputs, output):
        output.requires_grad_(True)

    core_model.language_model.get_input_embeddings().register_forward_hook(
        _make_inputs_require_grad
    )

    print(
        f"[INFO] img_context_token_id={img_context_token_id}, "
        f"num_image_token={core_model.num_image_token}"
    )

    model.print_trainable_parameters()
    model.train()

    device = next(model.parameters()).device
    print(f"[INFO] first_device={device}")

    return model, tokenizer, device


def save_checkpoint(model, tokenizer, output_dir, step, args):
    ckpt_dir = Path(output_dir) / f"checkpoint-{step}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)

    write_json(
        ckpt_dir / "checkpoint_meta.json",
        {
            "global_step": step,
            "protocol": "mvel_clean_zhtrain_commute_test_v1",
            "backbone": "InternVL3-8B",
            "image_size": args.image_size,
            "max_tiles": args.max_tiles,
        },
    )

    print(f"[SAVE] {ckpt_dir}")


def sha256_file(path):
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
            raise ValueError(f"{row.get('sample_id')}: invalid teacher prior {prior}")

        if positive == prior:
            raise ValueError(
                f"{row.get('sample_id')}: positive candidate equals prior"
            )

        if negative != prior:
            raise ValueError(
                f"{row.get('sample_id')}: negative candidate is not prior"
            )

        for k in ["prompt", "image_path", "positive_text", "negative_text"]:
            if not row.get(k):
                raise ValueError(f"{row.get('sample_id')}: missing field {k}")


def side_loss(
    model,
    tokenizer,
    row,
    device,
    image_size,
    max_tiles,
    side_mode,
    fixed_margin,
    beta,
):
    prompt = row["prompt"]
    image_path = row["image_path"]
    positive_text = row["positive_text"]
    negative_text = row["negative_text"]

    nll_pos, _ = sequence_nll(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        target=positive_text,
        image_path=image_path,
        device=device,
        image_size=image_size,
        max_tiles=max_tiles,
    )
    nll_neg, _ = sequence_nll(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        target=negative_text,
        image_path=image_path,
        device=device,
        image_size=image_size,
        max_tiles=max_tiles,
    )

    if side_mode == "pco_adaptive":
        if (
            "teacher_prior_strength_raw" not in row
            or "teacher_prior_strength_capped" not in row
        ):
            raise KeyError(
                f"{row.get('sample_id')}: pco_adaptive requires "
                "teacher_prior_strength_raw and teacher_prior_strength_capped"
            )

        raw_strength = float(row["teacher_prior_strength_raw"])
        capped_strength = float(row["teacher_prior_strength_capped"])
        effective_margin = fixed_margin + beta * capped_strength

    elif side_mode in {"generic_fixed", "conflict_fixed"}:
        raw_strength = None
        capped_strength = None
        effective_margin = fixed_margin

    else:
        raise ValueError(f"Unsupported side_mode: {side_mode}")

    hinge = F.relu(effective_margin + nll_pos - nll_neg)

    info = {
        "sample_id": row.get("sample_id"),
        "pair_id": row.get("pair_id"),
        "image_side": row.get("image_side"),
        "side_source": row.get("side_source"),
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

    return hinge, info


def load_stage2_model_and_tokenizer(args):
    print(f"[INFO] loading tokenizer: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        use_fast=False,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("[INFO] loading InternVL base in 4-bit")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    base = AutoModel.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map="auto",
    )

    base.config.use_cache = False
    if hasattr(base, "language_model"):
        base.language_model.config.use_cache = False

    base = prepare_model_for_kbit_training(base)

    print(f"[INFO] loading trainable init adapter: {args.init_adapter}")
    model = PeftModel.from_pretrained(
        base,
        args.init_adapter,
        is_trainable=True,
    )

    core_model = get_core_model(model)
    img_context_token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")

    if img_context_token_id is None:
        raise RuntimeError("Cannot resolve InternVL <IMG_CONTEXT> token id.")

    if (
        tokenizer.unk_token_id is not None
        and img_context_token_id == tokenizer.unk_token_id
    ):
        raise RuntimeError(
            "InternVL tokenizer maps <IMG_CONTEXT> to unk_token_id. "
            "The local tokenizer/model files are inconsistent."
        )

    core_model.img_context_token_id = img_context_token_id

    def _make_inputs_require_grad(module, inputs, output):
        output.requires_grad_(True)

    core_model.language_model.get_input_embeddings().register_forward_hook(
        _make_inputs_require_grad
    )

    print(
        f"[INFO] img_context_token_id={img_context_token_id}, "
        f"num_image_token={core_model.num_image_token}"
    )

    model.print_trainable_parameters()
    model.train()

    device = next(model.parameters()).device
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"[INFO] first_device={device}")
    print(f"[INFO] trainable_params={trainable_params}")

    return model, tokenizer, device, trainable_params


def save_stage2_checkpoint(model, tokenizer, output_dir, step, args):
    ckpt_dir = Path(output_dir) / f"checkpoint-{step}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)

    write_json(
        ckpt_dir / "checkpoint_meta.json",
        {
            "global_step": step,
            "protocol": "mvel_stage2_priorconflict_internvl3_v1",
            "backbone": "InternVL3-8B",
            "init_adapter": args.init_adapter,
            "side_mode": args.side_mode,
            "lambda_gen": args.lambda_gen,
            "lambda_pair": args.lambda_pair,
            "lambda_side": args.lambda_side,
            "margin_vcr": args.margin_vcr,
            "margin_side": args.margin_side,
            "beta": args.beta,
            "image_size": args.image_size,
            "max_tiles": args.max_tiles,
        },
    )

    print(f"[SAVE] {ckpt_dir}")


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--model-path",
        default="/path/to/models/InternVL3-8B",
    )
    ap.add_argument("--init-adapter", required=True)

    ap.add_argument(
        "--gen-train",
        default="data/protocol_v1/3am_train_lgen.jsonl",
    )
    ap.add_argument(
        "--pair-train",
        default="data/protocol_v1/tier2_eq_train.jsonl",
    )
    ap.add_argument(
        "--pco-train",
        default="outputs/prior_conflict_teacher_audit_internvl3_8b_v1/adaptive_strength_v2/pco_train_adaptive_margin_ge_0p20.jsonl",
    )

    ap.add_argument("--output-dir", required=True)

    ap.add_argument(
        "--side-mode",
        choices=["none", "generic_fixed", "conflict_fixed", "pco_adaptive"],
        required=True,
    )

    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, required=True)
    ap.add_argument("--save-steps", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=10)

    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)

    ap.add_argument("--lambda-gen", type=float, default=1.0)
    ap.add_argument("--lambda-pair", type=float, default=1.25)
    ap.add_argument("--lambda-side", type=float, default=0.50)

    ap.add_argument("--margin-vcr", type=float, default=0.20)
    ap.add_argument("--margin-side", type=float, default=0.20)
    ap.add_argument("--beta", type=float, default=0.15)

    ap.add_argument("--image-size", type=int, default=448)
    ap.add_argument("--max-tiles", type=int, default=1)

    ap.add_argument("--debug-limit-gen", type=int, default=0)
    ap.add_argument("--debug-limit-pair", type=int, default=0)
    ap.add_argument("--debug-limit-pco", type=int, default=0)

    args = ap.parse_args()

    if args.max_tiles != 1:
        raise ValueError("InternVL3 protocol fixes --max-tiles 1.")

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

    gen_rows = read_jsonl(args.gen_train)
    pair_rows = read_jsonl(args.pair_train)
    pco_rows = read_jsonl(args.pco_train)

    if args.debug_limit_gen > 0:
        gen_rows = gen_rows[:args.debug_limit_gen]
    if args.debug_limit_pair > 0:
        pair_rows = pair_rows[:args.debug_limit_pair]
    if args.debug_limit_pco > 0:
        pco_rows = pco_rows[:args.debug_limit_pco]

    if not gen_rows:
        raise ValueError("Empty generation training set.")
    if args.lambda_pair > 0 and not pair_rows:
        raise ValueError("Empty pair VCR training set while lambda_pair > 0.")

    generic_side_rows = build_generic_side_rows(pair_rows)

    if args.side_mode == "generic_fixed":
        side_rows = generic_side_rows
    elif args.side_mode in {"conflict_fixed", "pco_adaptive"}:
        validate_pco_rows(pco_rows)
        side_rows = pco_rows
    elif args.side_mode == "none":
        side_rows = []
    else:
        raise ValueError(f"Unsupported side_mode: {args.side_mode}")

    if args.lambda_side > 0 and not side_rows:
        raise ValueError("Side rows are empty while lambda_side > 0.")

    provenance = {
        "protocol": "mvel_stage2_priorconflict_internvl3_v1",
        "source_trainer": "train/internvl3_stage1.py",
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
                "- NLL(text_prior|image))"
            ),
            "adaptive_margin": "margin_side + beta * teacher_prior_strength_capped",
        },
        "args": vars(args),
    }

    write_json(output_dir / "stage2_provenance.json", provenance)
    write_json(output_dir / "train_args.json", vars(args))

    print("=" * 100)
    print("[INTERNVL3 STAGE-II CONFIG]")
    print(json.dumps(provenance, ensure_ascii=False, indent=2))
    print("=" * 100)

    model, tokenizer, device, trainable_params = load_stage2_model_and_tokenizer(args)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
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

    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    micro_step = 0
    train_log = output_dir / "train_log.jsonl"
    start_time = time.time()

    for epoch in range(args.epochs):
        pbar = tqdm(range(cycle_length), desc=f"InternVL3 Stage2 {args.side_mode}")

        for index in pbar:
            if args.max_steps > 0 and global_step >= args.max_steps:
                break

            gen_row = gen_rows[index % len(gen_rows)]
            pair_row = (
                pair_rows[index % len(pair_rows)]
                if args.lambda_pair > 0
                else None
            )
            side_row = (
                side_rows[index % len(side_rows)]
                if args.lambda_side > 0
                else None
            )

            try:
                gen_prompt, gen_target, gen_image = get_gen_fields(gen_row)

                loss_gen, target_tokens = sequence_nll(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=gen_prompt,
                    target=gen_target,
                    image_path=gen_image,
                    device=device,
                    image_size=args.image_size,
                    max_tiles=args.max_tiles,
                )

                if pair_row is not None:
                    loss_pair, pair_info = eq_pair_loss(
                        model=model,
                        tokenizer=tokenizer,
                        pair=pair_row,
                        device=device,
                        image_size=args.image_size,
                        max_tiles=args.max_tiles,
                        margin=args.margin_vcr,
                    )
                else:
                    loss_pair = torch.zeros((), device=device)
                    pair_info = {}

                if side_row is not None:
                    loss_side, side_info = side_loss(
                        model=model,
                        tokenizer=tokenizer,
                        row=side_row,
                        device=device,
                        image_size=args.image_size,
                        max_tiles=args.max_tiles,
                        side_mode=args.side_mode,
                        fixed_margin=args.margin_side,
                        beta=args.beta,
                    )
                else:
                    loss_side = torch.zeros((), device=device)
                    side_info = {}

                weighted_gen = args.lambda_gen * loss_gen
                weighted_pair = args.lambda_pair * loss_pair
                weighted_side = args.lambda_side * loss_side
                total_loss = weighted_gen + weighted_pair + weighted_side

                if not torch.isfinite(total_loss):
                    raise RuntimeError(
                        f"Non-finite total loss at step {global_step + 1}: "
                        f"{float(total_loss.detach().cpu())}"
                    )

                (total_loss / args.grad_accum).backward()
                micro_step += 1

                if micro_step % args.grad_accum != 0:
                    continue

                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    args.max_grad_norm,
                )

                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                global_step += 1

            except RuntimeError as exc:
                optimizer.zero_grad(set_to_none=True)
                if "out of memory" in str(exc).lower():
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    raise RuntimeError(
                        f"OOM at InternVL3 Stage-II step={global_step + 1}."
                    ) from exc
                raise

            record = {
                "step": global_step,
                "epoch": epoch,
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

            append_jsonl(train_log, record)

            pbar.set_postfix(
                step=global_step,
                loss=f"{record['loss_total']:.4f}",
                gen=f"{record['loss_gen']:.4f}",
                pair=f"{record['loss_pair_vcr']:.4f}",
                side=f"{record['loss_side']:.4f}",
            )

            if global_step % args.log_every == 0 or global_step == 1:
                print(json.dumps(record, ensure_ascii=False))

            if global_step % args.save_steps == 0:
                save_stage2_checkpoint(
                    model=model,
                    tokenizer=tokenizer,
                    output_dir=output_dir,
                    step=global_step,
                    args=args,
                )

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if args.max_steps > 0 and global_step >= args.max_steps:
            break

    final_dir = output_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)

    final_adapter = final_dir / "adapter_model.safetensors"

    summary = {
        "protocol": "mvel_stage2_priorconflict_internvl3_v1",
        "global_step": global_step,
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
    print("[DONE] InternVL3 Stage-II training completed.")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("=" * 100)

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
