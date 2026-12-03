#!/usr/bin/env python3

import argparse
import gc
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from peft import PeftModel
from tqdm import tqdm
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
)


DTYPES = {
    "float16": torch.float16,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model-tag", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument(
        "--gen-dev",
        default=(
            ""
            "data/protocol_v1/3am_dev_lgen.jsonl"
        ),
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--compute-dtype",
        choices=sorted(DTYPES),
        required=True,
    )
    parser.add_argument("--max-side", type=int, required=True)
    parser.add_argument(
        "--attn-implementation",
        choices=["none", "sdpa", "eager"],
        default="none",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--skip-existing", action="store_true")

    return parser.parse_args()


def read_jsonl(path):
    rows = []

    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))

    return rows


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_image_lowmem(path, max_side):
    image = Image.open(path).convert("RGB")
    width, height = image.size
    longest = max(width, height)

    if longest > max_side:
        scale = max_side / float(longest)
        image = image.resize(
            (
                max(1, int(round(width * scale))),
                max(1, int(round(height * scale))),
            ),
            Image.BICUBIC,
        )

    return image


def build_translate_prompt(src_text, target_language="Chinese"):
    return (
        "Translate the English sentence into the target language.\n"
        "Use the image only when it helps resolve an ambiguity in the "
        "source sentence.\n"
        "Do not explain. Output only the translation.\n\n"
        f"English source sentence: {src_text}\n"
        f"Target language: {target_language}\n"
        "Translation:"
    )


def first_nonempty(row, keys):
    for key in keys:
        value = row.get(key)

        if value is not None and str(value).strip():
            return value

    return None


def get_gen_fields(row, row_index):
    src_text = first_nonempty(
        row,
        ["src_text", "source", "src", "english", "sentence"],
    )
    target = first_nonempty(
        row,
        [
            "target_text",
            "tgt_text",
            "target",
            "translation",
            "reference",
        ],
    )
    image_path = first_nonempty(
        row,
        ["image_path", "image", "img_path"],
    )
    prompt = first_nonempty(row, ["prompt"])

    if prompt is None:
        if src_text is None:
            raise KeyError(
                f"Missing source text and prompt at row {row_index}."
            )

        prompt = build_translate_prompt(str(src_text))

    if target is None:
        raise KeyError(f"Missing target text at row {row_index}.")

    if image_path is None:
        raise KeyError(f"Missing image path at row {row_index}.")

    sample_id = first_nonempty(
        row,
        ["sample_id", "id", "uid", "gen_id"],
    )

    if sample_id is None:
        sample_id = f"row-{row_index}"

    return {
        "sample_id": str(sample_id),
        "src_text": "" if src_text is None else str(src_text),
        "prompt": str(prompt),
        "target": str(target),
        "image_path": str(image_path),
    }


def build_messages(prompt, image_path, target=None):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    if target is not None:
        messages.append(
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": target},
                ],
            }
        )

    return messages


def processor_call(processor, text, image):
    return processor(
        text=[text],
        images=[image],
        padding=True,
        return_tensors="pt",
    )


def move_inputs(inputs, device, compute_dtype):
    moved = {}

    for key, value in inputs.items():
        if not hasattr(value, "to"):
            moved[key] = value
            continue

        if key == "pixel_values":
            moved[key] = value.to(
                device=device,
                dtype=compute_dtype,
            )
        else:
            moved[key] = value.to(device=device)

    return moved


def prepare_inputs_and_labels(
    processor,
    prompt,
    target,
    image_path,
    device,
    compute_dtype,
    max_side,
):
    image = load_image_lowmem(image_path, max_side=max_side)

    prompt_messages = build_messages(
        prompt=prompt,
        image_path=image_path,
        target=None,
    )
    full_messages = build_messages(
        prompt=prompt,
        image_path=image_path,
        target=target,
    )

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

    prompt_inputs = processor_call(
        processor=processor,
        text=prompt_text,
        image=image,
    )
    full_inputs = processor_call(
        processor=processor,
        text=full_text,
        image=image,
    )

    prompt_len = int(prompt_inputs["input_ids"].shape[1])
    full_len = int(full_inputs["input_ids"].shape[1])

    if prompt_len >= full_len:
        raise RuntimeError(
            "Invalid prompt/full alignment: "
            f"prompt_len={prompt_len}, full_len={full_len}"
        )

    labels = full_inputs["input_ids"].clone()
    labels[:, :prompt_len] = -100

    pad_id = processor.tokenizer.pad_token_id

    if pad_id is not None:
        labels[labels == pad_id] = -100

    full_inputs = move_inputs(
        inputs=full_inputs,
        device=device,
        compute_dtype=compute_dtype,
    )
    labels = labels.to(device=device)

    del prompt_inputs
    del image

    return full_inputs, labels


@torch.inference_mode()
def sequence_nll(
    model,
    processor,
    record,
    device,
    compute_dtype,
    max_side,
):
    inputs, labels = prepare_inputs_and_labels(
        processor=processor,
        prompt=record["prompt"],
        target=record["target"],
        image_path=record["image_path"],
        device=device,
        compute_dtype=compute_dtype,
        max_side=max_side,
    )

    shifted_labels = labels[:, 1:]
    valid_mask = shifted_labels.ne(-100)
    token_count = int(valid_mask.sum().item())

    if token_count <= 0:
        raise RuntimeError(
            f"No target tokens for {record['sample_id']}."
        )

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
            "Assistant labels are not a contiguous suffix for "
            f"{record['sample_id']}."
        )

    keep_count = token_count + 1
    used_kept_logits = True

    try:
        outputs = model(
            **inputs,
            use_cache=False,
            logits_to_keep=keep_count,
        )
    except TypeError as error:
        if "logits_to_keep" not in str(error):
            raise

        used_kept_logits = False
        outputs = model(
            **inputs,
            use_cache=False,
        )

    logits = outputs.logits

    if logits.size(1) == keep_count:
        active_logits = logits[:, :-1, :].contiguous()
        active_labels = shifted_labels[
            :,
            -token_count:,
        ].contiguous()
    else:
        used_kept_logits = False
        shifted_logits = logits[:, :-1, :]
        active_logits = shifted_logits[valid_mask]
        active_labels = shifted_labels[valid_mask]

    active_logits = active_logits.reshape(
        -1,
        active_logits.size(-1),
    )
    active_labels = active_labels.reshape(-1)

    if active_labels.numel() != token_count:
        raise RuntimeError(
            "Target alignment mismatch: "
            f"labels={active_labels.numel()}, expected={token_count}"
        )

    loss = F.cross_entropy(
        active_logits.float(),
        active_labels,
        reduction="mean",
    )

    if not torch.isfinite(loss).item():
        raise RuntimeError(
            f"Non-finite NLL for {record['sample_id']}."
        )

    result = {
        "nll": float(loss.detach().cpu()),
        "target_tokens": token_count,
        "used_kept_logits": bool(used_kept_logits),
        "input_tokens": int(labels.size(1)),
    }

    del inputs
    del labels
    del outputs
    del logits
    del active_logits
    del active_labels

    return result


def load_model(args, adapter_path):
    compute_dtype = DTYPES[args.compute_dtype]

    processor = AutoProcessor.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        local_files_only=True,
    )

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
    )

    model_kwargs = {
        "trust_remote_code": True,
        "local_files_only": True,
        "quantization_config": quant_config,
        "torch_dtype": compute_dtype,
        "device_map": {"": 0},
        "low_cpu_mem_usage": True,
    }

    if args.attn_implementation != "none":
        model_kwargs["attn_implementation"] = (
            args.attn_implementation
        )

    base = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        **model_kwargs,
    )

    model = PeftModel.from_pretrained(
        base,
        adapter_path,
        is_trainable=False,
    )

    model.config.use_cache = False
    model.eval()

    device = next(model.parameters()).device

    return model, processor, device, compute_dtype


def evaluate_checkpoint(args, rows, checkpoint):
    run_dir = Path(args.run_dir)
    checkpoint_dir = run_dir / checkpoint
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = (
        output_dir
        / f"{args.model_tag}_{checkpoint}_gen_dev_nll_summary.json"
    )
    detail_path = (
        output_dir
        / f"{args.model_tag}_{checkpoint}_gen_dev_nll_rows.jsonl"
    )

    if args.skip_existing and summary_path.is_file():
        print(f"[SKIP EXISTING] {summary_path}", flush=True)
        return

    adapter_file = checkpoint_dir / "adapter_model.safetensors"

    if not adapter_file.is_file():
        raise FileNotFoundError(f"Missing adapter: {adapter_file}")

    print("=" * 100, flush=True)
    print(f"[MODEL] {args.model_tag}", flush=True)
    print(f"[CHECKPOINT] {checkpoint_dir}", flush=True)
    print(f"[ROWS] {len(rows)}", flush=True)
    print(f"[DTYPE] {args.compute_dtype}", flush=True)
    print(f"[MAX SIDE] {args.max_side}", flush=True)
    print("=" * 100, flush=True)

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    start_time = time.time()

    model, processor, device, compute_dtype = load_model(
        args=args,
        adapter_path=str(checkpoint_dir),
    )

    total_nll = 0.0
    total_tokens = 0
    row_nll_sum = 0.0
    kept_logits_rows = 0

    with open(detail_path, "w", encoding="utf-8") as handle:
        iterator = tqdm(
            enumerate(rows),
            total=len(rows),
            desc=f"{args.model_tag} {checkpoint}",
        )

        for row_index, row in iterator:
            record = get_gen_fields(row, row_index)

            score = sequence_nll(
                model=model,
                processor=processor,
                record=record,
                device=device,
                compute_dtype=compute_dtype,
                max_side=args.max_side,
            )

            nll = score["nll"]
            target_tokens = score["target_tokens"]

            total_nll += nll * target_tokens
            total_tokens += target_tokens
            row_nll_sum += nll
            kept_logits_rows += int(score["used_kept_logits"])

            output = {
                "model_tag": args.model_tag,
                "checkpoint": checkpoint,
                "row_index": row_index,
                "sample_id": record["sample_id"],
                **score,
            }

            handle.write(
                json.dumps(output, ensure_ascii=False) + "\n"
            )
            handle.flush()

            if (
                args.log_every > 0
                and (row_index + 1) % args.log_every == 0
            ):
                current_token_nll = total_nll / max(
                    total_tokens,
                    1,
                )
                print(
                    "[PROGRESS] "
                    f"model={args.model_tag} "
                    f"checkpoint={checkpoint} "
                    f"rows={row_index + 1}/{len(rows)} "
                    f"token_nll={current_token_nll:.8f}",
                    flush=True,
                )

    elapsed_seconds = time.time() - start_time
    token_nll = total_nll / max(total_tokens, 1)
    row_mean_nll = row_nll_sum / max(len(rows), 1)

    try:
        perplexity = math.exp(min(token_nll, 20.0))
    except OverflowError:
        perplexity = float("inf")

    summary = {
        "protocol": "additional_stage1_3am_dev_nll_v1",
        "selection_role": "stage1_checkpoint_selection",
        "selection_metric": "token_weighted_nll_lower_is_better",
        "model_tag": args.model_tag,
        "model_path": args.model_path,
        "run_dir": str(run_dir),
        "checkpoint": checkpoint,
        "checkpoint_step": int(checkpoint.split("-")[-1]),
        "adapter_path": str(checkpoint_dir),
        "gen_dev": args.gen_dev,
        "n_rows": len(rows),
        "total_target_tokens": total_tokens,
        "token_nll": token_nll,
        "row_mean_nll": row_mean_nll,
        "perplexity": perplexity,
        "kept_logits_rows": kept_logits_rows,
        "compute_dtype": args.compute_dtype,
        "max_side": args.max_side,
        "attn_implementation": args.attn_implementation,
        "elapsed_seconds": elapsed_seconds,
        "elapsed_minutes": elapsed_seconds / 60.0,
        "peak_cuda_memory_gib": (
            torch.cuda.max_memory_allocated() / (1024 ** 3)
        ),
        "detail_path": str(detail_path),
    }

    write_json(summary_path, summary)

    print("[SUMMARY]", json.dumps(summary, ensure_ascii=False))
    print("[DONE]", summary_path, flush=True)

    del model
    del processor

    gc.collect()
    torch.cuda.empty_cache()


def main():
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    rows = read_jsonl(args.gen_dev)

    if args.limit > 0:
        rows = rows[: args.limit]

    if not rows:
        raise RuntimeError("No dev rows were loaded.")

    for checkpoint in args.checkpoints:
        evaluate_checkpoint(
            args=args,
            rows=rows,
            checkpoint=checkpoint,
        )


if __name__ == "__main__":
    main()
