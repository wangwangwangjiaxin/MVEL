#!/usr/bin/env python3
import argparse
import gc
import hashlib
import importlib.util
import json
import re
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_DIR = ROOT / "data/mainbody_choice_diagnosis_v1"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def sha256_file(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import module: {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def extract_choice(text):
    if text is None:
        return None

    value = str(text).strip().upper()

    match = re.search(r"\b([AB])\b", value)
    if match:
        return match.group(1)

    match = re.search(r"([AB])", value)
    if match:
        return match.group(1)

    return None


def load_image(path: str, max_side: int):
    image = Image.open(path).convert("RGB")
    width, height = image.size
    max_dim = max(width, height)

    if max_dim > max_side:
        scale = max_side / float(max_dim)
        image = image.resize(
            (
                max(1, int(width * scale)),
                max(1, int(height * scale)),
            ),
            Image.BICUBIC,
        )

    return image


def move_inputs(inputs, device):
    moved = {}

    for key, value in inputs.items():
        if torch.is_tensor(value):
            moved[key] = value.to(device)
        else:
            moved[key] = value

    return moved


def generic_backend(model_path: str, max_side: int, max_new_tokens: int):
    from transformers import (
        AutoModelForImageTextToText,
        AutoProcessor,
        BitsAndBytesConfig,
    )

    device = torch.device("cuda:0")

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    processor = AutoProcessor.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=True,
    )

    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=True,
        quantization_config=quant_config,
        device_map={"": 0},
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    ).eval()

    def generate(row):
        image = None
        content = []

        if row.get("image_path"):
            image = load_image(row["image_path"], max_side=max_side)
            content.append({
                "type": "image",
                "image": row["image_path"],
            })

        content.append({
            "type": "text",
            "text": row["prompt"],
        })

        messages = [{
            "role": "user",
            "content": content,
        }]

        rendered = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        if image is None:
            inputs = processor(
                text=[rendered],
                padding=True,
                return_tensors="pt",
            )
        else:
            inputs = processor(
                text=[rendered],
                images=[image],
                padding=True,
                return_tensors="pt",
            )

        inputs = move_inputs(inputs, device)
        input_len = int(inputs["input_ids"].shape[1])

        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                do_sample=False,
                num_beams=1,
                max_new_tokens=max_new_tokens,
                use_cache=True,
            )

        generated_ids = output_ids[:, input_len:]

        output = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

        del image, inputs, output_ids, generated_ids
        torch.cuda.empty_cache()

        return output

    def cleanup():
        nonlocal model, processor
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()

    return generate, cleanup, {
        "backend": "generic_transformers_vlm",
        "torch_dtype": "float16",
        "weight_quantization": "4bit_nf4_double_quant",
        "max_side": max_side,
        "max_new_tokens": max_new_tokens,
    }


def gemma_backend(model_path: str, max_side: int, max_new_tokens: int):
    from transformers import (
        AutoProcessor,
        BitsAndBytesConfig,
        Gemma3ForConditionalGeneration,
    )

    device = torch.device("cuda:0")

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float32,
    )

    processor = AutoProcessor.from_pretrained(
        model_path,
        local_files_only=True,
    )

    model = Gemma3ForConditionalGeneration.from_pretrained(
        model_path,
        local_files_only=True,
        quantization_config=quant_config,
        device_map={"": 0},
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    ).eval()

    def generate(row):
        image = None
        content = []

        if row.get("image_path"):
            image = load_image(row["image_path"], max_side=max_side)
            content.append({
                "type": "image",
                "image": image,
            })

        content.append({
            "type": "text",
            "text": row["prompt"],
        })

        messages = [{
            "role": "user",
            "content": content,
        }]

        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(device)

        input_len = int(inputs["input_ids"].shape[-1])

        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                do_sample=False,
                num_beams=1,
                max_new_tokens=max_new_tokens,
                use_cache=True,
            )

        generated_ids = output_ids[0][input_len:]

        output = processor.decode(
            generated_ids,
            skip_special_tokens=True,
        ).strip()

        del image, inputs, output_ids, generated_ids
        torch.cuda.empty_cache()

        return output

    def cleanup():
        nonlocal model, processor
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()

    return generate, cleanup, {
        "backend": "gemma3_fp32compute_4bit",
        "torch_dtype": "float32",
        "bnb_4bit_compute_dtype": "float32",
        "weight_quantization": "4bit_nf4_double_quant",
        "max_side": max_side,
        "max_new_tokens": max_new_tokens,
    }


def internvl_backend(
    model_path: str,
    image_size: int,
    max_tiles: int,
    max_new_tokens: int,
):
    engine_path = (
        ROOT / "evaluate/internvl3_generation.py"
    )

    engine = load_module(
        engine_path,
        "mvel_internvl_choice_engine",
    )

    args = SimpleNamespace(
        model_path=model_path,
        adapter_path="none",
    )

    model, core_model, tokenizer, language_device, vision_param = (
        engine.load_model_and_tokenizer(args)
    )

    def generate(row):
        image_path = row.get("image_path")

        output = engine.generate_translation(
            core_model=core_model,
            tokenizer=tokenizer,
            prompt=row["prompt"],
            image_path=image_path,
            vision_param=vision_param,
            image_size=image_size,
            max_tiles=max_tiles,
            max_new_tokens=max_new_tokens,
        )

        torch.cuda.empty_cache()
        return output

    def cleanup():
        nonlocal model, core_model, tokenizer
        del model, core_model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()

    return generate, cleanup, {
        "backend": "internvl3_native_chat",
        "image_size": image_size,
        "max_tiles": max_tiles,
        "max_new_tokens": max_new_tokens,
        "weight_quantization": "4bit_nf4_double_quant",
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--backend",
        choices=["generic", "internvl", "gemma"],
        required=True,
    )
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-path", required=True)

    parser.add_argument(
        "--condition",
        choices=["correct_image", "no_image", "swapped_image"],
        required=True,
    )

    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-side", type=int, default=448)
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--max-tiles", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=4)

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    model_path = Path(args.model_path)
    output_dir = Path(args.output_dir)

    if not model_path.is_dir():
        raise FileNotFoundError(
            f"Model directory missing: {model_path}"
        )

    if output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists: {output_dir}"
        )

    input_map = {
        "correct_image": (
            PROTOCOL_DIR / "choice_correct_image_912rows.jsonl"
        ),
        "no_image": (
            PROTOCOL_DIR / "choice_no_image_912rows.jsonl"
        ),
        "swapped_image": (
            PROTOCOL_DIR / "choice_swapped_image_912rows.jsonl"
        ),
    }

    input_path = input_map[args.condition]
    manifest_path = PROTOCOL_DIR / "protocol_manifest.json"

    rows = read_jsonl(input_path)
    protocol_manifest = read_json(manifest_path)

    if len(rows) != 912:
        raise RuntimeError(
            f"Expected 912 rows, got {len(rows)}"
        )

    pair_ids = {row["pair_id"] for row in rows}

    if len(pair_ids) != 456:
        raise RuntimeError(
            f"Expected 456 pairs, got {len(pair_ids)}"
        )

    output_dir.mkdir(parents=True, exist_ok=False)

    if args.backend == "generic":
        generate, cleanup, backend_meta = generic_backend(
            model_path=str(model_path),
            max_side=args.max_side,
            max_new_tokens=args.max_new_tokens,
        )
    elif args.backend == "internvl":
        generate, cleanup, backend_meta = internvl_backend(
            model_path=str(model_path),
            image_size=args.image_size,
            max_tiles=args.max_tiles,
            max_new_tokens=args.max_new_tokens,
        )
    else:
        generate, cleanup, backend_meta = gemma_backend(
            model_path=str(model_path),
            max_side=args.max_side,
            max_new_tokens=args.max_new_tokens,
        )

    metadata = {
        "status": "running",
        "model_id": args.model_id,
        "model_path": str(model_path),
        "condition": args.condition,
        "input_path": str(input_path),
        "input_sha256": sha256_file(input_path),
        "mainbody_protocol_manifest": str(manifest_path),
        "mainbody_protocol_version": (
            protocol_manifest["mainbody_protocol_version"]
        ),
        "source_frozen_protocol_fingerprint_sha256": (
            protocol_manifest[
                "source_frozen_protocol_fingerprint_sha256"
            ]
        ),
        "n_rows": len(rows),
        "n_pairs": len(pair_ids),
        "runtime": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0),
            **backend_meta,
        },
    }

    write_json(output_dir / "metadata.json", metadata)

    prediction_path = output_dir / "choice_predictions.jsonl"

    start_time = time.time()
    ok_count = 0
    error_count = 0

    print("=" * 100)
    print("[MAINBODY CHOICE DIAGNOSIS]")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    print("=" * 100)

    try:
        with prediction_path.open("w", encoding="utf-8") as fout:
            for index, row in enumerate(rows, start=1):
                try:
                    raw_output = generate(row)
                    pred_label = extract_choice(raw_output)

                    record = dict(row)
                    record.update({
                        "raw_output": raw_output,
                        "pred_label": pred_label,
                        "is_correct": (
                            pred_label == row["gold_label"]
                            if pred_label in {"A", "B"}
                            else False
                        ),
                        "status": "ok",
                        "error": "",
                    })

                    ok_count += 1

                except Exception as exc:
                    record = dict(row)
                    record.update({
                        "raw_output": "",
                        "pred_label": None,
                        "is_correct": False,
                        "status": "error",
                        "error": (
                            f"{type(exc).__name__}: {exc}"
                        ),
                    })

                    error_count += 1
                    torch.cuda.empty_cache()
                    gc.collect()

                fout.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )
                fout.flush()

                if (
                    index == 1
                    or index % 20 == 0
                    or index == len(rows)
                ):
                    elapsed = (time.time() - start_time) / 60.0

                    print(
                        "[CHOICE] "
                        f"{index}/{len(rows)} | "
                        f"ok={ok_count} | errors={error_count} | "
                        f"last={record['pred_label']!r} | "
                        f"gold={row['gold_label']!r} | "
                        f"elapsed={elapsed:.1f} min",
                        flush=True,
                    )

    finally:
        cleanup()

    metadata["status"] = "generated"
    metadata["generated_rows"] = ok_count + error_count
    metadata["generation_ok_rows"] = ok_count
    metadata["generation_error_rows"] = error_count
    metadata["prediction_sha256"] = sha256_file(prediction_path)

    write_json(output_dir / "metadata.json", metadata)

    print("[DONE]", prediction_path)


if __name__ == "__main__":
    main()
