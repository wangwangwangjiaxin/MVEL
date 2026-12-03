#!/usr/bin/env python3
import argparse
import gc
import importlib.util
import json
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel


ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = ROOT / "train" / "internvl3_stage1.py"


def load_train_helpers():
    spec = importlib.util.spec_from_file_location(
        "internvl_train_helpers",
        TRAIN_SCRIPT,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import helper script: {TRAIN_SCRIPT}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


H = load_train_helpers()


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


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def resolve_prompt(row):
    prompt = row.get("prompt")
    if prompt:
        return prompt

    source = row.get("src_text") or row.get("source")
    target_language = row.get("target_language") or "Chinese"

    if not source:
        raise ValueError(f"Cannot infer prompt; row keys={sorted(row.keys())}")

    return H.build_translate_prompt(source, target_language)


def resolve_target(row):
    return (
        row.get("target_text")
        or row.get("target")
        or row.get("correct_translation")
    )


def resolve_image(row):
    return row.get("image_path") or row.get("image")


def normalize_prediction_record(row, prediction, index, prefix):
    output = dict(row)

    query_id = (
        output.get("query_id")
        or output.get("uid")
        or output.get("sample_id")
        or f"{prefix}_{index:06d}"
    )

    target = resolve_target(output)
    image_path = resolve_image(output)
    prompt = resolve_prompt(output)

    output["query_id"] = query_id
    output["prompt"] = prompt
    output["prediction"] = prediction
    output["pred"] = prediction
    output["pred_text"] = prediction

    if target is not None:
        output["target_text"] = target
        output["reference"] = target

    if image_path is not None:
        output["image_path"] = image_path

    return output


def load_model_and_tokenizer(args):
    print(f"[INFO] loading tokenizer: {args.model_path}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        use_fast=False,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    print("[INFO] loading InternVL3 in 4-bit")

    base_model = AutoModel.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map="auto",
    )

    base_model.config.use_cache = False

    if hasattr(base_model, "language_model"):
        base_model.language_model.config.use_cache = False

    if args.adapter_path != "none":
        adapter = Path(args.adapter_path)

        if not adapter.is_dir():
            raise FileNotFoundError(f"Adapter directory missing: {adapter}")

        if not (adapter / "adapter_config.json").exists():
            raise FileNotFoundError(
                f"adapter_config.json missing in: {adapter}"
            )

        print(f"[INFO] loading adapter: {adapter}")

        model = PeftModel.from_pretrained(
            base_model,
            str(adapter),
            is_trainable=False,
        )
    else:
        model = base_model

    model.eval()

    core_model = H.get_core_model(model)
    core_model.eval()

    image_token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")

    if image_token_id is None:
        raise RuntimeError("Cannot resolve InternVL <IMG_CONTEXT> token.")

    if (
        tokenizer.unk_token_id is not None
        and image_token_id == tokenizer.unk_token_id
    ):
        raise RuntimeError(
            "<IMG_CONTEXT> resolves to unk_token_id; "
            "tokenizer and model are inconsistent."
        )

    core_model.img_context_token_id = image_token_id

    language_device = next(
        core_model.language_model.get_input_embeddings().parameters()
    ).device

    vision_param = next(core_model.vision_model.parameters())

    print(f"[INFO] language_device={language_device}")
    print(f"[INFO] vision_device={vision_param.device}")
    print(f"[INFO] vision_dtype={vision_param.dtype}")
    print(f"[INFO] img_context_token_id={image_token_id}")
    print(f"[INFO] num_image_token={core_model.num_image_token}")

    return model, core_model, tokenizer, language_device, vision_param


def load_pixels(image_path, vision_param, image_size, max_tiles):
    pixels = H.load_pixel_values(
        image_path=image_path,
        image_size=image_size,
        max_tiles=max_tiles,
    )

    return pixels.to(
        device=vision_param.device,
        dtype=vision_param.dtype,
    )


@torch.inference_mode()
def candidate_nll(
    model,
    core_model,
    tokenizer,
    language_device,
    vision_param,
    prompt,
    target,
    image_path,
    image_size,
    max_tiles,
):
    prepared = H.prepare_nll_inputs(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        target=target,
        image_path=image_path,
        device=language_device,
        image_size=image_size,
        max_tiles=max_tiles,
    )

    if prepared["pixel_values"] is not None:
        prepared["pixel_values"] = prepared["pixel_values"].to(
            device=vision_param.device,
            dtype=vision_param.dtype,
        )

        outputs = model(
            pixel_values=prepared["pixel_values"],
            input_ids=prepared["input_ids"],
            attention_mask=prepared["attention_mask"],
            image_flags=prepared["image_flags"],
            labels=prepared["labels"],
            use_cache=False,
            return_dict=True,
        )
    else:
        outputs = core_model.language_model(
            input_ids=prepared["input_ids"],
            attention_mask=prepared["attention_mask"],
            labels=prepared["labels"],
            use_cache=False,
            return_dict=True,
        )

    if outputs.loss is None:
        raise RuntimeError("Candidate NLL forward returned loss=None.")

    value = float(outputs.loss.detach().cpu())

    del prepared, outputs
    return value


@torch.inference_mode()
def generate_translation(
    core_model,
    tokenizer,
    prompt,
    image_path,
    vision_param,
    image_size,
    max_tiles,
    max_new_tokens,
):
    generation_config = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
    }

    if image_path is None:
        response = core_model.chat(
            tokenizer=tokenizer,
            pixel_values=None,
            question=prompt,
            generation_config=generation_config,
            history=None,
            return_history=False,
        )
    else:
        pixels = load_pixels(
            image_path=image_path,
            vision_param=vision_param,
            image_size=image_size,
            max_tiles=max_tiles,
        )

        response = core_model.chat(
            tokenizer=tokenizer,
            pixel_values=pixels,
            question=prompt,
            generation_config=generation_config,
            history=None,
            return_history=False,
        )

        del pixels

    if not isinstance(response, str):
        response = str(response)

    return response.strip()


def parse_bool(value):
    """Parse bool / numeric / string flags without treating 'False' as True."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if value is None:
        return True
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"true", "1", "yes", "y", "t"}:
            return True
        if v in {"false", "0", "no", "n", "f", ""}:
            return False
    raise ValueError(f"Unsupported boolean value: {value!r}")


def rank_commute(
    rows,
    model,
    core_model,
    tokenizer,
    language_device,
    vision_param,
    use_image,
    image_size,
    max_tiles,
):
    details = []

    for pair in tqdm(rows, desc="CoMMuTE rank"):
        prompt = H.build_translate_prompt(
            pair["src_text"],
            pair["target_language"],
        )

        image_a = pair["image_a"] if use_image else None
        image_b = pair["image_b"] if use_image else None

        nll_pos_a = candidate_nll(
            model, core_model, tokenizer, language_device, vision_param,
            prompt, pair["correct_a"], image_a, image_size, max_tiles,
        )
        nll_neg_a = candidate_nll(
            model, core_model, tokenizer, language_device, vision_param,
            prompt, pair["incorrect_a"], image_a, image_size, max_tiles,
        )
        nll_pos_b = candidate_nll(
            model, core_model, tokenizer, language_device, vision_param,
            prompt, pair["correct_b"], image_b, image_size, max_tiles,
        )
        nll_neg_b = candidate_nll(
            model, core_model, tokenizer, language_device, vision_param,
            prompt, pair["incorrect_b"], image_b, image_size, max_tiles,
        )

        ok_a = bool(nll_pos_a < nll_neg_a)
        ok_b = bool(nll_pos_b < nll_neg_b)

        pred_a = "cand_a" if ok_a else "cand_b"
        pred_b = "cand_b" if ok_b else "cand_a"

        margin_a = nll_neg_a - nll_pos_a
        margin_b = nll_neg_b - nll_pos_b

        details.append({
            "pair_id": pair["pair_id"],
            "lang": pair.get("lang"),
            "swapped_ok": parse_bool(pair.get("swapped_ok", True)),
            "pred_a": pred_a,
            "pred_b": pred_b,
            "ok_a": ok_a,
            "ok_b": ok_b,
            "ESCA": bool(ok_a and ok_b),
            "Switch": bool(pred_a != pred_b),
            "nll_pos_a": nll_pos_a,
            "nll_neg_a": nll_neg_a,
            "nll_pos_b": nll_pos_b,
            "nll_neg_b": nll_neg_b,
            "nll_correct_a": nll_pos_a,
            "nll_incorrect_a": nll_neg_a,
            "nll_correct_b": nll_pos_b,
            "nll_incorrect_b": nll_neg_b,
            "margin_a": margin_a,
            "margin_b": margin_b,
            "src_text": pair["src_text"],
            "target_language": pair["target_language"],
        })

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return details


def free_generate(
    rows,
    name,
    core_model,
    tokenizer,
    vision_param,
    use_image,
    image_size,
    max_tiles,
    max_new_tokens,
):
    predictions = []

    for index, row in enumerate(tqdm(rows, desc=name)):
        prompt = resolve_prompt(row)
        image_path = resolve_image(row) if use_image else None

        prediction = generate_translation(
            core_model=core_model,
            tokenizer=tokenizer,
            prompt=prompt,
            image_path=image_path,
            vision_param=vision_param,
            image_size=image_size,
            max_tiles=max_tiles,
            max_new_tokens=max_new_tokens,
        )

        predictions.append(
            normalize_prediction_record(
                row=row,
                prediction=prediction,
                index=index,
                prefix=name.replace(" ", "_"),
            )
        )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return predictions


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--model-path",
        default="/path/to/models/InternVL3-8B",
    )
    ap.add_argument(
        "--adapter-path",
        default="none",
        help="Adapter directory, or literal string none.",
    )

    ap.add_argument("--method-name", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--output-dir", required=True)

    ap.add_argument(
        "--input-mode",
        choices=["text", "image"],
        required=True,
    )

    ap.add_argument(
        "--commute-rank",
        default="data/eval_inputs/commute_rank_test.jsonl",
    )
    ap.add_argument(
        "--commute-freegen",
        default="data/eval_inputs/commute_freegen_test.jsonl",
    )
    ap.add_argument(
        "--threeam-test",
        default="data/protocol_v1/3am_test_lgen.jsonl",
    )
    ap.add_argument(
        "--multi30k-de",
        default="data/eval_inputs/multi30k_de_test.jsonl",
    )
    ap.add_argument(
        "--multi30k-fr",
        default="data/eval_inputs/multi30k_fr_test.jsonl",
    )
    ap.add_argument(
        "--multi30k-cs",
        default="data/eval_inputs/multi30k_cs_test.jsonl",
    )

    ap.add_argument("--image-size", type=int, default=448)
    ap.add_argument("--max-tiles", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument(
        "--debug-limit",
        type=int,
        default=0,
        help="For smoke tests only; 0 means full evaluation.",
    )

    args = ap.parse_args()

    if args.max_tiles != 1:
        raise ValueError(
            "Formal InternVL transfer protocol fixes --max-tiles 1."
        )

    output_dir = Path(args.output_dir)

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    commute_rank = read_jsonl(args.commute_rank)
    commute_freegen = read_jsonl(args.commute_freegen)
    threeam = read_jsonl(args.threeam_test)
    multi30k_de = read_jsonl(args.multi30k_de)
    multi30k_fr = read_jsonl(args.multi30k_fr)
    multi30k_cs = read_jsonl(args.multi30k_cs)

    if args.debug_limit > 0:
        commute_rank = commute_rank[:args.debug_limit]
        commute_freegen = commute_freegen[:args.debug_limit]
        threeam = threeam[:args.debug_limit]
        multi30k_de = multi30k_de[:args.debug_limit]
        multi30k_fr = multi30k_fr[:args.debug_limit]
        multi30k_cs = multi30k_cs[:args.debug_limit]

    use_image = args.input_mode == "image"

    metadata = {
        "method_name": args.method_name,
        "run_name": args.run_name,
        "checkpoint": args.checkpoint,
        "model_path": args.model_path,
        "adapter_path": args.adapter_path,
        "input_mode": args.input_mode,
        "use_image": use_image,
        "image_size": args.image_size,
        "max_tiles": args.max_tiles,
        "max_new_tokens": args.max_new_tokens,
        "dataset_sizes": {
            "commute_rank_raw_pairs": len(commute_rank),
            "commute_freegen_raw_rows": len(commute_freegen),
            "threeam_rows": len(threeam),
            "multi30k_de_rows": len(multi30k_de),
            "multi30k_fr_rows": len(multi30k_fr),
            "multi30k_cs_rows": len(multi30k_cs),
        },
    }

    print("=" * 100)
    print("[FINAL TEST GENERATION]")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    print("=" * 100)

    write_json(output_dir / "run_meta.json", metadata)

    model, core_model, tokenizer, language_device, vision_param = (
        load_model_and_tokenizer(args)
    )

    rank_details = rank_commute(
        rows=commute_rank,
        model=model,
        core_model=core_model,
        tokenizer=tokenizer,
        language_device=language_device,
        vision_param=vision_param,
        use_image=use_image,
        image_size=args.image_size,
        max_tiles=args.max_tiles,
    )

    commute_predictions = free_generate(
        rows=commute_freegen,
        name="CoMMuTE freegen",
        core_model=core_model,
        tokenizer=tokenizer,
        vision_param=vision_param,
        use_image=use_image,
        image_size=args.image_size,
        max_tiles=args.max_tiles,
        max_new_tokens=args.max_new_tokens,
    )

    threeam_predictions = free_generate(
        rows=threeam,
        name="3AM-test",
        core_model=core_model,
        tokenizer=tokenizer,
        vision_param=vision_param,
        use_image=use_image,
        image_size=args.image_size,
        max_tiles=args.max_tiles,
        max_new_tokens=args.max_new_tokens,
    )

    multi30k_de_predictions = free_generate(
        rows=multi30k_de,
        name="Multi30K-de",
        core_model=core_model,
        tokenizer=tokenizer,
        vision_param=vision_param,
        use_image=use_image,
        image_size=args.image_size,
        max_tiles=args.max_tiles,
        max_new_tokens=args.max_new_tokens,
    )

    multi30k_fr_predictions = free_generate(
        rows=multi30k_fr,
        name="Multi30K-fr",
        core_model=core_model,
        tokenizer=tokenizer,
        vision_param=vision_param,
        use_image=use_image,
        image_size=args.image_size,
        max_tiles=args.max_tiles,
        max_new_tokens=args.max_new_tokens,
    )

    multi30k_cs_predictions = free_generate(
        rows=multi30k_cs,
        name="Multi30K-cs",
        core_model=core_model,
        tokenizer=tokenizer,
        vision_param=vision_param,
        use_image=use_image,
        image_size=args.image_size,
        max_tiles=args.max_tiles,
        max_new_tokens=args.max_new_tokens,
    )

    write_json(output_dir / "commute_rank_details.json", rank_details)
    write_jsonl(
        output_dir / "commute_freegen_predictions.jsonl",
        commute_predictions,
    )
    write_jsonl(
        output_dir / "threeam_predictions.jsonl",
        threeam_predictions,
    )
    write_jsonl(
        output_dir / "multi30k_de_predictions.jsonl",
        multi30k_de_predictions,
    )
    write_jsonl(
        output_dir / "multi30k_fr_predictions.jsonl",
        multi30k_fr_predictions,
    )
    write_jsonl(
        output_dir / "multi30k_cs_predictions.jsonl",
        multi30k_cs_predictions,
    )

    for filename in [
        "commute_rank_details.json",
        "commute_freegen_predictions.jsonl",
        "threeam_predictions.jsonl",
        "multi30k_de_predictions.jsonl",
        "multi30k_fr_predictions.jsonl",
        "multi30k_cs_predictions.jsonl",
    ]:
        print(f"[DONE] {output_dir / filename}")

    del model, core_model, tokenizer
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
