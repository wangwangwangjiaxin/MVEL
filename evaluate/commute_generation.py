#!/usr/bin/env python3
import argparse
import gc
import json
from collections import defaultdict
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
from peft import PeftModel


LANG_TO_NAME = {
    "zh": "Chinese",
    "de": "German",
    "fr": "French",
    "cs": "Czech",
}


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
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_image_lowmem(path, max_side=448):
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


def build_prompt(src_text, target_language):
    target_language = str(target_language)
    tl = target_language.lower()

    if tl in {"fr", "french"}:
        return (
            "Traduisez la phrase anglaise suivante en français.\n"
            "Répondez uniquement en français. Les caractères chinois sont interdits.\n"
            "Ne donnez aucune explication. Ne répétez pas la phrase anglaise.\n\n"
            "Exemple:\n"
            "English sentence: The dog is running.\n"
            "French translation: Le chien court.\n\n"
            "Maintenant, traduisez cette phrase.\n"
            f"English sentence: {src_text}\n"
            "French translation:"
        )

    if tl in {"de", "german"}:
        return (
            "Übersetzen Sie den folgenden englischen Satz ins Deutsche.\n"
            "Antworten Sie ausschließlich auf Deutsch. Chinesische Zeichen sind verboten.\n"
            "Geben Sie keine Erklärung. Wiederholen Sie den englischen Satz nicht.\n\n"
            "Beispiel:\n"
            "English sentence: The dog is running.\n"
            "German translation: Der Hund rennt.\n\n"
            "Jetzt übersetzen Sie diesen Satz.\n"
            f"English sentence: {src_text}\n"
            "German translation:"
        )

    if tl in {"cs", "czech"}:
        return (
            "Přeložte následující anglickou větu do češtiny.\n"
            "Odpovězte pouze česky. Čínské znaky jsou zakázány.\n"
            "Nepřidávejte žádné vysvětlení. Neopakujte anglickou větu.\n\n"
            "Příklad:\n"
            "English sentence: The dog is running.\n"
            "Czech translation: Pes běží.\n\n"
            "Nyní přeložte tuto větu.\n"
            f"English sentence: {src_text}\n"
            "Czech translation:"
        )

    if tl in {"zh", "chinese"}:
        return (
            "Translate the English sentence into Simplified Chinese.\n"
            "Output Simplified Chinese only. Do not explain.\n\n"
            f"English sentence: {src_text}\n"
            "Chinese translation:"
        )

    return (
        f"Translate the English sentence into {target_language}.\n"
        f"Output {target_language} only. Do not output Chinese unless the target language is Chinese.\n"
        "Do not explain. Output only the translation.\n\n"
        f"English sentence: {src_text}\n"
        f"{target_language} translation:"
    )

def build_user_messages(prompt, image_path=None):
    content = []
    if image_path:
        content.append({"type": "image", "image": image_path})
    content.append({"type": "text", "text": prompt})
    return [{"role": "user", "content": content}]


def build_full_messages(prompt, target, image_path=None):
    messages = build_user_messages(prompt, image_path=image_path)
    messages.append({
        "role": "assistant",
        "content": [
            {"type": "text", "text": target},
        ],
    })
    return messages


def prepare_inputs_and_labels(
    processor,
    prompt,
    target,
    image_path,
    device,
    max_side=448,
):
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
    full_inputs = {
        key: value.to(device) if hasattr(value, "to") else value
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

    outputs = model(**inputs)
    logits = outputs.logits
    labels = inputs["labels"]

    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    vocab_size = shift_logits.size(-1)

    losses = F.cross_entropy(
        shift_logits.view(-1, vocab_size),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="none",
    )

    valid = shift_labels.view(-1) != -100

    if valid.sum().item() == 0:
        nll = float("nan")
        token_count = 0
    else:
        nll = float(losses[valid].mean().detach().cpu())
        token_count = int(valid.sum().item())

    del inputs, outputs, logits, labels, shift_logits, shift_labels, losses

    return nll, token_count


def load_model(model_path, adapter_path=None):
    processor = AutoProcessor.from_pretrained(
        model_path,
        trust_remote_code=True,
    )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    # CUDA_VISIBLE_DEVICES 已经在 shell 中指定。
    # 这里的 0 表示当前进程可见的那一张逻辑 GPU。
    base = AutoModelForImageTextToText.from_pretrained(
        model_path,
        trust_remote_code=True,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
    )

    if adapter_path:
        model = PeftModel.from_pretrained(base, adapter_path)
    else:
        model = base

    model.eval()
    device = next(model.parameters()).device

    return model, processor, device


@torch.inference_mode()
def generate_one(
    model,
    processor,
    prompt,
    image_path,
    device,
    max_side=448,
    max_new_tokens=96,
):
    image = load_image_lowmem(image_path, max_side=max_side) if image_path else None

    messages = build_user_messages(prompt, image_path=image_path)

    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    if image is not None:
        inputs = processor(
            text=[text],
            images=[image],
            padding=True,
            return_tensors="pt",
        )
    else:
        inputs = processor(
            text=[text],
            padding=True,
            return_tensors="pt",
        )

    inputs = {
        key: value.to(device) if hasattr(value, "to") else value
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

    generated_ids = output_ids[0][input_len:]
    prediction = processor.tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
    ).strip()

    del inputs, output_ids, generated_ids
    if image is not None:
        del image

    return prediction


def resolve_target_language(row, fallback_lang=None):
    if row.get("target_language"):
        return row["target_language"]

    lang = row.get("lang") or fallback_lang or ""
    return LANG_TO_NAME.get(lang, lang)


def resolve_prompt(row, source, fallback_lang=None):
    if False and row.get("prompt"):
        return row["prompt"]

    target_language = resolve_target_language(row, fallback_lang)
    return build_prompt(source, target_language)


def evaluate_commute_rank(
    model,
    processor,
    rows,
    device,
    use_image,
    max_side,
):
    details = []

    for row in tqdm(rows, desc="CoMMuTE rank"):
        if row.get("swapped_ok", True) is not True:
            continue

        source = row["src_text"]
        target_language = resolve_target_language(row, row.get("lang"))
        prompt = build_prompt(source, target_language)

        image_a = row["image_a"] if use_image else None
        image_b = row["image_b"] if use_image else None

        nll_pos_a, _ = sequence_nll(
            model,
            processor,
            prompt,
            row["correct_a"],
            image_a,
            device,
            max_side,
        )
        nll_neg_a, _ = sequence_nll(
            model,
            processor,
            prompt,
            row["incorrect_a"],
            image_a,
            device,
            max_side,
        )

        nll_pos_b, _ = sequence_nll(
            model,
            processor,
            prompt,
            row["correct_b"],
            image_b,
            device,
            max_side,
        )
        nll_neg_b, _ = sequence_nll(
            model,
            processor,
            prompt,
            row["incorrect_b"],
            image_b,
            device,
            max_side,
        )

        ok_a = nll_pos_a < nll_neg_a
        ok_b = nll_pos_b < nll_neg_b

        pred_a = "cand_a" if ok_a else "cand_b"
        pred_b = "cand_b" if ok_b else "cand_a"

        details.append({
            "pair_id": row["pair_id"],
            "lang": row.get("lang"),
            "src_text": source,
            "image_used": bool(use_image),
            "pred_a": pred_a,
            "pred_b": pred_b,
            "ok_a": bool(ok_a),
            "ok_b": bool(ok_b),
            "ESCA": bool(ok_a and ok_b),
            "Switch": bool(pred_a != pred_b),
            "nll_pos_a": nll_pos_a,
            "nll_neg_a": nll_neg_a,
            "nll_pos_b": nll_pos_b,
            "nll_neg_b": nll_neg_b,
            "margin_a": nll_neg_a - nll_pos_a,
            "margin_b": nll_neg_b - nll_pos_b,
        })

    row_correct = sum(int(x["ok_a"]) + int(x["ok_b"]) for x in details)
    row_total = len(details) * 2
    margins = [
        margin
        for x in details
        for margin in [x["margin_a"], x["margin_b"]]
    ]

    summary = {
        "n_pairs": len(details),
        "n_rows": row_total,
        "RowAcc": row_correct / max(row_total, 1),
        "ESCA": sum(int(x["ESCA"]) for x in details) / max(len(details), 1),
        "Switch": sum(int(x["Switch"]) for x in details) / max(len(details), 1),
        "Margin": sum(margins) / max(len(margins), 1),
    }

    return summary, details


def generate_commute_freegen(
    model,
    processor,
    rows,
    valid_pair_ids,
    device,
    use_image,
    max_side,
    max_new_tokens,
):
    predictions = []

    filtered_rows = [
        row
        for row in rows
        if row.get("pair_id") in valid_pair_ids
    ]

    for row in tqdm(filtered_rows, desc="CoMMuTE freegen"):
        source = row["src_text"]
        prompt = resolve_prompt(row, source, row.get("lang"))
        image_path = row.get("image_path") if use_image else None

        prediction = generate_one(
            model=model,
            processor=processor,
            prompt=prompt,
            image_path=image_path,
            device=device,
            max_side=max_side,
            max_new_tokens=max_new_tokens,
        )

        output = dict(row)
        output["reference"] = row["correct_translation"]
        output["prediction"] = prediction
        output["image_used"] = bool(use_image)

        predictions.append(output)

    return predictions


def generate_translation_dataset(
    model,
    processor,
    rows,
    dataset_name,
    default_lang,
    device,
    use_image,
    max_side,
    max_new_tokens,
):
    predictions = []

    for index, row in enumerate(tqdm(rows, desc=dataset_name)):
        source = row.get("src_text") or row.get("source")
        reference = row.get("target_text") or row.get("target") or row.get("reference")

        if not source:
            raise ValueError(f"{dataset_name}: missing source at row {index}")
        if reference is None:
            raise ValueError(f"{dataset_name}: missing reference at row {index}")

        lang = row.get("lang") or default_lang
        target_language = resolve_target_language(row, lang)
        prompt = build_prompt(source, target_language)

        original_image = row.get("image_path") or row.get("image")
        image_path = original_image if use_image else None

        prediction = generate_one(
            model=model,
            processor=processor,
            prompt=prompt,
            image_path=image_path,
            device=device,
            max_side=max_side,
            max_new_tokens=max_new_tokens,
        )

        predictions.append({
            "dataset": dataset_name,
            "query_id": (
                row.get("query_id")
                or row.get("uid")
                or row.get("sample_id")
                or f"{dataset_name}_{index}"
            ),
            "lang": lang,
            "target_language": target_language,
            "source": source,
            "reference": reference,
            "image_path": original_image,
            "image_used": bool(use_image),
            "prediction": prediction,
        })

    return predictions


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--model-path",
        default="/path/to/models/Qwen3-VL-4B",
    )
    ap.add_argument("--adapter-path", default="")
    ap.add_argument("--method-name", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--output-dir", required=True)

    ap.add_argument("--use-image", action="store_true")
    ap.add_argument("--max-side", type=int, default=448)
    ap.add_argument("--max-new-tokens", type=int, default=96)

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

    args = ap.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    adapter_path = args.adapter_path.strip() or None

    commute_rank_rows = read_jsonl(args.commute_rank)
    commute_freegen_rows = read_jsonl(args.commute_freegen)
    threeam_rows = read_jsonl(args.threeam_test)
    multi30k_de_rows = read_jsonl(args.multi30k_de)
    multi30k_fr_rows = read_jsonl(args.multi30k_fr)
    multi30k_cs_rows = read_jsonl(args.multi30k_cs)

    metadata = {
        "method_name": args.method_name,
        "run_name": args.run_name,
        "checkpoint": args.checkpoint,
        "model_path": args.model_path,
        "adapter_path": adapter_path,
        "use_image": bool(args.use_image),
        "max_side": args.max_side,
        "max_new_tokens": args.max_new_tokens,
        "dataset_sizes": {
            "commute_rank_raw_pairs": len(commute_rank_rows),
            "commute_freegen_raw_rows": len(commute_freegen_rows),
            "3am_test_rows": len(threeam_rows),
            "multi30k_de_rows": len(multi30k_de_rows),
            "multi30k_fr_rows": len(multi30k_fr_rows),
            "multi30k_cs_rows": len(multi30k_cs_rows),
        },
    }

    write_json(output_dir / "metadata.json", metadata)

    print("=" * 100)
    print("[FINAL TEST GENERATION]")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    print("=" * 100)

    model, processor, device = load_model(
        model_path=args.model_path,
        adapter_path=adapter_path,
    )

    commute_rank_summary, commute_rank_details = evaluate_commute_rank(
        model=model,
        processor=processor,
        rows=commute_rank_rows,
        device=device,
        use_image=args.use_image,
        max_side=args.max_side,
    )

    valid_pair_ids = {
        row["pair_id"]
        for row in commute_rank_rows
        if row.get("swapped_ok", True) is True
    }

    commute_freegen_predictions = generate_commute_freegen(
        model=model,
        processor=processor,
        rows=commute_freegen_rows,
        valid_pair_ids=valid_pair_ids,
        device=device,
        use_image=args.use_image,
        max_side=args.max_side,
        max_new_tokens=args.max_new_tokens,
    )

    threeam_predictions = generate_translation_dataset(
        model=model,
        processor=processor,
        rows=threeam_rows,
        dataset_name="3AM-test",
        default_lang="zh",
        device=device,
        use_image=args.use_image,
        max_side=args.max_side,
        max_new_tokens=args.max_new_tokens,
    )

    multi30k_de_predictions = generate_translation_dataset(
        model=model,
        processor=processor,
        rows=multi30k_de_rows,
        dataset_name="Multi30K-de",
        default_lang="de",
        device=device,
        use_image=args.use_image,
        max_side=args.max_side,
        max_new_tokens=args.max_new_tokens,
    )

    multi30k_fr_predictions = generate_translation_dataset(
        model=model,
        processor=processor,
        rows=multi30k_fr_rows,
        dataset_name="Multi30K-fr",
        default_lang="fr",
        device=device,
        use_image=args.use_image,
        max_side=args.max_side,
        max_new_tokens=args.max_new_tokens,
    )

    multi30k_cs_predictions = generate_translation_dataset(
        model=model,
        processor=processor,
        rows=multi30k_cs_rows,
        dataset_name="Multi30K-cs",
        default_lang="cs",
        device=device,
        use_image=args.use_image,
        max_side=args.max_side,
        max_new_tokens=args.max_new_tokens,
    )

    write_json(
        output_dir / "commute_rank_details.json",
        {
            "summary": commute_rank_summary,
            "details": commute_rank_details,
        },
    )

    write_jsonl(
        output_dir / "commute_freegen_predictions.jsonl",
        commute_freegen_predictions,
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

    print("[DONE]", output_dir / "commute_rank_details.json")
    print("[DONE]", output_dir / "commute_freegen_predictions.jsonl")
    print("[DONE]", output_dir / "threeam_predictions.jsonl")
    print("[DONE]", output_dir / "multi30k_de_predictions.jsonl")
    print("[DONE]", output_dir / "multi30k_fr_predictions.jsonl")
    print("[DONE]", output_dir / "multi30k_cs_predictions.jsonl")

    del model, processor
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
