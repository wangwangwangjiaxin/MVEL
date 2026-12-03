#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PY = Path(sys.executable)

BASE_GENERATOR = ROOT / "evaluate/commute_generation.py"
NORMAL_SCORER = ROOT / "evaluate/commute_scoring_native.py"
SWAP_SCRIPT = ROOT / "evaluate/paired_image_swap.py"


def load_module(name: str, path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing module: {path}")
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                rows.append(json.loads(text))
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Invalid JSONL at {path}:{line_number}") from exc
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def install_beam4_generate_one(module, num_beams: int, length_penalty: float) -> None:
    if num_beams < 2:
        raise ValueError(f"num_beams must be at least 2, got {num_beams}")

    @module.torch.inference_mode()
    def beam_generate_one(
        model,
        processor,
        prompt,
        image_path,
        device,
        max_side=448,
        max_new_tokens=96,
    ):
        image = (
            module.load_image_lowmem(image_path, max_side=max_side)
            if image_path
            else None
        )

        messages = module.build_user_messages(prompt, image_path=image_path)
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

        input_length = int(inputs["input_ids"].shape[1])

        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=num_beams,
            num_return_sequences=1,
            length_penalty=length_penalty,
            early_stopping=True,
            use_cache=True,
        )

        generated_ids = output_ids[0][input_length:]
        prediction = processor.tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
        ).strip()

        del inputs, output_ids, generated_ids
        if image is not None:
            del image

        return prediction

    module.generate_one = beam_generate_one


def audit_predictions(rows: list[dict[str, Any]], expected_pairs: int = 456) -> dict[str, Any]:
    expected_rows = expected_pairs * 2
    if len(rows) != expected_rows:
        raise RuntimeError(f"Expected {expected_rows} rows, found {len(rows)}")

    pair_sides: dict[str, set[str]] = defaultdict(set)
    seen: set[tuple[str, str]] = set()
    empty: list[tuple[str, str]] = []

    for index, row in enumerate(rows):
        pair_id = str(row.get("pair_id", "")).strip()
        side = str(row.get("image_side", "")).strip()
        prediction = str(row.get("prediction", "")).strip()

        if not pair_id:
            raise RuntimeError(f"Missing pair_id at row {index}")
        if side not in {"a", "b"}:
            raise RuntimeError(f"Invalid image_side={side!r} at row {index}")

        key = (pair_id, side)
        if key in seen:
            raise RuntimeError(f"Duplicate pair-side key: {key}")
        seen.add(key)
        pair_sides[pair_id].add(side)

        if not prediction:
            empty.append(key)

    if empty:
        raise RuntimeError(f"Empty predictions: {empty[:10]}")
    if len(pair_sides) != expected_pairs:
        raise RuntimeError(f"Expected {expected_pairs} pairs, found {len(pair_sides)}")

    invalid = {
        pair_id: sorted(sides)
        for pair_id, sides in pair_sides.items()
        if sides != {"a", "b"}
    }
    if invalid:
        raise RuntimeError(f"Pairs without exactly sides a/b: {list(invalid.items())[:10]}")

    return {
        "n_rows": len(rows),
        "n_pairs": len(pair_sides),
        "empty_predictions": 0,
        "duplicate_pair_sides": 0,
        "all_pairs_have_a_b": True,
    }


def copy_rank(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"Missing official rank details: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def run_generation(args, qwen, swap_module, output_dir: Path):
    if args.condition == "normal":
        rank_path = output_dir / "commute_rank_details.json"
        pred_path = output_dir / "commute_freegen_predictions.jsonl"
        rank_input = Path(args.rank_source)
        freegen_input = Path(args.freegen_source)
        swap_manifest = None
    else:
        rank_path = output_dir / "commute_rank_paired_swap_details.json"
        pred_path = output_dir / "commute_freegen_paired_swap_predictions.jsonl"
        rank_input, freegen_input, swap_manifest = swap_module.build_paired_swap_inputs(
            rank_source=Path(args.rank_source),
            freegen_source=Path(args.freegen_source),
            output_dir=Path(args.swap_data_dir),
        )

    copy_rank(Path(args.rank_details_source), rank_path)

    if pred_path.is_file():
        print("[REUSE]", pred_path)
        predictions = read_jsonl(pred_path)
        return rank_path, pred_path, predictions, swap_manifest

    rank_rows = read_jsonl(Path(rank_input))
    freegen_rows = read_jsonl(Path(freegen_input))
    valid_pair_ids = {
        row["pair_id"]
        for row in rank_rows
        if row.get("swapped_ok", True) is True
    }

    model = None
    processor = None

    try:
        model, processor, device = qwen.load_model(
            model_path=args.model_path,
            adapter_path=args.adapter_path,
        )

        predictions = qwen.generate_commute_freegen(
            model=model,
            processor=processor,
            rows=freegen_rows,
            valid_pair_ids=valid_pair_ids,
            device=device,
            use_image=True,
            max_side=args.max_side,
            max_new_tokens=args.max_new_tokens,
        )

        write_jsonl(pred_path, predictions)
        print("[DONE]", pred_path)
    finally:
        if model is not None:
            del model
        if processor is not None:
            del processor
        gc.collect()
        if qwen.torch.cuda.is_available():
            qwen.torch.cuda.empty_cache()

    return rank_path, pred_path, predictions, swap_manifest


def score_normal(args, rank_path: Path, pred_path: Path, output_dir: Path) -> None:
    metrics_dir = output_dir / "formal_metrics"
    command = [
        str(PY),
        str(NORMAL_SCORER),
        "--method",
        args.method_name,
        "--run-name",
        args.run_name,
        "--checkpoint",
        args.checkpoint,
        "--commute-rank-details",
        str(rank_path),
        "--commute-freegen-pred",
        str(pred_path),
        "--commute-input",
        args.freegen_source,
        "--output-dir",
        str(metrics_dir),
    ]
    print("[SCORE]", " ".join(command))
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Beam-4 CoMMuTE FreeGen evaluation for Qwen3-VL-8B."
    )
    parser.add_argument("--condition", choices=["normal", "swap"], required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--method-name", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--rank-details-source", required=True)
    parser.add_argument(
        "--rank-source",
        default=str(ROOT / "data/eval_inputs/commute_rank_test.jsonl"),
    )
    parser.add_argument(
        "--freegen-source",
        default=str(ROOT / "data/eval_inputs/commute_freegen_test.jsonl"),
    )
    parser.add_argument(
        "--swap-data-dir",
        default=str(ROOT / "data/analysis_controls/commute_paired_swap_v1"),
    )
    parser.add_argument("--max-side", type=int, default=448)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--length-penalty", type=float, default=1.0)
    args = parser.parse_args()

    required_paths = [
        PY,
        BASE_GENERATOR,
        NORMAL_SCORER,
        SWAP_SCRIPT,
        Path(args.model_path),
        Path(args.adapter_path),
        Path(args.adapter_path) / "adapter_model.safetensors",
        Path(args.rank_details_source),
        Path(args.rank_source),
        Path(args.freegen_source),
    ]
    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(f"Missing required path: {path}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    qwen = load_module("mvel_beam4_langstrict_generator", BASE_GENERATOR)
    install_beam4_generate_one(
        qwen,
        num_beams=args.num_beams,
        length_penalty=args.length_penalty,
    )
    swap_module = load_module("mvel_true_swap_beam4", SWAP_SCRIPT)

    print("=" * 100)
    print("[BEAM-4 COMMUTE]")
    print("condition:", args.condition)
    print("model:", args.model_path)
    print("adapter:", args.adapter_path)
    print("output:", output_dir)
    print("do_sample: False")
    print("num_beams:", args.num_beams)
    print("length_penalty:", args.length_penalty)
    print("early_stopping: True")
    print("max_new_tokens:", args.max_new_tokens)
    print("=" * 100)

    rank_path, pred_path, predictions, swap_manifest = run_generation(
        args=args,
        qwen=qwen,
        swap_module=swap_module,
        output_dir=output_dir,
    )

    audit = audit_predictions(predictions)

    metadata = {
        "protocol": "qwen8_beam4_robustness_v1",
        "condition": args.condition,
        "method_name": args.method_name,
        "run_name": args.run_name,
        "checkpoint": args.checkpoint,
        "model_path": args.model_path,
        "adapter_path": args.adapter_path,
        "rank_details_source": args.rank_details_source,
        "rank_reused": True,
        "rank_reuse_reason": "Teacher-forced Rank is independent of FreeGen decoding.",
        "decoding": {
            "do_sample": False,
            "num_beams": args.num_beams,
            "num_return_sequences": 1,
            "length_penalty": args.length_penalty,
            "early_stopping": True,
            "max_new_tokens": args.max_new_tokens,
            "use_cache": True,
        },
        "prediction_audit": audit,
        "swap_manifest": swap_manifest,
    }
    write_json(output_dir / "metadata.json", metadata)
    write_json(output_dir / "beam4_generation_audit.json", audit)

    if args.condition == "normal":
        score_normal(args, rank_path, pred_path, output_dir)
    else:
        swap_module.score_outputs(
            rank_detail_path=rank_path,
            freegen_prediction_path=pred_path,
            output_dir=output_dir,
        )

    print("=" * 100)
    print("[COMPLETE]", output_dir)
    print(json.dumps(audit, indent=2))
    print("=" * 100)


if __name__ == "__main__":
    main()
