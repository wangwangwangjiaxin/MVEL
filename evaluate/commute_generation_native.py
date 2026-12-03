#!/usr/bin/env python3

import argparse
import gc
import importlib.util
import json
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
BASE_GENERATOR = (
    ROOT / "evaluate/commute_generation.py"
)


def load_base_module():
    if not BASE_GENERATOR.is_file():
        raise FileNotFoundError(
            f"Missing base generator: {BASE_GENERATOR}"
        )

    spec = importlib.util.spec_from_file_location(
        "mvel_generator_langstrict_v3",
        BASE_GENERATOR,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Cannot import base generator: {BASE_GENERATOR}"
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(
        description=(
            "CoMMuTE-only Rank and FreeGen generation using the "
            "existing Qwen langstrict-v3 implementation."
        )
    )

    parser.add_argument("--model-path", required=True)
    parser.add_argument("--adapter-path", required=True)

    parser.add_argument("--method-name", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--checkpoint", default="checkpoint-800")

    parser.add_argument("--output-dir", required=True)

    parser.add_argument(
        "--commute-rank",
        default=str(
            ROOT / "data/eval_inputs/commute_rank_test.jsonl"
        ),
    )
    parser.add_argument(
        "--commute-freegen",
        default=str(
            ROOT / "data/eval_inputs/commute_freegen_test.jsonl"
        ),
    )

    parser.add_argument("--use-image", action="store_true")
    parser.add_argument("--max-side", type=int, default=448)
    parser.add_argument("--max-new-tokens", type=int, default=96)

    args = parser.parse_args()

    base = load_base_module()

    model_path = Path(args.model_path)
    adapter_path = Path(args.adapter_path)
    output_dir = Path(args.output_dir)
    commute_rank_path = Path(args.commute_rank)
    commute_freegen_path = Path(args.commute_freegen)

    if not model_path.is_dir():
        raise FileNotFoundError(
            f"Model directory does not exist: {model_path}"
        )

    if not adapter_path.is_dir():
        raise FileNotFoundError(
            f"Adapter directory does not exist: {adapter_path}"
        )

    if not (
        adapter_path / "adapter_model.safetensors"
    ).is_file():
        raise FileNotFoundError(
            "Missing adapter weights: "
            f"{adapter_path / 'adapter_model.safetensors'}"
        )

    if not (
        adapter_path / "adapter_config.json"
    ).is_file():
        raise FileNotFoundError(
            "Missing adapter config: "
            f"{adapter_path / 'adapter_config.json'}"
        )

    if not commute_rank_path.is_file():
        raise FileNotFoundError(
            f"Missing CoMMuTE Rank input: {commute_rank_path}"
        )

    if not commute_freegen_path.is_file():
        raise FileNotFoundError(
            f"Missing CoMMuTE FreeGen input: {commute_freegen_path}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    commute_rank_rows = base.read_jsonl(commute_rank_path)
    commute_freegen_rows = base.read_jsonl(
        commute_freegen_path
    )

    valid_pair_ids = {
        str(row["pair_id"])
        for row in commute_rank_rows
        if row.get("swapped_ok", True) is True
    }

    filtered_freegen_rows = [
        row
        for row in commute_freegen_rows
        if str(row.get("pair_id")) in valid_pair_ids
    ]

    expected_rank_pairs = 456
    expected_freegen_rows = 912

    if len(valid_pair_ids) != expected_rank_pairs:
        raise RuntimeError(
            "Unexpected number of valid CoMMuTE pairs: "
            f"{len(valid_pair_ids)}; expected {expected_rank_pairs}"
        )

    if len(filtered_freegen_rows) != expected_freegen_rows:
        raise RuntimeError(
            "Unexpected number of CoMMuTE FreeGen rows: "
            f"{len(filtered_freegen_rows)}; "
            f"expected {expected_freegen_rows}"
        )

    metadata = {
        "protocol": "commute_only_langstrict_v3",
        "method_name": args.method_name,
        "run_name": args.run_name,
        "checkpoint": args.checkpoint,
        "model_path": str(model_path),
        "adapter_path": str(adapter_path),
        "use_image": bool(args.use_image),
        "max_side": args.max_side,
        "max_new_tokens": args.max_new_tokens,
        "datasets": [
            "CoMMuTE-rank",
            "CoMMuTE-freegen",
        ],
        "dataset_sizes": {
            "commute_rank_raw_pairs": len(
                commute_rank_rows
            ),
            "commute_rank_valid_pairs": len(
                valid_pair_ids
            ),
            "commute_rank_rows": (
                2 * len(valid_pair_ids)
            ),
            "commute_freegen_rows": len(
                filtered_freegen_rows
            ),
        },
    }

    base.write_json(
        output_dir / "metadata.json",
        metadata,
    )

    print("=" * 100)
    print("[COMMUTE-ONLY LANGSTRICT-V3 GENERATION]")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    print("=" * 100)

    model = None
    processor = None

    try:
        model, processor, device = base.load_model(
            model_path=str(model_path),
            adapter_path=str(adapter_path),
        )

        rank_summary, rank_details = (
            base.evaluate_commute_rank(
                model=model,
                processor=processor,
                rows=commute_rank_rows,
                device=device,
                use_image=args.use_image,
                max_side=args.max_side,
            )
        )

        freegen_predictions = (
            base.generate_commute_freegen(
                model=model,
                processor=processor,
                rows=filtered_freegen_rows,
                valid_pair_ids=valid_pair_ids,
                device=device,
                use_image=args.use_image,
                max_side=args.max_side,
                max_new_tokens=args.max_new_tokens,
            )
        )

        if len(rank_details) != expected_rank_pairs:
            raise RuntimeError(
                "Rank generation produced an unexpected "
                f"number of pairs: {len(rank_details)}"
            )

        if len(freegen_predictions) != expected_freegen_rows:
            raise RuntimeError(
                "FreeGen generation produced an unexpected "
                f"number of rows: {len(freegen_predictions)}"
            )

        base.write_json(
            output_dir / "commute_rank_details.json",
            {
                "summary": rank_summary,
                "details": rank_details,
            },
        )

        base.write_jsonl(
            output_dir
            / "commute_freegen_predictions.jsonl",
            freegen_predictions,
        )

        print(
            "[DONE]",
            output_dir / "commute_rank_details.json",
        )
        print(
            "[DONE]",
            output_dir
            / "commute_freegen_predictions.jsonl",
        )

        print(
            json.dumps(
                {
                    "rank_pairs": len(rank_details),
                    "freegen_rows": len(
                        freegen_predictions
                    ),
                },
                indent=2,
            )
        )

    finally:
        if model is not None:
            del model

        if processor is not None:
            del processor

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
