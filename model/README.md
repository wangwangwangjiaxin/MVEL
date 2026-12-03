# Models and checkpoints

Base-model weights, trained LoRA adapters, and checkpoints are not included. Obtain the model families from their official release channels and comply with their respective licenses.

The experiments use Qwen3-VL-4B/8B, InternVL3-8B, Aya-Vision-8B, and Gemma-3-12B-IT. Selected Stage-I checkpoints and Stage-II settings are recorded in `configs/training_config.json` and `configs/evaluation_config.json`.

Pass local model and adapter locations through the command-line arguments (`--model-path`, `--adapter-path`, and `--init-adapter`). The example paths in the scripts are placeholders; replace them with paths on your machine. Do not upload model weights, adapters, access tokens, or model caches to this repository.
