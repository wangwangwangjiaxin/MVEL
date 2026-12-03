# Training entry points

| Backbone | Stage I | Stage II |
|---|---|---|
| Qwen3-VL | `qwen3vl_stage1.py` | `qwen3vl_stage2.py` |
| InternVL3 | `internvl3_stage1.py` | `internvl3_stage2.py` |
| Aya-Vision | `aya_vision_stage1.py` | `aya_vision_stage2.py` |
| Gemma-3 | `gemma3_stage1.py` | `gemma3_stage2.py` |

Run from the repository root. Supply local model, data, adapter, and output paths. The final paper settings are in `../configs/training_config.json`; do not rely on parser defaults for a reproduction run.
