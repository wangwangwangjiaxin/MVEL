# Reproducing the experiments

Run scripts from the repository root unless a script's own argument help states otherwise. The repository contains the author-written training, evaluation, and analysis code, but does not redistribute benchmark records, image files, base-model weights, adapters, checkpoints, or prediction dumps.

## 1. Environment

The recorded environment is Python 3.10.16, PyTorch 2.5.1, Transformers 4.57.1, PEFT 0.17.1, Accelerate 1.10.1, and BitsAndBytes 0.48.1. CUDA and PyTorch wheels are platform-dependent. See `configs/runtime_versions.json` and the root installation instructions.

## 2. Stage I: image-conditioned translation fine-tuning

| Backbone | Entry point |
|---|---|
| Qwen3-VL | `train/qwen3vl_stage1.py` |
| InternVL3 | `train/internvl3_stage1.py` |
| Aya-Vision | `train/aya_vision_stage1.py` |
| Gemma-3 | `train/gemma3_stage1.py` |

Stage I uses image-conditioned English-to-Chinese translation triplets. The selected checkpoint steps and shared LoRA settings are recorded in `configs/training_config.json`.

## 3. Stage II: MVEL calibration

| Backbone | Entry point |
|---|---|
| Qwen3-VL | `train/qwen3vl_stage2.py` |
| InternVL3 | `train/internvl3_stage2.py` |
| Aya-Vision | `train/aya_vision_stage2.py` |
| Gemma-3 | `train/gemma3_stage2.py` |

Stage II retains translation replay and combines VCR with PCO. The reported settings, including the final update count, loss weights, margins, and seeds, are recorded in `configs/training_config.json`. The model path, Stage-I adapter, calibration manifests, and output directory must be supplied for the local machine. The default argument values in the scripts are not a substitute for the reported configuration.

Prior-conflict supervision preparation and adaptive-margin utilities are in:

- `analysis/build_prior_conflict_data.py`
- `analysis/finalize_prior_conflict_data.py`
- `analysis/prepare_adaptive_margins.py`

## 4. Evaluation

### Native CoMMuTE

- Generation: `evaluate/commute_generation_native.py`
- Scoring: `evaluate/commute_scoring_native.py`
- Shared generation: `evaluate/commute_generation.py`
- Paired-image protocol audit: `evaluate/paired_image_swap.py`
- Beam-4 robustness: `evaluate/commute_beam4.py`

The reported CoMMuTE protocol uses the native opposing-image pairs. Position exchange is a protocol audit, not an additional reported test condition. The evaluation set contains 456 records grouped into 155 source–image clusters.

### UNPIE

- Prepare the common subset: `evaluate/prepare_unpie.py`
- Qwen3-VL evaluation: `evaluate/unpie_qwen.py`
- InternVL3 evaluation: `evaluate/unpie_internvl3.py`

The reported common subset contains 607 pairs: 304 homographic and 303 heterographic examples across German, French, and Korean. No UNPIE-specific training, tuning, or checkpoint selection is used.

## 5. Analysis

The `analysis/` directory includes choice–generation diagnosis, semantic-switch analysis, clustered significance tests, data-efficiency analysis, prior-conflict override/retention analysis, human-audit utilities, and conditional-realization analysis. Statistical settings are recorded in `configs/statistics.json`.

## 6. Data and model setup

See `data/README.md` for the expected local data layout and `model/README.md` for base-model and adapter setup. Do not commit benchmark data or images unless their licenses explicitly permit redistribution. Do not upload model weights, adapters, credentials, or local caches.
