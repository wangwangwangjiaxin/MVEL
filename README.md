# MVEL: Margin-Adaptive Visual Evidence Learning

This repository is the official implementation of **MVEL** for the paper **Right Choice, Wrong Words: Calibrating Visual Decisions against Textual Priors** (AAAI 2027).

MVEL addresses the *choice–generation mismatch* in multimodal machine translation (MMT): a model may prefer the image-consistent translation when comparing fixed candidates, yet revert to a text-preferred interpretation during candidate-free generation. MVEL calibrates image-conditioned target preferences against competing textual priors in two stages.

## Motivation

![Choice–generation mismatch](figures/choice_generation_mismatch.png)

*Figure 1. A model may select the image-supported candidate but fail to realize the corresponding sense during direct translation. MVEL calibrates visual preference against the textual prior.*

## Method

MVEL consists of two stages:

1. **Stage I — Image-conditioned translation fine-tuning.** The model learns image-conditioned translation from source–image–target triplets.
2. **Stage II — Prior-aware visual calibration.** Translation replay is retained while two objectives calibrate visual preferences:
   - **Visual Counterfactual Ranking (VCR)** enforces bidirectional preference reversals under paired images that support opposing target senses.
   - **Prior-Conflict Override (PCO)** estimates the direction and strength of the frozen Stage-I text-only prior and assigns larger visual-preference margins to stronger conflicts.

![MVEL framework](figures/mvel_framework.png)

*Figure 3. Overview of MVEL. Stage I learns image-conditioned translation; Stage II combines translation replay, bidirectional VCR, and prior-adaptive PCO.*

## Main results

### Native CoMMuTE

Rank and FreeGen are pair-level Exact Sense Consistency Accuracy (ESCA); Joint is Joint Success. De/Fr/Cs are language-specific Joint Success. These metrics are percentages; BLEU and chrF++ are corpus-level translation-quality scores.

| Backbone | Method | Rank | FreeGen | Joint | De | Fr | Cs | BLEU | chrF++ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-VL-4B | SFT-only | 37.06 | 32.02 | 21.71 | 26.00 | 28.95 | 10.39 | 29.81 | 50.53 |
|  | **MVEL** | **45.18** | **39.69** | **28.29** | **30.67** | **36.18** | **18.18** | **30.07** | **50.72** |
| Qwen3-VL-8B | SFT-only | 35.53 | 33.33 | 22.15 | 22.00 | 28.29 | 16.23 | 33.58 | 53.43 |
|  | **MVEL** | **52.41** | **39.69** | **31.80** | **34.00** | **37.50** | **24.03** | **34.21** | **53.68** |
| InternVL3-8B | SFT-only | 35.31 | 25.44 | 14.04 | 12.67 | 19.74 | 9.74 | 25.25 | 46.89 |
|  | **MVEL** | **51.32** | **32.89** | **22.15** | **19.33** | **34.21** | **12.99** | **26.00** | **47.30** |
| Aya-Vision-8B | SFT-only | 40.79 | 36.62 | 27.19 | 20.67 | 32.89 | 27.92 | 36.70 | 55.56 |
|  | **MVEL** | **50.66** | **46.27** | **35.09** | **34.67** | **38.16** | **32.47** | **35.01** | **54.50** |
| Gemma-3-12B-IT | SFT-only | 46.49 | 41.67 | 33.11 | 30.00 | 40.13 | 29.22 | 42.77 | 60.50 |
|  | **MVEL** | **64.25** | **51.10** | **44.08** | **41.33** | **53.95** | **37.01** | **43.04** | **61.25** |

Across five backbones, MVEL improves Rank by **8.1–17.8 points**, FreeGen by **6.4–9.7 points**, and Joint Success by **6.6–11.0 points** over matched Stage-I baselines.

### Cross-benchmark transfer: UNPIE

The same checkpoints are evaluated on the 607-pair UNPIE subset without UNPIE-specific training, tuning, or checkpoint selection.

| Backbone | Method | Rank | FreeGen | Joint |
|---|---|---:|---:|---:|
| Qwen3-VL-4B | SFT-only | 6.97 | 7.08 | 1.54 |
|  | **MVEL** | **11.81** | **10.32** | **3.46** |
| Qwen3-VL-8B | SFT-only | 7.41 | 8.40 | 1.87 |
|  | **MVEL** | **13.34** | **12.41** | **3.73** |
| InternVL3-8B | SFT-only | 9.67 | 7.91 | 1.37 |
|  | **MVEL** | **17.85** | **13.95** | **4.83** |

All nine aggregate UNPIE gains remain significant after Holm correction (*p* < 0.001).

### Additional analyses

![Cross-model diagnosis](figures/cross_model_diagnosis.png)

*Figure 2. Cross-model diagnosis using the original off-the-shelf checkpoints before task-specific fine-tuning. Rank consistently exceeds FreeGen under matched-image inputs.*

![Calibration data efficiency](figures/calibration_data_efficiency.png)

*Figure 4. Calibration data efficiency on native CoMMuTE across three Stage-I initializations.*

The full set of **eight paper result tables**—including external-system comparisons, controlled Stage-II objectives, ablations, translation quality and image dependence, prior-conflict override/retention, and human evaluation—is available in [`docs/RESULTS.md`](docs/RESULTS.md).

## Repository structure

```text
.
├── analysis/       # Diagnosis, ablations, statistical tests, and audits
├── configs/        # Training, evaluation, and statistical settings
├── data/           # Data preparation instructions; benchmark files are not bundled
├── docs/           # Results and reproduction guide
├── evaluate/       # CoMMuTE, UNPIE, and auxiliary evaluation
├── figures/        # Paper and method figures used in this README
├── model/          # Model and checkpoint setup instructions
├── train/          # Stage-I and Stage-II training entry points
├── tools/          # Public-release verification utility
├── CITATION.cff
├── LICENSE
├── README.md
├── THIRD_PARTY.md
└── environment.yml
```

## Installation

The captured environment uses Python 3.10. Install a PyTorch build compatible with your CUDA driver before installing the remaining dependencies.

```bash
conda env create -f environment.yml
conda activate mvel
pip install -r requirements.txt
pip install -r requirements-analysis.txt
```

For InternVL3 experiments, also install:

```bash
pip install -r requirements-internvl3.txt
```

The recorded package versions are listed in [`configs/runtime_versions.json`](configs/runtime_versions.json).

## Training and evaluation

The public training entry points are organized by backbone:

| Backbone | Stage I | Stage II |
|---|---|---|
| Qwen3-VL | [`train/qwen3vl_stage1.py`](train/qwen3vl_stage1.py) | [`train/qwen3vl_stage2.py`](train/qwen3vl_stage2.py) |
| InternVL3 | [`train/internvl3_stage1.py`](train/internvl3_stage1.py) | [`train/internvl3_stage2.py`](train/internvl3_stage2.py) |
| Aya-Vision | [`train/aya_vision_stage1.py`](train/aya_vision_stage1.py) | [`train/aya_vision_stage2.py`](train/aya_vision_stage2.py) |
| Gemma-3 | [`train/gemma3_stage1.py`](train/gemma3_stage1.py) | [`train/gemma3_stage2.py`](train/gemma3_stage2.py) |

Evaluation entry points include native CoMMuTE generation/scoring and UNPIE transfer evaluation under `evaluate/`. See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for the experiment map and execution notes. The selected checkpoints, seeds, and reported hyperparameters are recorded in `configs/`; do not treat short parser defaults as the final paper settings.

## Data and pretrained models

Benchmark datasets, benchmark images, pretrained weights, trained adapters, checkpoints, and prediction dumps are **not redistributed** in this repository. Obtain datasets and model weights from their official providers and comply with their respective licenses and access terms. See [`data/README.md`](data/README.md), [`model/README.md`](model/README.md), and [`THIRD_PARTY.md`](THIRD_PARTY.md) before running experiments.

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{wang2027mvel,
  title     = {Right Choice, Wrong Words: Calibrating Visual Decisions against Textual Priors},
  author    = {Wang, Jiaxin and Maimaiti, Mieradilijiang and Li, Zhexin and Silamu, Wushouer},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

The author-written code is released under the MIT License. Third-party datasets and pretrained models remain subject to their own licenses and terms.
