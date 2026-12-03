# Experimental Results

This document collects the eight result tables from the MVEL AAAI 2027 camera-ready paper. Values and metric definitions follow the paper.

## Table 1. Main results on native CoMMuTE

Rank and FreeGen are pair-level ESCA; Joint is Joint Success. De/Fr/Cs are language-specific Joint Success. The first six metrics are percentages; BLEU and chrF++ are corpus-level scores.

| Backbone | Method | Rank | FreeGen | Joint | De | Fr | Cs | BLEU | chrF++ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-VL-4B | SFT-only | 37.06 | 32.02 | 21.71 | 26.00 | 28.95 | 10.39 | 29.81 | 50.53 |
|  | MVEL | 45.18 | 39.69 | 28.29 | 30.67 | 36.18 | 18.18 | 30.07 | 50.72 |
| Qwen3-VL-8B | SFT-only | 35.53 | 33.33 | 22.15 | 22.00 | 28.29 | 16.23 | 33.58 | 53.43 |
|  | MVEL | 52.41 | 39.69 | 31.80 | 34.00 | 37.50 | 24.03 | 34.21 | 53.68 |
| InternVL3-8B | SFT-only | 35.31 | 25.44 | 14.04 | 12.67 | 19.74 | 9.74 | 25.25 | 46.89 |
|  | MVEL | 51.32 | 32.89 | 22.15 | 19.33 | 34.21 | 12.99 | 26.00 | 47.30 |
| Aya-Vision-8B | SFT-only | 40.79 | 36.62 | 27.19 | 20.67 | 32.89 | 27.92 | 36.70 | 55.56 |
|  | MVEL | 50.66 | 46.27 | 35.09 | 34.67 | 38.16 | 32.47 | 35.01 | 54.50 |
| Gemma-3-12B-IT | SFT-only | 46.49 | 41.67 | 33.11 | 30.00 | 40.13 | 29.22 | 42.77 | 60.50 |
|  | MVEL | 64.25 | 51.10 | 44.08 | 41.33 | 53.95 | 37.01 | 43.04 | 61.25 |

## Table 2. Comparison with released systems and controlled mechanism-transfer baselines

Rank and FreeGen are pair-level ESCA percentages.

| Group | Method | Rank | FreeGen | BLEU | chrF++ |
|---|---|---:|---:|---:|---:|
| Released checkpoint | VGAMT | 18.86 | 20.61 | 23.75 | 40.99 |
| Released checkpoint | ZeroMMT-3.3B | 20.39 | 18.42 | 39.65 | 57.42 |
| Released checkpoint | mOSCAR-OF | 25.22 | 23.25 | 20.56 | 41.71 |
| Released checkpoint | TowerVision-2B | 32.24 | 27.85 | 32.50 | 52.70 |
| Mechanism-transfer baseline | VTM | 40.35 | 34.65 | 32.29 | 51.65 |
| Mechanism-transfer baseline | TIM | 47.37 | 37.57 | 34.83 | 54.10 |
| Mechanism-transfer baseline | DeDiT | 44.96 | 37.50 | 33.70 | 53.68 |
| Mechanism-transfer baseline | VIDA-CoT-SFT | 37.50 | 32.68 | 33.04 | 53.02 |
| Mechanism-transfer baseline | VFA | 39.47 | 34.65 | 32.83 | 53.13 |
| Qwen3-VL-8B comparison | SFT-only | 35.53 | 33.33 | 33.58 | 53.43 |
| Qwen3-VL-8B comparison | MVEL | 52.41 | 39.69 | 34.21 | 53.68 |

## Table 3. Controlled Stage-II objectives on Qwen3-VL-8B

All methods use the same Stage-I initialization and 124 paired calibration examples. Rank, FreeGen, and Joint are percentages.

| Method | Rank | FreeGen | Joint | BLEU | chrF++ |
|---|---:|---:|---:|---:|---:|
| Pair-SFT | 46.93 | 37.13 | 30.48 | 33.66 | 53.20 |
| Pair-SFT + Replay | 44.96 | 38.60 | 28.73 | 34.13 | 53.62 |
| Norm-DPO | 46.01 | 39.34 | 32.54 | 27.50 | 47.98 |
| Norm-DPO + Replay | 40.13 | 35.75 | 24.78 | 33.85 | 53.50 |
| MVEL | 52.41 | 39.69 | 31.80 | 34.21 | 53.68 |

## Table 4. Cross-benchmark transfer on the 607-pair UNPIE subset

Values are pair-level percentages.

| Backbone | Method | Rank | FreeGen | Joint |
|---|---|---:|---:|---:|
| Qwen3-VL-4B | SFT-only | 6.97 | 7.08 | 1.54 |
|  | MVEL | 11.81 | 10.32 | 3.46 |
| Qwen3-VL-8B | SFT-only | 7.41 | 8.40 | 1.87 |
|  | MVEL | 13.34 | 12.41 | 3.73 |
| InternVL3-8B | SFT-only | 9.67 | 7.91 | 1.37 |
|  | MVEL | 17.85 | 13.95 | 4.83 |

## Table 5. Ablation results on Qwen3-VL-8B under native CoMMuTE

All Stage-II variants retain translation replay. Values are pair-level percentages.

| Method | Rank | FreeGen | Joint |
|---|---:|---:|---:|
| SFT-only | 35.53 | 33.33 | 22.15 |
| GenReplay | 33.55 | 30.92 | 19.30 |
| VCR only | 47.81 | 38.82 | 29.61 |
| PCO only | 49.56 | 38.60 | 30.70 |
| Fixed PCO | 48.68 | 39.04 | 29.82 |
| Reweighted PCO | 45.12 | 35.69 | 25.48 |
| MVEL | 52.41 | 39.69 | 31.80 |

## Table 6. Translation quality and image dependence on Qwen3-VL-8B

| Dataset | Metric | SFT-only | MVEL |
|---|---|---:|---:|
| Multi30K | BLEU | 37.22 | 38.07 |
| Multi30K | chrF++ | 61.82 | 61.96 |
| AmbiguousCOCO | Correct image | 84.91 | 85.02 |
| AmbiguousCOCO | Random image | 84.03 | 78.52 |
| AmbiguousCOCO | Drop | 0.88 | 6.50* |

*The asterisk denotes p < 0.05 in the paper.*

## Table 7. Prior-conflict analysis on native CoMMuTE

Override measures success when the matched image opposes the Stage-I text-only preference; retention measures success when they agree. R and F denote Rank and FreeGen. Values are percentages.

| Method | Rank Override | Rank Retention | FreeGen Override | FreeGen Retention |
|---|---:|---:|---:|---:|
| SFT-only | 36.34 | 98.68 | 42.51 | 88.77 |
| Fixed PCO | 48.90 | 99.56 | 48.90 | 87.22 |
| MVEL | 52.86 | 99.34 | 49.78 | 87.44 |

## Table 8. Human-adjudicated FreeGen ESCA

Values are percentages; Δ is the MVEL gain in percentage points.

| Language | SFT-only | MVEL | Δ |
|---|---:|---:|---:|
| German | 50.0 | 60.0 | +10.0 |
| French | 46.7 | 53.3 | +6.7 |
| Czech | 10.0 | 16.7 | +6.7 |
| **Overall** | **35.6** | **43.3** | **+7.8** |
