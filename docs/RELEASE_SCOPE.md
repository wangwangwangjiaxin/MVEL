# Release scope

This public repository contains the author-written MVEL implementation and the documentation needed to navigate the training, evaluation, and analysis code.

## Included

- Stage-I image-conditioned translation fine-tuning for Qwen3-VL, InternVL3, Aya-Vision, and Gemma-3.
- Stage-II MVEL training with translation replay, Visual Counterfactual Ranking (VCR), and Prior-Conflict Override (PCO).
- CoMMuTE and UNPIE evaluation entry points.
- Analysis utilities for the reported diagnosis, ablations, data-efficiency, prior-conflict, clustered significance, and human-audit studies.
- Public configuration files, README figures, and all eight paper result tables.

## Not included

- Third-party baseline repositories or their implementations.
- Benchmark source datasets, benchmark images, or derived evaluation records.
- Pretrained model weights, trained adapters, checkpoints, prediction dumps, and training logs.
- Private workstation files, credentials, and environment-specific caches.

The MIT license applies to author-written code in this repository only. Third-party datasets and pretrained models remain subject to their own terms. See `THIRD_PARTY.md`.
