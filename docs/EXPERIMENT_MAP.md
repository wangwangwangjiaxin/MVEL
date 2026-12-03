# Experiment map

| Experiment component | Main code |
|---|---|
| Choice–generation diagnosis | `analysis/choice_generation_diagnosis.py` |
| Semantic-switch diagnosis | `analysis/semantic_switch_analysis.py` |
| Stage-I training | `train/*_stage1.py` |
| Prior-conflict construction | `analysis/build_prior_conflict_data.py`, `analysis/finalize_prior_conflict_data.py` |
| Adaptive PCO margins | `analysis/prepare_adaptive_margins.py` |
| Stage-II MVEL training | `train/*_stage2.py` |
| Native CoMMuTE generation and scoring | `evaluate/commute_generation_native.py`, `evaluate/commute_scoring_native.py` |
| UNPIE common subset and evaluation | `evaluate/prepare_unpie.py`, `evaluate/unpie_qwen.py`, `evaluate/unpie_internvl3.py` |
| Clustered significance | `analysis/commute_clustered_significance.py`, `analysis/cross_benchmark_significance.py` |
| Data efficiency and ablations | `analysis/data_efficiency_analysis.py`, `analysis/ablation_data_efficiency_analysis.py` |
| Prior override and retention | `analysis/prior_override_analysis.py`, `analysis/prior_strength_analysis.py` |
| Human audit and semantic review | `analysis/build_human_audit.py`, `analysis/judge_unpie_semantics.py`, `analysis/unpie_semantic_statistics.py` |
| Conditional realization | `analysis/conditional_realization.py` |

The full paper-aligned numerical results are in `RESULTS.md`. Protocol and hyperparameter settings are in `../configs/`.
