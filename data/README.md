# Data preparation

The repository does not redistribute benchmark datasets, image files, or derived evaluation records. Obtain each resource from its official provider and follow its license and access terms.

The training and evaluation scripts expect the following local layout:

| Path | Purpose |
|---|---|
| `data/protocol_v1/3am_train_lgen.jsonl` | Stage-I image-conditioned translation training data |
| `data/protocol_v1/3am_dev_lgen.jsonl` | Stage-I development data |
| `data/protocol_v1/tier2_eq_train.jsonl` | Paired ambiguity training examples |
| `data/protocol_v1/tier2_eq_dev.jsonl` | Paired ambiguity development examples |
| `data/protocol_v1/tier3_deanchor_train.jsonl` | De-anchoring training examples |
| `data/protocol_v1/tier3_deanchor_dev.jsonl` | De-anchoring development examples |
| `data/protocol_v2_priorconflict/` | Prior-conflict examples prepared by the included pipeline |
| `data/eval_inputs/commute_rank_test.jsonl` | Native CoMMuTE ranking inputs |
| `data/eval_inputs/commute_freegen_test.jsonl` | Native CoMMuTE generation inputs |
| `data/unpie_prepared/official_eval_v1/unpie_eval_rows_common607.jsonl` | UNPIE common-607 evaluation manifest |

Image paths referenced by manifests must resolve on the local machine. Keep image files in the local data directory; do not commit them unless redistribution is explicitly permitted by the dataset license.

The reported CoMMuTE protocol uses native opposing-image pairs. Image-position exchange is used only for a protocol audit, not as an additional reported test condition. Before running an experiment, verify that every manifest and referenced image exists.
