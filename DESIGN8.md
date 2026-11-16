# Design addendum 8: the 0.95 campaign — single-structure input only

Ordered by Echizen on 2026-11-16: keep working until AUC 0.95 is
reached without using MD-derived information other than
preprocessing.

## Rules

- Task: HB formation, lag 10 (1 ns), as in DESIGN2/7.
- Target: AUC >= 0.95 on 1mix_A, confirmed on 2qt4_A under the
  same protocol (retrain without the test protein). One test
  protein alone does not count.
- Allowed at inference: one structure. Features must be
  computable from the single structure at t (geometry,
  electrostatics, SASA, sequence, structure-derived generators
  such as ENM/CG, pretrained sequence/structure embeddings).
- Not allowed at inference: any quantity measured from a real
  trajectory around t (window statistics, LPD fields built from
  the realised window, realised-history features of any kind).
- Training on MD data is preprocessing and is allowed, as is
  pretraining on external non-MD data.
- Evaluation: rod_eval.py metrics, identical samples (win_hb
  caches' candidate rows; the W columns are NOT used).

## Standing evidence the campaign is up against

Single-structure HB formation has saturated at AUC 0.9201-0.9212
across feature sets v1-v3, GBM/MLP/GNN, tuning, ensembles and
30x data within 14 proteins; the within-protein reference is
0.931; structure-only window substitutes recovered ~0% of the
window gain. The campaign therefore prioritises axes not yet
exhausted: (1) the 104 rich static features with serious
hyperparameter search, (2) electrostatics / proper SASA for HB,
(3) pretrained embeddings, (4) training-protein scale-up beyond
14, (5) high-capacity structure models. The runner starts with
(1) as an endless random search and logs every attempt; further
axes are appended as new arms without stopping the loop.

## Runner

campaign095.py in the experiment directory: iterates configs
forever, appends one JSON line per attempt to
campaign095_log.jsonl, tracks the best 1mix_A AUC in
campaign095_best.json, and stops only when the target is met
and confirmed (campaign095_SUCCESS.json). Runs niced, behind
the other experiments.
