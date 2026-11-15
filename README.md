# MolCasta Internal Research

Internal research notes and code for MolCasta (probability prediction
of molecular events from a single structure), starting with the ROD
(Relational Options Diffusion) filter and H-bond formation prediction
on ATLAS trajectories converted with MiniTopol.

## Layout

- `LOG.md` — the full experiment log, in chronological order
  (ROD filter survival rates, pair storage, synthetic study, ATLAS
  study, accuracy ceiling, evaluation-metric revisions, improvement
  loop toward AUC .950 / Brier .03 / LogLoss .07).
- `code/` — all experiment scripts. Key files:
  - `rod_eval.py` — the standard evaluation (fixed 2026-11-15):
    AUC, Brier score, Log Loss, always reported with baselines.
  - `features_real.py`, `features_real2_fast.py`,
    `features_real3_fast.py` — feature builders v1/v2/v3 for ATLAS
    replicas read back through MiniTopol.
  - `measure*.py`, `gen_*.py` — ROD filter survival measurements on
    synthetic trajectories.
  - `atlas_*.py` — ATLAS download/import drivers (MiniTopol
    AtlasClient + import_atlas).
  - `train*.py`, `curve*.py`, `loop1.py` — training, learning
    curves, and the improvement loop.
  - `model_io.py`, `export_models.py` — JSON checkpoint export and
    verified reload.
- `checkpoints/` — trained models as JSON dumps (UTF-8; floats
  round-trip exactly). Each file embeds a manifest: feature list,
  training proteins, task definition, and test metrics.
  - `checkpoint_gbm_v2.json` — HistGBM, 37 features (reference model)
  - `checkpoint_gbm_v3.json` — HistGBM, 59 features
  - `checkpoint_mlp_v3.json` — MLP (64,32), 59 features

## Headline result (2026-11-15)

Backbone H-bond formation 1 ns ahead, unseen protein (1mix_A),
candidates from the ROD filter: AUC 0.920 / Brier 0.0651 /
LogLoss 0.2010, saturated across features, models, and data volume;
within-protein reference AUC 0.933. Details and the full trail are
in `LOG.md`.

## Data

Sample caches (`samples*.npz`) and the converted ATLAS workspace
are not tracked (see `.gitignore`); they are rebuilt by the scripts
in `code/` from ATLAS via MiniTopol.
