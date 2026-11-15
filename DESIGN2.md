# Design addendum 2: definition-side changes and ROD iterative re-evaluation

Authorized by Echizen on 2026-11-15 ("change the definition side
freely"; "try iterative candidate re-evaluation too"). Scope: this
research repository only; the MolCasta main specification is not
changed by these experiments.

## Background

Single-frame HB formation (1 ns, unseen protein 1mix_A) saturates at
AUC 0.9201 / Brier 0.0651 / LogLoss 0.2010 across feature sets v1-v3,
model classes, tuning, ensembles, data volume, and a GNN. The
within-protein reference is 0.931. Working hypothesis: the ceiling
is the information content of a single structure plus thermal
stochasticity, not the model.

## Experiment A: multi-frame input (definition change)

Input changes from one structure to a short trajectory window
ending at t. Task, split, model and metrics stay fixed so the only
moving part is the input definition.

- Phenomenon/task: hydrogen bonds (general, as in DESIGN.md),
  formation (not bonded at t), lags 10 (1 ns, primary) and 50 (5 ns).
- Split: train 13 proteins, test 1mix_A (same as the grid study).
- Origins: stride 5, t >= 49 so both windows are complete; the
  base-feature model is re-evaluated on the identical sample set
  for an honest comparison (the 0.9201 reference used t >= 20).
- Window features per candidate pair, for windows of 10 and 50
  frames (1 ns / 5 ns) ending at t, computed from the donor-acceptor
  distance series: mean, min, std, slope, fraction of frames
  <= 3.5 A, fraction <= 4.5 A, bonded run length ending at t,
  longest bonded run; plus the Ca-Ca distance std over 50 frames.
  Base 14 features are recomputed identically to phenomena.py.
- Model: HistGradientBoosting (400 iter, lr 0.06, 63 leaves,
  seed 0), cap 40k samples per protein.
- Success: AUC >= base + 0.005 AND LogLoss < base on 1mix_A.
  A positive result must be confirmed on a second held-out protein
  (2qt4_A, retrained without it) before it is believed.

## Experiment B: ROD iterative re-evaluation

ROD's untested core: candidate relations are evaluated, the
evaluations are fed back, and candidates are re-evaluated in the
light of competing candidates. Implemented as stacked rounds on
the same HB formation task (lag 10):

- Round 0: base HistGBM on the 14 base features. Training scores
  are cross-fitted by protein (4 folds over the 13 training
  proteins) so round-1 features never see their own label.
- Round r >= 1 features per candidate: own previous-round score;
  for candidates sharing the same donor atom, acceptor atom,
  donor residue, or acceptor residue at the same origin: max,
  mean, sum and count of the other candidates' previous-round
  scores, own rank within each group, and own score minus the
  best competitor's score.
- Round r model: HistGBM on base features + all round features
  accumulated so far. Rounds 1..3 are measured.
- Success: same thresholds as Experiment A, on identical samples.

## Recording

Builders cache per-replica npz files with pair identities
(donor/acceptor atom and residue indices, origin frame) so both
experiments share one pass over the trajectories. Results go to
results/ as CSV/JSON and are summarised in LOG.md.
