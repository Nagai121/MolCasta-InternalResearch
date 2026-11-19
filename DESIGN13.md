# DESIGN13: Diagnostic round (campaign paused)

Ordered by Echizen via main, 2026-11-19. The 0.95 campaign's grid-trial
generation is stopped (supervisor state preserved at next_iter=301,
grid_pos=280, 225 records; the watchdog's campaign check is commented
out until main signals resume). This round measures where the current
approach is stuck. All three diagnostics use existing data only.
Interpretations below are fixed before any run.

Common ground rules: standard metrics via rod_eval.py (AUC / Brier /
Log Loss). No change to any main evaluation. Results land in
`~/workspace/rod-survival-exp/diag/` (scripts + JSON) and are summarised
in LOG.md.

## D1. Leakage ceiling measurement (HB formation, lag 10 = 1 ns)

Question: is the single-structure ceiling (~0.92 base-only, 0.9293
campaign best) a lack of information at the prediction time, or a
failure of the features to express what is there?

- Samples: the campaign sample set (win_hb caches; state at t = not
  bonded, valid at lag 10), all 14 proteins x 3 replicas.
- Feature arms (all include the t-frame block):
  - F0: base-14(t) + rich-104(t) (campaign standard).
  - F1: F0 + base-14(t+1 frame) [+0.1 ns].
  - F5: F0 + base-14(t+5 frames) [+0.5 ns].
  - F10: F0 + base-14(t+10) [sanity anchor only: the label is a
    deterministic function of d_DA(t+10), so AUC must be ~1.0; if it
    is not, the shifted-feature pipeline is wrong and D1 is void].
- base-14 at shifted frames is recomputed from the MiniTopol
  coordinates for the identical sample rows (same pair, origin+Delta),
  using phenomena.py's definitions. Alignment check: recomputation at
  Delta=0 must reproduce the win cache X exactly (max abs diff < 1e-6
  over all rows); failure voids the run.
- Model: HistGBM, campaign iter-38 config (max_iter 1500, lr 0.02,
  leaves 127, min_leaf 60, l2 0, seed 0), cap 40,000 per training
  protein (campaign095 cap_idx semantics). Train = 13 proteins
  excluding the test; tests 1mix_A (primary) and 2qt4_A.
- Reading (fixed):
  - AUC(F5) >= 0.98: the event is essentially determined by the
    geometry 0.5 ns before it happens; the ceiling is an
    information-at-t problem.
  - AUC(F1) >= 0.96: the determining information arrives immediately
    after t; same reading, stronger.
  - AUC(F5) < 0.95: even the geometry 0.5 ns ahead, in these features,
    does not determine the event; the last-0.5 ns fluctuation and/or
    feature expressiveness is implicated, and the "no information at
    t" reading weakens.
  - Between the bands: report the F0 -> F1 -> F5 -> F10 curve as an
    information-arrival profile; no forced binary verdict.

## D2. Log Loss decomposition (grid range)

Question: across phenomenon x task x horizon, is Log Loss lost to
calibration shortfall or to discrimination shortfall? (Trial G's
analysis, extended from dissociation to the whole grid.)

- Protocol identical to grid_run.py: phenomena {hb, salt, contact} x
  groups {formation, dissociation} x lags {1,2,5,10,20,50,100,200,
  500,900} frames; phen-cache base features; HistGBM (max_iter 400,
  lr 0.06, leaves 63, seed 0); cap 40,000 per protein (seed 0);
  train = the grid's 13 proteins (incl. 2qt4_A); test = 1mix_A.
  Persistence rows are derived from the dissociation predictions
  (p' = 1-p, y' = 1-y), as in the grid.
- Per cell: n, positive rate, AUC, LL_raw, LL_const (constant =
  the test set's own positive rate, as in audit 7), LL_oracle_temp
  (a single temperature fitted on the test set's own logits,
  minimising Log Loss), calibration_loss = LL_raw - LL_oracle_temp,
  discrimination_gain = LL_const - LL_oracle_temp.
- Sanity: recomputed AUC / Brier / Log Loss must match
  results/grid_results.csv within +/-0.002 per cell; a mismatch voids
  that cell and is reported.
- Reading (fixed): report per phenomenon x task, per lag and
  aggregated. If calibration_loss is small (< 0.01) while LL_raw is
  far above target, the loss sits on the discrimination side. If
  calibration_loss is large, calibration is a real lever. The
  temperature-only oracle is a lower bound on the calibration
  shortfall (a richer recalibration could recover more); this bound
  direction is part of the reading.

## D3. Error distribution by distance to the label boundary

Question: audit 3 found 60-70% of HB errors within 0.3 A of the label
boundary. Does the same concentration hold for the other phenomena
and tasks?

- HB: audit 3's published numbers stand as-is (base+win GBM;
  share of errors within 0.3 A = 0.595-0.704 over tests x tasks x
  lags {10, 50}).
- Salt and contact, newly measured here: model = phen-cache base
  features, HistGBM grid config (400 / 0.06 / 63, seed 0); train =
  the other 13 proteins, pooled cap 150,000 rows (audit 3's cap
  semantics, seed 0); tests {1mix_A, 2qt4_A}; tasks {formation,
  dissociation}; lags {10, 50} frames.
- Boundary distance at the label frame, recomputed from coordinates
  with phenomena.py's label definitions: salt |dmin_charged(t+lag)
  - 4.0 A|; contact |min-heavy-atom distance(t+lag) - 4.5 A|.
- Sample identity (origin + pair residues) is rebuilt by mirroring
  build_phen's enumeration; the rebuilt X / state / Y must equal the
  caches exactly, and the recomputed state at t+lag must equal the
  cached Y for every evaluated row. Any mismatch voids the cell.
- Output per cell: n, error rate at threshold 0.5, share of errors
  within 0.3 A, median boundary distance of errors vs of correct
  rows, bucket table with audit 3's edges [0, 0.1, 0.3, 0.5, 1.0,
  inf].
- Reading (fixed): if salt / contact shares are in or near HB's
  0.60-0.70 band, boundary concentration is a generic property of
  distance-rule labels. If markedly lower, their errors are mostly
  discrimination failures away from the boundary.

## D4. Where the errors concentrate (added 2026-11-19, before running)

Question: splitting the errors of existing-protocol predictions by
protein, horizon, input-time pair properties, and predicted-probability
range — where does the error mass sit? (The boundary-distance axis is
covered by D3 and is not repeated here.)

Concentration measure (fixed): for every bin of every axis, report
n, error count, error rate, share of all errors, share of all samples,
and the ratio (error share / sample share). A bin with ratio >= 1.5
counts as a concentration. Errors are threshold-0.5 classification
errors, as in audit 3.

- Axis 1, protein: leave-one-protein-out rotation over all 14
  proteins, grid protocol (phen-cache base features, HistGBM
  400 / 0.06 / 63, seed 0, cap 40,000 per training protein), cells =
  {hb, salt, contact} x {formation, dissociation} x lag 10 frames.
  Per protein: n, positive rate, error rate, AUC, Log Loss, error
  share vs sample share.
- Axis 2, horizon: from D2's saved test predictions (diag/d2_preds/,
  test 1mix_A, all lags, incl. persistence rows): error rate and
  error share per lag, per phenomenon x task.
- Axis 3, pair properties at input time (HB only; win caches carry
  the needed identity): tests {1mix_A, 2qt4_A}, tasks {formation,
  dissociation}, lags {10, 50}, base+win GBM (window_eval config,
  pooled cap 150,000, seed 0 — audit 3's setup). Bins:
  - donor-acceptor distance at t (base feature d_DA):
    [0, 3.5), [3.5, 4.5), [4.5, 5.5), [5.5, 6.0].
  - donor class x acceptor class, from the phenomena enumeration
    (donor: backbone N / sidechain N / sidechain O; acceptor:
    backbone O / sidechain O).
  - exposure: burial_donor + burial_acceptor (base features; the
    CA-neighbour count within 8 A, used as the exposure proxy —
    proper SASA is HC-007's separate work), split into tertiles of
    the evaluated rows.
  - secondary-structure context: phi/psi of both residues at the
    origin frame, computed from coordinates; helix region
    phi in [-100, -30] and psi in [-80, -10]; sheet region
    phi in [-180, -80] and psi in [80, 180]; otherwise other.
    Pair class = both helix / both sheet / mixed or other.
- Axis 4, probability range: from the axis-1 rotation predictions
  and D2's saved predictions: bins of the predicted probability of
  the true label direction [0, 0.1), [0.1, 0.3), [0.3, 0.5),
  [0.5, 0.7), [0.7, 0.9), [0.9, 1.0]; plus the confident-error mass:
  errors whose predicted probability for the predicted class is
  >= 0.9, as a share of all errors.
- Reading (fixed): name the axes and bins where the ratio reaches
  1.5, with the protein axis read first (a single-protein
  concentration would qualify every other axis). If no axis reaches
  1.5, the reading is that the errors are diffuse, not concentrated.
