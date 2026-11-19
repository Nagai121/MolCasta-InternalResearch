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

## Results (2026-11-19, all four diagnostics complete)

Code and full numeric results: code/diag/ (diag1_leak.py,
diag2_logloss.py, diag3_boundary.py, diag4_concentration.py;
results_diag1-4.json). All runs were interrupted repeatedly by VM
restarts and memory pressure from sibling jobs; every number below
comes from a completed run under the unmodified pre-registered
protocol, and the resumable reruns reproduced identical metrics
where they overlapped.

### D1. Leakage ceiling (HB formation, lag 10)

Checks: the delta=0 recomputation of base-14 from coordinates
matched the win cache X bit-exactly (max abs diff 0.0 over 290,716
rows, 1mix_A R1). The F10 sanity gate passed (AUC 0.99999 on both
tests), so the pipeline is valid. Row counts matched
campaign095.load for all 14 proteins (total 5,648,587).

AUC (Brier / Log Loss in parentheses):

| arm | 1mix_A | 2qt4_A |
|---|---|---|
| F0 = base14(t)+rich104(t) | 0.9278 (0.0444 / 0.1467) | 0.9231 (0.0365 / 0.1259) |
| F1 = F0 + base14(t+1) | 0.9371 (0.0423 / 0.1391) | 0.9387 (0.0336 / 0.1154) |
| F5 = F0 + base14(t+5) | 0.9438 (0.0408 / 0.1334) | 0.9466 (0.0324 / 0.1098) |
| F10 = F0 + base14(t+10) | 1.0000 (0.0003 / 0.0014) | 1.0000 (0.0003 / 0.0011) |

Reading (per the pre-fixed bands): both tests land in the third
band — AUC(F5) < 0.95 (0.9438 / 0.9466) and AUC(F1) < 0.96, so
neither the "information absent at t" reading (F5 >= 0.98) nor its
stronger form applies. The information-arrival profile is heavily
back-loaded: the first half of the horizon (t to t+0.5 ns) buys
only +0.016 (1mix_A) / +0.024 (2qt4_A) AUC in total, while the
final 0.5 ns carries +0.056 / +0.053. This implicates the
last-0.5 ns fluctuation (and/or the expressiveness of base-14 at
the shifted times) rather than information that exists at
prediction time but cannot be expressed by the features.

Caveat: F0 sits uniformly ~0.0015 below the campaign's iter-38
reference on both tests (0.9278 vs 0.9293; 0.9231 vs 0.9245) — a
small run-to-run offset (cap realisation / machine numerics). All
arms share one pipeline and machine, so the internal deltas are
unaffected.

### D2. Log Loss decomposition (grid range, test 1mix_A)

Sanity: all 90 cells recomputed within the +/-0.002 requirement
against results/grid_results.csv (largest absolute difference
0.00005). No void cells, no skipped cells. Per-cell predictions
were saved (diag/d2_preds/ in the experiment workspace).

Headline cell, hb formation lag 10: n 610,289, positive rate
0.0661, AUC 0.9197, LL_raw 0.1527, LL_const 0.2434,
LL_oracle_temp 0.1527, calibration_loss 0.0000,
discrimination_gain 0.0907, fitted T 0.991, ECE 0.0023. A
temperature fitted on the test set itself recovers nothing here:
the whole gap between LL_raw (0.1527) and the 0.07 target sits on
the discrimination side.

Mean calibration_loss over the 10 lags: hb formation 0.0001, hb
dissociation 0.0001, salt formation 0.0007, contact formation
0.0001, contact dissociation 0.0002 — all far below the 0.01
"small" line. The single exception is salt dissociation (mean
0.0373), driven almost entirely by lag 900 (90 ns):
calibration_loss 0.3287, T 6.09, LL_raw 0.9989 vs LL_const 0.6740
— at 90 ns the model is grossly overconfident (AUC 0.5968) and
worse than the constant predictor. The other nine salt-dissociation
lags are 0.0000-0.0108. Salt dissociation's discrimination_gain is
negative on average (-0.0097) and negative at lags 0.5-10 ns:
after oracle temperature fitting the model is worse than the
constant predictor there.

Reading (per the pre-fixed interpretation): with that one
exception — where discrimination is near zero anyway — the grid's
Log Loss shortfall against target is a discrimination /
information problem, not a calibration problem. The oracle
temperature is a lower bound on calibration shortfall, so this is
the strongest form of the statement the method allows. Consistent
with trial G's HB-dissociation result, now over the full grid
protocol.

### D3. Boundary-distance error distribution (salt, contact)

Verification: all 12 rebuilt replicas (salt/contact x
1mix_A/2qt4_A x R1-R3) reproduced the phen caches exactly (X,
state, Y, valid all array_equal; 2,131,551 rows). The boundary
distance recomputed from coordinates at origin+lag reproduced the
cached Y for every evaluated row in all 16 cells
(state_mismatches = 0; no cell void).

Salt bridges: share of errors within 0.3 A of the 4.0 A boundary
is 0.002-0.061 across the 8 cells; median distance of errors from
the boundary ~1.2-1.3 A. Far below HB's published 0.595-0.704
band. Per the pre-fixed reading, salt-bridge errors are mostly
discrimination failures away from the boundary, not label-boundary
flicker — the known salt-bridge weakness is a genuine prediction
failure. Error rates: formation 0.023-0.072, dissociation
0.048-0.332 (worst 1mix_A lag 50).

Contacts: share within 0.3 A of the 4.5 A boundary is 0.394-0.554;
median error distance 0.26-0.41 A versus 1.0-2.9 A for correct
predictions. Contact sits between salt and HB: a large share of
its (few) errors lie near the boundary, but the concentration
does not reach HB's band in any cell. Error rates: formation
0.023-0.029, dissociation 0.068-0.078.

### D4. Error concentration

Internal check: axis 3's 1mix_A formation lag-10 cell reproduces
audit 3 exactly (n 591,546, error rate 0.0548). D2 finished all 90
prediction files, so axes 2 and 4 are fully computed; nothing is
blocked.

Axis 1, protein (read first): no single-protein concentration. No
protein holds more than 9.2% of any cell's errors. Only 3 of 84
protein bins reach ratio >= 1.5, all mild: 2cg7_A in contact
formation (1.73) and contact dissociation (1.69), 2j6b_A in salt
formation (1.56). HB formation (max 1.45), HB dissociation (1.25)
and salt dissociation (1.42) have no hits. Salt dissociation's
error rates span 0.048-0.341 and its AUCs 0.547-0.850 across
proteins, but the high-error proteins hold few bonded pairs, so
no error-share concentration results. The protein axis therefore
does not qualify the other axes.

Axis 2, horizon (from D2's predictions): no concentration for HB
or contact (max ratio 1.49). Salt is the exception: dissociation
reaches 1.60 at lag 100 and 1.85 at lag 900 (error rate 0.083 at
lag 1 rising to 0.456 at lag 900), formation 1.59 at lag 200 —
matching the known long-horizon salt collapse, though those lags
hold little absolute error mass (lag 900 = 1.9% of
salt-dissociation errors).

Axis 3, pair properties (HB, base+win model) — the strongest
concentrations in D4:

- Distance at t (formation): pairs with donor-acceptor distance
  3.5-4.5 A at time t, just outside the 3.5 A label boundary,
  carry 83.7% (1mix_A lag 10, ratio 3.10) / 83.2% (2qt4_A lag 10,
  ratio 3.31) of all formation errors, and 79.3% / 78.4% at lag 50
  (ratios 2.94 / 3.12). Error rate in that bin 0.170 vs 0.055
  overall. This is the t-side counterpart of the boundary
  concentration D3 / audit 3 found at the label frame. (For
  dissociation the sub-axis is degenerate: bonded pairs all sit
  below 3.5 A.)
- Donor x acceptor class: formation errors mildly concentrate in
  sidechain_N x sidechain_O (ratios 1.52-1.61 in all four
  formation cells) and sidechain_O x sidechain_O on 2qt4_A
  (2.17-2.47). Dissociation errors concentrate in every class
  involving a sidechain partner (ratios 1.54-3.08 across both
  tests and both lags; error rates 0.18-0.34 vs ~0.11 overall).
  The only class that never concentrates in dissociation is
  backbone_N x backbone_O.
- Exposure tertiles: diffuse (max ratio 1.33). Secondary-structure
  context: diffuse (max 1.00 in 7 of 8 cells; the one apparent hit
  is a degenerate bin with n = 2 and error share 0.000).

Axis 4, probability range: errors with predicted-class
probability >= 0.9 (confident errors) are 18.0% of all errors
from the axis-1 predictions and 14.0% from D2's. Formation tasks
carry a substantial confidently-wrong minority (axis-1 / D2:
salt formation 31.1% / 28.2%, contact formation 23.8% / 24.5%,
contact dissociation 23.8% / 19.6%, HB formation 21.6% / 18.2%),
while dissociation errors are overwhelmingly low-confidence (HB
5.0% / 4.3%, salt 6.4% / 3.8%). 82-86% of all errors are made
without confidence.

Overall (per the pre-fixed reading): mostly diffuse, with three
specific concentrations — (1) HB formation errors sit
overwhelmingly on pairs just outside the label boundary at time
t; (2) HB dissociation errors sit on pairs involving a sidechain
donor or acceptor; (3) salt-bridge errors concentrate at long
horizons only. Errors are not a single-protein problem, and they
are not, in the main, a calibration problem (D2) or a
boundary-at-label-frame problem for salt (D3).
