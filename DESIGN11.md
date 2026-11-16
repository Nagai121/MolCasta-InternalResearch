# DESIGN11: trials from interrogation v1 (dissociation side)

Source: the interrogation-v1 answer converted into trials with
success/failure conditions fixed in advance, recorded in
`idea_supply/findings.md` (2026-11-16). This file fixes the
operational details for the DESIGN9-side trials. Implementation
order: G -> F -> H. The main evaluation protocol is unchanged;
audits 3 and 7 are reporting/diagnosis only.

## Trial G: calibration vs discrimination for dissociation

Current per-lag GBM dissociation models (HB: base14, base+win17;
salt: base12, base+hist8; train 13, tests 1mix_A / 2qt4_A;
lags 10/50/200/900). Temperature scaling of the predicted
probabilities in three variants — one global T, one T per lag,
and T(lag) = exp(a + b * log10(lag)) — all fitted on
protein-level cross-fitted (out-of-fold) predictions over the
training proteins, then applied unchanged to the test proteins.
An oracle T fitted on the test set itself is a diagnostic upper
bound only. No new feature learning.
Success: Brier and Log Loss improve on the test proteins with
the training-fitted parameters (the parameters transfer).
Failure: no improvement, or the parameters do not transfer
(test-fitted T far from training-fitted T while the oracle
improves), or AUC itself is too low for calibration to be the
issue (discrimination broken — the expected reading for
salt-bridge dissociation on 1mix_A, AUC ~0.66).

## Trial F: salt-bridge two-state model (measurement first)

From the existing training trajectories (12 non-test proteins
x 3 replicas), aggregate for every salt-bridge pair that is
bonded at least once: bonded dwell durations, reformation gaps
after a break, and time to first break. Compare the dwell-time
distribution against the two-state (exponential) picture.
Gate (fixed here): the Kaplan-Meier dwell survival curve must
not deviate from the exponential with the censoring-aware MLE
rate by 0.10 or more anywhere on [0, 100 ns], and the
completed-dwell coefficient of variation must lie in
[0.85, 1.18] (exponential CV = 1). If the gate fails, the
two-state picture is rejected at the measurement stage and no
learned model is built. If it passes, success for a later
model stage is: Brier / Log Loss no worse than the per-lag
binary predictions.

## Trial H: explicit solvent-competition features (after G, F)

Not SASA (exposure amount) but the configuration of solvent
competition: local burial of the charged groups, water-access
paths, counter-ion binding-site arrangement. Success: added
discrimination remains after stratifying by SASA, the sign of
the effect agrees across proteins, and calibration / long-horizon
prediction improves. Failure: no added discrimination after
stratification, or inconsistent sign (the Coulomb term's
instability pattern). Note: DESIGN9 arm 3 (raw water counts
from the total trajectories) is a coarser precursor and runs
first; H is designed after seeing G, F and arm 3.
Literature verification (literature-check thread, 2026-11-16,
recorded in idea_supply/findings.md): one of the interrogation
answer's citations is identified and usable — Pylaeva, Brehm &
Sebastiani, Sci Rep 2018, 8:13626 (solvated Li+/Na+ form tight
ion pairs with Asp-, i.e. counter-ions compete for the Asp
side), which grounds the counter-ion configuration part of H.
The "solvent-mediated intermediate state" citation could not
be identified as a specific paper and is not used; the
mechanism itself is documented in Tiwary, Mondal & Berne,
Sci Adv 2017, 3:e1700014 and Brotzakis, J Phys Chem B 2019,
123:1883-1895, which may be cited explicitly as substitutes
for the water-access-path part of H, with the caveat that both
concern interfacial, not buried, salt bridges.

## Audit 3: label-boundary diagnosis (HB)

With the current labels unchanged (distance rule, 3.5 A; our
label has no angle term), decompose the base+win model's
misclassified test rows at lags 10 and 50 by their distance to
the label boundary |dmin(t+lag) - 3.5 A|. Question: are the
errors concentrated at the boundary (label noise / thermal
fluctuation scale) or spread out (model error)?

## Audit 7: positive rates and constant baselines

Per phenomenon x task x lag x test protein: n, positive rate,
constant-prediction Brier / Log Loss, reported alongside the
model scores (thorough application of the standing
report-the-baseline rule).
