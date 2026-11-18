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

### H design fixed (2026-11-18, after arm 3, F, F2 and G)

What the completed results force on the design:
- Arm 3: instantaneous water COUNTS carry signal only when
  realised history is absent; on top of history they add ~0.
  H therefore uses configuration and geometry, not counts,
  and the primary test is on top of base+hist (the current
  best dissociation model), not on top of base alone.
- F2: within a pair, dwells mix ultra-short flickers with
  long holds and successive dwells carry no memory, pointing
  to a fast sub-state (water insertion / contact geometry).
  A configuration at the origin that marks a contested bond
  is the candidate signal.
- G: the remaining dissociation problem is discrimination,
  not calibration; H is judged on AUC, not on Brier repair.

Features (per candidate pair, at the origin frame only, from
the total-trajectory frame 10t under the same user-authorised
exception as arm 3; rectangular MIC, short-range distances
only; correspondence validated by the arm-3 gate -- unwrapped
CA chain Kabsch RMSD < 0.25 A). Charged atoms as in the salt
definition (Lys NZ, Arg NE/NH1/NH2; Asp OD1/OD2, Glu OE1/OE2).
Counter-ion competition (Pylaeva 2018):
  h1 d_cat_neg  min distance from any cation (Na+/K+) to the
                negative residue's charged atoms, capped 10 A
  h2 cat_on_neg 1 if a cation is within 3.2 A of the negative
                charged atoms (contact pair occupying the anion)
  h3 d_an_pos   min distance from any anion (Cl-) to the
                positive residue's charged atoms, capped 10 A
  h4 an_on_pos  1 if an anion is within 3.2 A of the positive
                charged atoms
Water-insertion geometry (Tiwary 2017 / Brotzakis 2019,
interfacial caveat applies):
  h5 bridge_dist min over water O of max(d(w, positive charged
                atoms), d(w, negative charged atoms)) -- the
                best-placed bridging water's longer leg;
                small means a water is poised between the pair;
                capped 6 A
  h6 d_w_mid    min distance from any water O to the midpoint
                of the two charged-group centres, capped 6 A

Build: salt_h_build.py following salt_water_build.py (same
candidate enumeration, base-12 recomputation asserted against
the phen cache, same validation gate); one cache
salt_h_{tid}.npz per trajectory, rows aligned with
salt_water_{tid}.npz.

Evaluation (fixed): same population and protocol as the arm-3
evaluation -- salt candidate pairs, origins >= 49, train 13
proteins, tests 1mix_A / 2qt4_A, lags 10/50/200/900, standard
GBM, rod_eval metrics. Arms: base+hist vs base+hist+H6.
Primary task: dissociation. Formation is run as a control:
the competition mechanism predicts dissociation-specific
value, so equal gains on formation weaken the mechanism
reading (interpretation only, not part of the verdict).
SASA stratification: test rows split at the median pair SASA
(sum of the two residues' origin SASA from the salt2 features)
within each test protein; AUC gains reported separately for
the exposed and buried halves.

Verdict (fixed in advance):
- Signal: base+hist+H6 beats base+hist by >= +0.01 AUC at
  lag 10 on dissociation on BOTH tests, AND the exposed-half
  gain is positive on both tests.
- No signal: lag-10 gain < +0.003 on either test, or the
  exposed-half gain is <= 0 on either test.
- Intermediate: read lag 50 as well; no new features, no
  re-tuning.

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

## Trial F2: static vs dynamic disorder in salt-bridge dwell times

Successor to F (gate failed: aggregate dwell distribution is
strongly non-exponential, KM-vs-exponential max deviation 0.312,
completed-dwell CV 3.25). Literature supplied by the
literature-check thread (findings.md F12-F14): a non-exponential
aggregate survival curve has two distinct possible sources --
static disorder (each pair has its own constant rate; the
aggregate is a mixture of exponentials) and dynamic disorder
(the rate fluctuates within a pair over time; Zwanzig's
fluctuating bottleneck). The aggregate curve cannot distinguish
them; per-pair survival behaviour can. Framework: Hyeon,
Hinczewski & Thirumalai, Phys Rev Lett 112, 138101 (2014).
Stratification-attribute candidate for a later trial if static
disorder dominates: residue prestress (Edwards, Wagner &
Grater, PLoS Comput Biol 8(5): e1002509 (2012)). Supporting
measurement: salt-bridge lifetimes at a protein-DNA interface
span tens of ps to ~100x longer, occupancy 15-97% (Nucleic
Acids Res 44(20): 9990-10002 (2016); interfacial caveat).

Classification: independent pre-registered measurement trial
(same category as F itself), NOT a machine-layer axis value --
it decides what kind of model the dwell process can support,
not a feature combination.

Population and extraction identical to F (12 non-test proteins
x 3 replicas, pairs ever bonded, dwells from the bonded-state
series at 100 ps resolution). Per-pair statistics are computed
only for pairs with >= 30 completed dwells (the count of
qualifying pairs is reported).

Measurements:
1. Per-pair completed-dwell CV: median and IQR over qualifying
   pairs. (F's aggregate CV was 3.25.)
2. Lag-1 correlation of successive dwell durations within each
   qualifying pair: median over pairs.
3. Robustness check for the 100 ps discretisation: per-pair
   fraction of 1-frame dwells vs the geometric (discrete
   exponential) prediction at the pair's own mean.

Decision rule (fixed in advance):
- Median per-pair CV within [0.85, 1.18] (the same band as F's
  gate): static disorder dominant -- pair-specific constant
  rates explain the aggregate non-exponentiality. The natural
  successor is a per-pair-rate model whose rate is predicted
  from pair attributes (separate pre-registration).
- Median per-pair CV > 1.18: dynamic disorder is present
  within pairs; a per-pair constant rate is not an adequate
  description even per pair. Lag-1 correlation > 0.1 then
  supports slowly fluctuating rates; near-zero correlation
  with CV > 1.18 points to fast fluctuations or dwell
  measurement artefacts, read together with check 3.
- If fewer than 50 pairs qualify, the trial is reported as
  underpowered and no classification is claimed.

Execution order: after G and audits 3/7. This trial changes no
evaluation protocol.

Addendum (2026-11-17): the interrogation thread registered the
same measurement as "trial proposal K" (from the same
literature, findings.md F12-F14), additionally proposing to
test whether per-pair rates stratify by structural attributes
(prestress-like quantities, side-chain state, burial). The two
registrations are unified as trial F2 above: classification
first, with the thresholds and minimum counts fixed there. The
attribute-stratification part is NOT folded into F2 -- whether
pair attributes predict the per-pair rate is a modelling
question with its own success criteria, and is reserved as
trial K, to be pre-registered separately if (and only if) F2
classifies the disorder as static-dominant.

## Trial F3: hidden two-state model of the salt-bridge state series

Registered 2026-11-18 (dissociation thread), as the model-form
successor to F2, from the literature-check delivery Q5c
(findings.md F15: Das, Cairo & Coombs, PLoS Comput Biol 5(11):
e1000556 (2009) -- hidden Markov modelling of two-state
switching; F16: Clarkson & Ambjoernsson, J Phys A 58:195004
(2025) -- HMM vs mixture-model comparison for two-state
single-molecule kinetics). Same category as F and F2: a
measurement / model-form trial; it changes no evaluation
protocol and builds no predictor.

Question: F and F2 rejected the memoryless single-rate
picture (dwell CV 3.25 overall; within qualifying pairs,
median CV 1.219, fraction of 1-frame dwells 0.398 vs the
geometric prediction 0.198, lag-1 dwell correlation 0.047).
Audit 3 showed label errors concentrate at the distance
boundary. F3 asks whether the excess ultra-short dwells are
(a) label flicker -- a slower true two-state process read
through a noisy distance rule -- or (b) genuine fast
sub-state dynamics in the true process itself.

Data: the F2 extraction (12 non-test proteins x 3 replicas),
restricted to the F2 qualifying pairs (>= 30 completed
dwells; 326 pairs). For each pair, the full per-frame bonded
state series (100 ps frames, distance rule as in the salt
definition), including censored head/tail segments.

Models (fixed):
- M0 (null): the observed series is the true process; dwells
  are geometric with the pair's own rate (the F/F2 null).
- M1 (HMM): a hidden two-state Markov chain (true bound /
  unbound) whose state is observed through per-state emission
  error probabilities (label noise), shared across pairs;
  transition rates are per-pair. Fitted by maximum likelihood
  (Baum-Welch, implemented directly in numpy; multiple
  restarts, best likelihood kept).

Comparison (fixed): held-out log-likelihood. Each pair's
series is split in half in time; parameters are fitted on the
first half and scored on the second. M1 is supported only if
the total held-out log-likelihood improves over M0 AND the
improvement is positive for >= 60% of qualifying pairs.

Readings (fixed in advance):
- If M1 is supported and the fitted hidden-state dwell
  distributions are near-geometric (completed-dwell CV within
  [0.85, 1.18] for the hidden bound state), the F/F2 anomaly
  is label flicker around a memoryless true process.
- If M1 is supported but the hidden dwells remain
  overdispersed (CV above 1.18), the fast sub-state structure
  is in the true process, not the label.
- If M1 is not supported out-of-sample, the hidden two-state
  form is not the right model shape for these series.
The fitted shared emission error rates are reported either
way (they price the label noise of the distance rule).

## Trial F4: F2 statistics on the HMM-decoded state series

Registered 2026-11-18 (dissociation thread), as the direct
successor to F3. F3's verdict was label flicker: a hidden
two-state Markov chain with shared emission errors beat the
observed-series Markov null out-of-sample (+4876 held-out
log-likelihood, 91.7% of pairs improving), and the hidden
bound-state dwells were near-geometric (median CV 0.943).
F4 asks whether the F2 anomalies survive on the decoded
(true-state) series, i.e. whether F2's "dynamic disorder
present" classification was a label artefact.

Method (fixed): refit M1 of F3 on the FULL series of the
same 326 qualifying pairs (same EM, same restarts, shared
emissions, per-pair transitions), decode each pair's hidden
state path by Viterbi, and recompute F2's three statistics
on the decoded dwells with F2's completed-dwell counting:
per-pair completed-dwell CV (median), lag-1 correlation of
successive dwells (median), and the fraction of 1-frame
dwells vs the geometric prediction 1/mean at the pair's own
mean (medians).

Readings (fixed in advance):
- Label artefact confirmed: median decoded CV within
  [0.85, 1.18] AND the median decoded 1-frame fraction
  within +/- 0.05 of the median geometric prediction. The
  true process is then consistent with per-pair memoryless
  rates, and F2's classification is revised accordingly.
- Genuine sub-states remain: median decoded CV > 1.18.
- Otherwise: mixed, reported as measured.
Circularity caveat (recorded in advance): the decoder is
fitted to the same series it decodes and is biased toward
the model's own smoothness, so F4 is a consistency check on
F3's reading, not independent proof; the independent
evidence remains F3's held-out likelihood.
