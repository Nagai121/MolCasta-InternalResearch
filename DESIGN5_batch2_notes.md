# DESIGN5 battery batch 2 (results_battery3.json) — design notes (working)

Status: batch 1 (results_battery2.json) still running. Batch 2 trials are
chosen from batch-1 results once it completes. Constraints: no overlap
with ENM (DESIGN3), Go CG MD and variants (DESIGN4), DESIGN5 stages 1-3,
or batch-1 trials t1-t5. Same protocol: HB formation lag10, tests
1mix_A / 2qt4_A, recovery ratio.

## ESM embeddings — MOVED to the machine layer (2026-11-17), NOT a batch-2 standalone trial

- **ESM residue embeddings as GBM features**: add per-residue embeddings
  for the donor/acceptor residues to the feature set. Source:
  literature-check thread, idea_supply/findings.md F2-F5. Evidence:
  cryptic-pocket controls: geometry-only AUC 0.498 vs ESM2-only 0.817;
  CryptoBench: ESM2-3B 0.88 vs structure models 0.76.
- Echizen approved including sequence-derived embeddings in the
  "single structure input" spec (2026-11-16). Run as batch-2 trial
  `battery3_esm.py`.
- Model choice (availability/compute): **ESM2 t30_150M_UR50D**
  (fair-esm; HF transformers as fallback). ESMDance was not chosen:
  its weights/code ship via a research GitHub repo, not a package
  index, so availability and reproducibility are worse; ESM2 is also
  the model behind the cited literature numbers. 150M (dim 640) over
  650M/3B because this VM is CPU-only and throttled; extraction is one
  forward pass per protein (14 proteins), so 150M costs minutes.
  torch 2.15+cpu is already in mt-venv; fair-esm still needs a pip
  install at batch-2 start.
- Pair-residue mapping verified: win caches carry d_res/a_res per row,
  indexing the kept-residue sequence from phenomena._res_maps
  (checked 1mix_A: 205 residues, d_res/a_res max 204; 2qt4_A: 94/93).
- Features (68): PCA (fit on training proteins' residues only) to 32
  dims per residue -> donor 32 + acceptor 32; plus cosine(e_d, e_a),
  mean|e_d - e_a|, mean(e_d * e_a), ||e_d - e_a|| / sqrt(640).
- Arms: base14, rich, base+win (reference), base+esm, rich+esm.

## t1 fixed-point compliance (interrogation thread, trial E)

- Teacher probabilities are cross-fitted: battery2_t1.py builds soft
  targets out-of-fold by protein halves (a teacher fitted on one half
  of the training proteins predicts the other half), so no soft target
  was fitted on its own row's label. The split is at protein level
  (stronger than row-level k-fold).
- Matched comparison: student_hard uses the identical regressor
  settings, features [X|R] and capped samples as student_soft; the
  "rich" arm is the plain label-trained classifier on the same
  features/settings. Success = AUC/Brier/LogLoss improve vs label
  learning on both test proteins; failure = no improvement or the
  improvement vanishes. No design change needed; compliance is
  reported with the batch-1 results.

## Slot 2: time audit + last-frame vs time-statistics (audit task 4, high priority)

Mechanical audit of the win caches (definitions from win_build.py):
origin t (origins are 49, 54, ...), window = frames [t-49, t]
(w10 = last 10, w50 = all 50, stats of the D-A distance series +
C-alpha std), state = dist(t) <= 3.5 A, label Y(lag) = dist(t+lag)
<= 3.5 A, X[0] = dist(t).
- Part 1 (audit): regenerate two replicas (1mix_A R1, 2qt4_A R1) with
  an independent copy of the generator loop; require exact agreement
  of origin/d_atom/a_atom/state/Y and W within float tolerance.
  Sampled-row recomputation of W and Y from raw coordinates as a
  second check.
- Part 2 (comparison, training side only): build W1 = the same 17
  statistics computed from the last frame only (window length 1;
  std/slope collapse to 0, frac/runlen collapse to the instantaneous
  bonded indicator) for the 13 training proteins. Inner split fixed
  in advance: validation = 2b0a_A and 5ydn_A (held out of the 13),
  train on the other 11. Arms: base14, base+W1, base+W17. Reading:
  if base+W1 recovers most of base+W17's gain, the "window gain" is
  extra instantaneous coordinate information, not time history; if
  not, it is genuinely temporal.

## Slot 3: trial A — approach-direction force / local stiffness

- Single force evaluation per origin frame (OpenMM, ff14SB + OBC2,
  CutoffNonPeriodic; system built once per protein). Features per
  pair from the forces at frame t only (no trajectory): with
  u = unit(D->A): F_D.u, F_A.u, relative approach force
  (F_A - F_D).u / 2, perpendicular magnitudes for D and A, |F_D|,
  |F_A|, and the same projections for the anchor atoms (donor CA,
  acceptor C) — 10 features, added to rich (arm rich+force).
- Pair-local quantities only; not ANM/ENM collective modes (those
  measured ~0% in DESIGN5 stage 2).
- Success (pre-fixed by the interrogation thread): >= +0.003 AUC
  over rich and the gain disappears when the features are removed
  (rich arm is the ablation). Failure: < +0.003, or replaceable by
  nonlinear transforms of existing distance/angle/SASA features.
- Cost estimate: ~190 origins x 3 replicas x 14 proteins force
  evaluations at ~0.3 s each ≈ 40 min of compute, checkpointed per
  protein. Forces are computed for ALL candidate rows of an origin
  in one evaluation.

## Slot 4: trial B — constrained-minimization reachability (feasibility-gated)

- Mechanism: restrain the D...A pair toward H-bond geometry,
  locally minimize, use required energy change and deformation
  (RMSD of the pair's residues) as features. Not time evolution.
- Gate first (per the fixed design): a small matched subset of
  positive/negative training pairs (same distance/angle strata);
  check (a) per-pair wall time on this VM — OpenMM minimization was
  very slow in the t3 benchmarks (50 LBFGS iterations did not finish
  in 5 min at NoCutoff; use CutoffNonPeriodic + capped iterations and
  MEASURE before committing), and (b) whether relaxation energy
  separates the labels within strata. If either fails, record and do
  not build the full trial.
- Success: relaxation energy adds discrimination after stratifying
  by distance/angle/local density/SASA. Failure: no added
  discrimination after stratification.

## Slot 5: from batch-1 results (TBD)

One slot reserved for the strongest batch-1 direction (distillation /
retrieval / quantile / field refinement), chosen when batch 1 lands.

## Note on t3

Short-MD-at-inference is reported by the parent as a separate input
category (not the standard inference condition); locally t3 stays
not_executed (Colab run on the parent side).

## Reference for interpreting t1 (from the dissociation side, 2026-11-16)

HB dissociation also shows a large true-history gain: base only
0.8904 / 0.8613 -> + true recent trajectory 0.9271 / 0.9272, sustained
at all prediction horizons. So a trajectory-seeing teacher's extra
information is confirmed on the dissociation side as well, not only
for formation. Use when interpreting t1 (teacher-probability
distillation): the teacher's advantage is real on both tasks; the
open question remains how much of it a structure-only student can
absorb.

## Reference 2 (salt bridges, 2026-11-16)

Salt-bridge dissociation shows an even larger true-history gain than
HB formation: base only 0.6717 / 0.8245 -> + true recent trajectory
0.8101 / 0.9326 (+0.138 / +0.108, vs the +0.03 class for HB
formation). The value of trajectory information is larger on the
dissociation side. Reference for interpreting t1/t2: the teacher's
information advantage is phenomenon-dependent and largest where the
structure-only model is weakest.

## Two-layer design (Echizen-approved, 2026-11-17)

- A "machine layer" on the campaign side will run 50-100 trials/day:
  systematic combinations of already-implemented parts, auto
  pre-registered, executed and screened. Fixed screen: best +0.005
  or more on 1mix_A -> automatic confirmation on 2qt4_A -> keeps
  +0.003 or more = "hit".
- This thread's batch work continues as the "direction layer". In
  batch-2+ selection and reporting, explicitly flag any trial that
  would be faster as a combination registered in the machine layer
  than hand-run here; the parent forwards the registration to the
  campaign side.
- If the machine layer finds a hit in trajectory-substitute /
  distillation directions, follow-up study comes back to this thread.
- Note for slot 5 and later picks: pure combinations of existing
  parts (e.g. arm/feature-set permutations of distillation variants)
  are machine-layer material; keep hand-run slots for directions
  that need new implementation or judgment.

## ESM handling change (2026-11-17, via literature check)

ESM embeddings are not a standalone batch-2 trial here. They go to
the campaign-side machine layer as values of a feature-block axis:
ESM2 embeddings, ESMDance embeddings, BackFlip predicted RMSF, GDV
flexibility features (the parent forwarded these 4 as registration
candidates). This thread waits for machine-layer results; if a hit
appears, follow-up study returns here. battery3_esm.py stays on disk
unused for now (it is the follow-up implementation if needed).
Batch-2 slots are therefore: 1 audit + last-frame comparison,
2 trial A (force), 3 trial B (constrained minimization),
4-5 from batch-1 results.

## Trial allocation under the two-layer design (interrogation thread, 2026-11-17)

- Trial E (= batch-1 t1, teacher-probability distillation): stays an
  independent pre-registered trial in this thread. Once the
  implementation is stable, quantities like the distillation weight
  may become machine-layer axes in the future.
- Trials A (approach force / local stiffness) and B (constrained
  minimization reachability): both need not-yet-implemented compute,
  so in batch 2 they are independent pre-registered trials (as
  designed above). After implementation, they can be handed to the
  campaign side as axis values.
- Record: idea_supply/findings.md, section "2026-11-17 試行供給の
  2層設計の承認と、試行案 A〜J の振り分け".

## Machine-layer status on embeddings (campaign reply, 2026-11-17)

- ESM2 embeddings: implemented, in the input-representation axis.
  Measured: embeddings alone (E2) AUC 0.5531 — for HB formation,
  sequence embeddings alone are weak (recorded measurement). The
  decisive test is E1 (added to the best configuration), still
  queued; judged by E1.
- ESMDance: fixed in DESIGN10 as "try next if ESM2 shows a signal";
  after the E1 verdict.
- BackFlip predicted RMSF and GDV flexibility features: registered
  as candidates; added as axis values once precomputed for the 14
  proteins; priority below the embedding family.
- Batch-2 selection proceeds on this premise: no embedding work in
  this thread unless a machine-layer hit sends follow-up here.

## Reference 3 (initial-frame water placement, dissociation side, 2026-11-17)

Water placement at the starting frame carries real signal only when
no history features are present (+0.06 class on 2qt4_A); stacked on
top of history features it is ~zero in all 4 conditions. Static
environment information is subsumed by the realised history — the
DESIGN5 reading reproduced for water. Premise for batch-2 trials
that add static environment information (trials A and B): expect at
best the same ~20% recovery band unless the quantity is not a
function of the recent history at all.

## Reference 4 (0.95 campaign + embeddings, 2026-11-17)

0.95 campaign at trial 34: best AUC 0.9291 (+0.0004 over trial 9's
0.9287); band 0.9249-0.9291; no hit. Embedding measurements:
embeddings alone 0.5531; trial 11 (base + rich + embeddings) 0.9268,
did not beat the best. The formal E1 verdict (embeddings added to
the best configuration) is not yet shared by the campaign side.
Batch-2 premise unchanged: embeddings stay with the machine layer.

## E1 verdict (interrogation thread, 2026-11-17) — FINAL

Trial 11 IS E1: base + rich + ESM2 embeddings, AUC 0.9268, below the
0.9317 threshold -> no signal. E2 (embeddings alone) stays 0.5531.
Recorded measurement: ESM2 embeddings carry no signal for this task.
E3 (trial 37) is still queued (threshold >= 0.9305); if it
surprises, follow-up returns to this thread, but batch-2 selection
proceeds as if embeddings are closed.

## Reference 5 (trial F2 verdict, salt-bridge dissociation, 2026-11-17)

F2 verdict: dynamic disorder present. Over 326 pairs with >= 30
completed dwells, the per-pair dwell-time CV median is 1.219, above
the pre-fixed band [0.85, 1.18] -> the "constant rate per pair"
picture fails. Successive-dwell correlation median 0.047 (no slow
rate drift). One-frame dwells are a median 0.398 of stays, ~2x the
geometric prediction. Reading: within a pair, short blinks and long
stays mix with no memory between successive stays — a fast substate
structure. Trial K (predict a constant rate from pair attributes)
was withdrawn because its static-domination premise fails.
Implication if batch 2 ever takes a salt-bridge slot: do not spend
it on per-pair rate prediction; target within-pair mixture
properties (blink propensity, long-stay fraction) instead. This is
salt-bridge material only; it does not change the HB-formation main
line of this battery. Detail: interrogation findings.md (v9) and
DESIGN11 on the dissociation side.

## Reference 6 (interrogation v10, 2026-11-17)

- 0.95 campaign: trials 35-185 (123 more). Best updated to trial 38,
  AUC 0.9293, only +0.0002 over trial 34; band 0.9216-0.9293. No
  machine-layer hit. Nov 17: 138 completed, 0 hits.
- Embeddings E3 measured: trial 37 AUC 0.9256, below the 0.9305
  threshold -> no signal. All three direct embedding comparisons
  (E1/E2/E3) show no signal. This backs the decision not to spend
  batch-2 slots on embeddings.
- Audit 3: 60-70% of errors concentrate within 0.3 A of the label
  boundary. Audit 7: the salt-bridge dissociation base model loses
  to constant prediction, while the history model wins.
- t3 (short real MD, Colab): 12/42 replicas done, still running; no
  verdict yet, progress only.
- No new trial proposals.

## Correction to Reference 6 (v10 follow-up, 2026-11-17)

- E3 mapping confirmed by the campaign side: trial 37 is trial 2's
  configuration plus embeddings, AUC 0.9256, below the 0.9305
  threshold -> no signal. Adding ESM2-650M in this form is confirmed
  no-signal.
- ESMDance and 3B remain UNTESTED. Embeddings as a whole are not
  closed: if batch 2 considers embeddings, only these two are
  untested candidates. Note: ESMDance is gated in DESIGN10 as "try
  next if ESM2 shows a signal", which has not been met — using it
  would need a fresh decision (parent call, not unilateral).
- Trial 41's 0.9244 is trial 34's configuration measured on 2qt4_A,
  not the current best (trial 38). Do not confuse with the best
  update.
- Nov 17 completed count corrected: 138 -> 142.

## Scope allocation vs the two new experiment threads (interrogation, 2026-11-18)

- Two new threads exist on the experiment side: "fully change the
  search scope" (different input representation AND model mechanism)
  and "half change the search scope" (keep the base, change half the
  axes). Interrogation-converted proposals now arrive with a scope
  estimate attached.
- Trial E (distillation) is "half change" in scope but is NOT
  transferred: it runs here as t1 (already complete; chain has moved
  to t2/t4/t5).
- Batch-2 selection must avoid duplicating the two new threads'
  scopes. Boundary as recorded here: the audit slot is an audit, not
  a search trial (no overlap). Trials A and B remain independent
  pre-registered trials in this thread because their compute is
  unimplemented (per the 2026-11-17 allocation); once implemented,
  their axis-combination variants belong to the campaign side. The
  remaining batch-2 slot(s) must not be pure axis combinations of
  existing parts (machine-layer / half-change material) — they need
  new implementation or judgment.
- Campaign status: >190 trials issued, best still AUC 0.9293; this
  fact is material in interrogation v12.

## Reference 7 (trial G status + salt-bridge intermediate, 2026-11-18)

- Trial G (calibration vs discrimination separation via temperature
  scaling) runs on the dissociation side; do NOT duplicate here.
  HB side: 4 blocks remain; salt-bridge side: 4 blocks complete.
  Final verdict after the HB side finishes.
- Salt-bridge intermediate: calibration and discrimination did
  separate. A single global temperature is almost harmful. Per-time
  temperatures transferred at 1mix_A 90 ns (nearly matching the upper
  bound) but did NOT transfer at 2qt4_A 90 ns (much worse). AUC does
  not move under calibration (1mix_A base 90 ns stays 0.586).
- Batch-2 implication: pure calibration is protein-unstable and
  cannot fix discrimination; not a batch-2 slot candidate here.

## Reference 8 (DESIGN12 trial X1 verdict — read t5 against it, 2026-11-18)

- X1 (learned probability field, analytic LPD): main arm AUC 0.9007
  / Log Loss 0.1655 -> meets the failure condition; the isotropic
  Gaussian field form is closed.
- Separation that matters: the diagnostic control using spreads
  MEASURED from the real trajectory also scored AUC 0.8981, no
  better than the main arm. This time it is not information
  shortage — the analytic model form cannot use the information.
- Implication for batch-1 t5 (field distillation): t5 also derives
  distance probabilities analytically from predicted spreads, so the
  analytic form may cap it even if spread prediction is accurate.
  Read t5 with this separation in mind. One structural difference
  to keep in the reading: in t5 the analytic probabilities are
  FEATURES for a GBM (the GBM can correct the form), whereas in X1
  the analytic form WAS the final model. t5's pre-registration is
  unchanged; this note only guides interpretation.
- Next on the fully-change side: X2 (neural model with ESM2
  embeddings as the main representation) is running.

## Reference 9 (trial G final verdict, interrogation v15, 2026-11-18)

- Trial G final verdict (DESIGN11): for HB dissociation there is no
  calibration shortfall. Temperatures decided on the training side
  are ~1, improvements only in the third decimal, and even the
  test-fitted upper bound is ~zero.
- For salt-bridge dissociation, calibration and discrimination
  separate. Per-time temperatures transfer for the 1mix_A type but
  not for the 2qt4_A type; long-horizon calibration drift is
  protein-dependent. A common temperature is almost harmful; AUC
  does not move under calibration.
- Campaign: trials 0-246 (203 recorded); Nov 18 so far 26 recorded,
  max 0.9260; best still trial 38 AUC 0.9293.
- No new advanced-model answer; no conversions to trial proposals.

## Reference 10 (trial H verdict + F3 pre-registration, v17, 2026-11-18)

- Trial H (solvent-competition configuration features, dissociation
  side) completed: no signal. Added to base + history for
  dissociation @1 ns: 1mix_A +0.0011 / 2qt4_A -0.0020; no gain under
  SASA stratification or on the formation side (control). Same
  pattern as the starting-frame water features: what the
  starting-frame solvent configuration knows is contained in the
  realised history. Batch-2 implication: do not stack
  solvent-configuration features on top of history features.
- F3 (hidden 2-state model on salt-bridge dwell series, held-out
  likelihood comparison) pre-registered in DESIGN11 on the
  dissociation side (from F15/F16). Not duplicated here.

## Batch 2 — final design (fixed 2026-11-18, after batch 1)

Batch-1 verdicts that shape this selection:
- t1 soft distillation: recovery 22.4% / 17.8% (success condition
  met, small effect). t4 quantile: 23.1% / 10.5% (no gain over mean
  distillation). t5 field: 16.0% / 14.9% (1mix below rich; analytic
  field form capped, as DESIGN12 X1 found). t2 retrieval: 2.7% /
  1.8% (negative). t3 not executed locally (Colab).
- Pattern: every structure-only route lands in the 0-23% recovery
  band. No more distillation variants (machine-layer axis material).
  Slots below need new implementation or judgment, and none is a
  pure combination of existing parts.

### Slot 1: battery3_audit — time audit + window-length ladder (audit task 4, high priority)

- Mechanical audit: regenerate two replicas (1mix_A R1, 2qt4_A R1)
  with a faithful copy of the win_build loop; require exact
  agreement of origin / d_atom / a_atom / state / Y and W within
  float tolerance for all rows. Definitions: window = frames
  [t-49, t]; state = dist(t) <= 3.5 A; label Y(lag) = dist(t+lag)
  <= 3.5 A.
- Comparison (training side only): build W1 / W5 / W10 = the same 17
  statistics computed from the last 1 / 5 / 10 frames, for the 13
  training proteins. Inner split fixed in advance: validation =
  2b0a_A and 5ydn_A, train on the other 11. Arms: base14, base+W1,
  base+W5, base+W10, base+W17.
- Pre-fixed reading: W1 recovers >= 50% of W17's gain -> the gain is
  instantaneous coordinate information, not time history. W1 ~ 0
  with W5/W10 interpolating -> genuinely temporal history.
- Shared builder: battery3_build_common.py (faithful per-origin
  generator from win_build).

### Slot 2: battery3_force — trial A (approach-direction force / local stiffness)

- One OpenMM force evaluation per origin frame (ff14SB + OBC2,
  CutoffNonPeriodic; system built once per protein). 10 features per
  pair from forces at frame t only: with u = unit(D->A): F_D.u,
  F_A.u, (F_A - F_D).u / 2, perpendicular magnitudes for D and A,
  |F_D|, |F_A|, and the same projections for the anchor atoms
  (donor CA, acceptor C). Arms: base14, rich, base+win, rich+force.
- Success (pre-fixed): >= +0.003 AUC over rich on both test
  proteins. Failure: < +0.003, or the gain is replaceable by
  nonlinear transforms of existing features (checked by ablation:
  rich is the no-force control).
- Pair-local only; not ANM/ENM collective modes (DESIGN5 stage 2
  measured ~0%).

### Slot 3: battery3_minimize — trial B (constrained-minimization reachability, feasibility-gated)

- Gate first: 40 matched positive/negative pairs (same
  distance/angle strata) from training proteins. Measure (a)
  per-pair wall time (CutoffNonPeriodic OBC2, capped iterations)
  and (b) whether relaxation energy separates the labels within
  strata. If per-pair time > 60 s or no separation -> record
  not_executed with the reason and do not build the full trial.
- Full trial (only if the gate passes): restrain the D...A pair
  toward H-bond geometry, locally minimize, use required energy
  change and deformation (RMSD of the pair's residues) as features.
- Success: relaxation energy adds discrimination after stratifying
  by distance/angle/local density/SASA. Failure: no added
  discrimination after stratification.

### Slot 4: battery3_compete — donor/acceptor competition at the origin frame

- For each candidate pair, from the origin-frame coordinates only:
  competing acceptors for the donor and competing donors for the
  acceptor within 4 A: count, minimum distance, minimum angle
  quality (cos), sum of 1/d, and the best competitor's distance.
  New implementation (origin-loop build); connects to the LPD
  "pair joint history is lost under independence" reading and to
  ROD's relational core, and to audit 3 (60-70% of errors within
  0.3 A of the label boundary — competition may decide near-boundary
  cases).
- Arms: base14, rich, base+win, rich+compete. Success: >= +0.003
  AUC over rich on both tests. Failure: < +0.003.

### Slot 5: battery3_margin — boundary-margin training weights

- Train the rich arm with sample weights from the label-time margin:
  w = 1 - exp(-|d(t+10) - 3.5| / 0.3 A), computed for TRAINING rows
  only (d at t+10 from the trajectory; a training-side label
  quantity, not a test feature). tau = 0.3 A from audit 3. Same
  features, same samples, same settings; only the weights differ.
  Arms: rich (unweighted) vs rich-margin (weighted).
- Success: >= +0.003 AUC on both tests vs unweighted rich.
  Failure: < +0.003, or worse. Tests whether boundary label noise
  caps the model.

### Not taken (with reasons)

- Embeddings (ESM2): machine layer, E1/E2/E3 all no-signal; ESMDance
  and 3B untested but gated (DESIGN10) — no batch-2 slot.
- Salt-bridge slots (F2 mixture properties): protocol here is HB
  formation lag10; recorded for a future salt-bridge batch.
- Solvent-configuration features: trial H showed no signal on top
  of history; not stacked.
- Pure calibration: trial G final verdict (no calibration shortfall
  for HB dissociation; protein-unstable for salt bridges).
- Pure combinations of existing parts: machine-layer / half-change
  thread material, not hand-run here.
