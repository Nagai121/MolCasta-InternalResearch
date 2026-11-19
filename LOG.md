# ROD physical-filter survival measurement (throwaway prototype, 2026-11-15)

Question: after ROD's hard physical filter ("drop only pairs that cannot
possibly matter"), how many candidate pairs survive per residue/atom, and
does the filter ever drop a pair that actually forms the phenomenon
(false negatives)? No learning involved; filter part only.

Rules measured (phenomenon = inter-residue contact formation, Calpha <= 8 A):
- R1 reachability: keep pair iff minimum-image distance at t <= R_reach.
- R2 sequence neighbours |i-j| < 2 excluded (always on at residue level).
- R3 variant: also exclude pairs already in contact at t.
- R4 type rule (H-bond context, atom level): only (N donor, O acceptor)
  pairs are candidates; truth = N...O <= 3.5 A.

Systems (synthetic, C-alpha Langevin; time labelled by RMS displacement):
- Molten globule: harmonic bonds + LJ all pairs. RMS disp: lag5 1.4 A,
  lag25 2.5 A, lag100 3.9-4.1 A. Density ~308 A^3/residue.
- Go model (folded regime): native contacts from an equilibrated globule
  frame get LJ minima at native distance, non-native repulsive-only.
  Displacement plateaus: RMS lag100 1.7 A, lag300 2.0 A.
- Uniform dilute fixture (MiniTopol bench workspace, 1333 A^3/residue):
  survival geometry only (dynamics are a rigid drift, no FN meaning).
Verification: vectorized candidate/contact sets == njit brute force,
exact, on a test frame. Seeds 1 vs 2 (Go, N=128): survival within ~5%.

## Results

Folded (Go) regime, FN = 0 points:
  N=128: lag5 R12 -> 33/res; lag25 R14 -> 49/res; lag100 R16 -> 67/res
  N=384: lag5 R12 -> 38/res; lag25 R14 -> 57/res; lag100 R14 -> 58/res
  FN-safe radius barely grows with lag (displacement plateaus).
Molten globule, FN = 0 points:
  N=128: lag5 R14 -> 52/res; lag25 R18 -> 93/res; lag100 saturates
  N=384: lag5 R14 -> 61/res; lag25 R18 -> 113/res; lag100 R24 -> 219/res
  FN-safe radius grows with the displacement tail (max ~13 A at lag100).
R3 (exclude already-in-contact): removes a constant ~11-12/res at any R
  (~20% at R14, ~10% at R20); FN unchanged by construction.
H-bonds (Go N=128, decorated backbone N/CA/C/O):
  type rule at R6 -> 0.98 candidates/atom (3.9/res), FN = 0 at all lags;
  R5 -> FN 0.03-0.06%. No-type baseline at R6: 8.37/atom (type rule ~8.5x).
  FN at R4 is 21-24% (pairs flickering across the 3.5 A boundary).
Uniform dilute: R14 -> 14.7/res (vs ~50-60 in globules; density ratio
  explains the factor, survival ~ local density x sphere volume).

## Reading
- Survival per residue is ~independent of system size (128 vs 384 differ
  by surface fraction only): the filter IS O(1) per residue in N. But the
  constant is set by geometry: density x (4pi/3) R^3, with R set by the
  phenomenon's length scale plus the displacement tail over Delta.
- For residue contacts in folded proteins: ~35-80 candidates/residue.
  All-pairs at N=384 is 383/residue, so the filter buys ~5-10x, not the
  orders of magnitude a naive reading of "drop the impossible" suggests.
- For short-range typed phenomena (H-bonds): ~1 candidate/atom. The type
  rule and the short length scale do the heavy lifting (~8.5x from types
  alone at fixed R, and the FN-safe R itself is 5-6 A instead of 12-16 A).
- In unfolded/molten states at long Delta, the FN-safe radius grows
  toward the system size and the filter degenerates; ROD's efficiency
  claim is a folded-state, bounded-Delta claim.
- Caveats: toy C-alpha models, no side chains, H-bond truth ignores
  angles, decoration geometry idealized, formed-event rates in the
  molten globule are far above a real folded protein's. Numbers are
  first-order estimates for the filter design, not measurements of ROD
  itself (which does not exist yet).

## Addendum 2026-11-15 12:09 JST — N=1000 molten check
Generation finished after the main report; survival measured with the
same script (verify: vectorized == njit brute force, exact).
traj_n1000_s1/survival.json, 150 frames used after 150-frame equilibration.
Molten globule, N=1000, FN = 0 points:
  lag5 R14 -> 63.8/res (N=384 molten: 61/res)
  lag25 R20 -> 158.6/res (N=384 molten: R18 -> 113/res; at R18 N=1000
    has 1 FN in 208,265 formed events, so the exact-zero radius is one
    step larger — consistent with the longer displacement tail,
    max 8.7 A at lag25)
  lag100 R24 -> 245.1/res (N=384 molten: 219/res)
Reading: per-residue survival at N=1000 stays within ~5-12% of N=384,
so the "O(1) per residue in N" reading survives the size step — in the
molten regime. This is not a folded-state N=1000 check (no Go N=1000
trajectory was generated); the folded claim still rests on N=128 vs 384.

## Follow-up: same measurement on a MiniTopol-converted trajectory

The Go N=384 trajectory was decorated to backbone heavy atoms, written as
GRO+XTC, converted with MiniTopol (tid 394d390252ff3c3c11e00150146d5b0a),
and read back through Registry.blocks. Roundtrip position error vs the
source: mean 0.0005 A, max 0.0009 A (XTC/AGX quantization).
Contact survival and FN on the converted trajectory are identical to the
pre-conversion numbers at every reported (lag, R) point. H-bonds measured
on the converted atoms directly: R6 -> 1.15 candidates/atom, FN 0 except
1/17629 at lag100 (a boundary pair flipped by quantization); R5 -> FN
0.01-0.03%. Conclusion: the filter measurement pipeline runs unchanged on
MiniTopol-converted data, which is the form MolCasta will actually eat.

## Pair storage (CSR), measured
Residue candidates at R14/R16 built as CSR (int32 offsets + uint32
indices): 4.1 bytes/pair including offsets. 30M pairs = 120 MB of
indices; 100M pairs ~ 400 MB. Even with per-pair features (8 x float16
= 16 B/pair), 30M pairs stay ~600 MB. Storage is not the constraint;
per-pair NN evaluation cost is.

## Follow-up 2: first learning experiment (H-bonds only, 14 trajectories)

Setup: 14 Go-model trajectories (128x6, 192x2, 256x3, 384x3; different
folds via different native maps), ALL converted through MiniTopol and
read back; features built from the converted atoms. Task: among ROD
filter survivors (type rule N->O, |i-j|>=2, d_NO(t) <= 6 A) not H-bonded
at t, predict P(N...O <= 3.5 A at t+lag). 9 single-frame features
(d_NO, d_CACA, log seq-sep, two angle cosines, neighbour counts, burial).
Split BY TRAJECTORY: train 11, test 3 held-out (128_s6, 256_s2, 384_s3).
550k samples at lag25 (pos rate ~4.9%), 418k at lag100.

Results (test, lag25): distance-only logreg AUC 0.942 / AUPRC 0.363;
all-feature logreg 0.950 / 0.391; MLP (32,16) 0.954 / 0.409 (base rate
AUPRC 0.049). Log loss 0.102 vs 0.197 for the base rate. Train metrics
match test at every model: no generalization gap across unseen folds
and sizes. Lag100 is essentially identical (MLP AUC 0.954) -- in the
folded regime, current geometry dominates and the horizon barely
matters. Largest coefficients: d_NO (-2.1) and log seq-separation
(-2.5); angle cosines +0.2..+0.36; context features small negative.
Calibration (MLP, test): predicted bins track empirical frequencies
well (0.03-0.07 -> 0.034; 0.07-0.15 -> 0.099; 0.15-0.30 -> 0.215),
slight overconfidence at 0.30-0.60 (empirical 0.386).

Caveats: toy Go model, poly-ALA backbone only, H-bond truth ignores
angles, no solvent or side chains, decorated geometry. Real MD will be
harder. This is an existence proof for the pipeline shape:
ROD filter -> per-pair features -> calibrated probability, trained on
a dozen trajectories, generalizing across trajectories.

## Follow-up 3: real ATLAS trajectories (standard path, TPR+XTC)

Fetched via MiniTopol's AtlasClient (kind=analysis) and imported with
import_atlas(hydrogen_bonds=True): 2qt4_A (95 res), 2w0g_A (129),
3hvv_A (167), 1mix_A (206); 3 replicas x 100 ns each, 1001 frames at
100 ps, protein heavy atoms only after conversion. Import findings:
coordinates complete for all 12 replicas; MiniTopol's TPR-based
hydrogen-bond store completed only for 2qt4_A and 1mix_A -- for 2w0g_A
and 3hvv_A the checker rejected the source topology ("not an ordered
subset of TPR"), so bonds/HB were unavailable there. Labels therefore
use the uniform distance rule (N...O <= 3.5 A) as in the synthetic
study. Donor rule adds real chemistry: PRO backbone N cannot donate
and is excluded. Same 9 features, same filter. Split BY PROTEIN.

Results (MLP, held-out protein):
- test=1mix_A, lag 10 frames (1 ns): AUC 0.916, AUPRC 0.510 (base
  0.107), logloss 0.207 vs base-rate 0.341; train AUC 0.931 (small gap).
- test=1mix_A, lag 50 (5 ns): AUC 0.911, AUPRC 0.502 -- horizon
  degradation is small on real data too.
- test=2qt4_A, lag 10: AUC 0.935, AUPRC 0.427 (base 0.056).
Distance-only logreg: AUC 0.89-0.93; all-feature logreg between the
two. Positive rates vary strongly by protein (5.5% 2qt4 ... 19.2%
2w0g, the alpha-helical one) -- the phenomenon's base rate is a
property of the fold, which a per-protein intercept would absorb.

vs synthetic (Go, poly-ALA): AUC 0.954 with no gap. Real data is
harder (0.91-0.94, small MLP gap) but the same pipeline shape --
ROD filter, per-pair features, per-pair probability -- transfers to
unseen real proteins. Caveats: 4 proteins, backbone-only phenomenon,
distance-rule labels, no side-chain H-bonds.

## Follow-up 4: how far does accuracy go? (features v2, stronger models,
## data scaling on both axes)

v2 features (37): v1 + full 4x4 backbone distance matrix for the pair,
virtual-H geometry (d_HO, cos_NHO), satisfaction state (donor/acceptor
already bonded, 2nd-nearest competitor), residue-type indicators, local
bend. Test protein fixed: 1mix_A (lag 10 = 1 ns).

Model comparison (7 training proteins, 400k subsample):
  v1: logreg AUC .904 / MLP .919 / HistGBM .918
  v2: logreg .914 / MLP .914 / HistGBM .920 (AUPRC .530, logloss .202)
v2 mainly helps the linear model (it linearizes the geometry);
HistGBM+v2 is the best overall but only ~+.002 over v1 MLP.

Learning curve, proteins axis (HistGBM v2, 60k samples/protein):
  1 protein .898 / 3 proteins .918 / 7 proteins .920 / 9 proteins .921
Learning curve, samples axis (7 proteins, stride-2 pool 3.12M):
  105k .919 / 420k .920 / 3.12M .921 (logloss flat ~.20)
Within-protein reference (1mix R1+R2 -> R3): AUC .931, AUPRC .578.
Calibration of the 7-protein HistGBM on 1mix: predicted bins track
empirical frequencies across the full range (0.10-0.20 -> .151;
0.35-0.55 -> .397; 0.55+ -> .636). Permutation importance: d_NO .066,
d_CAO .031, d_HO .020, d_CACA .019, d_NCA .015, cos_angle_N .015,
log_seqsep .008; residue-type and satisfaction features below top 10.

Conclusion: with single-frame backbone geometry, cross-protein
H-bond formation prediction saturates at AUC ~0.92 / AUPRC ~0.54 /
logloss ~0.20. Both data axes flatten by ~3-7 proteins / ~400k
samples; the within-protein reference (.931) sits only ~.01 above,
so the protein-generalization gap is small and the remaining error
is mostly information the features do not contain (side chains,
solvent, dynamics) plus intrinsic stochasticity. Model class is not
the bottleneck. ATLAS downloads also slowed drastically mid-study
(~45 KB/s, one truncation failure on 2ygs_A); the fetch of the
remaining proteins continues in the background but the curve has
converged, so it cannot change the conclusion materially.

## Follow-up 5: three-metric evaluation with baselines (user request)

Same conditions as the ceiling study (HistGBM + v2, 7 training
proteins capped at 60k samples each, test = 1mix_A, 246,050 samples,
test positive rate 0.1074, lag 10 = 1 ns). Accuracy threshold = 0.5.

  model                     AUC     Acc@0.5  Brier
  HistGBM + v2 (main)       0.9201  0.9066   0.0651
  logreg, d_NO only         0.8957  0.8924   0.0716
  constant = base rate      -       0.8926   0.0959
  all-negative (majority)   -       0.8926   0.1074

Brier skill score of the main model vs the constant baseline: 0.321.
Accuracy is nearly uninformative at this positive rate: the trivial
all-negative predictor already scores 0.8926, and the distance-only
model's accuracy (0.8924) is even slightly BELOW it, while its AUC
and Brier show real skill. AUC and Brier are the meaningful metrics
here; accuracy is reported for completeness with its threshold.

## Follow-up 6: standard metric set revised (user decision, 2026-11-15)

Standard metrics for ROD/MolCasta prediction evaluation are now
AUC, Brier, Log Loss, ECE (Accuracy removed). Implementation fixed in
rod_eval.py: ECE = equal-width bins over [0,1], 15 bins,
frequency-weighted mean |empirical freq - mean predicted prob|.

Same conditions as before (HistGBM + v2, 7 training proteins,
test = 1mix_A, pos rate 0.1074, lag 10):
  HistGBM + v2        AUC .9201  Brier .0651  LogLoss .2010  ECE .0055
  logreg, d_NO only   AUC .8957  Brier .0716  LogLoss .2211  ECE .0047
  constant base rate  AUC -      Brier .0959  LogLoss .3410  ECE .0009

Caution recorded: ECE alone ranks the constant predictor best
(.0009) because it measures only average calibration, not
resolution. It must always be read together with AUC/Brier/LogLoss.
The main model's ECE of .0055 is small in absolute terms
(~0.55 percentage points of weighted calibration gap).

## Follow-up 7: ECE dropped (user decision, 2026-11-15)

Standard metric set is now AUC, Brier, Log Loss (3 metrics).
rod_eval.py updated accordingly. Calibration will be checked with
calibration curves when needed instead of a headline ECE number.
Reference values under the standard conditions remain: main model
AUC .9201 / Brier .0651 / LogLoss .2010; constant baseline
Brier .0959 / LogLoss .3410.

## Follow-up 8: Brier / Log Loss vs data volume (both axes)

Standard metrics (rod_eval) along the learning curves. HistGBM + v2,
test = 1mix_A (pos 0.1074), lag 10. Constant baseline for reference:
Brier .0959, LogLoss .3410.

Proteins axis (60k samples/protein):
  1 protein    AUC .8976  Brier .0808  LogLoss .2461
  3 proteins   AUC .9182  Brier .0658  LogLoss .2030
  7 proteins   AUC .9201  Brier .0651  LogLoss .2010
  10 proteins  AUC .9214  Brier .0647  LogLoss .1999
Samples axis (7 proteins, stride-2 pool):
  105k         AUC .9187  Brier .0657  LogLoss .2030
  420k         AUC .9201  Brier .0652  LogLoss .2012
  3.12M        AUC .9208  Brier .0652  LogLoss .2078

Both proper scoring rules track AUC: nearly all improvement arrives
by 3 proteins / ~200-400k samples, then the curves are flat within
~.001-.002. Data volume is not the bottleneck for probability
quality either.

Note on the 3.12M point: Brier is identical to the 420k point and
AUC is +.0007, but LogLoss is WORSE (.2078 vs .2012). With fixed
400 iterations on 7.4x more data the model outputs sharper
probabilities; Log Loss punishes confident mistakes heavily while
Brier (bounded) does not move. Same direction as the earlier
stride-2 run (.2047 at full data). More data with fixed capacity
slightly degrades Log Loss even as ranking stays flat.

## Follow-up 9: improvement loop toward AUC>=.950 / Brier<=.03 /
## LogLoss<=.07 (user-set targets, same task definition)

Iterations (HistGBM family, v3 = 59 features incl. side-chain
competition, phi/psi, HB-network context, packing; test = 1mix_A,
lag 10, 7 training proteins at 60k cap unless noted):
  v2 best (previous)        AUC .9201  Brier .0651  LogLoss .2010
  iter1 v3 + base GBM       AUC .9201  Brier .0651  LogLoss .2012
  iter2a v3 + tuned GBM     AUC .9201  Brier .0652  LogLoss .2013
  iter2b + isotonic calib   AUC .9194  Brier .0655  LogLoss .2030 (worse)
  iter3 GBM+MLP ensemble    AUC .9207  Brier .0651  LogLoss .2009
  within-protein v3 ref     AUC .9333  Brier .0604  LogLoss .1869

Verdict: targets NOT reached and not reachable under this task
definition. Every independent lever (features v2->v3, model class,
tuning, calibration, ensembling, data volume on both axes) lands on
AUC .920 / Brier .065 / LogLoss .201, and even the within-protein
reference (same protein, other replicas) reaches only .933 / .060 /
.187. The best model's LogLoss ~.20 estimates the conditional
entropy of the outcome given a single structure; LogLoss .07 would
require the 1-ns future to be almost fully determined by the input,
which thermal fluctuations preclude (empirically, predictions at
p>=.55 realize only ~64%). Reaching the targets requires changing
the task, not the model: shorter horizon, multi-frame/velocity
inputs (breaks the MolCasta input contract), or a more
deterministic phenomenon/regime. Decision left to Echizen.

## Follow-up 10: model size and compute cost (measured on this VM,
## ~1.5 shared CPUs; a normal desktop will be faster)

HistGBM (400 trees, 63 leaves): v2 (37 feats) pickle 2.01 MB,
34,125 nodes total; v3 (59 feats) 2.03 MB, 34,000 nodes.
Training on 420k samples: 55 s (v2) / 67 s (v3).
Inference: 16.8 us/sample (v2) / 19.8 us/sample (v3); the full
246k-sample test set predicts in ~4-5 s; one structure's candidate
set (~1,300 pairs) takes tens of ms.
Feature extraction dominates: 35 ms/frame (v2) / 45 ms/frame (v3)
for a 95-residue protein in the current Python implementation
(~150 us per candidate pair, ~10x the model cost), growing roughly
quadratically with residue count.
MLP (59->64->32->1) is ~6k parameters (~24 KB) by construction.

## Phenomenon x horizon expansion (2026-11-15 evening)

Design: DESIGN.md in this repo (criteria, lag grid 0.1-90 ns,
split by protein: train 13 ATLAS proteins, test 1mix_A; HistGBM
400 iters; ECE reinstated per Echizen's instruction, equal-width
15 bins). Persistence is the dissociation model read inversely
(p = 1 - p_dissoc); its AUC/Brier/LogLoss/ECE coincide with the
dissociation values by construction, so the tables list them
identically - this is a mathematical identity, not a copy error.
Full numbers: results/grid_results.csv (90 cells) and
results/curve_results.csv (36 fits).

AUC by horizon (test 1mix_A):

| phenomenon / task | 0.1 ns | 1 ns | 10 ns | 90 ns |
|---|---|---|---|---|
| HB formation | 0.935 | 0.920 | 0.909 | 0.891 |
| HB dissociation | 0.895 | 0.890 | 0.892 | 0.897 |
| salt formation | 0.898 | 0.837 | 0.797 | 0.702 |
| salt dissociation | 0.692 | 0.656 | 0.630 | 0.597 |
| contact formation | 0.970 | 0.957 | 0.938 | 0.901 |
| contact dissociation | 0.886 | 0.869 | 0.856 | 0.832 |

Findings:
- Contact formation is the most predictable task at every horizon
  (AUC 0.97 -> 0.90 over 0.1-90 ns); the min-heavy-atom distance at
  t is nearly decisive at short horizons. It clears the earlier
  H-bond 1 ns level (0.92) even at 90 ns.
- General H-bonds (side chains included) at 1 ns formation give
  AUC 0.920, identical to the earlier backbone-only result:
  widening the phenomenon does not cost accuracy.
- HB dissociation AUC is horizon-independent (~0.89 everywhere):
  which bonds are fragile is a property of the structure at t.
  Its Brier skill vs the constant baseline IMPROVES with horizon
  (+0.28 -> +0.36) because the event rate rises.
- Salt bridges are the failure case. Formation decays steeply
  (0.90 -> 0.70, Brier skill ~+0.07 -> 0.00). Dissociation is
  worse than the constant baseline on Brier/Log Loss at >= 1 ns
  (skill -0.12 to -0.33, ECE 0.14-0.28): the model is confidently
  wrong. Test counts are small (n ~ 5-6k, 507 at 90 ns) and formed
  salt bridges in folded proteins are mostly stable, so the few
  breaks are dominated by fluctuations the single frame does not
  determine. Single-frame salt-bridge dissociation probabilities
  should not be trusted beyond ~0.1 ns.
- Learning curves (proteins 1 -> 3 -> 7 -> 13) saturate by ~7
  proteins at every horizon tested (0.5 / 5 / 50 ns); 13 proteins
  adds <= +0.006 AUC over 7. Longer horizons gain slightly more
  from added proteins (HB formation 50 ns: +0.035 from 1 to 13)
  but still saturate - the bottleneck remains the information in
  a single structure, not data volume.

## GNN (coordinate-input) vs hand-crafted features (2026-11-15 night)

Question from Echizen: if parameters/representation learning are
the lever, does a model that learns from coordinates beat the
hand-crafted features? Setup: residue-graph GNN - AA embedding,
2 GINE-style message-passing layers (hidden 48; edges C-alpha
<= 12 A with RBF features of CA-CA / N-O / O-N distances), pair
head on [h_i, h_j, h_i*h_j, raw pair geometry]; 23,809 params.
Ablation: same head without message passing (12,001 params).
Task identical to the v2 study (backbone H-bond formation,
lag 10 = 1 ns, train 13 proteins, test 1mix_A); candidate counts
and positives verified to match the v1 caches exactly.

| model | AUC | Brier | LogLoss | ECE |
|---|---|---|---|---|
| distance-only logreg | 0.896 | 0.0716 | 0.2211 | 0.0047 |
| NN, pair geometry only (no MP) | 0.8985 | 0.0707 | 0.2210 | 0.0076 |
| GNN, early stop on replica-val | 0.8830 | 0.0778 | 0.2437 | 0.0347 |
| GNN, early stop on protein-val | 0.8882 | 0.0742 | 0.2271 | 0.0151 |
| HistGBM + hand features v2 | 0.9201 | 0.0651 | 0.2010 | 0.0055 |

Findings:
- Message passing learns protein-specific context: with
  replica-level validation its val AUC reached 0.9332 - the
  known within-protein ceiling (0.931-0.933) - while test
  (unseen protein) fell to 0.8830, below even the no-context
  ablation. With honest protein-level validation (2b0a_A and
  1j8r_A fully held out; val AUC 0.9118) test is 0.8882: the
  failure is not an artefact of model selection.
- The hand-crafted context features are worth +0.022 AUC over
  pair geometry alone (0.8985 -> 0.9201) and they transfer
  across proteins; the learned context at this scale does not.
- Conclusion: at this data scale (~7k frames) and architecture
  scale (~24k params, no pretraining, no equivariance), learned
  representations show no headroom over hand-crafted physical
  features. This supports the reading that the ceiling is the
  information content of a single structure, not the feature
  design. A much larger pretrained model remains a different,
  untested claim.

## Definition-side changes and ROD iterative re-evaluation (2026-11-15)

Design: DESIGN2.md. Authorized by Echizen (change definitions
freely; try iterative re-evaluation). Task: HB formation on the
win_hb caches (origins t >= 49, stride 5), HistGBM as before,
train 13 proteins / test 1mix_A, identical samples for all arms.
Base-14 on this sample set: AUC 0.9212 / Brier 0.0456 /
LogLoss 0.1517 at lag 10 - consistent with the 0.9201 reference.

### Experiment A: multi-frame input - large, confirmed gain

Input = base features + distance-series statistics over the
10- and 50-frame windows ending at t (17 window features).

| test | lag | base14 AUC/Brier/LL | +window AUC/Brier/LL |
|---|---|---|---|
| 1mix_A | 10 (1 ns) | 0.9212 / 0.0456 / 0.1517 | 0.9496 / 0.0389 / 0.1270 |
| 1mix_A | 50 (5 ns) | 0.9119 / 0.0498 / 0.1655 | 0.9411 / 0.0432 / 0.1415 |
| 2qt4_A | 10 (1 ns) | 0.9151 / 0.0373 / 0.1297 | 0.9591 / 0.0295 / 0.0984 |
| 2qt4_A | 50 (5 ns) | 0.9036 / 0.0408 / 0.1420 | 0.9517 / 0.0328 / 0.1098 |

Ablation (1mix_A, lag 10): base+w10 only 0.9439, base+w50 only
0.9492, both 0.9496 - the 5 ns window carries nearly all of the
gain, and the 1 ns window alone gives most of it.

Reading: the single-structure ceiling was an information
ceiling. Recent dynamics (fluctuation history of the pair)
carries information no single frame contains. AUC now reaches
the 0.950 target on both held-out proteins at 1 ns and Brier
meets 0.03 on 2qt4_A; LogLoss (0.098-0.127) remains above the
0.07 target. Note this changes the input definition: MolCasta
would consume a short trajectory segment, not one structure.
Whether that trade is acceptable for the main specification is
Echizen's decision.

### Experiment B: ROD iterative re-evaluation - no effect

Stacked rounds with protein-level cross-fitting; round r adds
own previous score plus competition statistics (max/mean/sum/
count/rank/margin vs candidates sharing the donor atom,
acceptor atom, donor residue, acceptor residue at the same
origin). Lag 10, test 1mix_A:

| round | AUC | Brier | LogLoss |
|---|---|---|---|
| 0 | 0.9212 | 0.0456 | 0.1517 |
| 1 | 0.9197 | 0.0457 | 0.1524 |
| 2 | 0.9197 | 0.0459 | 0.1525 |
| 3 | 0.9196 | 0.0458 | 0.1525 |

Feeding model evaluations back as competition features adds no
information in this form; if anything it costs a little. The
static competition counts already in the base features appear
to exhaust what this channel carries. Recorded as a negative
result for the stacked-GBM form of re-evaluation; a jointly
trained iterative model is a different, untested claim.

## LPD proof of concept: fields initialised from the real past trajectory (DESIGN7)

Question: LPD was conceived with fields built from a single
structure. Here the fields are initialised from the realised
past 50 frames instead (the same window as Experiment A of
DESIGN2): per donor/acceptor atom a Gaussian field (mean
position, covariance, mean velocity) from the window, evolved
to t + 1 ns (drift damped by alpha, covariance widened by
diffusion D), and P(distance <= 3.5 A) computed analytically
from the isotropised difference distribution (noncentral
chi-square). alpha and D were selected on the training proteins
only; both folds selected alpha = 0, D = 0, and the selection
grid degraded monotonically in both parameters - drift and
extra diffusion only hurt at 1 ns. HB formation, lag 10.

| arm | 1mix_A AUC | Brier | LogLoss | 2qt4_A AUC | Brier | LogLoss |
|---|---|---|---|---|---|---|
| field alone | 0.9282 | 0.0444 | 0.1548 | 0.9455 | 0.0322 | 0.1122 |
| base GBM | 0.9212 | 0.0456 | 0.1517 | 0.9151 | 0.0373 | 0.1297 |
| base + field | 0.9455 | 0.0397 | 0.1312 | 0.9555 | 0.0301 | 0.1016 |
| base + window | 0.9496 | 0.0389 | 0.1270 | 0.9591 | 0.0295 | 0.0984 |
| base + window + field | 0.9497 | 0.0389 | 0.1269 | 0.9591 | 0.0295 | 0.0986 |

Reading: (1) The marginal fields alone, with no fitted model,
beat the base GBM on both proteins - per-atom realised history
carries real signal. (2) They do not reach the window features,
and adding the field on top of the window adds nothing
(+0.0001 / +0.0000): the field is a lossy re-expression of the
same window. The loss is the independence assumption - joint
pair history (bonded-run statistics and the like) is exactly
what marginals cannot carry. The field captures roughly 25%
(1mix_A) to 69% (2qt4_A) of the window's gain over base. This
is LPD's correlation problem showing up as a number.
(3) What works is the window-averaged position and spread
placed at t; the time-evolution part contributed nothing in
this form - velocities measured over a 5 ns window behave like
fluctuation slopes, not persistent motion. (4) The analytic
probabilities rank well but are miscalibrated (ECE 0.031 /
0.014, biased high); ranking use only, as-is.

Note: the 2qt4_A run was killed by a runtime restart during
the last arm; base+win+field and the constant baseline were
recomputed by lpd_finish_2qt4.py under the identical protocol
and the same selected parameters, and the remaining arms are
transcribed in the results file with a provenance note.

## The 0.95 campaign (DESIGN8, launched)

On Echizen's order (2026-11-16): keep working until AUC 0.95
is reached without MD-derived information other than
preprocessing - inference from a single structure only, target
counted only when 0.95 on 1mix_A is confirmed on 2qt4_A.
campaign095.py runs an endless seeded search over GBM
configurations on the single-structure feature sets (base-14,
rich-104, and their union), logging every attempt; further
axes (electrostatics / proper SASA, pretrained embeddings,
training-protein scale-up) are to be appended as arms. The
standing evidence says the single-structure ceiling is
0.92-0.93, so this campaign is a deliberate attempt to prove
that evidence wrong; it stops only on a confirmed hit.

## Salt-bridge diagnostic: electrostatics + proper SASA (2026-11-16)

Question (user): is the salt-bridge failure partly the platform's
fault — MiniTopol's electrostatics not usable as features, and its
SASA still the approximate version? Note first: the expansion's
salt experiments never used MiniTopol descriptors; labels and the
12 base features were computed from raw coordinates in
phenomena.py, so a platform effect could only act through missing
features. This experiment adds exactly those features, computed
directly in the experiment code:
- Coulomb terms from formal charges (Lys NZ +1; Arg guanidinium
  +1/3 per N; Asp/Glu carboxylate -1/2 per O): bare sum q_i q_j / r,
  distance-dependent dielectric sum q_i q_j / (4 r^2), Debye
  sum q_i q_j exp(-r/10) / r, plus each residue's total
  dielectric-weighted Coulomb interaction with all opposite-charge
  residues.
- Shrake-Rupley SASA from coordinates (probe 1.4 A, 96 points):
  side-chain SASA and charged-atom SASA for both residues.
Same candidates/labels/split as the expansion (the recomputed
base-12 was asserted equal to the phen caches). Arms: base /
+coul / +sasa / +coul+sasa. Verdict rule fixed in advance:
>= +0.01 AUC at lag 10 on either task, same direction on both
test proteins -> feature poverty was a major cause;
<= +0.003 -> information/physics dominates.

AUC at lag 10 (1 ns):
1mix_A formation:    base 0.8372 / +coul 0.8338 / +sasa 0.8526 / +both 0.8441
1mix_A dissociation: base 0.6555 / +coul 0.6908 / +sasa 0.6739 / +both 0.6733
2qt4_A formation:    base 0.9371 / +coul 0.9612 / +sasa 0.9767 / +both 0.9766
2qt4_A dissociation: base 0.8501 / +coul 0.8090 / +sasa 0.8625 / +both 0.8830

Verdict: PARTIAL. Proper SASA is a real, reproducible gain for
formation at 1 ns (+0.015 and +0.040 on the two tests; Brier and
LogLoss also improve on 2qt4_A) — the missing platform feature did
cost accuracy there. But the Coulomb arm is inconsistent
(dissociation@10: +0.035 on 1mix_A vs -0.041 on 2qt4_A), and
dissociation, the actual failure case, is not rescued: 1mix_A
stays at 0.67 even with both feature sets, and at lags 50/200 the
added features make 1mix_A dissociation worse (-0.07 to -0.09)
while making 2qt4_A better (+0.14 at lag 50) — the signature of
small-sample noise (n_te 2.1k-5.9k), not signal. Conclusion:
feature poverty was a secondary cause for short-horizon formation
only; the salt-bridge dissociation failure is dominated by
information/physics (solvent-mediated and stochastic), not by the
platform's missing descriptors.

Files: code/salt2_build.py, code/salt2_eval.py,
results/results_salt2.json.

## DESIGN5: battery of trajectory substitutes (2026-11-16)

Question: can anything computed from a single structure substitute
for the real past trajectory? The true window (directly preceding
short trajectory) adds +0.028..+0.044 AUC on H-bond formation at
lag 10 (1 ns), while two earlier structure-only generators
recovered ~0% of it (ANM Gaussian features, DESIGN3; Go-model CG
window, DESIGN4). This battery gives the realised-history reading
every chance to fail. Arms: rich statics (~100 features), rich
statics + true window (key control), distillation (window features
predicted from statics by per-feature GBM regressors), ENM features,
ANM-sampled window, Go CG stiffened (kbond x5, eps x5), Go CG two
seeds averaged, Go CG as built in DESIGN4. Test proteins 1mix_A
and 2qt4_A; HistGBM, protocol unchanged. Judgement is unified by
the recovery ratio of the real window's AUC gain
(arm - base) / (base+win - base), computed within each result file
against its own base14 (base14 differs slightly between runs:
0.9212/0.9151 in battery1 vs 0.9238/0.9163 in the subset runs).

AUC at lag 10, H-bond formation (recovery ratio in brackets):

results_battery1.json:
1mix_A base14 0.9212 / base+win 0.9496 [1.00] / rich 0.9269 [0.20] /
rich_notype 0.9267 [0.19] / rich+win 0.9499 [1.01] /
base+distill 0.9276 [0.23] / rich+distill 0.9275 [0.22]
2qt4_A base14 0.9151 / base+win 0.9591 [1.00] / rich 0.9224 [0.16] /
rich_notype 0.9220 [0.16] / rich+win 0.9593 [1.00] /
base+distill 0.9225 [0.17] / rich+distill 0.9228 [0.17]

results_subset.json (CG window, ANM window, ENM):
1mix_A base14 0.9238 / base+win 0.9507 [1.00] / base+cgwin 0.9233 [-0.02] /
base+anmwin 0.9218 [-0.07] / base+enm 0.9208 [-0.11]
2qt4_A base14 0.9163 / base+win 0.9587 [1.00] / base+cgwin 0.9149 [-0.03] /
base+anmwin 0.9166 [+0.01] / base+enm 0.9194 [+0.07]

results_subset3.json (CG variants):
1mix_A base14 0.9238 / base+win 0.9507 [1.00] / base+cgwin 0.9233 [-0.02] /
base+cgavg 0.9239 [+0.01] / base+cgstiff 0.9238 [+0.00]
2qt4_A base14 0.9163 / base+win 0.9587 [1.00] / base+cgwin 0.9149 [-0.03] /
base+cgavg 0.9162 [-0.00] / base+cgstiff 0.9120 [-0.10]

Verdict: NEGATIVE. No structure-only arm substitutes for the real
window. Rich statics and distillation recover only ~16-23% of the
window's AUC gain on both test proteins; the CG / ANM / ENM
generators recover ~0% (several arms slightly negative, within
noise). The key control settles it: the true window still adds its
full gain on top of rich statics (rich+win recovery ~1.01 / 1.00),
so the window was not compensating for a thin base feature set.
The gain is the pair's realised recent history, which no function
of the single structure can supply. The input decision is binary:
a real short trajectory (AUC ~0.95) or a single structure
(AUC ~0.92). Brier and Log Loss move with AUC in the same
direction on every arm; no arm changes the calibration picture.

Execution note: the chain (battery_chain.sh) was killed twice by
VM reboots mid-stage3 (01:04 and ~01:57 UTC) and restarted each
time; per-replica caches made the restarts resume where they left
off. ALL DONE 2026-11-16 12:26:57 JST.

Files: DESIGN5.md, code/rich_build.py, code/battery_eval.py,
code/anmwin_build.py, code/anmwin_finalize.py, code/enm_sub_build.py,
code/subset_eval.py, code/cg_variant_build.py, code/subset_eval3.py,
results/results_battery1.json, results/results_subset.json,
results/results_subset3.json.

## DESIGN9: four approaches to dissociation (2026-11-16, in progress)

Question: the dissociation side is the weak side (salt-bridge
dissociation collapses to AUC 0.66 on 1mix_A; HB dissociation sits
at ~0.89 from a single structure). Four approaches, criteria fixed
in advance in DESIGN9.md. Common protocol: train 13 proteins,
tests 1mix_A and 2qt4_A, lags 10/50/200/900.

Arm 4 (dissociation ROD: iterative re-evaluation over the real
competition graph, nodes = all candidates, loss/eval on bonded
pairs only, HB dissociation at lag 10). Verdict rule: T=3 beats
its own T=0 by >= +0.003 AUC. Results
(results_diss_rod_1mix_A.json, results_diss_rod_2qt4_A.json):
1mix_A base14 T0 0.8882 -> T3 0.8876 (delta -0.0006);
base+win T0 0.9263 -> T3 0.9259 (delta -0.0004).
2qt4_A base14 T0 0.8506 -> T3 0.8567 (delta +0.0061);
base+win T0 0.9241 -> T3 0.9240 (delta -0.0001).
Verdict: NEGATIVE. One isolated cell clears the threshold, the
other three are zero or negative, and the GBM on the same pairs
matches or beats every diffusion variant. As with formation, the
competition information is already in the features. Side result:
the GBM reference confirms realised-history features help
dissociation too (base+win vs base14: 0.9266 vs 0.8901 on 1mix_A,
0.9256 vs 0.8601 on 2qt4_A, AUC at lag 10).

Arms 1+2 (history features; pooled survival-style fit) and arm 3
(water features for salt bridges, total-format trajectories read
directly as a user-authorised exception since the MiniTopol
converter strips solvent by design) are still running; verdicts
follow in a later entry.

Execution note: diss_eval.py was OOM-killed twice because it held
all proteins' full candidate arrays in memory at once; fixed by
restricting to bonded-at-origin rows at load time and splitting
HB / salt into separate runs.

Files: DESIGN9.md, code/rod_diss.py, code/diss_trans_build.py,
code/salt_hist_build.py, code/diss_eval.py,
code/atlas_total_download.py, results/results_diss_rod_1mix_A.json,
results/results_diss_rod_2qt4_A.json.

## DESIGN5 追加試行 t3: 短い本物の全原子MD（Colab実行中、2026-11-16）
- 追加5試行の3件目。単一構造から100 psの本物の全原子MD（Amber ff14SB + GBn2陰溶媒、Langevin 300 K、2 fs、最小化200回、起点ごとに速度シード固定）を回し、2 psごとの50フレームから本物の直前の軌道と同じ17統計量（w10/w50ブロック + Cα距離の標準偏差）を計算する。粗視化MDと同じく前方系列の約束。
- ローカル計算機では OpenMM CPU で起点あたり約3.75時間（420起点で約1,575時間）と判明し not_executed だったため、Echizenの決定で Google Colab の無料枠 T4 で実行する。OpenMM は Colab 側に無く、セッション内で pip install する。プラットフォームは OpenCL（CUDAプラグインは pip 版に含まれない）。
- 実行形態: レプリカ単位で run 方式（割り当て→実行→解放）。結果は標準出力の base64 で回収する。ドライバーは systemd サービスで常駐し、割り当て拒否時は5分間隔で再試行、完了レプリカはスキップして再開可能。
- コード: code/md_export.py（入力書き出し）、code/md_colab_template.py（Colab側ワーカー）、code/md_gen_job.py（ジョブ生成）、code/md_colab_driver.sh（ドライバー）。
- 判定は従来通り、本物の直前の軌道の AUC 利得に対する回収率（テスト 1mix_A / 2qt4_A、部分集合は stride-100）。

## 0.95キャンペーン（DESIGN8）Colab移行の経路検証（2026-11-16）
- 承認済み設計（状態と変換済みデータを Google Drive に置き、短い実行を繰り返す）について、Drive への経路を3つ検証し、いずれも不可だった。
  1. run 方式の一時セッションで `drive.mount()`：ValueError: mount failed。
  2. 常駐セッション＋ CLI の drivemount コマンド：同じく mount failed。なお `run --keep` は Connection was lost で落ち、常駐セッション自体もこの環境では不安定。
  3. CLI の OAuth 認証情報（drive.file スコープあり）で Drive API を直接利用：403（quota project が必要）。X-Goog-User-Project に公開クライアントの project_id を入れても "Project 'colab-cli' not found" で回避不可。
- 結論：この実行環境から Google Drive を状態置き場にする経路は存在しない。設計の目的（セッション消失に耐える状態保持、短い実行の繰り返し、外側の監督役）は保ち、置き場所だけを変える代替方式を提案して Echizen の判断待ち：状態はこの計算機のワークスペース（再起動をまたいで残る）、データは 90 MB 以下に分割して一時ストレージ（期限切れ時は元データから再アップロード）、結果は標準出力で回収。
- キャンペーン現況は不変：試行0〜2完了、ベストは iter 2（base+rich）AUC 0.9275。移行先が決まるまで新規試行は止まっている。
- 検証コード: code/colab_drive_probe.py

## 0.95キャンペーン Colab移行の実施状況（2026-11-16夜）
- 代替方式（状態はVMワークスペース、データはタンパク質ごと npz に分割して Muse 標準ストレージ、結果は標準出力で回収、監督役は systemd サービス）で移行を実施。データ部品は全14タンパク質（各25〜68 MB、URL有効期限48時間）。監督役はサービスからはアップロードできない（承認の文脈が必要）ため、アップロードはエージェント側で行う分担に変更した。
- Colab 側で試行3〜10が完了。ベストは試行9（base+rich、cap 120000、2146本）の AUC 0.9287。試行3〜10は 0.9264〜0.9287 の帯域で、頭打ちが続いている。目標0.95には未達、確認段階には未到達。
- 監督役は VM 再起動で transient unit が消えて止まることがある（試行10記録後に発生、再起動済み）。状態はワークスペースに残るため、再起動しても試行の続きから再開できる。
- 文献チェックの第1回結果（F2〜F5）：事前学習済み埋め込み（ESM系）は未検証で、文献の裏付けがある（cryptic pocket の対照実験で幾何のみ 0.498 に対し ESM2 のみ 0.817、ATLAS 柔軟性予測で ESM-2 0.824 対 AF2 表現 0.764、動的性質で学習した ESMDance も候補）。埋め込みの入力は配列であり、「単一構造入力」の仕様に含めるかは Echizen の判断待ち。
- コード: code/colab_campaign/（attempt_template.py、supervisor.py、refresh_uploads.py）

## DESIGN9 arms 1+2: history features and pooled fitting (2026-11-16)

Arm 1 (realised-history features). Win rule: +0.01 AUC at lag 10,
same direction on both tests.
HB dissociation, base -> base+win: 1mix_A 0.8904 -> 0.9271
(+0.037), 2qt4_A 0.8613 -> 0.9272 (+0.066) at lag 10, with gains
at every lag to 90 ns. Adding break/formation counts on top of
the window statistics gives ~zero further increment.
Salt dissociation, base -> base+hist: 1mix_A 0.6717 -> 0.8101
(+0.138), 2qt4_A 0.8245 -> 0.9326 (+0.108) at lag 10, gains at
every lag, Brier and Log Loss improving with AUC (2qt4_A Log
Loss 0.2197 -> 0.1133). Verdict: WIN on both phenomena. The
salt-bridge dissociation "collapse" was to a large extent
missing information — the pair's realised history — not only
solvent stochasticity. 1mix_A remains the harder protein
(0.81 vs 0.93), so a protein-level gap persists after the
history is supplied.

Arm 2 (one pooled model over all lags, log10-lag feature).
Win rule (fixed in advance, on salt dissociation 1mix_A):
Brier improves at >= 3 of 4 lags vs the per-lag model, with no
lag losing > 0.005 AUC. HB: pooled and per-lag are
indistinguishable (delta AUC <= 0.003 everywhere). Salt, base
features: Brier improves at 1 of 4 lags and AUC drops at 3
lags. Salt, base+hist: Brier improves at 2 of 4 lags, AUC loses
0.008 at lag 10. Verdict: NEGATIVE by the pre-set rule on both
feature sets. The pattern underneath is real but narrower than
the rule: pooling repairs the long-lag probability quality
(1mix_A at 90 ns, Log Loss 1.1624 per-lag -> 0.6164 pooled,
with base+hist) where per-lag data is scarcest, and costs a
little at short lags where data is plentiful.

Files: code/diss_eval.py, code/diss_trans_build.py,
code/salt_hist_build.py, results/results_diss_hb.json,
results/results_diss_salt.json.

## Correction: the "ATLAS total-package anomaly" was a validation artefact (2026-11-17)

Earlier entries (2026-11-16) recorded that the total-format
trajectory for 1j8r_A replica 3 (and later 1mix_A replica 1)
did not correspond to the analysis trajectory. That was wrong:
the mismatch was produced by the validation method, not the
data. Three stacked causes: (1) the analysis-side features use
a scalar cubic box (the loader takes box[0]) while the total
system is rectangular, so the two minimum-image conventions
disagree for pairs whose separation is dominated by one long
axis (1mix_A R1 LYS127-GLU98: cubic-MIC 7.1 A vs
rectangular-MIC 52.1 A on the same physical frame);
(2) the total file wraps atoms individually into the cell, so
a segment straddling the boundary (1mix_A R1 residues ~160+,
during some episodes) sits a box vector away in stored
coordinates; (3) the protein spans most of the box, so CA-CA
minimum-image distances fold pairs whose true separation
exceeds half a box length. With the correct validation --
unwrapping the CA chain of the total frame and Kabsch-fitting
it onto the analysis frame -- all 42 replicas correspond,
max RMSD 0.0018 A. The water features themselves use only
short-range minimum-image distances (3.5-6 A cutoffs) and were
never affected. There is no ATLAS data anomaly; the earlier
record is superseded by this note.

## DESIGN9 arm 3: water features for salt bridges (2026-11-17)

Verdict: NEGATIVE by the pre-fixed rule (+0.01 AUC at lag 10,
same direction on both tests). Water caches were built for all
42 replicas (nw_pos, nw_neg, nbridge, nw_any within 4/3.5 A of
the charged atoms, nions within 6 A, from the total-format
trajectories; see the correction above for validation).
AUC at lag 10, base -> base+water: formation 1mix_A 0.8467 ->
0.8542 (+0.0075), 2qt4_A 0.9161 -> 0.9757 (+0.0596);
dissociation 1mix_A 0.6717 -> 0.6724 (+0.0008), 2qt4_A 0.8245
-> 0.8914 (+0.0669). 1mix_A fails the rule on both tasks. On
top of the history features the increment is ~zero in all four
cells (-0.002 to +0.0006). Reading: the instantaneous water
configuration carries real signal only when the realised
history is absent (notably on 2qt4_A); once the history is
supplied it is fully subsumed. Consistent with arms 1-2: the
pair's realised history is the substance.

Files: code/salt_water_build.py, code/salt_water_eval.py,
results/results_saltwater.json.

## DESIGN11 trial F: salt-bridge two-state gate (2026-11-17)

Verdict: GATE FAILS; no learned two-state model is built (as
pre-registered). 12 non-test proteins x 3 replicas, 719 pairs
ever bonded, 26,939 completed dwells (median 0.2 ns, mean
0.71 ns, 13.8% longer than 1 ns). Kaplan-Meier dwell survival
vs the censoring-aware exponential: max deviation 0.312 (gate
< 0.10). Completed-dwell CV 3.25 (gate [0.85, 1.18]). A
single-rate memoryless two-state picture is rejected by
measurement; the dwell distribution is a heavy-tailed mixture
-- most pairs flicker, a minority holds for long. This pair
heterogeneity is also the natural explanation for why the
history features (arm 1) work.
Successor registered as trial F2 (static vs dynamic disorder,
per-pair dwell CV; the interrogation thread's proposal K is
the same measurement, unified under F2; attribute
stratification of per-pair rates is reserved as trial K if F2
finds static disorder dominant).

Files: code/salt_twostate.py, results/results_twostate.json.

## DESIGN11 audits 3 and 7 (2026-11-17)

Audit 3 (HB label boundary): the base+win model's errors are
concentrated at the 3.5 A label boundary. Share of errors with
|dmin(t+lag) - 3.5 A| < 0.3 A: 0.60-0.70 in all eight cells
(2 tests x 2 tasks x lags 10/50); median distance-to-boundary
of errors 0.16-0.22 A vs 0.79-1.71 A for correct rows. The
residual HB error is dominated by boundary / thermal
fluctuation ambiguity, not by model failure far from the
boundary.
Audit 7: constant-prediction baselines tabulated for every
phenomenon x task x lag x test cell in
results/results_audit37.json. Spot check at lag 10, salt
dissociation 1mix_A: constant Brier 0.1407 / Log Loss 0.4548,
which the base-12 model (0.1561 / 0.4808) indeed fails to
beat, and base+hist (0.1120 / 0.3628) clearly beats.

Files: code/audit37.py, results/results_audit37.json.

## DESIGN11 trial F2: static vs dynamic disorder (2026-11-17)

Verdict: DYNAMIC disorder present (pre-fixed rule: median
per-pair dwell CV > 1.18). 326 of 719 pairs qualify (>= 30
completed dwells). Median per-pair CV 1.219 (IQR 0.99-1.53)
vs the aggregate CV of 3.25 from trial F: most of the
aggregate over-dispersion is between pairs, but the per-pair
distributions are themselves non-exponential. Two supporting
measurements: the median lag-1 correlation of successive
dwells is 0.047 (no evidence of slowly fluctuating rates),
and the observed fraction of 1-frame dwells (median 0.398) is
about twice the geometric prediction at each pair's own mean
(0.198) -- per pair, dwells mix ultra-short flickers with
longer holds, and successive dwells do not remember each
other. Reading: fast sub-state structure within pairs (contact
geometries / water insertion), not a constant per-pair rate
and not slow rate drift. Consequence: trial K (predicting a
per-pair constant rate from pair attributes) is NOT triggered
-- its premise (static-dominant) did not hold.

Files: code/salt_twostate_f2.py, results/results_twostate_f2.json.

## DESIGN12 (outside programme): X1 learned-field model (2026-11-18)

New thread "outside the campaign range" (input representation and model
mechanism both different from single-structure + base/rich + HistGBM).
Candidates X1-X5 with pre-fixed success/failure criteria: DESIGN12.md.

X1: analytic probability from a learned Gaussian field. p is forced
through the noncentral-chi-square overlap formula (isotropic field,
drift 0, following the DESIGN7 selection); the only learned quantity
is the per-pair field spread, regressed from single-structure features
(base+rich) against the window-measured spread (training-time target
only; inference is single-structure). Scale/D fitted on train by
Log Loss (scale 1.0, D 0.0). Test 1mix_A, HB formation lag 10:

| arm | AUC | Brier | LogLoss |
|---|---|---|---|
| const field (distance only) | 0.8848 | 0.0490 | 0.1727 |
| learned field (main) | 0.9007 | 0.0487 | 0.1655 |
| oracle field (measured spread, diagnostic) | 0.8981 | 0.0492 | 0.1700 |
| constant | - | 0.0616 | 0.2431 |
| reference: campaign best (trial 38) | 0.9293 | 0.0441 | 0.1454 |

Verdict: pre-fixed failure condition met (AUC < 0.9200 and LogLoss
>= 0.1454) -- the isotropic-field form is closed. The diagnostic arm
is decisive: the oracle with the TRUE measured spread scores the
same as the learned spread (0.898 vs 0.901), so the bottleneck is
the field form itself, not spread predictability (spread R2: 0.745
on the fit subset, 0.351 on the unseen test protein). Contrast with
DESIGN7's field-alone 0.9282, which used window-averaged positions
and velocities: the gap (0.901 vs 0.928) prices the trajectory
position/velocity information that a single structure does not
contain, separate from spread.

Files: code/outside_x1_field.py, results/results_x1_1mix_A.json.
Next in DESIGN12: X2 (ESM2 embeddings as primary representation,
neural pair model).

## DESIGN11 trial G: calibration vs discrimination, dissociation (2026-11-18)

Protocol (DESIGN11, fixed in advance): per-lag GBM dissociation models
(HB base14 / base+win17; salt base12 / base+hist8), train 13 proteins,
tests 1mix_A / 2qt4_A, lags 10/50/200/900. Temperature variants fitted
on protein-level cross-fitted (out-of-fold) predictions over the
training proteins -- global T, per-lag T, T(lag) = exp(a + b*log10 lag)
-- applied unchanged to the tests (transfer test); an oracle T fitted
on the test itself is a diagnostic upper bound only. AUC cannot move
(T > 0 is monotone). Success = train-fitted variants improve test
Brier/LogLoss (transfer); failure = no improvement, no transfer, or
discrimination itself broken.

HB dissociation: no calibration deficit exists. Fitted temperatures
are ~1 everywhere (base: T_global 1.08/1.10, per-lag 1.04-1.21;
base+win: 1.01-1.14); all variants move Brier/LogLoss only in the
third decimal or slightly worsen them (2qt4_A base, per-lag, lag 10:
Brier 0.1008 -> 0.1011), and the oracle gain is ~0. The HB
dissociation probability scale is already right; its remaining
Brier/LogLoss is discrimination and boundary noise (cf. audit 3).

Salt dissociation: calibration and discrimination separate cleanly,
and transfer is protein-dependent.
- Global T is harmful almost everywhere (dominated by the long-lag
  miscalibration; e.g. 2qt4_A base lag 10: Brier 0.0604 -> 0.0755,
  while the test-side oracle T is 0.47, the opposite direction).
- Per-lag T transfers to oracle level on 1mix_A at long lags: base
  lag 900 Brier 0.3256 -> 0.2434, LogLoss 1.2036 -> 0.6802 (oracle
  0.2433/0.6798; train T 8.14 vs oracle 9.62); base+hist lag 900
  0.2590 -> 0.2093 / 1.1624 -> 0.6075 (oracle 0.2090/0.6064).
- The same per-lag T does NOT transfer to 2qt4_A at lag 900: base
  Brier 0.1022 -> 0.1954 (train T 12.9 vs oracle 1.25); base+hist
  0.0556 -> 0.0625. On 2qt4_A the raw long-lag model is already
  nearly calibrated, so importing the train pool's large
  temperatures breaks it. Long-lag miscalibration is a property of
  the train pool and the protein, not a universal constant.
- Discrimination is untouched: salt base 1mix_A lag 900 AUC stays
  0.5858 (lag 10: 0.6717) even after near-oracle calibration repair.

Verdict: the separation succeeded as a diagnostic. As a repair,
per-lag temperature scaling is conditional -- it fixes the
1mix_A-type long-lag probability collapse but cannot be applied
blindly across proteins, and it creates no discrimination. HB
dissociation needs no calibration repair at all. (Bears on
half-change candidate HC-006, calibration post-processing: a
universal post-hoc temperature is not a free win.)

Files: code/diss_calib.py, results/results_calib.json.

## DESIGN11 trial H: solvent-competition configuration features (2026-11-18)

Design fixed in DESIGN11 (2026-11-18) after arm 3, F, F2 and G:
configuration and geometry, not counts (arm 3's lesson), tested
on top of base+hist. Six features at the origin frame from the
total trajectories (same authorised exception and validation
gate as arm 3; all 42 replicas passed, max Kabsch RMSD
0.0018 A): d_cat_neg / cat_on_neg (cation competition for the
anion, Pylaeva 2018), d_an_pos / an_on_pos, bridge_dist (best
bridging water's longer leg), d_w_mid.

Dissociation, lag 10 AUC, base+hist -> base+hist+H:
1mix_A 0.8101 -> 0.8112 (+0.0011); 2qt4_A 0.9326 -> 0.9306
(-0.0020). SASA-exposed half at lag 10: 1mix_A 0.7700 ->
0.7753 (+0.0053); 2qt4_A 0.8876 -> 0.8872 (-0.0004). Lag 50
changes are likewise ~0. Formation (control) also gains
nothing (+0.0020 / -0.0034 at lag 10). base+H alone is far
below base+hist (0.6861 / 0.8138 at lag 10).

Verdict: NO SIGNAL by the pre-fixed rule (lag-10 gain < +0.003
on either test; exposed-half gain <= 0 on 2qt4_A). The origin
frame's solvent-competition configuration -- counter-ion
occupation of the charged groups and bridging-water geometry
-- adds no discrimination on top of realised history, the
same pattern as arm 3's counts. Whatever the origin solvent
arrangement knows about the pair's future, the pair's own
realised history already contains it. This weakens the
origin-configuration reading of F2's fast sub-states: the
flicker mixture is real in the dwell statistics, but its
signature is not these origin-frame variables.

Files: code/salt_h_build.py, code/salt_h_eval.py,
results/results_salth.json.

# DESIGN5 addendum draft — battery round 2 (batch 1), for LOG.md


## 第2ラウンド（追加5試行）— 2026-11-16〜18

プロトコルは第1ラウンドと同じ（水素結合形成 lag10、テスト
1mix_A / 2qt4_A、HistGBM は window_eval.py の設定、回収率は
base14 と base+win の間の利得に対する割合）。学習行は
タンパク質あたり 30,000 行にキャップ（seed 0）。結果ファイルは
results_battery2.json（試行ごとの部分ファイル
results_battery2_t*.json を結合）。

基準値（このラウンドの base アーム、両テスト共通のサンプル）:
1mix_A base14 AUC 0.9206 / rich 0.9261 / base+win 0.9493。
2qt4_A base14 AUC 0.9144 / rich 0.9210 / base+win 0.9587。

### t1 教師確率の蒸留 — 回収率 22.4% / 17.8%

教師は [X|R|W] の HistGBM 分類器（AUC 0.9495 / 0.9588、base+win
と同値）。生徒は [X|R] の HistGBM 回帰器で、教師の予測確率を
柔らかい正解として学習。教師確率はタンパク質単位の交差予測
（cross-fitting、学習タンパク質を 6/7 の半分に分割）で生成し、
生徒が自分の行のラベルに適合した教師を見ないようにした。
対照の student_hard（同じ回帰器・同じ設定・同じサンプルで硬い
ラベルを学習）は 0.9236 / 0.9156（回収率 10.5% / 2.8%）。
固定点Eの成功条件（複数タンパク質でラベル学習に対し
AUC・Brier・Log Loss が改善）は両テスト・3指標すべてで満たした
が、効果は小さい。回収率は第1段の統計量ごとの蒸留
（23% / 17%）と同じ帯域。教師の確率を丸ごと写しても、構造から
吸収できる量は2割前後で頭打ち。

### t2 類似ペアからの借用 — 回収率 2.7% / 1.8%（否定的）

候補ペアごとに学習側タンパク質から局所環境（28次元）が似た
k=5 ペアを探し、その実際の軌道統計 17 個を距離重み付き平均で
借りる。テストタンパク質の軌道は未使用、学習側も
leave-one-protein-out（リークなし）。base+borrowed は
0.9214 / 0.9152、rich+borrowed は 0.9257 / 0.9196 で rich 単独を
わずかに下回る。借用に転移可能な情報はほぼない。利得の本体は
そのペア自身の実現した履歴、という読みと整合。

### t3 短い本物の全原子MD — 未実行（Colab へ移管）

GROMACS は未導入。OpenMM 8.6.1 を入れて全14タンパク質で系構築
を確認したが、実測コストが 100 ステップ 27 秒（100 ps で約
3.75 時間／起点、420 起点で約 1500 時間）で、この計算機では
実行不能と判断。Echizen の決定で Google Colab の GPU（T4）で
親側が実行する。推論時に MD を回す条件は正規の推論条件とは
別区分として報告する。

### t4 分位点蒸留 — 回収率 23.1% / 10.5%

各軌道統計量を q10/q50/q90 の分位点回帰（51 個の回帰器）で予測
し、平均だけでなくばらつきも特徴量にした。1mix_A は 0.9272 で
平均のみの蒸留と横並び、2qt4_A は 0.9190 で第1段を下回る。
予測の幅に使える追加情報はなかった。

### t5 場の形での蒸留 — 回収率 16.0% / 14.9%

3 つの広がり（w10/w50 の距離標準偏差、Cα 標準偏差）を [X|R]
から学習で予測し、距離が閾値以下になる確率を正規分布の累積で
解析的に計算して特徴量にした（7 特徴量）。field は
0.9252 / 0.9210 で、1mix_A では rich 単独（0.9261）にも届かない。
DESIGN12 の X1（学習した確率場の解析的モデル、AUC 0.9007 で
失敗）の切り分け——情報不足ではなく解析的な場の形が情報を
活かせていない——と整合する。ただし t5 は解析確率を GBM の
特徴量として渡している点が X1 とは異なる。

### まとめ

構造だけの経路はすべて回収率 0〜23% の帯域に収まった。蒸留系
は平均・確率・分位点・場のどの形でも 10〜23% で頭打ち。借用は
ほぼ 0%。本物の短い軌道だけが約 0.95 の水準を出す。次は第2
バッチ（時刻監査と窓長ラダー、接近方向の力、拘束付き最小化、
競合特徴量、境界マージン学習）で、残りの約8割が時間の履歴なの
か、単一構造から抽出できていない情報なのかを切り分ける。

### 実行上の記録

VM が約2時間おきに再起動するため、各試行スクリプトはテスト
タンパク質ごと、さらにアーム・位相ごとにチェックポイントを
保存して再開する形にした。t1 は実行中に一度 OOM で落とされ、
生徒フェーズのメモリ削減（分割配列の早期解放）で対応した。

## DESIGN11 trial F3: hidden two-state model of the salt state series (2026-11-18)

Registered 2026-11-18 from literature-check Q5c (F15/F16).
Population: the F2 qualifying pairs (326; >= 30 completed
dwells, 12 non-test proteins x 3 replicas), full per-frame
state series. M0: observed series is a two-state Markov chain
with per-pair rates. M1: hidden two-state Markov chain
(per-pair rates) observed through shared emission errors,
fitted by Baum-Welch on the first half of each series; both
models score the conditional held-out likelihood of the
second half. M1 supported iff the total improves AND >= 60%
of pairs improve (fixed in advance).

Result: M1 supported decisively -- held-out log-likelihood
-63646 (M0) -> -58770 (M1), improvement +4876, with 91.7% of
pairs improving. All four emission-inits converged to the
same solution: e0 (false bonded) 0.024, e1 (missed bonded
frame) 0.057. Hidden bound-state dwells: median mean 9.0
frames (~0.9 ns), median CV 0.943, inside the pre-fixed
[0.85, 1.18] band. Simulating the fitted M1 reproduces most
of the observed 1-frame dwell excess (median fraction 0.346
vs the empirical 0.398).

Verdict: LABEL FLICKER (per the pre-fixed readings). The
F/F2 anomaly -- excess ultra-short dwells and within-pair
CV 1.219 -- is largely the distance rule's frame-level label
noise around a slower, near-memoryless true process, not
fast sub-state dynamics of the true process itself. Caveats:
the simulated 1-frame fraction undershoots the empirical
one (0.346 vs 0.398), so flicker may not explain all of the
excess; and the hidden process is defined relative to this
model form (the out-of-sample likelihood is the independent
evidence). Successor F4 checks the F2 statistics on the
decoded series.

Files: code/salt_twostate_f3.py, results/results_twostate_f3.json.

## DESIGN11 trial F4: F2 statistics on the HMM-decoded series (2026-11-18)

Method (fixed in DESIGN11): F3's M1 refitted on the full
series of the 326 qualifying pairs (emissions e0 0.029,
e1 0.059, same solution from all restarts), Viterbi decoding,
F2's three statistics recomputed on the decoded dwells.
Sanity: the observed-series statistics reproduce F2's
medians exactly (CV 1.219, lag-1 0.047, 1-frame fraction
0.398 vs geometric 0.198).

Decoded series: only 113 of 326 pairs still reach >= 30
completed dwells (decoding merges flicker-split dwells, and
the surviving population is biased toward longer dwells).
On those 113: CV median 1.064 (inside [0.85, 1.18]); lag-1
median 0.045; 1-frame dwell fraction median 0.000 against a
geometric prediction of 0.116 (gap 0.116 > 0.05).

Verdict: MIXED (per the pre-fixed readings). The CV anomaly
that drove F2's "dynamic disorder present" classification
disappears under decoding (1.219 -> 1.064), which supports
F3's label-flicker reading. But the 1-frame component is
decoder-dominated: Viterbi removes essentially all short
dwells, including the ~12% that a memoryless true process
with these means would genuinely produce, so that component
can neither confirm nor refute the artefact reading -- the
circularity caveat recorded at registration. Net: F2's
classification is revised to "not established"; the
independent evidence for the flicker picture remains F3's
held-out likelihood. Trial K's premise (per-pair constant
rates) is therefore not cleanly revived either; whether to
re-open it is Echizen's call.

Files: code/salt_twostate_f4.py, results/results_twostate_f4.json.

## DESIGN12 (outside programme): X2 ESM-primary neural model (2026-11-18)

X2: ESM2-650M residue embeddings as the PRIMARY representation
(shared learned projection 1280->128, pair vector [h_d, h_a,
h_d*h_a, |h_d-h_a|] + RBF-16 of distance only, no base/rich
features), PyTorch MLP, BCE, protein-level validation holdout
(2b0a_A, 1j8r_A). Training moved from this VM to Colab CPU mid-run
after repeated local OOM kills; resumed from the local checkpoint
and finished on Colab CPU. Test 1mix_A, HB formation lag 10:

AUC 0.8845 / Brier 0.0508 / Log Loss 0.1759 / ECE 0.0244
(best validation AUC 0.8710, 17 epochs, early stop).

Verdict: neither the hit condition (AUC >= 0.9343) nor the
continue-signal (AUC >= 0.9000) was met. The ESM-primary reading
sits at about the same level as the coordinate-input GNN (0.883-
0.888) and clearly below the hand-built physical features
(0.9201). The failure condition's fusion clause is PENDING: the
fusion variant (embeddings + geometric features) is not run yet,
because the continue-signal that triggers it was not met, and the
fusion information was already covered on the GBM side (E1: adding
embeddings to base+rich gave no gain). ESMDance and ESM2-3B remain
separate candidates. The fusion variant is parked for now (it needs
a new data upload, which is suspended under the current
no-approval-card instruction).

Files: code/outside_x2_esm_mlp.py, results/results_x2_1mix_A.json.
Next in DESIGN12: X5 (multi-horizon survival/distributional model).

## DESIGN12 (outside programme): X5 survival model -- LABEL CORRECTION
(2026-11-18)

X5 (joint multi-horizon survival model, one shared MLP trunk,
per-interval hazards, p(1ns) = 1 - S_10) finished on 1mix_A:
AUC 0.9428 / Brier 0.0612 / Log Loss 0.1993 / ECE 0.0189
(best val AUC 0.9246, 30 epochs).

CORRECTION: that number is on the CUMULATIVE label (formed at
least once by 1 ns, pos rate 0.1333), NOT the campaign label
(instantaneous state at t+1 ns, pos rate 0.0659). The AUC 0.9428
is therefore NOT comparable to trial 38's 0.9293 and does NOT
satisfy the pre-fixed hit condition as written. The 2qt4_A
confirmation was NOT started on this basis. A same-label GBM
baseline (X5-B, campaign-style HistGBM trained on the cumulative
label) is running to judge the survival mechanism apples-to-
apples. If X5 beats that baseline, the cumulative task is the
right frame and the criterion needs re-anchoring (a spec-level
decision); if not, this form is closed.

Files: code/outside_x5_survival.py, results/results_x5_1mix_A.json.

## DESIGN12: X5 closed (no gain) -- X5-B same-label baseline (2026-11-18)

X5-B: campaign-style HistGBM trained on the CUMULATIVE label
(formed at least once by 1 ns), same capped train, 1mix_A:
AUC 0.9484 / Brier 0.0581 / Log Loss 0.1879 / ECE 0.0057.

Against X5's survival model on the same label (AUC 0.9428 /
Brier 0.0612 / Log Loss 0.1993), the GBM is better on every
metric. The survival/distributional mechanism adds nothing over
the same-label GBM; X5's apparent 0.9428 was a label artifact
(the cumulative label is easier: GBM 0.9484 there vs 0.9293 on
the instantaneous campaign label). This form is therefore closed.
A variant that reads the instantaneous state from the survival
curve would need a dissociation/occupancy model and a re-anchored
criterion -- not pursued now.

Files: code/outside_x5b_gbm_baseline.py,
results/results_x5b_1mix_A.json. Next in DESIGN12: X3.

## DESIGN12 (outside programme): X3 candidate-set joint scoring (2026-11-19)

X3: candidates of one frame scored jointly -- per-candidate
embedding (base+rich 118 -> 64), group-mean contexts over
candidates sharing the donor residue and the acceptor residue,
attention-pooled frame context, then a scoring head. BCE,
protein-level validation. Test 1mix_A (campaign label, pos rate
0.0659):

AUC 0.9190 / Brier 0.0461 / Log Loss 0.1534 / ECE 0.0060
(best val AUC 0.9106, 20 epochs).

Verdict: hit condition (AUC >= 0.9343) not met; failure
condition met (AUC < 0.9293 AND Log Loss improvement < 0.005 --
Log Loss 0.1534 is worse than trial 38's 0.1454). This
joint-scoring form is closed. Consistent with HC-001: neural
models on these features stay below the GBM line, and the
learned competition handling added nothing over rich's summary
block.

Files: code/outside_x3_set.py, results/results_x3_1mix_A.json.
Next in DESIGN12: X4 (SE(3)-invariant/equivariant structure GNN).

## 2026-11-19 0.95 campaign: machine layer (supervisor v3), ESM verdict, delivery route change

- Machine layer live since 2026-11-17 (two-layer design): trials are
  generated from existing parts only (representation x HistGBM config
  x cap x number of training proteins), pre-registered in
  colab_campaign/registry.jsonl, screened at best + 0.005 on 1mix_A
  with automatic 2qt4_A confirmation; a hit needs + 0.003 over the
  current best's 2qt4_A value. DESIGN8 achievement rule unchanged.
- Volume: 2026-11-16: 13 completed; 2026-11-17: 142 completed
  (first day above the 50-100 target), 0 hits. Best AUC 0.9293
  (iter 38, base+rich). Band unchanged at 0.9216-0.9293.
- DESIGN10 (ESM2-650M embeddings as GBM features) closed with no
  signal: E1 (iter 11, base+rich+emb, iter9 config) AUC 0.9268 vs
  threshold 0.9317; E2 (iter 17, embeddings only) 0.5531; E3
  (iter 37, iter2 config + emb) 0.9256 vs threshold 0.9305.
  ESMDance and ESM2-3B remain untested.
- Delivery route changed 2026-11-19: storage uploads are suspended
  (approval cards). The four parts that expired (3hvv_A, 5ydn_A,
  res_idx, embeddings) now live in this repo under campaign_data/
  (commit d8c0d51) and are fetched by Colab through download_url
  values minted per chunk with gh api. Verified from a real Colab
  session: both test files downloaded without authentication and
  matched SHA-256. The remaining 12 parts still use storage URLs.
- Supervisor code: code/colab_campaign/supervisor3.py,
  code/colab_campaign/attempt_template3.py.

## 2026-11-19 0.95 campaign resumed via repo delivery; X2 fusion clause closed

- Campaign resumed 2026-11-19 04:06 JST after the delivery-route
  switch. By 08:28 JST, trials 259-284 recorded (20 today, all
  base+rich+emb). Highest in the batch: iter 259, AUC 0.9263. Best
  unchanged at 0.9293 (iter 38). 0 hits. Log total 223 records.
- Colab allocation refusals recurred through the morning (workers
  backing off up to 900 s), but chunks still completed; free-tier
  concurrency remains effectively ~2 sessions.
- Watch item: the remaining 12 storage-URL parts expire around
  2026-11-20 10:00 UTC; the supervisor will stall in its
  parts-refresh wait if they are not moved to the repo by the same
  route (no instruction to move them yet).
- X2 fusion clause (DESIGN12): the fused form scored AUC 0.9040 on
  1mix_A, so the ESM2-650M-as-primary-representation direction is
  closed per its pre-fixed rule. Remaining DESIGN12 candidate is
  X4 only.

- 2026-11-19 (dissociation thread): Trial K closed by Echizen's decision -- left withdrawn; no re-opening and no input-definition change.

## 2026-11-19 DESIGN13 diagnostic round complete (D1-D4)

- Campaign remains paused (state preserved at next_iter 301, log
  225 records, best 0.9293). All four diagnostics ran under the
  pre-registered DESIGN13 protocols; full results in DESIGN13.md,
  code and result JSONs in code/diag/.
- D1 leakage ceiling (HB formation lag 10): F0 0.9278 -> F1
  0.9371 -> F5 0.9438 -> F10 1.0000 on 1mix_A (2qt4_A: 0.9231 /
  0.9387 / 0.9466 / 1.0000). Delta=0 recomputation bit-exact, F10
  gate passed. Information arrival is back-loaded: the final
  0.5 ns carries +0.053-0.056 AUC, the first half only
  +0.016-0.024. Third pre-fixed band: the ceiling implicates
  last-0.5 ns fluctuation, not information present at t.
- D2 Log Loss decomposition (90 cells, sanity max diff 0.00005 vs
  grid_results.csv): calibration_loss ~0.0001-0.0007 everywhere
  except salt dissociation at 90 ns (0.3287, T 6.09). HB formation
  lag 10: LL_raw 0.1527, calibration_loss 0.0000 — the whole gap
  to the 0.07 target is discrimination-side. The grid's Log Loss
  shortfall is a discrimination / information problem, not a
  calibration problem.
- D3 boundary errors (identity rebuild exact, 0 state mismatches
  in 16 cells): salt share of errors within 0.3 A is 0.002-0.061
  — salt errors are discrimination failures away from the
  boundary, unlike HB (0.595-0.704). Contact is in between
  (0.394-0.554), below HB's band in every cell.
- D4 error concentration (ratio >= 1.5 = concentration): no
  single-protein concentration (max error share 9.2%). Three
  specific concentrations: HB formation errors sit on pairs at
  3.5-4.5 A at time t (~80% of errors, ratio ~3.1); HB
  dissociation errors sit on pairs involving a sidechain donor or
  acceptor (ratios up to ~3.1); salt errors concentrate at long
  horizons only. Confident errors (>= 0.9) are 14-18% of all
  errors; dissociation errors are overwhelmingly low-confidence.

- 2026-11-19 (dissociation thread): set-iteration check (from the interrogation thread's GPT experiment report): phenomena.py and win_build.py iterate DONOR_N / DONOR_O / ACCEPTOR_O sets unsorted, so phen_hb / win_hb row order varies between processes; the row SETS are identical and all joins in this thread are by pair identity. Checked: hb_twostate_f3.py enumerates with sorted() and keys everything by (d_atom, a_atom) (only the simulation RNG stream is order-sensitive, and its medians over ~11k pairs are stable); diss_error_audit.py does no fresh enumeration and aligns slice variables to the same cache rows it predicts on; salt2 E is aligned to phen_salt rows by construction. No change needed for F3-HB / Audit 8. A general fix (sorting the set iterations in phenomena.py / win_build.py) would require rebuilding the caches and is not done.

- 2026-11-19 (half-change thread, via interrogation v27): HC-006 (calibration post-processing) closed without execution on D2's result -- calibration loss 0.0000 at HB formation 1 ns, so no Log Loss is removable by calibration and the -0.005 success condition is out of reach. Next: HC-003. Set-order audit on the half-change side found no set-order-dependent spots; with this thread's check, the audit is complete.

- 2026-11-19 (battery thread, via interrogation v27): set-order audit, added point -- cap() selects training rows by position, so rebuilding the win caches would change the capped subsample and could shift AUC slightly. Existing caches have fixed row order, so past numbers reproduce from those caches; the sorted() fix is deferred until after battery batch 2, with no cache rebuilds in between. Audit 8 regenerates predictions from the fixed caches (first block verified against G's recorded values with d_auc 0.0 on all four lags).
