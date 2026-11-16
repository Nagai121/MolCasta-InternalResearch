# Design addendum 7: LPD proof of concept — fields initialised from the real past trajectory

Requested by Echizen on 2026-11-15. Cheap proof-of-concept version
of LPD (Layered Probability-field Dynamics), with one deliberate
change to the original LPD input policy: the probability fields
are NOT built from a single structure. They are initialised from
the real past trajectory (the same 50-frame window that the
window-feature experiments use). Rationale, from the preceding
results:

- Single-structure HB formation saturates at AUC 0.9201 (1mix_A,
  1 ns); the realised past window lifts it to 0.9496 (GBM + window
  features), and the working reading is that the gain is the
  realised recent history, not fluctuation statistics.
- Structure-only generators of a substitute window (ENM, coarse-
  grained MD; DESIGN3/4/5 battery) recovered ~0% of that gain.
- So the field representation is tested where the information
  actually is: in the realised history itself.

## Task and protocol (unchanged from DESIGN2, Experiment A)

- Phenomenon/task: hydrogen-bond formation (general HB definition
  of phenomena.py / win_build.py), not bonded at t, lag 10 frames
  (1 ns; analysis frames are 0.1 ns apart).
- Split: train 13 proteins, test 1mix_A; confirmation on 2qt4_A
  (retrained without it). Identical samples to the window study:
  the win_hb caches (origins stride 5, t >= 49).
- Metrics: AUC, Brier, Log Loss, ECE via rod_eval.py.
- References on identical samples: base GBM (AUC 0.9212 on
  1mix_A), GBM + window features (0.9496 on 1mix_A; 0.9591 on
  2qt4_A).

## Field construction (per candidate pair, from the past window)

For every row of the win_hb caches, take the 50 frames ending at
the origin t (t-49 .. t) and the row's donor atom and acceptor
atom. Positions are unwrapped against the position at t with the
minimum-image convention (box from the replica), so periodic
jumps do not enter the statistics. Per atom, from the unwrapped
window positions x_f (f = 0..49):

- mean position mu (3): mean of x_f. The window centre sits at
  f = 24.5, i.e. 24.5 frames before t.
- covariance Sigma (6, symmetric): population covariance of x_f.
- mean velocity v (3): slope of the least-squares line through
  x_f, in A per frame.

Cache: lpd_hb_{tid}.npz, one file per replica, rows exactly
aligned with win_hb_{tid}.npz. The builder iterates the win
cache's own rows grouped by origin and copies d_atom / a_atom /
origin into the new cache; identity is therefore by construction,
and the evaluator additionally checks (d_atom, a_atom, origin)
equality against the win cache before joining. Stored per row:
mu, Sigma (xx, xy, xz, yy, yz, zz), v for donor and acceptor
(24 float32 values).

## Field evolution to t + lag

- Drift: the centre is first advanced from the window centre to
  t (v * 24.5 frames, not damped), then to t + lag with a damped
  drift: mu' = mu + v * (24.5 + alpha * lag), alpha in
  {0, 0.5, 1}.
- Diffusion: Sigma' = Sigma + 2 * D * (lag in ns) * I,
  D in {0, 0.05, 0.15, 0.45} A^2/ns.
- alpha and D are selected on the training proteins only
  (pooled deterministic subsample, 15k formation rows per
  training protein, best AUC of the field probability below).
  The test proteins are never used for selection. Selection is
  done separately for each test fold, on that fold's 13 training
  proteins.

## Probability derivation

Under the (explicitly assumed) independence of the two atoms,
the difference X_D - X_A is Gaussian with mean mu_D' - mu_A'
and covariance Sigma_D' + Sigma_A'. The sum covariance is
isotropised: sigma^2 = trace(Sigma_D' + Sigma_A') / 3. Then
||X_D - X_A||^2 / sigma^2 follows a noncentral chi-square
distribution with 3 degrees of freedom and noncentrality
||mu_D' - mu_A'||^2 / sigma^2, and

  P(HB formed) = P(||X_D - X_A|| <= 3.5 A)
               = ncx2.cdf(3.5^2 / sigma^2, df=3, nc=||mu'||^2/sigma^2).

This raw probability is evaluated as-is (no fitted calibration)
as the "field alone" arm.

## Arms

1. field alone: the analytic probability above.
2. base GBM (reference, refit on identical samples).
3. base + window GBM (reference, refit on identical samples).
4. base + field GBM: base 14 + 8 field-derived features, all
   computed under the selected (alpha, D):
   p_field, clipped logit(p_field), future mean distance
   ||mu_D' - mu_A'||, extrapolated distance at t
   ||mu_D(t) - mu_A(t)||, isotropic sigma of the difference at
   t + lag, sqrt(trace Sigma_D) + sqrt(trace Sigma_A) at t
   (window spread), closing speed (relative velocity of the two
   field centres projected on the pair axis at t), and
   |v_D - v_A|.
5. base + window + field GBM: tests whether the field carries
   anything beyond the window statistics it was built from.

GBM settings and the 40k-per-protein training cap are identical
to window_eval.py.

## Known weakness, stated in advance

Each atom's field is a marginal distribution. The overlap of two
marginals assumes independence, so joint pair information —
above all "this pair was actually bonded / in contact during the
window", and correlated motion of the two atoms — is dropped by
construction. This is LPD's long-standing correlation problem,
inherited unchanged by this variant; initialising the fields
from the realised trajectory does not fix it, it only gives the
marginals a better starting point. The results must be read with
this in mind: if the field arms fall short of GBM + window, the
gap is a candidate measure of how much of the window's value is
joint pair history rather than per-atom history. Conversely, the
window features' bonded-run statistics (frac35, runlen, maxrun)
are exactly joint-history summaries, so arm 5 against arm 3 is
the sharpest test available here of whether the field adds
anything once joint history is already given to the GBM.

## Recording

Builders and evaluation live in the experiment directory
(~/workspace/rod-survival-exp/: lpd_build.py, lpd_eval.py).
Results go to results_lpd_{test}.json there and are summarised
in LOG.md of this repository after Echizen has been told in the
side chat; the repository push happens after that report, as a
snapshot, with the sync record updated only after the push is
confirmed.
