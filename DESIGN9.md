# DESIGN9: Four approaches to the dissociation problem

Motivation: salt-bridge dissociation is the standing failure case
(1mix_A AUC 0.66 at 1 ns, worse than constant beyond 1 ns), and
HB dissociation is flat at ~0.89. The salt diagnostic (LOG.md)
showed feature poverty was secondary; the main cause read as
information/physics. The user directed all four approaches below
to be tried (2026-11-16). Criteria are fixed in advance.

Common protocol: train 13 proteins / test 1mix_A, 2qt4_A as
confirmation; lags 10/50/200/900 frames (1/5/20/90 ns); metrics
AUC / Brier / Log Loss (+ECE reference) via rod_eval.evaluate;
HistGBM settings as in window_eval.GBM.

## Arm 1: realised-history features for dissociation
For each bonded pair at the origin, features of its own recent
history over the past 50 frames: bonded fraction, current
continuous bond age, number of break events, number of formation
events, distance mean/min/std. HB: win17 already contains
fraction/age/max-run; break/formation counts are added
(diss_trans_build.py). Salt: full history set built by
salt_hist_build.py, aligned to phen_salt rows (base-12 asserted
equal). Win rule: base+history beats base by >= +0.01 AUC at
lag 10 on 1mix_A, same direction on 2qt4_A.

## Arm 2: survival-style pooling across horizons
One GBM trained on all (sample, lag) rows with log10(lag) as an
extra feature, vs the current per-lag GBMs. Same features
(base; a +history variant is run when arm 1 caches exist).
Win rule: Brier improves at >= 3 of the 4 lags on salt
dissociation (1mix_A) with no lag losing > 0.005 AUC; HB
dissociation reported alongside.

## Arm 3: water features for salt bridges
ATLAS "total" format (full system incl. solvent) downloaded for
all 14 proteins via MiniTopol's ATLAS client. Note: MiniTopol's
converter strips solvent by design, so the water coordinates
cannot be held in MiniTopol storage; the user explicitly
authorised (2026-11-16) reading the total-format trajectory
files directly as an exception for this arm only. Frame correspondence validated by recomputing
salt dmin from the total frames' protein atoms against the phen
caches. Features per candidate pair at the origin: water oxygens
within 4 A of each residue's charged atoms, bridging waters
(within 3.5 A of charged atoms of BOTH residues), waters within
4 A of either residue's charged atoms, ions within 6 A of the
pair. Win rule: same +0.01 lag-10 rule as the salt diagnostic,
on formation and dissociation.

## Arm 4: ROD iterative evaluation for dissociation
rod_diffusion.py adapted: nodes are all candidates at an origin
(context), loss and evaluation only on currently bonded pairs,
label = dissociated by lag 10. Competition groups unchanged
(same donor/acceptor atom/residue). Arms T=0 vs T=3 on base14
and base+win, plus a HistGBM reference on identical pairs.
Win rule (same as DESIGN6): T=3 beats its own T=0 by >= +0.003
AUC on the held-out protein.
