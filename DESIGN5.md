# Design addendum 5: battery of trajectory substitutes

Requested by Echizen on 2026-11-15: try many (dozens of) methods
that could substitute for the trajectory itself. Context: the
true past window adds +0.03..+0.04 AUC, but two structure-only
generators recovered ~0% of it (ANM Gaussian features, DESIGN3;
Go-model CG window, DESIGN4). Leading hypothesis to test: the
gain is the pair's realised recent history, which no function of
the single structure can supply. The battery is designed to give
that hypothesis every chance to fail.

## Arms (HB formation, lag 10 primary; test 1mix_A, finalists
also 2qt4_A; HistGBM and protocol unchanged)

Static enrichment (no dynamics; controls whether the window was
partly compensating for the thin 14-feature base set):
  S1 rich statics (~100 features: donor/acceptor atom-pair
     distance block, min heavy-atom and centroid distances,
     competitor distances/counts, phi/psi of both residues,
     local H-bond environment, atom-level packing, residue-type
     one-hots and class features)
  S2 rich statics + true window (key control: does the window
     still add on top of rich statics?)

Learned substitutes (distillation):
  L1 window features predicted from statics by per-feature GBM
     regressors fitted on the training proteins; arm = statics +
     predicted window. This is the strongest structure-only
     substitute: the conditional expectation of the window
     statistics given the structure.

Physical generators:
  P1 ENM features on the stride-100 subset (sigma projections,
     Gaussian fractions, per-residue fluctuation, pair
     fluctuation correlation)
  P2 ANM-sampled window: synthetic frames sampled from the ANM
     Gaussian with OU-correlated mode amplitudes, virtual
     donor/acceptor atoms as in DESIGN4, full 17 statistics
     measured on the synthetic trajectory
  P3 Go CG, stiffened (kbond x5, eps x5; amplitude calibration)
  P4 Go CG, two seeds averaged (sampling-noise reduction)
  P5 Go CG as built in DESIGN4 (already measured: ~0%)

## Decision rule

Recovery ratio per arm as before. If every structure-only arm
stays near 0% while S2 shows the true window still adding on
top of rich statics, the realised-history reading stands and
the input decision is binary: real short trajectory (AUC
~0.95) or single structure (AUC ~0.92). Any arm recovering a
substantial share reopens the generator question with a
concrete lead.
