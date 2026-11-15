# Design decisions: phenomenon x horizon expansion (2026-11-15)

Instruction from Echizen: extend the ROD study to three phenomena
(hydrogen bonds incl. side chains, salt bridges, atomic contacts;
formation / dissociation / persistence) and to arbitrary prediction
times in 0.1-100 ns, keeping the standard evaluation and the
MolCasta input contract (single structure + phenomenon + time).
MolCasta's own spec is unchanged; this file records the design
choices adopted for the experiments.

## Evaluation

- Standard metrics: AUC, Brier, Log Loss, ECE (equal-width 15 bins,
  fixed definition in code/rod_eval.py), always with a constant
  (base-rate) baseline per cell.
- Split by protein: train = 13 ATLAS proteins, test = 1mix_A
  (3 replicas each), same split as the earlier H-bond study.
- Model: HistGradientBoostingClassifier (400 iters, lr 0.06,
  63 leaves, seed 0), samples capped at 40k per protein per cell.

## Horizons

ATLAS replicas are 100 ns at 100 ps spacing (1,001 frames).
Lag grid (frames): 1, 2, 5, 10, 20, 50, 100, 200, 500, 900
= 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 90 ns. The 100 ns endpoint is
represented by 90 ns: with equilibration cut (first 20 frames) and
stride-5 origins, lag 900 is the largest lag that still leaves
>= 17 usable origins per replica. Features are computed once per
origin (they do not depend on the lag); labels are the phenomenon
state at t + lag for every lag, with a validity mask.

## Phenomenon criteria (state at a frame)

- Hydrogen bond (general): donor heavy atom D in {backbone N
  (non-PRO), side-chain N (LYS NZ; ARG NE/NH1/NH2; ASN ND2;
  GLN NE2; HIS ND1/NE2; TRP NE1), side-chain O (SER OG; THR OG1;
  TYR OH)}; acceptor A = any O (backbone O/OXT, ASP OD1/OD2,
  GLU OE1/OE2, ASN OD1, GLN OE1, SER OG, THR OG1, TYR OH).
  Bonded iff d(D, A) <= 3.5 A. ROD candidates: d(D, A) <= 6.0 A at
  t, different residues. (Distance-only criterion, uniform with the
  earlier study; no angle condition on the state, angles are
  features.)
- Salt bridge: positive residue LYS (NZ) or ARG (NE/NH1/NH2);
  negative ASP (OD1/OD2) or GLU (OE1/OE2). HIS excluded
  (protonation state ambiguous in the data). Bonded iff min
  charged-atom distance <= 4.0 A. Candidates: opposite-charge
  residue pairs with min charged-atom distance <= 10.0 A at t and
  sequence separation >= 2.
- Atomic contact: residues i, j with |i-j| >= 2. Contact iff min
  heavy-atom distance <= 4.5 A. Candidates (reachability filter):
  C-alpha distance <= 12.0 A at t.

## Tasks

For every phenomenon, origins are split by the state at t:
- formation: state(t) = 0, label = state(t + lag)
- dissociation: state(t) = 1, label = 1 - state(t + lag)
- persistence: same fitted model as dissociation read the other
  way (p_persist = 1 - p_dissoc, label = state(t + lag)); metrics
  are computed directly, not derived from dissociation metrics.

## Features (all computed at time t only; no future information)

Per phenomenon, a compact set in the spirit of the earlier v2:
pair distances (incl. C-alpha and anchor-atom geometry), sequence
separation, competition counts (alternative partners within 4 A),
already-bonded context, residue burial (C-alpha neighbours within
8 A), and residue/atom type indicators. Exact lists are in
code/phenomena.py and in each cache's feature names.
