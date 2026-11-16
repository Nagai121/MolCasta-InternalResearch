"""Trial F (from interrogation v1), measurement stage only:
can a two-state (bonded / unbonded) Markov picture reproduce
the salt-bridge time distributions in the existing training
trajectories? No learned model is built here.

From the 12 non-test proteins x 3 replicas (protein data via
MiniTopol, as everywhere): for every + / - residue pair with
sequence separation >= 2 that is bonded (dmin <= 4.0 A) at least
once, collect over the full 1001 frames
  - bonded dwell durations (completed runs and right-censored)
  - reformation gaps (unbonded runs between two bonded runs)
  - time to first break for pairs bonded at frame 0
Gate fixed in DESIGN10: the dwell Kaplan-Meier survival curve
vs the exponential with the censoring-aware MLE rate must not
deviate by >= 0.10 anywhere on [0, 100 ns], and the completed-
dwell coefficient of variation must lie in [0.85, 1.18]
(exponential: CV = 1). Otherwise the two-state picture fails
the measurement gate and no model is built.
Output: results_twostate.json
"""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
sys.path.insert(0, ".")
from features_real import load_replica
from phenomena import _pd, _res_maps, SALT_DIST
from window_eval import PROTEINS

TESTS = {"1mix_A", "2qt4_A"}
DT = 0.1  # ns per frame


def km_survival(durations, censored):
    """Kaplan-Meier survival at the observed event times."""
    d = np.sort(np.asarray(durations, dtype=float))
    c = np.asarray(censored, dtype=bool)
    times, surv, out_t, out_s = [], [], [], []
    n = len(d)
    s = 1.0
    i = 0
    order = np.argsort(np.where(c, -1, 1))  # not used; simple loop below
    # simple loop over unique event times
    ev_times = np.unique(d[~c]) if (~c).any() else np.array([])
    for t in ev_times:
        at_risk = np.sum(d >= t)
        events = np.sum((d == t) & (~c))
        if at_risk > 0:
            s *= (1 - events / at_risk)
        out_t.append(float(t)); out_s.append(float(s))
    return np.array(out_t), np.array(out_s)


def main():
    dwell_done, dwell_cens = [], []
    gap_done = []
    first_done, first_cens = [], []
    n_pairs = 0
    for p in PROTEINS:
        if p in TESTS:
            continue
        for r in (1, 2, 3):
            tid = f"atlas-{p}-analysis-R{r}"
            pos, idx, is_pro, box, n = load_replica(tid)
            box = float(box)
            maps, rnames, by_res, keep = _res_maps(tid)
            frames = pos.shape[0]
            pos_res, neg_res = [], []
            for k in range(n):
                if rnames[k] == "LYS" and "NZ" in maps[k]:
                    pos_res.append((k, [maps[k]["NZ"]]))
                elif rnames[k] == "ARG":
                    pos_res.append((k, [maps[k][a] for a in ("NE", "NH1", "NH2") if a in maps[k]]))
                if rnames[k] == "ASP":
                    neg_res.append((k, [maps[k][a] for a in ("OD1", "OD2") if a in maps[k]]))
                elif rnames[k] == "GLU":
                    neg_res.append((k, [maps[k][a] for a in ("OE1", "OE2") if a in maps[k]]))
            pa = np.array([a for _, ats in pos_res for a in ats])
            p_owner = np.array([i for i, (_, ats) in enumerate(pos_res) for _ in ats])
            na = np.array([a for _, ats in neg_res for a in ats])
            n_owner = np.array([j for j, (_, ats) in enumerate(neg_res) for _ in ats])
            np_, nn_ = len(pos_res), len(neg_res)
            seqok = np.abs(np.subtract.outer([q[0] for q in pos_res],
                                             [q[0] for q in neg_res])) >= 2
            bonded = np.zeros((frames, np_, nn_), dtype=bool)
            for f in range(frames):
                R = _pd(pos[f, pa], pos[f, na], box)
                M = np.full((np_, nn_), np.inf)
                np.minimum.at(M, (np.repeat(p_owner, len(na)),
                                  np.tile(n_owner, len(pa))), R.ravel())
                bonded[f] = (M <= SALT_DIST) & seqok
            ever = bonded.any(axis=0)
            n_pairs += int(ever.sum())
            ii, jj = np.where(ever)
            for a, b in zip(ii, jj):
                s = bonded[:, a, b]
                # runs
                chg = np.flatnonzero(np.diff(s.astype(np.int8))) + 1
                bounds = np.concatenate([[0], chg, [frames]])
                for bi in range(len(bounds) - 1):
                    start, end = bounds[bi], bounds[bi + 1]
                    dur = end - start
                    state = s[start]
                    last = bi == len(bounds) - 2
                    first = bi == 0
                    if state:
                        if last and end == frames:
                            dwell_cens.append(dur)
                        else:
                            dwell_done.append(dur)
                        if first and start == 0:
                            (first_cens if last and end == frames else first_done).append(dur)
                    else:
                        if not first and not last:
                            gap_done.append(dur)
            print(tid, "pairs so far", n_pairs, flush=True)
    dwell_done = np.array(dwell_done, dtype=float) * DT
    dwell_cens = np.array(dwell_cens, dtype=float) * DT
    gap_done = np.array(gap_done, dtype=float) * DT
    first_done = np.array(first_done, dtype=float) * DT
    first_cens = np.array(first_cens, dtype=float) * DT
    # exponential MLE rate with right censoring: events / exposure
    exposure = dwell_done.sum() + dwell_cens.sum()
    lam = len(dwell_done) / exposure if exposure > 0 else np.nan
    alld = np.concatenate([dwell_done, dwell_cens])
    allc = np.concatenate([np.zeros(len(dwell_done), bool),
                           np.ones(len(dwell_cens), bool)])
    kt, ks = km_survival(alld, allc)
    grid = np.linspace(0, 100, 401)
    km_g = np.array([ks[kt <= t][-1] if (kt <= t).any() else 1.0 for t in grid])
    exp_g = np.exp(-lam * grid)
    max_dev = float(np.max(np.abs(km_g - exp_g)))
    cv = float(dwell_done.std() / dwell_done.mean()) if len(dwell_done) else np.nan

    def stats(x):
        if len(x) == 0:
            return {"n": 0}
        return {"n": int(len(x)), "mean": float(x.mean()),
                "median": float(np.median(x)),
                "q25": float(np.percentile(x, 25)),
                "q75": float(np.percentile(x, 75)),
                "frac_gt_1ns": float((x > 1.0).mean()),
                "frac_gt_10ns": float((x > 10.0).mean())}
    out = {"n_pairs_ever_bonded": n_pairs,
           "dwell_completed": stats(dwell_done),
           "dwell_censored_n": int(len(dwell_cens)),
           "dwell_cv_completed": cv,
           "exp_rate_per_ns": float(lam),
           "km_vs_exp_max_dev": max_dev,
           "reformation_gap": stats(gap_done),
           "first_break_completed": stats(first_done),
           "first_break_censored_n": int(len(first_cens)),
           "gate_pass": bool(max_dev < 0.10 and 0.85 <= cv <= 1.18)}
    Path("results_twostate.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()
