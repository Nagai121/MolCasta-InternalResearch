"""Trial F2 (DESIGN11): static vs dynamic disorder in
salt-bridge dwell times. Same population and dwell extraction
as trial F (salt_twostate.py): 12 non-test proteins x 3
replicas, pairs ever bonded (dmin <= 4.0 A), 100 ps frames.
Per-pair statistics only for pairs with >= 30 completed dwells.

Measurements (fixed in DESIGN11):
  1. per-pair completed-dwell CV (median, IQR over pairs)
  2. lag-1 correlation of successive dwell durations per pair
  3. robustness vs the 100 ps discretisation: observed
     fraction of 1-frame dwells vs the geometric prediction
     1/mean at the pair's own mean
Classification (fixed in advance):
  median per-pair CV in [0.85, 1.18] -> static disorder dominant
  median per-pair CV > 1.18          -> dynamic disorder present
  fewer than 50 qualifying pairs     -> underpowered, no claim
Output: results_twostate_f2.json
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
MIN_DWELLS = 30


def pair_dwells():
    """Yield (tid, a, b, completed dwell lengths in frames, in
    time order) for every ever-bonded pair, as in trial F."""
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
            ii, jj = np.where(ever)
            for a, b in zip(ii, jj):
                s = bonded[:, a, b]
                chg = np.flatnonzero(np.diff(s.astype(np.int8))) + 1
                bounds = np.concatenate([[0], chg, [frames]])
                done = []
                for bi in range(len(bounds) - 1):
                    start, end = bounds[bi], bounds[bi + 1]
                    last = bi == len(bounds) - 2
                    if s[start] and not (last and end == frames):
                        done.append(end - start)
                yield tid, int(a), int(b), done
            print(tid, "done", flush=True)


def main():
    rows = []
    n_pairs = 0
    for tid, a, b, done in pair_dwells():
        n_pairs += 1
        if len(done) < MIN_DWELLS:
            continue
        d = np.asarray(done, dtype=float)
        cv = float(d.std() / d.mean())
        lag1 = float(np.corrcoef(d[:-1], d[1:])[0, 1]) if len(d) > 2 else np.nan
        frac1 = float((d == 1).mean())
        geo1 = float(1.0 / d.mean())
        rows.append({"tid": tid, "pos_i": a, "neg_i": b,
                     "n_dwells": int(len(d)), "mean_frames": float(d.mean()),
                     "cv": cv, "lag1_corr": lag1,
                     "frac_1frame": frac1, "geom_pred_1frame": geo1})
    cvs = np.array([r["cv"] for r in rows])
    lag1s = np.array([r["lag1_corr"] for r in rows])
    med_cv = float(np.median(cvs)) if len(rows) else None
    if len(rows) < 50:
        verdict = "underpowered"
    elif med_cv is not None and 0.85 <= med_cv <= 1.18:
        verdict = "static_dominant"
    elif med_cv is not None and med_cv > 1.18:
        verdict = "dynamic_present"
    else:
        verdict = "below_band_unclassified"
    out = {"n_pairs_ever_bonded": n_pairs,
           "min_dwells": MIN_DWELLS,
           "n_qualifying_pairs": int(len(rows)),
           "per_pair_cv": {"median": med_cv,
                           "q25": float(np.percentile(cvs, 25)) if len(rows) else None,
                           "q75": float(np.percentile(cvs, 75)) if len(rows) else None},
           "lag1_corr_median": float(np.nanmedian(lag1s)) if len(rows) else None,
           "frac_1frame_median": float(np.median([r["frac_1frame"] for r in rows])) if rows else None,
           "geom_pred_1frame_median": float(np.median([r["geom_pred_1frame"] for r in rows])) if rows else None,
           "verdict": verdict,
           "pairs": rows}
    Path("results_twostate_f2.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "pairs"}, indent=1),
          flush=True)


if __name__ == "__main__":
    main()
