"""Realised-history features for salt-bridge candidate pairs.

Recomputes the phenomena.py salt candidates and base-12 features
exactly (asserted equal to the phen cache), and adds 8 features
from the pair distance (min over charged atoms) series over the
past 50 frames ending at the origin:
  frac50, age50, breaks50, dmin_mean50, dmin_min50, dmin_std50,
  frac10, age10     (bonded = dmin <= 4.0 A)
Cache: salt_hist_{tid}.npz with H aligned to phen_salt rows.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
sys.path.insert(0, ".")
from features_real import load_replica
from phenomena import _pd, _mic, _res_maps, SALT_DIST, SALT_REACH


def _age(bonded):
    """Trailing run length of True for each column of (frames, pairs)."""
    age = np.zeros(bonded.shape[1])
    alive = np.ones(bonded.shape[1], dtype=bool)
    for k in range(bonded.shape[0] - 1, -1, -1):
        age += alive & bonded[k]
        alive &= bonded[k]
    return age


def build(tid):
    cache = Path(f"salt_hist_{tid}.npz")
    if cache.exists():
        return cache
    pos, idx, is_pro, box, n = load_replica(tid)
    box = float(box)
    maps, rnames, by_res, keep = _res_maps(tid)
    frames = pos.shape[0]
    ar = np.arange(n)
    seq = np.abs(np.subtract.outer(ar, ar))
    CAi = idx["CA"]
    origins = list(range(20, frames - 1, 5))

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
    pi = np.array([p[0] for p in pos_res]); ni = np.array([q[0] for q in neg_res])
    pa = np.array([a for _, ats in pos_res for a in ats])
    p_owner = np.array([i for i, (_, ats) in enumerate(pos_res) for _ in ats])
    na = np.array([a for _, ats in neg_res for a in ats])
    n_owner = np.array([j for j, (_, ats) in enumerate(neg_res) for _ in ats])
    np_, nn_ = len(pos_res), len(neg_res)

    def dmin_mat(f):
        R = _pd(pos[f, pa], pos[f, na], box)
        M = np.full((np_, nn_), np.inf)
        np.minimum.at(M, (np.repeat(p_owner, len(na)), np.tile(n_owner, len(pa))), R.ravel())
        return M

    Xs, Hs, Os = [], [], []
    for t in origins:
        P = pos[t]
        dca = _pd(P[CAi], P[CAi], box)
        burial = ((dca <= 8.0) & (seq >= 1)).sum(axis=1)
        dmin = dmin_mat(t)
        cent = np.zeros((np_, nn_))
        for a in range(np_):
            ca_ = P[pos_res[a][1]]
            for b in range(nn_):
                cb_ = P[neg_res[b][1]]
                cent[a, b] = np.linalg.norm(_mic(ca_.mean(axis=0) - cb_.mean(axis=0), box))
        cand = (dmin <= SALT_REACH) & (seq[np.ix_(pi, ni)] >= 2)
        ii, jj = np.where(cand)
        if len(ii) == 0:
            continue
        rp, rn_ = pi[ii], ni[jj]
        opp_p = ((dmin <= 8.0)).sum(axis=1); opp_n = ((dmin <= 8.0)).sum(axis=0)
        same_p = ((dca <= 10.0) & (seq >= 1))[np.ix_(pi, pi)].sum(axis=1)
        same_n = ((dca <= 10.0) & (seq >= 1))[np.ix_(ni, ni)].sum(axis=1)
        cols = [dmin[ii, jj], dca[rp, rn_], cent[ii, jj], np.log(seq[rp, rn_].astype(np.float64)),
                burial[rp].astype(np.float64), burial[rn_].astype(np.float64),
                opp_p[ii].astype(np.float64), opp_n[jj].astype(np.float64),
                same_p[ii].astype(np.float64), same_n[jj].astype(np.float64),
                np.array([1.0 if rnames[r] == "ARG" else 0.0 for r in rp]),
                np.array([1.0 if rnames[r] == "GLU" else 0.0 for r in rn_])]
        Xs.append(np.stack(cols, axis=1).astype(np.float32))
        Os.append(np.full(len(ii), t))
        if t < 49:
            # not enough past frames: history undefined (eval filters
            # to origin >= 49 for both arms)
            Hs.append(np.full((len(ii), 8), np.nan, dtype=np.float32))
            continue
        # history: dmin series over past 50 frames for the candidates
        series = np.empty((50, len(ii)))
        for k, f in enumerate(range(t - 49, t + 1)):
            series[k] = dmin_mat(f)[ii, jj] if f != t else dmin[ii, jj]
        bonded = series <= SALT_DIST
        Hs.append(np.stack([
            bonded.mean(axis=0), _age(bonded),
            (bonded[:-1] & ~bonded[1:]).sum(axis=0).astype(np.float64),
            series.mean(axis=0), series.min(axis=0), series.std(axis=0),
            bonded[-10:].mean(axis=0), _age(bonded[-10:]),
        ], axis=1).astype(np.float32))
    X = np.concatenate(Xs); H = np.concatenate(Hs)
    zp = np.load(f"phen_salt_{tid}.npz")
    assert X.shape == zp["X"].shape and np.allclose(X, zp["X"], atol=1e-4), f"base mismatch {tid}"
    np.savez_compressed(cache, H=H, origin=np.concatenate(Os),
                        names_H=np.array(["frac50", "age50", "breaks50", "dmin_mean50",
                                          "dmin_min50", "dmin_std50", "frac10", "age10"]))
    return cache


if __name__ == "__main__":
    for tid in sys.argv[1:]:
        build(tid)
        print(tid, "done", flush=True)
