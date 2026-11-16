"""Battery P1: ENM features on the stride-100 subset, extended.

Per candidate: sigma_da and sigma_caca (ANM projections as in
enm_build), per-residue fluctuation magnitudes for the donor
and acceptor residues, and the residue fluctuation correlation.
Gaussian fractions are computed in the eval from a calibrated
sigma. Output enmsub_hb_{tid}.npz aligned via win_idx.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
sys.path.insert(0, ".")
from scipy.linalg import eigh
from features_real import load_replica
from phenomena import _mic
from enm_build import _hessian, _pair_sigma
from cg_build import ORIGINS

NMODES = 150


def build(tid):
    cache = Path(f"enmsub_hb_{tid}.npz")
    if cache.exists():
        return cache
    z = np.load(f"win_hb_{tid}.npz")
    pos, idx, is_pro, box, n = load_replica(tid)
    box = float(box)
    CAi = idx["CA"]
    origin_all = z["origin"]
    sel = np.isin(origin_all, ORIGINS)
    win_idx = np.where(sel)[0]
    d_atom, a_atom = z["d_atom"][sel], z["a_atom"][sel]
    d_res, a_res = z["d_res"][sel], z["a_res"][sel]
    origins_sel = origin_all[sel]
    E = np.zeros((len(win_idx), 5), dtype=np.float32)
    for t in ORIGINS:
        rows = np.where(origins_sel == t)[0]
        if len(rows) == 0:
            continue
        ca0 = pos[t][CAi].astype(np.float64)
        H = _hessian(ca0)
        K = min(NMODES + 6, 3 * n)
        w, v = eigh(H, subset_by_index=[0, K - 1])
        keep = w > 1e-6
        w = w[keep]
        modes = v[:, keep].T.reshape(-1, n, 3)
        P = pos[t]
        uda = _mic(P[d_atom[rows]] - P[a_atom[rows]], box)
        uda /= np.maximum(1e-9, np.linalg.norm(uda, axis=1, keepdims=True))
        uca = _mic(P[CAi[d_res[rows]]] - P[CAi[a_res[rows]]], box)
        uca /= np.maximum(1e-9, np.linalg.norm(uca, axis=1, keepdims=True))
        s_da = _pair_sigma(modes, w, d_res[rows], a_res[rows], uda)
        s_ca = _pair_sigma(modes, w, d_res[rows], a_res[rows], uca)
        # per-residue fluctuation magnitude and pair correlation
        cov_trace = (modes ** 2).sum(axis=2) / w[:, None]  # (K, n)
        fl = np.sqrt(cov_trace.sum(axis=0))                # (n,)
        # cross-covariance trace between residue pairs (rows only)
        mi = modes[:, d_res[rows], :] / np.sqrt(w)[:, None, None]
        mj = modes[:, a_res[rows], :] / np.sqrt(w)[:, None, None]
        cross_tr = np.einsum("ksa,ksa->s", mi, mj)
        corr = cross_tr / np.maximum(1e-9, fl[d_res[rows]] * fl[a_res[rows]])
        E[rows] = np.stack([s_da, s_ca, fl[d_res[rows]], fl[a_res[rows]], corr], axis=1)
    np.savez_compressed(cache, E=E, win_idx=win_idx)
    return cache


if __name__ == "__main__":
    for tid in sys.argv[1:]:
        build(tid)
        print(tid, "done", flush=True)
