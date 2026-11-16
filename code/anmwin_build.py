"""Battery P2: ANM-sampled synthetic window (stride-100 origins).

Phase A (this script): sample a 50-frame C-alpha trajectory from
the ANM Gaussian at each origin (mode amplitudes follow OU
processes, so the samples are time-correlated), place virtual
donor/acceptor atoms via the local Ca frame (as in cg_build),
and store the donor-acceptor distance series at gamma=1 plus
the Ca-pair std. Phase B (anmwin_finalize.py) rescales the
series by one global factor fitted on the training proteins
and computes the 17 window statistics.
"""
import sys
import zlib
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
sys.path.insert(0, ".")
from scipy.linalg import eigh
from features_real import load_replica
from enm_build import _hessian
from cg_build import _offsets, _place, ORIGINS

NMODES = 150


def sample_series(tid):
    cache = Path(f"anmser_{tid}.npz")
    if cache.exists():
        return cache
    z = np.load(f"win_hb_{tid}.npz")
    pos, idx, is_pro, box, n = load_replica(tid)
    CAi = idx["CA"]
    origin_all = z["origin"]
    sel = np.isin(origin_all, ORIGINS)
    win_idx = np.where(sel)[0]
    d_atom, a_atom = z["d_atom"][sel], z["a_atom"][sel]
    d_res, a_res = z["d_res"][sel], z["a_res"][sel]
    origins_sel = origin_all[sel]
    series = np.zeros((len(win_idx), 50), dtype=np.float32)
    caca_std = np.zeros(len(win_idx), dtype=np.float32)
    seed0 = zlib.crc32(tid.encode())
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
        modes = v[:, keep].T.reshape(-1, n, 3)  # (K, n, 3)
        rng = np.random.default_rng(seed0 + t)
        tau = np.clip(20.0 * np.sqrt(w.min() / w), 1.5, 20.0)
        rho = np.exp(-1.0 / tau)
        q = np.zeros((50, len(w)))
        q[0] = rng.normal(size=len(w)) / np.sqrt(w)
        for f in range(1, 50):
            q[f] = rho * q[f - 1] + np.sqrt((1 - rho ** 2) / w) * rng.normal(size=len(w))
        disp = np.einsum("fk,kna->fna", q, modes)  # (50, n, 3)
        ca_frames = ca0[None] + disp
        off_d = _offsets(ca0, pos[t][d_atom[rows]], d_res[rows])
        off_a = _offsets(ca0, pos[t][a_atom[rows]], a_res[rows])
        D = np.stack([_place(ca_frames[f], d_res[rows], off_d) for f in range(50)])
        A = np.stack([_place(ca_frames[f], a_res[rows], off_a) for f in range(50)])
        series[rows] = np.linalg.norm(D - A, axis=2).T.astype(np.float32)
        cd = np.linalg.norm(ca_frames[:, d_res[rows]] - ca_frames[:, a_res[rows]], axis=2)
        caca_std[rows] = cd.std(axis=0).astype(np.float32)
    np.savez_compressed(cache, series=series, caca_std=caca_std, win_idx=win_idx)
    return cache


if __name__ == "__main__":
    for tid in sys.argv[1:]:
        sample_series(tid)
        print(tid, "series done", flush=True)
