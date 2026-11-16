"""LPD field-cache builder (DESIGN7).

For every row of win_hb_{tid}.npz, build per-atom Gaussian fields
(mean position 3, covariance 6, mean velocity 3) for the donor and
acceptor atoms from the 50 frames ending at the row's origin.
Rows are exactly aligned with the win cache: the builder iterates
the win cache's own rows grouped by origin and copies
d_atom/a_atom/origin into the new cache.

Positions are unwrapped against the position at t (MIC), so
periodic jumps do not enter the statistics. Velocity is the
least-squares slope over the window, in A/frame.
Cache: lpd_hb_{tid}.npz (skipped if present).
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
sys.path.insert(0, ".")
from features_real import load_replica

W = 50
FC = np.arange(W, dtype=np.float64) - (W - 1) / 2.0  # centred frame index
FDEN = float((FC * FC).sum())


def _mic(d, box):
    return d - box * np.round(d / box)


def build_lpd(tid):
    cache = Path(f"lpd_hb_{tid}.npz")
    if cache.exists():
        return cache
    win = np.load(f"win_hb_{tid}.npz")
    origin = win["origin"]; d_atom = win["d_atom"]; a_atom = win["a_atom"]
    nrows = len(origin)
    pos, idx, is_pro, box, n = load_replica(tid)
    box = float(box)
    mu_d = np.zeros((nrows, 3), dtype=np.float32)
    cov_d = np.zeros((nrows, 6), dtype=np.float32)
    vel_d = np.zeros((nrows, 3), dtype=np.float32)
    mu_a = np.zeros((nrows, 3), dtype=np.float32)
    cov_a = np.zeros((nrows, 6), dtype=np.float32)
    vel_a = np.zeros((nrows, 3), dtype=np.float32)
    for t in np.unique(origin):
        rows = np.where(origin == t)[0]
        t = int(t)
        need = np.unique(np.concatenate([d_atom[rows], a_atom[rows]]))
        ref = pos[t, need, :]                                   # (D, 3)
        winpos = pos[t - W + 1:t + 1][:, need, :]               # (W, D, 3)
        unw = ref[None, :, :] + _mic(winpos - ref[None, :, :], box)
        mu = unw.mean(axis=0)                                   # (D, 3)
        xc = unw - mu[None, :, :]
        cov = np.einsum("fai,faj->aij", xc, xc) / W             # (D, 3, 3)
        vel = np.einsum("f,fai->ai", FC, xc) / FDEN             # (D, 3)
        cov6 = np.stack([cov[:, 0, 0], cov[:, 0, 1], cov[:, 0, 2],
                         cov[:, 1, 1], cov[:, 1, 2], cov[:, 2, 2]], axis=1)
        ld = np.searchsorted(need, d_atom[rows])
        la = np.searchsorted(need, a_atom[rows])
        mu_d[rows] = mu[ld]; cov_d[rows] = cov6[ld]; vel_d[rows] = vel[ld]
        mu_a[rows] = mu[la]; cov_a[rows] = cov6[la]; vel_a[rows] = vel[la]
    np.savez_compressed(cache, mu_d=mu_d, cov_d=cov_d, vel_d=vel_d,
                        mu_a=mu_a, cov_a=cov_a, vel_a=vel_a,
                        d_atom=d_atom, a_atom=a_atom, origin=origin,
                        window=np.int64(W), box=np.float64(box))
    return cache


if __name__ == "__main__":
    for tid in sys.argv[1:]:
        c = build_lpd(tid)
        z = np.load(c)
        print(tid, "rows", len(z["origin"]), flush=True)
