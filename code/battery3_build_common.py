"""Shared per-origin generator for battery batch 2 builders.

Replicates win_build.build_win's candidate generation exactly (same
origins, same donor/acceptor enumeration, same distances, same
labels), and yields the intermediates each batch-2 builder needs so
that all derived feature caches stay row-aligned with the win caches.

Yields per origin t a dict with:
  t, P (positions at t), win (frames [t-49, t] positions),
  dser (50, P) D-A distances, dca_ser (50, P) C-alpha distances,
  ii, jj (candidate donor/acceptor list indices), rd, ra (residue
  indices), pa (d_atom, a_atom arrays), D (donor x acceptor dists),
  bonded, state_t, Y (P, 10 lags), valid (10,), X (P, 14) base
  features, W (P, 17) window stats, CAi, box, n, frames.
"""
import sys

import numpy as np

sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
sys.path.insert(0, ".")

from features_real import load_replica
from phenomena import (_pd, _mic, _res_maps, _anchor, DONOR_N, DONOR_O,
                       ACCEPTOR_O, HB_DIST, HB_REACH, LAGS)
from win_build import _series_stats


def iter_origins(tid):
    pos, idx, is_pro, box, n = load_replica(tid)
    box = float(box)
    maps, rnames, by_res, keep = _res_maps(tid)
    frames = pos.shape[0]
    ar = np.arange(n)
    seq = np.abs(np.subtract.outer(ar, ar))
    CAi = idx["CA"]
    origins = list(range(49, frames - 1, 5))

    donors, acceptors = [], []
    for k in range(n):
        rn = rnames[k]
        if not is_pro[k]:
            donors.append((maps[k]["N"], k, 0, maps[k]["CA"]))
        for an in DONOR_N.get(rn, ()):
            if an in maps[k]:
                donors.append((maps[k][an], k, 1, _anchor(maps[k], rn, an)))
        for an in DONOR_O.get(rn, ()):
            if an in maps[k]:
                donors.append((maps[k][an], k, 2, _anchor(maps[k], rn, an)))
        acceptors.append((maps[k]["O"], k, 0, maps[k]["C"]))
        if "OXT" in maps[k]:
            acceptors.append((maps[k]["OXT"], k, 0, maps[k]["C"]))
        for an in ACCEPTOR_O.get(rn, ()):
            if an in maps[k]:
                acceptors.append((maps[k][an], k, 1, _anchor(maps[k], rn, an)))
    d_at = np.array([d[0] for d in donors]); d_res = np.array([d[1] for d in donors])
    d_kind = np.array([d[2] for d in donors]); d_anc = np.array([d[3] for d in donors])
    a_at = np.array([a[0] for a in acceptors]); a_res = np.array([a[1] for a in acceptors])
    a_kind = np.array([a[2] for a in acceptors]); a_anc = np.array([a[3] for a in acceptors])
    diff_res = d_res[:, None] != a_res[None, :]

    for t in origins:
        P = pos[t]
        dca = _pd(P[CAi], P[CAi], box)
        burial = ((dca <= 8.0) & (seq >= 1)).sum(axis=1)
        valid = np.array([t + lag <= frames - 1 for lag in LAGS])
        D = _pd(P[d_at], P[a_at], box)
        bonded = (D <= HB_DIST) & diff_res
        cand = (D <= HB_REACH) & diff_res
        ii, jj = np.where(cand)
        if len(ii) == 0:
            continue
        rd, ra = d_res[ii], a_res[jj]
        vA = _mic(P[a_anc[jj]] - P[a_at[jj]], box); vAD = _mic(P[d_at[ii]] - P[a_at[jj]], box)
        cosA = (vA * vAD).sum(axis=1) / np.maximum(1e-9, np.linalg.norm(vA, axis=1) * np.linalg.norm(vAD, axis=1))
        vD = _mic(P[d_anc[ii]] - P[d_at[ii]], box); vDA = -vAD
        cosD = (vD * vDA).sum(axis=1) / np.maximum(1e-9, np.linalg.norm(vD, axis=1) * np.linalg.norm(vDA, axis=1))
        near = (D <= 4.0) & diff_res
        cols = [D[ii, jj], dca[rd, ra], np.log(np.maximum(seq[rd, ra], 1).astype(np.float64)),
                (d_kind[ii] == 0).astype(np.float64), (d_kind[ii] == 2).astype(np.float64),
                (a_kind[jj] == 0).astype(np.float64), cosA, cosD,
                (near.sum(axis=1)[ii] - 1).astype(np.float64), (near.sum(axis=0)[jj] - 1).astype(np.float64),
                bonded.any(axis=1)[ii].astype(np.float64), bonded.any(axis=0)[jj].astype(np.float64),
                burial[rd].astype(np.float64), burial[ra].astype(np.float64)]
        state_t = bonded[ii, jj]
        pa = (d_at[ii], a_at[jj])
        win = pos[t - 49:t + 1]  # (50, atoms, 3)
        A = win[:, pa[0], :]; B = win[:, pa[1], :]
        dser = np.linalg.norm(_mic(A - B, box), axis=2)  # (50 frames, P pairs)
        s50 = _series_stats(dser)
        s10 = _series_stats(dser[-10:])
        caA = win[:, CAi[rd], :]; caB = win[:, CAi[ra], :]
        dca_ser = np.linalg.norm(_mic(caA - caB, box), axis=2)  # (50, P)
        wcols = np.concatenate([s10, s50, dca_ser.std(axis=0, keepdims=True)], axis=0)
        Y = np.zeros((len(state_t), len(LAGS)), dtype=bool)
        for li, lag in enumerate(LAGS):
            if not valid[li]:
                continue
            f = t + lag
            dd = np.linalg.norm(_mic(pos[f, pa[0]] - pos[f, pa[1]], box), axis=1)
            Y[:, li] = dd <= HB_DIST
        yield dict(
            t=t, P=P, win=win, dser=dser, dca_ser=dca_ser,
            ii=ii, jj=jj, rd=rd, ra=ra, pa=pa, D=D, bonded=bonded,
            state_t=state_t, Y=Y, valid=valid,
            X=np.stack(cols, axis=1).astype(np.float32),
            W=wcols.T.astype(np.float32),
            d_at=d_at, a_at=a_at, d_res=d_res, a_res=a_res,
            d_anc=d_anc, a_anc=a_anc, d_kind=d_kind, a_kind=a_kind,
            CAi=CAi, box=box, n=n, frames=frames, pos=pos,
        )


def tids_for(protein):
    return [f"atlas-{protein}-analysis-R{r}" for r in (1, 2, 3)]
