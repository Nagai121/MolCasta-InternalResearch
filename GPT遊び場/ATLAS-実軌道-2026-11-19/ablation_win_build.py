"""Window-feature builder for HB candidates (Experiments A and B).

One pass per replica: candidates and the 14 base features are
computed exactly as in phenomena.py (HB branch), plus distance
series statistics over the 10- and 50-frame windows ending at t,
and the pair identities both experiments need.

Origins: stride 5, t >= 49 (both windows complete).
Cache: win_hb_{tid}.npz (skipped if present).
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
sys.path.insert(0, ".")
from features_real import load_replica
from phenomena import (_pd, _mic, _res_maps, _anchor, DONOR_N, DONOR_O,
                       ACCEPTOR_O, HB_DIST, HB_REACH, LAGS)

WIN_NAMES = []
for w in (10, 50):
    for s in ("mean", "min", "std", "slope", "frac35", "frac45", "runlen", "maxrun"):
        WIN_NAMES.append(f"w{w}_{s}")
WIN_NAMES.append("w50_caca_std")


def _series_stats(series):
    """series: (W, P) distances, last row is t. Returns (8, P) stats."""
    W = series.shape[0]
    mean = series.mean(axis=0)
    mn = series.min(axis=0)
    std = series.std(axis=0)
    tt = np.linspace(0.0, 1.0, W)
    tc = tt - tt.mean()
    slope = (tc[:, None] * (series - mean)).sum(axis=0) / (tc * tc).sum()
    bonded = series <= HB_DIST
    frac35 = bonded.mean(axis=0)
    frac45 = (series <= 4.5).mean(axis=0)
    runlen = np.zeros(series.shape[1])
    maxrun = np.zeros(series.shape[1])
    run = np.zeros(series.shape[1])
    for f in range(W):
        run = np.where(bonded[f], run + 1, 0)
        maxrun = np.maximum(maxrun, run)
    runlen = run
    return np.stack([mean, mn, std, slope, frac35, frac45, runlen, maxrun])


def build_win(tid):
    cache = Path(f"win_hb_{tid}.npz")
    if cache.exists():
        return cache
    pos, idx, is_pro, box, n = load_replica(tid)
    box = float(box)
    maps, rnames, by_res, keep = _res_maps(tid)
    frames = pos.shape[0]
    ar = np.arange(n)
    seq = np.abs(np.subtract.outer(ar, ar))
    CAi = idx["CA"]
    origins = (list(range(49, frames - 1, 5)) if '1mix_A' in tid else
               sorted(set(range(49, frames - 1, 20)) | {49, 79, 299, 449}))  # 4 exact R8 origins + broad training samples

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

    Xs, Ws, Ss, Ys, Vs, Os, PD, PA, RD, RA = [], [], [], [], [], [], [], [], [], []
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
        # window series for the candidate pairs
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
        Xs.append(np.stack(cols, axis=1).astype(np.float32))
        Ws.append(wcols.T.astype(np.float32))
        Ss.append(state_t); Ys.append(Y)
        Vs.append(np.broadcast_to(valid, (len(state_t), len(LAGS))).copy())
        Os.append(np.full(len(state_t), t, dtype=np.int32))
        PD.append(pa[0].astype(np.int32)); PA.append(pa[1].astype(np.int32))
        RD.append(rd.astype(np.int32)); RA.append(ra.astype(np.int32))
    np.savez_compressed(cache, X=np.concatenate(Xs), W=np.concatenate(Ws),
                        state=np.concatenate(Ss), Y=np.concatenate(Ys),
                        valid=np.concatenate(Vs), origin=np.concatenate(Os),
                        d_atom=np.concatenate(PD), a_atom=np.concatenate(PA),
                        d_res=np.concatenate(RD), a_res=np.concatenate(RA),
                        base_names=np.array(["d_DA", "d_CACA", "log_seqsep", "donor_bbN",
                                             "donor_sideO", "acceptor_bbO", "cos_at_A", "cos_at_D",
                                             "n_acc_near_D", "n_don_near_A", "donor_bonded_any",
                                             "acceptor_bonded_any", "burial_donor", "burial_acceptor"]),
                        win_names=np.array(WIN_NAMES), lags=LAGS)
    return cache


if __name__ == "__main__":
    tids = sys.argv[1:]
    for tid in tids:
        c = build_win(tid)
        z = np.load(c)
        print(tid, "samples", len(z["state"]), "origins", len(set(z["origin"].tolist())), flush=True)
