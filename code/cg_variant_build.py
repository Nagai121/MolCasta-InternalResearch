"""Battery Stage 3: Go CG variants (stride-100 subset).

  stiff  kbond/eps x5 (fluctuation amplitude ~1/sqrt(5), matching
         the true window's scale) -> cgstiff_hb_{tid}.npz
  seed2  original parameters, different RNG stream; the eval
         averages W_cg across seeds -> cgseed2_hb_{tid}.npz
Usage: cg_variant_build.py <stiff|seed2> <tid...>
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
sys.path.insert(0, ".")
from features_real import load_replica
from phenomena import _mic
from win_build import _series_stats
from gen_go import simulate_go
from cg_build import _offsets, _place, ORIGINS, FRAMES, SAVE_EVERY

VARIANTS = {
    "stiff": dict(kbond=250.0, eps_nat=6.0, eps_rep=4.0, seed_mult=1000003, tag="cgstiff"),
    "seed2": dict(kbond=50.0, eps_nat=1.2, eps_rep=0.8, seed_mult=3000007, tag="cgseed2"),
}


def build(tid, rep_seed, var):
    cache = Path(f"{var['tag']}_hb_{tid}.npz")
    if cache.exists():
        return cache
    z = np.load(f"win_hb_{tid}.npz")
    pos, idx, is_pro, box, n = load_replica(tid)
    box = float(box)
    CAi = idx["CA"]
    origin_all = z["origin"]
    sel = np.isin(origin_all, ORIGINS)
    win_idx = np.where(sel)[0]
    org = origin_all[sel]
    d_atom, a_atom = z["d_atom"][sel], z["a_atom"][sel]
    d_res, a_res = z["d_res"][sel], z["a_res"][sel]
    W = np.zeros((len(win_idx), 17), dtype=np.float32)
    seqsep = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    for t in ORIGINS:
        m = org == t
        if not m.any():
            continue
        ca0 = pos[t][CAi].astype(np.float64)
        d = ca0[:, None, :] - ca0[None, :, :]
        d -= box * np.round(d / box)
        dist = np.linalg.norm(d, axis=2)
        native = np.where((dist <= 8.5) & (seqsep >= 3), dist, 0.0)
        save_pos = np.empty((FRAMES, n, 3))
        state = np.array([var["seed_mult"] * (rep_seed + 1) + t], dtype=np.uint64)
        simulate_go(ca0.copy(), box, native, FRAMES * SAVE_EVERY, SAVE_EVERY,
                    0.02, 20.0, var["kbond"], var["eps_nat"], var["eps_rep"], 5.0,
                    state, save_pos)
        rows = np.where(m)[0]
        off_d = _offsets(ca0, pos[t][d_atom[rows]], d_res[rows])
        off_a = _offsets(ca0, pos[t][a_atom[rows]], a_res[rows])
        series = np.empty((FRAMES, len(rows)))
        ca_series = np.empty((FRAMES, len(rows)))
        for f in range(FRAMES):
            ca = save_pos[f]
            pd_ = _place(ca, d_res[rows], off_d)
            pa_ = _place(ca, a_res[rows], off_a)
            series[f] = np.linalg.norm(_mic(pd_ - pa_, box), axis=1)
            ca_series[f] = np.linalg.norm(
                _mic(ca[d_res[rows]] - ca[a_res[rows]], box), axis=1)
        s50 = _series_stats(series)
        s10 = _series_stats(series[-10:])
        W[rows] = np.concatenate(
            [s10, s50, ca_series.std(axis=0, keepdims=True)], axis=0).T
    np.savez_compressed(cache, W_cg=W, win_idx=win_idx, origins=np.array(ORIGINS))
    return cache


if __name__ == "__main__":
    var = VARIANTS[sys.argv[1]]
    for i, tid in enumerate(sys.argv[2:]):
        build(tid, i, var)
        print(var["tag"], tid, "done", flush=True)
