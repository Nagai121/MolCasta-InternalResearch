"""Speed-optimized build_v2: identical feature definitions and cache
format as features_real2.build_v2, with per-frame precomputation in
float32 and np.partition for competitor distances."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
sys.path.insert(0, ".")
from features_real import load_replica, HB, REACH
from minitopol import Workspace
from minitopol.registry import Registry

def _mic(d, box):
    return d - box * np.round(d / box)

def _pd(a, b, box):
    d = _mic(a[:, None, :] - b[None, :, :], box)
    return np.sqrt((d * d).sum(axis=2))

def build_v2_fast(tid, lag, stride=5, equil=20):
    cache = Path(f"samples2_real_{tid}_lag{lag}.npz") if stride == 5 else Path(f"samples2_real_{tid}_lag{lag}_s{stride}.npz")
    if cache.exists():
        z = np.load(cache); return z["X"], z["y"], z["names"]
    pos, idx, is_pro, box, n = load_replica(tid)
    pos = pos.astype(np.float32)
    box = float(box)
    reg = Registry(Workspace(Path("atlas-ws/storage")))
    top = reg.atoms(tid).to_pydict()
    res_idx = np.asarray(top["residue_index"]); res_names = top["residue_name"]; atom_names = top["name"]
    by_res = {}
    for a in range(len(atom_names)):
        by_res.setdefault(int(res_idx[a]), []).append(a)
    keep = [r for r in sorted(by_res) if {"N", "CA", "C", "O"} <= {atom_names[a] for a in by_res[r]}]
    names_arr = np.array([res_names[by_res[r][0]] for r in keep])
    assert len(names_arr) == n
    frames = pos.shape[0]
    ar = np.arange(n)
    seq = np.abs(np.subtract.outer(ar, ar))
    cross = (seq >= 2) & (~is_pro[:, None])
    gly = (names_arr == "GLY").astype(np.float64)
    bbranched = np.isin(names_arr, ["VAL", "ILE", "THR"]).astype(np.float64)
    charged = np.isin(names_arr, ["ASP", "GLU", "LYS", "ARG"]).astype(np.float64)
    prev_i = np.maximum(0, ar - 1); next_i = np.minimum(n - 1, ar + 1)
    X, y = [], []
    for t in range(equil, frames - lag, stride):
        A = {k: pos[t, idx[k]].astype(np.float64) for k in ("N", "CA", "C", "O")}
        D = {}
        for a in ("N", "CA", "C", "O"):
            for b in ("N", "CA", "C", "O"):
                D[(a, b)] = _pd(A[a], A[b], box)
        d_no = D[("N", "O")]
        hb_t = d_no <= HB
        near_no = (d_no <= 4.0) & cross
        nO_around_N = near_no.sum(axis=1); nN_around_O = near_no.sum(axis=0)
        burial = ((D[("CA", "CA")] <= 8.0) & (seq >= 1)).sum(axis=1)
        N, CA, C, O = A["N"], A["CA"], A["C"], A["O"]
        u1 = _mic(C[prev_i] - N, box); u1 /= np.maximum(1e-9, np.linalg.norm(u1, axis=1))[:, None]
        u2 = _mic(CA - N, box); u2 /= np.maximum(1e-9, np.linalg.norm(u2, axis=1))[:, None]
        h_dir = -(u1 + u2); h_dir /= np.maximum(1e-9, np.linalg.norm(h_dir, axis=1))[:, None]
        H = N + 1.02 * h_dir
        d_ho = np.linalg.norm(_mic(H[:, None, :] - O[None, :, :], box), axis=2)
        v_hn = _mic(N - H, box)[:, None, :]
        v_ho = _mic(O[None, :, :] - H[:, None, :], box)
        cos_nho = (v_hn * v_ho).sum(axis=2) / np.maximum(1e-9, np.linalg.norm(v_ho, axis=2) * np.linalg.norm(v_hn, axis=2))
        v_co = _mic(O - C, box)
        v_on = _mic(N[:, None, :] - O[None, :, :], box)
        cos_o = (v_co[None, :, :] * v_on).sum(axis=2) / np.maximum(
            1e-9, np.linalg.norm(v_co, axis=1)[None, :] * np.linalg.norm(v_on, axis=2))
        v_can = _mic(N - CA, box)
        v_no_vec = _mic(O[None, :, :] - N[:, None, :], box)
        cos_n = (v_can[:, None, :] * v_no_vec).sum(axis=2) / np.maximum(
            1e-9, np.linalg.norm(v_can, axis=1)[:, None] * np.linalg.norm(v_no_vec, axis=2))
        hb_any = hb_t & cross
        donor_bonded = hb_any.any(axis=1).astype(np.float64)
        acceptor_bonded = hb_any.any(axis=0).astype(np.float64)
        d_masked = np.where(cross, d_no, np.inf)
        donor_second = np.partition(d_masked, 1, axis=1)[:, 1]
        acceptor_second = np.partition(d_masked, 1, axis=0)[1, :]
        bend = np.linalg.norm(_mic(A["CA"][next_i] - A["CA"][prev_i], box), axis=1)
        cand = cross & (d_no <= REACH) & (~hb_t)
        ii, jj = np.where(cand)
        cols = [
            d_no[ii, jj], D[("CA", "CA")][ii, jj], np.log(seq[ii, jj].astype(np.float64)),
            cos_o[ii, jj], cos_n[ii, jj],
            nO_around_N[ii].astype(np.float64), nN_around_O[jj].astype(np.float64),
            burial[ii].astype(np.float64), burial[jj].astype(np.float64),
        ]
        for a in ("N", "CA", "C", "O"):
            for b in ("N", "CA", "C", "O"):
                if (a, b) in (("N", "O"), ("CA", "CA")):
                    continue
                cols.append(D[(a, b)][ii, jj])
        cols += [
            d_ho[ii, jj], cos_nho[ii, jj],
            donor_bonded[ii], acceptor_bonded[jj],
            np.minimum(donor_second[ii], 12.0), np.minimum(acceptor_second[jj], 12.0),
            gly[ii], gly[jj], bbranched[ii], bbranched[jj], charged[ii], charged[jj],
            bend[ii], bend[jj],
        ]
        X.append(np.stack(cols, axis=1))
        d_f = _pd(pos[t + lag, idx["N"]].astype(np.float64), pos[t + lag, idx["O"]].astype(np.float64), box)
        y.append((d_f[ii, jj] <= HB).astype(np.int64))
    names = (["d_NO", "d_CACA", "log_seqsep", "cos_angle_O", "cos_angle_N",
              "nO_around_N", "nN_around_O", "burial_donor", "burial_acceptor"] +
             [f"d_{a}{b}" for a in ("N", "CA", "C", "O") for b in ("N", "CA", "C", "O")
              if (a, b) not in (("N", "O"), ("CA", "CA"))] +
             ["d_HO", "cos_NHO", "donor_bonded", "acceptor_bonded",
              "donor_second_dist", "acceptor_second_dist",
              "donor_GLY", "acceptor_GLY", "donor_bbranched", "acceptor_bbranched",
              "donor_charged", "acceptor_charged", "bend_donor", "bend_acceptor"])
    X, y = np.concatenate(X), np.concatenate(y)
    np.savez_compressed(cache, X=X, y=y, names=np.array(names))
    return X, y, np.array(names)
