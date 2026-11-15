"""Feature set v2 for real ATLAS H-bond formation samples.

Adds to v1: full 4x4 backbone distance matrix between the two residues,
virtual-hydrogen geometry (H placed on donor N in the peptide plane from
C(i-1), N(i), CA(i); features d(H...O) and cos of N-H...O angle),
satisfaction state (donor/acceptor already H-bonded at t, second-nearest
competitor distances), residue-type indicators, local chain bend.
Labels and candidate filter unchanged from v1.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
sys.path.insert(0, ".")
from features_real import load_replica, mic, pair_dist, HB, REACH

V2_NAMES = None  # built in build_v2

def build_v2(tid, lag, stride=5, equil=20):
    cache = Path(f"samples2_real_{tid}_lag{lag}.npz")
    if cache.exists():
        z = np.load(cache); return z["X"], z["y"], z["names"]
    pos, idx, is_pro, box, n = load_replica(tid)
    # residue names per kept residue
    from minitopol import Workspace
    from minitopol.registry import Registry
    reg = Registry(Workspace(Path("atlas-ws/storage")))
    top = reg.atoms(tid).to_pydict()
    res_idx = np.asarray(top["residue_index"]); res_names = top["residue_name"]
    first_atom = {}
    for a, r in enumerate(res_idx):
        first_atom.setdefault(int(r), a)
    kept_res = sorted({int(r) for r in res_idx})
    # align with load_replica's kept order: it used sorted(set(residue_index)) filtered by backbone presence
    names_arr = np.array([res_names[first_atom[r]] for r in kept_res])
    # NOTE: load_replica keeps residues with all 4 backbone atoms, in sorted order;
    # rebuild the same order here by checking atom names per residue.
    atom_names = top["name"]
    keep = []
    for r in kept_res:
        sel = [a for a in range(len(atom_names)) if res_idx[a] == r]
        have = {atom_names[a] for a in sel}
        if {"N", "CA", "C", "O"} <= have:
            keep.append(r)
    names_arr = np.array([res_names[first_atom[r]] for r in keep])
    assert len(names_arr) == n, (len(names_arr), n)
    frames = pos.shape[0]
    seq = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    cross = (seq >= 2) & (~is_pro[:, None])
    gly = (names_arr == "GLY").astype(np.float64)
    bbranched = np.isin(names_arr, ["VAL", "ILE", "THR"]).astype(np.float64)
    charged = np.isin(names_arr, ["ASP", "GLU", "LYS", "ARG"]).astype(np.float64)
    X, y = [], []
    for t in range(equil, frames - lag, stride):
        A = {k: pos[t, idx[k]] for k in ("N", "CA", "C", "O")}
        D = {(a, b): pair_dist(A[a], A[b], box) for a in ("N", "CA", "C", "O") for b in ("N", "CA", "C", "O")}
        d_no = D[("N", "O")]
        hb_t = d_no <= HB
        near_no = (d_no <= 4.0) & cross
        nO_around_N = near_no.sum(axis=1); nN_around_O = near_no.sum(axis=0)
        burial = ((D[("CA", "CA")] <= 8.0) & (seq >= 1)).sum(axis=1)
        # virtual H on donor N (needs C of previous residue; donor index i uses C[i-1])
        N, CA, C, O = A["N"], A["CA"], A["C"], A["O"]
        u1 = C[np.maximum(0, np.arange(n) - 1)] - N
        u1 = mic(u1, box); u1 /= np.maximum(1e-9, np.linalg.norm(u1, axis=1))[:, None]
        u2 = CA - N; u2 = mic(u2, box); u2 /= np.maximum(1e-9, np.linalg.norm(u2, axis=1))[:, None]
        h_dir = -(u1 + u2); h_dir /= np.maximum(1e-9, np.linalg.norm(h_dir, axis=1))[:, None]
        H = N + 1.02 * h_dir
        d_ho = np.linalg.norm(mic(H[:, None, :] - O[None, :, :], box), axis=2)
        v_hn = mic(N[:, None, :] - H[:, None, :], box)
        v_ho = mic(O[None, :, :] - H[:, None, :], box)
        cos_nho = (v_hn * v_ho).sum(axis=2) / np.maximum(1e-9, np.linalg.norm(v_hn, axis=2) * np.linalg.norm(v_ho, axis=2))
        v_co = mic(O - C, box)
        v_on = mic(N[:, None, :] - O[None, :, :], box)
        cos_o = (v_co[None, :, :] * v_on).sum(axis=2) / np.maximum(
            1e-9, np.linalg.norm(v_co, axis=1)[None, :] * np.linalg.norm(v_on, axis=2))
        v_can = mic(N - CA, box)
        v_no_vec = mic(O[None, :, :] - N[:, None, :], box)
        cos_n = (v_can[:, None, :] * v_no_vec).sum(axis=2) / np.maximum(
            1e-9, np.linalg.norm(v_can, axis=1)[:, None] * np.linalg.norm(v_no_vec, axis=2))
        # satisfaction: donor/acceptor already bonded (to anyone), 2nd nearest competitor
        hb_any = hb_t & cross
        donor_bonded = hb_any.any(axis=1).astype(np.float64)
        acceptor_bonded = hb_any.any(axis=0).astype(np.float64)
        dsort = np.sort(np.where(cross, d_no, np.inf), axis=1)
        donor_second = dsort[:, 1] if n > 1 else np.full(n, np.inf)
        dsort_a = np.sort(np.where(cross, d_no, np.inf), axis=0)
        acceptor_second = dsort_a[1, :] if n > 1 else np.full(n, np.inf)
        # local bend: CA(i-1)-CA(i+1) distance
        ca = A["CA"]
        bend = np.linalg.norm(mic(ca[np.minimum(n - 1, np.arange(n) + 1)] - ca[np.maximum(0, np.arange(n) - 1)], box), axis=1)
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
        d_f = pair_dist(pos[t + lag, idx["N"]], pos[t + lag, idx["O"]], box)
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
