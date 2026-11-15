"""Features v3 = v2 (37) + 21 context features, all computed at time t:
side-chain competition (nearest side-chain acceptor O to the donor,
nearest side-chain donor N to the acceptor, counts within 4 A),
CB-CB distance, min heavy-atom distance between the two residues,
side-chain centroid distance, phi/psi of both residues (cos/sin),
H-bond network context (bonds to sequence neighbours of the pair,
local H-bond density around each residue), heavy-atom packing around
N and O, side-chain sizes. Candidate set and labels identical to v2.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
sys.path.insert(0, ".")
from features_real import load_replica, HB, REACH
from features_real2_fast import build_v2_fast
from minitopol import Workspace
from minitopol.registry import Registry

SC_O = {"ASP": {"OD1", "OD2"}, "GLU": {"OE1", "OE2"}, "ASN": {"OD1"},
        "GLN": {"OE1"}, "SER": {"OG"}, "THR": {"OG1"}, "TYR": {"OH"}}
SC_N = {"LYS": {"NZ"}, "ARG": {"NE", "NH1", "NH2"}, "ASN": {"ND2"},
        "GLN": {"NE2"}, "HIS": {"ND1", "NE2"}, "TRP": {"NE1"}}

def _mic(d, box):
    return d - box * np.round(d / box)

def _pd(a, b, box):
    d = _mic(a[:, None, :] - b[None, :, :], box)
    return np.sqrt((d * d).sum(axis=2))

def _dihedral(p0, p1, p2, p3, box):
    b0 = _mic(p1 - p0, box); b1 = _mic(p2 - p1, box); b2 = _mic(p3 - p2, box)
    n0 = np.cross(b0, b1); n1 = np.cross(b1, b2)
    b1n = b1 / np.maximum(1e-9, np.linalg.norm(b1, axis=1))[:, None]
    m = np.cross(n0, b1n)
    return np.arctan2((m * b2).sum(axis=1), (n0 * n1).sum(axis=1))

def build_v3_fast(tid, lag, stride=5, equil=20):
    cache = Path(f"samples3_real_{tid}_lag{lag}.npz") if stride == 5 else Path(f"samples3_real_{tid}_lag{lag}_s{stride}.npz")
    if cache.exists():
        z = np.load(cache); return z["X"], z["y"], z["names"]
    X2, y2, names2 = build_v2_fast(tid, lag, stride=stride, equil=equil)
    pos, idx, is_pro, box, n = load_replica(tid)
    box = float(box)
    reg = Registry(Workspace(Path("atlas-ws/storage")))
    top = reg.atoms(tid).to_pydict()
    res_idx = np.asarray(top["residue_index"]); res_names = top["residue_name"]; atom_names = top["name"]
    residues_sorted = sorted(set(res_idx.tolist()))
    keep_pos = {}
    by_res_atoms = {}
    for a in range(len(atom_names)):
        by_res_atoms.setdefault(int(res_idx[a]), []).append(a)
    keep = [r for r in residues_sorted if {"N", "CA", "C", "O"} <= {atom_names[a] for a in by_res_atoms[r]}]
    for k, r in enumerate(keep):
        keep_pos[r] = k
    atom_res_ord = np.array([keep_pos.get(int(r), -1) for r in res_idx])
    sc_atoms, cb_idx, sc_centroid_atoms = {}, {}, {}
    scO_idx, scO_res, scN_idx, scN_res = [], [], [], []
    sc_size = np.zeros(n)
    for k, r in enumerate(keep):
        atoms = by_res_atoms[r]
        nm = {atom_names[a]: a for a in atoms}
        rn = res_names[atoms[0]]
        sc = [a for a in atoms if atom_names[a] not in ("N", "CA", "C", "O", "OXT")]
        sc_atoms[r] = sc
        sc_size[k] = len(sc)
        cb_idx[k] = nm.get("CB", nm["CA"])
        for a in sc:
            if atom_names[a] in SC_O.get(rn, set()):
                scO_idx.append(a); scO_res.append(k)
            if atom_names[a] in SC_N.get(rn, set()):
                scN_idx.append(a); scN_res.append(k)
    scO_idx = np.array(scO_idx); scO_res = np.array(scO_res)
    scN_idx = np.array(scN_idx); scN_res = np.array(scN_res)
    cb_idx = np.array([cb_idx[k] for k in range(n)])
    frames = pos.shape[0]
    ar = np.arange(n)
    seq = np.abs(np.subtract.outer(ar, ar))
    cross = (seq >= 2) & (~is_pro[:, None])
    prev_i = np.maximum(0, ar - 1); next_i = np.minimum(n - 1, ar + 1)
    new_names = ["d_scO_to_donor", "n_scO_near_donor", "d_scN_to_acceptor", "n_scN_near_acceptor",
                 "d_CBCB", "d_min_heavy", "d_sc_centroid",
                 "cos_phi_i", "sin_phi_i", "cos_psi_i", "sin_psi_i",
                 "cos_phi_j", "sin_phi_j", "cos_psi_j", "sin_psi_j",
                 "hb_neighbour_count", "local_hb_i", "local_hb_j",
                 "pack_N", "pack_O", "sc_size_i", "sc_size_j"]
    Xnew, row = [], 0
    for t in range(equil, frames - lag, stride):
        P = pos[t]
        N, CA, C, O = P[idx["N"]], P[idx["CA"]], P[idx["C"]], P[idx["O"]]
        d_no = _pd(N, O, box)
        hb_any = (d_no <= HB) & cross
        cand = cross & (d_no <= REACH) & (d_no > HB)
        ii, jj = np.where(cand)
        m = len(ii)
        # side-chain competition
        if len(scO_idx):
            dso = _pd(N, P[scO_idx], box)
            dso[np.arange(n)[:, None] == scO_res[None, :]] = np.inf
            d_scO = np.minimum(dso.min(axis=1), 8.0); n_scO = (dso <= 4.0).sum(axis=1)
        else:
            d_scO = np.full(n, 8.0); n_scO = np.zeros(n)
        if len(scN_idx):
            dsn = _pd(O, P[scN_idx], box)
            dsn[np.arange(n)[:, None] == scN_res[None, :]] = np.inf
            d_scN = np.minimum(dsn.min(axis=1), 8.0); n_scN = (dsn <= 4.0).sum(axis=1)
        else:
            d_scN = np.full(n, 8.0); n_scN = np.zeros(n)
        d_cbcb = _pd(P[cb_idx], P[cb_idx], box)
        # full-atom distances: packing + min heavy between residues
        Dall = _pd(P, P, box)
        packN = ((Dall[idx["N"]] <= 6.0) & (atom_res_ord[None, :] != ar[:, None])).sum(axis=1)
        packO = ((Dall[idx["O"]] <= 6.0) & (atom_res_ord[None, :] != ar[:, None])).sum(axis=1)
        pair_id = atom_res_ord[:, None] * n + atom_res_ord[None, :]
        minheavy = np.full(n * n, np.inf)
        np.minimum.at(minheavy, pair_id.ravel(), Dall.ravel())
        minheavy = minheavy.reshape(n, n)
        # side-chain centroids (fallback: CA)
        cent = CA.copy()
        for k, r in enumerate(keep):
            if sc_atoms[r]:
                cent[k] = P[sc_atoms[r]].mean(axis=0)
        d_cent = _pd(cent, cent, box)
        # dihedrals
        phi = np.zeros(n); psi = np.zeros(n)
        phi[1:] = _dihedral(C[:-1], N[1:], CA[1:], C[1:], box)
        psi[:-1] = _dihedral(N[:-1], CA[:-1], C[:-1], N[1:], box)
        # HB network context
        hbp = np.pad(hb_any, 1)
        neigh = (hbp[1:-1, :-2] + hbp[1:-1, 2:] + hbp[:-2, 1:-1] + hbp[2:, 1:-1])
        neigh = neigh[ii, jj] if m else np.zeros(0)
        hb_row = hb_any.sum(axis=1); hb_col = hb_any.sum(axis=0)
        loc = np.convolve(np.pad(hb_row + hb_col, 2), np.ones(5), mode="valid")
        cols = [d_scO[ii], n_scO[ii].astype(np.float64), d_scN[jj], n_scN[jj].astype(np.float64),
                d_cbcb[ii, jj], minheavy[ii, jj], d_cent[ii, jj],
                np.cos(phi[ii]), np.sin(phi[ii]), np.cos(psi[ii]), np.sin(psi[ii]),
                np.cos(phi[jj]), np.sin(phi[jj]), np.cos(psi[jj]), np.sin(psi[jj]),
                neigh.astype(np.float64), loc[ii], loc[jj],
                packN[ii].astype(np.float64), packO[jj].astype(np.float64),
                sc_size[ii], sc_size[jj]]
        Xnew.append(np.stack(cols, axis=1))
        row += m
    Xnew = np.concatenate(Xnew)
    assert Xnew.shape[0] == X2.shape[0], (Xnew.shape, X2.shape)
    X = np.concatenate([X2, Xnew], axis=1)
    names = np.array(list(names2) + new_names)
    np.savez_compressed(cache, X=X, y=y2, names=names)
    return X, y2, names

if __name__ == "__main__":
    X, y, names = build_v3_fast("atlas-2qt4_A-analysis-R1", 10)
    X2, y2, _ = build_v2_fast("atlas-2qt4_A-analysis-R1", 10)
    print("v3:", X.shape, "labels equal to v2:", bool((y == y2).all()), "features:", len(names))
