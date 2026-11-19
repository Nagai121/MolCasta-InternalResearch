"""Rich static features for HB candidates (battery Stage 1).

Same candidates, origins and base-14 features as win_build.py
(verified by exact equality against the win cache), plus ~104
static features in named blocks:
  g_    geometry: donor-side x acceptor-side atom distance block,
        min heavy-atom distance, CB-CB, residue centroid distance
  c_    competitors: nearest-other partner distances and counts
  dih_  phi/psi cos/sin of both residues
  env_  local H-bond environment counts
  pack_ atom-level packing around donor/acceptor atoms
  type_ residue-type one-hots (40) and class features
Cache: rich_hb_{tid}.npz aligned row-by-row with win_hb_{tid}.npz.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
sys.path.insert(0, ".")
from features_real import load_replica
from phenomena import (_pd, _mic, _res_maps, _anchor, DONOR_N, DONOR_O,
                       ACCEPTOR_O, HB_DIST, HB_REACH, LAGS)

AA = ["ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
      "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"]
AAI = {a: i for i, a in enumerate(AA)}
HYDRO = {"ALA", "VAL", "ILE", "LEU", "MET", "PHE", "TRP", "TYR"}
POS = {"LYS", "ARG", "HIS"}
NEG = {"ASP", "GLU"}
AROM = {"PHE", "TRP", "TYR", "HIS"}

RICH_NAMES = (
    [f"g_d{i}a{j}" for i in range(5) for j in range(5)]
    + ["g_minheavy", "g_cbcb", "g_centroid"]
    + ["c_d_near_other", "c_d_cnt6", "c_a_near_other", "c_a_cnt6",
       "c_d_near_res", "c_a_near_res"]
    + ["dih_phi_i", "dih_psi_i", "dih_phi_j", "dih_psi_j",
       "dih_phi_i_s", "dih_psi_i_s", "dih_phi_j_s", "dih_psi_j_s"]
    + ["env_hb_i", "env_hb_j", "env_hb_box", "env_hb_near_i"]
    + ["pack_d6", "pack_a6", "pack_d4", "pack_a4"]
    + [f"type_di_{a}" for a in AA] + [f"type_aj_{a}" for a in AA]
    + ["type_di_hydro", "type_di_pos", "type_di_neg", "type_di_arom",
       "type_aj_hydro", "type_aj_pos", "type_aj_neg", "type_aj_arom",
       "type_scsize_i", "type_scsize_j", "type_aj_pro", "type_di_gly",
       "type_aj_gly", "type_saltcap"])


def _dihedral(p0, p1, p2, p3, box):
    b0 = _mic(p1 - p0, box); b1 = _mic(p2 - p1, box); b2 = _mic(p3 - p2, box)
    b1n = b1 / np.maximum(1e-9, np.linalg.norm(b1, axis=1, keepdims=True))
    v = b0 - (b0 * b1n).sum(axis=1, keepdims=True) * b1n
    w = b2 - (b2 * b1n).sum(axis=1, keepdims=True) * b1n
    x = (v * w).sum(axis=1)
    y = (np.cross(b1n, v) * w).sum(axis=1)
    return np.arctan2(y, x)


def build_rich(tid):
    cache = Path(f"rich_hb_{tid}.npz")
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
    res_atoms = [np.array(by_res[keep[k]]) for k in range(n)]
    res_ord = np.zeros(pos.shape[1], dtype=int)
    for k in range(n):
        res_ord[res_atoms[k]] = k
    cb = np.array([maps[k].get("CB", maps[k]["CA"]) for k in range(n)])
    sc_size = np.array([len(res_atoms[k]) for k in range(n)], dtype=np.float64)
    aa_idx = np.array([AAI.get(rnames[k], -1) for k in range(n)])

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

    Xs, Rs, PDs, PAs, Os = [], [], [], [], []
    for t in origins:
        P = pos[t]
        dca = _pd(P[CAi], P[CAi], box)
        burial = ((dca <= 8.0) & (seq >= 1)).sum(axis=1)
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
        Xs.append(np.stack(cols, axis=1).astype(np.float32))
        PDs.append(d_at[ii]); PAs.append(a_at[jj])
        Os.append(np.full(len(ii), t))

        # ---- rich blocks ----
        d_atoms = [d_at[ii], d_anc[ii], CAi[rd],
                   np.array([maps[k]["N"] for k in rd]), np.array([maps[k]["C"] for k in rd])]
        a_atoms = [a_at[jj], a_anc[jj], CAi[ra],
                   np.array([maps[k]["C"] for k in ra]), np.array([maps[k]["O"] for k in ra])]
        g = [np.linalg.norm(_mic(P[d_atoms[a]] - P[a_atoms[b]], box), axis=1)
             for a in range(5) for b in range(5)]
        Dall = _pd(P, P, box)
        pair_id = res_ord[:, None] * n + res_ord[None, :]
        minheavy = np.full(n * n, np.inf)
        np.minimum.at(minheavy, pair_id.ravel(), Dall.ravel())
        minheavy = minheavy.reshape(n, n)
        cents = np.stack([P[res_atoms[k]].mean(axis=0) for k in range(n)])
        g += [minheavy[rd, ra],
              np.linalg.norm(_mic(P[cb[rd]] - P[cb[ra]], box), axis=1),
              np.linalg.norm(_mic(cents[rd] - cents[ra], box), axis=1)]
        # competitors from the full D matrix
        Dmod = D.copy()
        Dmod[ii, jj] = np.inf
        def fin(x):
            return np.where(np.isinf(x), 12.0, x)
        c = [fin(Dmod.min(axis=1)[ii]), (D <= 6.0).sum(axis=1)[ii].astype(np.float64),
             fin(Dmod.min(axis=0)[jj]), (D <= 6.0).sum(axis=0)[jj].astype(np.float64)]
        Dres = np.full(n * n, np.inf)
        np.minimum.at(Dres, (d_res[:, None] * n + a_res[None, :]).ravel(), D.ravel())
        Dres = Dres.reshape(n, n)
        Dres[rd, ra] = np.inf
        c += [fin(Dres.min(axis=1)[rd]), fin(Dres.min(axis=0)[ra])]
        # dihedrals per residue
        def dih_for(kind):
            out = np.zeros(n)
            for k in range(n):
                try:
                    if kind == "phi" and k > 0:
                        out[k] = _dihedral(P[maps[k - 1]["C"]][None], P[maps[k]["N"]][None],
                                           P[maps[k]["CA"]][None], P[maps[k]["C"]][None], box)[0]
                    elif kind == "psi" and k < n - 1:
                        out[k] = _dihedral(P[maps[k]["N"]][None], P[maps[k]["CA"]][None],
                                           P[maps[k]["C"]][None], P[maps[k + 1]["N"]][None], box)[0]
                except Exception:
                    out[k] = 0.0
            return out
        phi, psi = dih_for("phi"), dih_for("psi")
        dih = [np.cos(phi[rd]), np.cos(psi[rd]), np.cos(phi[ra]), np.cos(psi[ra]),
               np.sin(phi[rd]), np.sin(psi[rd]), np.sin(phi[ra]), np.sin(psi[ra])]
        # local HB environment (residue-level bonded matrix)
        Rb = np.zeros((n, n), dtype=np.float64)
        bi, bj = np.where(bonded)
        np.maximum.at(Rb, (d_res[bi], a_res[bj]), 1.0)
        hb_per_res = Rb.sum(axis=1) + Rb.sum(axis=0)
        cs = np.zeros((n + 1, n + 1))
        cs[1:, 1:] = Rb.cumsum(axis=0).cumsum(axis=1)
        def boxsum(i, j, r=2):
            i0, i1 = max(0, i - r), min(n, i + r + 1)
            j0, j1 = max(0, j - r), min(n, j + r + 1)
            return (cs[i1, j1] - cs[i0, j1] - cs[i1, j0] + cs[i0, j0])
        env = [hb_per_res[rd], hb_per_res[ra],
               np.array([boxsum(a, b) for a, b in zip(rd, ra)]),
               np.array([boxsum(a, a) for a in rd])]
        pack = [(Dall <= 6.0).sum(axis=1)[d_at[ii]].astype(np.float64) - 1,
                (Dall <= 6.0).sum(axis=1)[a_at[jj]].astype(np.float64) - 1,
                (Dall <= 4.0).sum(axis=1)[d_at[ii]].astype(np.float64) - 1,
                (Dall <= 4.0).sum(axis=1)[a_at[jj]].astype(np.float64) - 1]
        oh_i = np.zeros((len(ii), 20)); oh_j = np.zeros((len(ii), 20))
        vi = aa_idx[rd] >= 0; vj = aa_idx[ra] >= 0
        oh_i[np.where(vi)[0], aa_idx[rd][vi]] = 1.0
        oh_j[np.where(vj)[0], aa_idx[ra][vj]] = 1.0
        def cls(k, s):
            return np.array([1.0 if rnames[x] in s else 0.0 for x in k])
        typ = [oh_i, oh_j,
               cls(rd, HYDRO)[:, None], cls(rd, POS)[:, None], cls(rd, NEG)[:, None],
               cls(rd, AROM)[:, None], cls(ra, HYDRO)[:, None], cls(ra, POS)[:, None],
               cls(ra, NEG)[:, None], cls(ra, AROM)[:, None],
               sc_size[rd][:, None], sc_size[ra][:, None],
               (np.array([rnames[x] for x in ra]) == "PRO").astype(np.float64)[:, None],
               (np.array([rnames[x] for x in rd]) == "GLY").astype(np.float64)[:, None],
               (np.array([rnames[x] for x in ra]) == "GLY").astype(np.float64)[:, None],
               ((cls(rd, POS) * cls(ra, NEG)) + (cls(rd, NEG) * cls(ra, POS)))[:, None]]
        blocks = ([np.asarray(x, dtype=np.float64)[:, None] if np.ndim(x) == 1 else x
                   for x in g + c + dih + env + pack] + typ)
        Rs.append(np.concatenate(blocks, axis=1).astype(np.float32))
    X = np.concatenate(Xs); R = np.concatenate(Rs)
    PD = np.concatenate(PDs); PA = np.concatenate(PAs); O = np.concatenate(Os)
    zw = np.load(f"win_hb_{tid}.npz")
    # phenomena.py iterates donor-name SETS, so candidate row order
    # differs between processes (hash randomisation). Join on pair
    # identity (origin, d_atom, a_atom) into the win cache's order.
    mine = {(int(o), int(d), int(a)): i for i, (o, d, a) in enumerate(zip(O, PD, PA))}
    perm = np.array([mine[(int(o), int(d), int(a))]
                     for o, d, a in zip(zw["origin"], zw["d_atom"], zw["a_atom"])])
    assert len(perm) == len(X) and np.array_equal(X[perm], zw["X"]), f"base mismatch {tid}"
    np.savez_compressed(cache, R=R[perm], names_R=np.array(RICH_NAMES))
    return cache


if __name__ == "__main__":
    for tid in sys.argv[1:]:
        build_rich(tid)
        print(tid, "done", flush=True)
