"""Salt-bridge diagnostic: electrostatics + proper SASA features.

Recomputes the phenomena.py salt candidates and base-12 features
exactly (asserted equal to the phen cache), and adds 9 features:
  coul_bare   sum q_i q_j / r            (formal charges)
  coul_eps    sum q_i q_j / (4 r^2)      (distance-dependent eps)
  coul_debye  sum q_i q_j exp(-r/10) / r
  env_coul_p  coul_eps of the positive residue with ALL negative
              residues (its electrostatic environment)
  env_coul_n  same for the negative residue
  sasa_sc_p / sasa_sc_n    Shrake-Rupley SASA of the side chains
  sasa_q_p / sasa_q_n      SASA of the charged atoms only
SASA is computed from the protein coordinates directly
(probe 1.4 A, 96-point sphere), not from MiniTopol's SASA.
Cache: salt2_hb_{tid}.npz with E aligned to phen_salt rows.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
sys.path.insert(0, ".")
from features_real import load_replica
from phenomena import _pd, _mic, _res_maps, _topo, SALT_DIST, SALT_REACH

BACKBONE = {"N", "CA", "C", "O", "OXT"}
RADIUS = {"C": 1.7, "N": 1.55, "O": 1.4, "S": 1.8, "H": 1.1}
PROBE = 1.4
NPTS = 96


def _sphere(n):
    i = np.arange(n)
    phi = np.arccos(1 - 2 * (i + 0.5) / n)
    theta = np.pi * (1 + 5 ** 0.5) * (i + 0.5)
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi),
                     np.cos(phi)], axis=1)


SPHERE = _sphere(NPTS)


def _charges(rn, maps_k):
    if rn == "LYS":
        return [(maps_k["NZ"], 1.0)] if "NZ" in maps_k else []
    if rn == "ARG":
        return [(maps_k[a], 1.0 / 3) for a in ("NE", "NH1", "NH2") if a in maps_k]
    if rn == "ASP":
        return [(maps_k[a], -0.5) for a in ("OD1", "OD2") if a in maps_k]
    if rn == "GLU":
        return [(maps_k[a], -0.5) for a in ("OE1", "OE2") if a in maps_k]
    return []


def build(tid):
    cache = Path(f"salt2_{tid}.npz")
    if cache.exists():
        return cache
    pos, idx, is_pro, box, n = load_replica(tid)
    box = float(box)
    maps, rnames, by_res, keep = _res_maps(tid)
    _, _, _, atom_names = _topo(tid)
    frames = pos.shape[0]
    ar = np.arange(n)
    seq = np.abs(np.subtract.outer(ar, ar))
    CAi = idx["CA"]
    origins = list(range(20, frames - 1, 5))
    radii = np.array([RADIUS.get(atom_names[a][0], 1.7) for a in range(pos.shape[1])])

    pos_res, neg_res = [], []
    for k in range(n):
        if rnames[k] == "LYS" and "NZ" in maps[k]:
            pos_res.append((k, [maps[k]["NZ"]]))
        elif rnames[k] == "ARG":
            pos_res.append((k, [maps[k][a] for a in ("NE", "NH1", "NH2") if a in maps[k]]))
        if rnames[k] == "ASP":
            neg_res.append((k, [maps[k][a] for a in ("OD1", "OD2") if a in maps[k]]))
        elif rnames[k] == "GLU":
            neg_res.append((k, [maps[k][a] for a in ("OE1", "OE2") if a in maps[k]]))
    pi = np.array([p[0] for p in pos_res]); ni = np.array([q[0] for q in neg_res])
    # charged atoms per charged residue (global idx, charge)
    pos_ch = [_charges(rnames[k], maps[k]) for k in pi]
    neg_ch = [_charges(rnames[k], maps[k]) for k in ni]
    # side-chain atoms per residue (global indices into kept-residue atoms)
    res_atoms = [np.array(by_res[keep[k]]) for k in range(n)]
    sc_atoms = [np.array([a for a in res_atoms[k] if atom_names[a] not in BACKBONE])
                for k in range(n)]

    Xs, Es = [], []
    for t in origins:
        P = pos[t]
        dca = _pd(P[CAi], P[CAi], box)
        burial = ((dca <= 8.0) & (seq >= 1)).sum(axis=1)
        np_, nn_ = len(pos_res), len(neg_res)
        dmin = np.full((np_, nn_), np.inf); cent = np.zeros((np_, nn_))
        for a in range(np_):
            ca_ = P[pos_res[a][1]]
            for b in range(nn_):
                cb_ = P[neg_res[b][1]]
                dm = _pd(ca_, cb_, box)
                dmin[a, b] = dm.min()
                cent[a, b] = np.linalg.norm(_mic(ca_.mean(axis=0) - cb_.mean(axis=0), box))
        cand = (dmin <= SALT_REACH) & (seq[np.ix_(pi, ni)] >= 2)
        ii, jj = np.where(cand)
        if len(ii) == 0:
            continue
        rp, rn_ = pi[ii], ni[jj]
        opp_p = ((dmin <= 8.0)).sum(axis=1); opp_n = ((dmin <= 8.0)).sum(axis=0)
        same_p = ((dca <= 10.0) & (seq >= 1))[np.ix_(pi, pi)].sum(axis=1)
        same_n = ((dca <= 10.0) & (seq >= 1))[np.ix_(ni, ni)].sum(axis=1)
        cols = [dmin[ii, jj], dca[rp, rn_], cent[ii, jj], np.log(seq[rp, rn_].astype(np.float64)),
                burial[rp].astype(np.float64), burial[rn_].astype(np.float64),
                opp_p[ii].astype(np.float64), opp_n[jj].astype(np.float64),
                same_p[ii].astype(np.float64), same_n[jj].astype(np.float64),
                np.array([1.0 if rnames[r] == "ARG" else 0.0 for r in rp]),
                np.array([1.0 if rnames[r] == "GLU" else 0.0 for r in rn_])]
        Xs.append(np.stack(cols, axis=1).astype(np.float32))

        # ---- electrostatics: full pos x neg charged-atom matrix ----
        pa = np.array([a for ch in pos_ch for a, _ in ch])
        pq = np.array([q for ch in pos_ch for _, q in ch])
        p_owner = np.array([i for i, ch in enumerate(pos_ch) for _ in ch])
        na = np.array([a for ch in neg_ch for a, _ in ch])
        nq = np.array([q for ch in neg_ch for _, q in ch])
        n_owner = np.array([j for j, ch in enumerate(neg_ch) for _ in ch])
        R = _pd(P[pa], P[na], box)
        qq = pq[:, None] * nq[None, :]
        eps_mat = np.zeros((np_, nn_))
        np.add.at(eps_mat, (np.repeat(p_owner, len(na)), np.tile(n_owner, len(pa))),
                  (qq / (4.0 * R ** 2)).ravel())
        pair_bare = np.zeros(len(ii)); pair_eps = np.zeros(len(ii)); pair_deb = np.zeros(len(ii))
        for s in range(len(ii)):
            sel_p = p_owner == ii[s]; sel_n = n_owner == jj[s]
            sub = R[np.ix_(sel_p, sel_n)]
            qsub = qq[np.ix_(sel_p, sel_n)]
            pair_bare[s] = (qsub / sub).sum()
            pair_eps[s] = (qsub / (4.0 * sub ** 2)).sum()
            pair_deb[s] = (qsub * np.exp(-sub / 10.0) / sub).sum()
        env_p = eps_mat.sum(axis=1)[ii]
        env_n = eps_mat.sum(axis=0)[jj]

        # ---- SASA for side chains of candidate residues ----
        Dall = _pd(P, P, box)
        want_res = sorted(set(rp.tolist()) | set(rn_.tolist()))
        atom_sasa = {}
        for k in want_res:
            for a in sc_atoms[k]:
                ri = radii[a] + PROBE
                nbr = np.where(Dall[a] < radii[a] + radii + 2 * PROBE)[0]
                nbr = nbr[nbr != a]
                pts = P[a] + SPHERE * ri
                if len(nbr) == 0:
                    atom_sasa[a] = 4 * np.pi * ri ** 2
                    continue
                d = _mic(pts[:, None, :] - P[nbr][None, :, :], box)
                dist = np.linalg.norm(d, axis=2)
                occl = (dist < (radii[nbr] + PROBE)[None, :]).any(axis=1)
                atom_sasa[a] = 4 * np.pi * ri ** 2 * (1 - occl.mean())
        def sasa_sum(res_list, atoms_of):
            return np.array([sum(atom_sasa.get(a, 0.0) for a in atoms_of(k)) for k in res_list])
        sasa_sc_p = sasa_sum(rp, lambda k: sc_atoms[k])
        sasa_sc_n = sasa_sum(rn_, lambda k: sc_atoms[k])
        qmap_p = {pi[i]: [a for a, _ in pos_ch[i]] for i in range(np_)}
        qmap_n = {ni[j]: [a for a, _ in neg_ch[j]] for j in range(nn_)}
        sasa_q_p = np.array([sum(atom_sasa.get(a, 0.0) for a in qmap_p[k]) for k in rp])
        sasa_q_n = np.array([sum(atom_sasa.get(a, 0.0) for a in qmap_n[k]) for k in rn_])
        Es.append(np.stack([pair_bare, pair_eps, pair_deb, env_p, env_n,
                            sasa_sc_p, sasa_sc_n, sasa_q_p, sasa_q_n], axis=1).astype(np.float32))
    X = np.concatenate(Xs); E = np.concatenate(Es)
    zp = np.load(f"phen_salt_{tid}.npz")
    assert X.shape == zp["X"].shape and np.allclose(X, zp["X"], atol=1e-4), f"base mismatch {tid}"
    np.savez_compressed(cache, E=E,
                        names_E=np.array(["coul_bare", "coul_eps", "coul_debye",
                                          "env_coul_p", "env_coul_n", "sasa_sc_p",
                                          "sasa_sc_n", "sasa_q_p", "sasa_q_n"]))
    return cache


if __name__ == "__main__":
    for tid in sys.argv[1:]:
        build(tid)
        print(tid, "done", flush=True)
