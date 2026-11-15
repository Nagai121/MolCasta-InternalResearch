"""Phenomenon sample builders for the ROD expansion study.

One pass per replica and phenomenon produces, for every origin t
(stride 5, after 20 equilibration frames) and every ROD candidate
pair: features at t, the state at t, and the state at t+lag for the
whole lag grid (with a validity mask). Criteria and design choices
are recorded in DESIGN.md of the MolCasta-InternalResearch repo.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
sys.path.insert(0, ".")
from features_real import load_replica
from minitopol import Workspace
from minitopol.registry import Registry

LAGS = np.array([1, 2, 5, 10, 20, 50, 100, 200, 500, 900])
HB_DIST, HB_REACH = 3.5, 6.0
SALT_DIST, SALT_REACH = 4.0, 10.0
CONTACT_DIST, CONTACT_REACH_CA = 4.5, 12.0

DONOR_N = {"LYS": {"NZ"}, "ARG": {"NE", "NH1", "NH2"}, "ASN": {"ND2"},
           "GLN": {"NE2"}, "HIS": {"ND1", "NE2"}, "TRP": {"NE1"}}
DONOR_O = {"SER": {"OG"}, "THR": {"OG1"}, "TYR": {"OH"}}
ACCEPTOR_O = {"ASP": {"OD1", "OD2"}, "GLU": {"OE1", "OE2"}, "ASN": {"OD1"},
              "GLN": {"OE1"}, "SER": {"OG"}, "THR": {"OG1"}, "TYR": {"OH"}}
ANCHOR = {("LYS", "NZ"): "CE", ("ARG", "NE"): "CZ", ("ARG", "NH1"): "CZ", ("ARG", "NH2"): "CZ",
          ("ASN", "ND2"): "CG", ("GLN", "NE2"): "CD", ("HIS", "ND1"): "CG", ("HIS", "NE2"): "CE1",
          ("TRP", "NE1"): "CE2", ("SER", "OG"): "CB", ("THR", "OG1"): "CB", ("TYR", "OH"): "CZ",
          ("ASP", "OD1"): "CG", ("ASP", "OD2"): "CG", ("GLU", "OE1"): "CD", ("GLU", "OE2"): "CD",
          ("ASN", "OD1"): "CG", ("GLN", "OE1"): "CD"}
HYDROPHOBIC = {"ALA", "VAL", "ILE", "LEU", "MET", "PHE", "TRP", "PRO"}

def _mic(d, box):
    return d - box * np.round(d / box)

def _pd(a, b, box):
    d = _mic(a[:, None, :] - b[None, :, :], box)
    return np.sqrt((d * d).sum(axis=2))

def _topo(tid):
    reg = Registry(Workspace(Path("atlas-ws/storage")))
    top = reg.atoms(tid).to_pydict()
    res_idx = np.asarray(top["residue_index"]); res_names = top["residue_name"]; atom_names = top["name"]
    by_res = {}
    for a in range(len(atom_names)):
        by_res.setdefault(int(res_idx[a]), []).append(a)
    keep = [r for r in sorted(by_res) if {"N", "CA", "C", "O"} <= {atom_names[a] for a in by_res[r]}]
    return by_res, keep, res_names, atom_names

def _res_maps(tid):
    """Per kept residue (ordinal k): atom name -> global atom index."""
    by_res, keep, res_names, atom_names = _topo(tid)
    maps, rnames = [], []
    for r in keep:
        maps.append({atom_names[a]: a for a in by_res[r]})
        rnames.append(res_names[by_res[r][0]])
    return maps, rnames, by_res, keep

def _anchor(maps_k, rn, atom_name, fallback_names=("CA",)):
    want = ANCHOR.get((rn, atom_name))
    if want and want in maps_k:
        return maps_k[want]
    for f in fallback_names:
        if f in maps_k:
            return maps_k[f]
    return maps_k["CA"]


def _contact_pair_atoms(ii, jj, res_atoms):
    """Static atom-pair index arrays for candidate residue pairs."""
    ai, aj, pid = [], [], []
    for a in range(len(ii)):
        A = res_atoms[ii[a]]; B = res_atoms[jj[a]]
        ai.append(np.repeat(A, len(B))); aj.append(np.tile(B, len(A)))
        pid.append(np.full(len(A) * len(B), a))
    return np.concatenate(ai), np.concatenate(aj), np.concatenate(pid)

def build_phen(tid, phen, stride=5, equil=20):
    cache = Path(f"phen_{phen}_{tid}.npz")
    if cache.exists():
        z = np.load(cache)
        return z["X"], z["state"], z["Y"], z["valid"], z["names"]
    pos, idx, is_pro, box, n = load_replica(tid)
    box = float(box)
    maps, rnames, by_res, keep = _res_maps(tid)
    frames = pos.shape[0]
    ar = np.arange(n)
    seq = np.abs(np.subtract.outer(ar, ar))
    CAi = idx["CA"]
    origins = list(range(equil, frames - 1, stride))

    if phen == "hb":
        donors, acceptors = [], []  # (atom, res, kind, anchor_atom); kind D: 0 bbN, 1 sideN, 2 sideO; A: 0 bbO, 1 sideO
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
        names = ["d_DA", "d_CACA", "log_seqsep", "donor_bbN", "donor_sideO", "acceptor_bbO",
                 "cos_at_A", "cos_at_D", "n_acc_near_D", "n_don_near_A",
                 "donor_bonded_any", "acceptor_bonded_any", "burial_donor", "burial_acceptor"]
    elif phen == "salt":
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
        names = ["d_min_charged", "d_CACA", "d_centroid", "log_seqsep",
                 "burial_pos", "burial_neg", "n_opp_near_pos", "n_opp_near_neg",
                 "n_same_near_pos", "n_same_near_neg", "pos_is_ARG", "neg_is_GLU"]
    elif phen == "contact":
        cb = np.array([maps[k].get("CB", maps[k]["CA"]) for k in range(n)])
        hydro = np.array([1.0 if rnames[k] in HYDROPHOBIC else 0.0 for k in range(n)])
        res_atoms = [np.array(by_res[keep[k]]) for k in range(n)]
        names = ["d_CACA", "d_min_heavy", "d_CBCB", "log_seqsep", "burial_i", "burial_j",
                 "hydrophobic_i", "hydrophobic_j", "coordination_i", "coordination_j"]
    else:
        raise ValueError(phen)

    Xs, Ss, Ys, Vs = [], [], [], []
    for t in origins:
        P = pos[t]
        dca = _pd(P[CAi], P[CAi], box)
        burial = ((dca <= 8.0) & (seq >= 1)).sum(axis=1)
        valid = np.array([t + lag <= frames - 1 for lag in LAGS])
        if phen == "hb":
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
            pair_atoms = (d_at[ii], a_at[jj])
        elif phen == "salt":
            np_, nn_ = len(pos_res), len(neg_res)
            dmin = np.full((np_, nn_), np.inf); cent = np.zeros((np_, nn_))
            Pall = P
            for a in range(np_):
                ca_ = Pall[pos_res[a][1]]
                for b in range(nn_):
                    cb_ = Pall[neg_res[b][1]]
                    dm = _pd(ca_, cb_, box)
                    dmin[a, b] = dm.min()
                    cent[a, b] = np.linalg.norm(_mic(ca_.mean(axis=0) - cb_.mean(axis=0), box))
            pi = np.array([p[0] for p in pos_res]); ni = np.array([q[0] for q in neg_res])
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
            state_t = dmin[ii, jj] <= SALT_DIST
            pair_atoms = None
            pair_res = (rp, rn_)
        else:  # contact
            Dall = _pd(P, P, box)
            res_ord = np.zeros(P.shape[0], dtype=int)
            for k in range(n):
                res_ord[res_atoms[k]] = k
            pair_id = res_ord[:, None] * n + res_ord[None, :]
            minheavy = np.full(n * n, np.inf)
            np.minimum.at(minheavy, pair_id.ravel(), Dall.ravel())
            minheavy = minheavy.reshape(n, n)
            state_m = (minheavy <= CONTACT_DIST) & (seq >= 2)
            cand = (dca <= CONTACT_REACH_CA) & (seq >= 2)
            ii, jj = np.where(cand & (ar[:, None] < ar[None, :]))
            if len(ii) == 0:
                continue
            coord = state_m.sum(axis=1)
            cols = [dca[ii, jj], minheavy[ii, jj], _pd(P[cb], P[cb], box)[ii, jj],
                    np.log(seq[ii, jj].astype(np.float64)), burial[ii].astype(np.float64),
                    burial[jj].astype(np.float64), hydro[ii], hydro[jj],
                    coord[ii].astype(np.float64), coord[jj].astype(np.float64)]
            state_t = state_m[ii, jj]
            pair_atoms = None
            pair_res = (ii, jj)
            contact_atoms = _contact_pair_atoms(ii, jj, res_atoms)
        # labels for all lags
        Y = np.zeros((len(state_t), len(LAGS)), dtype=bool)
        for li, lag in enumerate(LAGS):
            if not valid[li]:
                continue
            f = t + lag
            if phen == "hb":
                dd = np.linalg.norm(_mic(pos[f, pair_atoms[0]] - pos[f, pair_atoms[1]], box), axis=1)
                Y[:, li] = dd <= HB_DIST
            elif phen == "salt":
                rp, rn_ = pair_res
                vals = np.full(len(rp), np.inf)
                for a in range(len(rp)):
                    ca_ = pos[f, pos_res[list(pi).index(rp[a])][1]]
                    cb_ = pos[f, neg_res[list(ni).index(rn_[a])][1]]
                    vals[a] = _pd(ca_, cb_, box).min()
                Y[:, li] = vals <= SALT_DIST
            else:
                ii2, jj2 = pair_res
                cai, caj, cpid = contact_atoms
                dd = np.linalg.norm(_mic(pos[f, cai] - pos[f, caj], box), axis=1)
                vals = np.full(len(ii2), np.inf)
                np.minimum.at(vals, cpid, dd)
                Y[:, li] = vals <= CONTACT_DIST
        Xs.append(np.stack(cols, axis=1).astype(np.float32))
        Ss.append(state_t)
        Ys.append(Y)
        Vs.append(np.broadcast_to(valid, (len(state_t), len(LAGS))).copy())
    X = np.concatenate(Xs); S = np.concatenate(Ss); Y = np.concatenate(Ys); V = np.concatenate(Vs)
    np.savez_compressed(cache, X=X, state=S, Y=Y, valid=V, names=np.array(names), lags=LAGS)
    return X, S, Y, V, np.array(names)

if __name__ == "__main__":
    for phen in ("hb", "salt", "contact"):
        X, S, Y, V, names = build_phen("atlas-2qt4_A-analysis-R1", phen)
        print(phen, "samples", len(S), "features", X.shape[1], "state_t pos rate", round(float(S.mean()), 4))
        for li, lag in enumerate(LAGS):
            v = V[:, li]
            if v.sum():
                print(f"  lag {lag:4d} ({lag/10:5.1f} ns): valid {int(v.sum())}, "
                      f"P(state=1 at t+lag) {float(Y[v, li].mean()):.3f}, "
                      f"form rate {float(Y[v & ~S, li].mean()) if (v & ~S).sum() else float('nan'):.3f}, "
                      f"dissoc rate {float(1 - Y[v & S, li].mean()) if (v & S).sum() else float('nan'):.3f}")
