"""Trial H of DESIGN11: solvent-competition configuration
features for salt-bridge candidate pairs.

Same user-authorised exception as DESIGN9 arm 3 (2026-11-16):
solvent and ion coordinates are read directly from the ATLAS
total-format archives; candidates and validation go through
MiniTopol data. Design fixed in DESIGN11 (2026-11-18) after
arm 3, F, F2 and G: arm 3 showed instantaneous water COUNTS
are subsumed by realised history, so H uses configuration and
geometry, not counts.

Per candidate pair at the origin frame, from the total
trajectory frame 10t (rectangular MIC, short-range distances;
correspondence validated by the arm-3 gate: Kabsch RMSD of the
unwrapped total CA chain vs the analysis CA < 0.25 A):
  d_cat_neg  min distance from any cation (Na+/K+/Mg2+/Ca2+/
             Zn2+ by resname) to the negative residue's
             charged atoms, capped at 10 A
  cat_on_neg 1 if a cation is within 3.2 A of the negative
             charged atoms (contact pair occupying the anion)
  d_an_pos   min distance from any anion (Cl-) to the
             positive residue's charged atoms, capped at 10 A
  an_on_pos  1 if an anion is within 3.2 A of the positive
             charged atoms
  bridge_dist min over water O of max(d(w, positive charged
             atoms), d(w, negative charged atoms)): the
             best-placed bridging water's longer leg, capped
             at 6 A
  d_w_mid    min distance from any water O to the midpoint of
             the two charged-group centres (centres computed
             in the total frame, each residue's charged atoms
             unwrapped relative to its first charged atom),
             capped at 6 A
Cache: salt_h_{tid}.npz with H aligned to phen_salt rows
(same candidate enumeration and base-12 recomputation as
salt_water_build.py, asserted equal to the phen cache).
"""
import sys
import zipfile
import tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
sys.path.insert(0, ".")
from features_real import load_replica
from phenomena import _pd, _mic, _res_maps, SALT_DIST, SALT_REACH

WS = Path("/home/hatch/workspace/rod-survival-exp/atlas-ws/storage/sources/ATLAS")
WATER_RES = {"HOH", "SOL", "WAT", "TIP3", "TIP", "H2O", "WAT "}
CAT_RES = {"NA", "SOD", "NA+", "K", "POT", "K+", "MG", "MG2",
           "CA", "CA2", "ZN", "ZN2"}
AN_RES = {"CL", "CLA", "CL-"}
HNAMES = ["d_cat_neg", "cat_on_neg", "d_an_pos", "an_on_pos",
          "bridge_dist", "d_w_mid"]


def build(tid):
    cache = Path(f"salt_h_{tid}.npz")
    if cache.exists():
        return cache
    parts = tid.split("-")
    dsname = parts[1]
    rep = parts[3]
    archive = WS / f"{dsname}-total" / f"{dsname}_total.zip"

    pos, idx, is_pro, box, n = load_replica(tid)
    box = float(box)
    maps, rnames, by_res, keep = _res_maps(tid)
    frames = pos.shape[0]
    ar = np.arange(n)
    seq = np.abs(np.subtract.outer(ar, ar))
    CAi = idx["CA"]
    origins = list(range(20, frames - 1, 5))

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
    pa = np.array([a for _, ats in pos_res for a in ats])
    p_owner = np.array([i for i, (_, ats) in enumerate(pos_res) for _ in ats])
    na = np.array([a for _, ats in neg_res for a in ats])
    n_owner = np.array([j for j, (_, ats) in enumerate(neg_res) for _ in ats])
    np_, nn_ = len(pos_res), len(neg_res)

    def dmin_mat(f, P):
        R = _pd(P[pa], P[na], box)
        M = np.full((np_, nn_), np.inf)
        np.minimum.at(M, (np.repeat(p_owner, len(na)), np.tile(n_owner, len(pa))), R.ravel())
        return M

    import MDAnalysis as mda
    from MDAnalysis.lib.distances import distance_array
    tmp = tempfile.mkdtemp(dir="/home/hatch/workspace/rod-survival-exp/atlas-ws")
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        xtc = [x for x in names if x.endswith(".xtc") and f"_{rep}." in x]
        assert len(xtc) == 1, (tid, names)
        tpr = [x for x in names if x.endswith(".tpr") and f"_{rep}." in x]
        gro = [x for x in names if x.endswith("_start.gro")]
        topo = tpr[0] if tpr else gro[0]
        z.extract(topo, tmp); z.extract(xtc[0], tmp)
    u = mda.Universe(str(Path(tmp) / topo), str(Path(tmp) / xtc[0]))
    assert len(u.trajectory) == (frames - 1) * 10 + 1, (tid, len(u.trajectory), frames)
    prot = u.select_atoms("protein")
    HIS = {"HSD", "HSE", "HSP", "HID", "HIE", "HIP"}
    tmaps, tnames = [], []
    for res in prot.residues:
        tmaps.append({a.name: a.index for a in res.atoms})
        tnames.append("HIS" if res.resname in HIS else res.resname)
    assert len(tmaps) >= n and tnames[:n] == list(rnames), \
        (tid, len(tmaps), n, tnames[:5], list(rnames)[:5])

    def charged(res_list, want):
        out, owner = [], []
        for i, (k, _ats) in enumerate(res_list):
            for nm in want(rnames[k]):
                if nm in tmaps[k]:
                    out.append(tmaps[k][nm]); owner.append(i)
        return np.array(out), np.array(owner)
    tpa, tp_owner = charged(pos_res, lambda rn: ["NZ"] if rn == "LYS" else ["NE", "NH1", "NH2"])
    tna, tn_owner = charged(neg_res, lambda rn: ["OD1", "OD2"] if rn == "ASP" else ["OE1", "OE2"])
    tca = np.array([tmaps[k]["CA"] for k in range(n)])
    wat = u.select_atoms("name OW O OH2")
    wat_idx = np.array([a.index for a in wat if a.resname.strip() in WATER_RES])
    all_ion = u.select_atoms("not protein and not name O OH2 H H1 H2 H3 HW1 HW2")
    cat_idx = np.array([a.index for a in all_ion if a.resname.strip() in CAT_RES])
    an_idx = np.array([a.index for a in all_ion if a.resname.strip() in AN_RES])
    print(tid, "waters", len(wat_idx), "cations", len(cat_idx),
          "anions", len(an_idx), flush=True)

    Xs, Hs, Os = [], [], []
    max_rmsd = 0.0
    from scipy.spatial.transform import Rotation

    def unwrap_ca(X, boxv):
        out = X.astype(np.float64).copy()
        for i in range(1, len(out)):
            d = out[i] - out[i - 1]
            d -= boxv * np.round(d / boxv)
            out[i] = out[i - 1] + d
        return out

    def residue_centres(TP, tatoms, towner, nres, boxv):
        C = np.zeros((nres, 3))
        for r in range(nres):
            X = TP[tatoms[towner == r]].astype(np.float64)
            d = X - X[0]
            d -= boxv * np.round(d / boxv)
            C[r] = (X[0] + d).mean(axis=0)
        return C

    for t in origins:
        P = pos[t]
        dca = _pd(P[CAi], P[CAi], box)
        burial = ((dca <= 8.0) & (seq >= 1)).sum(axis=1)
        dmin = dmin_mat(t, P)
        cent = np.zeros((np_, nn_))
        for a in range(np_):
            ca_ = P[pos_res[a][1]]
            for b in range(nn_):
                cb_ = P[neg_res[b][1]]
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
        Os.append(np.full(len(ii), t))

        # ---- total frame t: validation + H features ----
        ts = u.trajectory[10 * t]
        tbox = ts.dimensions
        boxv = tbox[:3].astype(np.float64)
        TP = ts.positions
        Xu = unwrap_ca(TP[tca], boxv)
        Xc = Xu - Xu.mean(axis=0)
        Yc = P[CAi] - P[CAi].mean(axis=0)
        rot, _ = Rotation.align_vectors(Yc, Xc)
        rmsd = float(np.sqrt((((rot.apply(Xc) - Yc) ** 2).sum(axis=1)).mean()))
        max_rmsd = max(max_rmsd, rmsd)

        m = len(ii)
        # counter-ion competition
        if len(cat_idx):
            Dc = distance_array(TP[tna], TP[cat_idx], box=tbox)
            dmin_cat = np.full(nn_, np.inf)
            np.minimum.at(dmin_cat, tn_owner, Dc.min(axis=1))
            d_cat_neg = np.minimum(dmin_cat[jj], 10.0)
        else:
            d_cat_neg = np.full(m, 10.0)
        if len(an_idx):
            Da = distance_array(TP[tpa], TP[an_idx], box=tbox)
            dmin_an = np.full(np_, np.inf)
            np.minimum.at(dmin_an, tp_owner, Da.min(axis=1))
            d_an_pos = np.minimum(dmin_an[ii], 10.0)
        else:
            d_an_pos = np.full(m, 10.0)
        # water geometry
        if len(wat_idx):
            all_ch = np.concatenate([tpa, tna])
            D = distance_array(TP[all_ch], TP[wat_idx], box=tbox)
            nw = D.shape[1]
            dpos = np.full((np_, nw), np.inf, dtype=np.float32)
            np.minimum.at(dpos, tp_owner, D[:len(tpa)].astype(np.float32))
            dneg = np.full((nn_, nw), np.inf, dtype=np.float32)
            np.minimum.at(dneg, tn_owner, D[len(tpa):].astype(np.float32))
            bridge = np.empty(m, dtype=np.float64)
            for s in range(0, m, 256):
                e = min(s + 256, m)
                bridge[s:e] = np.maximum(dpos[ii[s:e]], dneg[jj[s:e]]).min(axis=1)
            bridge_dist = np.minimum(bridge, 6.0)
            Cp = residue_centres(TP, tpa, tp_owner, np_, boxv)
            Cn = residue_centres(TP, tna, tn_owner, nn_, boxv)
            mid = 0.5 * (Cp[ii] + Cn[jj])
            Dm = distance_array(mid.astype(np.float32), TP[wat_idx], box=tbox)
            d_w_mid = np.minimum(Dm.min(axis=1), 6.0)
        else:
            bridge_dist = np.full(m, 6.0)
            d_w_mid = np.full(m, 6.0)
        Hs.append(np.stack([d_cat_neg, (d_cat_neg <= 3.2).astype(np.float64),
                            d_an_pos, (d_an_pos <= 3.2).astype(np.float64),
                            bridge_dist, d_w_mid], axis=1).astype(np.float32))
        if len(Xs) % 40 == 0:
            print(tid, "origin", t, "rows", int(sum(len(x) for x in Xs)), flush=True)
    X = np.concatenate(Xs); H = np.concatenate(Hs)
    zp = np.load(f"phen_salt_{tid}.npz")
    assert X.shape == zp["X"].shape and np.allclose(X, zp["X"], atol=1e-4), f"base mismatch {tid}"
    print(tid, "max CA Kabsch RMSD (unwrapped) total-vs-analysis:", round(max_rmsd, 4), flush=True)
    if max_rmsd >= 0.25:
        Path("salt_h_failures.txt").open("a").write(f"{tid} max_ca_rmsd_unwrapped {max_rmsd:.3f}\n")
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
        print(tid, "SKIPPED: no frame correspondence", flush=True)
        return None
    np.savez_compressed(cache, H=H, origin=np.concatenate(Os),
                        names_H=np.array(HNAMES))
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    return cache


if __name__ == "__main__":
    for tid in sys.argv[1:]:
        build(tid)
        print(tid, "done", flush=True)
