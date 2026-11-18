"""Arm 3 of DESIGN9: water features for salt-bridge candidate pairs.

Exception authorised by the user (2026-11-16): the MiniTopol
converter strips solvent by design, so the water coordinates are
read directly from the ATLAS total-format archives (protein
candidates and validation still go through MiniTopol data).

Candidate enumeration and base-12 features are recomputed exactly
as in salt_hist_build.py (asserted equal to the phen cache). Per
candidate pair at the origin frame, from the total trajectory:
  nw_pos   water O within 4 A of the + residue's charged atoms
  nw_neg   water O within 4 A of the - residue's charged atoms
  nbridge  water O within 3.5 A of charged atoms of BOTH residues
  nw_any   water O within 4 A of either residue's charged atoms
  nions    ions within 6 A of either residue's charged atoms
Frame correspondence is validated per replica by Kabsch RMSD
of CA atoms after unwrapping the total frame's CA chain (each
next CA placed in the periodic image nearest the previous one;
successive CA are ~3.8 A apart, so this is unambiguous). A
matching frame gives ~0.001 A; a different run gives Angstroms.
Three simpler checks fail spuriously and must not be used as
gates: (1) charged-pair dmin -- the analysis-side features use
a scalar cubic box (the loader takes box[0]) while the total
system is rectangular, so the two minimum-image conventions
disagree for pairs whose separation is dominated by one long
axis (1mix_A R1 LYS127-GLU98: 7.1 vs 52.1 A on the same frame);
(2) raw-coordinate Kabsch -- the total file wraps atoms
individually into the cell, so a segment straddling the
boundary (1mix_A R1 residues ~160+, during some episodes) sits
a box vector away in stored coordinates; (3) CA-CA minimum-
image distances -- the protein spans most of the box, so pairs
whose true separation exceeds half a box length fold to a
different value than the whole-protein distance.
The water features themselves use short-range minimum-image
distances (cutoffs 3.5-6 A), so they are unaffected by all
three artefacts.
Cache: salt_water_{tid}.npz with W aligned to phen_salt rows.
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
ION_RES = {"NA", "SOD", "NA+", "CL", "CLA", "CL-", "K", "POT", "K+",
           "MG", "MG2", "CA", "CA2", "ZN", "ZN2"}


def build(tid):
    cache = Path(f"salt_water_{tid}.npz")
    if cache.exists():
        return cache
    # tid: atlas-{ds}-analysis-R{r} -> archive dir {ds}-total
    parts = tid.split("-")  # ['atlas', ds, 'analysis', 'R{r}']
    dsname = parts[1]
    rep = parts[3]  # R1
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

    # ---- open the total trajectory ----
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
    # total xtc is saved every 10 ps; analysis frames every 100 ps
    assert len(u.trajectory) == (frames - 1) * 10 + 1, (tid, len(u.trajectory), frames)
    prot = u.select_atoms("protein")
    # per-residue atom-name -> global index maps for protein residues.
    # The total system may carry one extra terminal residue that the
    # analysis set dropped (seen on 1mix_A: +LEU at the end); residue
    # order otherwise matches, verified by name for the first n.
    HIS = {"HSD", "HSE", "HSP", "HID", "HIE", "HIP"}
    tmaps, tnames = [], []
    for res in prot.residues:
        tmaps.append({a.name: a.index for a in res.atoms})
        tnames.append("HIS" if res.resname in HIS else res.resname)
    assert len(tmaps) >= n and tnames[:n] == list(rnames), \
        (tid, len(tmaps), n, tnames[:5], list(rnames)[:5])
    # charged-atom index lists in the total topology, by atom name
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
    ion = u.select_atoms("not protein and not name O OH2 H H1 H2 H3 HW1 HW2")
    ion_idx = np.array([a.index for a in ion if a.resname.strip() in ION_RES])
    print(tid, "waters", len(wat_idx), "ions", len(ion_idx), flush=True)

    Xs, Ws, Os = [], [], []
    max_rmsd = 0.0
    from scipy.spatial.transform import Rotation

    def unwrap_ca(X, boxv):
        out = X.astype(np.float64).copy()
        for i in range(1, len(out)):
            d = out[i] - out[i - 1]
            d -= boxv * np.round(d / boxv)
            out[i] = out[i - 1] + d
        return out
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

        # ---- total frame t: validation + water features ----
        ts = u.trajectory[10 * t]
        tbox = ts.dimensions
        TP = ts.positions
        # validation: Kabsch RMSD of the unwrapped total CA chain
        # vs the analysis CA (stored whole)
        Xu = unwrap_ca(TP[tca], tbox[:3].astype(np.float64))
        Xc = Xu - Xu.mean(axis=0)
        Yc = P[CAi] - P[CAi].mean(axis=0)
        rot, _ = Rotation.align_vectors(Yc, Xc)
        rmsd = float(np.sqrt((((rot.apply(Xc) - Yc) ** 2).sum(axis=1)).mean()))
        max_rmsd = max(max_rmsd, rmsd)
        # waters near each charged residue (sets of water positions idx)
        all_ch = np.concatenate([tpa, tna])
        D = distance_array(TP[all_ch], TP[wat_idx], box=tbox) if len(wat_idx) else np.zeros((len(all_ch), 0))
        near4 = D <= 4.0
        near35 = D <= 3.5
        # per-residue water sets
        def residue_sets(owner, offset, near):
            sets = {}
            for a_i, ow in enumerate(owner):
                s = sets.setdefault(int(ow), set())
                s.update(np.where(near[offset + a_i])[0].tolist())
            return sets
        sp4 = residue_sets(tp_owner, 0, near4)
        sn4 = residue_sets(tn_owner, len(tpa), near4)
        sp35 = residue_sets(tp_owner, 0, near35)
        sn35 = residue_sets(tn_owner, len(tpa), near35)
        nw_pos = np.array([len(sp4.get(int(a), ())) for a in ii], dtype=np.float64)
        nw_neg = np.array([len(sn4.get(int(b), ())) for b in jj], dtype=np.float64)
        nbridge = np.array([len(sp35.get(int(a), set()) & sn35.get(int(b), set()))
                            for a, b in zip(ii, jj)], dtype=np.float64)
        nw_any = np.array([len(sp4.get(int(a), set()) | sn4.get(int(b), set()))
                           for a, b in zip(ii, jj)], dtype=np.float64)
        if len(ion_idx):
            Di = distance_array(TP[all_ch], TP[ion_idx], box=tbox)
            near6 = Di <= 6.0
            ip = residue_sets(tp_owner, 0, near6)
            in_ = residue_sets(tn_owner, len(tpa), near6)
            nions = np.array([len(ip.get(int(a), set()) | in_.get(int(b), set()))
                              for a, b in zip(ii, jj)], dtype=np.float64)
        else:
            nions = np.zeros(len(ii))
        Ws.append(np.stack([nw_pos, nw_neg, nbridge, nw_any, nions], axis=1).astype(np.float32))
        if len(Xs) % 40 == 0:
            print(tid, "origin", t, "rows", int(sum(len(x) for x in Xs)), flush=True)
    X = np.concatenate(Xs); W = np.concatenate(Ws)
    zp = np.load(f"phen_salt_{tid}.npz")
    assert X.shape == zp["X"].shape and np.allclose(X, zp["X"], atol=1e-4), f"base mismatch {tid}"
    print(tid, "max CA Kabsch RMSD (unwrapped) total-vs-analysis:", round(max_rmsd, 4), flush=True)
    if max_rmsd >= 0.25:
        # The total package's trajectory for this replica is not the
        # run the analysis set was derived from. Water features from
        # a different run would be meaningless: skip and record.
        Path("salt_water_failures.txt").open("a").write(f"{tid} max_ca_rmsd_unwrapped {max_rmsd:.3f}\n")
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
        print(tid, "SKIPPED: no frame correspondence", flush=True)
        return None
    np.savez_compressed(cache, W=W, origin=np.concatenate(Os),
                        names_W=np.array(["nw_pos", "nw_neg", "nbridge", "nw_any", "nions"]))
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    return cache


if __name__ == "__main__":
    for tid in sys.argv[1:]:
        build(tid)
        print(tid, "done", flush=True)
