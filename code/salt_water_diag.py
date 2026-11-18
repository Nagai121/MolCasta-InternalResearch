"""Diagnose the 1mix_A R1 total-vs-analysis mismatch.

Questions:
1. At the identity frame mapping, are ALL candidate pairs off, or
   only pairs involving specific residues (atom-mapping bug)?
2. Does analysis R1 match total R1/R2/R3 at some frame offset
   (replica permutation or time shift), or no frame at all
   (different run, as with 1j8r R3)?
"""
import sys
import zipfile
import tempfile
import shutil
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
sys.path.insert(0, ".")
from features_real import load_replica
from phenomena import _pd, _res_maps, SALT_REACH

WS = Path("/home/hatch/workspace/rod-survival-exp/atlas-ws/storage/sources/ATLAS")
TID = "atlas-1mix_A-analysis-R1"
DS = "1mix_A"

pos, idx, is_pro, box, n = load_replica(TID)
box = float(box)
maps, rnames, by_res, keep = _res_maps(TID)
frames = pos.shape[0]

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
seq = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))


def dmin_mat(P):
    R = _pd(P[pa], P[na], box)
    M = np.full((np_, nn_), np.inf)
    np.minimum.at(M, (np.repeat(p_owner, len(na)), np.tile(n_owner, len(pa))), R.ravel())
    return M


t0 = 215
dm0 = dmin_mat(pos[t0])
cand = (dm0 <= SALT_REACH) & (seq[np.ix_(pi, ni)] >= 2)
ii, jj = np.where(cand)
# fingerprint pair: smallest dmin at t0
order = np.argsort(dm0[ii, jj])
fa, fb = int(ii[order[0]]), int(jj[order[0]])
print(f"fingerprint pair: pos_res {fa} ({rnames[pi[fa]]}{pi[fa]}), "
      f"neg_res {fb} ({rnames[ni[fb]]}{ni[fb]}), analysis dmin(t0)={dm0[fa, fb]:.3f}",
      flush=True)
# analysis fingerprint series at a few times
ana_ts = {t: dmin_mat(pos[t])[fa, fb] for t in (20, 215, 415, 615, 815)}

import MDAnalysis as mda
from MDAnalysis.lib.distances import distance_array

archive = WS / f"{DS}-total" / f"{DS}_total.zip"
tmp = tempfile.mkdtemp(dir="/home/hatch/workspace/rod-survival-exp/atlas-ws")
try:
    with zipfile.ZipFile(archive) as z:
        for rep in ("R1", "R2", "R3"):
            xtc = [x for x in z.namelist() if x.endswith(".xtc") and f"_{rep}." in x][0]
            tpr = [x for x in z.namelist() if x.endswith(".tpr") and f"_{rep}." in x][0]
            z.extract(tpr, tmp); z.extract(xtc, tmp)
            u = mda.Universe(str(Path(tmp) / tpr), str(Path(tmp) / xtc))
            prot = u.select_atoms("protein")
            HIS = {"HSD", "HSE", "HSP", "HID", "HIE", "HIP"}
            tmaps, tnames = [], []
            for res in prot.residues:
                tmaps.append({a.name: a.index for a in res.atoms})
                tnames.append("HIS" if res.resname in HIS else res.resname)
            assert tnames[:n] == list(rnames)

            def charged(res_list, want):
                out, owner = [], []
                for i, (k, _ats) in enumerate(res_list):
                    for nm in want(rnames[k]):
                        if nm in tmaps[k]:
                            out.append(tmaps[k][nm]); owner.append(i)
                return np.array(out), np.array(owner)
            tpa, tp_owner = charged(pos_res, lambda rn: ["NZ"] if rn == "LYS" else ["NE", "NH1", "NH2"])
            tna, tn_owner = charged(neg_res, lambda rn: ["OD1", "OD2"] if rn == "ASP" else ["OE1", "OE2"])

            # Q1: dev distribution at identity frame for rep R1 only
            if rep == "R1":
                ts = u.trajectory[10 * t0]
                Rp = distance_array(ts.positions[tpa], ts.positions[tna], box=ts.dimensions)
                Mt = np.full((np_, nn_), np.inf)
                np.minimum.at(Mt, (np.repeat(tp_owner, len(tna)), np.tile(tn_owner, len(tpa))), Rp.ravel())
                dev = np.abs(Mt[ii, jj] - dm0[ii, jj])
                print(f"[R1 @identity] candidate rows {len(dev)}, dev<0.05: "
                      f"{(dev < 0.05).sum()}, median {np.median(dev):.3f}, max {dev.max():.3f}", flush=True)
                bad = dev >= 0.05
                if bad.any() and (dev < 0.05).any():
                    badp = sorted(set(ii[bad].tolist())); badn = sorted(set(jj[bad].tolist()))
                    print(f"[R1 @identity] bad pos_res idx {badp[:10]} bad neg_res idx {badn[:10]}", flush=True)

            # Q2: fingerprint series over all frames; look for matches
            fpa = tpa[tp_owner == fa]; fna = tna[tn_owner == fb]
            series = np.empty(len(u.trajectory))
            for fi, ts in enumerate(u.trajectory):
                d = distance_array(ts.positions[fpa], ts.positions[fna], box=ts.dimensions)
                series[fi] = d.min()
            for t, val in ana_ts.items():
                hits = np.where(np.abs(series - val) < 0.05)[0]
                near = hits[np.abs(hits - 10 * t) <= 200] if len(hits) else hits
                print(f"[{rep}] analysis t={t} dmin={val:.3f}: total hits {len(hits)}"
                      + (f", near identity window: {near[:5].tolist()}" if len(near) else ", none near identity"), flush=True)
            print(f"[{rep}] identity-frame dev of fingerprint: "
                  f"{abs(series[10 * t0] - dm0[fa, fb]):.3f}", flush=True)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print("diag done", flush=True)
