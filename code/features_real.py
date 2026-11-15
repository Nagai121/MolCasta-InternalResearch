"""H-bond formation samples from real ATLAS trajectories converted by
MiniTopol. Same task/features as the synthetic study, plus real-chemistry
donor rule: proline backbone N has no amide H and cannot donate, so PRO
donors are excluded. Labels: N...O <= 3.5 A at t+lag (distance rule,
uniform across replicas; MiniTopol's own TPR-based HB store exists only
for 2 of the 4 proteins, so it is not used as the label source).
"""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
from minitopol import Workspace
from minitopol.registry import Registry

HB, REACH = 3.5, 6.0
WS = Path("atlas-ws/storage")

def mic(d, box):
    return d - box * np.round(d / box)

def pair_dist(a, b, box):
    return np.linalg.norm(mic(a[:, None, :] - b[None, :, :], box), axis=2)

def load_replica(tid):
    reg = Registry(Workspace(WS))
    top = reg.atoms(tid).to_pydict()
    names = top["name"]; res_idx = np.asarray(top["residue_index"]); res_names = top["residue_name"]
    residues = sorted(set(res_idx.tolist()))
    backbone = {}
    for r in residues:
        sel = np.where(res_idx == r)[0]
        m = {names[i]: i for i in sel}
        backbone[r] = (m.get("N"), m.get("CA"), m.get("C"), m.get("O"), res_names[sel[0]])
    keep = [r for r in residues if all(backbone[r][k] is not None for k in range(4))]
    idx = {k: np.array([backbone[r][k] for r in keep]) for k in range(4)}
    idx["N"], idx["CA"], idx["C"], idx["O"] = idx[0], idx[1], idx[2], idx[3]
    is_pro_donor = np.array([backbone[r][4] == "PRO" for r in keep])
    blocks = list(reg.blocks(tid))
    pos = np.concatenate([b.positions for b in blocks], axis=0).astype(np.float64)
    boxv = np.asarray(blocks[0].box, dtype=np.float64)
    box = float(boxv.reshape(-1)[0])
    return pos, idx, is_pro_donor, box, len(keep)

def build(tid, lag, stride=5, equil=20):
    cache = Path(f"samples_real_{tid}_lag{lag}.npz")
    if cache.exists():
        z = np.load(cache); return z["X"], z["y"]
    pos, idx, is_pro, box, n = load_replica(tid)
    frames = pos.shape[0]
    seq = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    cross = (seq >= 2) & (~is_pro[:, None])
    X, y = [], []
    for t in range(equil, frames - lag, stride):
        N = pos[t, idx["N"]]; CA = pos[t, idx["CA"]]; C = pos[t, idx["C"]]; O = pos[t, idx["O"]]
        d_no = pair_dist(N, O, box)
        d_caca = pair_dist(CA, CA, box)
        hb_t = d_no <= HB
        near_no = (d_no <= 4.0) & cross
        nO_around_N = near_no.sum(axis=1); nN_around_O = near_no.sum(axis=0)
        burial = ((d_caca <= 8.0) & (seq >= 1)).sum(axis=1)
        v_co = mic(O - C, box)
        v_on = mic(N[:, None, :] - O[None, :, :], box)
        cos_o = (v_co[None, :, :] * v_on).sum(axis=2) / np.maximum(
            1e-9, np.linalg.norm(v_co, axis=1)[None, :] * np.linalg.norm(v_on, axis=2))
        v_can = mic(N - CA, box)
        v_no_vec = mic(O[None, :, :] - N[:, None, :], box)
        cos_n = (v_can[:, None, :] * v_no_vec).sum(axis=2) / np.maximum(
            1e-9, np.linalg.norm(v_can, axis=1)[:, None] * np.linalg.norm(v_no_vec, axis=2))
        cand = cross & (d_no <= REACH) & (~hb_t)
        ii, jj = np.where(cand)
        X.append(np.stack([
            d_no[ii, jj], d_caca[ii, jj], np.log(seq[ii, jj].astype(np.float64)),
            cos_o[ii, jj], cos_n[ii, jj],
            nO_around_N[ii].astype(np.float64), nN_around_O[jj].astype(np.float64),
            burial[ii].astype(np.float64), burial[jj].astype(np.float64)], axis=1))
        d_f = pair_dist(pos[t + lag, idx["N"]], pos[t + lag, idx["O"]], box)
        y.append((d_f[ii, jj] <= HB).astype(np.int64))
    X, y = np.concatenate(X), np.concatenate(y)
    np.savez_compressed(cache, X=X, y=y)
    return X, y
