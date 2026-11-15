"""Build H-bond formation samples from converted trajectories (streaming,
per-origin computation to keep memory bounded).

Task (MolCasta input contract: single structure at t, phenomenon, Delta):
for candidate pairs surviving the ROD filter (type rule N->O, cross
residue |i-j| >= 2, d_NO(t) <= 6 A) that are NOT H-bonded at t, predict
P(H-bond at t + lag), H-bond := d_NO <= 3.5 A. Features use only frame t.
"""
import json
from pathlib import Path
import numpy as np

HB, REACH = 3.5, 6.0
FEATURE_NAMES = ["d_NO", "d_CACA", "log_seqsep", "cos_angle_O", "cos_angle_N",
                 "nO_around_N", "nN_around_O", "burial_donor", "burial_acceptor"]

def mic(d, box):
    return d - box * np.round(d / box)

def pair_dist(a, b, box):
    return np.linalg.norm(mic(a[:, None, :] - b[None, :, :], box), axis=2)

def build(conv_dir, lag, stride=5, equil=25):
    conv = Path(conv_dir)
    cache = conv / f"samples_lag{lag}.npz"
    if cache.exists():
        z = np.load(cache)
        return z["X"], z["y"]
    atoms = np.load(conv / "atoms.npy").astype(np.float64)
    man = json.loads((conv / "manifest.json").read_text())
    box, n = man["box"], man["n_residues"]
    frames = atoms.shape[0]
    seq = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    cross = seq >= 2
    X, y = [], []
    for t in range(equil, frames - lag, stride):
        N = atoms[t, 0::4]; CA = atoms[t, 1::4]; C = atoms[t, 2::4]; O = atoms[t, 3::4]
        d_no = pair_dist(N, O, box)
        d_caca = pair_dist(CA, CA, box)
        hb_t = d_no <= HB
        near_no = (d_no <= 4.0) & cross
        nO_around_N = near_no.sum(axis=1)
        nN_around_O = near_no.sum(axis=0)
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
        d_no_future = pair_dist(atoms[t + lag, 0::4], atoms[t + lag, 3::4], box)
        y.append((d_no_future[ii, jj] <= HB).astype(np.int64))
    X, y = np.concatenate(X), np.concatenate(y)
    np.savez_compressed(cache, X=X, y=y)
    return X, y
