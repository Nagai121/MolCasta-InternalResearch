"""Atom-level H-bond filter measurement on decorated backbones.

Backbone heavy atoms (N, CA, C, O) are placed from the Calpha trace with
an idealized local frame. Phenomenon: backbone H-bond formation, truth =
N...O distance <= 3.5 A at t+lag and > 3.5 A at t. Type rule (R4): only
(N donor, O acceptor) atom pairs are candidates; distance rule (R1) is
applied at atom level. Baseline for comparison: all heavy-atom pairs
within the same radius (no type rule).
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from measure import load, EQUIL

HB = 3.5

def decorate(ca, box):
    """ca: (n,3) -> atoms (4n,3), types array of 0=N,1=CA,2=C,3=O."""
    n = len(ca)
    atoms = np.zeros((4 * n, 3))
    for i in range(n):
        prev = ca[i - 1] if i > 0 else ca[i] - (ca[1] - ca[0])
        nxt = ca[i + 1] if i < n - 1 else ca[i] + (ca[i] - ca[i - 1])
        u = nxt - prev
        u -= box * np.round(u / box)
        u /= max(np.linalg.norm(u), 1e-9)
        side = nxt - ca[i]
        side -= box * np.round(side / box)
        w = np.cross(u, side)
        nw = np.linalg.norm(w)
        w = w / nw if nw > 1e-6 else np.array([0.0, 0.0, 1.0])
        z = np.cross(w, u)
        base = ca[i]
        atoms[4 * i + 0] = base - 1.32 * u + 0.30 * z   # N
        atoms[4 * i + 1] = base                          # CA
        atoms[4 * i + 2] = base + 1.32 * u + 0.30 * z   # C
        atoms[4 * i + 3] = base + 1.95 * u + 1.05 * z   # O
    types = np.tile([0, 1, 2, 3], n)
    return atoms, types

def run(traj_dir, lags=(5, 25, 100), reaches=(4, 5, 6, 7, 8, 10)):
    traj, box, manifest = load(traj_dir)
    traj = traj[EQUIL:]
    frames, n = traj.shape[0], traj.shape[1]
    dec = np.stack([decorate(traj[t], box)[0] for t in range(frames)])
    types = decorate(traj[0], box)[1]
    res_of_atom = np.repeat(np.arange(n), 4)
    # N...O distances for all (donor N, acceptor O) pairs, different residues
    n_idx = np.where(types == 0)[0]
    o_idx = np.where(types == 3)[0]
    cross_res = res_of_atom[n_idx][:, None] != res_of_atom[o_idx][None, :]
    d_no = np.linalg.norm(
        dec[:, n_idx][:, :, None, :] - dec[:, o_idx][:, None, :, :], axis=3)
    d_no = np.where(cross_res[None], d_no, np.inf)
    hb = d_no <= HB
    # all-heavy-atom pair distances (upper triangle, cross-residue)
    iu = np.triu_indices(4 * n, k=1)
    cross_all = res_of_atom[iu[0]] != res_of_atom[iu[1]]
    print(f"{traj_dir}: H-bond filter (per-atom survival over 4n atoms)")
    for lag in lags:
        formed = (~hb[:-lag]) & hb[lag:]
        nf = int(formed.sum())
        for r in reaches:
            cand_type = d_no[:-lag] <= r
            fn = int((formed & ~cand_type).sum())
            # baseline: any heavy-atom pair within r (needs full distances)
            surv_type = cand_type.sum(axis=(1, 2)).mean() / (4 * n)
            print(f"  lag{lag:4d} R{r:4.1f}: type-rule surv/atom {surv_type:8.3f} "
                  f"(per residue {cand_type.sum(axis=(1, 2)).mean()/n:7.2f})  fn {fn}/{nf} = {fn/max(1,nf):.4f}")
    # baseline atom-pair counts at the same radii, one representative frame set
    d_all = np.stack([np.linalg.norm(dec[t][iu[0]] - dec[t][iu[1]], axis=1)
                      for t in range(0, frames, 25)])
    d_all = np.where(cross_all[None], d_all, np.inf)
    for r in reaches:
        print(f"  baseline no-type-rule R{r:4.1f}: surv/atom {(d_all <= r).sum(axis=1).mean()/(4*n):8.3f}")

if __name__ == "__main__":
    run(sys.argv[1])
