"""Variant: candidates exclude pairs already in contact at t (R3)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from measure import load, pair_distances, CONTACT, EQUIL

def run(traj_dir, lags=(5, 25, 100), reaches=(14, 16, 18, 20)):
    traj, box, manifest = load(traj_dir)
    traj = traj[EQUIL:]
    frames, n = traj.shape[0], traj.shape[1]
    iu = np.triu_indices(n, k=2)
    dists = np.stack([pair_distances(traj[t], box) for t in range(frames)])
    d = dists[:, iu[0], iu[1]]
    in_contact = d <= CONTACT
    print(f"{traj_dir}  (lag, R): surv/res with-R3 vs without, fn_rate")
    for lag in lags:
        formed = (~in_contact[:-lag]) & in_contact[lag:]
        for r in reaches:
            cand_all = d[:-lag] <= r
            cand_r3 = cand_all & ~in_contact[:-lag]
            fn = int((formed & ~cand_r3).sum())
            print(f"  lag{lag:4d} R{r:3d}: {2*cand_r3.sum(axis=1).mean()/n:7.2f} vs "
                  f"{2*cand_all.sum(axis=1).mean()/n:7.2f}   fn {fn}/{int(formed.sum())} = {fn/max(1,int(formed.sum())):.4f}")

if __name__ == "__main__":
    run(sys.argv[1])
