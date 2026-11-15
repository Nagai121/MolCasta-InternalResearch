"""ROD physical-filter survival + false-negative measurement (residue level).

Phenomenon: inter-residue contact formation (Calpha distance <= 8 A).
Filter at time t keeps pair (i, j), |i-j| >= 2, iff minimum-image distance
<= R_reach. A pair 'forms' if it is not in contact at t and is in contact
at t + lag. Reports survival (candidates per residue) and the false-
negative rate: formed pairs that the filter had excluded.
"""
import json, sys
from pathlib import Path
import numpy as np
from numba import njit

CONTACT = 8.0
EQUIL = 150  # frames discarded as equilibration

def pair_distances(frame, box):
    d = frame[:, None, :] - frame[None, :, :]
    d -= box * np.round(d / box)
    return np.linalg.norm(d, axis=2)

@njit(cache=True)
def brute_candidates(frame, box, r_reach, contact):
    n = frame.shape[0]
    out = np.zeros((n, n), dtype=np.bool_)
    formed_ok = np.zeros((n, n), dtype=np.bool_)
    for i in range(n):
        for j in range(i + 2, n):
            dx = frame[j, 0] - frame[i, 0]; dy = frame[j, 1] - frame[i, 1]; dz = frame[j, 2] - frame[i, 2]
            dx -= box * np.round(dx / box); dy -= box * np.round(dy / box); dz -= box * np.round(dz / box)
            dist = np.sqrt(dx * dx + dy * dy + dz * dz)
            if dist <= r_reach:
                out[i, j] = True
            if dist <= contact:
                formed_ok[i, j] = True
    return out, formed_ok

def load(traj_dir):
    traj = np.load(Path(traj_dir) / "ca.npy").astype(np.float64)
    manifest = json.loads((Path(traj_dir) / "manifest.json").read_text())
    return traj, manifest["box"], manifest

def verify(traj_dir):
    traj, box, _ = load(traj_dir)
    frame = traj[EQUIL]
    dist = pair_distances(frame, box)
    n = frame.shape[0]
    iu = np.triu_indices(n, k=2)
    for r_reach in (12.0, 20.0):
        fast = np.zeros((n, n), dtype=bool)
        fast[iu] = dist[iu] <= r_reach
        brute, brute_contact = brute_candidates(frame, box, r_reach, CONTACT)
        assert np.array_equal(fast, brute), f"candidate mismatch at R={r_reach}"
        fast_c = np.zeros((n, n), dtype=bool)
        fast_c[iu] = dist[iu] <= CONTACT
        assert np.array_equal(fast_c, brute_contact), "contact mismatch"
    print("verify: vectorized == brute force (candidates and contacts), exact")

def measure(traj_dir, lags=(5, 25, 100), reaches=(10, 12, 14, 16, 18, 20, 24, 28)):
    traj, box, manifest = load(traj_dir)
    traj = traj[EQUIL:]
    frames, n = traj.shape[0], traj.shape[1]
    iu = np.triu_indices(n, k=2)
    total_pairs = len(iu[0])
    dists = np.stack([pair_distances(traj[t], box) for t in range(frames)])
    d = dists[:, iu[0], iu[1]]  # (frames, pairs)
    in_contact = d <= CONTACT
    rows = []
    for lag in lags:
        formed = (~in_contact[:-lag]) & in_contact[lag:]
        n_formed = int(formed.sum())
        for r in reaches:
            cand = d[:-lag] <= r
            surv = cand.sum(axis=1).mean()
            fn = int((formed & ~cand).sum())
            rows.append({"lag": lag, "r_reach": r,
                         "surv_per_residue": round(float(2 * surv / n), 2),
                         "surv_fraction": round(float(cand.mean()), 4),
                         "formed_events": n_formed,
                         "false_negatives": fn,
                         "fn_rate": round(fn / max(1, n_formed), 4)})
    return {"traj": str(traj_dir), "n_residues": n, "frames_used": frames,
            "total_pairs": total_pairs, "rows": rows,
            "disp": manifest["disp_by_lag_frames"]}

if __name__ == "__main__":
    if sys.argv[1] == "verify":
        verify(sys.argv[2])
    else:
        result = measure(sys.argv[1])
        print(json.dumps(result, indent=1))
        Path(sys.argv[1], "survival.json").write_text(json.dumps(result, indent=1))
