"""Diagnose independent-replica signal separately from deployable T3 models."""
import json

import MDAnalysis as mda
import numpy as np
from sklearn.metrics import average_precision_score

from train_t3i0001 import ATLAS, E05, HERE, frame, mic_dist, roster, score_frames
from train_target_anchored import frozen_score

OUT = HERE / "target_30pct"
PROTEINS = roster()["test"]


def diagnose(protein):
    file = f"{protein}.npz"
    with (
        np.load(E05 / "cache_real" / file) as r,
        np.load(E05 / "cache_gbn2" / file) as g,
        np.load(E05 / "cache_mdgen" / file) as m,
    ):
        keep = g["hb_form_valid"].astype(bool) & m["hb_form_valid"].astype(bool)
        pairs = r["hb_form_pair"][keep]
    directory = ATLAS / protein
    meta = json.loads((directory / "done.json").read_text())
    pdb = directory / meta["pdb"]
    independent = []
    a, b = pairs.T
    for i, trajectory in enumerate(sorted(meta["xtc_files"])):
        universe = mda.Universe(str(pdb), str(directory / trajectory))
        if i == 0:
            target = score_frames(universe, 10, pairs)
            continue
        samples = []
        # Use a regular 1 ns grid. These are separate realized MD runs.
        for index in range(0, len(universe.trajectory), 10):
            _, pos, box = frame(universe, index)
            samples.append(mic_dist(pos[a], pos[b], box))
        independent.append(np.column_stack(samples))
    if len(independent) != 2:
        raise ValueError(f"Expected two independent replicas for {protein}")
    distances = np.stack(independent)
    early = distances[:, :, :31]
    mean = -distances.mean(axis=(0, 2))
    occupancy = (distances <= 3.5).mean(axis=(0, 2))
    early_occupancy = (early <= 3.5).mean(axis=(0, 2))
    by_time = -distances[:, :, 2:32].mean(axis=0)
    return target, mean, occupancy, early_occupancy, by_time, np.repeat(protein, len(pairs))


def ap(y, pred):
    if pred.ndim == 1:
        pred = np.broadcast_to(pred[:, None], y.shape)
    scores = [float(average_precision_score(t, p)) for t, p in zip(y.T, pred.T)]
    return {"mean_auprc": float(np.mean(scores)), "per_time": scores}


def main():
    y, mean, occupancy, early, by_time, groups = (
        np.concatenate(items) for items in zip(*(diagnose(protein) for protein in PROTEINS))
    )
    tests = {
        "frozen_t1i2007": frozen_score(groups),
        "independent_replica_mean_distance_0_to_100ns": mean,
        "independent_replica_occupancy_0_to_100ns": occupancy,
        "independent_replica_occupancy_0_to_30ns": early,
        "independent_replica_same_trajectory_time_distance": by_time,
    }
    result = {key: ap(y, p) for key, p in tests.items()}
    np.savez_compressed(OUT / "replica_diagnostic_inputs.npz", y=y, groups=groups,
                        mean=mean, occupancy=occupancy, early_occupancy=early, by_time=by_time)
    (OUT / "replica_diagnostic.json").write_text(json.dumps(result, indent=2) + "\n")
    for key, data in result.items():
        print(key, data["mean_auprc"])


if __name__ == "__main__":
    main()
