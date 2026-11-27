"""Measure repeatability of the same static ROD screen across existing ATLAS replicas."""
import json
from concurrent.futures import ThreadPoolExecutor

import MDAnalysis as mda
import numpy as np
from sklearn.metrics import average_precision_score

from train_t3i0001 import ATLAS, HERE, frame, mic_dist, parse_topology, roster

DEST = HERE / "target_30pct"


def load(protein):
    root = ATLAS / protein
    files = json.loads((root / "done.json").read_text())
    pdb = root / files["pdb"]
    trajectories = [mda.Universe(str(pdb), str(root / path))
                    for path in sorted(files["xtc_files"])]
    if len(trajectories) != 3:
        raise ValueError(f"{protein} does not have 3 replicas")
    top = parse_topology(pdb)
    donors, dr = top["donors"][:, :2].T
    acceptors, ar = top["acceptors"][:, :2].T
    t0, start, box = frame(trajectories[0], 0)
    distance = mic_dist(start[donors[:, None]], start[acceptors[None, :]], box)
    i, j = np.where((distance > 3.5) & (distance <= 6) & (dr[:, None] != ar[None, :]))
    a, b = donors[i], acceptors[j]
    deviations, samples = [], []
    for stream in trajectories:
        begin, pos, box = frame(stream, 0)
        deviations.append(float(np.max(np.abs(pos-start))))
        if abs(begin-t0) > 0.1:
            raise ValueError(f"Different first timestamp for {protein}")
        series = []
        for ns in range(1, 101):
            time, pos, box = frame(stream, ns*10)
            if abs(time-t0-1000*ns) > 1:
                raise ValueError(f"Unexpected timestamp for {protein}, {ns}")
            series.append(mic_dist(pos[a], pos[b], box))
        samples.append(np.column_stack(series))
    return protein, distance[i, j], np.stack(samples), deviations


def ap(label, score):
    output = [float(average_precision_score(y, p)) for y, p in zip(label.T, score.T, strict=True)]
    return {"mean_auprc": float(np.mean(output)), "per_ns": output}


def main():
    panel = roster()["test"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(load, panel))
    deviations = {p: err for p, _, _, err in rows}
    matched = [row for row in rows if max(row[3]) <= 1e-3]
    if not matched:
        raise ValueError(f"No identical frame-0 replicas: {deviations}")
    distances = np.concatenate([r[2] for r in matched], axis=1)
    starts = np.concatenate([r[1] for r in matched])
    formed = distances <= 3.5
    reports = {}
    flags = np.arange(3)
    for heldout in flags:
        peers = flags[flags != heldout]
        y = formed[heldout, :, :30]
        other = formed[peers]
        n, t = y.shape
        nearest = -distances[peers, :, :t].mean(0)
        smooth = np.column_stack([
            other[:, :, max(0, i-2):i+3].mean(axis=(0,2)) for i in range(t)
        ])
        reports[int(heldout)] = {
            "positive_rate": float(y.mean()),
            "origin_distance": ap(y, np.broadcast_to(-starts[:, None], y.shape)),
            "other_replicas_same_time_mean_distance": ap(y, nearest),
            "other_replicas_time_local_occupancy": ap(y, smooth),
            "other_replicas_1_30ns_occupancy": ap(
                y, np.broadcast_to(other[:, :, :30].mean(axis=(0,2))[:, None], y.shape)
            ),
            "other_replicas_1_100ns_occupancy": ap(
                y, np.broadcast_to(other.mean(axis=(0,2))[:, None], y.shape)
            ),
        }
    result = {
        "pdb_with_identical_frame_zero": [r[0] for r in matched],
        "max_coordinate_displacement_from_r1": deviations,
        "n_candidates": distances.shape[1],
        "definition": "same stored coordinates at frame 0; unchanged atom pairs in all replicas",
        "replicas_as_targets": reports,
        "at_least_one_replica_forms": int((formed[:, :, :30].sum(axis=0) > 0).sum()),
        "replicas_disagree_given_any_formation": float(
            ((formed[:, :, :30].sum(axis=0) > 0) & (formed[:, :, :30].sum(axis=0) < 3)).sum()
            / (formed[:, :, :30].sum(axis=0) > 0).sum()
        ),
    }
    (DEST / "identical_origin_replicas.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["pdb_with_identical_frame_zero"], distances.shape, deviations)
    for key, entry in reports.items():
        print(key, {k: v["mean_auprc"] if isinstance(v, dict) else v for k,v in entry.items()})
    print("disagreement", result["replicas_disagree_given_any_formation"])


if __name__ == "__main__":
    main()
