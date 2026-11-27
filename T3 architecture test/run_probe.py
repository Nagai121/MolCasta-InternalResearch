"""Small, read-only-input T3 experiment on E05 hydrogen-bond candidates."""
import json
import sys
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import torch
from MDAnalysis.lib.mdamath import triclinic_vectors
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
E05 = ROOT / "experiments/E05_paired_6phenomena_replication"
M01 = ROOT / "experiments/M01_system1_3stage"
ATLAS = ROOT / "experiments/shared_data/atlas"
sys.path.insert(0, str(ROOT / "experiments/E01_true_short_md_guidance"))
from extract_e01_e02 import mic_dist

PANEL_NAMES = (
    "diverse_training_panel", "volume_training_panel", "volume_96_training_panel",
    "volume_128_training_panel", "ap10_volume_144_training_panel",
)


def load_panel(horizons=(14, 15, 16)):
    prior = ROOT.parent / "MIniTopol prior reserch/runs/hb_single_structure"
    used_ids = {
        protein.split("_")[0]
        for name in PANEL_NAMES
        for protein in json.loads((prior / f"{name}.json").read_text(encoding="utf-8"))["proteins"]
    }
    selected = set()
    with np.load(M01 / "runs_t1i2007_e05/t1i2007_e05_preds.npz") as predictions:
        for key in sorted(predictions.files):
            if not key.endswith("_p2007"):
                continue
            protein = key.removesuffix("_p2007")
            pdb_id = protein.split("_")[0]
            if pdb_id in used_ids or pdb_id in selected:
                continue
            selected.add(pdb_id)
            yield protein, *load_protein(protein, predictions[key], horizons)
            if len(selected) == 10:
                break
    if len(selected) != 10:
        raise ValueError("Expected 10 distinct PDB entries")


def load_protein(protein, score, horizons):
    filename = f"{protein}.npz"
    with (
        np.load(E05 / "cache_real" / filename) as real,
        np.load(E05 / "cache_gbn2" / filename) as gbn2,
        np.load(E05 / "cache_mdgen" / filename) as mdgen,
        np.load(M01 / "local_260_cache/base/e05_test" / filename) as pack,
    ):
        mask = gbn2["hb_form_valid"].astype(bool) & mdgen["hb_form_valid"].astype(bool)
        pairs = real["hb_form_pair"][mask]
        static = real["hb_form_X"][mask]
        origin_distance = real["hb_form_series"][mask, -1]
        one_ns = pack["hb_form_y"][:, 0]
        np.testing.assert_array_equal(pairs, pack["hb_form_pair"])
    if len(score) != len(pairs) or not np.isfinite(score).all():
        raise ValueError(f"Scores do not align for {protein}")

    folder = ATLAS / protein
    meta = json.loads((folder / "done.json").read_text())
    trajectory = sorted(meta["xtc_files"])[0]
    universe = mda.Universe(str(folder / meta["pdb"]), str(folder / trajectory))
    a, b = pairs.T

    def distances(frame):
        ts = universe.trajectory[frame]
        box = triclinic_vectors(ts.dimensions).astype(float) if ts.dimensions[0] > 1 else None
        positions = ts.positions.astype(float)
        return ts.time, mic_dist(positions[a], positions[b], box)

    origin_time, d0 = distances(10)
    np.testing.assert_allclose(d0, origin_distance, atol=1e-5)
    np.testing.assert_array_equal(distances(20)[1] <= 3.5, one_ns)
    labels = []
    for horizon in horizons:
        time, distance = distances(10 + 10 * horizon)
        if abs(time - origin_time - 1000 * horizon) > 1:
            raise ValueError(f"Unexpected trajectory time for {protein}")
        labels.append(distance <= 3.5)
    logits = np.log(np.clip(score, 1e-6, 1 - 1e-6) / (1 - np.clip(score, 1e-6, 1 - 1e-6)))
    return np.column_stack([static, logits]), np.column_stack(labels).astype(float), score, d0


def distributions(logits, arm):
    center = logits[:, 0].sigmoid()
    off = 1 - center
    if arm == "temporal_rod":
        left_off, left_on, right_off, right_on = logits[:, 1:].sigmoid().T
    else:
        left_off, right_off = logits[:, 1:3].sigmoid().T
        left_on, right_on = left_off, right_off
    left = torch.stack(
        [off * (1 - left_off), center * (1 - left_on), off * left_off, center * left_on], dim=1
    )
    right = torch.stack(
        [off * (1 - right_off), off * right_off, center * (1 - right_on), center * right_on], dim=1
    )
    return center, left, right


def fit_predict(x, y, train, test, arm, seed):
    torch.manual_seed(seed)
    scaler = StandardScaler().fit(x[train])
    a = torch.tensor(scaler.transform(x[train]), dtype=torch.float32)
    b = torch.tensor(y[train], dtype=torch.float32)
    v = torch.tensor(scaler.transform(x[test]), dtype=torch.float32)
    width = {"direct_15": 1, "direct_three": 3, "temporal_rod": 5}[arm]
    model = nn.Sequential(nn.Linear(a.shape[1], 24), nn.SiLU(), nn.Linear(24, width))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    for _ in range(125):
        optimizer.zero_grad()
        logits = model(a)
        center_loss = F.binary_cross_entropy_with_logits(logits[:, 0], b[:, 1])
        loss = center_loss
        if arm == "direct_three":
            loss = center_loss + 0.5 * F.binary_cross_entropy_with_logits(logits[:, 1:], b[:, [0, 2]])
        elif arm == "temporal_rod":
            left_conditional = torch.where(b[:, 1].bool(), logits[:, 2], logits[:, 1])
            right_conditional = torch.where(b[:, 1].bool(), logits[:, 4], logits[:, 3])
            neighbors = torch.stack([left_conditional, right_conditional], dim=1)
            loss = center_loss + 0.5 * F.binary_cross_entropy_with_logits(neighbors, b[:, [0, 2]])
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        logits = model(v)
        if arm == "direct_15":
            return (logits[:, 0].sigmoid().numpy(),)
        center, left, right = distributions(logits, arm)
        torch.testing.assert_close(left[:, 1] + left[:, 3], center)
        torch.testing.assert_close(right[:, 2] + right[:, 3], center)
        return center.numpy(), left.numpy(), right.numpy()


def metrics(y, score):
    return {
        "auprc": float(average_precision_score(y, score)),
        "brier": float(brier_score_loss(y, score)),
        "log_loss": float(log_loss(y, score, labels=[0, 1])),
    }


def evaluate(y, output):
    report = {"at_15ns": metrics(y[:, 1], output[0])}
    if len(output) == 3:
        for name, labels, probabilities in (
            ("14_to_15", y[:, :2], output[1]),
            ("15_to_16", y[:, 1:], output[2]),
        ):
            probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
            states = (2 * labels[:, 0] + labels[:, 1]).astype(int)
            prior_on = labels[:, 0].astype(bool)
            report[name] = {
                "joint_log_loss": float(log_loss(states, probabilities, labels=[0, 1, 2, 3])),
                "state_counts_00_01_10_11": np.bincount(states, minlength=4).tolist(),
                "persistence_given_formed": metrics(
                    labels[prior_on, 1],
                    probabilities[prior_on, 3] / probabilities[prior_on, 2:].sum(axis=1),
                ),
            }
    return report


def main():
    torch.set_num_threads(1)
    panel = list(load_panel())
    x, y, score, d0 = (np.concatenate(parts) for parts in zip(*(row[1:] for row in panel)))
    groups = np.repeat([row[0] for row in panel], [len(row[2]) for row in panel])
    folds = list(GroupKFold(n_splits=5).split(x, groups=groups))
    result = {
        "panel": {row[0]: len(row[2]) for row in panel},
        "formation_rates_14_15_16": y.mean(axis=0).tolist(),
        "folds": [np.unique(groups[test]).tolist() for _, test in folds],
        "t1i2007_1ns": evaluate(y, (score,)),
        "origin_distance": {"at_15ns": {"auprc": float(average_precision_score(y[:, 1], -d0))}},
        "runs": {},
    }
    for seed in (17, 31, 47):
        result["runs"][seed] = {}
        for arm in ("direct_15", "direct_three", "temporal_rod"):
            out = [np.empty(len(y))]
            if arm != "direct_15":
                out += [np.empty((len(y), 4)), np.empty((len(y), 4))]
            for train, test in folds:
                for dest, pred in zip(out, fit_predict(x, y, train, test, arm, seed)):
                    dest[test] = pred
            result["runs"][seed][arm] = evaluate(y, out)
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
