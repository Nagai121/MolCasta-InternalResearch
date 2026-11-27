"""Train and select T3I0001 from static features and archived ATLAS labels."""
import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import torch
from MDAnalysis.lib.mdamath import triclinic_vectors
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from run_1_to_30ns import HORIZONS, Readout, evaluate, export_selection
from run_probe import ATLAS, E05, HERE, M01
from extract_e01_e02 import compute_public_features, mic_dist, parse_topology

OUTPUT = HERE / "T3I0001"
PRIOR = HERE.parent.parent / "MIniTopol prior reserch"
PANEL_FILES = ("volume_128_training_panel", "ap10_volume_144_training_panel",
               "ap10_volume_176_training_panel")
TRIALS = (
    ("edge24", "edge_rod", 24, 0.5),
    ("edge64", "edge_rod", 64, 0.5),
    ("smooth64", "smooth_edge_rod", 64, 0.5),
    ("smooth64_joint_light", "smooth_edge_rod", 64, 0.15),
    ("independent64", "independent", 64, 0.0),
)
SEEDS = (17, 31)


def roster():
    sources = PRIOR / "runs/hb_single_structure"
    test = list(json.loads((HERE / "results_1_to_30ns.json").read_text())["panel"])
    test_ids = {protein.split("_")[0] for protein in test}
    pool = {}
    for name in PANEL_FILES:
        for protein in json.loads((sources / f"{name}.json").read_text(encoding="utf-8"))["proteins"]:
            pdb_id = protein.split("_")[0]
            if pdb_id not in test_ids:
                pool.setdefault(pdb_id, protein)
    ordered = sorted(pool.values(), key=lambda p: hashlib.sha256(p.split("_")[0].encode()).digest())
    split = {
        "train": [p for i, p in enumerate(ordered) if i % 5 != 0],
        "val": [p for i, p in enumerate(ordered) if i % 5 == 0],
        "test": test,
    }
    pdb_sets = [{p.split("_")[0] for p in proteins} for proteins in split.values()]
    assert sum(map(len, pdb_sets)) == len(set.union(*pdb_sets))
    return split


def trajectory_paths(protein):
    local = ATLAS / protein
    if (local / "done.json").is_file():
        meta = json.loads((local / "done.json").read_text())
        return local / meta["pdb"], local / sorted(meta["xtc_files"])[0]
    archived = PRIOR / "atlas-workspace" / protein / "sources/ATLAS" / f"{protein}-analysis"
    return next(iter(sorted(archived.glob("*.pdb")))), next(iter(sorted(archived.glob("*R1*.xtc"))))


def frame(universe, index):
    ts = universe.trajectory[index]
    box = (
        triclinic_vectors(ts.dimensions).astype(float)
        if ts.dimensions is not None and ts.dimensions[0] > 1
        else None
    )
    return ts.time, ts.positions.astype(float), box


def score_frames(universe, origin, pairs):
    time, _, _ = frame(universe, origin)
    a, b = pairs.T
    labels = []
    for ns in HORIZONS:
        future, pos, box = frame(universe, origin + ns * 10)
        if abs(future - time - ns * 1000) > 1:
            raise ValueError("Trajectory does not have the expected 100 ps spacing")
        labels.append(mic_dist(pos[a], pos[b], box) <= 3.5)
    return np.column_stack(labels)


def extract(protein, split, output=OUTPUT, origins=(10, 300), source=None):
    path = output / "data" / split / f"{protein}.npz"
    if path.exists():
        return
    pdb, trajectory = source or trajectory_paths(protein)
    universe = mda.Universe(str(pdb), str(trajectory))
    if split == "test":
        name = f"{protein}.npz"
        with (
            np.load(E05 / "cache_real" / name) as real,
            np.load(E05 / "cache_gbn2" / name) as gbn2,
            np.load(E05 / "cache_mdgen" / name) as mdgen,
        ):
            valid = gbn2["hb_form_valid"].astype(bool) & mdgen["hb_form_valid"].astype(bool)
            features, pairs = real["hb_form_X"][valid], real["hb_form_pair"][valid]
            labels = score_frames(universe, 10, pairs)
            np.testing.assert_array_equal(labels[:, 0], real["hb_form_y"][valid, 0])
    else:
        topology = parse_topology(pdb)
        donors, donor_residue = topology["donors"][:, :2].T
        acceptors, acceptor_residue = topology["acceptors"][:, :2].T
        batches = []
        for origin in origins:
            _, pos, box = frame(universe, origin)
            distances = mic_dist(pos[donors[:, None]], pos[acceptors[None, :]], box)
            i, j = np.where((distances > 3.5) & (distances <= 6)
                            & (donor_residue[:, None] != acceptor_residue[None, :]))
            features = compute_public_features(pos, box, topology, i, j, distances, include_k302=False)
            pairs = np.column_stack((donors[i], acceptors[j]))
            batches.append((features, pairs, score_frames(universe, origin, pairs)))
        features, pairs, labels = (np.concatenate(parts) for parts in zip(*batches))
    if not np.isfinite(features).all() or not len(labels):
        raise ValueError(f"Invalid candidate cache for {protein}")
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, x=features.astype("float32"), y=labels, pairs=pairs)
    temp.replace(path)


def read_split(split, proteins):
    x, y, groups = [], [], []
    for protein in proteins:
        with np.load(OUTPUT / "data" / split / f"{protein}.npz") as arrays:
            x.append(arrays["x"])
            y.append(arrays["y"])
            groups.extend([protein] * len(y[-1]))
    return np.concatenate(x), np.concatenate(y), np.asarray(groups)


def new_model(arm, width, feature_count=20):
    model = Readout(feature_count, arm)
    model.encoder = nn.Sequential(
        nn.Linear(feature_count, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
    )
    model.times = nn.Linear(width, model.times.out_features)
    if arm != "independent":
        model.edges = nn.Linear(width, model.edges.out_features)
    return model


def predict(model, x, scaler, device):
    model.eval()
    with torch.no_grad():
        batch = torch.as_tensor(scaler.transform(x), dtype=torch.float32, device=device)
        logits, joint = model(batch, None)
        prob = logits.sigmoid()
        torch.testing.assert_close(joint.sum(-1), torch.ones_like(joint[..., 0]))
        torch.testing.assert_close(joint[..., 2:].sum(-1), prob[:, :-1])
        torch.testing.assert_close(joint[..., 1] + joint[..., 3], prob[:, 1:])
        return prob.cpu().numpy(), joint.cpu().numpy()


def train_trial(config, seed, train, val, scaler, device):
    name, arm, width, joint_weight = config
    torch.manual_seed(seed)
    model = new_model(arm, width).to(device)
    x = torch.as_tensor(scaler.transform(train[0]), device=device)
    y = torch.as_tensor(train[1], dtype=torch.float32, device=device)
    states = (2 * y[:, :-1] + y[:, 1:]).long()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.001)
    for _ in range(20):
        model.train()
        for ix in torch.randperm(len(y), device=device).split(1024):
            optimizer.zero_grad()
            logits, joint = model(x[ix], None)
            loss = F.binary_cross_entropy_with_logits(logits, y[ix])
            if joint_weight:
                observed = joint.gather(-1, states[ix, :, None])[..., 0]
                loss = loss - joint_weight * observed.clamp_min(1e-7).log().mean()
            loss.backward()
            optimizer.step()
    p, j = predict(model, val[0], scaler, device)
    metrics = evaluate(val[1], p, val[2], j)
    print(name, seed, metrics["mean"], flush=True)
    return metrics, {key: value.cpu() for key, value in model.state_dict().items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = roster()
    started = time.perf_counter()
    for group, proteins in split.items():
        (OUTPUT / "data" / group).mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(lambda protein: extract(protein, group), proteins))
        print(group, len(proteins), "prepared", round(time.perf_counter() - started, 1), flush=True)
    if args.prepare_only:
        return
    train, val = (read_split(group, split[group]) for group in ("train", "val"))
    scaler = StandardScaler().fit(train[0])
    trials = {}
    weights = {}
    for config in TRIALS:
        name = config[0]
        trials[name], weights[name] = {}, []
        for seed in SEEDS:
            metrics, checkpoint = train_trial(config, seed, train, val, scaler, device)
            trials[name][seed] = metrics
            weights[name].append(checkpoint)
    # Candidate selection is the primary task. The independent arm is a control.
    best = max(
        (config for config in TRIALS if config[1] != "independent"),
        key=lambda config: (
            np.mean([m["mean"]["auprc"] for m in trials[config[0]].values()]),
            -np.mean([m["mean"]["joint_log_loss"] for m in trials[config[0]].values()]),
        ),
    )
    name, arm, width, _ = best
    checkpoint_file = OUTPUT / "T3I0001.pt"
    torch.save({
        "model_id": "T3I0001", "config": best, "horizons": HORIZONS, "seeds": SEEDS,
        "weights": weights[name], "feature_mean": scaler.mean_.tolist(),
        "feature_scale": scaler.scale_.tolist(),
    }, checkpoint_file)

    # Check the exported weights, then score just the selected model on the final panel.
    restored = torch.load(checkpoint_file, weights_only=True)
    test = read_split("test", split["test"])
    predictions = []
    for state in restored["weights"]:
        model = new_model(arm, width).to(device)
        model.load_state_dict(state)
        predictions.append(predict(model, test[0], scaler, device))
    p, j = (np.mean(parts, axis=0) for parts in zip(*predictions))
    final = evaluate(test[1], p, test[2], j)
    baseline = json.loads((HERE / "results_1_to_30ns.json").read_text())["frozen_t1i2007"]
    result = {
        "model_id": "T3I0001", "chosen_config": best, "device": str(device), "split": split,
        "origins_frames": {"train": [10, 300], "val": [10, 300], "test": [10]},
        "counts": {"train": len(train[0]), "val": len(val[0]), "test": len(test[0])},
        "validation": trials, "test": final, "frozen_reference_test": baseline,
    }
    (OUTPUT / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    selections = {}
    export_selection(selections, "T3I0001", test[2], p, j)
    (OUTPUT / "selected_candidates.json").write_text(json.dumps(selections) + "\n", encoding="utf-8")
    print("T3I0001", name, final["mean"], "frozen", baseline["mean"], flush=True)


if __name__ == "__main__":
    main()
