"""Rerun T3 with T2's origin geometry and a controlled temporal-head comparison."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from run_1_to_30ns import HORIZONS, Readout, evaluate
from train_t3i0001 import (
    HERE, OUTPUT as PREVIOUS, PRIOR, frame, mic_dist, parse_topology, predict, roster, trajectory_paths,
)

sys.path.insert(0, str(PRIOR))
sys.path.insert(0, str(Path(r"D:\MiniTopol readerテスト\release-integration\MiniTopol\src")))
from tseries.data import cell, frame as rod_frame, topology
from tseries.hb_explicit_context import add_explicit_context
from tseries.hb_explicit_hydrogen import explicit_geometry, geometric_hydrogens, geometric_neighborhood
from tseries.hb_local_geometry import origin_features
from tseries.hb_preprocessing_mechanics import response
from tseries.hb_preprocessing_search import competition, frame as corridor_features

DEST = HERE / "T3I0001_rich"
WIDTH = 64
SEEDS = (17, 31)
ARMS = ("static20_direct", "rich_direct", "rich_frozen_relation", "rich_joint")


def rich_features(protein, split, previous=PREVIOUS, destination=DEST, origins=(10, 300),
                  source=None, test_origin=10):
    filename = f"{protein}.npz"
    target = destination / "data" / split / filename
    if target.exists():
        return
    with np.load(previous / "data" / split / filename) as data:
        pairs, static, labels = (data[k] for k in ("pairs", "x", "y"))
    pdb, trajectory = source or trajectory_paths(protein)
    universe = mda.Universe(str(pdb), str(trajectory))
    raw_atoms = universe.atoms
    source = np.array([
        a.index for a in raw_atoms if not a.name.startswith("H") and not a.name[0].isdigit()
    ], dtype=np.intp)
    heavy = raw_atoms[source]
    atoms = {
        "name": heavy.names, "residue_name": heavy.resnames,
        "residue_index": heavy.resindices, "element": heavy.elements,
    }
    topo = topology(atoms)
    anchors = np.arange(len(source))
    anchors[topo[2][9]] = topo[2][12]
    neighborhood = geometric_neighborhood(universe, source)
    offset = 0
    rows = []
    keep = []
    input_origins = (test_origin,) if split == "test" else origins
    public_topo = parse_topology(pdb) if split != "test" else None
    for origin in input_origins:
        _, raw, box = frame(universe, origin)
        position = raw[source].astype(np.float32)
        box = cell(box) if box is not None else np.full(3, 200, dtype=np.float32)
        pair, base, _, _ = rod_frame(position, box, topo, 6.001)
        attached = geometric_hydrogens(position, raw, box, neighborhood)
        explicit = explicit_geometry(position, raw, box, pair, anchors, attached)
        part = {"pair": pair, "explicit": explicit, "ends": np.array([len(pair)])}
        add_explicit_context(part)
        rich = np.column_stack((
            base, origin_features(position, box, pair, base, topo),
            part["explicit_context"], competition(part),
            corridor_features(position, box, pair, atoms), response(position, box, pair, atoms),
        ))
        raw_pair = source[pair[:, :2].astype(np.intp)]
        lookup = {tuple(ab): i for i, ab in enumerate(raw_pair)}
        if split == "test":
            end = len(pairs)
        else:
            # Recreate this origin's E05 candidate count to split the cached rows.
            donors, dr = public_topo["donors"][:, :2].T
            acceptors, ar = public_topo["acceptors"][:, :2].T
            _, _, public_box = frame(universe, origin)
            distance = mic_dist(raw[donors[:, None]], raw[acceptors[None, :]], public_box)
            end = offset + np.count_nonzero((distance > 3.5) & (distance <= 6)
                                            & (dr[:, None] != ar[None, :]))
        local = np.array([lookup.get(tuple(ab), -1) for ab in pairs[offset:end]])
        # Borderline and chemistry-screen differences are tracked and shared by all arms.
        matched = local >= 0
        if not np.allclose(pair[local[matched], 2], static[offset:end][matched, 0], atol=0.01):
            raise ValueError(f"Distance alignment failed for {protein} frame {origin}")
        keep.extend((offset + np.flatnonzero(matched)).tolist())
        rows.append(rich[local[matched]])
        offset = end
    assert offset == len(pairs)
    if not len(keep):
        raise ValueError(f"No aligned rows for {protein}")
    extras = np.concatenate(rows)
    assert np.isfinite(extras).all()
    np.savez_compressed(
        target, x=np.column_stack((static[keep], extras)).astype("float32"),
        y=labels[keep], pairs=pairs[keep], candidate_index=keep, original_count=len(pairs),
    )


def dataset(group, proteins):
    rows = []
    for protein in proteins:
        with np.load(DEST / "data" / group / f"{protein}.npz") as data:
            x, y = data["x"], data["y"]
            rows.append((x, y, np.repeat(protein, len(y)), data["candidate_index"], int(data["original_count"])))
    x, y, groups, _, original = zip(*rows)
    return (np.concatenate(x), np.concatenate(y), np.concatenate(groups)), sum(original)


def make_model(size, arm):
    model = Readout(size, arm)
    model.encoder = nn.Sequential(nn.Linear(size, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH), nn.SiLU())
    model.times = nn.Linear(WIDTH, model.times.out_features)
    if arm != "independent":
        model.edges = nn.Linear(WIDTH, model.edges.out_features)
    return model


def fit(model, tensors, epochs, regime):
    x, y = tensors
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                  lr=0.002 if regime == "direct" else 0.001, weight_decay=0.001)
    states = (2 * y[:, :-1] + y[:, 1:]).long()
    for _ in range(epochs):
        model.train()
        for ix in torch.randperm(len(y), device=y.device).split(1024):
            optimizer.zero_grad()
            logits, joint = model(x[ix], None)
            loss = F.binary_cross_entropy_with_logits(logits, y[ix])
            if regime in ("frozen", "joint"):
                nll = -joint.gather(-1, states[ix, :, None]).clamp_min(1e-7).log().mean()
                loss = nll if regime == "frozen" else loss + 0.15 * nll
            loss.backward()
            optimizer.step()


def produce_candidates(groups, p, j):
    output = {}
    for protein in np.unique(groups):
        with np.load(DEST / "data/test" / f"{protein}.npz") as data:
            pairs = data["pairs"]
        local = p[groups == protein]
        edges = j[groups == protein]
        output[protein] = {
            ns: [
                {"atom_pair": pairs[idx].tolist(), "p_formed": float(local[idx, i]),
                 "next_p_00_01_10_11": edges[idx, i].clip(0).tolist() if i < 29 else None}
                for idx in np.argsort(-local[:, i], kind="stable")[:10]
            ]
            for i, ns in enumerate(HORIZONS)
        }
    return output


def main():
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = roster()
    data = {}
    original = {}
    for group, proteins in split.items():
        (DEST / "data" / group).mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(lambda p: rich_features(p, group), proteins))
        data[group], original[group] = dataset(group, proteins)
        print(group, data[group][0].shape, "of", original[group], flush=True)

    train, val, test = (data[group] for group in ("train", "val", "test"))
    scalers = {size: StandardScaler().fit(train[0][:, :size]) for size in (20, train[0].shape[1])}
    models = {arm: [] for arm in ARMS}
    val_predictions = {arm: [] for arm in ARMS}
    for seed in SEEDS:
        for arm in ARMS[:2]:
            torch.manual_seed(seed)
            size = 20 if arm == "static20_direct" else train[0].shape[1]
            scaler = scalers[size]
            tensors = (torch.as_tensor(scaler.transform(train[0][:, :size]), device=device),
                       torch.as_tensor(train[1], dtype=torch.float32, device=device))
            model = make_model(size, "smooth_edge_rod").to(device)
            fit(model, tensors, 30, "direct")
            if arm == "static20_direct":
                torch.manual_seed(seed + 201)
                fit(model, tensors, 10, "direct_matched")
                models[arm].append(model)
                continue

            # Direct and joint see the same batches and selector update budget.
            joint = make_model(size, "smooth_edge_rod").to(device)
            joint.load_state_dict(model.state_dict())
            for branch, variant, regime in (
                ("rich_direct", model, "direct_matched"),
                ("rich_joint", joint, "joint"),
            ):
                torch.manual_seed(seed + 201)
                fit(variant, tensors, 10, regime)
                models[branch].append(variant)
            frozen = make_model(size, "smooth_edge_rod").to(device)
            frozen.load_state_dict(model.state_dict())
            frozen.encoder.requires_grad_(False)
            frozen.times.requires_grad_(False)
            torch.manual_seed(seed + 301)
            fit(frozen, tensors, 10, "frozen")
            models["rich_frozen_relation"].append(frozen)

        for arm in ARMS:
            model = models[arm][-1]
            size = model.encoder[0].in_features
            p, j = predict(model, val[0][:, :size], scalers[size], device)
            if arm in ARMS[:2]:
                j = independent_joint(p)
            val_predictions[arm].append((p, j))
            print(seed, arm, evaluate(val[1], p, val[2], j)["mean"], flush=True)
    val_results = {}
    for arm in ARMS:
        p, groups, j = score_args(val_predictions[arm], val[2])
        val_results[arm] = evaluate(val[1], p, groups, independent_joint(p) if arm in ARMS[:2] else j)
    chosen = min(ARMS[1:], key=lambda arm: (
        val_results[arm]["mean"]["review_at_80"],
        -val_results[arm]["mean"]["auprc"],
        val_results[arm]["mean"]["joint_log_loss"],
    ))
    selected = models[chosen]
    size = selected[0].encoder[0].in_features
    scaler = scalers[size]
    torch.save({
        "model_id": "T3I0001_rich", "arm": chosen, "horizons": HORIZONS,
        "weights": [model.cpu().state_dict() for model in selected],
        "feature_mean": scaler.mean_.tolist(), "feature_scale": scaler.scale_.tolist(),
        "width": WIDTH, "feature_count": size,
    }, DEST / "T3I0001_rich.pt")

    final = {}
    for arm in ARMS:
        size = models[arm][0].encoder[0].in_features
        outputs = [predict(model.to(device), test[0][:, :size], scalers[size], device) for model in models[arm]]
        p, groups, j = score_args(outputs, test[2])
        if arm in ARMS[:2]:
            j = independent_joint(p)
        final[arm] = evaluate(test[1], p, groups, j)
        if arm == chosen:
            (DEST / "selected_candidates.json").write_text(
                json.dumps(produce_candidates(groups, p, j)) + "\n", encoding="utf-8"
            )
    result = {
        "validation_choice": chosen, "split": split, "seeds": SEEDS, "device": str(device),
        "candidate_counts": {
            group: {"matched": len(data[group][0]), "original": original[group]} for group in split
        },
        "validation": val_results, "test": final,
    }
    (DEST / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("selected", chosen, final[chosen]["mean"], flush=True)


def independent_joint(p):
    left, right = p[:, :-1], p[:, 1:]
    return np.stack(((1-left)*(1-right), (1-left)*right, left*(1-right), left*right), axis=-1)


def score_args(outputs, groups):
    p, j = (np.mean(items, axis=0) for items in zip(*outputs))
    return p, groups, j


if __name__ == "__main__":
    main()
