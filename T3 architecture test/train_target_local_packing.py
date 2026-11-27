"""Fit static ROD selectors with pair-centered atomic packing descriptors."""
import json
from concurrent.futures import ThreadPoolExecutor

import MDAnalysis as mda
from MDAnalysis.lib.distances import capped_distance
import numpy as np
import torch
import xgboost as xgb

from run_1_to_30ns import evaluate
from train_t3i0001 import roster, trajectory_paths
from train_target_backbone_static import DEST as BACKBONE, broadcast, reduce
from train_target_boosted import CENTERS, OUT, curve, fit, joint_with_marginals
from train_target_dense_blend import load_heads
from train_target_dense_static import ORIGINS
from train_target_graph_static import load_groups

DEST = OUT / "local_packing"


def packing(universe, origin, pairs, elements, residue):
    ts = universe.trajectory[origin]
    positions, box = ts.positions, ts.dimensions
    a, b = pairs.T
    edge = reduce(positions[b] - positions[a], box)
    midpoint = positions[a] + 0.5 * edge
    unit = edge / np.linalg.norm(edge, axis=1, keepdims=True)
    indices, distance = capped_distance(midpoint, positions, max_cutoff=6.0, box=box)
    p, atom = indices.T
    keep = (atom != a[p]) & (atom != b[p])
    p, atom, distance = p[keep], atom[keep], distance[keep]
    delta = reduce(positions[atom] - midpoint[p], box)
    projection = (delta * unit[p]).sum(axis=1)
    radial = np.sqrt(np.maximum(0, distance**2-projection**2))
    external = (residue[atom] != residue[a[p]]) & (residue[atom] != residue[b[p]])
    types = (
        np.ones(len(atom), dtype=bool), np.isin(elements[atom], ("N", "O", "S")),
        elements[atom] == "C", elements[atom] == "H",
    )
    zones = (projection < -1, np.abs(projection) <= 1, projection > 1)
    blocks = []
    for region in zones:
        for dtype in types:
            eligible = region & dtype
            for cutoff in (1.75, 3.0, 4.5):
                mask = eligible & (radial <= cutoff)
                blocks.append(np.log1p(np.bincount(p[mask], minlength=len(pairs))))
                weights = np.exp(-0.5*distance[mask])
                outer = external[mask]
                blocks.append(np.bincount(p[mask][outer], weights=weights[outer], minlength=len(pairs)))
            nearest = np.full(len(pairs), 6.01)
            np.minimum.at(nearest, p[eligible], distance[eligible])
            blocks.append(nearest)
    return np.column_stack(blocks).astype("float32")


def dataset(group, proteins):
    groups = load_groups(group, proteins)
    samples = {p: [r for r in groups if r[3] == p] for p in proteins}
    origins = ORIGINS if group == "train" else ((10, 300) if group == "val" else (10,))

    def one(protein):
        rows = samples[protein]
        path = DEST / f"{protein}_{group}.npz"
        if path.exists():
            with np.load(path) as cache:
                values = cache["x"]
        else:
            pdb, xtc = trajectory_paths(protein)
            universe = mda.Universe(str(pdb), str(xtc))
            values = np.concatenate([
                packing(universe, time, row[2], universe.atoms.elements, universe.atoms.resindices)
                for time, row in zip(origins, rows, strict=True)
            ])
            np.savez_compressed(path, x=values)
        with np.load(BACKBONE / f"{protein}_{group}.npz") as aux:
            x = np.column_stack((np.concatenate([r[0] for r in rows]), aux["x"], values))
        y = np.concatenate([r[1] for r in rows])
        assert len(y) == len(x) and np.isfinite(values).all()
        return x, y, np.repeat(protein, len(y))

    with ThreadPoolExecutor(max_workers=4) as pool:
        return tuple(np.concatenate(parts) for parts in zip(*pool.map(one, proteins)))


def main():
    DEST.mkdir(exist_ok=True)
    split = roster()
    train, val, test = (dataset(group, split[group]) for group in ("train", "val", "test"))
    print("static inputs", train[0].shape, flush=True)
    reference = xgb.Booster()
    reference.load_model(OUT / "backbone_full8.json")
    reference.set_param({"device": "cpu"})
    models = {"backbone": (reference, slice(0, 583))}
    trials = {}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for name, cols, depth in (
        ("all6", slice(None), 6), ("all8", slice(None), 8),
        ("public_packing6", np.r_[0:20, 583:train[0].shape[1]], 6),
    ):
        model = fit(train[0][:, cols], train[1].mean(axis=1), depth, device, f"packing_{name}")
        model.set_param({"device": "cpu"})
        models[name] = (model, cols)
        print(name, flush=True)
    for name, (model, cols) in models.items():
        p = broadcast(model.inplace_predict(val[0][:, cols]))
        trials[name] = evaluate(val[1], p, val[2])["mean"]
    best = max(trials, key=lambda name: trials[name]["auprc"])
    model, cols = models[best]
    p = broadcast(model.inplace_predict(test[0][:, cols]))
    relations = load_heads("dense_static_relation", len(CENTERS))
    both = curve(np.column_stack([m.inplace_predict(test[0][:, :290]) for m in relations]), np.arange(1, 30))
    j = joint_with_marginals(p, both)
    np.testing.assert_allclose(j.sum(-1), 1, atol=1e-6)
    np.testing.assert_allclose(j[..., 2:].sum(-1), p[:, :-1], atol=1e-6)
    np.testing.assert_allclose(j[..., 1] + j[..., 3], p[:, 1:], atol=1e-6)
    report = {"selected": best, "validation": trials, "test": evaluate(test[1], p, test[2], j)}
    (DEST / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(DEST / "predictions.npz", groups=test[2], p_formed=p, p_states=j)
    print(best, trials, report["test"]["mean"], flush=True)


if __name__ == "__main__":
    main()
