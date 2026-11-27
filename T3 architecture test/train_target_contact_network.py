"""Static nonlocal contact-network descriptors for ROD candidate pairs."""
import json
from concurrent.futures import ThreadPoolExecutor

import MDAnalysis as mda
from MDAnalysis.lib.distances import distance_array
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import xgboost as xgb

from run_1_to_30ns import evaluate
from train_t3i0001 import roster, trajectory_paths
from train_target_backbone_static import DEST as BACKBONE, broadcast, residue_index_table
from train_target_boosted import CENTERS, OUT, curve, fit, joint_with_marginals
from train_target_dense_blend import load_heads
from train_target_dense_static import ORIGINS
from train_target_graph_static import load_groups
from train_target_local_packing import DEST as PACKING

DEST = OUT / "contact_network"


def descriptors(universe, origin, residue_ids, pairs):
    ts = universe.trajectory[origin]
    ca = residue_ids[:, 1]
    indices = np.flatnonzero(ca >= 0)
    lookup = np.full(len(ca), -1, dtype=int)
    lookup[indices] = np.arange(len(indices))
    residue = universe.atoms.resindices[pairs]
    pair = lookup[residue]
    valid = (pair >= 0).all(axis=1)
    a, b = np.maximum(pair, 0).T
    pos = ts.positions[ca[indices]]
    d = distance_array(pos, pos, box=ts.dimensions)
    fields = [valid, d[a,b], np.abs(residue[:, 0] - residue[:, 1])]
    for radius in (7.5, 10.5):
        w = np.exp(-(d/radius)**2) * (d <= radius)
        np.fill_diagonal(w, 0)
        degree = w.sum(axis=1)
        normalization = np.sqrt(np.maximum(degree, 1e-8))
        sym = w / normalization[:, None] / normalization[None, :]
        eigenvalues, vectors = np.linalg.eigh(np.diag(degree) - w)
        for regularization in (0.1, 0.5, 2.0):
            # The positive regularizer bounds components with no connecting edge.
            vec = vectors / np.sqrt(eigenvalues.clip(0) + regularization)
            coupling = np.einsum("ij,ij->i", vec[a], vec[b])
            aa = np.einsum("ij,ij->i", vec[a], vec[a])
            bb = np.einsum("ij,ij->i", vec[b], vec[b])
            fields.extend((aa, bb, aa+bb-2*coupling, coupling / np.sqrt(aa*bb)))
        step2 = sym @ sym
        step3 = step2 @ sym
        fields.extend((degree[a], degree[b], sym[a,b], step2[a,b], step3[a,b],
                       np.diag(step2)[a], np.diag(step2)[b]))
    out = np.column_stack(fields).astype(np.float32)
    out[~valid, 1:] = 0
    assert np.isfinite(out).all()
    return out


def dataset(group, proteins):
    groups = load_groups(group, proteins)
    per_protein = {p: [r for r in groups if r[3] == p] for p in proteins}
    origins = ORIGINS if group == "train" else ((10, 300) if group == "val" else (10,))
    def one(protein):
        rows = per_protein[protein]
        path = DEST / f"{protein}_{group}.npz"
        if path.exists():
            with np.load(path) as data:
                extra = data["x"]
        else:
            pdb, xtc = trajectory_paths(protein)
            universe = mda.Universe(str(pdb), str(xtc))
            residue_ids, _ = residue_index_table(universe)
            extra = np.concatenate([descriptors(universe, origin, residue_ids, row[2])
                                    for origin, row in zip(origins, rows, strict=True)])
            np.savez_compressed(path, x=extra)
        with (np.load(BACKBONE / f"{protein}_{group}.npz") as backbone,
              np.load(PACKING / f"{protein}_{group}.npz") as packing):
            features = np.column_stack((np.concatenate([r[0] for r in rows]),
                                        backbone["x"], packing["x"], extra))
        outcome = np.concatenate([row[1] for row in rows])
        assert len(features) == len(outcome)
        return features, outcome, np.repeat(protein, len(outcome))
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=4) as pool:
        return tuple(np.concatenate(parts) for parts in zip(*pool.map(one, proteins)))


def main():
    DEST.mkdir(exist_ok=True)
    split = roster()
    train, val, test = (dataset(s, split[s]) for s in ("train", "val", "test"))
    print("static features", train[0].shape, flush=True)
    base = xgb.Booster()
    base.load_model(OUT / "packing_all8.json")
    base.set_param({"device": "cpu"})
    choices = {"packing": (base, slice(0, 667))}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for name, depth, cols in (
        ("network_full6", 6, slice(None)), ("network_full8", 8, slice(None)),
        ("network_public", 6, np.r_[0:20, 667:train[0].shape[1]]),
    ):
        model = fit(train[0][:, cols], train[1].mean(1), depth, device, name)
        model.set_param({"device": "cpu"})
        choices[name] = (model, cols)
        print(name, flush=True)

    trials = {
        name: evaluate(val[1], broadcast(m.inplace_predict(val[0][:, cols])), val[2])["mean"]
        for name, (m, cols) in choices.items()
    }
    selected = max(trials, key=lambda name: trials[name]["auprc"])
    m, cols = choices[selected]
    p = broadcast(m.inplace_predict(test[0][:, cols]))
    relation = load_heads("dense_static_relation", len(CENTERS))
    both = curve(np.column_stack([m.inplace_predict(test[0][:, :290]) for m in relation]), np.arange(1, 30))
    j = joint_with_marginals(p, both)
    np.testing.assert_allclose(j.sum(-1), 1, atol=1e-6)
    np.testing.assert_allclose(j[..., 2:].sum(-1), p[:, :-1], atol=1e-6)
    np.testing.assert_allclose(j[..., 1] + j[..., 3], p[:, 1:], atol=1e-6)
    report = {"selected": selected, "validation": trials, "test": evaluate(test[1], p, test[2], j)}
    (DEST / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(DEST / "predictions.npz", groups=test[2], p_formed=p, p_states=j)
    print(selected, trials, report["test"]["mean"], flush=True)


if __name__ == "__main__":
    main()
