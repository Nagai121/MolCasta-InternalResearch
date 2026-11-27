"""Train from identical starting coordinates with two independent label constructions."""
import json
from concurrent.futures import ThreadPoolExecutor

import MDAnalysis as mda
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import xgboost as xgb

from run_1_to_30ns import evaluate
from train_t3i0001 import ATLAS, PRIOR, extract, frame, roster, score_frames, trajectory_paths
from train_t3i0001_rich import rich_features
from train_target_backbone_static import broadcast, features, residue_index_table
from train_target_boosted import OUT, CENTERS, curve, joint_with_marginals
from train_target_contact_network import dataset, descriptors
from train_target_dense_blend import load_heads
from train_target_local_packing import packing

DEST = OUT / "replicate_teacher"


def replicas(protein):
    local = ATLAS / protein
    if (local / "done.json").is_file():
        meta = json.loads((local / "done.json").read_text())
        paths = [local / name for name in sorted(meta["xtc_files"])]
    else:
        directory = PRIOR / "atlas-workspace" / protein / "sources/ATLAS" / f"{protein}-analysis"
        paths = [next(iter(sorted(directory.glob(f"*R{i}*.xtc"))), None) for i in (1, 2, 3)]
    return paths


def prepare(protein):
    final = DEST / f"{protein}.npz"
    if final.exists():
        with np.load(final) as saved:
            return saved["x"], saved["labels"]
    paths = replicas(protein)
    if len(paths) != 3 or not all(p is not None and p.is_file() for p in paths):
        return None
    pdb, r1 = trajectory_paths(protein)
    if paths[0] != r1:
        raise ValueError(f"First replica mismatch for {protein}")
    extract(protein, "train", output=DEST / "public", origins=(0,))
    rich_features(protein, "train", previous=DEST / "public", destination=DEST, origins=(0,))
    with np.load(DEST / "data/train" / f"{protein}.npz") as base:
        x, y, pairs = base["x"], base["y"], base["pairs"]
    u = mda.Universe(str(pdb), str(r1))
    time, origin, box = frame(u, 0)
    labels = [y]
    for candidate in paths[1:]:
        replica = mda.Universe(str(pdb), str(candidate))
        other_time, other_origin, other_box = frame(replica, 0)
        if abs(other_time-time) > 0.1 or not np.array_equal(other_origin, origin):
            return None
        if not np.array_equal(box, other_box):
            return None
        labels.append(score_frames(replica, 0, pairs))
    ids, residues = residue_index_table(u)
    x = np.column_stack((
        x, features(u, 0, ids, residues, pairs),
        packing(u, 0, pairs, u.atoms.elements, u.atoms.resindices),
        descriptors(u, 0, ids, pairs),
    )).astype(np.float32)
    labels = np.stack(labels, axis=1)
    assert np.isfinite(x).all() and x.shape[1] == 708
    np.savez_compressed(final, x=x, labels=labels)
    return x, labels


def main():
    split = roster()
    for path in (DEST / "public/data/train", DEST / "data/train"):
        path.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=4) as pool:
        extra = dict(zip(split["train"], pool.map(prepare, split["train"]), strict=True))
    keep = {p: rows for p, rows in extra.items() if rows is not None}
    extra_x = np.concatenate([v[0] for v in keep.values()])
    labels = np.concatenate([v[1] for v in keep.values()])
    print("identical-origin teacher", len(keep), extra_x.shape, flush=True)
    train, val, test = (dataset(name, split[name]) for name in ("train", "val", "test"))
    full_x = np.concatenate((train[0], extra_x))
    normal = train[1].mean(axis=1)
    reference = xgb.Booster()
    reference.load_model(OUT / "network_full8.json")
    reference.set_param({"device": "cpu"})
    models = {"no_frame0": reference}
    val_metrics = {"no_frame0": evaluate(
        val[1], broadcast(reference.inplace_predict(val[0])), val[2]
    )["mean"]}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for replicas_used in (1, 3):
        teacher = labels[:, :replicas_used].mean(axis=(1, 2))
        target = np.concatenate((normal, teacher)).astype(np.float32)
        for scale in (1, 4):
            weights = np.ones(len(full_x), dtype=np.float32)
            weights[len(normal):] *= scale
            name = f"r{replicas_used}_weight{scale}"
            booster = xgb.train({
                "objective": "binary:logistic", "tree_method": "hist", "device": device,
                "eta": 0.06, "max_depth": 8, "min_child_weight": 8, "subsample": 0.8,
                "colsample_bytree": 0.8, "lambda": 5, "nthread": 4,
            }, xgb.QuantileDMatrix(full_x, target, weight=weights), num_boost_round=300)
            booster.set_param({"device": "cpu"})
            booster.save_model(DEST / f"{name}.json")
            models[name] = booster
            val_metrics[name] = evaluate(val[1], broadcast(booster.inplace_predict(val[0])), val[2])["mean"]
            print(name, val_metrics[name], flush=True)
    best = max(val_metrics, key=lambda k: val_metrics[k]["auprc"])
    p = broadcast(models[best].inplace_predict(test[0]))
    heads = load_heads("dense_static_relation", len(CENTERS))
    both = curve(np.column_stack([m.inplace_predict(test[0][:, :290]) for m in heads]), np.arange(1, 30))
    j = joint_with_marginals(p, both)
    np.testing.assert_allclose(j.sum(-1), 1, atol=1e-6)
    np.testing.assert_allclose(j[..., 2:].sum(-1), p[:, :-1], atol=1e-6)
    np.testing.assert_allclose(j[..., 1]+j[..., 3], p[:, 1:], atol=1e-6)
    result = {"identical_origin_training_pdbs": list(keep), "new_candidates": len(extra_x),
              "validation": val_metrics, "selected": best, "test": evaluate(test[1], p, test[2], j)}
    (DEST / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(DEST / "predictions.npz", groups=test[2], p_formed=p, p_states=j)
    print(best, result["test"]["mean"], flush=True)


if __name__ == "__main__":
    main()
