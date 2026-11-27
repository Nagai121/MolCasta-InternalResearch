"""Augment static training with archived R2/R3 structures from the same training PDBs."""
import json
from concurrent.futures import ThreadPoolExecutor

import MDAnalysis as mda
import numpy as np
from threadpoolctl import threadpool_limits
import torch
import xgboost as xgb

from run_1_to_30ns import evaluate
from train_t3i0001 import extract, roster, trajectory_paths
from train_t3i0001_rich import rich_features
from train_target_backbone_static import broadcast, features, residue_index_table
from train_target_boosted import OUT, CENTERS, curve, joint_with_marginals
from train_target_contact_network import dataset, descriptors
from train_target_dense_blend import load_heads
from train_target_local_packing import packing
from train_target_replicate_teacher import replicas

DEST = OUT / "replica_augmentation"
ORIGIN = 300


def collect(protein):
    pdb, _ = trajectory_paths(protein)
    paths = replicas(protein)
    results = []
    for index, path in enumerate(paths[1:], start=2):
        if path is None or not path.exists():
            continue
        dest = DEST / f"r{index}"
        final = dest / f"{protein}.npz"
        if final.exists():
            with np.load(final) as cache:
                results.append((cache["x"], cache["y"]))
            continue
        source = (pdb, path)
        extract(protein, "train", output=dest / "public", origins=(ORIGIN,), source=source)
        rich_features(protein, "train", previous=dest / "public", destination=dest,
                      origins=(ORIGIN,), source=source)
        with np.load(dest / "data/train" / f"{protein}.npz") as arrays:
            x, pairs, y = arrays["x"], arrays["pairs"], arrays["y"]
            if len(y) != int(arrays["original_count"]):
                raise ValueError(f"Unmatched ROD rows for {protein} R{index}")
        stream = mda.Universe(str(pdb), str(path))
        ids, residues = residue_index_table(stream)
        x = np.column_stack((
            x, features(stream, ORIGIN, ids, residues, pairs),
            packing(stream, ORIGIN, pairs, stream.atoms.elements, stream.atoms.resindices),
            descriptors(stream, ORIGIN, ids, pairs),
        )).astype(np.float32)
        if x.shape[1] != 708 or not np.isfinite(x).all():
            raise ValueError(f"Invalid static input for {protein} R{index}")
        np.savez_compressed(final, x=x, y=y)
        results.append((x, y))
    return results


def main():
    split = roster()
    for i in (2, 3):
        for path in ("public/data/train", "data/train"):
            (DEST / f"r{i}" / path).mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=4) as pool:
        extra = list(pool.map(collect, split["train"]))
    train, val, test = (dataset(k, split[k]) for k in ("train", "val", "test"))
    extra_x, extra_y = (np.concatenate(group) for group in zip(*(r for p in extra for r in p)))
    print("R2/R3 additional candidates", len(extra_y), "origins", sum(map(len, extra)), flush=True)
    train_x = np.concatenate((train[0], extra_x))
    train_rate = np.concatenate((train[1].mean(1), extra_y.mean(1)))
    reference = xgb.Booster()
    reference.load_model(OUT / "network_full8.json")
    reference.set_param({"device": "cpu"})
    models = {"r1_only": reference}
    compare = {"r1_only": evaluate(val[1], broadcast(reference.inplace_predict(val[0])), val[2])["mean"]}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for ratio in (0.5, 1.0, 2.0):
        weights = np.ones(len(train_rate), dtype=np.float32)
        weights[len(train[1]):] = ratio
        m = xgb.train({
            "objective": "binary:logistic", "tree_method": "hist", "device": device,
            "eta": 0.06, "max_depth": 8, "min_child_weight": 8, "subsample": 0.8,
            "colsample_bytree": 0.8, "lambda": 5, "nthread": 4,
        }, xgb.QuantileDMatrix(train_x, train_rate, weight=weights), num_boost_round=300)
        m.set_param({"device": "cpu"})
        key = f"weight{ratio}"
        models[key] = m
        m.save_model(DEST / f"{key}.json")
        compare[key] = evaluate(val[1], broadcast(m.inplace_predict(val[0])), val[2])["mean"]
        print(key, compare[key], flush=True)
    chosen = max(compare, key=lambda k: compare[k]["auprc"])
    held_p = broadcast(models[chosen].inplace_predict(test[0]))
    relations = load_heads("dense_static_relation", len(CENTERS))
    both = curve(np.column_stack([m.inplace_predict(test[0][:, :290]) for m in relations]), np.arange(1, 30))
    j = joint_with_marginals(held_p, both)
    np.testing.assert_allclose(j.sum(-1), 1, atol=1e-6)
    np.testing.assert_allclose(j[..., 2:].sum(-1), held_p[:, :-1], atol=1e-6)
    np.testing.assert_allclose(j[..., 1]+j[..., 3], held_p[:, 1:], atol=1e-6)
    result = {
        "train_origin_frame_r2_r3": ORIGIN, "split": split,
        "train_augmented_candidates": len(extra_y), "train_augmented_origins": sum(map(len, extra)),
        "validation": compare, "selected": chosen, "test": evaluate(test[1], held_p, test[2], j),
    }
    (DEST / "results.json").write_text(json.dumps(result, indent=2)+"\n")
    np.savez_compressed(DEST / "predictions.npz", groups=test[2], p_formed=held_p, p_states=j)
    print(chosen, result["test"]["mean"], flush=True)


if __name__ == "__main__":
    main()
