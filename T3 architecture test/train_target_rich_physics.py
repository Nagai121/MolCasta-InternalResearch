"""Build a richer E05 candidate representation and fit regularized residual readouts."""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import xgboost as xgb
from scipy.special import expit, logit
import torch

from run_1_to_30ns import evaluate
from train_t3i0001 import E05, M01, HERE, trajectory_paths, score_frames
from train_t3i0001_rich import rich_features
from train_target_boosted import CENTERS, OUT, curve, fit, joint_with_marginals
from train_target_anchored import frozen_score

EXPERIMENT = OUT / "rich_physics"
SOURCE = EXPERIMENT / "public"
RICH = HERE / "T3I0001_rich"


def read_one(protein):
    name = f"{protein}.npz"
    with (
        np.load(E05 / "cache_real" / name) as r,
        np.load(E05 / "cache_gbn2" / name) as g,
        np.load(E05 / "cache_mdgen" / name) as m,
    ):
        mask = g["hb_form_valid"].astype(bool) & m["hb_form_valid"].astype(bool)
        x = r["hb_form_X"][mask]
        pairs = r["hb_form_pair"][mask]
        dynamics = np.column_stack([g["hb_form_stats7"][mask], *(
            m[f"hb_form_{key}"][mask] for key in ("short", "10ns", "full")
        )])
    cached = RICH / "data/test" / name
    if not cached.exists():
        import MDAnalysis as mda
        pdb, trajectory = trajectory_paths(protein)
        y = score_frames(mda.Universe(str(pdb), str(trajectory)), 10, pairs)
        public = SOURCE / "data/test" / name
        if not public.exists():
            np.savez_compressed(public, x=x, pairs=pairs, y=y)
        rich_features(protein, "test", previous=SOURCE, destination=EXPERIMENT)
        cached = EXPERIMENT / "data/test" / name
    with np.load(cached) as data:
        y = data["y"]
        np.testing.assert_array_equal(data["pairs"], pairs)
        rich = data["x"]
    # Compare each pair's predicted physical response with competing pairs.
    competing = []
    for endpoint in pairs.T:
        _, groups = np.unique(endpoint, return_inverse=True)
        for column in (0, 5, 7, 12, 13, 18, 19, 24):
            signal = dynamics[:, column]
            count = np.bincount(groups)[groups]
            total = np.bincount(groups, weights=signal)[groups]
            competing.append(signal - (total - signal) / np.maximum(1, count - 1))
    return (
        np.column_stack((x, dynamics, rich[:, 20:], *competing)).astype(np.float32),
        y, np.repeat(protein, len(y)),
    )


def read(names):
    with ThreadPoolExecutor(max_workers=4) as pool:
        return tuple(np.concatenate(items) for items in zip(*pool.map(read_one, names)))


def data_for(data, columns):
    x, y, groups = data
    score = frozen_score(groups)
    return np.column_stack([x[:, columns], score]), y, logit(score.clip(1e-6, 1-1e-6))


def offsets(model, x):
    return model.predict(xgb.DMatrix(x, base_margin=np.zeros(len(x))), output_margin=True)


def main():
    (EXPERIMENT / "data/test").mkdir(parents=True, exist_ok=True)
    (SOURCE / "data/test").mkdir(parents=True, exist_ok=True)
    names = json.loads((OUT / "physical_results.json").read_text())["split"]
    train, val, test = (read(names[k]) for k in ("train", "validation", "test"))
    print("Input", train[0].shape, val[0].shape, test[0].shape, flush=True)
    sizes = {
        "extended": np.arange(45),
        "rich": np.arange(315),
        "competition": np.r_[0:45, 315:331],
        "all": np.arange(train[0].shape[1]),
    }
    trials, fitted = {}, {}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for name, cols in sizes.items():
        x, y, base = data_for(train, cols)
        vx, vy, vb = data_for(val, cols)
        for depth in (3, 5):
            models = []
            for i, ns in enumerate(CENTERS):
                target = y[:, max(0, ns-3):ns+2].mean(axis=1)
                booster = xgb.train({
                    "objective": "binary:logistic", "tree_method": "hist", "device": device,
                    "eta": 0.035, "max_depth": depth, "min_child_weight": 20, "subsample": 0.85,
                    "colsample_bytree": 0.7, "lambda": 15, "nthread": 4,
                }, xgb.QuantileDMatrix(x, target, base_margin=base), num_boost_round=280)
                booster.set_param({"device": "cpu"})
                booster.save_model(EXPERIMENT / f"{name}_{depth}_{i}.json")
                models.append(booster)
            vs = np.column_stack([offsets(m, vx) for m in models])
            for strength in (0.5, 0.75, 1.0):
                label = f"{name}_{depth}_{strength}"
                p = curve(expit(vb[:, None] + strength * vs), np.arange(1, 31))
                trials[label] = evaluate(vy, p, val[2])
                fitted[label] = (cols, models, strength)
            print(name, depth, max(trials[k]["mean"]["auprc"] for k in trials if k.startswith(f"{name}_{depth}_")), flush=True)
    chosen = max(trials, key=lambda name: trials[name]["mean"]["auprc"])
    cols, models, strength = fitted[chosen]
    tx, ty, tb = data_for(test, cols)
    ps = np.column_stack([offsets(m, tx) for m in models])
    p = curve(expit(tb[:, None] + strength * ps), np.arange(1, 31))
    # Train the both-formed component on the same candidate features from training only.
    x, y, _ = data_for(train, cols)
    joint_models = []
    for i, ns in enumerate(CENTERS):
        both = (y[:, :-1] & y[:, 1:])[:, max(0, ns-3):ns+2].mean(axis=1)
        model = fit(x, both, 3, device, f"rich_physics_joint_{i}")
        model.set_param({"device": "cpu"})
        joint_models.append(model)
    both = curve(np.column_stack([m.inplace_predict(tx) for m in joint_models]), np.arange(1, 30))
    j = joint_with_marginals(p, both)
    np.testing.assert_allclose(j.sum(-1), 1, atol=1e-6)
    np.testing.assert_allclose(j[..., 2:].sum(-1), p[:, :-1], atol=1e-6)
    np.testing.assert_allclose(j[..., 1] + j[..., 3], p[:, 1:], atol=1e-6)
    out = {"chosen": chosen, "columns": cols.tolist(), "validation": trials,
           "test": evaluate(ty, p, test[2], j), "split": names}
    (OUT / "rich_physics_results.json").write_text(json.dumps(out, indent=2) + "\n")
    np.savez_compressed(OUT / "rich_physics_predictions.npz", p_formed=p, p_states=j, groups=test[2])
    print("selected", chosen, out["test"]["mean"], flush=True)


if __name__ == "__main__":
    main()
