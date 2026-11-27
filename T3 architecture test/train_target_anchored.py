"""Anchor a time-dependent T3 selector on the frozen 2007 candidate score."""
import json

import numpy as np
import torch
import xgboost as xgb
from scipy.special import expit, logit

from train_target_boosted import CENTERS, OUT, curve, joint_with_marginals
from train_target_physical import join
from run_1_to_30ns import evaluate
from train_t3i0001 import M01


def frozen_score(groups):
    with np.load(M01 / "runs_t1i2007_e05/t1i2007_e05_preds.npz") as archive:
        result = np.empty(len(groups), dtype=np.float32)
        for protein in np.unique(groups):
            values = archive[f"{protein}_p2007"]
            mask = groups == protein
            assert len(values) == mask.sum() and np.isfinite(values).all()
            result[mask] = values
    return result


def margins(data, size):
    score = frozen_score(data[2])
    base = logit(score.clip(1e-6, 1 - 1e-6))
    return np.column_stack([data[0][:, :size], score]), base


def main():
    physical = json.loads((OUT / "physical_results.json").read_text())
    names = physical["split"]
    train, val, test = (join(names[s]) for s in ("train", "validation", "test"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = {}
    trials = {}
    configurations = ((20, 3), (27, 3), (39, 3), (39, 5))
    for size, depth in configurations:
        x, base = margins(train, size)
        vx, vb = margins(val, size)
        targets = [train[1][:, max(0, ns-3):ns+2].mean(axis=1) for ns in CENTERS]
        models = []
        offsets = []
        for i, y in enumerate(targets):
            m = xgb.train({
                "objective": "binary:logistic", "tree_method": "hist", "device": device,
                "eta": 0.04, "max_depth": depth, "min_child_weight": 20,
                "subsample": 0.85, "colsample_bytree": 0.85, "lambda": 12, "nthread": 4,
            }, xgb.QuantileDMatrix(x, y, base_margin=base), num_boost_round=250)
            m.set_param({"device": "cpu"})
            m.save_model(OUT / f"anchored_{size}_{depth}_{i}.json")
            models.append(m)
            offsets.append(m.predict(xgb.DMatrix(vx, base_margin=np.zeros_like(vb)), output_margin=True))
        offsets = np.column_stack(offsets)
        for scale in (0.25, 0.5, 0.75, 1.0):
            p = curve(expit(vb[:, None] + scale * offsets), np.arange(1, 31))
            label = f"features{size}_depth{depth}_scale{scale}"
            results[label] = evaluate(val[1], p, val[2])
            trials[label] = size, scale, models
            print(label, results[label]["mean"], flush=True)
    chosen = max(results, key=lambda label: results[label]["mean"]["auprc"])
    size, scale, models = trials[chosen]
    tx, tb = margins(test, size)
    matrix = xgb.DMatrix(tx, base_margin=np.zeros_like(tb))
    offsets = np.column_stack([m.predict(matrix, output_margin=True) for m in models])
    p = curve(expit(tb[:, None] + scale * offsets), np.arange(1, 31))

    # Retain the generated-physics model's pairwise relation as a separate teacher,
    # with the joint clipped to the feasible values under the new marginals.
    with np.load(OUT / "physical_predictions.npz") as relation:
        np.testing.assert_array_equal(relation["groups"], test[2])
        both = relation["p_states"][..., 3]
    joint = joint_with_marginals(p, both)
    np.testing.assert_allclose(joint.sum(-1), 1, atol=1e-6)
    np.testing.assert_allclose(joint[..., 2:].sum(-1), p[:, :-1], atol=1e-6)
    np.testing.assert_allclose(joint[..., 1] + joint[..., 3], p[:, 1:], atol=1e-6)
    report = {"chosen": chosen, "validation": results, "test": evaluate(test[1], p, test[2], joint)}
    (OUT / "anchored_results.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(OUT / "anchored_predictions.npz", p_formed=p, p_states=joint, groups=test[2])
    print("selected", chosen, report["test"]["mean"], flush=True)


if __name__ == "__main__":
    main()
