"""Distill occupancy from independent replicas into the origin-only T3 selector."""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import xgboost as xgb
from scipy.special import expit

from diagnose_target_replicas import diagnose
from run_1_to_30ns import evaluate
from train_target_boosted import CENTERS, OUT, curve, fit, joint_with_marginals
from train_target_rich_physics import data_for, read, offsets

DEST = OUT / "distilled"


def occupancy_targets(proteins, expected_y, expected_groups):
    with ThreadPoolExecutor(max_workers=4) as pool:
        y, _, broad, early, _, group = (
            np.concatenate(items) for items in zip(*pool.map(diagnose, proteins))
        )
    np.testing.assert_array_equal(y, expected_y)
    np.testing.assert_array_equal(group, expected_groups)
    return broad, early


def main():
    DEST.mkdir(exist_ok=True)
    record = json.loads((OUT / "rich_physics_results.json").read_text())
    split, cols = record["split"], record["columns"]
    train, val, test = (read(split[s]) for s in ("train", "validation", "test"))
    train_x, train_y, train_base = data_for(train, cols)
    val_x, val_y, val_base = data_for(val, cols)
    test_x, test_y, test_base = data_for(test, cols)
    broad, early = occupancy_targets(split["train"], train_y, train[2])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    trials, models = {}, {}
    for mode, teacher in (("broad", broad), ("early", early)):
        for weight in (0.15, 0.35, 0.65, 1.0):
            label = f"{mode}_{weight}"
            ensemble = []
            for i, ns in enumerate(CENTERS):
                time = train_y[:, max(0, ns - 3):ns + 2].mean(axis=1)
                target = (1 - weight) * time + weight * teacher
                m = xgb.train({
                    "objective": "binary:logistic", "tree_method": "hist", "device": device,
                    "eta": 0.035, "max_depth": 5, "min_child_weight": 20, "subsample": 0.85,
                    "colsample_bytree": 0.7, "lambda": 15, "nthread": 4,
                }, xgb.QuantileDMatrix(train_x, target, base_margin=train_base), num_boost_round=280)
                m.set_param({"device": "cpu"})
                m.save_model(DEST / f"{label}_{i}.json")
                ensemble.append(m)
                if weight == 1:
                    ensemble = [m] * len(CENTERS)
                    break
            raw = np.column_stack([offsets(m, val_x) for m in ensemble])
            pred = curve(expit(val_base[:, None] + raw), np.arange(1, 31))
            trials[label] = evaluate(val_y, pred, val[2])
            models[label] = ensemble
            print(label, trials[label]["mean"], flush=True)
    selected = max(trials, key=lambda k: trials[k]["mean"]["auprc"])
    raw = np.column_stack([offsets(m, test_x) for m in models[selected]])
    p = curve(expit(test_base[:, None] + raw), np.arange(1, 31))
    # Existing selected rich-physics relation head is fitted on the same train panel.
    with np.load(OUT / "rich_physics_predictions.npz") as relations:
        np.testing.assert_array_equal(relations["groups"], test[2])
        both = relations["p_states"][..., 3]
    joint = joint_with_marginals(p, both)
    np.testing.assert_allclose(joint.sum(-1), 1, atol=1e-6)
    np.testing.assert_allclose(joint[..., 2:].sum(-1), p[:, :-1], atol=1e-6)
    np.testing.assert_allclose(joint[..., 1] + joint[..., 3], p[:, 1:], atol=1e-6)
    report = {"selected": selected, "validation": trials, "test": evaluate(test_y, p, test[2], joint)}
    (OUT / "distilled_results.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(OUT / "distilled_predictions.npz", p_formed=p, p_states=joint, groups=test[2])
    print(selected, report["test"]["mean"], flush=True)


if __name__ == "__main__":
    main()
