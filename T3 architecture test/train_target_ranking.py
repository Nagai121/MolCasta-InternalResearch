"""Train protein-grouped rankers from static features and the frozen 2007 score."""
import json

import numpy as np
from scipy.special import expit, logit
import torch
import xgboost as xgb

from run_1_to_30ns import evaluate
from train_target_boosted import CENTERS, OUT, curve, fit, joint_with_marginals
from train_target_distilled import occupancy_targets
from train_target_rich_physics import data_for, read

DEST = OUT / "static_ranking"


def groups_of(groups):
    boundaries = np.r_[0, np.flatnonzero(groups[1:] != groups[:-1]) + 1, len(groups)]
    assert len(np.unique(groups)) == len(boundaries) - 1
    return np.diff(boundaries)


def main():
    DEST.mkdir(exist_ok=True)
    config = json.loads((OUT / "rich_physics_results.json").read_text())
    # Public and T2 origin geometry. Skip all cached GBn2, MDGen and physical competition columns.
    split, columns = config["split"], np.r_[0:20, 45:315]
    train, val, test = (read(split[s]) for s in ("train", "validation", "test"))
    x, y, _ = data_for(train, columns)
    vx, vy, val_base = data_for(val, columns)
    tx, ty, test_base = data_for(test, columns)
    base_val = np.broadcast_to(expit(val_base[:, None]), vy.shape)
    base_test = np.broadcast_to(expit(test_base[:, None]), ty.shape)
    group_sizes = groups_of(train[2])
    _, occ = occupancy_targets(split["train"], y, train[2])
    trials = {"frozen": evaluate(vy, base_val, val[2])["mean"]}
    best_test, best_label = base_test, "frozen"
    horizons = np.arange(1, 31)
    for kind, w in (("event", 0.0), ("mixed", 0.65), ("occupancy", 1.0)):
        for depth in (3, 6):
            validation, holdout = [], []
            for i, ns in enumerate(CENTERS):
                window = y[:, max(0, ns-3):ns+2].mean(axis=1)
                relevance = np.rint(15 * ((1 - w) * window + w * occ))
                d = xgb.DMatrix(x, label=relevance)
                d.set_group(group_sizes)
                model = xgb.train({
                    "objective": "rank:ndcg", "ndcg_exp_gain": False,
                    "tree_method": "hist", "device": "cuda" if torch.cuda.is_available() else "cpu",
                    "eta": 0.04, "max_depth": depth, "min_child_weight": 0.001,
                    "subsample": 0.85, "colsample_bytree": 0.8, "lambda": 0.1, "nthread": 4,
                    "lambdarank_pair_method": "mean", "lambdarank_num_pair_per_sample": 8,
                }, d, num_boost_round=200)
                model.set_param({"device": "cpu"})
                model.save_model(DEST / f"{kind}_{depth}_{i}.json")
                train_score = model.inplace_predict(x)
                center, scale = train_score.mean(), train_score.std()
                if not np.isfinite(scale) or scale < 1e-6:
                    raise ValueError(f"Degenerate ranking model: {kind}, depth {depth}, anchor {ns}")
                validation.append((model.inplace_predict(vx) - center) / scale)
                holdout.append((model.inplace_predict(tx) - center) / scale)
                if w == 1.0:
                    validation *= len(CENTERS)
                    holdout *= len(CENTERS)
                    break
            rank_val = logit(curve(expit(np.column_stack(validation)), horizons).clip(1e-6, 1-1e-6))
            rank_test = logit(curve(expit(np.column_stack(holdout)), horizons).clip(1e-6, 1-1e-6))
            for coefficient in (0.15, 0.3, 0.6, 1.0):
                label = f"{kind}_{depth}_{coefficient}"
                p = expit(logit(base_val) + coefficient * rank_val)
                trials[label] = evaluate(vy, p, val[2])["mean"]
                if trials[label]["auprc"] > trials[best_label]["auprc"]:
                    best_label = label
                    best_test = expit(logit(base_test) + coefficient * rank_test)
            print(kind, depth, best_label, trials[best_label], flush=True)
    relation = []
    both_labels = y[:, :-1] & y[:, 1:]
    for i, ns in enumerate(CENTERS):
        target = both_labels[:, max(0, ns-3):ns+2].mean(axis=1)
        model = fit(x, target, 3, "cuda" if torch.cuda.is_available() else "cpu", f"static_rank_joint_{i}")
        model.set_param({"device": "cpu"})
        relation.append(model.inplace_predict(tx))
    both = curve(np.column_stack(relation), np.arange(1, 30))
    joint = joint_with_marginals(best_test, both)
    np.testing.assert_allclose(joint.sum(-1), 1, atol=1e-6)
    np.testing.assert_allclose(joint[..., 2:].sum(-1), best_test[:, :-1], atol=1e-6)
    np.testing.assert_allclose(joint[..., 1] + joint[..., 3], best_test[:, 1:], atol=1e-6)
    result = {"selected": best_label, "validation": trials, "test": evaluate(ty, best_test, test[2], joint)}
    (OUT / "static_ranking_results.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(OUT / "static_ranking_predictions.npz", groups=test[2], p_formed=best_test, p_states=joint)
    print(best_label, result["test"]["mean"], flush=True)


if __name__ == "__main__":
    main()
