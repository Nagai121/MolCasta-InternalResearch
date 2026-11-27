"""Static CatBoost alternatives and validation-only mixtures for T3."""
import argparse
import json

from catboost import CatBoostClassifier
import numpy as np
from scipy.special import expit, logit
import xgboost as xgb

from run_1_to_30ns import evaluate
from train_t3i0001 import roster
from train_target_anchored import frozen_score
from train_target_backbone_blend import inputs
from train_target_boosted import CENTERS, OUT, curve, joint_with_marginals
from train_target_contact_network import dataset
from train_target_dense_blend import load_heads

DEST = OUT / "static_catboost"


def evaluate_pooled(data, p):
    return evaluate(data[1], np.broadcast_to(p[:, None], data[1].shape), data[2])["mean"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--augment", action="store_true")
    args = parser.parse_args()
    dest = OUT / "static_catboost_augmented" if args.augment else DEST
    dest.mkdir(exist_ok=True)
    split = roster()
    train, val, test = (dataset(s, split[s]) for s in ("train", "val", "test"))
    x, y = train[0], train[1].mean(axis=1).astype(np.float32)
    weights = None
    model_path = OUT / "network_full8.json"
    if args.augment:
        source = OUT / "replica_augmentation"
        record = json.loads((source / "results.json").read_text())
        if record["split"] != split:
            raise ValueError("Replica augmentation roster does not match")
        selected = record["selected"]
        if selected == "r1_only":
            raise ValueError("Augmentation was not selected by validation")
        extra_x, extra_y = [], []
        for replica in ("r2", "r3"):
            for p in split["train"]:
                with np.load(source / replica / f"{p}.npz") as saved:
                    extra_x.append(saved["x"])
                    extra_y.append(saved["y"].mean(axis=1).astype(np.float32))
        weights = np.r_[np.ones(len(y), dtype=np.float32),
                        np.full(sum(map(len, extra_y)), float(selected.removeprefix("weight")),
                                dtype=np.float32)]
        x, y = np.concatenate((x, *extra_x)), np.concatenate((y, *extra_y))
        model_path = source / f"{selected}.json"
        print("Training candidates", len(y), flush=True)
    reference = xgb.Booster()
    reference.load_model(model_path)
    reference.set_param({"device": "cpu"})
    models = {}
    for depth, iterations in ((5, 600), (7, 600), (9, 450)):
        name = f"cat{depth}"
        model = CatBoostClassifier(
            loss_function="CrossEntropy", iterations=iterations, depth=depth,
            learning_rate=0.08, l2_leaf_reg=8, random_seed=17,
            task_type="GPU", devices="0", verbose=False, allow_writing_files=False,
        )
        model.fit(x, y, sample_weight=weights)
        model.save_model(str(dest / f"{name}.cbm"))
        models[name] = model
        print(name, evaluate_pooled(val, model.predict_proba(val[0])[:, 1]), flush=True)

    def parts(data):
        static = data[0]
        base = reference.inplace_predict(static)
        alternatives = {name: m.predict_proba(static)[:, 1] for name, m in models.items()}
        alternatives["cat_average"] = np.mean(list(alternatives.values()), axis=0)
        return base, alternatives

    base, candidates = parts(val)
    validation = {"xgb": evaluate_pooled(val, base)}
    candidates_mix = {"xgb": (None, 0)}
    for name, p in candidates.items():
        for weight in (0.25, 0.5, 0.75, 1):
            label = f"{name}_{weight}"
            candidates_mix[label] = name, weight
            validation[label] = evaluate_pooled(val, (1-weight)*base + weight*p)
    selected = max(validation, key=lambda label: validation[label]["auprc"])
    selection, scratch_weight = candidates_mix[selected]

    def scratch(data):
        baseline, cats = parts(data)
        return baseline if not selection else (1-scratch_weight)*baseline + scratch_weight*cats[selection]

    previous = json.loads((OUT / "physical_results.json").read_text())["split"]["validation"]
    prior = {p.split("_")[0] for s in split.values() for p in s}
    panel = [p for p in previous if p.split("_")[0] not in prior]
    blend = inputs(panel, include_network=True)
    bs, bt = scratch(blend), frozen_score(blend[2])
    blends = {w: evaluate_pooled(blend, combine(bs, bt, w)) for w in (0,0.1,0.2,0.35,0.5,0.65,0.8,1)}
    best_weight = max(blends, key=lambda w: blends[w]["auprc"])
    t = scratch(test)
    p = np.broadcast_to(combine(t, frozen_score(test[2]), best_weight)[:, None], test[1].shape)
    relation = load_heads("dense_static_relation", len(CENTERS))
    both = curve(np.column_stack([m.inplace_predict(test[0][:, :290]) for m in relation]), np.arange(1, 30))
    j = joint_with_marginals(p, both)
    np.testing.assert_allclose(j.sum(-1), 1, atol=1e-6)
    np.testing.assert_allclose(j[..., 2:].sum(-1), p[:, :-1], atol=1e-6)
    np.testing.assert_allclose(j[..., 1]+j[..., 3], p[:, 1:], atol=1e-6)
    report = {"selected": selected, "validation": validation, "blend_panel": panel,
              "reference_model": model_path.relative_to(OUT).as_posix(),
              "blend_validation": blends, "weight_scratch": best_weight,
              "scratch_test": evaluate_pooled(test, t), "test": evaluate(test[1], p, test[2], j)}
    (dest / "results.json").write_text(json.dumps(report, indent=2)+"\n")
    np.savez_compressed(dest / "predictions.npz", groups=test[2], p_formed=p, p_states=j)
    print(selected, validation[selected], best_weight, report["scratch_test"], report["test"]["mean"], flush=True)


def combine(scratch, frozen, w):
    return expit(w*logit(scratch.clip(1e-6, 1-1e-6))
                 + (1-w)*logit(frozen.clip(1e-6, 1-1e-6)))


if __name__ == "__main__":
    main()
