"""Calibrate a static dense-origin selector against frozen 2007 on disjoint PDBs."""
import json

import numpy as np
from scipy.special import expit, logit
import xgboost as xgb

from run_1_to_30ns import evaluate
from train_t3i0001 import roster
from train_target_anchored import frozen_score
from train_target_boosted import CENTERS, OUT, curve, joint_with_marginals
from train_target_dense_static import predict
from train_target_rich_physics import read


def load_heads(prefix, count):
    models = []
    for i in range(count):
        model = xgb.Booster()
        model.load_model(OUT / f"{prefix}_{i}.json")
        model.set_param({"device": "cpu"})
        models.append(model)
    return models


def scores(data, heads):
    x = data[0][:, np.r_[0:20, 45:315]]
    scratch = predict(heads, x)
    frozen = np.broadcast_to(frozen_score(data[2])[:, None], scratch.shape)
    return x, scratch, frozen


def main():
    source = json.loads((OUT / "dense_static_results.json").read_text())
    label = source["selected"]
    heads = load_heads(f"dense_static_{label}", 1 if label.startswith("pooled") else len(CENTERS))
    joints = load_heads("dense_static_relation", len(CENTERS))
    split = roster()
    seen = {p.split("_")[0] for names in split.values() for p in names}
    discovery = json.loads((OUT / "physical_results.json").read_text())["split"]
    validation_names = [p for p in discovery["validation"] if p.split("_")[0] not in seen]
    val, test = read(validation_names), read(split["test"])
    _, vs, vb = scores(val, heads)
    tx, ts, tb = scores(test, heads)
    results = {}
    blends = {}
    for kind in ("probability", "logit"):
        for ratio in (0, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 1):
            label = f"{kind}_{ratio}"
            transform = (
                lambda s, b: (1-ratio)*b + ratio*s
                if kind == "probability" else expit((1-ratio)*logit(b) + ratio*logit(s))
            )
            results[label] = evaluate(val[1], transform(vs, vb), val[2])["mean"]
            blends[label] = transform(ts, tb)
    selected = max(results, key=lambda label: results[label]["auprc"])
    p = blends[selected]
    both = curve(np.column_stack([m.inplace_predict(tx) for m in joints]), np.arange(1, 30))
    j = joint_with_marginals(p, both)
    np.testing.assert_allclose(j.sum(-1), 1, atol=1e-6)
    np.testing.assert_allclose(j[..., 2:].sum(-1), p[:, :-1], atol=1e-6)
    np.testing.assert_allclose(j[..., 1] + j[..., 3], p[:, 1:], atol=1e-6)
    report = {
        "validation_pdb": validation_names, "selected": selected, "validation": results,
        "test": evaluate(test[1], p, test[2], j),
    }
    (OUT / "dense_blend_results.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(OUT / "dense_blend_predictions.npz", groups=test[2], p_formed=p, p_states=j)
    print(selected, results[selected], report["test"]["mean"], flush=True)


if __name__ == "__main__":
    main()
