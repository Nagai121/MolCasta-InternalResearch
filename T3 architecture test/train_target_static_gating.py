"""Fit a static, horizon-aware mixture of ROD selectors using grouped cross-validation."""
import argparse
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from run_1_to_30ns import evaluate
from train_t3i0001 import roster
from train_target_anchored import frozen_score
from train_target_backbone_blend import inputs
from train_target_boosted import CENTERS, OUT, curve, joint_with_marginals
from train_target_dense_blend import load_heads
from train_target_rich_physics import RICH, EXPERIMENT

DEST = OUT / "static_gating"


class CatHybrid:
    def __init__(self, booster, directory):
        from catboost import CatBoostClassifier

        report = json.loads((directory / "results.json").read_text())
        self.booster = booster
        self.models = []
        if report["selected"] == "xgb":
            self.ratio = 0.0
            return
        family, ratio = report["selected"].rsplit("_", 1)
        self.ratio = float(ratio)
        for name in (("cat5", "cat7", "cat9") if family == "cat_average" else (family,)):
            model = CatBoostClassifier()
            model.load_model(str(directory / f"{name}.cbm"))
            self.models.append(model)

    def inplace_predict(self, x, predict_type):
        if predict_type != "margin":
            raise ValueError(predict_type)
        if not self.models:
            return self.booster.inplace_predict(x, predict_type="margin")
        base = self.booster.inplace_predict(x)
        cat = np.mean([m.predict_proba(x)[:, 1] for m in self.models], axis=0)
        return logit(np.clip((1-self.ratio)*base+self.ratio*cat, 1e-6, 1-1e-6))


def context(features, groups):
    counts = np.empty((len(groups), 2))
    for protein in dict.fromkeys(groups):
        filename = f"{protein}.npz"
        path = RICH / "data/test" / filename
        if not path.exists():
            path = EXPERIMENT / "data/test" / filename
        with np.load(path) as source:
            pairs = source["pairs"]
        keep = groups == protein
        for endpoint in (0, 1):
            _, positions, multiplicity = np.unique(
                pairs[:, endpoint], return_inverse=True, return_counts=True
            )
            counts[keep, endpoint] = multiplicity[positions]
    return np.column_stack((features[:, 0], np.log1p(counts)))


def packed(data, booster):
    x, y, groups = data
    base = logit(np.clip(frozen_score(groups), 1e-6, 1-1e-6))
    scratch = booster.inplace_predict(x, predict_type="margin")
    return y, groups, base, scratch-base, context(x, groups)


def features(context, driver, time, scale):
    local = scale.transform(context)
    n, t = len(local), len(time)
    shape = (n, t, local.shape[1])
    local = np.broadcast_to(local[:, None, :], shape)
    period = np.broadcast_to(time[None, :, None], (n, t, 1))
    feat = np.concatenate((np.ones((n, t, 1)), local, period,
                           local*period, np.broadcast_to(driver[:, None, None], (n,t,1))), axis=2)
    return feat


def train_predict(tr, te, columns, penalty):
    y, groups, base, delta, x = tr
    _, _, test_base, test_delta, test_x = te
    horizons = np.linspace(-1, 1, y.shape[1])
    scaler = StandardScaler().fit(x)
    design = features(x, np.clip(delta, -4, 4), horizons, scaler)[..., columns]
    other = features(test_x, np.clip(test_delta, -4, 4), horizons, scaler)[..., columns]
    _, origin, count = np.unique(groups, return_inverse=True, return_counts=True)
    weights = count[origin].astype(float) ** -0.5
    weights /= weights.mean()
    prior = np.zeros(len(columns))
    prior[0] = logit(0.35)

    def objective(beta):
        gate = expit(design @ beta)
        logits = base[:, None] + gate*delta[:, None]
        loss = np.logaddexp(0, logits) - y*logits
        gradient = (expit(logits)-y)*gate*(1-gate)*delta[:, None]*weights[:, None]
        return (
            float((loss*weights[:, None]).mean() + penalty*np.sum((beta-prior)**2)),
            np.einsum("ntd,nt->d", design, gradient)/y.size + 2*penalty*(beta-prior),
        )

    result = minimize(objective, prior, method="L-BFGS-B", jac=True)
    if not result.success:
        raise RuntimeError(result.message)
    gate = expit(other @ result.x)
    return expit(test_base[:, None] + gate*test_delta[:, None]), {
        "coef": result.x.tolist(), "context_mean": scaler.mean_.tolist(), "context_scale": scaler.scale_.tolist()
    }


def filter_rows(data, mask):
    return tuple(part[mask] for part in data)


def main():
    parser = argparse.ArgumentParser()
    backends = parser.add_mutually_exclusive_group()
    backends.add_argument("--network", action="store_true")
    backends.add_argument("--catboost", action="store_true")
    backends.add_argument("--catboost-augmented", action="store_true")
    backends.add_argument("--replicate-teacher", action="store_true")
    backends.add_argument("--replica-augmentation", action="store_true")
    args = parser.parse_args()
    cat_directory = None
    if args.catboost or args.catboost_augmented:
        cat_directory = OUT / ("static_catboost_augmented" if args.catboost_augmented else "static_catboost")
    network = args.network or cat_directory is not None or args.replicate_teacher or args.replica_augmentation
    filename = OUT / ("network_full8.json" if network else "packing_all8.json")
    if cat_directory is not None:
        destination = cat_directory / "gating"
        record = json.loads((cat_directory / "results.json").read_text())
        filename = OUT / record.get("reference_model", "network_full8.json")
    elif args.replicate_teacher:
        directory = OUT / "replicate_teacher"
        destination = directory / "gating"
        selected = json.loads((directory / "results.json").read_text())["selected"]
        if selected != "no_frame0":
            filename = directory / (selected + ".json")
    elif args.replica_augmentation:
        directory = OUT / "replica_augmentation"
        destination = directory / "gating"
        selected = json.loads((directory / "results.json").read_text())["selected"]
        if selected != "r1_only":
            filename = directory / (selected + ".json")
    else:
        destination = OUT / "contact_network/gating" if network else DEST
    destination.mkdir(exist_ok=True)
    roster_data = roster()
    seen = {p.split("_")[0] for names in roster_data.values() for p in names}
    discovery = json.loads((OUT / "physical_results.json").read_text())["split"]["validation"]
    val_panel = [p for p in discovery if p.split("_")[0] not in seen]
    booster = xgb.Booster()
    booster.load_model(filename)
    booster.set_param({"device": "cpu"})
    if cat_directory is not None:
        booster = CatHybrid(booster, cat_directory)
    val_raw, test_raw = (inputs(names, include_packing=True, include_network=network)
                         for names in (val_panel, roster_data["test"]))
    val, test = (packed(d, booster) for d in (val_raw, test_raw))
    y, groups, base, deviation, _ = val
    fixed = np.broadcast_to(expit(base[:, None] + 0.35*deviation[:, None]), y.shape)
    trials = {"fixed035": evaluate(y, fixed, groups)["mean"]}
    configs = {}
    for mode, columns in (
        ("geometry", (0, 1, 2, 3)), ("time", (0, 4)),
        ("geometry_time", (0, 1, 2, 3, 4, 5, 6, 7)), ("all", tuple(range(9))),
    ):
        for shrink in (0.001, 0.01, 0.05):
            label = f"{mode}_{shrink}"
            oof = np.empty(y.shape)
            for pdb in val_panel:
                holdout = groups == pdb
                oof[holdout], _ = train_predict(
                    filter_rows(val, ~holdout), filter_rows(val, holdout), columns, shrink
                )
            configs[label] = columns, shrink
            trials[label] = evaluate(y, oof, groups)["mean"]
            print(label, trials[label]["auprc"], flush=True)
    best = max(trials, key=lambda label: trials[label]["auprc"])
    if best == "fixed035":
        p = np.broadcast_to(expit(test[2][:, None]+0.35*test[3][:, None]), test[0].shape)
        selected = {"fixed": 0.35}
    else:
        columns, penalty = configs[best]
        p, selected = train_predict(val, test, columns, penalty)
        selected.update({"columns": columns, "penalty": penalty})
    rel = load_heads("dense_static_relation", len(CENTERS))
    both = curve(np.column_stack([m.inplace_predict(test_raw[0][:, :290]) for m in rel]), np.arange(1, 30))
    j = joint_with_marginals(p, both)
    np.testing.assert_allclose(j.sum(-1), 1, atol=1e-6)
    np.testing.assert_allclose(j[..., 2:].sum(-1), p[:, :-1], atol=1e-6)
    np.testing.assert_allclose(j[..., 1] + j[..., 3], p[:, 1:], atol=1e-6)
    result = {"panel": val_panel, "lopo_validation": trials, "selected": best, "gate": selected,
              "test": evaluate(test[0], p, test[1], j)}
    (destination / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(destination / "predictions.npz", groups=test[1], p_formed=p, p_states=j)
    print(best, trials[best], result["test"]["mean"], flush=True)


if __name__ == "__main__":
    main()
