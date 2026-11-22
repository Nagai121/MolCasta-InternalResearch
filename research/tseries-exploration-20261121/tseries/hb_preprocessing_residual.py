"""Fit a small correction to the frozen model on a separate calibration panel."""
import argparse
import hashlib
import json
from time import perf_counter

import numpy as np
from scipy.special import logit

from .data import HISTORICAL, TEST
from .hb_ap_replay import replay
from .hb_preprocessing_distribution import add_teacher
from .hb_preprocessing_kinetic import prepare
from .hb_preprocessing_pocket import prepare as prepare_pocket
from .hb_single_structure import OUT, load, predict, validation_report
from .hb_validation10 import panel10
from .search_events import dump

ROOT = OUT/"ap15_preprocessing"
NUMBERS = (2116, 2122, 2131, 2143, 2152, 2172)


def data(parts, path_teachers=False, distance_experts=False):
    for p in parts:
        prepare_pocket(p, 100)
        prepare(p, 100)
    add_teacher(parts)
    numbers = NUMBERS
    if path_teachers:
        from .hb_preprocessing_passage_crossfit import validation_features
        validation_features(parts)
        numbers += (2281, 2282, 2311, 2312)
    if distance_experts:
        from .hb_preprocessing_reversible import add_reversible
        from .hb_preprocessing_reversible_crossfit import validation_features
        add_reversible(parts)
        validation_features(parts)
        numbers += (2322, 2352, 2361, 2362, 2371, 2372, 2373, 2374)
    recipe = json.loads((OUT/"selections/T1I2007/ap_recipe.json").read_bytes())
    _, anchor = replay(parts, recipe)
    candidates = []
    for number in numbers:
        folder = ROOT/f"T1I{number}"
        row = json.loads((folder/"selection.json").read_bytes())
        scores = predict(parts, folder, row)
        low = row.get("training_distance_min", -np.inf)
        high = row.get("training_distance_limit", np.inf)
        candidates.append([np.where((part["pair"][:, 2] >= low) & (part["pair"][:, 2] < high),
                                    q, p) for part, q, p in zip(parts, scores, anchor, strict=True)])
    x = []
    for i, (part, p) in enumerate(zip(parts, anchor, strict=True)):
        q = np.column_stack([candidate[i] for candidate in candidates])
        measures = [p, part["pair"][:, 2], part["base"][:, [3, 5, 6, 7]],
                    part["explicit_context"][:, :8], part["kinetic_closure"][:, :16],
                    part["distance_cdf"][:, :9], q-p[:, None], np.std(q, axis=1)]
        if path_teachers:
            measures.append(part["passage_crossfit"][:, [1, 6, 11, 16, *range(20, 28)]])
        if distance_experts:
            measures.append(part["reverse_crossfit"][:, [1, 6, 11, 16, *range(20, 28)]])
            measures.append(q[:, -3]-q[:, -4])
            measures.append(q[:, -1]-q[:, -2])
        x.append(np.column_stack(measures).astype(np.float32))
    return x, anchor


def corrected(booster, features, anchor):
    import xgboost as xgb

    return [booster.predict(xgb.DMatrix(x, base_margin=logit(np.clip(p, 1e-8, 1-1e-8)), nthread=4))
            for x, p in zip(features, anchor, strict=True)]


def main():
    import xgboost as xgb

    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--path-teachers", action="store_true")
    group.add_argument("--distance-experts", action="store_true")
    args = parser.parse_args()
    panel = panel10()
    calibration = tuple(json.loads((OUT/"ap10_calibration_panel.json").read_bytes())["proteins"])
    if set(calibration) & set(panel+TEST+HISTORICAL):
        raise ValueError("Calibration and evaluation panels overlap")
    train, valid = (load(group, 100, geometry=True) for group in (calibration, panel))
    tx, tp = data(train, args.path_teachers, args.distance_experts)
    vx, vp = data(valid, args.path_teachers, args.distance_experts)
    if not np.isclose(validation_report(valid, vp)["candidate"]["auprc"], .500030011055471, rtol=0, atol=1e-12):
        raise ValueError("Frozen model changed on replay")
    x, p, y = map(np.concatenate, (tx, tp, [part["y"] for part in train]))
    mat = xgb.QuantileDMatrix(x, label=y, base_margin=logit(np.clip(p, 1e-8, 1-1e-8)), nthread=4)
    output = ROOT/("distance_calibration" if args.distance_experts else
                   "trajectory_calibration" if args.path_teachers else "external_calibration")
    output.mkdir(exist_ok=True)
    report = dict(calibration=calibration, validation=panel, models={}, baseline=validation_report(valid, vp))
    first = 2381 if args.distance_experts else 2331 if args.path_teachers else 2241
    for number, (depth, rounds) in enumerate(((1, 60), (2, 90), (3, 120)), first):
        start = perf_counter()
        model = xgb.train(dict(device="cuda:0", tree_method="hist", objective="binary:logistic",
                               max_depth=depth, eta=.018, min_child_weight=24, seed=917,
                               reg_lambda=8., subsample=.9, nthread=4), mat, num_boost_round=rounds)
        learner = json.loads(model.save_config())["learner"]
        cuda = learner["generic_param"]["device"]
        updater = learner["gradient_booster"]["gbtree_train_param"]["updater_seq"]
        if cuda != "cuda:0" or "gpu_hist" not in updater:
            raise ValueError("Calibration did not run on CUDA")
        checkpoint = output/f"T1I{number}.ubj"
        model.save_model(checkpoint)
        elapsed = perf_counter()-start
        model.set_param(dict(device="cpu"))
        scores = corrected(model, vx, vp)
        report["models"][str(number)] = dict(cuda=cuda, updater=updater, train_rows=len(y),
            fit_seconds=elapsed, sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            scales={str(w): validation_report(valid, [p + w*(q-p) for p, q in zip(vp, scores)])
                    for w in (.125, .25, .5, 1.)})
        dump(output/"comparison.json", report)
        print("CALIBRATION", number, report["models"][str(number)]["scales"]["1.0"]["candidate"], flush=True)


if __name__ == "__main__":
    main()
