"""Marginalize a predicted intermediate state for 1 ns HB formation."""
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import xgboost as xgb

from .data import TRAIN, VALIDATION
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, load, validation_report
from .hb_transition import auxiliary_labels
from .search_events import EXTRA_TRAINING, dump, view

CONFIG = ("xgb", 118, "hb-origin-environment", False, 6, 1.)


def train(folder, name, x, y, classes=2):
    matrix = xgb.QuantileDMatrix(x, label=y, nthread=4)
    params = dict(device="cuda:0", tree_method="hist", max_depth=6, eta=.05,
                  subsample=.85, colsample_bytree=.9, min_child_weight=4, seed=27182, nthread=4)
    params.update(objective="binary:logistic" if classes == 2 else "multi:softprob")
    if classes > 2:
        params["num_class"] = classes
    start = time.perf_counter()
    model = xgb.train(params, matrix, num_boost_round=240)
    seconds = time.perf_counter() - start
    learner = json.loads(model.save_config())["learner"]
    device = learner["generic_param"]["device"]
    updater = learner["gradient_booster"]["gbtree_train_param"]["updater_seq"]
    if device != "cuda:0" or "gpu_hist" not in updater:
        raise RuntimeError("CUDA histogram training was not used")
    path = folder / f"{name}.ubj"
    model.save_model(path)
    result = dict(checkpoint=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  fit_seconds=seconds, train_rows=len(y), cuda=device, updater=updater)
    return result


def scorer(folder, fit):
    path = folder / fit["checkpoint"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != fit["sha256"]:
        raise ValueError("Checkpoint checksum differs")
    model = xgb.Booster()
    model.load_model(path)
    model.set_param({"device": "cpu", "nthread": 4})
    return model.inplace_predict


def predict_two_step(parts, folder, state_fit, conditionals):
    state_score = scorer(folder, state_fit)
    endpoint_scores = [scorer(folder, fit) for fit in conditionals]
    scores = []
    for part in parts:
        features = view(part, CONFIG)
        weights = state_score(features)
        endpoint = np.column_stack([score(features) for score in endpoint_scores])
        scores.append((weights * endpoint).sum(axis=1))
    return scores


def main():
    folder = OUT / "two_step"
    folder.mkdir(exist_ok=True)
    middle = EXTRA_TRAINING + ADDITIONAL_TRAINING
    early, late = load(TRAIN, 25), load(middle, 50)
    with ThreadPoolExecutor(3) as executor:
        jobs = [executor.submit(auxiliary_labels, part, stride, TRAIN + middle)
                for parts, stride in ((early, 25), (late, 50)) for part in parts]
        for job in jobs:
            job.result()
    train_rows = early + late
    x = np.concatenate([view(part, CONFIG) for part in train_rows])
    y = np.concatenate([part["y"] for part in train_rows])
    middle_distance = np.concatenate([part["aux"][:, 2] for part in train_rows])
    boundaries = [3.5, 4.25]
    state = np.searchsorted(boundaries, middle_distance, side="left")
    state_fit = train(folder, "T1I1521", x, state, classes=3)
    conditionals = []
    for index in range(3):
        keep = state == index
        conditionals.append(train(folder, f"T1I{1522 + index}", x[keep], y[keep]))
    valid = load(VALIDATION, 100)
    report = validation_report(valid, predict_two_step(valid, folder, state_fit, conditionals))
    dump(folder / "comparison.json", dict(name="T1I1525", intermediate_ns=.5, endpoint_ns=1.,
                                            boundaries=boundaries, state_fit=state_fit,
                                            conditional_fits=conditionals, validation=report))
    print(report["candidate"], report["screens"][0]["review_at_80"], flush=True)


if __name__ == "__main__":
    main()
