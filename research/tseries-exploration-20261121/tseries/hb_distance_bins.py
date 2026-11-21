"""Compare direct 1 ns distance-bin prediction with matched binary scoring."""
import hashlib
import json
import time

import numpy as np
import xgboost as xgb

from .data import TRAIN, VALIDATION
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, load, validation_report
from .search_events import EXTRA_TRAINING, dump, view


def main():
    folder = OUT / "distance_bins"
    folder.mkdir(exist_ok=True)
    train = load(TRAIN, 25, targets=True) + load(EXTRA_TRAINING + ADDITIONAL_TRAINING, 50, targets=True)
    valid = load(VALIDATION, 100)
    config = ("xgb", 118, "hb-origin-environment", False, 6, 1.)
    features = np.concatenate([view(part, config) for part in train])
    distance = np.concatenate([part["future_distance"] for part in train])
    truth = np.concatenate([part["y"] for part in train])
    boundaries = np.array([3.1, 3.5, 4., 5., 7.], dtype=np.float32)
    bins = np.searchsorted(boundaries, distance, side="left")
    np.testing.assert_array_equal(bins < 2, truth)
    inputs = [view(part, config) for part in valid]
    report = {}
    for name, labels, params in (
        ("T1I1501", truth, {"objective": "binary:logistic"}),
        ("T1I1502", bins, {"objective": "multi:softprob", "num_class": len(boundaries) + 1}),
    ):
        matrix = xgb.QuantileDMatrix(features, label=labels, nthread=4)
        model = xgb.Booster(dict(device="cuda:0", tree_method="hist", max_depth=6, eta=.05,
                                 subsample=.85, colsample_bytree=.9, min_child_weight=4,
                                 seed=27182, nthread=4, **params), [matrix])
        started = time.perf_counter()
        for step in range(240):
            model.update(matrix, step)
        fit_seconds = time.perf_counter() - started
        learner = json.loads(model.save_config())["learner"]
        device = learner["generic_param"]["device"]
        updater = learner["gradient_booster"]["gbtree_train_param"]["updater_seq"]
        if device != "cuda:0" or "gpu_hist" not in updater:
            raise RuntimeError("CUDA histogram training was not used")
        path = folder / (name + ".ubj")
        model.save_model(path)
        cpu = xgb.Booster(params={"device": "cpu", "nthread": 4})
        cpu.load_model(path)
        cpu.set_param({"device": "cpu", "nthread": 4})
        started = time.perf_counter()
        scores = [cpu.inplace_predict(x) for x in inputs]
        if labels is bins:
            scores = [p[:, :2].sum(axis=1) for p in scores]
        inference_seconds = time.perf_counter() - started
        report[name] = dict(objective=params["objective"], train_rows=len(truth),
                            train_positives=int(truth.sum()), fit_seconds=fit_seconds,
                            cpu_scoring_seconds=inference_seconds, cuda=device, updater=updater,
                            checkpoint=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            validation=validation_report(valid, scores))
        dump(folder / "comparison.json", dict(boundaries=boundaries.tolist(), models=report))
        print(name, report[name]["validation"]["candidate"],
              report[name]["validation"]["screens"][0]["review_at_80"], flush=True)


if __name__ == "__main__":
    main()
