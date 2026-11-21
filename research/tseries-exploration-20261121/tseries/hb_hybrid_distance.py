"""Test distance supervision and distance-dependent blends on fixed validation."""
import argparse
import itertools
import json
import time

import numpy as np
import xgboost as xgb

from .data import TRAIN, VALIDATION
from .hb_cloud import add_cloud
from .hb_directional import add_directional
from .hb_ensemble_calibration import assemble, members
from .hb_occupied import add_occupied
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, explore, load, predict, validation_report
from .search_events import EXTRA_TRAINING, dump, view


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-two-step", action="store_true")
    args = parser.parse_args()
    valid = load(VALIDATION, 100, geometry=True)
    for part in valid:
        add_cloud(part, 100)
        add_directional(part, 100)
        add_occupied(part, 100)
    config = ("xgb", 118, "hb-origin-environment", False, 6, 1.)
    if not args.include_two_step:
        train = load(TRAIN, 25, targets=True)
        train += load(EXTRA_TRAINING + ADDITIONAL_TRAINING, 50, targets=True)
        for index, width in enumerate((.12, .35), 1511):
            for part in train:
                margin = (3.5 - part["future_distance"]) / width
                proximity = 1 / (1 + np.exp(-np.clip(margin, -30, 30)))
                part["training_soft_label"] = .8 * part["y"] + .2 * proximity
            explore(f"hybrid_distance_{index}", (config,), index, train, valid)

    components = members("T1I2006")
    incumbent = [sum(weight * matrix[:, i] for i, (weight, _, _) in enumerate(components))
                 for matrix in assemble(valid, components)]
    distances = [part["pair"][:, 2] for part in valid]
    reports = [dict(model="T1I2006", weights=[0., 0., 0.],
                    validation=validation_report(valid, incumbent))]
    folder = OUT / "distance_bins"
    bins_model = xgb.Booster()
    bins_model.load_model(folder / "T1I1502.ubj")
    bins_model.set_param({"device": "cpu", "nthread": 4})
    candidates = {
        "T1I1502": [bins_model.inplace_predict(view(p, config))[:, :2].sum(axis=1) for p in valid]
    }
    for index in (1511, 1512):
        stage = OUT / f"hybrid_distance_{index}"
        record = json.loads((stage / "selection.json").read_text(encoding="utf-8"))
        candidates[record["name"]] = predict(valid, stage, record)
    if args.include_two_step:
        from .hb_two_step import predict_two_step

        stage = OUT / "two_step"
        record = json.loads((stage / "comparison.json").read_text(encoding="utf-8"))
        candidates[record["name"]] = predict_two_step(valid, stage, record["state_fit"],
                                                       record["conditional_fits"])
    for name, candidate in candidates.items():
        grid = (0., .0625, .125, .25) if args.include_two_step else (0., .125, .25)
        for weights in itertools.product(grid, repeat=3):
            if not any(weights):
                continue
            scores = []
            for prev, new, distance in zip(incumbent, candidate, distances):
                weight = np.take(weights, np.digitize(distance, [4., 4.75]))
                scores.append(prev + weight * (new - prev))
            reports.append(dict(model=name, weights=list(weights),
                                validation=validation_report(valid, scores)))
    def rank(row):
        report = row["validation"]
        return (report["passes_accuracy"], -report["screens"][0]["review_at_80"],
                -report["candidate"]["logloss"])
    best = max(reports, key=rank)
    filename = "hybrid_two_step_comparison.json" if args.include_two_step else "hybrid_distance_comparison.json"
    dump(OUT / filename, dict(parent="T1I2006", distance_edges=[4., 4.75], best=best, trials=reports))
    print(best, flush=True)
    if args.include_two_step:
        cheap_model = xgb.Booster()
        cheap_model.load_model(folder / "T1I1501.ubj")
        cheap_model.set_param({"device": "cpu", "nthread": 4})
        cheap = [cheap_model.inplace_predict(view(part, config)) for part in valid]
        selective = []
        for threshold in (.01, .025, .05, .10, .15):
            use_full = [probability >= threshold for probability in cheap]
            scores = [np.where(use, full, short) for use, full, short in zip(use_full, incumbent, cheap)]
            selective.append(dict(threshold=threshold, full_model_rows=sum(int(use.sum()) for use in use_full),
                                  validation=validation_report(valid, scores)))
        dump(OUT / "hybrid_selective_comparison.json",
             dict(cheap_model="T1I1501", full_model="T1I2006",
                  measurement="score substitution on cached validation predictions", trials=selective))
        mask = [probability >= .025 for probability in cheap]
        reduced = []
        for part, keep in zip(valid, mask):
            reduced.append({key: value[keep] if isinstance(value, np.ndarray)
                            and value.ndim and len(value) == len(keep) else value
                            for key, value in part.items() if key != "ends"})
            reduced[-1]["ends"] = np.array([int(keep.sum())])
        timings = {}
        for label, rows in (("all", valid), ("selected", reduced)):
            samples = []
            for _ in range(3):
                start = time.perf_counter()
                values = assemble(rows, components)
                samples.append(time.perf_counter() - start)
            timings[label] = dict(seconds=samples, rows=sum(len(p["pair"]) for p in rows))
        selective_scores = []
        for expected, part, keep, matrix in zip(incumbent, cheap, mask, values):
            score = sum(weight * matrix[:, i] for i, (weight, _, _) in enumerate(components))
            np.testing.assert_allclose(score, expected[keep], rtol=0, atol=1e-6)
            combined = part.copy()
            combined[keep] = score
            selective_scores.append(combined)
        dump(OUT / "hybrid_selective_cpu.json",
             dict(threshold=.025, timing_scope="full-model scoring including checkpoint reload, excluding feature computation and cheap scores",
                  timings=timings, validation=validation_report(valid, selective_scores)))


if __name__ == "__main__":
    main()
