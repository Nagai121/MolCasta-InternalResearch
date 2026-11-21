"""Validation-only probability blending of fitted event classifiers."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from .data import TEST, TRAIN, VALIDATION
from .legacy import load_models
from .search_events import (TASK_NAMES, WORK_REDUCTION, bench, best_screen, count_to_recall, cpu_predict, dump,
                            get_data, test_report, view)


def load_ranked(runs, task):
    pool = {}
    for root in runs:
        path = root / task
        ledger = path / "validation.json"
        for name, record in json.loads(ledger.read_text(encoding="utf-8")).items():
            model = path / record["fit"]["checkpoint"]
            pool[name] = dict(model=str(model.resolve()), sha=record["fit"]["sha256"], **record)
    sorters = (
        lambda r: best_screen(r["validation"])["reduction"] or -1,
        lambda r: r["validation"]["candidate"]["auprc"],
        lambda r: r["validation"]["candidate"]["auc"],
        lambda r: -r["validation"]["candidate"]["logloss"],
    )
    chosen = dict.fromkeys(max(pool, key=lambda name: key(pool[name])) for key in sorters)
    return {name: pool[name] for name in chosen}


def component_predictions(parts, components):
    result = {}
    for name, component in components.items():
        checkpoint = Path(component["model"])
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != component["sha"]:
            raise ValueError(f"Checkpoint changed for {name}")
        predict = cpu_predict(checkpoint, component["config"])
        result[name] = [predict(view(part, component["config"])) for part in parts]
    return result


def combine(parts, predictions, a, b, w):
    left = predictions[a]
    right = ([np.where(part["old"] >= 0, part["old"], p) for part, p in zip(parts, left)]
             if b == "legacy" else predictions[b])
    return [pa*(1-w) + pb*w for pa, pb in zip(left, right)]


def run(data, directories, out, legacy, task, stride):
    out = out / task
    out.mkdir(parents=True, exist_ok=True)
    if (out / "selection.json").exists() or (out / "final.json").exists():
        raise FileExistsError("Ensemble is already frozen")
    components = load_ranked(directories, task)
    representations = {c["config"][2] for c in components.values()}
    kinetics = bool(representations & {"kinetics", "kinetics-all"})
    history = kinetics or bool(representations & {"motion", "occupancy", "history-all"})
    parts = get_data(data, VALIDATION, stride, legacy, task, history, kinetics)
    predictions = component_predictions(parts, components)
    examples = list(itertools.combinations(components, 2)) + [(a, "legacy") for a in components]
    records = {}
    start = (251 if task == "salt" else 281) if history else (101 if task == "salt" else 131)
    for index, ((a, b), weight) in enumerate(itertools.product(examples, (0.25, 0.5, 0.75))):
        name = f"T1I{start+index}"
        screens = [(None, None), tuple(best_screen(components[a]["validation"])["screen"])]
        if b != "legacy":
            screens.append(tuple(best_screen(components[b]["validation"])["screen"]))
        scores = combine(parts, predictions, a, b, weight)
        result = bench(parts, scores, tuple(dict.fromkeys(screens)))
        records[name] = dict(a=a, b=b, weight=weight, validation=result)
    dump(out / "validation.json", records)
    qualifying = [n for n, r in records.items() if r["validation"]["passes_accuracy"]
                  and best_screen(r["validation"])["passes_work"]]
    if not qualifying:
        best = max(records, key=lambda n: best_screen(records[n]["validation"])["reduction"] or -1)
        print("NO_VALIDATION_PASS", task, len(records), "best", best,
              best_screen(records[best]["validation"])["reduction"], flush=True)
        return
    winner = max(qualifying, key=lambda n: best_screen(records[n]["validation"])["reduction"])
    record = records[winner]
    chosen = {k: {f: v[f] for f in ("model", "sha", "config")} for k, v in components.items()
              if k in (record["a"], record["b"])}
    training = sorted(set().union(*(components[k].get("training_proteins", TRAIN) for k in chosen)))
    screen = best_screen(record["validation"])["screen"]
    dump(out / "selection.json", dict(name=winner, task=task, stride=stride,
         train=training, validation=VALIDATION, test=TEST,
         screen=screen, components=chosen, history=history, kinetics=kinetics,
         legacy_sha256={k:v[-1] for k,v in legacy.items()}, blend=record))
    test = get_data(data, TEST, stride, legacy, task, history, kinetics)
    scores = combine(test, component_predictions(test, chosen), record["a"], record["b"], record["weight"])
    report = test_report(test, scores, screen)
    dump(out / "final.json", report)
    print("FINAL", task, winner, report, flush=True)


def simplex(data, directories, out, legacy, task, stride):
    """Try a predefined eighth-step grid of convex weights on validation."""
    out = out / task
    out.mkdir(parents=True, exist_ok=True)
    if (out / "selection.json").exists():
        raise FileExistsError("Simplex comparison already frozen")
    components = load_ranked(directories, task)
    parts = get_data(data, VALIDATION, stride, legacy, task, True, True)
    predictions = component_predictions(parts, components)
    names = tuple(components)
    whole = np.stack([np.concatenate(predictions[name]) for name in names])
    y = np.concatenate([part["y"] for part in parts])
    old = np.concatenate([part["old"] for part in parts])
    keep = np.ones(len(y), dtype=bool)
    review_old = count_to_recall(y, old, old >= 0)
    if review_old is None:
        raise ValueError("Legacy model did not reach the target recall")
    records = []
    passing = []
    for weights in itertools.product(range(9), repeat=len(names)):
        if sum(weights) != 8:
            continue
        coefficients = np.asarray(weights, dtype=np.float64) / 8
        p = coefficients @ whole
        review = count_to_recall(y, p, keep)
        row = dict(weights=dict(zip(names, coefficients.tolist())), review_at_80=review,
                   reduction=review_old/review)
        if row["reduction"] >= WORK_REDUCTION:
            sizes = np.cumsum([len(part["y"]) for part in parts])[:-1]
            metrics_with_screen = bench(parts, np.split(p, sizes), ((None,None),))
            row["validation"] = metrics_with_screen
            if metrics_with_screen["passes_accuracy"]:
                passing.append(row)
        records.append(row)
    dump(out / "validation.json", records)
    best = max(passing or records, key=lambda row: row["reduction"])
    if not passing:
        print("NO_VALIDATION_PASS", task, len(records), best, flush=True)
        return
    chosen = {name: {k: v[k] for k in ("model", "sha", "config")} for name, v in components.items()
              if best["weights"][name] > 0}
    training = sorted(set().union(*(components[k].get("training_proteins", TRAIN) for k in chosen)))
    dump(out / "selection.json", dict(name="T1I411", task=task, stride=stride, train=training,
         validation=VALIDATION, test=TEST, legacy_sha256={k:v[-1] for k,v in legacy.items()},
         components=chosen, blend=best))
    test = get_data(data, TEST, stride, legacy, task, True, True)
    prediction = component_predictions(test, chosen)
    scores = [sum(best["weights"][name]*p for name,p in zip(chosen, slices))
              for slices in zip(*prediction.values())]
    report = test_report(test, scores, (None,None))
    dump(out / "final.json", report)
    print("FINAL", task, "T1I411", report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=TASK_NAMES)
    parser.add_argument("--stride", default=100, type=int)
    parser.add_argument("--data", type=Path, default=Path("atlas-workspace"))
    parser.add_argument("--legacy", type=Path, default=Path("runs/legacy"))
    parser.add_argument("--out", type=Path, default=Path("runs/events_blends"))
    parser.add_argument("--runs", type=Path, nargs="+", default=[Path("runs/events"), Path("runs/events_dense")])
    parser.add_argument("--simplex", action="store_true")
    args = parser.parse_args()
    if any((root / args.task / "selection.json").is_file() for root in args.runs):
        raise SystemExit("A standalone model has already been frozen for this task")
    if args.simplex and args.task != "salt":
        parser.error("The eighth-step grid was configured for salt bridges")
    action = simplex if args.simplex else run
    action(args.data, args.runs, args.out, load_models(args.legacy), args.task, args.stride)
