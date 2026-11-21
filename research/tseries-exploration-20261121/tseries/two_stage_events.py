"""Holdout selection of a complementary screener and ranking model."""
import argparse
import json
from pathlib import Path

import numpy as np

from .blend_events import component_predictions, load_ranked
from .data import TRAIN, VALIDATION, TEST
from .legacy import load_models
from .search_events import (TASK_NAMES, WORK_REDUCTION, bench, count_to_recall,
                            dump, gate, get_data, test_report)


def final(parts, predicted, ranker, screener, cap):
    keeps = [gate(part, p, (None, cap)) for part, p in zip(parts, predicted[screener])]
    return test_report(parts, predicted[ranker], (None, cap), keeps)


def run(data, sources, out, legacy, task):
    out = out / task
    out.mkdir(parents=True, exist_ok=True)
    if (out / "selection.json").exists():
        raise FileExistsError("Two-stage comparison already frozen")
    models = load_ranked(sources, task)
    parts = get_data(data, VALIDATION, 100, legacy, task, True, True)
    predictions = component_predictions(parts, models)
    caps = (2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64)
    masks = {(model,cap):np.concatenate([gate(part,p,(None,cap))
                                       for part,p in zip(parts,predictions[model])])
             for model in models for cap in caps}
    y = np.concatenate([part["y"] for part in parts])
    result = {}
    for ranking, p in predictions.items():
        reference = bench(parts, p, ((None,None),))
        full = np.concatenate(p)
        rows = []
        for (screening, cap), keep in masks.items():
            if screening == ranking:
                continue
            review = count_to_recall(y, full, keep)
            ratio = reference["old_review_at_80"]/review if review and reference["old_review_at_80"] else None
            rows.append(dict(ranker=ranking, screener=screening, cap=cap, review_at_80=review,
                             reduction=ratio, retained=int(keep.sum()), retained_positives=int(y[keep].sum()),
                             passes_accuracy=reference["passes_accuracy"],
                             passes_work=ratio is not None and ratio>=WORK_REDUCTION))
        result[ranking] = dict(base=reference, gated=rows)
    dump(out / "validation.json", result)
    candidates = [row for report in result.values() for row in report["gated"]]
    good = [row for row in candidates if row["passes_work"] and row["passes_accuracy"]]
    best = max(good or candidates, key=lambda row:row["reduction"] or -1, default=None)
    if not good:
        print("NO_VALIDATION_PASS", task, len(candidates), best, flush=True)
        return
    components = {k:{f:models[k][f] for f in ("model","sha","config")}
                  for k in (best["ranker"],best["screener"])}
    training = sorted(set().union(*(models[k].get("training_proteins", TRAIN) for k in components)))
    name = "T1I401" if task == "salt" else "T1I402"
    dump(out / "selection.json", dict(name=name, task=task, stride=100, train=training,
         validation=VALIDATION, test=TEST, legacy_sha256={k:v[-1] for k,v in legacy.items()},
         components=components, design=best))
    test_parts = get_data(data, TEST, 100, legacy, task, True, True)
    test_predictions = component_predictions(test_parts, components)
    score = final(test_parts, test_predictions, best["ranker"], best["screener"], best["cap"])
    dump(out / "final.json", score)
    print("FINAL", task, name, score, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=TASK_NAMES)
    parser.add_argument("--data", type=Path, default=Path("atlas-workspace"))
    parser.add_argument("--legacy", type=Path, default=Path("runs/legacy"))
    parser.add_argument("--out", type=Path, default=Path("runs/events_two_stage"))
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    if any((d / args.task / "selection.json").exists() for d in args.runs):
        raise SystemExit("A model has already been frozen for this task")
    run(args.data,args.runs,args.out,load_models(args.legacy),args.task)
