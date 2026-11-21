"""Validate probability mixtures of frozen hydrogen-bond checkpoints."""
import hashlib
import itertools
import json

import numpy as np

from .compare_hb_review import summarize
from .data import TEST, VALIDATION
from .hb_angular import load
from .hb_history import OUT, predict, score
from .search_events import dump


def review(record):
    return record["validation"]["screens"][0]["reduction"]


def main():
    if any(OUT.glob("*/final.json")):
        raise SystemExit("A hydrogen-bond model has already reached final evaluation")
    groups = {}
    for name in ("initial", "refine", "angular"):
        folder = OUT / name
        for key, row in json.loads((folder/"validation.json").read_text()).items():
            groups[key] = dict(row, folder=folder)
    chosen = {}
    for sorter in (
        lambda r:(r["validation"]["passes_accuracy"], review(r)),
        lambda r:r["validation"]["candidate"]["auprc"],
        lambda r:r["validation"]["candidate"]["auc"],
        lambda r:-r["validation"]["candidate"]["logloss"],
    ):
        key = max(groups, key=lambda name:sorter(groups[name]))
        chosen[key] = groups[key]
    ids = tuple(chosen)
    for key in ids:
        r = chosen[key]
        if hashlib.sha256((r["folder"]/r["fit"]["checkpoint"]).read_bytes()).hexdigest() != r["fit"]["sha256"]:
            raise ValueError(f"Checkpoint changed: {key}")

    def predictions(parts):
        return [predict(parts, r["folder"], r) for r in chosen.values()]

    def mix(values, weights):
        return [sum(w*p for w,p in zip(weights, chunks)) for chunks in zip(*values)]

    valid = load(VALIDATION, 100)
    outputs = predictions(valid)
    ledger = []
    for combination in itertools.product(range(9), repeat=len(ids)):
        if sum(combination) != 8:
            continue
        weights = [x/8 for x in combination]
        result = score(valid, mix(outputs, weights))
        ledger.append(dict(weights=dict(zip(ids, weights)), validation=result))
    folder = OUT / "blend"
    folder.mkdir(exist_ok=True)
    dump(folder/"validation.json", ledger)
    best = max(ledger, key=lambda r:(r["validation"]["passes_accuracy"], review(r)))
    weights = [best["weights"][name] for name in ids]
    dump(folder/"selection.json", dict(name="T1I521", **best))
    historical = load(("1mix_A",), 25)
    p = mix(predictions(historical),weights)
    result = score([dict(q,old=q["trial38"]) for q in historical], p)
    workload = summarize(np.concatenate([q["y"] for q in historical]),
                         np.concatenate([q["trial38"] for q in historical]),np.concatenate(p))
    dump(folder/"historical.json", dict(name="T1I521", weights=best["weights"],
                                        metrics=result, trial38=workload))
    if best["validation"]["passes_accuracy"] and best["validation"]["screens"][0]["passes_work"]:
        test = load(TEST,100)
        dump(folder/"final.json",score(test,mix(predictions(test),weights)))
    print("BLEND",len(ledger),best["weights"],review(best),workload,flush=True)


if __name__ == "__main__":
    main()
