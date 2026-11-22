"""Check whether averaging adaptive selectors improves the frozen baseline."""
import hashlib
import json

import numpy as np

from .hb_ap_replay import replay
from .hb_preprocessing_adaptive import (
    DISTANCE_OTHER, PASSAGE_OTHER, ROOT, RUN, per_candidate, stage_features,
)
from .hb_preprocessing_kinetic import prepare
from .hb_single_structure import OUT, load, predict, validation_report
from .hb_validation10 import panel10
from .search_events import dump


def main():
    snapshot = json.loads((RUN/"progress.json").read_bytes())
    panel = panel10()
    if tuple(snapshot["validation"]) != panel:
        raise ValueError("Validation panel differs from the adaptive search")
    parts = load(panel, 100, geometry=True)
    for part in parts:
        prepare(part, 100)
    stage_features(parts, None, None)
    first = [p["forecast"] for p in parts]
    stage_features(parts, DISTANCE_OTHER, PASSAGE_OTHER)
    for p, f in zip(parts, first, strict=True):
        p["forecast"] = .5*(f+p["forecast"])
    recipe = json.loads((OUT/"selections/T1I2007/ap_recipe.json").read_bytes())
    _, base = replay(parts, recipe)
    baseline = validation_report(parts, base)
    if not np.isclose(baseline["candidate"]["auprc"], recipe["best"]["auprc"], atol=1e-12, rtol=0):
        raise ValueError("Frozen baseline differs on replay")
    control_path = ROOT/"T1I2141"
    reference = predict(parts, control_path, json.loads((control_path/"selection.json").read_bytes()))
    first_metric = "auprc"
    trials = snapshot["trials"]
    by_standalone = sorted(trials, key=lambda row: row["standalone"]["candidate"][first_metric], reverse=True)
    by_blend = sorted(trials, key=lambda row: row["evaluation"]["candidate"][first_metric], reverse=True)
    pools = {"standalone": by_standalone[:12], "blend": by_blend[:12]}
    scored = {}
    for members in pools.values():
        for member in members:
            name = member["model"]
            if name in scored:
                continue
            folder = RUN/name
            row = json.loads((folder/"selection.json").read_bytes())
            fit = row["fit"]
            if hashlib.sha256((folder/fit["checkpoint"]).read_bytes()).hexdigest() != fit["sha256"]:
                raise ValueError(f"Checkpoint differs for {name}")
            for part in parts:
                per_candidate(part, member["sharpness"], member["route"])
            p = predict(parts, folder, row)
            actual = validation_report(parts, p)["candidate"][first_metric]
            if not np.isclose(actual, member["standalone"]["candidate"][first_metric], atol=1e-12, rtol=0):
                raise ValueError(f"Saved result differs on replay for {name}")
            scored[name] = p
    result = []
    for strategy, members in pools.items():
        for count in (4, 8, 12):
            names = [member["model"] for member in members[:count]]
            votes = [np.mean(item, axis=0, dtype=np.float64)
                     for item in zip(*(scored[name] for name in names), strict=True)]
            for mode, anchor in (("direct", base), ("residual", reference)):
                for weight in (.0625, .125, .25, .5):
                    q = [np.clip(p+weight*(s-r), 1e-9, 1.-1e-9)
                         for p, s, r in zip(base, votes, anchor, strict=True)]
                    result.append(dict(strategy=strategy, names=names, mode=mode, weight=weight,
                                       evaluation=validation_report(parts, q)))
    best = max(result, key=lambda row: row["evaluation"]["candidate"][first_metric])
    dump(RUN/"ensemble.json", dict(validation=panel, trials_seen=len(trials),
                                  baseline=baseline, best=best, results=result))
    print(best["evaluation"]["candidate"], flush=True)


if __name__ == "__main__":
    main()
