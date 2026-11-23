"""Independent ROD retention audit and archived-model comparison."""
import argparse
import hashlib
import json
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from tseries.data import TEST, shard
from tseries.hb_ap_replay import replay
from tseries.hb_single_structure import OUT, ROOT, load
from tseries.hb_validation10 import panel10
from tseries.hb_cloud import add_cloud
from tseries.hb_directional import add_directional
from tseries.hb_occupied import add_occupied
from tseries.hb_explicit_hydrogen import add_explicit
from tseries.hb_explicit_context import add_explicit_context

from .explore import DEST, STRIDE, matrix, predict, prepare_one, record, score


def paired_ap(parts, candidate, references):
    y = np.concatenate([q["y"] for q in parts])
    groups = np.concatenate([np.full(len(q["y"]), q["protein"]) for q in parts])
    indices = [np.flatnonzero(groups == p) for p in np.unique(groups)]
    rng = np.random.default_rng(20261123)
    differences = {name: [] for name in references}
    for sampled in rng.integers(len(indices), size=(250, len(indices))):
        take = np.concatenate([indices[i] for i in sampled])
        ap = average_precision_score(y[take], candidate[take])
        for name, pred in references.items():
            differences[name].append(ap - average_precision_score(y[take], pred[take]))
    return {name: np.quantile(values, [.025, .975]).tolist() for name, values in differences.items()}


def rod_counts(parts):
    keys = ("expanded", "chemistry_orientations", "eligible", "eligible_positives",
            "retained_at_8", "retained_positives_at_8", "retained_at_6", "retained_positives_at_6")
    counts = dict.fromkeys(keys, 0)
    for part in parts:
        with np.load(shard(ROOT, part["protein"], part["replica"], STRIDE, 8.0)) as data:
            meta = json.loads(str(data["meta"]))
        for key in keys[:4]:
            counts[key] += meta[key]
        counts["retained_at_8"] += meta["retained"]
        counts["retained_positives_at_8"] += meta["retained_positives"]
        counts["retained_at_6"] += len(part["y"])
        counts["retained_positives_at_6"] += int(part["y"].sum())
    counts["positive_recall_at_6"] = counts["retained_positives_at_6"] / counts["eligible_positives"]
    return counts


def audit(names, label, finalists):
    parts = load(names, STRIDE, geometry=True)
    counts = rod_counts(parts)
    started = time.perf_counter()
    for p in parts:
        add_cloud(p, STRIDE)
        add_directional(p, STRIDE)
        add_occupied(p, STRIDE)
        add_explicit(p, STRIDE)
        add_explicit_context(p)
    preparation = time.perf_counter()-started
    started = time.perf_counter()
    recipe = OUT / "selections" / "T1I2007" / "ap_recipe.json"
    reference = json.loads(recipe.read_text())
    t1a, t1b = replay(parts, reference)
    archived = {"T1I2006": np.concatenate(t1a), "T1I2007": np.concatenate(t1b)}
    comparators = {name: score(parts, pred) for name, pred in archived.items()}
    result = dict(rod=counts, archived=comparators, proteins=list(names),
                  archived_recipe_sha256=hashlib.sha256(recipe.read_bytes()).hexdigest(),
                  joint_archived_score_seconds=time.perf_counter()-started,
                  archived_feature_seconds=preparation)
    if finalists:
        prepared = [prepare_one(p, False) for p in parts]
        result["finalists"] = {}
        for row in finalists:
            p = predict(DEST / row["checkpoint"], matrix(prepared, row["family"]))
            shift = 0
            report = result["finalists"][row["name"]] = dict(pooled=score(parts, p), per_protein={})
            report["paired_delta_ap_protein_bootstrap_95_percent"] = paired_ap(parts, p, archived)
            for name in names:
                group = [q for q in parts if q["protein"] == name]
                end = shift + sum(len(q["y"]) for q in group)
                report["per_protein"][name] = score(group, p[shift:end])
                shift = end
    record(DEST / f"audit_{label}.json", result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    finalists = []
    if args.final:
        rows = json.loads((DEST / "results.json").read_text())
        if len(rows) != 100:
            raise RuntimeError("Final audit requires all 100 completed trials")
        finalists = sorted(rows, key=lambda r: (-r["validation"]["auprc"], r["validation"]["logloss"]))[:1]
    audit(panel10(), "validation", finalists)
    if args.final:
        audit(TEST, "test", finalists)


if __name__ == "__main__":
    main()
