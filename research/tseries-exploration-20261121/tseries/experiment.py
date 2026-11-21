"""Run validation-only model selection, then check a frozen model on held-out proteins."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import psutil
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from .data import PANELS, REPLICAS, cell, frame, inputs, shard
from .models import TRIAL_SETS, fit, load_cpu


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def dataset(root, protein, stride, screen):
    for replica in REPLICAS:
        path = shard(root, protein, replica, stride, screen)
        with np.load(path) as source:
            yield source["pair"], source["features"], source["y"], json.loads(source["meta"].item())


def metrics(y, p):
    p = p.astype(np.float64)
    positives = int(y.sum())
    return dict(rows=len(y), positives=positives,
                auc=float(roc_auc_score(y, p)) if 0 < positives < len(y) else None,
                auprc=float(average_precision_score(y, p)) if positives else None,
                brier=float(brier_score_loss(y, p)),
                logloss=float(log_loss(y, p, labels=[0, 1])))


def evaluate(root, proteins, stride, screen, name, directory):
    meta, predict = load_cpu(name, directory)
    report = {}
    for protein in proteins:
        ys, ps, ds, replicas = [], [], [], []
        prediction_seconds = 0.0
        for pair, x, y, counts in dataset(root, protein, stride, screen):
            started = time.perf_counter()
            p = predict(inputs(pair, x, meta["width"], meta["representation"]))
            prediction_seconds += time.perf_counter() - started
            replicas.append(counts)
            ys.append(y)
            ps.append(p)
            ds.append(pair[:, 2])
        y = np.concatenate(ys)
        d = np.concatenate(ds)
        eligible = sum(row["eligible_positives"] for row in replicas)
        report[protein] = metrics(y, np.concatenate(ps))
        report[protein].update(
            eligible_positives=eligible,
            retention=int(y.sum()) / eligible if eligible else None,
            positives_inside_6a=int(y[d <= 6].sum()) if screen is None or screen >= 6 else None,
            cpu_inference_seconds=prediction_seconds,
            distance_auc=float(roc_auc_score(y, -d)) if 0 < int(y.sum()) < len(y) else None,
            distance_auprc=float(average_precision_score(y, -d)) if y.any() else None,
            replicas=replicas,
        )
    return report


def load_snapshot_predictor(directory):
    """Load a frozen model once and return a CPU predictor for MiniTopol snapshots."""
    directory = Path(directory)
    selected = json.loads((directory / "selection.json").read_text(encoding="utf-8"))
    name = selected["winner"]
    if checkpoint_digest(directory, name) != selected["checkpoint_sha256"]:
        raise ValueError("Frozen checkpoint changed")
    meta, predict = load_cpu(name, directory)

    def predict_snapshot(positions, box, topology):
        pair, x, _, counts = frame(positions, cell(box), topology, selected["screen"])
        if not len(pair):
            return pair[:, :2].astype(np.int32), np.empty(0, dtype=np.float32), counts
        return pair[:, :2].astype(np.int32), predict(
            inputs(pair, x, meta["width"], meta["representation"])), counts

    return predict_snapshot


def checkpoint_digest(directory, name):
    digest = hashlib.sha256()
    for path in sorted(directory.glob(f"{name}.*")):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def select(root, stride, screen, out, trial_set):
    if (out / "selection.json").exists():
        raise FileExistsError("Selection already frozen. Use a new run directory for new trials.")
    assert sum(map(len, PANELS.values())) == len(set().union(*PANELS.values()))
    report = {}
    # Keep the common MiniTopol shards in RAM across all trials.
    all_train = [rep for protein in PANELS["train"] for rep in dataset(root, protein, stride, screen)]
    y = np.concatenate([r[2] for r in all_train])
    if not 0 < y.sum() < len(y):
        raise ValueError("Training split requires both classes")
    write_json(out / "training_data.json", [rep[3] for rep in all_train])
    for name, (_, width, representation) in TRIAL_SETS[trial_set].items():
        x = np.concatenate([inputs(r[0], r[1], width, representation) for r in all_train])
        fit_report = fit(name, x, y, out)
        del x
        validation = evaluate(root, PANELS["validation"], stride, screen, name, out)
        if any(v["auprc"] is None or v["auc"] is None for v in validation.values()):
            raise ValueError("Validation proteins must each have both classes")
        auc = float(np.mean([v["auc"] for v in validation.values()]))
        ap = float(np.mean([v["auprc"] for v in validation.values()]))
        brier = float(np.mean([v["brier"] for v in validation.values()]))
        loss = float(np.mean([v["logloss"] for v in validation.values()]))
        process = psutil.Process().memory_info()
        report[name] = dict(fit=fit_report, validation=validation, macro_auc=auc,
                            macro_auprc=ap, macro_brier=brier, macro_logloss=loss,
                            process_peak_working_set_bytes=getattr(process, "peak_wset", None),
                            process_rss_bytes=process.rss)
        write_json(out / "validation.json", report)
        print("VALIDATION", name, auc, ap, brier, loss, flush=True)
    winner = max(report, key=lambda n: (report[n]["macro_auprc"], -report[n]["macro_logloss"]))
    write_json(out / "selection.json", dict(winner=winner, stride=stride, screen=screen,
               trial_set=trial_set,
               rule="macro validation AP, then lower macro log loss",
               panels=PANELS, checkpoint_sha256=checkpoint_digest(out, winner)))
    print("FROZEN", winner, flush=True)


def final(root, out):
    selection = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    for key in PANELS:
        if selection["panels"][key] != list(PANELS[key]):
            raise ValueError("Split changed after selection")
    name = selection["winner"]
    if checkpoint_digest(out, name) != selection["checkpoint_sha256"]:
        raise ValueError("Frozen checkpoint changed")
    if (out / "final.json").exists():
        raise FileExistsError("Final evaluation already exists")
    scores = evaluate(root, PANELS["test"] + PANELS["historical"],
                      selection["stride"], selection["screen"], name, out)
    write_json(out / "final.json", dict(winner=name,
               test={p: scores[p] for p in PANELS["test"]},
               historical={p: scores[p] for p in PANELS["historical"]}))
    for protein, row in scores.items():
        print("FINAL", protein, row["auc"], row["auprc"], row["brier"], row["logloss"],
              row["retention"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("select", "final"))
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stride", type=int, default=100)
    parser.add_argument("--screen", type=float, default=8.0)
    parser.add_argument("--trial-set", choices=tuple(TRIAL_SETS), default="pilot")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "select":
        select(args.root, args.stride, args.screen or None, args.out, args.trial_set)
    else:
        final(args.root, args.out)


if __name__ == "__main__":
    main()
