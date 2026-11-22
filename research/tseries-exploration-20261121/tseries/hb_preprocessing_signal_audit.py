"""Measure the information in early observed distances without fitting a predictor."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .data import HISTORICAL, TEST, TRAIN, cell, registry, trajectory
from .features import _mic
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, ROOT, explore, load
from .hb_validation10 import panel10
from .search_events import EXTRA_TRAINING, dump


LAGS = (0, 1, 3, 5)


def distances(parts):
    arrays = []
    for part in parts:
        reg = registry(ROOT, part["protein"])
        tid = trajectory(part["protein"], part["replica"])
        for start, end in zip(np.r_[0, part["ends"][:-1]], part["ends"], strict=True):
            if start == end:
                continue
            t = int(part["origin"][start])
            frames = next(reg.blocks(tid, start=t, stop=t+6, chunk_frames=6))
            if not np.allclose(frames.time[list(LAGS)]-frames.time[0], np.array(LAGS)*100., atol=.01, rtol=0):
                raise ValueError(f"Unexpected time grid for {tid}")
            i, j = part["pair"][start:end, :2].astype(np.intp).T
            cols = []
            for index in LAGS:
                xyz = frames.positions[index]
                cols.append(np.linalg.norm(_mic(xyz[j]-xyz[i], cell(frames.box[index])), axis=1))
            arrays.append(np.column_stack(cols))
    return np.concatenate(arrays)


def add_observed(p):
    from .hb_preprocessing_search import prepare

    prepare(p, 100)
    d = distances([p])
    static = p["explicit_context"]
    for cut in (3, 4):
        early = d[:, :cut]
        motion = np.diff(early, axis=1)
        p[f"observed_{cut}"] = np.column_stack((early, motion, early.min(axis=1),
                                                early.max(axis=1), static)).astype(np.float32)


def supervise(panel):
    extra = tuple(json.loads((OUT/"diverse_training_panel.json").read_bytes())["proteins"])
    training = TRAIN+ADDITIONAL_TRAINING+EXTRA_TRAINING+extra
    if len(set(training)) != len(training) or set(training) & set(panel+TEST+HISTORICAL):
        raise ValueError("Learning overlaps reserved panels")
    train, valid = (load(g, 100, geometry=True) for g in (training, panel))

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(add_observed, train+valid))
    for i, cut in ((2397, 3), (2398, 4)):
        stage = f"ap15_preprocessing/diagnostic_observed_{cut}"
        if not (OUT/stage/"selection.json").exists():
            config = ("xgb-rounds-420", 166, f"hb-origin-stacked-observed_{cut}", False, 8, 1.)
            explore(stage, (config,), i, train, valid)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--supervised", action="store_true")
    args = parser.parse_args()
    panel = panel10()
    if args.supervised:
        supervise(panel)
        return
    parts = load(panel, 100)
    y = np.concatenate([p["y"] for p in parts])
    d = distances(parts)
    scores = {"observed_distance": -d,
              "minimum_so_far": -np.minimum.accumulate(d, axis=1)}
    result = {name: [{"early_time_ns": step/10, "auprc": float(average_precision_score(y, q)),
                      "auc": float(roc_auc_score(y, q))} for step,q in zip(LAGS, block.T, strict=True)]
              for name,block in scores.items()}
    dump(OUT/"ap15_preprocessing"/"early_distance_signal.json",
         dict(validation=panel, rows=len(y), positives=int(y.sum()), target_ns=1.,
              diagnostic="Observed future distances, not origin-only model results", result=result))
    print(result, flush=True)


if __name__ == "__main__":
    main()
