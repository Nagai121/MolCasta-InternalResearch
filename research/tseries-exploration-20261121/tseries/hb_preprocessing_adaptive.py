"""Resume sequential static-preprocessing trials until the fixed AP target is met."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from sklearn.metrics import average_precision_score

from .data import HISTORICAL, TEST, TRAIN
from .hb_ap_replay import replay
from .hb_preprocessing_crossfit import OTHER as DISTANCE_OTHER
from .hb_preprocessing_distribution import THRESHOLDS, add_teacher
from .hb_preprocessing_first_passage import add_features as add_passage
from .hb_preprocessing_kinetic import prepare
from .hb_preprocessing_passage_crossfit import OTHER as PASSAGE_OTHER
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, explore, load, predict, validation_report
from .hb_validation10 import panel10
from .search_events import EXTRA_TRAINING, dump

ROOT = OUT/"ap15_preprocessing"
RUN = ROOT/"adaptive"


def stage_features(group, distance_folder, passage_folder):
    if distance_folder is None:
        add_teacher(group)
    else:
        add_teacher(group, distance_folder)
    if passage_folder is None:
        add_passage(group)
    else:
        add_passage(group, passage_folder)
    for part in group:
        part["forecast"] = np.column_stack((part.pop("passage")[:, :28],
                                             part.pop("distance_cdf")[:, :len(THRESHOLDS)]))
        del part["passage_union"], part["distance_cdf_union"]


def per_candidate(part, sharpness, route):
    x = part["forecast"]
    near = x[:, [1, 6, 11, 16]]
    f = np.maximum.accumulate(np.maximum(x[:, 20:24], near), axis=1)
    state = np.column_stack((f[:, 0], np.diff(f, axis=1), near,
                             near / np.maximum(f, .02), x[:, 24:28]))
    logits = (np.clip(near[:, -1], 1e-5, 1.-1e-5)
              / np.clip(1.-near[:, -1], 1e-5, 1.))
    affinity = np.minimum(logits**sharpness, 25.)
    context = []
    for start, end in zip(np.r_[0, part["ends"][:-1]], part["ends"]):
        frame = affinity[start:end]
        if not len(frame):
            continue
        values = []
        for k in (0, 1):
            ids = part["pair"][start:end, k].astype(np.intp)
            group = np.bincount(ids, weights=frame)[ids]
            peak = np.zeros(int(ids.max())+1)
            np.maximum.at(peak, ids, frame)
            values.extend((frame/np.maximum(group, 1e-7), np.log1p(np.maximum(group-frame, 0.)),
                           frame/(peak[ids]+1e-7), np.log1p(peak[ids])))
        context.append(np.column_stack(values))
    local = np.concatenate(context).astype(np.float32)
    block = part[route]
    part["adaptive"] = np.column_stack((local, state, x, block)).astype(np.float32)


def freeze_test(chosen):
    path = RUN/"goal_test.json"
    if path.is_file():
        return
    parts = load(TEST, 100, geometry=True)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda part: prepare(part, 100), parts))
    stage_features(parts, None, None)
    first = [p["forecast"] for p in parts]
    stage_features(parts, DISTANCE_OTHER, PASSAGE_OTHER)
    for part, forecast in zip(parts, first, strict=True):
        part["forecast"] = .5*(forecast+part["forecast"])
        per_candidate(part, chosen["sharpness"], chosen["route"])
    frozen = json.loads((OUT/"selections/T1I2007/ap_recipe.json").read_bytes())
    _, benchmark = replay(parts, frozen)
    folder = RUN/chosen["model"]
    selected = json.loads((folder/"selection.json").read_bytes())
    selector = predict(parts, folder, selected)
    control = ROOT/"T1I2141"
    reference = predict(parts, control, json.loads((control/"selection.json").read_bytes()))
    scores = []
    for part, baseline, old, new in zip(parts, benchmark, reference, selector, strict=True):
        if chosen["mode"] == "standalone":
            scores.append(new)
        else:
            anchor = baseline if chosen["mode"] == "direct" else old
            keep = part["pair"][:, 2] < chosen["cutoff"]
            scores.append(np.clip(baseline + keep*chosen["mixture_weight"]*(new-anchor), 1e-9, 1-1e-9))
    dump(path, dict(proteins=TEST, frozen_validation_choice=chosen,
                    T1I2007=validation_report(parts, benchmark),
                    candidate=validation_report(parts, scores)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, help="Run this many additional trials in this invocation")
    args = parser.parse_args()
    if args.trials is not None and args.trials < 1:
        parser.error("--trials must be positive")
    RUN.mkdir(parents=True, exist_ok=True)
    stop = RUN/"stop.request"
    if stop.exists():
        return
    checkpoint = RUN/"progress.json"
    progress = json.loads(checkpoint.read_bytes()) if checkpoint.exists() else dict(trials=[], best=None)
    panel = panel10()
    a = TRAIN + ADDITIONAL_TRAINING + EXTRA_TRAINING
    b = ()
    for name in ("diverse_training_panel", "volume_training_panel", "volume_96_training_panel",
                 "volume_128_training_panel"):
        names = tuple(json.loads((OUT/f"{name}.json").read_bytes())["proteins"])
        if name in ("volume_96_training_panel", "volume_128_training_panel"):
            b += names
        else:
            a += names
    if len(set(a+b)) != len(a+b) or set(a+b) & set(panel+TEST+HISTORICAL):
        raise ValueError("Training overlaps evaluation")
    if progress.get("goal_reached"):
        print("AP TARGET ALREADY REACHED", progress["best"], flush=True)
        freeze_test(progress["best"])
        return
    group_a, group_b, valid = (load(group, 100, geometry=True) for group in (a, b, panel))
    train = group_a+group_b
    features = ("explicit_context", "compliance_union", "kinetic_closure")

    def prep(part):
        prepare(part, 100)
        for key in ("corridor", "matching", "corridor_matching", "compliance"):
            del part[key]

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(prep, train+valid))
    stage_features(group_a, None, None)
    stage_features(group_b, DISTANCE_OTHER, PASSAGE_OTHER)
    stage_features(valid, None, None)
    mid = [p["forecast"] for p in valid]
    stage_features(valid, DISTANCE_OTHER, PASSAGE_OTHER)
    for p, before in zip(valid, mid, strict=True):
        p["forecast"] = .5*(before+p["forecast"])
    frozen = json.loads((OUT/"selections/T1I2007/ap_recipe.json").read_bytes())
    _, benchmark = replay(valid, frozen)
    baseline = validation_report(valid, benchmark)
    target = 1.15*baseline["candidate"]["auprc"]
    if not np.isclose(baseline["candidate"]["auprc"], frozen["best"]["auprc"], rtol=0, atol=1e-12):
        raise ValueError("T1I2007 scores changed")
    control_path = ROOT/"T1I2141"
    reference = predict(valid, control_path, json.loads((control_path/"selection.json").read_bytes()))
    p, r, y = map(np.concatenate, (benchmark, reference, [q["y"] for q in valid]))
    ends = np.cumsum([len(part["y"]) for part in valid])[:-1]
    distances = np.concatenate([part["pair"][:, 2] for part in valid])
    progress.update(baseline=baseline, goal=target, validation=panel, training=a+b)
    use = len(progress["trials"])
    limit = None if args.trials is None else use+args.trials
    while limit is None or use < limit:
        if stop.exists():
            print("ADAPTIVE PAUSED", flush=True)
            return
        rng = np.random.default_rng(510499+use)
        if use < 3:
            sharpness, depth, rounds, emphasis, width = (.6, 1., 1.5)[use], 8, 420, 1.2, 166
            route = features[use]
            proposal = "initial"
        elif use % 2 == 0:
            latest = sorted(progress["trials"], key=lambda row: row["evaluation"]["candidate"]["auprc"],
                            reverse=True)
            parent = latest[int(rng.integers(min(4, len(latest))))]
            sharpness = float(np.clip(parent["sharpness"] * np.exp(rng.normal(0., .35)), .25, 3.5))
            depth = int(np.clip(parent["depth"] + rng.integers(-1, 2), 5, 11))
            rounds = int(np.clip(parent["rounds"] + rng.choice((-80, 0, 80)), 240, 760))
            emphasis = float(np.clip(parent["near_training_weight"] + rng.normal(0., .4), 1., 3.))
            width = int(rng.choice((118, 142, 166)))
            route = parent["route"]
            proposal = parent["model"]
        else:
            sharpness = float(rng.uniform(.35, 2.8))
            depth = int(rng.integers(6, 11))
            rounds = int(rng.choice((320, 420, 520, 640)))
            emphasis = float(rng.uniform(1., 2.8))
            width = int(rng.choice((118, 142, 166)))
            route = features[int(rng.integers(len(features)))]
            proposal = "independent"
        number = 2401+use
        name = f"T1I{number}"
        stage = f"ap15_preprocessing/adaptive/{name}"
        folder = OUT/stage
        for part in train+valid:
            per_candidate(part, sharpness, route)
        for part in train:
            d = part["pair"][:, 2]
            part["training_weight"] = (1.+(emphasis-1.)*np.exp(-((d-3.65)/.75)**2)).astype(np.float32)
        print("ADAPTIVE CUDA", name, sharpness, route, depth, rounds, flush=True)
        config = (f"xgb-rounds-{rounds}", width, "hb-origin-stacked-adaptive", False, depth, 1.)
        if not (folder/"selection.json").exists():
            explore(stage, (config,), number, train, valid)
        record = json.loads((folder/"selection.json").read_bytes())
        raw = np.concatenate(predict(valid, folder, record))
        best = (baseline["candidate"]["auprc"], None, None, 0., p)
        for mode, delta in (("direct", raw-p), ("residual", raw-r)):
            for cut in (4.1, 4.5, 5., 6.1):
                for w in (.03125, .0625, .125, .25, .5):
                    q = np.clip(p+(distances < cut)*w*delta, 1e-9, 1.-1e-9)
                    ap = float(average_precision_score(y, q))
                    if ap > best[0]:
                        best = (ap, mode, cut, w, q)
        ap, mode, cut, weight, q = best
        chosen = dict(model=name, route=route, sharpness=sharpness, depth=depth, rounds=rounds,
                      near_training_weight=emphasis, proposal=proposal, mode=mode, cutoff=cut, mixture_weight=weight,
                      standalone=record["validation"], evaluation=validation_report(valid, np.split(q, ends)))
        progress["trials"].append(chosen)
        if progress["best"] is None or ap > progress["best"]["evaluation"]["candidate"]["auprc"]:
            progress["best"] = chosen
        if record["validation"]["candidate"]["auprc"] > ap:
            unblended_ap = record["validation"]["candidate"]["auprc"]
            if unblended_ap > progress["best"]["evaluation"]["candidate"]["auprc"]:
                progress["best"] = dict(chosen, evaluation=record["validation"], mode="standalone")
        progress["goal_reached"] = progress["best"]["evaluation"]["candidate"]["auprc"] >= target
        with NamedTemporaryFile(dir=RUN, delete=False) as temp:
            next_checkpoint = Path(temp.name)
        dump(next_checkpoint, progress)
        next_checkpoint.replace(checkpoint)
        print("ADAPTIVE RESULT", name, ap, "target", target, "reached", progress["goal_reached"], flush=True)
        use += 1
        if progress["goal_reached"]:
            freeze_test(progress["best"])
            return


if __name__ == "__main__":
    main()
