"""Distill sampled 1–5 ns contact distributions into an origin-only preprocessor."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .data import HISTORICAL, TEST, TRAIN, cell, registry, topology, trajectory
from .features import _mic, _pd
from .hb_preprocessing_first_passage import LIMITS, add_features, fit, targets_from_distance
from .hb_preprocessing_kinetic import prepare
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, ROOT, explore, load
from .hb_validation10 import panel10
from .search_events import EXTRA_TRAINING, dump

FOLDER = OUT/"ap15_preprocessing"/"contact_distribution_teacher"
COMPETITION = FOLDER.with_name("contact_competition_teacher")
OFFSETS = (10, 20, 30, 50)


def teacher(part, competition=False):
    prepare(part, 100)
    reg = registry(ROOT, part["protein"])
    tid = trajectory(part["protein"], part["replica"])
    if competition:
        ctx = topology(reg.atoms(tid).to_pydict())[2]
        donors, acceptors, cross = (ctx[i] for i in (5, 9, 13))
    rows = []
    for start, end in zip(np.r_[0, part["ends"][:-1]], part["ends"], strict=True):
        if start == end:
            continue
        t = int(part["origin"][start])
        a, b = part["pair"][start:end, :2].astype(np.intp).T
        distances = []
        for offset in OFFSETS:
            block = next(reg.blocks(tid, start=t+offset, stop=t+offset+1))
            xyz = block.positions[0]
            distances.append(np.linalg.norm(_mic(xyz[b]-xyz[a], cell(block.box[0])), axis=1))
            if competition and offset == OFFSETS[0]:
                present = (_pd(xyz[donors], xyz[acceptors], cell(block.box[0])) <= 3.5) & cross
                donor_count = np.bincount(donors, weights=present.sum(axis=1), minlength=len(xyz))
                acceptor_count = np.bincount(acceptors, weights=present.sum(axis=0), minlength=len(xyz))
        values = np.column_stack(distances)
        if not np.array_equal(values[:, 0] <= 3.5, part["y"][start:end]):
            raise ValueError(f"1 ns teacher does not match labels for {tid}")
        target = targets_from_distance(values)
        if competition:
            formed = values[:, 0] <= 3.5
            donor_rival = donor_count[a] > formed
            acceptor_rival = acceptor_count[b] > formed
            target[:, 24:] = np.column_stack((donor_rival, acceptor_rival,
                                               formed & ~donor_rival, formed & ~acceptor_rival))
        rows.append(target)
    part["passage_target"] = np.concatenate(rows)


def add_distribution(parts, competition=False):
    existing = [(p.get("passage"), p.get("passage_union")) for p in parts]
    add_features(parts, COMPETITION if competition else FOLDER)
    name = "distribution_competition" if competition else "distribution_long"
    for p, (prior, union) in zip(parts, existing, strict=True):
        p[name] = p.pop("passage")
        p[name+"_union"] = p.pop("passage_union")
        if prior is not None:
            p["passage"], p["passage_union"] = prior, union


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--competition", action="store_true")
    args = parser.parse_args()
    train = TRAIN+ADDITIONAL_TRAINING+EXTRA_TRAINING
    teachers = ()
    for source in ("diverse_training_panel", "volume_training_panel", "volume_96_training_panel",
                   "volume_128_training_panel"):
        group = tuple(json.loads((OUT/f"{source}.json").read_bytes())["proteins"])
        if source in ("volume_96_training_panel", "volume_128_training_panel"):
            teachers += group
        else:
            train += group
    panel = panel10()
    if len(set(train+teachers)) != len(train+teachers) or set(train+teachers) & set(panel+TEST+HISTORICAL):
        raise ValueError("Learning overlaps reserved panels")
    folder = COMPETITION if args.competition else FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    record = folder/"fit.json"
    if not record.exists():
        parts = load(teachers, 100, geometry=True)
        with ThreadPoolExecutor(3) as pool:
            for p, _ in zip(parts, pool.map(lambda p: teacher(p, args.competition), parts), strict=True):
                print("DISTRIBUTION TEACHER", p["protein"], p["replica"], flush=True)
        head = 1 if args.competition else 16
        dump(record, dict(proteins=teachers, times_ns=(1., 2., 3., 5.), limits=LIMITS,
                          competition=args.competition, emphasized_head=head,
                          **fit(parts, folder, emphasized_head=head)))
        del parts
    else:
        if tuple(json.loads(record.read_bytes())["proteins"]) != teachers:
            raise ValueError("Teacher panel changed")
    training, validation = (load(g, 100, geometry=True) for g in (train, panel))
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda p: prepare(p, 100), training+validation))
    add_distribution(training+validation, args.competition)
    first = 2395 if args.competition else 2393
    name = "distribution_competition" if args.competition else "distribution_long"
    for index, block in enumerate((name, name+"_union"), first):
        stage = f"ap15_preprocessing/T1I{index}"
        if not (OUT/stage/"selection.json").exists():
            explore(stage, (("xgb-rounds-420", 166, f"hb-origin-stacked-{block}", False, 8, 1.),),
                    index, training, validation)


if __name__ == "__main__":
    main()
