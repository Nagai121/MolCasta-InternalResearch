"""Test reverse-time augmentation of the short-path teacher on training proteins."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .data import HISTORICAL, TEST, TRAIN, cell, registry, trajectory
from .features import _mic
from .hb_learned_coordinate_paths import prepare as read_coordinates
from .hb_preprocessing_first_passage import LIMITS, add_features, fit, targets, targets_from_distance
from .hb_preprocessing_kinetic import prepare
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, ROOT, explore, load
from .hb_validation10 import panel10
from .search_events import EXTRA_TRAINING, dump

FOLDER = OUT/"ap15_preprocessing"/"reversible_passage_teacher"


def reverse_targets(part):
    reg = registry(ROOT, part["protein"])
    tid = trajectory(part["protein"], part["replica"])
    folder = ROOT/part["protein"]/"trajectories"/tid/"hb-reverse-passage"
    folder.mkdir(exist_ok=True)
    stamp = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    path = folder/f"100-{stamp}.npz"
    if path.is_file():
        with np.load(path) as data:
            if np.array_equal(data["pair"], part["pair"]) and np.array_equal(data["origin"], part["origin"]):
                return data["response"]
    response = []
    for start, end in zip(np.r_[0, part["ends"][:-1]], part["ends"]):
        if start == end:
            continue
        origin = int(part["origin"][start])
        if origin < 10:
            raise ValueError("Origin too early for reverse-time training")
        block = next(reg.blocks(tid, start=origin-10, stop=origin+1, chunk_frames=11))
        index = [9, 7, 5, 0]
        if not np.allclose(block.time[10]-block.time[index], [100., 300., 500., 1000.], atol=.01, rtol=0):
            raise ValueError("Unexpected reverse time grid")
        a, b = part["pair"][start:end, :2].astype(np.intp).T
        distances = np.column_stack([np.linalg.norm(_mic(block.positions[k, b]-block.positions[k, a],
                                                         cell(block.box[k])), axis=1) for k in index])
        response.append(targets_from_distance(distances))
    values = np.concatenate(response)
    with NamedTemporaryFile(dir=folder, delete=False) as temp:
        np.savez(temp, pair=part["pair"], origin=part["origin"], response=values)
    Path(temp.name).replace(path)
    return values


def add_reversible(parts, folder=FOLDER):
    existing = [(p.get("passage"), p.get("passage_union")) for p in parts]
    add_features(parts, folder)
    for p, (prior, union) in zip(parts, existing, strict=True):
        p["reversible"] = p.pop("passage")
        p["reversible_union"] = p.pop("passage_union")
        if prior is not None:
            p["passage"], p["passage_union"] = prior, union


def teacher_prep(part):
    prepare(part, 100)
    read_coordinates(part, True)
    forward, reverse = targets(part), reverse_targets(part)
    part["passage_target"] = .65*forward+.35*reverse
    part["reverse_diff"] = int(np.count_nonzero(forward[:, 16] != reverse[:, 16]))
    for key in ("sites", "coarse", "teacher"):
        del part[key]


def main():
    training = TRAIN + ADDITIONAL_TRAINING + EXTRA_TRAINING
    for source in ("diverse_training_panel", "volume_training_panel"):
        training += tuple(json.loads((OUT/f"{source}.json").read_bytes())["proteins"])
    teacher = tuple(p for source in ("volume_96_training_panel", "volume_128_training_panel")
                    for p in json.loads((OUT/f"{source}.json").read_bytes())["proteins"])
    panel = panel10()
    if len(set(training+teacher)) != len(training+teacher) or set(training+teacher) & set(panel+TEST+HISTORICAL):
        raise ValueError("Learning and evaluation panels overlap")
    FOLDER.mkdir(parents=True, exist_ok=True)
    record = FOLDER/"fit.json"
    if not record.exists():
        parts = load(teacher, 100, geometry=True)
        with ThreadPoolExecutor(3) as pool:
            for p, _ in zip(parts, pool.map(teacher_prep, parts), strict=True):
                print("REVERSE INPUTS", p["protein"], p["replica"], flush=True)
        dump(record, dict(proteins=teacher, limits=LIMITS, reverse_weight=.35,
                          forward_reverse_1ns_disagreements=sum(p["reverse_diff"] for p in parts),
                          **fit(parts, FOLDER)))
        del parts
    train, valid = (load(group, 100, geometry=True) for group in (training, panel))
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda p: prepare(p, 100), train+valid))
    add_reversible(train+valid)
    for i, kind in ((2321, "reversible"), (2322, "reversible_union")):
        location = f"ap15_preprocessing/T1I{i}"
        if not (OUT/location/"selection.json").exists():
            explore(location, (("xgb-rounds-420", 166, f"hb-origin-stacked-{kind}", False, 8, 1.),),
                    i, train, valid)


if __name__ == "__main__":
    main()
