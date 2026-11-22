"""Scale atom-coordinate preprocessing to separate 64-protein teacher and fit sets."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .data import HISTORICAL, TEST, TRAIN
from .hb_learned_coordinate_paths import fit, prepare as read_coordinates, prepare_features
from .hb_preprocessing_search import prepare as prepare_static
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, explore, load
from .hb_validation10 import panel10
from .search_events import EXTRA_TRAINING, dump

STAGE = OUT/"ap15_preprocessing"/"coordinate_teacher"


def add_features(parts):
    ledger = json.loads((STAGE/"fit.json").read_bytes())
    if hashlib.sha256((STAGE/"generator.pt").read_bytes()).hexdigest() != ledger["sha256"]:
        raise ValueError("Coordinate generator checkpoint changed")
    for part in parts:
        read_coordinates(part, False)
    prepare_features(parts, STAGE)
    for part in parts:
        for idea in (22, 24, 25):
            part[f"coordinate{idea}"] = np.column_stack((part[f"learnedcoord{idea}"],
                                                        part["explicit_context"]))


def main():
    panels = {name: tuple(json.loads((OUT / f"{name}_training_panel.json").read_bytes())["proteins"])
              for name in ("diverse", "volume", "volume_96", "volume_128")}
    training = TRAIN + ADDITIONAL_TRAINING + EXTRA_TRAINING + panels["diverse"] + panels["volume"]
    teachers = panels["volume_96"] + panels["volume_128"]
    panel = panel10()
    if len(set(training+teachers)) != len(training+teachers) or set(training+teachers) & set(panel+TEST+HISTORICAL):
        raise ValueError("Train, teacher and evaluation panels overlap")
    STAGE.mkdir(parents=True, exist_ok=True)
    record = STAGE/"fit.json"
    if not record.exists():
        source = load(teachers, 100, geometry=True)
        with ThreadPoolExecutor(3) as pool:
            for part, _ in zip(source, pool.map(lambda p: read_coordinates(p, True), source), strict=True):
                print("COORDINATE TEACHER", part["protein"], part["replica"], flush=True)
        dump(record, dict(teachers=teachers, training=training, validation=panel, **fit(source, STAGE)))
        del source
    train, valid = (load(group, 100, geometry=True) for group in (training, panel))
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda p: prepare_static(p, 100), train+valid))
    add_features(train+valid)
    for i, method in enumerate((22, 24, 25), 2191):
        stage = f"ap15_preprocessing/T1I{i}"
        if not (OUT/stage/"selection.json").exists():
            config = ("xgb-rounds-420", 166, f"hb-origin-stacked-coordinate{method}", False, 8, 1.)
            explore(stage, (config,), i, train, valid)


if __name__ == "__main__":
    main()
