"""Run the best preprocessing families on the larger existing ATLAS panel."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .data import HISTORICAL, TEST, TRAIN
from .hb_preprocessing_kinetic import prepare
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, explore, load
from .hb_validation10 import panel10
from .search_events import EXTRA_TRAINING, dump


def main():
    parser = argparse.ArgumentParser()
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--dense", action="store_true")
    sampling.add_argument("--max-panel", action="store_true")
    args = parser.parse_args()
    training = TRAIN + ADDITIONAL_TRAINING + EXTRA_TRAINING
    names = ("diverse_training_panel", "volume_training_panel", "volume_96_training_panel",
             "volume_128_training_panel")
    if args.max_panel:
        names += ("ap10_volume_144_training_panel", "ap10_volume_176_training_panel")
    for name in names:
        training += tuple(json.loads((OUT / f"{name}.json").read_bytes())["proteins"])
    panel = panel10()
    if len(set(training)) != len(training) or set(training) & set(panel + TEST + HISTORICAL):
        raise ValueError("Training and reserved panels overlap")
    if args.dense:
        middle = ADDITIONAL_TRAINING + EXTRA_TRAINING
        group_plan = ((TRAIN, 25), (middle, 50), (training[len(TRAIN)+len(middle):], 100))
    else:
        group_plan = ((training, 100),)
    groups = [(load(names, stride, geometry=True), stride) for names, stride in group_plan]
    valid = load(panel, 100, geometry=True)
    train = [part for parts, _ in groups for part in parts]
    tasks = [(part, stride) for parts, stride in (*groups, (valid, 100)) for part in parts]

    def prepare_shared(part, stride):
        prepare(part, stride)
        union = part["kinetic_closure"]
        for name in ("explicit_context", "matching", "compliance_union"):
            width = part[name].shape[1]
            part[name] = union[:, -width:]
        for name in ("corridor", "corridor_matching", "compliance"):
            del part[name]

    with ThreadPoolExecutor(3) as pool:
        for (part, _), _ in zip(tasks, pool.map(lambda p: prepare_shared(*p), tasks), strict=True):
            print("SCALE INPUTS", part["protein"], part["replica"], flush=True)
    stamp = "max_panel_split.json" if args.max_panel else "dense_split.json" if args.dense else "scale_split.json"
    dump(OUT/"ap15_preprocessing"/stamp, dict(training=training, validation=panel, stride_plan=group_plan))
    counts = {p: sum(len(q["y"]) for q in train if q["protein"] == p) for p in training}
    median = np.median(list(counts.values()))
    for part in train:
        d = part["pair"][:, 2]
        part["training_weight"] = (np.clip((median/counts[part["protein"]])**.25, .4, 2.5)
                                   * np.where(d < 4.25, 1.25, 1.)).astype(np.float32)
    first = 2261 if args.max_panel else 2211 if args.dense else 2141
    for i, block in enumerate(("explicit_context", "matching", "compliance_union", "kinetic_closure"), first):
        stage = f"ap15_preprocessing/T1I{i}"
        if not (OUT/stage/"selection.json").exists():
            explore(stage, (("xgb-rounds-420", 166, f"hb-origin-stacked-{block}", False, 8, 1.),),
                    i, train, valid)


if __name__ == "__main__":
    main()
