"""Compare training-only trajectory window supervision on the fixed ten-protein panel."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from .data import TEST, TRAIN
from .hb_cloud import add_cloud
from .hb_directional import add_directional
from .hb_occupied import add_occupied
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, explore, load
from .hb_validation10 import panel10
from .hb_window_teacher import teacher
from .search_events import EXTRA_TRAINING, dump


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, choices=(64, 128), default=64)
    args = parser.parse_args()
    validation = panel10()
    panels = ("diverse_training_panel", "volume_training_panel")
    if args.size == 128:
        panels += ("volume_96_training_panel", "volume_128_training_panel")
    extra = tuple(
        protein
        for panel in panels
        for protein in json.loads((OUT / f"{panel}.json").read_text(encoding="utf-8"))["proteins"]
    )
    middle = EXTRA_TRAINING + ADDITIONAL_TRAINING
    training = TRAIN + middle + extra
    if set(training) & set(validation + tuple(TEST) + ("1mix_A", "2qt4_A")):
        raise ValueError("Window supervision would include reserved proteins")
    if len(set(training)) != args.size or len(training) != args.size:
        raise ValueError("Unexpected number of distinct training proteins")
    groups = [(load(names, stride, targets=True, geometry=True), stride)
              for names, stride in ((TRAIN, 25), (middle, 50), (extra, 100))]
    valid = load(validation, 100, geometry=True)
    print("WINDOW_DATA", args.size, "proteins", sum(len(parts) for parts, _ in groups),
          "training trajectories", flush=True)
    with ThreadPoolExecutor(3) as pool:
        jobs = [pool.submit(teacher, part, stride) for parts, stride in groups for part in parts]
        for job in jobs:
            job.result()
    print("WINDOW_TEACHERS_READY", flush=True)
    for parts, stride in [*groups, (valid, 100)]:
        for part in parts:
            add_cloud(part, stride)
            add_directional(part, stride)
            add_occupied(part, stride)
    train = [part for parts, _ in groups for part in parts]
    variants = ((0, .15, 118, 6), (0, .35, 166, 6), (2, .55, 118, 6))
    comparison = {}
    first = 1651 if args.size == 64 else 1661
    for index, (column, weight, width, depth) in enumerate(variants, first):
        for part in train:
            part["training_soft_label"] = (1 - weight) * part["y"] + weight * part["window"][:, column]
        config = ("xgb", width, "hb-origin-stacked-directional", False, depth, 1.)
        stage = f"ap10_window_{index}"
        explore(stage, (config,), index, train, valid)
        name = f"T1I{index}"
        report = json.loads((OUT / stage / "validation.json").read_text(encoding="utf-8"))
        comparison[name] = dict(result=report[name], window_column=column, window_weight=weight)
        dump(OUT / f"ap10_window_comparison_{args.size}.json",
             dict(training=training, validation=validation, models=comparison))


if __name__ == "__main__":
    main()
