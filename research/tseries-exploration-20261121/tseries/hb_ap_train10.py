"""Fit AP search variants with fixed, independent training and validation panels."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .data import TRAIN, acquire
from .hb_cloud import add_cloud
from .hb_directional import add_directional
from .hb_occupied import add_occupied
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, ROOT, explore, load
from .hb_validation10 import panel10, reserved_proteins
from .hb_volume import choose
from .search_events import EXTRA_TRAINING


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--explicit", action="store_true")
    parser.add_argument("--explicit-context", action="store_true")
    parser.add_argument("--size", type=int, choices=(32, 64, 128, 144, 176))
    parser.add_argument("--prepare-extra", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    depth_modes = parser.add_mutually_exclusive_group()
    depth_modes.add_argument("--deep", action="store_true")
    depth_modes.add_argument("--depth-sweep", action="store_true")
    depth_modes.add_argument("--dense-late", action="store_true")
    depth_modes.add_argument("--long-boost", action="store_true")
    depth_modes.add_argument("--soft-boost", action="store_true")
    depth_modes.add_argument("--narrow-boost", action="store_true")
    args = parser.parse_args()
    size = args.size or (64 if args.explicit else 32)
    if (size != 32) != args.explicit:
        parser.error("--explicit requires an expanded training panel; 32 is the non-explicit setting")
    if args.explicit_context and (not args.explicit or size not in (128, 144)):
        parser.error("--explicit-context requires --explicit with 128 or 144 proteins")
    if args.prepare_extra and size not in (144, 176):
        parser.error("--prepare-extra is for the 144- or 176-protein panel")
    if args.prepare_only and not args.prepare_extra:
        parser.error("--prepare-only requires --prepare-extra")
    if (args.deep or args.depth_sweep or args.dense_late or args.long_boost
            or args.soft_boost or args.narrow_boost) and (
            not args.explicit or size != 144 or (args.explicit_context and not args.deep)):
        parser.error("depth trials require --explicit --size 144")
    panel = panel10()
    extra = tuple(json.loads((OUT / "diverse_training_panel.json").read_text(encoding="utf-8"))["proteins"])
    if size >= 64:
        extra += tuple(json.loads((OUT / "volume_training_panel.json").read_text(encoding="utf-8"))["proteins"])
    if size >= 128:
        for name in ("volume_96_training_panel", "volume_128_training_panel"):
            extra += tuple(json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))["proteins"])
    for stage, quotas in ((144, (4, 0, 7, 5)), (176, (8, 0, 14, 10))):
        if size < stage:
            break
        added = tuple(choose(reserved_proteins() + panel, OUT / f"ap10_volume_{stage}_training_panel.json",
                             per_class=quotas))
        extra += added
        print("AP_EXTRA_TRAINING", added, flush=True)
        if args.prepare_extra:
            with ThreadPoolExecutor(3) as executor:
                for protein, _ in zip(added, executor.map(lambda p: acquire(ROOT, p), added), strict=True):
                    print("AP_ACQUIRED", protein, flush=True)
    middle = EXTRA_TRAINING + ADDITIONAL_TRAINING
    training = TRAIN + middle + extra
    if len(training) != size or len(set(training)) != size:
        raise ValueError("Unexpected number of distinct training proteins")
    if set(panel) & set(training):
        raise ValueError("Validation proteins are present in training")
    if args.prepare_only:
        return
    groups_by_stride = ((TRAIN, 25), (middle, 50), (extra, 100))
    if args.dense_late:
        dense = tuple(json.loads((OUT / "volume_128_training_panel.json").read_text(encoding="utf-8"))["proteins"])
        ordinary = tuple(protein for protein in extra if protein not in set(dense))
        groups_by_stride = ((TRAIN, 25), (middle + dense, 50), (ordinary, 100))
    groups = [(load(names, stride, targets=args.soft_boost, geometry=True), stride)
              for names, stride in groups_by_stride]
    valid = load(panel, 100, geometry=True)
    print("AP_TRAIN_DATA", size, "training proteins,", len(panel), "validation proteins", flush=True)
    all_parts = [*groups, (valid, 100)]

    def prepare(part, stride):
        add_cloud(part, stride)
        add_directional(part, stride)
        add_occupied(part, stride)

    with ThreadPoolExecutor(3) as executor:
        jobs = [executor.submit(prepare, part, stride) for parts, stride in all_parts for part in parts]
        for job in jobs:
            job.result()
    print("AP_GEOMETRY_READY", flush=True)
    if args.explicit:
        from .hb_explicit_hydrogen import add_explicit

        with ThreadPoolExecutor(3) as executor:
            jobs = [executor.submit(add_explicit, part, stride)
                    for parts, stride in all_parts for part in parts]
            for job in jobs:
                job.result()
        print("AP_EXPLICIT_READY", flush=True)
    if args.explicit_context:
        from .hb_explicit_context import add_explicit_context

        for parts, _ in all_parts:
            for part in parts:
                add_explicit_context(part)
    train = [part for parts, _ in groups for part in parts]
    if size == 176:
        from .hb_scaling import take_groups

        control = json.loads((OUT / "ap10_train_1732" / "selection.json").read_text(encoding="utf-8"))
        train = take_groups(train, control["fit"]["train_rows"], 27182)
        del groups, all_parts
        print("AP_MATCHED_TRAINING_ROWS", sum(len(part["y"]) for part in train), flush=True)
    counts = {protein: sum(len(p["y"]) for p in train if p["protein"] == protein) for protein in training}
    median = np.median(list(counts.values()))
    variants = ((0., 2., 118, 6), (.5, 2.5, 166, 6), (.5, 1., 142, 8))
    if args.explicit:
        variants = ((0., 1., 118, 6), (.5, 1.75, 166, 6))
    starts = {(32, False): 1551, (64, False): 1581, (128, False): 1671, (128, True): 1681,
              (144, False): 1691, (144, True): 1701, (176, False): 1791}
    first = starts[size, args.explicit_context]
    selector = "xgb"
    if args.deep:
        variants = ((0., 1., 166, 7), (.25, 1.25, 166, 8))
        first, selector = (1801 if args.explicit_context else 1731), "xgb-rounds-420"
    elif args.depth_sweep:
        variants = ((.25, 1.25, 166, 9), (.25, 1.25, 166, 10))
        first, selector = 1761, "xgb-rounds-600"
    elif args.dense_late:
        variants = ((.25, 1.25, 166, 8),)
        first, selector = 1781, "xgb-rounds-420"
    elif args.long_boost:
        variants = ((.25, 1.25, 166, 8),)
        first, selector = 1782, "xgb-rounds-800"
    elif args.soft_boost:
        variants = ((.25, 1.25, 166, 8),)
        first, selector = 1792, "xgb-soft-tune-0.15-0.15-420"
    elif args.narrow_boost:
        variants = ((.25, 1.25, 118, 8),)
        first, selector = 1851, "xgb-rounds-700"
    elif size == 176:
        variants = ((.25, 1.25, 166, 8),)
        selector = "xgb-rounds-420"
    for index, (strength, scale, width, depth) in enumerate(variants, first):
        for part in train:
            group = np.clip((median / counts[part["protein"]]) ** strength, .3, 3.)
            close = part["pair"][:, 2] < 4.25
            part["training_weight"] = (group * np.where(close, scale, 1.)).astype(np.float32)
        representation = "hb-origin-stacked-explicit" if args.explicit else "hb-origin-stacked-directional"
        if args.explicit_context:
            representation = "hb-origin-stacked-explicit_context"
        config = (selector, width, representation, False, depth, 1.)
        explore(f"ap10_train_{index}", (config,), index, train, valid)


if __name__ == "__main__":
    main()
