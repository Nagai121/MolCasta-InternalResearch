"""Acquire a verified protein expansion and fit the cross-fitted trajectory features."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from .data import HISTORICAL, TEST, TRAIN, acquire
from .hb_preprocessing_first_passage import add_features as add_forward
from .hb_preprocessing_kinetic import prepare
from .hb_preprocessing_passage_crossfit import OTHER as FORWARD_OTHER
from .hb_preprocessing_reversible import add_reversible
from .hb_preprocessing_reversible_crossfit import OTHER as REVERSE_OTHER, make_blocks, validation_features
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, ROOT, explore, load
from .hb_validation10 import panel10, reserved_proteins
from .hb_volume import choose
from .search_events import EXTRA_TRAINING, dump

STAGE = OUT/"ap15_preprocessing"


def proteins():
    a = TRAIN + ADDITIONAL_TRAINING + EXTRA_TRAINING
    b, c = (), ()
    for name in ("diverse_training_panel", "volume_training_panel", "volume_96_training_panel",
                 "volume_128_training_panel", "ap10_volume_144_training_panel",
                 "ap10_volume_176_training_panel"):
        names = tuple(json.loads((OUT/f"{name}.json").read_bytes())["proteins"])
        if name in ("diverse_training_panel", "volume_training_panel"):
            a += names
        elif name in ("volume_96_training_panel", "volume_128_training_panel"):
            b += names
        else:
            c += names
    panel = panel10()
    expanded = tuple(choose(reserved_proteins()+panel, STAGE/"expansion_panel.json", per_class=(4, 0, 7, 5)))
    enrolled = a+b+c+expanded
    if len(enrolled) != 192 or len(set(enrolled)) != len(enrolled) or set(enrolled) & set(panel+TEST+HISTORICAL):
        raise ValueError("Expanded training overlaps an existing panel")
    return a, b, c, expanded, panel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--acquire-only", action="store_true")
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--boundary-weighted", action="store_true")
    variants.add_argument("--near-only", action="store_true")
    args = parser.parse_args()
    STAGE.mkdir(exist_ok=True)
    a, b, c, extra, panel = proteins()
    print("EXPANSION PANEL", extra, flush=True)
    with ThreadPoolExecutor(2) as pool:
        for name, _ in zip(extra, pool.map(lambda protein: acquire(ROOT, protein), extra), strict=True):
            print("EXPANSION ACQUIRED", name, flush=True)
    if args.acquire_only:
        return
    first, second, unseen, valid = (load(names, 100, geometry=True) for names in (a, b, c+extra, panel))
    train = first+second+unseen

    def build(group, fold):
        with ThreadPoolExecutor(3) as pool:
            for offset in range(0, len(group), 18):
                batch = group[offset:offset+18]
                list(pool.map(lambda part: prepare(part, 100), batch))
                if fold is None:
                    validation_features(batch)
                else:
                    if fold == "a":
                        add_reversible(batch)
                        add_forward(batch)
                    else:
                        add_reversible(batch, REVERSE_OTHER)
                        add_forward(batch, FORWARD_OTHER)
                    for p in batch:
                        make_blocks(p, p.pop("reversible")[:, :28], p.pop("passage")[:, :28])
                        del p["reversible_union"], p["passage_union"]
                for p in batch:
                    for field in ("corridor", "matching", "corridor_matching", "compliance",
                                  "compliance_union", "kinetic_closure"):
                        del p[field]
                    print("EXPANSION INPUTS", p["protein"], p["replica"], flush=True)

    build(first, "a")
    build(second, "b")
    build(unseen+valid, None)
    dump(STAGE/"expanded_split.json", dict(teachers=(a, b), training=a+b+c+extra, validation=panel))
    if args.boundary_weighted:
        for p in train:
            d = p["pair"][:, 2]
            positive = p["y"].astype(np.float32)
            shaft = np.exp(-((d-3.85)/.60)**2)
            p["training_weight"] = (1.+.7*shaft+.45*positive*(d >= 4.)).astype(np.float32)
    trials = ((2391, "explicit_context"), (2392, "reverse_forward")) if args.near_only else (
        (2385, "reverse_crossfit"), (2386, "reverse_forward")) if args.boundary_weighted else (
        (2361, "reverse_crossfit"), (2362, "reverse_forward"))
    for index, kind in trials:
        stage = f"ap15_preprocessing/T1I{index}"
        selection = OUT/stage/"selection.json"
        if not selection.exists():
            training = train
            if args.near_only:
                from .hb_preprocessing_outer_experts import sliced
                training = [sliced(p, 3.5, 4.25, kind) for p in train]
                training = [p for p in training if len(p["y"])]
            explore(stage, (("xgb-rounds-420", 166, f"hb-origin-stacked-{kind}", False, 8, 1.),),
                    index, training, valid)
        if args.near_only:
            report = json.loads(selection.read_bytes())
            report.update(training_distance_min=3.5, training_distance_limit=4.25)
            dump(selection, report)


if __name__ == "__main__":
    main()
