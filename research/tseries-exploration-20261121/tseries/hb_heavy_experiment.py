"""Fit a matched static control and an origin-only heavy-atom dynamics selector."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np

from .data import HISTORICAL, TEST, TRAIN, cell, registry, trajectory
from .hb_ap_replay import replay
from .hb_cloud import add_cloud
from .hb_directional import add_directional
from .hb_explicit_context import add_explicit_context
from .hb_explicit_hydrogen import add_explicit
from .hb_heavy_dynamics import features
from .hb_occupied import add_occupied
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, ROOT, explore, load, predict, validation_report
from .hb_validation10 import panel10
from .search_events import dump


def prepare(part, stride, generator, names, cache_name):
    add_cloud(part, stride)
    add_directional(part, stride)
    add_occupied(part, stride)
    reg = registry(ROOT, part["protein"])
    tid = trajectory(part["protein"], part["replica"])
    folder = ROOT / part["protein"] / "trajectories" / tid / cache_name
    folder.mkdir(exist_ok=True)
    key = hashlib.sha256(Path(generator.__code__.co_filename).read_bytes()).hexdigest()[:16]
    path = folder / f"{stride}-{key}.npz"
    if path.is_file():
        with np.load(path) as cache:
            if np.array_equal(cache["pair"], part["pair"]) and np.array_equal(cache["origin"], part["origin"]):
                for i, name in enumerate(names):
                    part[name] = cache["values"][:, i*8:(i+1)*8]
                return
    atoms = reg.atoms(tid).to_pydict()
    rows = []
    for start, end in zip(np.r_[0, part["ends"][:-1]], part["ends"]):
        if start == end:
            continue
        origin = int(part["origin"][start])
        block = next(reg.blocks(tid, start=origin, stop=origin + 1))
        rng = np.random.default_rng([506166, int(part["replica"]), origin])
        generated = generator(block.positions[0], cell(block.box[0]), part["pair"][start:end], atoms, rng)
        rows.append(np.column_stack(list(generated.values())) if isinstance(generated, dict) else generated)
    values = np.concatenate(rows)
    for i, name in enumerate(names):
        part[name] = values[:, i*8:(i+1)*8]
    with NamedTemporaryFile(dir=folder, delete=False) as temporary:
        np.savez(temporary, pair=part["pair"], origin=part["origin"], values=values)
    Path(temporary.name).replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=("heavy", "elastic", "rotamer", "local", "mixed", "backbone"),
                        default="heavy")
    args = parser.parse_args()
    if args.group == "elastic":
        from .hb_elastic_paths import features as generator
        options = tuple((1940+i, f"elastic{i}") for i in range(11, 16))
        category = "ideas_11_15"
        cache_name = "hb-elastic-paths"
    elif args.group == "rotamer":
        from .hb_rotamer_paths import features as generator
        options = ((1948, "rotamer"),)
        category = "idea_08"
        cache_name = "hb-rotamer-paths"
    elif args.group == "local":
        from .hb_local_dynamics import features as generator
        options = tuple((1940+i, f"local{i}") for i in (4, 16, 17, 18, 19, 20))
        category = "ideas_04_16_20"
        cache_name = "hb-local-dynamics"
    elif args.group == "mixed":
        from .hb_multiresolution_paths import features as generator
        options = tuple((1940+i, f"mixed{i}") for i in (3, 5))
        category = "ideas_03_05"
        cache_name = "hb-multiresolution-paths"
    elif args.group == "backbone":
        from .hb_internal_paths import features as generator
        options = tuple((1940+i, f"backbone{i}") for i in (6, 7, 9, 10))
        category = "ideas_06_07_09_10"
        cache_name = "hb-internal-paths"
    else:
        generator = features
        options = ((1941, "heavymd"),)
        category = "idea_02"
        cache_name = "hb-heavy-dynamics"
    panel = panel10()
    training = TRAIN + ADDITIONAL_TRAINING
    if set(training) & set(panel + TEST + HISTORICAL):
        raise ValueError("Overlapping protein partitions")
    started = perf_counter()
    train = load(training, 100, geometry=True)
    valid = load(panel, 100, geometry=True)
    for part in train + valid:
        begin = perf_counter()
        prepare(part, 100, generator, [name for _, name in options], cache_name)
        print("PREP", part["protein"], part["replica"], len(part["pair"]),
              round(perf_counter()-begin, 2), flush=True)
    feature_seconds = perf_counter() - started
    for part in valid:
        add_explicit(part, 100)
        add_explicit_context(part)
    frozen = json.loads((OUT/"selections/T1I2007/ap_recipe.json").read_bytes())
    _, baseline = replay(valid, frozen)
    metrics = validation_report(valid, baseline)["candidate"]
    if not np.isclose(metrics["auprc"], frozen["best"]["auprc"], atol=1e-12, rtol=0):
        raise ValueError("Frozen T1I2007 score changed")
    stage = f"trajectory_mechanistic/{category}"
    (OUT / stage).mkdir(parents=True, exist_ok=True)
    report = dict(validation=panel, training=training, cpu_feature_seconds=feature_seconds,
                  baseline=metrics, models={})
    for number, name in ((1940, "directional"), *options):
        location = "trajectory_mechanistic/idea_02/directional" if number == 1940 else f"{stage}/{name}"
        if not (OUT / location / "selection.json").is_file():
            explore(location, (("xgb", 118, f"hb-origin-stacked-{name}", False, 6, 1.),),
                    number, train, valid)
        path = OUT / location
        selected = json.loads((path/"selection.json").read_bytes())
        probability = predict(valid, path, selected)
        mixtures = {str(w): validation_report(valid, [p + w*(q-p) for p, q in zip(baseline, probability)])
                    for w in (.03125, .0625, .125, .25)}
        report["models"][name] = dict(record=selected, mixtures=mixtures)
        dump(OUT / stage / "comparison.json", report)
        print("COMPLETE", name, selected["validation"]["candidate"], flush=True)


if __name__ == "__main__":
    main()
