"""Replay the 24 physical and learned trajectory selectors on the fixed panel."""
import hashlib
import json
from time import perf_counter

import numpy as np
from sklearn.metrics import average_precision_score

from .data import TRAIN
from .hb_ap_replay import replay
from .hb_explicit_context import add_explicit_context
from .hb_explicit_hydrogen import add_explicit
from .hb_heavy_experiment import prepare
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, load, predict, validation_report
from .hb_validation10 import panel10
from .search_events import dump


def main():
    from . import (hb_elastic_paths, hb_heavy_dynamics, hb_internal_paths, hb_learned_coordinate_paths,
                   hb_local_dynamics, hb_multiresolution_paths, hb_rotamer_paths)

    panel = panel10()
    root = OUT / "trajectory_mechanistic"
    parts = load(panel, 100, geometry=True)
    groups = (
        ("idea_02", {2: "heavymd"}, "hb-heavy-dynamics", hb_heavy_dynamics.features),
        ("idea_08", {8: "rotamer"}, "hb-rotamer-paths", hb_rotamer_paths.features),
        ("ideas_03_05", {i: f"mixed{i}" for i in (3, 5)}, "hb-multiresolution-paths",
         hb_multiresolution_paths.features),
        ("ideas_04_16_20", {i: f"local{i}" for i in (4, *range(16, 21))}, "hb-local-dynamics",
         hb_local_dynamics.features),
        ("ideas_06_07_09_10", {i: f"backbone{i}" for i in (6, 7, 9, 10)}, "hb-internal-paths",
         hb_internal_paths.features),
        ("ideas_11_15", {i: f"elastic{i}" for i in range(11, 16)}, "hb-elastic-paths",
         hb_elastic_paths.features),
        ("ideas_21_25", {i: f"learnedcoord{i}" for i in range(21, 26)}, None, None),
    )
    for category, names, cache_name, generator in groups:
        if generator is None:
            train = load(TRAIN + ADDITIONAL_TRAINING, 100, geometry=True)
            for part in train + parts:
                hb_learned_coordinate_paths.prepare(part, False)
            hb_learned_coordinate_paths.prepare_features(train + parts, root/category)
        else:
            for part in parts:
                prepare(part, 100, generator, tuple(names.values()), cache_name)
    for part in parts:
        add_explicit(part, 100)
        add_explicit_context(part)

    def run(folder):
        row = json.loads((folder/"selection.json").read_bytes())
        checksum = hashlib.sha256((folder/row["fit"]["checkpoint"]).read_bytes()).hexdigest()
        if checksum != row["fit"]["sha256"]:
            raise ValueError(f"Corrupt selector checkpoint {folder}")
        start = perf_counter()
        scores = predict(parts, folder, row)
        elapsed = perf_counter()-start
        actual = validation_report(parts, scores)
        if actual["candidate"] != row["validation"]["candidate"]:
            raise ValueError(f"Replay differed for {row['name']}")
        return row, scores, elapsed

    control, static, _ = run(root/"idea_02/directional")
    recipe = json.loads((OUT/"selections/T1I2007/ap_recipe.json").read_bytes())
    _, frozen = replay(parts, recipe)
    baseline = validation_report(parts, frozen)
    if not np.isclose(baseline["candidate"]["auprc"], recipe["best"]["auprc"], atol=1e-12, rtol=0):
        raise ValueError("Frozen baseline differed on replay")
    y = np.concatenate([p["y"] for p in parts])
    base = np.concatenate(frozen).astype(np.float64)
    reference = np.concatenate(static).astype(np.float64)
    proteins = np.concatenate([np.repeat(p["protein"], len(p["y"])) for p in parts])
    index = [proteins == protein for protein in panel]
    reference_ap = [average_precision_score(y[mask], reference[mask]) for mask in index]
    draw = np.random.default_rng(22011).integers(0, len(panel), (10000, len(panel)))
    report = dict(validation=panel, baseline=baseline, control=control, results={})
    for category, names, _, _ in groups:
        for number, name in names.items():
            row, score, inference = run(root/category/name)
            q = np.concatenate(score).astype(np.float64)
            ap = np.array([average_precision_score(y[mask], q[mask]) - a
                           for mask, a in zip(index, reference_ap)])
            feat = np.concatenate([p[name] for p in parts])
            if not np.isfinite(feat).all() or np.max(feat.std(axis=0)) <= 0.:
                raise ValueError(f"Degenerate features for idea {number}")
            boundary = np.cumsum([len(p["y"]) for p in parts])[:-1]
            mixes = {}
            for mode, delta in (("direct", q-base), ("residual", q-reference)):
                mixes[mode] = {}
                for weight in (.03125, .0625, .125, .25):
                    scores = np.clip(base+weight*delta, 1e-7, 1.-1e-7)
                    evaluated = validation_report(parts, np.split(scores, boundary))
                    mixes[mode][str(weight)] = dict(metrics=evaluated["candidate"],
                                                   review_at_80=evaluated["screens"][0]["review_at_80"])
            report["results"][str(number)] = dict(model=row["name"], fit=row["fit"],
                metrics=row["validation"]["candidate"], review_at_80=row["validation"]["screens"][0]["review_at_80"],
                cpu_selector_seconds=inference, validation_feature_sd=feat.std(axis=0).tolist(),
                validation_feature_nonzero_fraction=(np.abs(feat) > 1e-5).mean(axis=0).tolist(),
                protein_ap_delta_vs_control=dict(zip(panel, ap.tolist())),
                protein_macro_ap_delta_ci95=np.quantile(ap[draw].mean(axis=1), [.025, .975]).tolist(),
                mixtures=mixes)
            dump(root/"audit.json", report)
            print("REPLAY", number, row["name"], flush=True)
    if set(report["results"]) != {str(i) for i in range(2, 26)}:
        raise ValueError("Missing trajectory selector")


if __name__ == "__main__":
    main()
