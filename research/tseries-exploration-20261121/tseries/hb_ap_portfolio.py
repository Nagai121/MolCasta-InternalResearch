"""Fit a small conditional mixture on independent calibration proteins."""
import argparse
import hashlib
import json

import numpy as np

from .hb_cloud import add_cloud
from .hb_directional import add_directional
from .hb_ensemble_calibration import assemble, distance_context, fit, members, predict_calibrated, role_context
from .hb_occupied import add_occupied
from .hb_single_structure import OUT, load, validation_report
from .hb_validation10 import panel10
from .search_events import dump


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--expanded", action="store_true")
    modes.add_argument("--deep", action="store_true")
    args = parser.parse_args()
    valid_panel = panel10()
    cal_panel = tuple(json.loads((OUT / "ap10_calibration_panel.json").read_text(encoding="utf-8"))["proteins"])
    if set(cal_panel) & set(valid_panel):
        raise ValueError("Calibration overlaps validation")
    cal = load(cal_panel, 100, geometry=True)
    valid = load(valid_panel, 100, geometry=True)
    for part in cal + valid:
        add_cloud(part, 100)
        add_directional(part, 100)
        add_occupied(part, 100)
    current_share = .10 if args.deep else .20 if args.expanded else .55
    additions = (("stacked_volume_128", "T1I1441", .30), ("transition_volume", "T1I1341", .15))
    if args.expanded or args.deep:
        from .hb_explicit_context import add_explicit_context
        from .hb_explicit_hydrogen import add_explicit

        for part in cal + valid:
            add_explicit(part, 100)
            add_explicit_context(part)
        additions = (("ap10_graph_expanded", "T1I1711", .22),
                     ("ap10_train_1691", "T1I1691", .20),
                     ("ap10_train_1682", "T1I1682", .10),
                     ("distribution_volume", "T1I1193", .10),
                     ("transition_volume", "T1I1343", .10),
                     ("ap10_window_1663", "T1I1663", .08))
    if args.deep:
        additions = (("ap10_train_1732", "T1I1732", .25),
                     ("ap10_train_1761", "T1I1761", .10),
                     ("ap10_train_1762", "T1I1762", .15),
                     ("ap10_graph_weighted", "T1I1742", .20),
                     ("ap10_graph_expanded", "T1I1711", .10),
                     ("ap10_distribution_expanded", "T1I1721", .10))
    components = [(current_share * weight, folder, row) for weight, folder, row in members("T1I2006")]
    for stage, name, weight in additions:
        base_folder = OUT / stage
        row = json.loads((base_folder / "validation.json").read_text(encoding="utf-8"))[name]
        components.append((weight, base_folder, row))
    scores = np.concatenate(assemble(cal, components))
    distances = np.concatenate([distance_context(p) for p in cal])
    roles = np.concatenate([role_context(p) for p in cal])
    truth = np.concatenate([part["y"] for part in cal])
    initial = [weight for weight, _, _ in components]
    counts = {name: sum(len(part["y"]) for part in cal if part["protein"] == name) for name in cal_panel}
    row_weights = np.concatenate([np.full(len(part["y"]), len(truth) / (len(counts) * counts[part["protein"]]),
                                           dtype=np.float32) for part in cal])
    folder = OUT / ("ap10_portfolio_deep" if args.deep else
                    "ap10_portfolio_expanded" if args.expanded else "ap10_portfolio")
    folder.mkdir(exist_ok=True)
    records = {}
    modes = ("temperature", "distance", "role") if args.expanded or args.deep else (
        "temperature", "role", "role-tail")
    first = 1811 if args.deep else 1751 if args.expanded else 1611
    for index, mode in enumerate(modes, first):
        params, seconds = fit(scores, distances, truth, initial, row_weights, mode, roles)
        name = f"T1I{index}"
        path = folder / f"{name}.json"
        dump(path, dict(parameters=params, calibration=cal_panel, source_model="T1I2006",
                        components=[dict(folder=p.name, record=row) for _, p, row in components]))
        row = dict(config=("hb-calibration", 118, "hb-origin-calibration", False, 0, 1.),
                   fit=dict(checkpoint=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            cuda="cuda:0", updater="Adam", fit_seconds=seconds, train_rows=len(truth),
                            option=mode))
        row["validation"] = validation_report(valid, predict_calibrated(valid, folder, row))
        records[name] = row
        dump(folder / "validation.json", records)
        print(name, row["validation"]["candidate"], flush=True)


if __name__ == "__main__":
    main()
