"""Evaluate saved boosting prefixes on the fixed ten validation proteins."""
import argparse
import hashlib
import json

import xgboost as xgb

from .hb_cloud import add_cloud
from .hb_directional import add_directional
from .hb_explicit_hydrogen import add_explicit
from .hb_occupied import add_occupied
from .hb_single_structure import OUT, load, validation_report
from .hb_validation10 import panel10
from .search_events import dump, view


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=int, choices=(1731, 1732, 1761, 1762, 1781, 1782),
                        action="append")
    args = parser.parse_args()
    panel = panel10()
    parts = load(panel, 100, geometry=True)
    for part in parts:
        add_cloud(part, 100)
        add_directional(part, 100)
        add_occupied(part, 100)
        add_explicit(part, 100)
    output = OUT / "ap10_depth_curve.json"
    results = {}
    if args.model and output.is_file():
        saved = json.loads(output.read_text(encoding="utf-8"))
        if tuple(saved["proteins"]) != panel:
            raise ValueError("Existing curve used a different panel")
        results.update(saved["curves"])
    shortened = {1761: 1763, 1762: 1764, 1782: 1783}
    for number in args.model or (1731, 1732, 1761, 1762, 1781, 1782):
        stage = OUT / f"ap10_train_{number}"
        report = stage / "selection.json"
        if not report.is_file():
            continue
        record = json.loads(report.read_text(encoding="utf-8"))
        model_path = stage / record["fit"]["checkpoint"]
        if hashlib.sha256(model_path.read_bytes()).hexdigest() != record["fit"]["sha256"]:
            raise ValueError(f"Checkpoint changed: {model_path}")
        model = xgb.Booster()
        model.load_model(model_path)
        model.set_param({"device": "cpu", "nthread": 4})
        features = [view(part, record["config"]) for part in parts]
        rounds = model.num_boosted_rounds()
        curve = {}
        for end in sorted({value for value in (240, 320, 420, 500, 600, 700, rounds) if value <= rounds}):
            scores = [model.inplace_predict(matrix, iteration_range=(0, end)) for matrix in features]
            curve[end] = validation_report(parts, scores)["candidate"]
        results[record["name"]] = curve
        print(record["name"], json.dumps(curve), flush=True)
        if number in shortened:
            prefix = max(curve, key=lambda end: curve[end]["auprc"])
            derived = shortened[number]
            name = f"T1I{derived}"
            folder = OUT / f"ap10_train_{derived}"
            folder.mkdir(exist_ok=True)
            checkpoint = folder / f"{name}.ubj"
            model[:prefix].save_model(checkpoint)
            config = [f"xgb-rounds-{prefix}", *record["config"][1:]]
            fit = dict(record["fit"], checkpoint=checkpoint.name,
                       sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                       parent=f"T1I{number}", rounds=prefix, fit_seconds=None,
                       parent_fit_seconds=record["fit"]["fit_seconds"])
            scores = [model.inplace_predict(matrix, iteration_range=(0, prefix)) for matrix in features]
            selected = dict(config=config, fit=fit, validation=validation_report(parts, scores))
            dump(folder / "validation.json", {name: selected})
            dump(folder / "selection.json", dict(name=name, **selected))
    dump(output, dict(proteins=panel, curves=results))


if __name__ == "__main__":
    main()
