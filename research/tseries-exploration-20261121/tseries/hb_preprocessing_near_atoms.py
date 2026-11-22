"""Fit a local atom-neighborhood expert for hard, close-distance candidates."""
import json
from concurrent.futures import ThreadPoolExecutor

from .data import HISTORICAL, TEST, TRAIN
from .hb_preprocessing_atomnet import prepare, read_and_predict, train
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, load, validation_report
from .hb_validation10 import panel10
from .search_events import EXTRA_TRAINING, dump


def select(part, threshold):
    mask = part["pair"][:, 2] < threshold
    fields = ("pair", "base", "local", "directional", "cloud", "occupied", "explicit_context",
              "neighborhood", "y", "future_distance")
    return {name: part[name][mask] for name in fields}


def main():
    train_names = TRAIN + ADDITIONAL_TRAINING + EXTRA_TRAINING
    for name in ("diverse_training_panel", "volume_training_panel"):
        train_names += tuple(json.loads((OUT/f"{name}.json").read_bytes())["proteins"])
    panel = panel10()
    if len(set(train_names)) != len(train_names) or set(train_names) & set(panel+TEST+HISTORICAL):
        raise ValueError("Training overlaps reserved panels")
    parts = load(train_names, 100, targets=True, geometry=True)
    valid = load(panel, 100, geometry=True)
    with ThreadPoolExecutor(3) as pool:
        for p, _ in zip(parts+valid, pool.map(lambda p: prepare(p, 100), parts+valid), strict=True):
            print("NEAR ATOMS INPUTS", p["protein"], p["replica"], flush=True)
    for number, threshold, auxiliary in ((2301, 4.4, .15), (2302, 4.8, .25)):
        name = f"T1I{number}"
        folder = OUT/"ap15_preprocessing"/name
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder/"selection.json").exists():
            subset = [select(p, threshold) for p in parts]
            if not all(len(p["y"]) for p in subset):
                raise ValueError("Empty close-distance training shard")
            record = train(subset, folder/f"{name}.pt", auxiliary, 718)
            row = dict(name=name, fit=record, config=("hb-pocket-net",), training=train_names,
                       validation_proteins=panel, training_distance_limit=threshold)
            row["validation"] = validation_report(valid, read_and_predict(valid, folder, row))
            dump(folder/"selection.json", row)
            print(name, row["validation"]["candidate"], flush=True)


if __name__ == "__main__":
    main()
