"""Evaluate learned candidate competition with the new static features."""
import json
from concurrent.futures import ThreadPoolExecutor

from .data import HISTORICAL, TEST, TRAIN
from .hb_graph import fit_model
from .hb_preprocessing_kinetic import prepare
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, load, predict, validation_report
from .hb_validation10 import panel10
from .search_events import EXTRA_TRAINING, dump


def main():
    panel = panel10()
    training = TRAIN + ADDITIONAL_TRAINING + EXTRA_TRAINING
    training += tuple(json.loads((OUT/"diverse_training_panel.json").read_bytes())["proteins"])
    if len(set(training)) != len(training) or set(training) & set(panel+TEST+HISTORICAL):
        raise ValueError("Training overlaps reserved panels")
    train = load(training, 100, targets=True, geometry=True)
    valid = load(panel, 100, geometry=True)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda p: prepare(p, 100), train+valid))
    for number, hidden, rounds, auxiliary in ((2201, 80, 2, 0.), (2202, 96, 3, .2)):
        name = f"T1I{number}"
        folder = OUT/"ap15_preprocessing"/name
        if (folder/"selection.json").exists():
            continue
        folder.mkdir(parents=True, exist_ok=True)
        config = ("hb-gnn", 166, "hb-origin-stacked-kinetic_closure", False, hidden, 1.)
        model = fit_model(name, folder, train, config, rounds, epochs=12, weighted=True,
                          motion_weight=auxiliary)
        row = dict(name=name, config=config, fit=model, training=training, validation_proteins=panel)
        row["validation"] = validation_report(valid, predict(valid, folder, row))
        dump(folder/"selection.json", row)
        print(name, row["validation"]["candidate"], flush=True)


if __name__ == "__main__":
    main()
