"""Train MAP-oriented rankers with the new compliance and distance features."""
import json
from concurrent.futures import ThreadPoolExecutor

from .data import HISTORICAL, TEST, TRAIN
from .hb_preprocessing_distribution import add_teacher
from .hb_preprocessing_kinetic import prepare
from .hb_rank import learn, rank_predict
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, load, validation_report
from .hb_validation10 import panel10
from .search_events import EXTRA_TRAINING, dump


def main():
    training = TRAIN + ADDITIONAL_TRAINING + EXTRA_TRAINING
    for name in ("diverse_training_panel", "volume_training_panel"):
        training += tuple(json.loads((OUT/f"{name}.json").read_bytes())["proteins"])
    calibration = tuple(json.loads((OUT/"ap10_calibration_panel.json").read_bytes())["proteins"])
    panel = panel10()
    learning = training+calibration
    if len(set(learning)) != len(learning) or set(learning) & set(panel+TEST+HISTORICAL):
        raise ValueError("Learning panels overlap")
    train, calib, valid = (load(group, 100, geometry=True) for group in (training, calibration, panel))
    parts = train+calib+valid
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda p: prepare(p, 100), parts))
    add_teacher(parts)
    for i, block, objective, method in (
        (2291, "compliance_union", "rank:map", "topk"),
        (2292, "distance_cdf_union", "rank:map", "topk"),
        (2293, "distance_cdf_union", "rank:pairwise", "mean"),
    ):
        name = f"T1I{i}"
        folder = OUT/"ap15_preprocessing"/name
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder/"selection.json").exists():
            config = ("xgb-rank", 166, f"hb-origin-stacked-{block}", False, 7, 1.)
            fit = learn(name, folder, train, calib, config, method, True, rounds=300, objective=objective)
            row = dict(name=name, config=config, fit=fit, calibration=calibration, training=training)
            row["validation"] = validation_report(valid, rank_predict(valid, folder, row))
            dump(folder/"selection.json", row)
            print(name, row["validation"]["candidate"], flush=True)


if __name__ == "__main__":
    main()
