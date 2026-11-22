"""Distill a teacher with observed early distances into a static-only selector."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .data import HISTORICAL, TEST, TRAIN
from .hb_preprocessing_kinetic import assemble
from .hb_preprocessing_mechanics import prepare
from .hb_preprocessing_signal_audit import add_observed
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, explore, load, predict
from .hb_validation10 import panel10
from .search_events import EXTRA_TRAINING, dump


def main():
    panel = panel10()
    teacher_train = TRAIN+ADDITIONAL_TRAINING+EXTRA_TRAINING
    teacher_train += tuple(json.loads((OUT/"diverse_training_panel.json").read_bytes())["proteins"])
    learners = tuple(p for name in ("volume_96_training_panel", "volume_128_training_panel")
                     for p in json.loads((OUT/f"{name}.json").read_bytes())["proteins"])
    if len(set(learners+teacher_train)) != len(learners+teacher_train) or set(learners+teacher_train) & set(panel+TEST+HISTORICAL):
        raise ValueError("Teacher, student and evaluation panels overlap")
    source = OUT/"ap15_preprocessing"/"diagnostic_observed_4"
    teacher = json.loads((source/"selection.json").read_bytes())
    meta = teacher["fit"]
    if hashlib.sha256((source/meta["checkpoint"]).read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError("Motion teacher checkpoint differs")
    train = load(learners, 100, geometry=True)
    valid = load(panel, 100, geometry=True)

    def static(part):
        prepare(part, 100)
        assemble(part)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(static, train+valid))
        list(pool.map(add_observed, train))
    soft = predict(train, source, teacher)
    for part in train:
        del part["observed_3"], part["observed_4"]
    jobs = ((23001, 0.), (2399, .5))
    for number, ratio in jobs:
        stage = f"ap15_preprocessing/T1I{number}"
        if (OUT/stage/"selection.json").exists():
            continue
        for part, prediction in zip(train, soft, strict=True):
            part["training_soft_label"] = ((1.-ratio)*part["y"]+ratio*prediction).astype(np.float32)
        cfg = ("xgb-rounds-420", 166, "hb-origin-stacked-kinetic_closure", False, 8, 1.)
        explore(stage, (cfg,), number, train, valid)
        dump(OUT/stage/"distillation.json",
             dict(teacher="T1I2398", teacher_proteins=teacher_train, student_proteins=learners,
                  validation=panel, ratio=ratio, inference_input="origin_only"))


if __name__ == "__main__":
    main()
