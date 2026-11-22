"""Test a local reaction-coordinate representation from static geometry."""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.special import ndtr

from .data import HISTORICAL, TEST, TRAIN
from .hb_preprocessing_mechanics import prepare as prepare_mechanics
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, explore, load
from .hb_validation10 import panel10
from .search_events import EXTRA_TRAINING, dump


def assemble(part):
    distance = part["pair"][:, 2]
    m = part["compliance"]
    cloud = part["corridor"][:, :20]
    h = part["explicit"]
    allowed = np.clip(h[:, 1], 0., 1.) * np.clip(h[:, 2]+.25, .05, 1.)
    clearance = cloud[:, [0, 3, 6]].min(axis=1)
    freedom = np.clip(m[:, 4] + m[:, 7], .02, 2.)
    # Diffusion closure is a hypothesis in reduced units.
    # The classifier can calibrate or ignore the generated probabilities.
    drift = .14 * (m[:, 6] + m[:, 9]) - .08 * np.maximum(2.4-clearance, 0.)
    features = []
    for time in (.125, .5, 1., 2.):
        for stiffness in (.5, 1.):
            spread = np.sqrt(time*(.026 + .35*freedom + stiffness*m[:, 2]))
            gap = distance - 3.5 - time*drift
            features.append(ndtr(-gap/spread))
            features.append(ndtr(-(gap+.2*(1.-allowed))/spread))
    part["kinetic_closure"] = np.column_stack((*features, part["compliance_union"])).astype(np.float32)


def prepare(part, stride):
    prepare_mechanics(part, stride)
    assemble(part)


def main():
    training = TRAIN + ADDITIONAL_TRAINING + EXTRA_TRAINING
    for label in ("diverse_training_panel", "volume_training_panel"):
        training += tuple(json.loads((OUT/f"{label}.json").read_bytes())["proteins"])
    panel = panel10()
    if len(set(training)) != len(training) or set(training) & set(panel + TEST + HISTORICAL):
        raise ValueError("Training and reserved panels overlap")
    train = load(training, 100, targets=True, geometry=True)
    valid = load(panel, 100, geometry=True)
    with ThreadPoolExecutor(3) as pool:
        for part, _ in zip(train+valid, pool.map(lambda p: prepare(p, 100), train+valid), strict=True):
            print("KINETIC INPUTS", part["protein"], part["replica"], flush=True)
    stage = OUT/"ap15_preprocessing"
    dump(stage/"kinetic_split.json", dict(training=training, validation=panel, stride=100))
    for i, selector, depth, emphasis in (
        (2131, "xgb-rounds-420", 8, 1.),
        (2132, "xgb-soft-tune-0.20-0.20-420", 8, 2.),
        (2133, "xgb-rounds-600", 9, 3.),
    ):
        for part in train:
            d = part["pair"][:, 2]
            part["training_weight"] = (1.+(emphasis-1.)*np.exp(-((d-3.5)/.65)**2)).astype(np.float32)
        s = f"ap15_preprocessing/T1I{i}"
        if not (OUT/s/"selection.json").exists():
            cfg = (selector, 166, "hb-origin-stacked-kinetic_closure", False, depth, 1.)
            explore(s, (cfg,), i, train, valid)


if __name__ == "__main__":
    main()
