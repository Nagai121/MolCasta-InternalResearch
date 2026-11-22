"""Cross-fit the early passage and retention teacher across 128 proteins."""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .data import HISTORICAL, TEST, TRAIN
from .hb_learned_coordinate_paths import prepare as read_coordinates
from .hb_preprocessing_first_passage import FOLDER, LIMITS, add_features, fit
from .hb_preprocessing_kinetic import prepare
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, explore, load
from .hb_validation10 import panel10
from .search_events import EXTRA_TRAINING, dump

OTHER = FOLDER.with_name("passage_crossfit_teacher")


def assemble(part, values):
    part["passage_crossfit"] = np.column_stack((values, part["explicit_context"]))
    part["passage_crossfit_union"] = np.column_stack((values, part["kinetic_closure"]))


def validation_features(parts):
    add_features(parts)
    first = [(p["passage"], p["passage_union"]) for p in parts]
    add_features(parts, OTHER)
    for p, (values, union) in zip(parts, first, strict=True):
        assemble(p, .5*(values[:, :28] + p["passage"][:, :28]))
        p["passage"], p["passage_union"] = values, union


def main():
    a = TRAIN + ADDITIONAL_TRAINING + EXTRA_TRAINING
    b = ()
    for name in ("diverse_training_panel", "volume_training_panel", "volume_96_training_panel",
                 "volume_128_training_panel"):
        proteins = tuple(json.loads((OUT/f"{name}.json").read_bytes())["proteins"])
        if name in ("volume_96_training_panel", "volume_128_training_panel"):
            b += proteins
        else:
            a += proteins
    panel = panel10()
    if len(set(a+b)) != len(a+b) or set(a+b) & set(panel+TEST+HISTORICAL):
        raise ValueError("The cross-fit panels overlap")
    if tuple(json.loads((FOLDER/"fit.json").read_bytes())["proteins"]) != b:
        raise ValueError("Unexpected existing teacher panel")
    OTHER.mkdir(parents=True, exist_ok=True)
    other_record = OTHER/"fit.json"
    group_a, group_b, valid = (load(proteins, 100, geometry=True) for proteins in (a, b, panel))
    train = group_a+group_b
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda p: prepare(p, 100), train+valid))
    if not other_record.exists():
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(lambda p: read_coordinates(p, True), group_a))
        dump(other_record, dict(proteins=a, times_ns=(.1, .3, .5, 1.), limits=LIMITS, **fit(group_a, OTHER)))
        for p in group_a:
            for key in ("teacher", "sites", "coarse"):
                del p[key]
    elif tuple(json.loads(other_record.read_bytes())["proteins"]) != a:
        raise ValueError("Unexpected cross-fit teacher panel")
    add_features(group_a)
    add_features(group_b, OTHER)
    for p in train:
        assemble(p, p.pop("passage")[:, :28])
        p.pop("passage_union")
    validation_features(valid)
    for i, method in ((2311, "passage_crossfit"), (2312, "passage_crossfit_union")):
        stage = f"ap15_preprocessing/T1I{i}"
        if not (OUT/stage/"selection.json").exists():
            explore(stage, (("xgb-rounds-420", 166, f"hb-origin-stacked-{method}", False, 8, 1.),),
                    i, train, valid)


if __name__ == "__main__":
    main()
