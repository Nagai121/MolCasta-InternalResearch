"""Cross-fit the learned distance-distribution features across 128 proteins."""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .data import HISTORICAL, TEST, TRAIN
from .hb_preprocessing_distribution import STAGE, THRESHOLDS, add_teacher, train_teacher
from .hb_preprocessing_kinetic import prepare
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, explore, load
from .hb_validation10 import panel10
from .search_events import EXTRA_TRAINING, dump

OTHER = STAGE/"crossfit_teacher"


def assemble(part, cdf):
    part["crossfit_cdf"] = np.column_stack((cdf, part["explicit_context"]))
    part["crossfit_union"] = np.column_stack((cdf, part["kinetic_closure"]))


def validation_features(parts):
    add_teacher(parts)
    first = [(p["distance_cdf"], p["distance_cdf_union"]) for p in parts]
    add_teacher(parts, OTHER)
    for p, (cdf, union) in zip(parts, first, strict=True):
        assemble(p, .5*(cdf[:, :len(THRESHOLDS)]+p["distance_cdf"][:, :len(THRESHOLDS)]))
        p["distance_cdf"] = cdf
        p["distance_cdf_union"] = union


def main():
    groups = {name: tuple(json.loads((OUT/f"{name}_training_panel.json").read_bytes())["proteins"])
              for name in ("diverse", "volume", "volume_96", "volume_128")}
    a = TRAIN + ADDITIONAL_TRAINING + EXTRA_TRAINING + groups["diverse"] + groups["volume"]
    b = groups["volume_96"] + groups["volume_128"]
    panel = panel10()
    if len(set(a+b)) != len(a+b) or set(a+b) & set(panel + TEST + HISTORICAL):
        raise ValueError("Cross-fit proteins overlap")
    record = json.loads((STAGE/"distance_teacher.json").read_bytes())
    if tuple(record["proteins"]) != b:
        raise ValueError("Existing teacher trained on different proteins")
    OTHER.mkdir(parents=True, exist_ok=True)
    other_record = OTHER/"distance_teacher.json"
    group_a = load(a, 100, targets=not other_record.exists(), geometry=True)
    group_b, valid = (load(names, 100, geometry=True) for names in (b, panel))
    with ThreadPoolExecutor(3) as pool:
        for p, _ in zip(group_a+group_b+valid, pool.map(lambda p: prepare(p, 100), group_a+group_b+valid),
                        strict=True):
            print("CROSSFIT INPUTS", p["protein"], p["replica"], flush=True)
    if not other_record.exists():
        teacher = train_teacher(group_a, OTHER)
        dump(other_record, dict(proteins=a, thresholds=THRESHOLDS, **teacher))
    elif tuple(json.loads(other_record.read_bytes())["proteins"]) != a:
        raise ValueError("Cross-fit teacher trained on different proteins")
    add_teacher(group_a)
    add_teacher(group_b, OTHER)
    train = group_a + group_b
    for part in train:
        assemble(part, part.pop("distance_cdf")[:, :len(THRESHOLDS)])
        part.pop("distance_cdf_union")
    validation_features(valid)
    for i, block in ((2231, "crossfit_cdf"), (2232, "crossfit_union")):
        path = f"ap15_preprocessing/T1I{i}"
        if not (OUT/path/"selection.json").exists():
            explore(path, (("xgb-rounds-420", 166, f"hb-origin-stacked-{block}", False, 8, 1.),),
                    i, train, valid)


if __name__ == "__main__":
    main()
