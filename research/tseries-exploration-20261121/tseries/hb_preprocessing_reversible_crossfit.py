"""Cross-fit the forward/reverse teacher and compare its differences with forward only."""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .data import HISTORICAL, TEST, TRAIN
from .hb_preprocessing_first_passage import LIMITS, add_features as add_forward, fit
from .hb_preprocessing_kinetic import prepare
from .hb_preprocessing_passage_crossfit import OTHER as FORWARD_OTHER
from .hb_preprocessing_reversible import FOLDER, add_reversible, teacher_prep
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, explore, load
from .hb_validation10 import panel10
from .search_events import EXTRA_TRAINING, dump

OTHER = FOLDER.with_name("reversible_crossfit_teacher")


def make_blocks(part, rev, fwd):
    part["reverse_crossfit"] = np.column_stack((rev, part["explicit_context"]))
    part["reverse_forward"] = np.column_stack((rev, rev-fwd, part["kinetic_closure"]))


def validation_features(parts):
    snapshots = [(p.get("passage"), p.get("passage_union"), p.get("reversible"),
                  p.get("reversible_union")) for p in parts]
    add_reversible(parts)
    add_forward(parts)
    first = [(p["reversible"][:, :28].copy(), p["passage"][:, :28].copy()) for p in parts]
    add_reversible(parts, OTHER)
    add_forward(parts, FORWARD_OTHER)
    for p, (rev, fwd), original in zip(parts, first, snapshots, strict=True):
        make_blocks(p, .5*(rev+p["reversible"][:, :28]), .5*(fwd+p["passage"][:, :28]))
        for key, value in zip(("passage", "passage_union", "reversible", "reversible_union"), original, strict=True):
            if value is None:
                p.pop(key)
            else:
                p[key] = value


def main():
    a = TRAIN + ADDITIONAL_TRAINING + EXTRA_TRAINING
    b = ()
    for source in ("diverse_training_panel", "volume_training_panel", "volume_96_training_panel",
                   "volume_128_training_panel"):
        group = tuple(json.loads((OUT/f"{source}.json").read_bytes())["proteins"])
        if source in ("volume_96_training_panel", "volume_128_training_panel"):
            b += group
        else:
            a += group
    panel = panel10()
    if len(set(a+b)) != len(a+b) or set(a+b) & set(panel+TEST+HISTORICAL):
        raise ValueError("Teacher and fit panels overlap reserved proteins")
    if tuple(json.loads((FOLDER/"fit.json").read_bytes())["proteins"]) != b:
        raise ValueError("Existing reverse teacher used a different panel")
    OTHER.mkdir(parents=True, exist_ok=True)
    record = OTHER/"fit.json"
    group_a, group_b, valid = (load(group, 100, geometry=True) for group in (a, b, panel))
    train = group_a + group_b
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda p: prepare(p, 100), train+valid))
    if not record.exists():
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(teacher_prep, group_a))
        fit_record = fit(group_a, OTHER)
        dump(record, dict(proteins=a, limits=LIMITS, reverse_weight=.35, **fit_record))
        for p in group_a:
            del p["passage_target"]
    elif tuple(json.loads(record.read_bytes())["proteins"]) != a:
        raise ValueError("Reverse cross-fit teacher used a different panel")
    add_reversible(group_a)
    add_forward(group_a)
    add_reversible(group_b, OTHER)
    add_forward(group_b, FORWARD_OTHER)
    for p in train:
        make_blocks(p, p.pop("reversible")[:, :28], p.pop("passage")[:, :28])
        del p["reversible_union"], p["passage_union"]
    validation_features(valid)
    for i, block in ((2351, "reverse_crossfit"), (2352, "reverse_forward")):
        stage = f"ap15_preprocessing/T1I{i}"
        if not (OUT/stage/"selection.json").exists():
            explore(stage, (("xgb-rounds-420", 166, f"hb-origin-stacked-{block}", False, 8, 1.),),
                    i, train, valid)


if __name__ == "__main__":
    main()
