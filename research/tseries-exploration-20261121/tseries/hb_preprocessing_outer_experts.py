"""Train distance-matched middle/far experts for rare formation events."""
import json
from concurrent.futures import ThreadPoolExecutor

from .data import HISTORICAL, TEST, TRAIN
from .hb_preprocessing_first_passage import add_features as add_forward
from .hb_preprocessing_kinetic import prepare
from .hb_preprocessing_passage_crossfit import OTHER as FORWARD_OTHER
from .hb_preprocessing_reversible import add_reversible
from .hb_preprocessing_reversible_crossfit import OTHER as REVERSE_OTHER, make_blocks, validation_features
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, explore, load
from .hb_validation10 import panel10
from .search_events import EXTRA_TRAINING, dump

STAGE = OUT/"ap15_preprocessing"


def sliced(part, low, high, block):
    distance = part["pair"][:, 2]
    mask = (distance >= low) & (distance < high)
    keys = tuple(dict.fromkeys(("pair", "base", "local", "directional", "cloud", "occupied", "y", block)))
    return {key: part[key][mask] for key in keys}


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
        raise ValueError("Teacher and selector panels overlap reserved proteins")
    first, second, valid = (load(group, 100, geometry=True) for group in (a, b, panel))
    train = first+second
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda p: prepare(p, 100), train+valid))
    add_reversible(first)
    add_forward(first)
    add_reversible(second, REVERSE_OTHER)
    add_forward(second, FORWARD_OTHER)
    for p in train:
        make_blocks(p, p.pop("reversible")[:, :28], p.pop("passage")[:, :28])
        for key in ("reversible_union", "passage_union", "corridor", "matching", "corridor_matching",
                    "compliance", "compliance_union", "kinetic_closure"):
            del p[key]
    validation_features(valid)
    for number, low, high, block in (
        (2371, 4., 4.75, "explicit_context"), (2372, 4., 4.75, "reverse_forward"),
        (2373, 4.75, 6.01, "explicit_context"), (2374, 4.75, 6.01, "reverse_forward"),
    ):
        name = f"T1I{number}"
        stage = f"ap15_preprocessing/{name}"
        location = OUT/stage/"selection.json"
        if not location.exists():
            subset = [sliced(p, low, high, block) for p in train]
            subset = [p for p in subset if len(p["y"])]
            config = ("xgb-rounds-420", 166, f"hb-origin-stacked-{block}", False, 7, 1.)
            explore(stage, (config,), number, subset, valid)
            row = json.loads(location.read_bytes())
            row.update(training_proteins=a+b, training_distance_min=low, training_distance_limit=high)
            dump(location, row)


if __name__ == "__main__":
    main()
