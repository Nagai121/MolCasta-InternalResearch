"""Learn early crossing and retention probabilities from four MD teacher frames."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

from .data import HISTORICAL, TEST, TRAIN
from .hb_learned_coordinate_paths import prepare as read_coordinates
from .hb_preprocessing_kinetic import prepare
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, explore, load
from .hb_validation10 import panel10
from .search_events import EXTRA_TRAINING, dump, view

FOLDER = OUT/"ap15_preprocessing"/"passage_teacher"
INPUT = ("xgb", 166, "hb-origin-stacked-kinetic_closure", False, 8, 1.)
LIMITS = (3.2, 3.5, 3.85, 4.35, 5.)


def network(width):
    from torch import nn

    return nn.Sequential(nn.Linear(width, 192), nn.LayerNorm(192), nn.SiLU(),
                         nn.Linear(192, 128), nn.SiLU(), nn.Linear(128, 28))


def targets_from_distance(distance):
    # Passage and persistence here are defined over sampled frames.
    cdf = (distance[:, :, None] <= np.array(LIMITS)[None, None, :]).reshape(len(distance), -1)
    seen = distance <= 3.5
    first = np.maximum.accumulate(seen, axis=1)
    stayed = np.column_stack((seen[:, :-1] & seen[:, 1:], seen[:, -1] & first[:, -2]))
    return np.column_stack((cdf, first, stayed)).astype(np.float32)


def targets(part):
    distance = np.linalg.norm(part["sites"][:, None, 1] + part["teacher"][:, :, 1], axis=2)
    return targets_from_distance(distance)


def fit(parts, folder=FOLDER, emphasized_head=16):
    import torch
    import torch.nn.functional as F

    started = perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.manual_seed(58888)
    raw = np.concatenate([view(p, INPUT) for p in parts])
    center = raw.mean(axis=0)
    scale = np.maximum(raw.std(axis=0), 1e-5)
    torch.cuda.reset_peak_memory_stats()
    values = torch.as_tensor(np.clip((raw-center)/scale, -12., 12.), device="cuda")
    del raw
    response = torch.as_tensor(np.concatenate([p["passage_target"] if "passage_target" in p else targets(p)
                                                for p in parts]), device="cuda")
    model = network(values.shape[1]).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0018)
    for epoch in range(16):
        for ix in torch.randperm(len(values), device="cuda").split(4096):
            predicted = model(values[ix])
            label = response[ix]
            error = F.binary_cross_entropy_with_logits(predicted, label)
            target_error = F.binary_cross_entropy_with_logits(
                predicted[:, emphasized_head], label[:, emphasized_head])
            probabilities = predicted.sigmoid()
            quantile_order = F.relu(-torch.diff(probabilities[:, :20].reshape(-1, 4, 5), dim=2)).mean()
            passage_order = F.relu(-torch.diff(probabilities[:, 20:24], dim=1)).mean()
            loss = error+.6*target_error+.15*(quantile_order+passage_order)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if (epoch+1) % 4 == 0:
            print("PASSAGE CUDA", epoch+1, loss.detach().item(), flush=True)
    torch.cuda.synchronize()
    path = folder/"teacher.pt"
    torch.save(dict(model=model.cpu().state_dict(), center=torch.from_numpy(center),
                    scale=torch.from_numpy(scale)), path)
    return dict(fit_seconds=perf_counter()-started, rows=len(values), cuda="cuda:0",
                cuda_allocated_peak_bytes=torch.cuda.max_memory_allocated(),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def add_features(parts, folder=FOLDER):
    import torch

    path = folder/"teacher.pt"
    report = json.loads((folder/"fit.json").read_bytes())
    if hashlib.sha256(path.read_bytes()).hexdigest() != report["sha256"]:
        raise ValueError("Passage teacher checkpoint changed")
    record = torch.load(path, map_location="cpu", weights_only=True)
    model = network(len(record["center"]))
    model.load_state_dict(record["model"])
    model.eval()
    for part in parts:
        with torch.inference_mode():
            raw = torch.from_numpy(view(part, INPUT))
            x = (raw-record["center"])/record["scale"]
            estimates = model(x.clamp(-12., 12.)).sigmoid().numpy()
        part["passage"] = np.column_stack((estimates, part["explicit_context"]))
        part["passage_union"] = np.column_stack((estimates, part["kinetic_closure"]))


def main():
    train_names = TRAIN + ADDITIONAL_TRAINING + EXTRA_TRAINING
    teacher_names = ()
    for name in ("diverse_training_panel", "volume_training_panel", "volume_96_training_panel",
                 "volume_128_training_panel"):
        group = tuple(json.loads((OUT/f"{name}.json").read_bytes())["proteins"])
        if name in ("volume_96_training_panel", "volume_128_training_panel"):
            teacher_names += group
        else:
            train_names += group
    panel = panel10()
    if len(set(train_names+teacher_names)) != len(train_names+teacher_names) or set(train_names+teacher_names) & set(panel+TEST+HISTORICAL):
        raise ValueError("Teacher and fit panels overlap reserved proteins")
    FOLDER.mkdir(parents=True, exist_ok=True)
    record = FOLDER/"fit.json"

    def teacher_prep(part):
        prepare(part, 100)
        read_coordinates(part, True)

    if not record.exists():
        source = load(teacher_names, 100, geometry=True)
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(teacher_prep, source))
        dump(record, dict(proteins=teacher_names, times_ns=(.1, .3, .5, 1.), limits=LIMITS, **fit(source)))
        del source
    train, valid = (load(group, 100, geometry=True) for group in (train_names, panel))
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda p: prepare(p, 100), train+valid))
    add_features(train+valid)
    for number, block in ((2281, "passage"), (2282, "passage_union")):
        stage = f"ap15_preprocessing/T1I{number}"
        if not (OUT/stage/"selection.json").exists():
            explore(stage, (("xgb-rounds-420", 166, f"hb-origin-stacked-{block}", False, 8, 1.),),
                    number, train, valid)


if __name__ == "__main__":
    main()
