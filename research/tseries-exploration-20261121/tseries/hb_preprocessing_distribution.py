"""Learn a short-time distance CDF from static origin features on disjoint proteins."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

from .data import HISTORICAL, TEST, TRAIN
from .hb_preprocessing_kinetic import prepare as prepare_kinetic
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, explore, load
from .hb_validation10 import panel10
from .search_events import EXTRA_TRAINING, dump, view

STAGE = OUT / "ap15_preprocessing"
CONFIG = ("xgb", 166, "hb-origin-stacked-kinetic_closure", False, 8, 1.)
THRESHOLDS = (2.9, 3.15, 3.35, 3.5, 3.65, 3.9, 4.3, 5., 6.)


def network(width):
    import torch
    from torch import nn

    class Cdf(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(nn.Linear(width, 192), nn.LayerNorm(192), nn.SiLU(),
                                      nn.Linear(192, 128), nn.LayerNorm(128), nn.SiLU(),
                                      nn.Linear(128, 96), nn.SiLU())
            self.head = nn.Linear(96, len(THRESHOLDS)+1)

        def forward(self, x):
            latent = self.body(x)
            mass = torch.softmax(self.head(latent), dim=1)
            return mass.cumsum(dim=1)[:, :-1]

    return Cdf()


def train_teacher(parts, folder=STAGE):
    import torch
    import torch.nn.functional as F

    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA")
    started = perf_counter()
    torch.manual_seed(37910)
    x = np.concatenate([view(p, CONFIG) for p in parts])
    distance = np.concatenate([p["future_distance"] for p in parts])
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-5)
    x = torch.as_tensor(np.clip((x-center)/scale, -12., 12.), device="cuda")
    d = torch.as_tensor(distance, device="cuda")
    thresholds = d.new_tensor(THRESHOLDS)
    labels = (d[:, None] <= thresholds).float()
    model = network(x.shape[1]).cuda()
    optim = torch.optim.AdamW(model.parameters(), lr=.0015)
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(18):
        for ids in torch.randperm(len(x), device="cuda").split(4096):
            optim.zero_grad(set_to_none=True)
            pred = model(x[ids]).clamp(1e-6, 1.-1e-6)
            loss = (F.binary_cross_entropy(pred, labels[ids]) +
                    .65*F.binary_cross_entropy(pred[:, 3], labels[ids, 3]))
            loss.backward()
            optim.step()
        if (epoch+1) % 6 == 0:
            print("DISTANCE CUDA", epoch+1, loss.detach().item(), flush=True)
    torch.cuda.synchronize()
    path = folder/"distance_teacher.pt"
    torch.save(dict(model=model.cpu().state_dict(), center=torch.from_numpy(center),
                    scale=torch.from_numpy(scale)), path)
    return dict(seconds=perf_counter()-started, cuda="cuda:0", teacher_rows=len(d),
                peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def add_teacher(parts, folder=STAGE):
    import torch

    path = folder/"distance_teacher.pt"
    fit = json.loads((folder/"distance_teacher.json").read_bytes())
    if hashlib.sha256(path.read_bytes()).hexdigest() != fit["sha256"]:
        raise ValueError("Distance teacher checkpoint changed")
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = network(len(state["center"]))
    model.load_state_dict(state["model"])
    model.eval()
    with torch.inference_mode():
        for part in parts:
            x = (torch.from_numpy(view(part, CONFIG))-state["center"])/state["scale"]
            cdf = model(x.clamp(-12., 12.)).numpy()
            part["distance_cdf"] = np.column_stack((cdf, part["explicit_context"]))
            part["distance_cdf_union"] = np.column_stack((cdf, part["kinetic_closure"]))


def main():
    train_names = TRAIN + ADDITIONAL_TRAINING + EXTRA_TRAINING
    teacher_names = ()
    for label in ("diverse_training_panel", "volume_training_panel", "volume_96_training_panel",
                  "volume_128_training_panel"):
        names = tuple(json.loads((OUT/f"{label}.json").read_bytes())["proteins"])
        if label in ("volume_96_training_panel", "volume_128_training_panel"):
            teacher_names += names
        else:
            train_names += names
    panel = panel10()
    learning = train_names + teacher_names
    if len(set(learning)) != len(learning) or set(learning) & set(panel + TEST + HISTORICAL):
        raise ValueError("Teacher, fit and evaluation panels overlap")
    STAGE.mkdir(parents=True, exist_ok=True)
    teacher_record = STAGE/"distance_teacher.json"
    if not teacher_record.exists():
        teacher = load(teacher_names, 100, targets=True, geometry=True)
        with ThreadPoolExecutor(3) as pool:
            for part, _ in zip(teacher, pool.map(lambda p: prepare_kinetic(p, 100), teacher), strict=True):
                print("DISTANCE TEACHER", part["protein"], part["replica"], flush=True)
        fit = train_teacher(teacher)
        dump(teacher_record, dict(proteins=teacher_names, thresholds=THRESHOLDS, **fit))
        del teacher
    train, valid = (load(group, 100, geometry=True) for group in (train_names, panel))
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda p: prepare_kinetic(p, 100), train+valid))
    add_teacher(train+valid)
    for i, block in ((2171, "distance_cdf"), (2172, "distance_cdf_union")):
        stage = f"ap15_preprocessing/T1I{i}"
        if not (OUT / stage / "selection.json").exists():
            explore(stage, (("xgb-rounds-420", 166, f"hb-origin-stacked-{block}", False, 8, 1.),),
                    i, train, valid)


if __name__ == "__main__":
    main()
