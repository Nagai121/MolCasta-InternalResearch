"""Estimate and marginalize static-conditioned short-time contact-state transitions."""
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

ROOT = OUT/"ap15_preprocessing"/"markov_teacher"
INPUT = ("xgb", 166, "hb-origin-stacked-kinetic_closure", False, 8, 1.)
EDGES = (3.5, 4., 4.75, 6.)


def network(width):
    from torch import nn

    return nn.Sequential(nn.Linear(width, 192), nn.LayerNorm(192), nn.SiLU(),
                         nn.Linear(192, 128), nn.SiLU(), nn.Linear(128, 100))


def forward_states(transition, origin):
    import torch

    state = torch.nn.functional.one_hot(origin, num_classes=5).to(transition.dtype)
    alive = state
    tracks = []
    for t in range(4):
        state = torch.bmm(state[:, None], transition[:, t]).squeeze(1)
        incident = torch.bmm(alive[:, None], transition[:, t]).squeeze(1)
        alive = torch.cat((incident[:, :1]*0., incident[:, 1:]), dim=1)
        tracks.append(torch.cat((state, (1.-alive.sum(dim=1, keepdim=True)).clamp(0., 1.),
                                 transition[:, t, :1, 0], incident[:, :1]), dim=1))
    return torch.stack(tracks, dim=1)


def fit(parts):
    import torch
    import torch.nn.functional as F

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA training is required")
    started = perf_counter()
    torch.manual_seed(617725)
    raw = np.concatenate([view(p, INPUT) for p in parts])
    center = raw.mean(axis=0)
    scale = np.maximum(raw.std(axis=0), 1e-5)
    distance = np.concatenate([np.linalg.norm(p["sites"][:, None, 1]+p["teacher"][:, :, 1], axis=2)
                               for p in parts])
    origin = np.concatenate([p["pair"][:, 2] for p in parts])
    torch.cuda.reset_peak_memory_stats()
    x = torch.as_tensor(np.clip((raw-center)/scale, -12., 12.), device="cuda")
    del raw
    now = torch.as_tensor(np.searchsorted(EDGES, origin, side="left"), device="cuda")
    after = torch.as_tensor(np.searchsorted(EDGES, distance, side="left"), device="cuda")
    previous = torch.cat((now[:, None], after[:, :-1]), dim=1)
    seen = (after == 0).to(torch.float32).cummax(dim=1).values
    model = network(x.shape[1]).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015)
    for epoch in range(16):
        for ids in torch.randperm(len(x), device="cuda").split(4096):
            logits = model(x[ids]).reshape(-1, 4, 5, 5)
            current = logits.gather(2, previous[ids, :, None, None].expand(-1, -1, 1, 5)).squeeze(2)
            transfer = F.cross_entropy(current.transpose(1, 2), after[ids])
            marginal = forward_states(logits.softmax(dim=3), now[ids]).clamp(1e-6, 1.-1e-6)
            at_end = F.binary_cross_entropy(marginal[:, -1, 0], (after[ids, -1] == 0).float())
            visited = F.binary_cross_entropy(marginal[:, :, 5], seen[ids])
            loss = transfer + .75*at_end + .25*visited
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if (epoch+1) % 4 == 0:
            print("MARKOV CUDA", epoch+1, loss.detach().item(), flush=True)
    torch.cuda.synchronize()
    path = ROOT/"teacher.pt"
    torch.save(dict(model=model.cpu().state_dict(), center=torch.from_numpy(center),
                    scale=torch.from_numpy(scale)), path)
    return dict(cuda="cuda:0", fit_seconds=perf_counter()-started, rows=len(x),
                peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def add_markov(parts):
    import torch

    path = ROOT/"teacher.pt"
    ledger = json.loads((ROOT/"fit.json").read_bytes())
    if hashlib.sha256(path.read_bytes()).hexdigest() != ledger["sha256"]:
        raise ValueError("Markov teacher checkpoint changed")
    record = torch.load(path, map_location="cpu", weights_only=True)
    model = network(len(record["center"]))
    model.load_state_dict(record["model"])
    model.eval()
    with torch.inference_mode():
        for p in parts:
            raw = torch.from_numpy(view(p, INPUT))
            x = ((raw-record["center"])/record["scale"]).clamp(-12., 12.)
            start = torch.from_numpy(np.searchsorted(EDGES, p["pair"][:, 2], side="left"))
            transfer = model(x).reshape(-1, 4, 5, 5).softmax(dim=3)
            moments = forward_states(transfer, start).numpy().reshape(-1, 32)
            p["markov"] = np.column_stack((moments, p["explicit_context"]))
            p["markov_union"] = np.column_stack((moments, p["kinetic_closure"]))


def main():
    training = TRAIN + ADDITIONAL_TRAINING + EXTRA_TRAINING
    for name in ("diverse_training_panel", "volume_training_panel"):
        training += tuple(json.loads((OUT/f"{name}.json").read_bytes())["proteins"])
    teacher = tuple(p for name in ("volume_96_training_panel", "volume_128_training_panel")
                    for p in json.loads((OUT/f"{name}.json").read_bytes())["proteins"])
    panel = panel10()
    if len(set(training+teacher)) != len(training+teacher) or set(training+teacher) & set(panel+TEST+HISTORICAL):
        raise ValueError("Teacher and selector panels overlap reserved proteins")
    ROOT.mkdir(parents=True, exist_ok=True)
    record = ROOT/"fit.json"

    def prep_teacher(p):
        prepare(p, 100)
        read_coordinates(p, True)

    if not record.exists():
        source = load(teacher, 100, geometry=True)
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(prep_teacher, source))
        dump(record, dict(proteins=teacher, times_ns=(.1, .3, .5, 1.), distance_edges=EDGES, **fit(source)))
        del source
    train, valid = (load(group, 100, geometry=True) for group in (training, panel))
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda p: prepare(p, 100), train+valid))
    add_markov(train+valid)
    for i, block in ((2341, "markov"), (2342, "markov_union")):
        stage = f"ap15_preprocessing/T1I{i}"
        if not (OUT/stage/"selection.json").exists():
            explore(stage, (("xgb-rounds-420", 166, f"hb-origin-stacked-{block}", False, 8, 1.),),
                    i, train, valid)


if __name__ == "__main__":
    main()
