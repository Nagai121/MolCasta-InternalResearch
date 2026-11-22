"""Learn origin-only atom-coordinate paths using disjoint protein-level teachers."""
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from .data import HISTORICAL, TEST, TRAIN, cell, registry, topology, trajectory
from .features import _mic
from .hb_ap_replay import replay
from .hb_cloud import add_cloud
from .hb_directional import add_directional
from .hb_elastic_paths import elastic_modes, mode_paths
from .hb_explicit_context import add_explicit_context
from .hb_explicit_hydrogen import add_explicit
from .hb_heavy_dynamics import bonded_terms
from .hb_occupied import add_occupied
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, ROOT, explore, load, predict, validation_report
from .hb_validation10 import panel10
from .search_events import dump

STAGE = "trajectory_mechanistic/ideas_21_25"
FRAMES = (1, 3, 5, 10)
SEED = 722153


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def local_sites(position, box, pair, atoms):
    a, b = pair[:, :2].astype(np.intp).T
    _, _, _, _, adjacency = bonded_terms(position, box, atoms)
    a0 = np.array([min(adjacency[j], default=j) for j in a])
    b0 = np.array([min(adjacency[j], default=j) for j in b])
    order = np.lexsort((pair[:, 2], a))
    alt = b.copy()
    sorted_a = a[order]
    for group in np.split(order, np.flatnonzero(np.diff(sorted_a))+1):
        if len(group) > 1:
            alt[group] = b[group[0]]
            alt[group[0]] = b[group[1]]
    sites = np.stack((a, b, a0, b0, alt), axis=1)
    delta = _mic(position[sites]-position[a, None], box)
    x = unit(delta[:, 1])
    off = delta[:, 2] - (delta[:, 2]*x).sum(1, keepdims=True)*x
    default = np.eye(3)[np.argmin(np.abs(x), axis=1)]
    default -= (default*x).sum(1, keepdims=True)*x
    y = unit(np.where(np.linalg.norm(off, axis=1, keepdims=True) > .1, off, default))
    z = np.cross(x, y)
    basis = np.stack((x, y, z), axis=2)
    return sites, basis, delta @ basis


def prepare(part, teacher):
    add_cloud(part, 100)
    add_directional(part, 100)
    add_occupied(part, 100)
    reg = registry(ROOT, part["protein"])
    tid = trajectory(part["protein"], part["replica"])
    folder = ROOT / part["protein"] / "trajectories" / tid / "hb-learned-coordinate-paths"
    folder.mkdir(exist_ok=True)
    key = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    path = folder / f"{key}-{teacher}.npz"
    if path.is_file():
        with np.load(path) as cache:
            if np.array_equal(cache["pair"], part["pair"]) and np.array_equal(cache["origin"], part["origin"]):
                part.update({k: cache[k] for k in cache.files if k not in ("pair", "origin")})
                return
    atoms = reg.atoms(tid).to_pydict()
    residues = topology(atoms)[0]
    ca = np.array([r["CA"] for r in residues])
    owner = np.full(len(atoms["name"]), -1, dtype=np.intp)
    for i, residue in enumerate(residues):
        owner[list(residue.values())] = i
    result = dict(sites=[], coarse=[])
    if teacher:
        result["teacher"] = []
    for start, end in zip(np.r_[0, part["ends"][:-1]], part["ends"]):
        if start == end:
            continue
        origin = int(part["origin"][start])
        length = 11 if teacher else 1
        block = next(reg.blocks(tid, start=origin, stop=origin+length, chunk_frames=length))
        position = np.asarray(block.positions[0])
        box = cell(block.box[0])
        sites, basis, local = local_sites(position, box, part["pair"][start:end], atoms)
        result["sites"].append(local)
        values, modes, _, _, _ = elastic_modes(position[ca], box)
        if not len(values):
            raise ValueError("No coarse modes available")
        rng = np.random.default_rng([SEED, origin, int(part["replica"])])
        signal = mode_paths(modes, values, rng)[:, (0, 2, 4, 7)]
        coarse = np.einsum("ncm,rtm->rtnc", modes, signal)
        coarse = coarse[:, :, np.maximum(owner[sites], 0)]
        coarse -= coarse[:, :, :, :1].copy()
        result["coarse"].append(np.einsum("rtnsc,nck->nrtsk", coarse, basis).mean(axis=1))
        if teacher:
            if not np.allclose(block.time[list(FRAMES)]-block.time[0], np.array(FRAMES)*100., rtol=0, atol=.01):
                raise ValueError(f"Unexpected frame cadence in {tid}")
            frames = []
            for t in FRAMES:
                new_box = cell(block.box[t])
                ref = block.positions[t, sites]
                local_new = _mic(ref-ref[:, :1], new_box) @ basis
                frames.append(local_new-local)
            teacher_path = np.stack(frames, axis=1)
            label = np.linalg.norm(local[:, 1]+teacher_path[:, -1, 1], axis=1) <= 3.5
            if not np.array_equal(label, part["y"][start:end]):
                raise ValueError("Teacher coordinates disagree with evaluation labels")
            result["teacher"].append(teacher_path)
    values = {k: np.concatenate(v).astype(np.float32) for k, v in result.items()}
    part.update(values)
    with NamedTemporaryFile(dir=folder, delete=False) as temporary:
        np.savez(temporary, pair=part["pair"], origin=part["origin"], **values)
    Path(temporary.name).replace(path)


def descriptors(part):
    base = part["base"]
    return np.column_stack((part["pair"][:, [2, 6, 7]], base[:, :24], part["sites"].reshape(-1, 15),
                            part["directional"][:, :8], part["coarse"].reshape(-1, 60))).astype(np.float32)


def network(width):
    from torch import nn

    return nn.Sequential(nn.Linear(width, 112), nn.SiLU(), nn.Linear(112, 96),
                         nn.SiLU(), nn.Linear(96, 60*6+16*4))


def decode_state(origin, path):
    d = np.linalg.norm(origin[:, None, 1]+path[:, :, 1], axis=2)
    other = np.linalg.norm(origin[:, None, 4]+path[:, :, 4], axis=2)
    has_competitor = np.linalg.norm(origin[:, 4]-origin[:, 1], axis=1) > 1e-5
    before = np.column_stack((np.linalg.norm(origin[:, 1], axis=1), d[:, :-1]))
    state = np.where(d-before < -.18, 0, np.where(d-before > .18, 1, 2))
    return np.where((other+.12 < d) & has_competitor[:, None], 3, state).astype(np.int64)


def constrain(origin, proposed):
    import torch

    result = origin[:, None, None]+proposed
    donor_length = torch.linalg.vector_norm(origin[:, 2], dim=-1)[:, None, None, None]
    acceptor_length = torch.linalg.vector_norm(origin[:, 3]-origin[:, 1], dim=-1)[:, None, None, None]
    donor = result[:, :, :, 0]*0.
    a = result[:, :, :, 1]
    donor_neighbor = torch.nn.functional.normalize(result[:, :, :, 2], dim=-1)*donor_length
    acceptor_neighbor = a + torch.nn.functional.normalize(result[:, :, :, 3]-a, dim=-1)*acceptor_length
    constrained = torch.stack((donor, a, donor_neighbor, acceptor_neighbor, result[:, :, :, 4]), dim=3)
    return constrained


def fit(parts, folder):
    import torch
    from torch.nn import functional as F

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for generator training")
    torch.manual_seed(SEED)
    x = np.concatenate([descriptors(p) for p in parts])
    origin = np.concatenate([p["sites"] for p in parts])
    target = np.concatenate([p["teacher"] for p in parts])
    coarse = np.concatenate([p["coarse"] for p in parts])
    labels = np.concatenate([p["y"] for p in parts]).astype(np.float32)
    states = decode_state(origin, target)
    center, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-4)
    norm = np.clip((x-center)/scale, -12., 12.)
    data = [torch.as_tensor(v, device="cuda") for v in (norm, origin, target, coarse, labels, states)]
    model = network(norm.shape[1]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.0015)
    started = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(16):
        for ids in torch.randperm(len(x), device="cuda").split(2048):
            tx, sites, observed, initial, y, state = (row[ids] for row in data)
            output = model(tx)
            heads = output[:, :360].reshape(-1, 6, 4, 5, 3)
            sigma = F.softplus(heads[:, 1])+.06
            normalized_error = ((observed-heads[:, 0])/sigma).clamp(-15, 15)
            nll = .5*normalized_error.square()+sigma.log()
            corrected = initial+heads[:, 2]
            transition = output[:, 360:].reshape(-1, 4, 4, 4)
            previous = torch.cat((torch.full_like(state[:, :1], 2), state[:, :-1]), dim=1)
            logits = transition.gather(2, previous[:, :, None, None].expand(-1, -1, 1, 4)).squeeze(2)
            paths = constrain(sites, 1.5*heads[:, 3:].tanh())
            end = torch.linalg.vector_norm(paths[:, :, -1, 1], dim=-1)
            event = ((3.5-end)/.30).amax(dim=1)
            colliding = F.relu(2.45-torch.linalg.vector_norm(
                paths[:, :, :, 1:3]-paths[:, :, :, :2], dim=-1))
            # The (donor neighbor, acceptor) check has no meaning for duplicate sites.
            pocket = torch.linalg.vector_norm(sites[:, 2], dim=-1) > .7
            collision = colliding[:, :, :, 0].square().mean()
            collision += (colliding[:, :, :, 1].square()*pocket[:, None, None]).mean()
            delta = torch.diff(paths, dim=2)
            loss = (nll.mean() + F.smooth_l1_loss(corrected, observed) +
                    .3*F.cross_entropy(logits.transpose(1, 2), state) +
                    F.binary_cross_entropy_with_logits(event, y) + .3*collision +
                    .12*delta.square().mean())
            opt.zero_grad()
            loss.backward()
            opt.step()
    torch.cuda.synchronize()
    seconds = perf_counter()-started
    peak = torch.cuda.max_memory_allocated()
    if not np.isfinite(loss.item()):
        raise ValueError("Generator produced nonfinite loss")
    output = folder/"generator.pt"
    torch.save(dict(state=model.cpu().state_dict(), center=torch.from_numpy(center),
                    scale=torch.from_numpy(scale)), output)
    ix = np.random.default_rng(SEED).choice(len(x), min(24000, len(x)), replace=False)
    np.savez_compressed(folder/"teacher_library.npz", descriptors=norm[ix, :50],
                        displacement=target[ix], state=states[ix])
    return dict(seconds=seconds, peak_cuda_bytes=peak, teacher_rows=len(x),
                last_batch_loss=loss.item(), sha256=hashlib.sha256(output.read_bytes()).hexdigest())


def summarize(site_paths, d):
    distance = np.linalg.norm(site_paths[:, :, :, 1], axis=-1)
    change = distance-d[:, None, None]
    return np.column_stack((change.mean((1, 2)), change.std((1, 2)), change.min((1, 2)),
                            change.max((1, 2)), (distance <= 3.5).mean((1, 2)),
                            (distance <= 4.).mean((1, 2)), change[:, :, -1].mean(1),
                            (np.diff(distance, axis=2) < 0).mean((1, 2)))).astype(np.float32)


def prepare_features(parts, folder):
    import torch
    from torch.nn import functional as F

    bundle = torch.load(folder/"generator.pt", map_location="cpu", weights_only=True)
    model = network(len(bundle["center"]))
    model.load_state_dict(bundle["state"])
    model.eval()
    with np.load(folder/"teacher_library.npz") as library:
        descriptors_train, displacement, state = (library[k] for k in ("descriptors", "displacement", "state"))
    # Compact origin-shape embeddings make the teacher lookup tractable in high dimensions.
    subset = [0, 1, 2, 3, 4, 12, 13, 21, 30, 31, 33, 34, 37, 38]
    tree = cKDTree(descriptors_train[:, subset])
    states = [{k: np.flatnonzero(state[:, t] == k) for k in range(4)} for t in range(4)]
    rng = np.random.default_rng(SEED)
    with torch.inference_mode():
        for part in parts:
            x = descriptors(part)
            norm = np.clip((x-bundle["center"].numpy())/bundle["scale"].numpy(), -12., 12.)
            blocks = {i: [] for i in range(21, 26)}
            for ids in np.array_split(np.arange(len(x)), max(1, (len(x)+2047)//2048)):
                coord = part["sites"][ids]
                output = model(torch.from_numpy(norm[ids]))
                h = output[:, :360].reshape(-1, 6, 4, 5, 3)
                mean = h[:, 0].numpy()
                spread = (F.softplus(h[:, 1])+.06).numpy()
                tc = torch.from_numpy(coord)
                d = part["pair"][ids, 2]

                def constrained(path):
                    return constrain(tc, torch.as_tensor(path, dtype=torch.float32)).numpy()

                # Sample correlated coordinate fields across the prediction window.
                latent = rng.normal(size=(len(ids), 5, 1, 5, 3))
                proposal = mean[:, None] + spread[:, None]*(.8*latent +
                    .6*rng.normal(size=(len(ids), 5, 4, 5, 3)))
                blocks[21].append(summarize(constrained(proposal), d))
                coarse = part["coarse"][ids]+h[:, 2].numpy()
                blocks[22].append(summarize(constrained(coarse[:, None]), d))
                _, neighbors = tree.query(norm[ids][:, subset], k=8)
                copied = displacement[neighbors]
                blocks[24].append(summarize(constrained(copied), d))
                transition = output[:, 360:].reshape(-1, 4, 4, 4).softmax(dim=-1).numpy()
                generated = np.zeros((len(ids), 5, 4, 5, 3), dtype=np.float32)
                current_state = np.full((len(ids), 5), 2)
                rows = np.arange(len(ids))[:, None]
                for t in range(4):
                    p = transition[rows, t, current_state]
                    current_state = np.minimum((rng.random((*current_state.shape, 1)) >
                                                p.cumsum(axis=2)).sum(axis=2), 3)
                    for k in range(4):
                        take = current_state == k
                        bank = states[t][k]
                        if not len(bank) or not np.any(take):
                            continue
                        best = state[neighbors, t] == k
                        choice = np.where(best.any(axis=1), neighbors[np.arange(len(ids)), best.argmax(axis=1)],
                                          rng.choice(bank, len(ids)))
                        chosen = np.broadcast_to(choice[:, None], take.shape)[take]
                        step = displacement[chosen, t]
                        if t:
                            step = step-displacement[chosen, t-1]
                        generated[:, :, t][take] = step
                blocks[23].append(summarize(constrained(generated.cumsum(axis=2)), d))
                pseudo = constrain(tc, 1.5*h[:, 3:].tanh()).numpy()
                blocks[25].append(summarize(pseudo, d))
            for i, values in blocks.items():
                part[f"learnedcoord{i}"] = np.concatenate(values)
            print("COORDINATE FEATURES", part["protein"], part["replica"], flush=True)


def main():
    folder = OUT/STAGE
    folder.mkdir(parents=True, exist_ok=True)
    names = tuple(json.loads((OUT/"diverse_training_panel.json").read_bytes())["proteins"][:8])
    training, panel = TRAIN+ADDITIONAL_TRAINING, panel10()
    if set(names) & set(training) or set(training+names) & set(panel+TEST+HISTORICAL):
        raise ValueError("Overlapping protein partitions")
    start = perf_counter()
    teachers, train, valid = (load(group, 100, geometry=True) for group in (names, training, panel))
    for group, target in ((teachers, True), (train, False), (valid, False)):
        for part in group:
            prepare(part, target)
            print("COORDINATE INPUTS", part["protein"], part["replica"], target, flush=True)
    prep = perf_counter()-start
    record = folder/"generator.json"
    if record.is_file():
        generator = json.loads(record.read_bytes())
        if generator["sha256"] != hashlib.sha256((folder/"generator.pt").read_bytes()).hexdigest():
            raise ValueError("Generator checkpoint checksum changed")
    else:
        generator = fit(teachers, folder)
        dump(record, generator)
    print("GENERATOR CUDA", generator, flush=True)
    start = perf_counter()
    prepare_features(train+valid, folder)
    prediction_seconds = perf_counter()-start
    for p in valid:
        add_explicit(p, 100)
        add_explicit_context(p)
    recipe = json.loads((OUT/"selections/T1I2007/ap_recipe.json").read_bytes())
    _, baseline = replay(valid, recipe)
    metrics = validation_report(valid, baseline)["candidate"]
    if not np.isclose(metrics["auprc"], recipe["best"]["auprc"], atol=1e-12, rtol=0):
        raise ValueError("Frozen T1I2007 score changed")
    report = dict(validation=panel, training=training, teacher_proteins=names, generator=generator,
                  cpu_feature_seconds=prep, cpu_generator_inference_seconds=prediction_seconds,
                  baseline=metrics, models={})
    for i in range(21, 26):
        name = f"learnedcoord{i}"
        stage = STAGE+f"/{name}"
        path = OUT/stage
        if not (path/"selection.json").is_file():
            explore(stage, (("xgb", 118, f"hb-origin-stacked-{name}", False, 6, 1.),),
                    1940+i, train, valid)
        selected = json.loads((path/"selection.json").read_bytes())
        q = predict(valid, path, selected)
        mixtures = {str(w): validation_report(valid, [p+w*(r-p) for p, r in zip(baseline, q)])
                    for w in (.03125, .0625, .125, .25)}
        report["models"][name] = dict(record=selected, mixtures=mixtures)
        dump(folder/"comparison.json", report)
        print("COMPLETE", name, selected["validation"]["candidate"], flush=True)


if __name__ == "__main__":
    main()
