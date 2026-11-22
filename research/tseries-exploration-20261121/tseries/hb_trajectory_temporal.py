"""Temporal-supervision follow-up for proposals 21–25."""
import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, log_loss

from .data import HISTORICAL, TEST, TRAIN, cell, registry, topology, trajectory
from .features import _mic
from .hb_ap_replay import replay
from .hb_explicit_context import add_explicit_context
from .hb_explicit_hydrogen import add_explicit
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, ROOT, explore, load, predict, validation_report
from .hb_trajectory_screen import band_comparison, features, generator_input, summary, T
from .hb_validation10 import panel10
from .search_events import EXTRA_TRAINING, dump

FRAMES = (1, 3, 5, 10)
GRID = np.array([0, *FRAMES]) / 10.
STAGE = "ap10_trajectory_temporal"


def network(width):
    from torch import nn

    return nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 64))


def teacher(part):
    reg = registry(ROOT, part["protein"])
    tid = trajectory(part["protein"], part["replica"])
    result = []
    for start, end in zip(np.r_[0, part["ends"][:-1]], part["ends"]):
        if start == end:
            continue
        t = int(part["origin"][start])
        block = next(reg.blocks(tid, start=t, stop=t+11, chunk_frames=11))
        a, b = part["pair"][start:end, :2].astype(np.intp).T
        if not np.allclose(block.time[list(FRAMES)]-block.time[0], np.array(FRAMES)*100., atol=.01, rtol=0):
            raise ValueError(f"Unexpected teacher timestamps in {tid}")
        distances = [np.linalg.norm(_mic(block.positions[k,b]-block.positions[k,a], cell(block.box[k])), axis=1)
                     for k in FRAMES]
        result.append(np.column_stack(distances))
    values = np.concatenate(result).astype(np.float32)
    if not np.array_equal(values[:, -1] <= 3.5, part["y"]):
        raise ValueError("Temporal teacher disagrees with the evaluated labels")
    part["training_path"] = values


def branch_trials(position, box, pair, topo, rng):
    a, b = pair[:, :2].astype(np.intp).T
    d = pair[:, 2]
    displacement = _mic(position[b]-position[a], box)
    direction = displacement / d[:,None]
    order = np.lexsort((d,a))
    sorted_a = a[order]
    first = np.r_[0,np.flatnonzero(np.diff(sorted_a))+1]
    count = np.diff(np.r_[first,len(a)])
    best = np.repeat(order[first],count)
    runner_up = np.repeat(order[first+np.minimum(count-1,1)],count)
    alternate = np.empty(len(a),dtype=int)
    alternate[order] = np.where(order==best,runner_up,best)
    other = direction[alternate]
    ramps = np.sin(np.pi*T*.85)
    shift = .35*np.stack((direction,other,-direction,-other),axis=1)
    motion = shift[:,:,None,:] * ramps[None,None,:,None]
    paths = np.linalg.norm(displacement[:,None,None]-motion,axis=-1)
    competitor = np.linalg.norm(displacement[alternate,None,None]-motion,axis=-1)
    competition = summary(paths,d)
    competition[:,4] = ((paths<=3.5)&(paths<competitor)).mean((1,2))
    competition[:,5] = (np.diff(paths<competitor,axis=2)).mean((1,2))

    coarse = summary(paths[:,[0,2]],d)
    active = (paths[:,0].min(1)<3.85)&(paths[:,2].max(1)>3.65)
    if np.any(active):
        extra = rng.normal(0.,.22,(active.sum(),4,3))
        extra -= extra.mean(1,keepdims=True)
        trials = np.linalg.norm(displacement[active,None,None]-extra[:,:,None,:]*T[None,None,:,None],axis=-1)
        coarse[active] = summary(np.concatenate((paths[active][:,[0,2]],trials),axis=1),d[active])

    domains = np.full(len(position),0,dtype=int)
    for atoms in topo[0]:
        domains[list(atoms.values())] = atoms["CA"]
    anchor = _mic(position[a]-position[domains[a]],box)
    length = np.linalg.norm(anchor,axis=1)
    refined = paths[:,[0,1]].copy()
    chosen = refined.min((1,2)) < 4.25
    if np.any(chosen):
        trial = anchor[chosen,None,None,:]+motion[chosen,:2]
        # Project the selected local displacement back to its anchor radius.
        trial *= length[chosen,None,None,None]/np.maximum(np.linalg.norm(trial,axis=-1,keepdims=True),1e-6)
        local = trial-anchor[chosen,None,None,:]
        refined[chosen] = np.linalg.norm(displacement[chosen,None,None]-local,axis=-1)
    return competition,coarse,summary(refined,d),int(active.sum()),int(chosen.sum())


def prepare(part, stride):
    features(part,stride)
    reg = registry(ROOT,part["protein"])
    tid = trajectory(part["protein"],part["replica"])
    topo = topology(reg.atoms(tid).to_pydict())
    rows = []
    for start,end in zip(np.r_[0,part["ends"][:-1]],part["ends"]):
        if start == end:
            continue
        origin = int(part["origin"][start])
        block = next(reg.blocks(tid,start=origin,stop=origin+1))
        rows.append(branch_trials(block.positions[0],cell(block.box[0]),part["pair"][start:end],topo,
                                  np.random.default_rng(27182+origin)))
    for i in range(3):
        part[f"temporal{18+i}"] = np.concatenate([row[i] for row in rows])
    part["adaptive_count"] = sum(row[3] for row in rows)
    part["refined_count"] = sum(row[4] for row in rows)


def fit_generator(parts, folder):
    import torch
    from torch.nn import functional as F

    torch.manual_seed(27182)
    x = np.concatenate([generator_input(p) for p in parts])
    d = x[:, 0].copy()
    y = np.concatenate([p["training_path"] for p in parts])
    c = np.concatenate([p["motion11"][:, 6] for p in parts])
    center, scale = x.mean(0), np.maximum(x.std(0), 1e-5)
    norm = (x-center)/scale
    xr, dr, yr, cr = (torch.as_tensor(v, device="cuda") for v in (norm, d, y, c))
    clock = time.perf_counter()
    model = network(x.shape[1]).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    edges = yr.new_tensor([3.5,4.75])
    timeline = yr.new_tensor(GRID[1:], dtype=torch.float32)
    for _ in range(10):
        for ids in torch.randperm(len(yr), device="cuda").split(4096):
            optimizer.zero_grad()
            z = model(xr[ids])
            target = (yr[ids] - dr[ids,None]).clamp(-4,4)
            sigma = F.softplus(z[:,4:8]) + .08
            nll = .5*((target-z[:,:4])/sigma).square() + sigma.log()
            corrected = z[:,8:12] + cr[ids,None]*timeline
            states = torch.bucketize(yr[ids].contiguous(), edges)
            previous = torch.cat((torch.bucketize(dr[ids],edges)[:,None],states[:,:-1]),dim=1)
            markov = z[:,12:48].reshape(-1,4,3,3)
            logits = markov.gather(2,previous[:,:,None,None].expand(-1,-1,1,3)).squeeze(2)
            latent = dr[ids,None,None] + 2.*z[:,48:64].reshape(-1,4,4).tanh()
            event_logits = (3.5-latent).amax(dim=1)/.3
            loss = (nll.mean() + F.smooth_l1_loss(corrected,target) + F.cross_entropy(logits.transpose(1,2),states)
                    + F.binary_cross_entropy_with_logits(event_logits,(yr[ids]<=3.5).float()))
            loss.backward()
            optimizer.step()
    torch.cuda.synchronize()
    model = model.cpu().eval()
    path = folder / "temporal_generator.pt"
    torch.save(dict(model=model.state_dict(), center=torch.from_numpy(center), scale=torch.from_numpy(scale)), path)
    ix = np.random.default_rng(27182).choice(len(x),min(16000,len(x)),replace=False)
    library_path = folder/"temporal_library.npz"
    np.savez_compressed(library_path, x=norm[ix,:9], displacement=(y-d[:,None])[ix])
    seconds = time.perf_counter()-clock
    return *load_generator(folder), path, seconds


def load_generator(folder):
    import torch

    state = torch.load(folder/"temporal_generator.pt", map_location="cpu", weights_only=True)
    restored = network(len(state["center"]))
    restored.load_state_dict(state["model"])
    with np.load(folder/"temporal_library.npz") as data:
        tree, shifts = cKDTree(data["x"]), data["displacement"]
    return restored.eval(), state["center"].numpy(), state["scale"].numpy(), tree, shifts


def add_temporal(part, model, center, scale, tree, library):
    import torch

    x = generator_input(part)
    d = x[:, 0]
    normalized = (x-center)/scale
    with torch.inference_mode():
        z = model(torch.from_numpy(normalized)).numpy()
    sigma = np.logaddexp(0.,z[:,4:8]) + .08
    quantiles = np.array([-1.,-.35,.35,1.])
    _, nearest = tree.query(normalized[:,:9],k=4)
    logits = z[:,12:48].reshape(-1,4,3,3)
    probabilities = torch.softmax(torch.from_numpy(logits),dim=3).numpy()
    state = np.repeat(np.searchsorted([3.5,4.75], d, side="left")[:,None],4,axis=1)
    rng = np.random.default_rng(27182)
    distances = np.empty((len(d),4,4))
    for step in range(4):
        rows = probabilities[np.arange(len(d))[:,None],step,state]
        state = (np.cumsum(rows,axis=2)[:,:,:-1] < rng.random((len(d),4,1))).sum(axis=2)
        distances[:,:,step] = np.take([3.25,4.1,5.6],state)
    shifts = {
        21: z[:,None,:4] + quantiles[None,:,None]*sigma[:,None,:],
        22: (z[:,8:12]+part["motion11"][:,6,None]*GRID[None,1:])[:,None,:] + .5*quantiles[None,:,None]*sigma[:,None,:],
        23: distances-d[:,None,None],
        24: library[nearest],
        25: 2.*np.tanh(z[:,48:64].reshape(-1,4,4)),
    }
    right = np.searchsorted(GRID,T)
    fraction = (T-GRID[right-1])/(GRID[right]-GRID[right-1])
    for i, value in shifts.items():
        points = np.concatenate((np.zeros_like(value[:,:,:1]),value),axis=2)
        distances = d[:,None,None] + points[:,:,right-1]*(1-fraction) + points[:,:,right]*fraction
        part[f"temporal{i}"] = summary(distances,d)


def compare(panel):
    folder = OUT/STAGE
    training_record = json.loads((folder/"comparison.json").read_bytes())
    if tuple(training_record["validation"]) != panel:
        raise ValueError("Validation panel changed")
    if hashlib.sha256((folder/"temporal_generator.pt").read_bytes()).hexdigest() != training_record["generator_sha256"]:
        raise ValueError("Temporal generator checkpoint changed")
    valid = load(panel,100,geometry=True)
    started = time.perf_counter()
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda p:prepare(p,100),valid))
    generator = load_generator(folder)
    for part in valid:
        add_temporal(part,*generator)
    motion_seconds = time.perf_counter()-started
    for part in valid:
        add_explicit(part,100)
        add_explicit_context(part)
    frozen = json.loads((OUT/"selections/T1I2007/ap_recipe.json").read_bytes())
    _, original = replay(valid,frozen)
    baseline = validation_report(valid,original)["candidate"]
    p = np.concatenate(original)
    labels = np.concatenate([part["y"] for part in valid])
    bands = np.digitize(np.concatenate([part["pair"][:,2] for part in valid]),[4.,4.75])
    result = dict(validation=panel, baseline=baseline, validation_motion_seconds=motion_seconds, models={})
    for key, entry in training_record["models"].items():
        stage = folder/f"idea_{key}"
        row = entry["record"]
        if hashlib.sha256((stage/row["fit"]["checkpoint"]).read_bytes()).hexdigest() != row["fit"]["sha256"]:
            raise ValueError(f"Selector checkpoint changed for idea {key}")
        delta = np.concatenate(predict(valid,stage,row)).astype(np.float64)-p
        result["models"][key] = band_comparison(valid,p,labels,bands,delta,baseline["logloss"],baseline["auprc"])
        print("BANDS",key,result["models"][key]["weights"],result["models"][key]["best_nonzero"],flush=True)
    dump(folder/"bands.json",result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare",action="store_true")
    args = parser.parse_args()
    panel = panel10()
    if args.compare:
        compare(panel)
        return
    extra = tuple(json.loads((OUT/"diverse_training_panel.json").read_bytes())["proteins"])
    middle = EXTRA_TRAINING + ADDITIONAL_TRAINING
    generator = extra[:8]
    training = TRAIN + middle + extra[8:]
    if set(generator) & set(training) or set(generator+training) & set(panel+TEST+HISTORICAL):
        raise ValueError("Overlapping protein partitions")
    groups = ((load(TRAIN,25,geometry=True),25),(load(middle,50,geometry=True),50),
              (load(extra[8:],100,geometry=True),100))
    teachers = load(generator,100,geometry=True)
    valid = load(panel,100,geometry=True)
    started = time.perf_counter()
    with ThreadPoolExecutor(3) as pool:
        jobs = [pool.submit(prepare,p,stride) for parts,stride in (*groups,(teachers,100),(valid,100)) for p in parts]
        jobs.extend(pool.submit(teacher,p) for p in teachers)
        for job in jobs:
            job.result()
    feature_seconds = time.perf_counter()-started
    folder = OUT / STAGE
    folder.mkdir(exist_ok=True)
    model, center, scale, tree, library, checkpoint, fit_seconds = fit_generator(teachers,folder)
    train = [p for parts,_ in groups for p in parts]
    started = time.perf_counter()
    for p in train+valid:
        add_temporal(p,model,center,scale,tree,library)
    generation_seconds = time.perf_counter()-started
    for p in valid:
        add_explicit(p,100)
        add_explicit_context(p)
    frozen = json.loads((OUT/"selections/T1I2007/ap_recipe.json").read_bytes())
    _, baseline = replay(valid,frozen)
    p = np.concatenate(baseline)
    labels = np.concatenate([r["y"] for r in valid])
    metrics = validation_report(valid,baseline)["candidate"]
    if not np.isclose(metrics["auprc"], frozen["best"]["auprc"], atol=1e-12, rtol=0):
        raise ValueError("Frozen T1I2007 score changed")
    result = dict(validation=panel, training=training, generator_training=generator, baseline=metrics,
                  teacher_ns=list(GRID[1:]), feature_wall_seconds=feature_seconds,
                  generation_cpu_seconds=generation_seconds, generator_cuda_seconds=fit_seconds,
                  validation_adaptive_candidates=sum(p["adaptive_count"] for p in valid),
                  validation_refined_candidates=sum(p["refined_count"] for p in valid),
                  generator_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(), models={})
    for i in (21,22,23,24,25,18,19,20):
        stage = f"{STAGE}/idea_{i}"
        cfg = ("xgb",118,f"hb-origin-stacked-temporal{i}",False,6,1.)
        number = 1930+i-21 if i>=21 else 1935+i-18
        explore(stage,(cfg,),number,train,valid)
        path = OUT / stage
        row = json.loads((path/"selection.json").read_bytes())
        delta = np.concatenate(predict(valid,path,row)).astype(np.float64)-p
        trials = []
        for weight in (0.,.03125,.0625,.125,.25):
            q = p + weight*delta
            trials.append(dict(weight=weight,auprc=float(average_precision_score(labels,q)),
                               logloss=float(log_loss(labels,q))))
        result["models"][i] = dict(record=row,mixtures=trials)
        dump(folder/"comparison.json",result)
        print("TEMPORAL IDEA",i,trials,flush=True)


if __name__ == "__main__":
    main()
