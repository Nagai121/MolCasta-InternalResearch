"""Reusable static atom environments before ROD screening, with CUDA readouts."""
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tseries.data import HISTORICAL, REPLICAS, TEST, cell, frame, registry, shard, topology, trajectory
from tseries.features import _mic
from tseries.hb_heavy_dynamics import neighbor_pairs
from tseries.hb_single_structure import OUT, ROOT
from tseries.hb_validation10 import panel10
from tseries.search_events import count_to_recall, metrics
from .explore import record

DEST = Path("runs/g2i/shared50")
FAMILIES = ("radial", "inherited", "density", "cage", "pressure", "chemistry",
            "residue", "propagated", "matching", "combined")
LOSSES = ("bce", "attention", "focal", "brier", "multiscale")


def atomic_environment(position, box, atoms):
    """Build arrays indexed by atom before any pair is read."""
    i,j=neighbor_pairs(position,box,5.25).T
    off=_mic(position[j]-position[i],box)
    dist=np.linalg.norm(off,axis=1)
    unit=off/np.maximum(dist[:,None],.001)
    decay=np.exp(-(dist-1.3)*.7)
    count=np.column_stack([np.bincount(np.r_[i,j],weights=np.tile(dist<r,2),
                                       minlength=len(position)) for r in (2.,3.,4.,5.25)])
    tensor=np.broadcast_to(np.eye(3)*.8,(len(position),3,3)).copy()
    spring=decay[:,None,None]*unit[:,:,None]*unit[:,None,:]
    np.add.at(tensor,i,spring)
    np.add.at(tensor,j,spring)
    compliance=np.linalg.inv(tensor).astype(np.float32)
    push=np.maximum(3.1-dist,0.)*(dist>2.05)-.15*np.exp(-((dist-3.9)/.5)**2)
    force=np.zeros_like(position)
    np.add.at(force,i,-unit*push[:,None])
    np.add.at(force,j,unit*push[:,None])
    motion=np.einsum("nij,nj->ni",compliance,force)
    weight=decay*(dist>2.05)
    degree=np.bincount(np.r_[i,j],weights=np.tile(weight,2),minlength=len(position))
    field=motion.copy()
    for _ in range(3):
        neighbors=np.zeros_like(field)
        np.add.at(neighbors,i,field[j]*weight[:,None])
        np.add.at(neighbors,j,field[i]*weight[:,None])
        field=motion+.7*neighbors/(.3+degree[:,None])
    polar=np.isin(atoms["element"],("N","O","S"))
    nearpolar=np.bincount(np.r_[i,j],weights=np.r_[polar[j]*weight,polar[i]*weight],
                          minlength=len(position))
    polarvec=np.zeros_like(position)
    np.add.at(polarvec,i,unit*(polar[j]*weight)[:,None])
    np.add.at(polarvec,j,-unit*(polar[i]*weight)[:,None])
    _, owner=np.unique(atoms["residue_index"],return_inverse=True)
    residue_count=np.bincount(owner)
    residue=np.column_stack([np.bincount(owner,weights=v)/residue_count
                             for v in (degree,nearpolar,count[:,2],np.linalg.norm(motion,axis=1))])
    return count,compliance,motion,field,nearpolar,polarvec,residue[owner]


def project(pair, current, state):
    count,tensor,motion,field,polar,polarvec,residue=state
    a,b=pair[:,:2].astype(np.intp).T
    d=pair[:,2]
    u=pair[:,3:6]/d[:,None]
    def directional(v):
        return np.column_stack(((v[a]*u).sum(1),-(v[b]*u).sum(1)))
    softness=np.column_stack([np.einsum("ni,nij,nj->n",u,tensor[k],u) for k in (a,b)])
    q=directional(motion)
    flow=directional(field)
    energy=np.exp(-(d-3.5))*np.exp(np.clip(flow.sum(1),-1,1))
    share=[]
    for k in (a,b):
        total=np.bincount(k,weights=energy)[k]
        share.extend((energy/(.05+total), total-energy))
    blocks=(
        np.column_stack((d,d*d,pair[:,6:8])),
        current[:,[1,6,7,12,13,39,40,56,57,118,119,134,135,142,143,146,147]],
        np.column_stack((count[a],count[b])),
        np.column_stack((softness,np.trace(tensor[a],axis1=1,axis2=2),
                         np.trace(tensor[b],axis1=1,axis2=2))),
        np.column_stack((q, q.sum(1),np.linalg.norm(motion[a]-motion[b],axis=1))),
        np.column_stack((polar[a],polar[b],directional(polarvec))),
        np.column_stack((residue[a],residue[b])),
        np.column_stack((flow,flow.sum(1),flow-q)),
        np.column_stack((energy, *share)),
    )
    return np.column_stack(blocks).astype(np.float32)


def candidates_from_structure(position, box, atoms):
    """Static inference entry point: atom environment, exhaustive ROD, then pair features."""
    environment = atomic_environment(position, box, atoms)
    pair, structural, _, counts = frame(position, box, topology(atoms), 8.)
    return pair, project(pair, structural, environment), counts


def unit(task):
    name,replica=task
    path=shard(ROOT,name,replica,100,8.)
    reg=registry(ROOT,name)
    tid=trajectory(name,replica)
    atoms=reg.atoms(tid).to_pydict()
    with np.load(path) as z:
        pair,x,y,origin=(z[k] for k in ("pair","features","y","origin"))
        info=json.loads(str(z["meta"]))
    limits=np.r_[0,np.flatnonzero(np.diff(origin))+1,len(y)]
    rows=[]
    for a,b in zip(limits[:-1],limits[1:]):
        frame=int(origin[a])
        block=next(reg.blocks(tid,start=frame,stop=frame+1,chunk_frames=1))
        state=atomic_environment(block.positions[0],cell(block.box[0]),atoms)
        rows.append(project(pair[a:b],x[a:b],state))
    return np.concatenate(rows),y,pair[:,2].copy(),np.diff(limits),info


def build(names):
    started=time.perf_counter()
    with ThreadPoolExecutor(5) as p:
        items=list(p.map(unit,((n,r) for n in names for r in REPLICAS)))
    x,y,d,lengths,meta=zip(*items)
    merged=tuple(np.concatenate(v) for v in (x,y,d,lengths))
    print(f"Prepared {len(merged[1])} unscreened-to-6A candidates in {time.perf_counter()-started:.1f}s",
          flush=True)
    count={k:sum(m[k] for m in meta) for k in ("expanded","eligible_positives","retained_positives")}
    return (*merged,count)


def view(x,family):
    ranges=(0,4,21,29,33,37,41,49,54,59)
    i=FAMILIES.index(family)
    if family=="combined":
        return x
    if i==0:
        return x[:,:4]
    return np.column_stack((x[:,:4],x[:,ranges[i]:ranges[i+1]]))


def model(width,family):
    if family=="radial":
        return nn.Sequential(nn.Linear(width,24),nn.SiLU(),nn.Linear(24,1))
    if family=="combined":
        return nn.Sequential(nn.Linear(width,96),nn.LayerNorm(96),nn.SiLU(),
                             nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
    return nn.Sequential(nn.Linear(width,48),nn.SiLU(),nn.Linear(48,1))


def fit(x,y,dist,family,loss,path):
    torch.manual_seed(5000+FAMILIES.index(family))
    torch.cuda.reset_peak_memory_stats()
    a=time.perf_counter()
    center=torch.from_numpy(x.mean(0))
    scale=torch.from_numpy(np.maximum(x.std(0),.001))
    z=((torch.from_numpy(x)-center)/scale).clamp(-10,10).cuda()
    labels=torch.from_numpy(y.astype(np.float32)).cuda()
    distance=torch.from_numpy(dist).cuda()
    network=model(x.shape[1],family).cuda()
    optimizer=torch.optim.AdamW(network.parameters(),lr=.002)
    for _ in range(4):
        for i in torch.randperm(len(z),device=z.device).split(8192):
            s=network(z[i]).flatten()
            t=labels[i]
            loss_vec=F.binary_cross_entropy_with_logits(s,t,reduction="none")
            p=s.sigmoid()
            if loss=="attention":
                loss_vec=loss_vec*(1+.8*t*(distance[i]>5.5))
            elif loss=="focal":
                loss_vec=loss_vec*(p-t).abs().sqrt()
            elif loss=="brier":
                loss_vec=loss_vec+(p-t).square()
            elif loss=="multiscale":
                loss_vec=loss_vec*(1+.6*t+.4*(distance[i]>6))
            objective=loss_vec.mean()
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            optimizer.step()
    assert next(network.parameters()).grad.is_cuda
    torch.cuda.synchronize()
    allocated=torch.cuda.max_memory_allocated()
    checkpoint=dict(state=network.cpu().state_dict(),family=family,center=center,scale=scale)
    torch.save(checkpoint,path)
    return time.perf_counter()-a,allocated


def predict(x,path):
    saved=torch.load(path,map_location="cpu",weights_only=True)
    net=model(x.shape[1],saved["family"]).eval()
    net.load_state_dict(saved["state"])
    z=((torch.from_numpy(x)-saved["center"])/saved["scale"]).clamp(-10,10)
    with torch.inference_mode():
        return np.concatenate([net(b).flatten().sigmoid().numpy() for b in z.split(32768)])


def screen(prob,near,lengths):
    retained=np.zeros(len(prob),bool)
    at=0
    for n in lengths:
        end=at+n
        quota=int(near[at:end].sum())
        if quota==n:
            retained[at:end]=True
        elif quota:
            ranking=np.argsort(-prob[at:end],kind="stable")[:quota]
            retained[at+ranking]=True
        at=end
    assert retained.sum()==near.sum()
    return retained


def evaluate(y,d,lengths,meta,p):
    near=d<=6.
    kept=screen(p,near,lengths)
    def measures(mask):
        return dict(**metrics(y[mask],p[mask]),rows=int(mask.sum()),positives=int(y[mask].sum()),
                    r80_conditioned=count_to_recall(y[mask],p[mask],np.ones(mask.sum(),bool)))
    return dict(fixed_6a=measures(near), screened=measures(kept),
                selection=dict(positive_recall=float(y[kept].sum()/meta["eligible_positives"]),
                               retained_positives=int(y[kept].sum()),
                               gained_outside=int((y&kept&~near).sum()),
                               lost_inside=int((y&near&~kept).sum())),
                all8_r80=count_to_recall(y,p,kept))


def main():
    torch.set_num_threads(3)
    DEST.mkdir(parents=True,exist_ok=True)
    train=tuple(json.loads((OUT/"volume_training_panel.json").read_bytes())["proteins"])[:24]
    valid=panel10()
    assert not set(train)&set(valid+TEST+HISTORICAL)
    start=time.perf_counter()
    x,y,d,_,_=build(train)
    v,z,dv,lengths,meta=build(valid)
    near=dv<=6
    report=dict(train=train,validation=valid,feature_seconds=time.perf_counter()-start,
                cuda=torch.cuda.get_device_name(),training_rows=len(y),rows_8a=len(z),
                positive_8a=int(z.sum()),rod=meta,baseline_6a_candidates=int(near.sum()),
                baseline_6a_positive=int(z[near].sum()),trials={})
    record(DEST/"results.json",report)
    for family in FAMILIES:
        train_x,valid_x=view(x,family),view(v,family)
        for objective in LOSSES:
            name=f"{family}-{objective}"
            path=DEST/f"{name}.pt"
            fit_sec,gpu=fit(train_x,y,d,family,objective,path)
            t=time.perf_counter()
            p=predict(valid_x,path)
            cpu=time.perf_counter()-t
            row=dict(**evaluate(z,dv,lengths,meta,p),fit_seconds=fit_sec,cpu_seconds=cpu,
                     gpu_bytes=gpu,checkpoint=path.name)
            report["trials"][name]=row
            record(DEST/"results.json",report)
            print(name,row["selection"],row["fixed_6a"]["auprc"],flush=True)


if __name__=="__main__":
    main()
