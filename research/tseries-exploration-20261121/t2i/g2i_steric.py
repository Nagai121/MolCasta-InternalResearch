"""Vectorized steric approach probes from a single static protein frame."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
import torch

from tseries.data import cell, registry, trajectory
from tseries.features import _mic
from tseries.hb_single_structure import OUT, ROOT
from tseries.hb_validation10 import panel10
from .explore import record, score
from .frontends import data, design, infer
from .gc_assist import matched
from .g2i_rank import fit, pairs


def probe(position, box, pair):
    a,b=pair[:,:2].astype(np.intp).T
    if not len(a):
        return np.empty((0,14), dtype=np.float32)
    if box.ndim==1:
        wrapped=position%box
        tree=cKDTree(wrapped,boxsize=box)
    else:
        wrapped=(position@np.linalg.inv(box))%1.
        tree=cKDTree(wrapped,boxsize=1.)
    endpoints=np.unique(np.r_[a,b])
    _,nearest=tree.query(wrapped[endpoints],k=min(len(position),20))
    endpoint_index=np.searchsorted(endpoints,np.stack((a,b)))
    neighbors=nearest[endpoint_index]
    endpoints=np.stack((a,b))
    opposite=endpoints[::-1]
    vectors=_mic(position[neighbors]-position[endpoints][...,None,:],box)
    original=np.linalg.norm(vectors,axis=-1)
    mask=(original>2.05)&(neighbors!=opposite[...,None])
    direction=pair[:,3:6]/pair[:,2,None]
    trial=np.stack((direction,-direction))
    projected=np.einsum("xnki,xni->xnk",vectors,trial)
    tangent=np.linalg.norm(vectors-projected[...,None]*trial[:,:,None,:],axis=-1)
    # Count new overlap relative to each origin geometry, leaving the target
    # partner out so that the feature measures the surrounding cage.
    baseline=np.maximum(2.65-original,0.)**2
    columns=[]
    for step in (.25,.5,1.):
        shifted=np.sqrt(np.maximum(original**2+step**2-2*step*projected,0.))
        excess=((np.maximum(2.65-shifted,0.)**2-baseline)*mask).sum(-1)
        columns.extend((*excess,excess.sum(0),excess.max(0)))
    corridor=mask&(projected>0.)&(projected<3.)&(tangent<2.25)
    columns.extend(corridor.sum(-1))
    return np.column_stack(columns).astype(np.float32)


def build(part):
    reg=registry(ROOT,part["protein"])
    tid=trajectory(part["protein"],part["replica"])
    rows=[]
    for start,end in zip(np.r_[0,part["ends"][:-1]],part["ends"]):
        t=int(part["origin"][start])
        frame=next(reg.blocks(tid,start=t,stop=t+1,chunk_frames=1))
        pair=part["pair"][start:end]
        rows.append(probe(frame.positions[0],cell(frame.box[0]),pair))
    return np.concatenate(rows)


def main():
    torch.set_num_threads(3)
    dest=Path("runs/g2i")
    dest.mkdir(parents=True,exist_ok=True)
    names=tuple(json.loads((OUT/"volume_training_panel.json").read_bytes())["proteins"])[:24]
    tr,at,bt=data(names)
    va,av,bv=data(panel10())
    start=time.perf_counter()
    with ThreadPoolExecutor(4) as pool:
        xt=np.concatenate(list(pool.map(build,tr)))
        xv=np.concatenate(list(pool.map(build,va)))
    seconds=time.perf_counter()-start
    labels=np.concatenate([p["y"] for p in tr])
    positives,negatives=pairs(tr,design(at["distance"],bt))
    train=np.column_stack((xt,at["distance"]))
    valid=np.column_stack((xv,av["distance"]))
    rows={}
    scores={"frozen_t1":bv}
    for family,ax,bx in (("steric",train,valid),
                         ("steric_and_response",np.column_stack((at["combined"],train)),
                          np.column_stack((av["combined"],valid)))):
        for weight in (0.,.15,.5):
            name=f"{family}-{weight}"
            ckpt=dest/f"{name}.pt"
            fit(design(ax,bt),labels,positives,negatives,weight,ckpt)
            p=infer(design(bx,bv),ckpt)
            scores[name]=p
            rows[name]=dict(metrics=score(va,p),checkpoint=ckpt.name)
            print(name, rows[name]["metrics"]["auprc"],flush=True)
    record(dest/"steric_probe.json",dict(baseline=score(va,bv),rows=rows,feature_seconds=seconds,
                                       conditional=matched(va,bv,scores,same_frame=True)))


if __name__=="__main__":
    main()
