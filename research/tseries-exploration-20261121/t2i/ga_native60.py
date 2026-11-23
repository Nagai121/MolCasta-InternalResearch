"""Sixty trainable native-MD readouts, selected by protein-held-out development."""
import json
from pathlib import Path
import time

import numpy as np
import torch
from scipy.special import logit
from torch import nn
from torch.nn import functional as F

from tseries.data import TEST
from .explore import record, score
from .ga_native240 import CONFIRM, DEST, DEV, WINDOWS, signals, simulate

FAMILIES={
    "mean":("closing",),
    "distribution":("closing","occupancy","soft_occupancy"),
    "endpoint":("closing","endpoint"),
    "rod":("rod_seed",),
    "distribution_and_rod":("closing","occupancy","soft_occupancy","rod_seed"),
    "adaptive":("closing","occupancy","endpoint","md_selective"),
}


def inputs(rows,window,branches,kind):
    fields=[signals(p,window,branches) for p in rows]
    return np.column_stack([np.concatenate([p[k] for p in fields]) for k in FAMILIES[kind]]).astype(np.float32)


def fit(x,base,y):
    mean=torch.from_numpy(x.mean(0))
    scale=torch.from_numpy(np.maximum(x.std(0),.01))
    a=((torch.from_numpy(x)-mean)/scale).clamp(-8,8).cuda()
    offset=torch.from_numpy(logit(base.clip(1e-6,1-1e-6)).astype(np.float32)).cuda()
    labels=torch.from_numpy(y.astype(np.float32)).cuda()
    model=nn.Linear(a.shape[1],1).cuda()
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    optimizer=torch.optim.Adam(model.parameters(),lr=.04)
    for _ in range(36):
        change=.40*model(a).flatten().tanh()
        loss=F.binary_cross_entropy_with_logits(offset+change,labels)+.015*change.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    assert model.weight.grad.is_cuda
    return dict(state=model.cpu().state_dict(),mean=mean,scale=scale)


def infer(x,base,saved):
    a=((torch.from_numpy(x)-saved["mean"])/saved["scale"]).clamp(-8,8)
    model=nn.Linear(a.shape[1],1)
    model.load_state_dict(saved["state"])
    prior=torch.from_numpy(logit(base.clip(1e-6,1-1e-6)).astype(np.float32))
    with torch.inference_mode():
        return (prior+.4*model(a).flatten().tanh()).sigmoid().numpy()


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--confirmation",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(3)
    trials={}
    if args.confirmation:
        locked=json.loads((DEST/"learned.json").read_bytes())
        selected=locked["locked"]
        for proteins,name in ((CONFIRM,"learned_new"),(TEST,"learned_previous")):
            rows,_=simulate(proteins)
            p=np.concatenate([r["frozen"] for r in rows])
            cases={}
            for key in selected:
                w,b,kind=key.split("/")
                saved=torch.load(DEST/locked["trials"][key]["checkpoint"],map_location="cpu",weights_only=True)
                cases[key]=score(rows,infer(inputs(rows,int(w),int(b),kind),p,saved))
            record(DEST/f"{name}.json",dict(proteins=proteins,baseline=score(rows,p),trials=cases))
        return
    dev,_=simulate(DEV)
    y=np.concatenate([r["y"] for r in dev])
    p=np.concatenate([r["frozen"] for r in dev])
    group=np.concatenate([np.full(len(r["y"]),r["protein"]) for r in dev])
    for w in WINDOWS:
        for b in (1,2):
            for family in FAMILIES:
                a=inputs(dev,w,b,family)
                started=time.perf_counter()
                oof=np.zeros(len(y),np.float32)
                for name in DEV:
                    hold=group==name
                    estimator=fit(a[~hold],p[~hold],y[~hold])
                    oof[hold]=infer(a[hold],p[hold],estimator)
                estimator=fit(a,p,y)
                checkpoint=f"learned-{w}-{b}-{family}.pt"
                torch.save(estimator,DEST/checkpoint)
                key=f"{w}/{b}/{family}"
                trials[key]=dict(metrics=score(dev,oof),checkpoint=checkpoint,
                                 fit_cv_seconds=time.perf_counter()-started)
    order=sorted(trials,key=lambda k:(-trials[k]["metrics"]["auprc"],
                                    trials[k]["metrics"]["r80"]))
    locked=list(dict.fromkeys((order[0],next(k for k in order if k.endswith("/distribution")),
                          next(k for k in order if k.endswith("/distribution_and_rod")))))
    record(DEST/"learned.json",dict(baseline=score(dev,p),trials=trials,locked=locked))
    print("Completed",len(trials),"learned conditions",locked,flush=True)


if __name__=="__main__":
    main()
