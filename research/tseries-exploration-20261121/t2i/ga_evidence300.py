"""Challenge distance-ROD with seed reliability, opponent context and calibration."""
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import logit, expit

from tseries.data import TEST
from .explore import record, score
from .ga_native240 import CONFIRM, DEV, SAMPLES, WINDOWS, simulate, signals

DEST=Path("runs/ga_evidence300")
VIEWS=("basic","agreement","agreement_gate","mean_context","competition",
       "relative_strength","disagreement_competition","window_stability",
       "rod_control","all_no_rod")
RECIPES=("logloss","brier_joint","rank_joint","temperature","gated","shrink")
THRESHOLDS=(.12,.25,.5,.75)


def features(row,window):
    d=row["pair"][:,2]
    h=row["tracks"][:,np.asarray(SAMPLES)<=window]
    closing=np.tanh((d-h.mean(1))/.25)
    occupancy=(h<=3.5).mean(1)
    soft=np.asarray(expit((3.5-h)/.2)).mean(1)
    signal=np.column_stack((closing.mean(0),occupancy.mean(0),soft.mean(0)))
    gap=np.abs(closing[0]-closing[1])
    occ_gap=np.abs(occupancy[0]-occupancy[1])
    reliability=np.exp(-gap-occ_gap)
    agreement=np.column_stack((gap,occ_gap,reliability,closing.min(0),closing.max(0),
                               occupancy.min(0),occupancy.max(0)))
    gated=signal*reliability[:,None]
    d0=row["pair"][:,:2].astype(np.intp).T
    competitor,relative=[],[]
    for endpoint in d0:
        for e in (soft.mean(0)+.04,np.exp(closing.mean(0))):
            total=np.bincount(endpoint,weights=e)[endpoint]-e
            n=np.bincount(endpoint)[endpoint]-1
            peak=np.zeros(endpoint.max()+1)
            np.maximum.at(peak,endpoint,e)
            competitor.extend((e/(.05+total+e),np.log1p(total)))
            relative.extend((e-total/np.maximum(n,1),e-peak[endpoint]))
    c=np.column_stack(competitor)
    r=np.column_stack(relative)
    quarter=h[:,:max(1,h.shape[1]//2)]
    consistency=np.column_stack((closing.mean(0)-np.tanh((d-quarter.mean((0,1)))/.25),
                                 occupancy.mean(0)-(quarter<=3.5).mean((0,1)),
                                 h.std((0,1)),h.min((0,1))-d))
    forward=signals(row,window,2)["rod_seed"]
    context=np.column_stack((d,np.exp(-((d-4.2)/1.2)**2)))
    return dict(zip(VIEWS,(signal,np.c_[signal,agreement],np.c_[signal,gated],
                          np.c_[signal,context],np.c_[signal,c],np.c_[signal,r],
                          np.c_[signal,agreement,c],np.c_[signal,consistency],
                          np.c_[signal,forward],np.c_[signal,agreement,c,r,consistency,context])))


def arrays(rows,w):
    fs=[features(p,w) for p in rows]
    return {k:np.concatenate([f[k] for f in fs]).astype(np.float32) for k in VIEWS}


class Readout(nn.Module):
    def __init__(self,width,recipe):
        super().__init__()
        self.recipe=recipe
        self.delta=nn.Linear(width,1)
        self.gate=nn.Linear(width,1)
        self.logtemp=nn.Parameter(torch.zeros(()))
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self,x,anchor):
        c=.5*self.delta(x).flatten().tanh()
        if self.recipe=="gated":
            c=c*self.gate(x).flatten().sigmoid()
        if self.recipe=="temperature":
            return (anchor+c)/self.logtemp.clamp(-.25,.25).exp()
        return anchor+c


def anchor(p):
    return torch.from_numpy(logit(p.clip(1e-6,1-1e-6)).astype(np.float32))


def fit(x,p,y,recipe):
    center=torch.from_numpy(x.mean(0))
    scale=torch.from_numpy(np.maximum(x.std(0),.015))
    x=((torch.from_numpy(x)-center)/scale).clamp(-6,6).cuda()
    a=anchor(p).cuda()
    y=torch.from_numpy(y.astype(np.float32)).cuda()
    model=Readout(x.shape[1],recipe).cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.04,weight_decay=.004)
    if recipe=="rank_joint":
        pos=torch.nonzero(y>.5).flatten()
        neg=torch.nonzero(y<=.5).flatten()
        # Focus the ranking term on negatives that have similar baseline logits.
        neg=neg[a[neg].argsort()]
        j=torch.searchsorted(a[neg],a[pos]).clamp_max(len(neg)-1)
        opposite=neg[j]
    for _ in range(28):
        l=model(x,a)
        residual=l-a
        value=F.binary_cross_entropy_with_logits(l,y)
        if recipe=="brier_joint":
            value=value+(l.sigmoid()-y).square().mean()
        elif recipe=="rank_joint":
            value=value+.04*F.softplus(l[opposite]-l[pos]).mean()
        value=value+(.08 if recipe=="shrink" else .015)*residual.square().mean()
        optimizer.zero_grad(set_to_none=True)
        value.backward()
        optimizer.step()
    assert model.delta.weight.grad.is_cuda
    return dict(state=model.cpu().state_dict(),center=center,scale=scale,recipe=recipe)


def infer(x,p,state):
    x=((torch.from_numpy(x)-state["center"])/state["scale"]).clamp(-6,6)
    model=Readout(x.shape[1],state["recipe"]).eval()
    model.load_state_dict(state["state"])
    with torch.inference_mode():
        return model(x,anchor(p)).sigmoid().numpy()


def main():
    torch.set_num_threads(3)
    DEST.mkdir(parents=True,exist_ok=True)
    dev,_=simulate(DEV)
    y=np.concatenate([r["y"] for r in dev])
    base=np.concatenate([r["frozen"] for r in dev])
    cats=np.concatenate([np.full(len(r["y"]),r["protein"]) for r in dev])
    baseline=score(dev,base)
    result=dict(proteins=DEV,baseline=baseline,trials={})
    for w in WINDOWS:
        views=arrays(dev,w)
        for label,x in views.items():
            for mode in RECIPES:
                started=time.perf_counter()
                oof=np.empty(len(y),dtype=np.float32)
                for protein in DEV:
                    held=cats==protein
                    state=fit(x[~held],base[~held],y[~held],mode)
                    oof[held]=infer(x[held],base[held],state)
                state=fit(x,base,y,mode)
                key=f"{w}/{label}/{mode}"
                name=f"{w}-{label}-{mode}.pt"
                torch.save(state,DEST/name)
                result["trials"][key]=dict(metrics=score(dev,oof),checkpoint=name,
                                           fit_cv_seconds=time.perf_counter()-started)
        record(DEST/"development.json",result)
        print(w,len(result["trials"]),flush=True)
    runs=result["trials"]
    ordered=sorted(runs,key=lambda k:(-runs[k]["metrics"]["auprc"],runs[k]["metrics"]["r80"]))
    guarded=[k for k in ordered if all(runs[k]["metrics"][m]<baseline[m]
                                       for m in ("r80","brier","logloss"))]
    selected=list(dict.fromkeys((ordered[0],*(guarded[:1]),
        next(k for k in ordered if "/basic/" in k),
        next(k for k in ordered if "/rod_control/" in k),
        next(k for k in ordered if "/competition/" in k),
        next(k for k in ordered if "/agreement_gate/" in k),
        next(k for k in ordered if k.startswith("25/")))))
    record(DEST/"locked.json",dict(selection=selected,guarded_count=len(guarded)))
    for names,panel in ((CONFIRM,"new_native"),(TEST,"previous")):
        rows,_=simulate(names)
        p=np.concatenate([r["frozen"] for r in rows])
        vs={w:arrays(rows,w) for w in {int(k.split("/")[0]) for k in selected}}
        report={}
        for k in selected:
            w,f,recipe=k.split("/")
            ckpt=DEST/runs[k]["checkpoint"]
            state=torch.load(ckpt,map_location="cpu",weights_only=True)
            report[k]=score(rows,infer(vs[int(w)][f],p,state))
        record(DEST/f"{panel}.json",dict(proteins=names,baseline=score(rows,p),selected=report))
    print("Confirmed",selected,flush=True)


if __name__=="__main__":
    main()
