"""Precision-first readout search on native trajectories, with a frozen T1 anchor."""
import json
from pathlib import Path

import numpy as np
from scipy.special import expit,logit
import torch
from torch import nn
from torch.nn import functional as F

from tseries.data import TEST
from .explore import record,score
from .ga_evidence300 import arrays as reference_inputs,infer as reference_predict
from .ga_native240 import CONFIRM,DEV,simulate
from .t2i0001_speed_fresh import PROTEINS
from .t2i0001_speed300 import old_model

DEST=Path("runs/t2i_accuracy300")
VIEWS=("basic","quantiles","consensus","thresholds","kinetics","competition",
       "timebands","static_context","histogram","full")
ARCH=("linear","interaction","residual","mixture","monotone")
OBJECTIVES=("logloss","brier","ranking","focus","probability_rank","shrink")


def features(row):
    d=row["pair"][:,2]
    t=row["tracks"]
    z=t-d
    close=np.tanh(-z.mean(1)/.25)
    occ=(t<=3.5).mean(1)
    soft=expit((3.5-t)/.2).mean((0,1))
    b=np.column_stack((close.mean(0),occ.mean(0),soft))
    q=np.quantile(z,(.1,.25,.5,.75,.9),axis=(0,1)).T
    consensus=np.c_[close.min(0),close.max(0),np.abs(close[0]-close[1]),
                    occ.min(0),occ.max(0),np.abs(occ[0]-occ[1])]
    thresholds=np.column_stack([(t<=r).mean((0,1)) for r in (3.2,3.35,3.65,3.8,4.)])
    kinetics=np.c_[z[:,-1].mean(0),(z[:,-1]-z[:,0]).mean(0),z.std((0,1)),
                  np.diff(t<=3.5,axis=1).mean((0,1))]
    competition=[]
    e=soft+.025
    for end in row["pair"][:,:2].astype(int).T:
        total=np.bincount(end,weights=e)[end]
        count=np.bincount(end)[end]
        competition.extend((e/(.05+total),e-(total-e)/np.maximum(count-1,1)))
    c=np.column_stack(competition)
    bands=np.column_stack([v for s in (slice(0,4),slice(4,8),slice(8,None))
                           for v in (z[:,s].mean((0,1)),(t[:,s]<=3.5).mean((0,1)))])
    h=np.diff(np.column_stack([np.zeros(len(d)),thresholds,np.ones(len(d))]),axis=1)
    context=np.c_[d, b[:,0]*np.exp(-((d-4.2)/1.1)**2),row["static"][:,1:7]]
    return dict(zip(VIEWS,(b,np.c_[b,q],np.c_[b,consensus],np.c_[b,thresholds],np.c_[b,kinetics],
                 np.c_[b,c],np.c_[b,bands],np.c_[b,context],np.c_[b,h],
                 np.c_[b,q,consensus,thresholds,kinetics,c,bands,context])))


def inputs(rows):
    fs=[features(p) for p in rows]
    return {k:np.concatenate([f[k] for f in fs]).astype(np.float32) for k in VIEWS}


class Corrector(nn.Module):
    def __init__(self,width,architecture):
        super().__init__()
        self.kind=architecture
        self.linear=nn.Linear(width,1)
        self.h=nn.Linear(width,16)
        self.deep=nn.Linear(16,1)
        self.expert=nn.Linear(width,2)
        self.gate=nn.Linear(width,1)
        self.temp=nn.Parameter(torch.zeros(()))
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        nn.init.zeros_(self.deep.weight)
        nn.init.zeros_(self.deep.bias)
        nn.init.zeros_(self.expert.weight)
        nn.init.zeros_(self.expert.bias)

    def forward(self,x,base):
        z=self.linear(x).flatten()
        if self.kind=="interaction":
            z=z+self.deep(self.h(x).square()).flatten()
        elif self.kind=="residual":
            z=z+self.deep(F.silu(self.h(x))).flatten()
        elif self.kind=="mixture":
            a,b=self.expert(x).unbind(1)
            g=self.gate(x).flatten().sigmoid()
            z=z+g*a+(1-g)*b
        elif self.kind=="monotone":
            z=F.linear(x[:,:3],F.softplus(self.linear.weight[:,:3])).flatten()+self.linear.bias
            if x.shape[1]>3:
                z=z+F.linear(x[:,3:],self.linear.weight[:,3:]).flatten()
        return (base+.65*z.tanh())/self.temp.clamp(-.25,.25).exp()


def anchor(p):
    return torch.from_numpy(logit(p.clip(1e-6,1-1e-6)).astype(np.float32))


def fit(x,p,y,architecture,objective):
    torch.manual_seed(883)
    mean=torch.from_numpy(x.mean(0))
    scale=torch.from_numpy(np.maximum(x.std(0),.015))
    z=((torch.from_numpy(x)-mean)/scale).clamp(-6,6).cuda()
    a=anchor(p).cuda()
    labels=torch.from_numpy(y.astype(np.float32)).cuda()
    model=Corrector(z.shape[1],architecture).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.025,weight_decay=.015)
    pos=torch.where(labels>.5)[0]
    neg=torch.where(labels<=.5)[0]
    neg=neg[a[neg].argsort()]
    opponents=neg[torch.searchsorted(a[neg],a[pos]).clamp_max(len(neg)-1)]
    for _ in range(24):
        p=model(z,a)
        e=F.binary_cross_entropy_with_logits(p,labels,reduction="none")
        value=e.mean()
        if objective in ("brier","probability_rank"):
            value=value+(p.sigmoid()-labels).square().mean()
        if objective in ("ranking","probability_rank"):
            value=value+.065*F.softplus(p[opponents]-p[pos]).mean()
        if objective=="focus":
            value=(e*(1+.35*(a>-2.))).mean()
        value=value+(.09 if objective=="shrink" else .015)*(p-a).square().mean()
        opt.zero_grad(set_to_none=True)
        value.backward()
        opt.step()
    assert model.linear.weight.grad.is_cuda
    return dict(state=model.cpu().state_dict(),mean=mean,scale=scale,architecture=architecture)


def predict(x,p,s):
    m=Corrector(x.shape[1],s["architecture"]).eval()
    m.load_state_dict(s["state"])
    with torch.inference_mode():
        z=((torch.from_numpy(x)-s["mean"])/s["scale"]).clamp(-6,6)
        return m(z,anchor(p)).sigmoid().numpy()


def main():
    torch.set_num_threads(3)
    DEST.mkdir(parents=True,exist_ok=True)
    rows,_=simulate(DEV)
    p=np.concatenate([r["frozen"] for r in rows])
    y=np.concatenate([r["y"] for r in rows])
    groups=np.concatenate([np.full(len(r["y"]),r["protein"]) for r in rows])
    result=dict(frozen=score(rows,p),trials={})
    for family,x in inputs(rows).items():
        for architecture in ARCH:
            for objective in OBJECTIVES:
                z=np.empty(len(p),np.float32)
                for name in DEV:
                    keep=groups==name
                    s=fit(x[~keep],p[~keep],y[~keep],architecture,objective)
                    z[keep]=predict(x[keep],p[keep],s)
                k=f"{family}/{architecture}/{objective}"
                name=k.replace("/","-")+".pt"
                torch.save(fit(x,p,y,architecture,objective),DEST/name)
                result["trials"][k]=dict(metrics=score(rows,z),checkpoint=name)
        record(DEST/"development.json",result)
        print(family,len(result["trials"]),flush=True)
    trials=result["trials"]
    by_ap=sorted(trials,key=lambda k:(-trials[k]["metrics"]["auprc"],trials[k]["metrics"]["r80"]))
    by_review=sorted(trials,key=lambda k:(trials[k]["metrics"]["r80"],-trials[k]["metrics"]["auprc"]))
    old=json.loads(Path("runs/ga_evidence300/development.json").read_bytes())["trials"]["100/basic/temperature"]["metrics"]
    guard=[k for k in by_ap if all(trials[k]["metrics"][m]<=old[m] for m in ("r80","brier","logloss"))]
    selected=list(dict.fromkeys((by_ap[0],by_review[0],*guard[:1],next(k for k in by_ap if k.startswith("basic/")))))
    record(DEST/"locked.json",dict(selected=selected,develop_t2i0001=old,guard=len(guard)))
    ref=old_model()
    for names,label in ((CONFIRM,"earlier3"),(TEST,"earlier4"),(PROTEINS,"earlier2")):
        test,_=simulate(names)
        p=np.concatenate([r["frozen"] for r in test])
        anchor_pred=reference_predict(reference_inputs(test,100)["basic"],p,ref)
        xs=inputs(test)
        panel=dict(proteins=names,frozen=score(test,p),t2i0001=score(test,anchor_pred),trials={})
        for key in selected:
            s=torch.load(DEST/trials[key]["checkpoint"],map_location="cpu",weights_only=True)
            z=predict(xs[key.split("/")[0]],p,s)
            panel["trials"][key]=score(test,z)
        record(DEST/f"{label}.json",panel)
        print("Confirmed",label,flush=True)


if __name__=="__main__":
    main()
