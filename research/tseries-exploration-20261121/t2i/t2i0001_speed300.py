"""T2I0001 speed/quality search on paired native-MD prefixes."""
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import expit, logit
import torch
from torch import nn
from torch.nn import functional as F

from tseries.data import TEST
from .explore import record, score
from .ga_evidence300 import DEST as EVIDENCE, arrays as current_arrays, infer as current_infer
from .ga_native240 import CONFIRM, DEV, SAMPLES, WINDOWS, simulate
from .ga_evidence_budget import cost

DEST=Path("runs/t2i0001_speed300")
VIEWS=("robust","crossing","drift","context","competitive")
RECIPES=("logloss","brier","rank","gate","temperature","centered")


def view(row,w,n):
    d=row["pair"][:,2]
    a,b=row["pair"][:,:2].astype(int).T
    t= row["tracks"][:n,np.array(SAMPLES)<=w]
    r=t-d
    closing=np.tanh(-r.mean((0,1))/.25)
    soft=expit((3.5-t)/.20)
    occ=(t<=3.5).mean((0,1))
    evidence=soft.mean((0,1))
    basic=np.column_stack((closing,occ,evidence))
    robust=np.c_[basic,np.median(r,axis=(0,1)),np.quantile(r,.25,axis=(0,1)),
                 r.mean(1).std(0)]
    crossing=np.c_[basic,(t<=3.5).any(1).mean(0),
                   (t<=3.5).mean(1).min(0),soft.min(1).mean(0),
                   (t<=3.8).mean((0,1))]
    drift=np.c_[basic,r[:,-1].mean(0),r.min((0,1)),r.std((0,1)),
                (r[:,-1]-r[:,0]).mean(0)]
    context=np.c_[robust,d,np.exp(-((d-3.8)/.8)**2),
                  closing*np.exp(-((d-4.2)/1.2)**2)]
    values=[]
    for g in (a,b):
        sums=np.bincount(g,weights=evidence)[g]
        count=np.bincount(g)[g]
        values.extend((evidence/(.05+sums),evidence-(sums-evidence)/np.maximum(1,count-1)))
    return dict(zip(VIEWS,(robust,crossing,drift,context,np.c_[crossing,*values])))


def matrix(rows,w,n):
    f=[view(r,w,n) for r in rows]
    return {k:np.concatenate([v[k] for v in f]).astype(np.float32) for k in VIEWS}


class Readout(nn.Module):
    def __init__(self,width,recipe):
        super().__init__()
        self.recipe=recipe
        self.linear=nn.Linear(width,1)
        self.gate=nn.Linear(width,1)
        self.t=nn.Parameter(torch.zeros(()))
        for layer in (self.linear,self.gate):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self,x,prior):
        change=.45*self.linear(x).flatten().tanh()
        if self.recipe=="gate":
            change=change*(.20+.80*self.gate(x).flatten().sigmoid())
        if self.recipe=="centered":
            change=change*(1-(prior+2.).abs().div(5.).clamp(0,1))
        if self.recipe=="temperature":
            return (prior+change)/self.t.clamp(-.2,.2).exp()
        return prior+change


def base(rows):
    return np.concatenate([r["frozen"] for r in rows])


def logits(p):
    return torch.from_numpy(logit(p.clip(1e-6,1-1e-6)).astype(np.float32))


def fit(x,p,y,recipe):
    center=torch.from_numpy(x.mean(0))
    scale=torch.from_numpy(np.maximum(x.std(0),.015))
    z=((torch.from_numpy(x)-center)/scale).clamp(-6,6).cuda()
    a=logits(p).cuda()
    y=torch.from_numpy(y.astype(np.float32)).cuda()
    m=Readout(z.shape[1],recipe).cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.045,weight_decay=.005)
    if recipe=="rank":
        pos=torch.where(y>.5)[0]
        neg=torch.where(y<=.5)[0]
        neg=neg[a[neg].argsort()]
        opp=neg[torch.searchsorted(a[neg],a[pos]).clamp_max(len(neg)-1)]
    for _ in range(32):
        pred=m(z,a)
        loss=F.binary_cross_entropy_with_logits(pred,y)+.025*(pred-a).square().mean()
        if recipe=="brier":
            loss=loss+(pred.sigmoid()-y).square().mean()
        elif recipe=="rank":
            loss=loss+.055*F.softplus(pred[opp]-pred[pos]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    assert m.linear.weight.grad.is_cuda
    return dict(state=m.cpu().state_dict(),center=center,scale=scale,recipe=recipe)


def predict(x,p,s):
    z=((torch.from_numpy(x)-s["center"])/s["scale"]).clamp(-6,6)
    m=Readout(z.shape[1],s["recipe"]).eval()
    m.load_state_dict(s["state"])
    with torch.inference_mode():
        return m(z,logits(p)).sigmoid().numpy()


def native_cost(timing,w,n):
    i=SAMPLES.index(w)
    return float(np.mean([r["prep"]+sum(r["contexts"][:n])+
                   np.asarray(r["integrated_seconds"])[:n,i].sum() for r in timing]))


def old_model():
    manifest=json.loads((EVIDENCE/"T2I0001.json").read_bytes())
    return torch.load(EVIDENCE/manifest["checkpoint"],map_location="cpu",weights_only=True)


def main():
    torch.set_num_threads(3)
    DEST.mkdir(parents=True,exist_ok=True)
    tr,timing=simulate(DEV)
    p=base(tr)
    y=np.concatenate([r["y"] for r in tr])
    group=np.concatenate([np.full(len(r["y"]),r["protein"]) for r in tr])
    report=dict(proteins=DEV,frozen=score(tr,p),trials={})
    for w in WINDOWS:
        for n in (1,2):
            for family,x in matrix(tr,w,n).items():
                for recipe in RECIPES:
                    t=time.perf_counter()
                    oof=np.empty(len(y),np.float32)
                    for name in DEV:
                        keep=group==name
                        state=fit(x[~keep],p[~keep],y[~keep],recipe)
                        oof[keep]=predict(x[keep],p[keep],state)
                    state=fit(x,p,y,recipe)
                    k=f"{w}/{n}/{family}/{recipe}"
                    path=f"{w}-{n}-{family}-{recipe}.pt"
                    torch.save(state,DEST/path)
                    report["trials"][k]=dict(metrics=score(tr,oof),seconds=native_cost(timing,w,n),
                                             fit_cv_seconds=time.perf_counter()-t,checkpoint=path)
        record(DEST/"development.json",report)
        print(w,len(report["trials"]),flush=True)
    r=report["trials"]
    original=json.loads((EVIDENCE/"development.json").read_bytes())["trials"]["100/basic/temperature"]["metrics"]
    ordering=sorted(r,key=lambda k:(-r[k]["metrics"]["auprc"],r[k]["metrics"]["r80"]))
    def rank_fast(key):
        m=r[key]["metrics"]
        return (m["r80"],-m["auprc"],r[key]["seconds"])
    eligible=[k for k in ordering if r[k]["seconds"]<=.60*native_cost(timing,100,2)]
    guard=[k for k in eligible if all(r[k]["metrics"][f]<=original[f] for f in ("brier","logloss"))]
    locked=list(dict.fromkeys((ordering[0],max(eligible,key=lambda k:r[k]["metrics"]["auprc"]),
          min(eligible,key=rank_fast),*(sorted(guard,key=rank_fast)[:1]),
          next(k for k in ordering if k.startswith("50/1/")),
          next(k for k in ordering if k.startswith("25/1/")))))
    record(DEST/"locked.json",dict(keys=locked,guarded=len(guard),baseline_development=original))
    old=old_model()
    for names,label in ((CONFIRM,"new_native"),(TEST,"previous")):
        rows,timing=simulate(names)
        p=base(rows)
        start=time.perf_counter()
        ref=current_infer(current_arrays(rows,100)["basic"],p,old)
        ref_cpu=time.perf_counter()-start
        result=dict(proteins=names,origins=len(rows),frozen=score(rows,p),
                    t2i0001=dict(metrics=score(rows,ref),md_seconds=native_cost(timing,100,2),
                                 cpu_seconds=ref_cpu),candidates={})
        for k in locked:
            w,n,f,_=k.split("/")
            w,n=int(w),int(n)
            s=torch.load(DEST/r[k]["checkpoint"],map_location="cpu",weights_only=True)
            start=time.perf_counter()
            x=matrix(rows,w,n)[f]
            corrected=predict(x,p,s)
            elapsed=time.perf_counter()-start
            result["candidates"][k]=dict(metrics=score(rows,corrected),
                                         md_seconds=native_cost(timing,w,n),cpu_seconds=elapsed)
        record(DEST/f"{label}.json",result)
    print("Paid speed/accuracy comparison complete",locked,flush=True)


if __name__=="__main__":
    main()
