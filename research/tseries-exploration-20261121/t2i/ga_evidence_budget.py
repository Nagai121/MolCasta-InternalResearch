"""Replay an adaptive MD budget at the level of a full prediction origin."""
import json

import numpy as np
import torch

from tseries.data import TEST
from .explore import record,score
from .ga_evidence300 import DEST, arrays, infer
from .ga_native240 import CONFIRM, DEV, SAMPLES, simulate


def metrics(rows,window):
    vals=[]
    for r in rows:
        h=r["tracks"][:,np.array(SAMPLES)<=window]
        d=r["pair"][:,2]
        p=r["frozen"]
        close=np.tanh((d-h.mean(1))/.25)
        frac=(h<=3.5).mean(1)
        idx=np.argsort(-p)[:max(10,len(p)//8)]
        meangap=np.abs(close[0]-close[1])
        occgap=np.abs(frac[0]-frac[1])
        vals.append((meangap[idx].mean(),occgap[idx].mean(),
                     (meangap[idx]*(4*p[idx]*(1-p[idx]))).mean()))
    return np.asarray(vals)


def base(rows):
    return np.concatenate([r["frozen"] for r in rows])


def cost(timing,w):
    return np.array([r["prep"]+sum(r["contexts"])+
                     np.asarray(r["integrated_seconds"])[:,SAMPLES.index(w)].sum() for r in timing])


def score_policy(rows,timing,forecast,uncertainty,policy):
    short,long,feature,cut=policy
    choose=uncertainty[short][:,feature]>cut
    mask=np.repeat(choose,[len(r["y"]) for r in rows])
    prediction=np.where(mask,forecast[long],forecast[short])
    costs=np.where(choose,cost(timing,long),cost(timing,short))
    return dict(metrics=score(rows,prediction),extension_origins=int(choose.sum()),
                mean_seconds=float(costs.mean()),total_seconds=float(costs.sum()))


def predict(rows,locked,report):
    p=base(rows)
    res={}
    for w,key in locked.items():
        f,recipe=key.split("/")[1:]
        checkpoint=DEST/report["trials"][key]["checkpoint"]
        saved=torch.load(checkpoint,map_location="cpu",weights_only=True)
        res[w]=infer(arrays(rows,int(w))[f],p,saved)
    return res


def main():
    torch.set_num_threads(3)
    report=json.loads((DEST/"development.json").read_bytes())
    if len(report["trials"])!=300:
        raise ValueError("Run all 300 readouts first")
    locked={w:max((k for k in report["trials"] if k.startswith(f"{w}/") and "/rod_control/" not in k),
                  key=lambda k:report["trials"][k]["metrics"]["auprc"]) for w in (10,25,50,100)}
    rows,timing=simulate(DEV)
    # Keep the development predictions out of fold for budget selection as well.
    from .ga_evidence300 import fit
    y=np.concatenate([r["y"] for r in rows])
    names=np.concatenate([np.full(len(r["y"]),r["protein"]) for r in rows])
    p=base(rows)
    forecast={}
    for w,key in locked.items():
        f,recipe=key.split("/")[1:]
        x=arrays(rows,w)[f]
        q=np.zeros(len(p),float)
        for name in DEV:
            keep=names==name
            state=fit(x[~keep],p[~keep],y[~keep],recipe)
            q[keep]=infer(x[keep],p[keep],state)
        forecast[w]=q
    u={w:metrics(rows,w) for w in (10,25)}
    runs=[]
    for short in (10,25):
       for long in (50,100):
        for feature in range(3):
            for quantile in (.2,.4,.6,.8):
                threshold=float(np.quantile(u[short][:,feature],quantile))
                policy=(short,long,feature,threshold)
                runs.append(dict(policy=policy,quantile=quantile,**score_policy(rows,timing,forecast,u,policy)))
    budget=float(cost(timing,100).mean()*.6)
    allowed=[r for r in runs if r["mean_seconds"]<=budget]
    selected=min(allowed,key=lambda r:(r["metrics"]["r80"],-r["metrics"]["auprc"],r["mean_seconds"]))
    result=dict(locked=locked,runs=runs,selected=selected,budget=budget,confirmation={})
    for proteins,label in ((CONFIRM,"new_native"),(TEST,"previous")):
        rows,timing=simulate(proteins)
        forecast=predict(rows,locked,report)
        u={w:metrics(rows,w) for w in (10,25)}
        result["confirmation"][label]=dict(
            baseline=score(rows,base(rows)),
            policy=score_policy(rows,timing,forecast,u,selected["policy"]),
            uniform={str(w):dict(metrics=score(rows,p),mean_seconds=float(cost(timing,w).mean()))
                     for w,p in forecast.items()})
    record(DEST/"budget.json",result)
    print("Adaptive simulations replayed",len(runs),flush=True)


if __name__=="__main__":
    main()
