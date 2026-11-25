"""Train 50 direct probability predictors on a common ROD formation cohort."""
from itertools import product
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import average_precision_score,brier_score_loss,log_loss,roc_auc_score
import torch
from torch import nn

from tseries.data import cell,registry,shard,topology,trajectory
from tseries.hb_single_structure import ROOT
from tseries.rod import expand
from .ga_competitive_capacity import competition
from .ga_multiwindow import targets
from .ga373 import assemble
from .ga_sequential50 import features,pool

R=Path("runs")
OUT=R/"rod-scratch50-10protein"


def candidates(x,names,origins):
    pair=np.empty((len(x),8),np.float32)
    labels=np.empty(len(x),bool)
    for name in np.unique(names):
        with np.load(shard(ROOT,name,1,100,8.)) as data:
            keep=data["pair"][:,2]<=6.
            pairs,y,t=(data[k][keep] for k in ("pair","y","origin"))
        for origin in np.unique(origins[names==name]):
            mask=(names==name)&(origins==origin)
            selected=t==origin
            np.testing.assert_array_equal(x[mask,0],pairs[selected,2])
            pair[mask],labels[mask]=pairs[selected],y[selected]
    return pair,labels


def views(x,d,g,o,n,pair):
    a=pairs_without_ids(pair)
    static_comp=competition(x,np.zeros_like(d),o,n,oriented=True)[:,-32:]
    dynamic_comp=competition(x,d,o,n,oriented=True)[:,-32:]
    r=x[:,0].clip(.5)
    q=np.where(pair[:,6:8]==8,-.30,-.10)
    # Coarse inverse-distance and repulsion/dispersion terms, with fixed units.
    physical=np.c_[q.prod(1)/r,(3.2/r)**6,(3.2/r)**12,
                   x[:,-34:-26],static_comp]
    return {"compact":a, "static":np.c_[a,x], "physical":np.c_[a,x,physical],
            "generated":features(x,d,g,"level"),
            "combined":np.c_[features(x,d,g,"level"),physical,dynamic_comp]}


def pairs_without_ids(pair):
    return pair[:,[2,6,7]]


class Predictor(nn.Module):
    def __init__(self,width,kind,n_targets):
        super().__init__()
        self.first=nn.Sequential(nn.Linear(width,96),nn.LayerNorm(96),nn.SiLU())
        self.second=nn.Sequential(nn.Linear(96,96),nn.LayerNorm(96),nn.SiLU())
        self.kind=kind
        self.head=nn.Linear(96,1+n_targets)

    def forward(self,x):
        h=self.first(x)
        z=self.second(h)
        return self.head(z+h if self.kind=="residual" else z)


def scores(y,p):
    p=p.clip(1e-7,1-1e-7)
    return {"auc":float(roc_auc_score(y,p)),"auprc":float(average_precision_score(y,p)),
            "brier":float(brier_score_loss(y,p)),"log_loss":float(log_loss(y,p)),
            "pairs":len(y),"positives":int(y.sum())}


def verify_rod(names,origins,pair,y):
    totals={}
    for name in np.unique(names):
        reg=registry(ROOT,name)
        tid=trajectory(name,1)
        _,_,context,types=topology(reg.atoms(tid).to_pydict())
        for o in np.unique(origins[names==name]):
            blocks=next(reg.blocks(tid,start=int(o),stop=int(o)+11,chunk_frames=11))
            assert abs(float(blocks.time[-1]-blocks.time[0])-1000)<.01
            p,_,_,label,counts=expand(blocks.positions[0],cell(blocks.box[0]),context,types,6.,
                                     future=blocks.positions[-1],future_box=cell(blocks.box[-1]))
            keep=(names==name)&(origins==o)
            np.testing.assert_array_equal(p,pair[keep])
            np.testing.assert_array_equal(label,y[keep])
            for k,v in counts.items():
                totals[k]=totals.get(k,0)+v
    return totals


def load_test():
    for tag in ("ga841-fresh-panel","ga1145-prospective"):
        root=R/tag
        roster=[e["id"] for e in json.loads((root/"reserved.json").read_bytes())["proteins"]]
        x,d,g,_,o,n=assemble(roster,(49,),root/"blind/amber",root/"blind/charmm")
        yield tag,(x,d,g,o,n)


def main():
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(3)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    (x,d,g,history,o,n),(v,e,h,_,vo,vn,_,_)=pool()
    assert not set(n)&set(vn)
    memory=targets(x,history,o,n)
    ranked=sorted(set(n),key=lambda name: hashlib.sha256(f"rod-scratch50/{name}".encode()).digest())
    held=np.isin(n,ranked[:10-len(set(vn))])
    v,e,h,vo,vn=(np.concatenate((a,b[held])) for a,b in zip((v,e,h,vo,vn),(x,d,g,o,n)))
    x,d,g,o,n,memory=(a[~held] for a in (x,d,g,o,n,memory))
    assert len(set(vn))==10 and not set(n)&set(vn)
    p,y=candidates(x,n,o)
    vp,vy=candidates(v,vn,vo)
    train,dev=views(x,d,g,o,n,p),views(v,e,h,vo,vn,vp)
    modes={"bce":(),"calibrated":(),"mean":(0,),"moments":(0,5,6),
           "multiwindow":tuple(range(memory.shape[1]))}
    normal={}
    labels=torch.tensor(y,dtype=torch.float32,device="cuda")
    hm,hs=memory.mean(0),memory.std(0).clip(.001)
    teacher=torch.tensor((memory-hm)/hs,dtype=torch.float32,device="cuda")
    results=[]
    menu=list(product(train,modes,("dense","residual")))
    for i,(view,mode,kind) in enumerate(menu,1):
        if view not in normal:
            a,b=train[view],dev[view]
            c,s=a.mean(0),a.std(0).clip(.001)
            normal[view]=(torch.tensor(((a-c)/s).clip(-10,10),dtype=torch.float32,device="cuda"),
                          torch.tensor(((b-c)/s).clip(-10,10),dtype=torch.float32),c,s)
        a,b,center,scale=normal[view]
        cols=modes[mode]
        torch.manual_seed(500)
        net=Predictor(a.shape[1],kind,len(cols)).cuda()
        optimizer=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.012)
        start=perf_counter()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(12):
            for k in torch.randperm(len(a),device="cuda").split(2048):
                out=net(a[k])
                loss=nn.functional.binary_cross_entropy_with_logits(out[:,0],labels[k])
                if mode=="calibrated":
                    loss=loss+(out[:,0].sigmoid()-labels[k]).square().mean()
                if cols:
                    loss=loss+.3*nn.functional.smooth_l1_loss(out[:,1:],teacher[k][:,cols])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        torch.cuda.synchronize()
        fit=perf_counter()-start
        peak=torch.cuda.max_memory_allocated()
        net.cpu().eval()
        start=perf_counter()
        with torch.inference_mode():
            probability=net(b)[:,0].sigmoid().numpy()
        elapsed=perf_counter()-start
        tag=f"S{i:02}"
        torch.save(dict(state=net.state_dict(),center=center,scale=scale,mode=mode,view=view,
                        architecture=kind,n_targets=len(cols)),OUT/f"{tag}.pt")
        results.append(dict(id=tag,view=view,objective=mode,architecture=kind,scores=scores(vy,probability),
                            fit_seconds=fit,cpu_seconds=elapsed,cuda_peak_bytes=peak))
        with (OUT/"trials.jsonl").open("a",encoding="utf-8") as file:
            file.write(json.dumps(results[-1],allow_nan=False)+"\n")
        print(tag,view,mode,kind,results[-1]["scores"]["auprc"],flush=True)
    best=max(results,key=lambda r:(r["scores"]["auprc"],-r["scores"]["log_loss"]))
    static=max((r for r in results if r["view"] in ("compact","static","physical")),
               key=lambda r:(r["scores"]["auprc"],-r["scores"]["log_loss"]))
    chosen={"best":best,"best_static":static,"validation_names":sorted(set(vn)),"training_names":sorted(set(n)),
            "training_pairs":len(y),"training_positives":int(y.sum()),"horizon_ps":1000,"epochs":12}
    (OUT/"selection.json").write_text(json.dumps(chosen,indent=2),encoding="utf-8")
    evaluate(chosen, (vn,vo,vp,vy))


def evaluate(chosen, validation):
    """Evaluate the locked models on the two comparison panels."""
    checks={}
    for tag,(x,d,g,o,n) in load_test():
        assert not set(n)&(set(chosen["training_names"])|set(chosen["validation_names"]))
        pairs,y=candidates(x,n,o)
        report={"rod":verify_rod(n,o,pairs,y)}
        all_views=views(x,d,g,o,n,pairs)
        for row in (chosen["best"],chosen["best_static"]):
            state=torch.load(OUT/f"{row['id']}.pt",map_location="cpu",weights_only=False)
            a=all_views[state["view"]]
            net=Predictor(a.shape[1],state["architecture"],state["n_targets"]).eval()
            net.load_state_dict(state["state"])
            a=torch.tensor(((a-state["center"])/state["scale"]).clip(-10,10),dtype=torch.float32)
            with torch.inference_mode():
                p=net(a)[:,0].sigmoid().numpy()
            report[row["id"]]=scores(y,p)
            np.savez_compressed(OUT/f"{tag}-{row['id']}.npz",prediction=p,label=y,protein=n,origin=o,pair=pairs)
        checks[tag]=report
        print(tag,report,flush=True)
    chosen["validation_rod"]=verify_rod(*validation)
    chosen["comparison"]=checks
    (OUT/"summary.json").write_text(json.dumps(chosen,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
