"""Fit bounded logit corrections to frozen T1I2007 row scores."""
from itertools import product
import json
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import rod_scratch50 as pilot
from .rod_scratch240 import OUT, designs, prepared, tensor


def anchor(prob):
    p=np.asarray(prob).clip(1e-6,1-1e-6)
    return np.log(p/(1-p))


def representations(inputs, p):
    offset=anchor(p)
    static=inputs["static"]
    width=static.shape[1]
    return {
        "anchor_only":offset[:,None],
        "static":np.c_[offset,static],
        "level":np.c_[offset,inputs["level"][:,width:]],
        "full":np.c_[offset,inputs["full"][:,width:]],
        "graph":np.c_[offset,inputs["response_only"][:,3:]],
    }


def layer(width, depth):
    blocks=[nn.Linear(width,32),nn.SiLU()]
    if depth==2:
        blocks.extend([nn.Linear(32,32),nn.SiLU()])
    head=nn.Linear(32,1)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    return nn.Sequential(*blocks,head)


def main():
    torch.set_num_threads(3)
    lock,train,dev,_,y,vy=prepared()
    with np.load(OUT/"frozen-aligned.npz") as ref:
        (_,_,_,_,_,n),_=pilot.pool()
        mask=np.isin(n,lock["validation_names"])
        tp=ref["pool"][~mask]
        vp=np.r_[ref["original-validation"],ref["pool"][mask]]
        test={k:ref[k] for k in ref.files if k not in ("pool","original-validation")}
    train,dev=representations(train,tp),representations(dev,vp)
    off,v_off=tensor(anchor(tp),"cuda"),tensor(anchor(vp))
    y_=tensor(y,"cuda")
    history=[]
    ledger=OUT/"anchored-trials.jsonl"
    if ledger.exists():
        history=[json.loads(line) for line in ledger.read_text().splitlines()]
    for index,(view,bound,depth,metric) in enumerate(product(train,(.35,.75,1.5),(1,2),("bce","brier")),1):
        spec=[view,bound,depth,metric]
        if index<=len(history):
            assert spec==history[index-1]["spec"]
            continue
        a=train[view]
        center,scale=a.mean(0),a.std(0).clip(.001)
        a=tensor(((a-center)/scale).clip(-10,10),"cuda")
        b=tensor(((dev[view]-center)/scale).clip(-10,10))
        torch.manual_seed(500)
        net=layer(a.shape[1],depth).cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.012)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=perf_counter()
        for _ in range(8):
            for k in torch.randperm(len(a),device="cuda").split(4096):
                delta=bound*net(a[k]).flatten().tanh()
                pred=off[k]+delta
                loss=F.binary_cross_entropy_with_logits(pred,y_[k])+.01*delta.square().mean()
                if metric=="brier":
                    loss=loss+(pred.sigmoid()-y_[k]).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        torch.cuda.synchronize()
        elapsed=perf_counter()-start
        peak=torch.cuda.max_memory_allocated()
        net.cpu().eval()
        start=perf_counter()
        with torch.inference_mode():
            pred=(v_off+bound*net(b).flatten().tanh()).sigmoid().numpy()
        cpu=perf_counter()-start
        tag=f"A{index:03}"
        row=dict(id=tag,spec=spec,scores=pilot.scores(vy,pred),fit_seconds=elapsed,
                 cpu_seconds=cpu,cuda_peak_bytes=peak)
        torch.save(dict(state=net.state_dict(),center=center,scale=scale),OUT/f"{tag}.pt")
        with ledger.open("a",encoding="utf-8") as f:
            f.write(json.dumps(row,allow_nan=False)+"\n")
        history.append(row)
        if index%10==0:
            print(index,row,flush=True)
    generated=[r for r in history if r["spec"][0] in ("level","full","graph")]
    controls=[r for r in history if r not in generated]
    best=max(generated,key=lambda r:r["scores"]["auprc"])
    best_loss=min(generated,key=lambda r:r["scores"]["log_loss"])
    control=max(controls,key=lambda r:r["scores"]["auprc"])
    chosen=dict(best=best,best_loss=best_loss,control=control,base_validation=pilot.scores(vy,vp))
    (OUT/"anchored-selection.json").write_text(json.dumps(chosen,indent=2),encoding="utf-8")
    results={}
    for tag,(x,d,g,o,n) in pilot.load_test():
        pairs,y=pilot.candidates(x,n,o)
        p=test[tag]
        offset=tensor(anchor(p))
        reps=representations(designs(x,d,g,o,n,pairs),p)
        result={"T1I2007":pilot.scores(y,p)}
        reference=json.loads((pilot.OUT/"frozen-t1i2007.json").read_bytes())[tag]
        for key in reference:
            np.testing.assert_allclose(result["T1I2007"][key],reference[key],rtol=1e-8)
        for row in {r["id"]:r for r in (best,best_loss,control)}.values():
            view,bound,depth,_=row["spec"]
            state=torch.load(OUT/f"{row['id']}.pt",map_location="cpu",weights_only=False)
            b=reps[view]
            net=layer(b.shape[1],depth).eval()
            net.load_state_dict(state["state"])
            a=tensor(((b-state["center"])/state["scale"]).clip(-10,10))
            with torch.inference_mode():
                pred=(offset+bound*net(a).flatten().tanh()).sigmoid().numpy()
            result[row["id"]]=pilot.scores(y,pred)
            np.savez_compressed(OUT/f"{tag}-{row['id']}.npz",prediction=pred,label=y,protein=n,origin=o,pair=pairs)
        results[tag]=result
        print(tag,result,flush=True)
    (OUT/"anchored-summary.json").write_text(json.dumps(dict(selection=chosen,comparison=results),indent=2))


if __name__=="__main__":
    main()
