"""Focus static classification on difficult training pairs near the review boundary."""
import hashlib
import json
import time

import numpy as np
import torch
import xgboost as xgb

from .data import TRAIN, VALIDATION
from .hb_single_structure import OUT, key, load, validation_report
from .hb_rank import rank_predict
from .search_events import EXTRA_TRAINING, dump, fit, view


def assign_weights(parts, strategy):
    positive_scores = np.concatenate([part["old"][part["y"]] for part in parts])
    lower, upper = np.quantile(positive_scores,[.14,.70])
    for part in parts:
        p = part["old"]
        truth = part["y"]
        score = part["base"][:,0]
        hard_positive = truth & (p>=lower) & (p<=upper)
        hard_negative = ~truth & (p>=lower) & (p<=upper)
        near_negative = ~truth & (score<4.0) & (p>=lower)
        weights = np.ones(len(p),dtype=np.float32)
        if strategy=="ranking":
            weights[hard_positive] = 2
            weights[hard_negative] = 2.0
        elif strategy=="near":
            weights[near_negative] = 1.8
            weights[truth & (score>4)] = 2.0
        else:
            weights[hard_positive] = 2.2
            weights[near_negative] = 1.5
        part["training_weight"]=weights


def calibrate(name,folder,record,parts,cfg,prior_active):
    start=time.perf_counter()
    model=xgb.Booster()
    model.load_model(folder/record["checkpoint"])
    model.set_param({"device":"cpu","nthread":4})
    rows=[]
    for part in parts:
        raw=model.inplace_predict(view(part,cfg),predict_type="margin")
        prior=np.clip(part["old"],1e-6,1-1e-6)
        rows.append(np.column_stack((raw,np.log(prior/(1-prior)))))
    x=torch.as_tensor(np.concatenate(rows),device="cuda",dtype=torch.float32)
    y=torch.as_tensor(np.concatenate([p["y"] for p in parts]),device="cuda",dtype=torch.float32)
    weight=torch.nn.Parameter(torch.ones(2,device="cuda"))
    bias=torch.nn.Parameter(torch.zeros((),device="cuda"))
    active=torch.tensor([1.,float(prior_active)],device="cuda")
    optimizer=torch.optim.Adam((weight,bias),lr=.02)
    for _ in range(250):
        optimizer.zero_grad()
        loss=torch.nn.functional.binary_cross_entropy_with_logits(x@(weight*active)+bias,y)
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()
    path=folder/f"{name}_calibration.json"
    dump(path,dict(weights=(weight*active).detach().cpu().tolist(),bias=float(bias.detach().cpu()),
                   protein="2w0g_A"))
    record.update(calibration=path.name,calibration_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  calibration_seconds=time.perf_counter()-start)


def main():
    import argparse
    from .hb_directional import add_directional
    from .hb_single_structure import ADDITIONAL_TRAINING

    parser=argparse.ArgumentParser()
    parser.add_argument("--volume",action="store_true")
    args=parser.parse_args()
    folder=OUT/("focus_volume" if args.volume else "focus")
    folder.mkdir(exist_ok=True)
    basic=load(TRAIN,25,True,True)
    middle=load(tuple(p for p in EXTRA_TRAINING if p!="2w0g_A"),50,True,True)
    train=basic+middle
    calibration=load(("2w0g_A",),50,geometry=True)
    valid=load(VALIDATION,100,geometry=True)
    options=(("ranking","environment",118,5,True),("ranking","local",166,4,False),
             ("near","local",118,5,True),("near","competition",142,6,False),
             ("mixed","environment",118,6,True),("mixed","local",166,5,True))
    if args.volume:
        panels=(OUT/"diverse_training_panel.json",OUT/"volume_training_panel.json")
        extra=tuple(p for panel in panels for p in json.loads(panel.read_text(encoding="utf-8"))["proteins"])
        middle+=load(ADDITIONAL_TRAINING,50,True,True)
        late=load(extra,100,True,True)
        for parts,stride in ((basic,25),(middle+calibration,50),(late,100),(valid,100)):
            for part in parts:
                add_directional(part,stride)
        train=basic+middle+late
        options=(("ranking","directional",118,6,True),("near","directional",118,6,True),
                 ("mixed","directional",118,6,True),("mixed","environment",118,6,True))
    ledger={}
    for i,(strategy,rep,width,depth,prior) in enumerate(options,1211 if args.volume else 761):
        name=f"T1I{i}"
        cfg=("xgb",width,"hb-origin-"+rep,False,depth,1.0)
        assign_weights(train,strategy)
        fitted=fit(name,folder,train,cfg)
        calibrate(name,folder,fitted,calibration,cfg,prior)
        fitted["training_weight_strategy"]=strategy
        row=dict(config=("xgb-rank",*cfg[1:]),fit=fitted)
        row["validation"]=validation_report(valid,rank_predict(valid,folder,row))
        ledger[name]=row
        dump(folder/"validation.json",ledger)
        print(name,row["validation"]["candidate"]["auprc"],key(row),flush=True)
    best=max(ledger,key=lambda n:key(ledger[n]))
    dump(folder/"selection.json",dict(name=best,**ledger[best]))


if __name__=="__main__":
    main()
