"""Train an optional observed-history correction and replay it on frozen FLuc."""
import json
from pathlib import Path
import sys

import MDAnalysis as mda
import numpy as np
from scipy.special import expit,logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from eval_fluc import ROOT, NS, find_topology, static_input, metric, unpack
from train_t3i0001 import E05, frame, mic_dist, roster
from train_target_backbone_blend import inputs
from train_target_boosted import OUT
from train_target_static_gating import CatHybrid

HORIZONS = (1,5,10,30,50,90)


def design(score, distance, series, horizon, dynamic):
    time = np.full(len(score), np.log(min(horizon,90))/np.log(90))
    columns = [logit(score.clip(1e-6,1-1e-6)), distance, time]
    if dynamic:
        offset = series.mean(1)-distance
        columns += [offset, series.std(1), (series<=3.5).mean(1), series.min(1)-distance,
                    series[:,-1]-series[:,0], offset*time]
    return np.column_stack(columns)


def atlas(names, model):
    x, _, groups = inputs(names,include_network=True)
    base = expit(model.inplace_predict(x,predict_type="margin"))
    histories, targets = [], []
    for protein in names:
        path=protein+".npz"
        with (np.load(E05/"cache_real"/path) as r,np.load(E05/"cache_gbn2"/path) as g,
              np.load(E05/"cache_mdgen"/path) as m):
            valid=g["hb_form_valid"].astype(bool)&m["hb_form_valid"].astype(bool)
            histories.append(r["hb_form_series"][valid])
            targets.append(r["hb_form_y"][valid])
    hist,y=np.concatenate(histories),np.concatenate(targets)
    np.testing.assert_allclose(hist[:,-1],x[:,0],atol=1e-5)
    return base,x[:,0],hist,y,groups


def train_input(data,dynamic):
    s,d,h,y,_=data
    x=np.concatenate([design(s,d,h,t,dynamic) for t in HORIZONS])
    return x,y.T.ravel()


def predict(x, record):
    z=(x-np.asarray(record["mean"]))/np.asarray(record["scale"])
    return expit(z@record["coef"]+record["intercept"])


def train_and_score(model):
    panel=json.loads((OUT/"physical_results.json").read_text())["split"]
    own=roster()
    used={p.split("_")[0] for p in (*own["train"],*own["val"],*own["test"])}
    train_ids=[p for p in panel["train"] if p.split("_")[0] not in used]
    valid_ids=[p for p in panel["validation"] if p.split("_")[0] not in used]
    test_ids=own["test"]
    train,val,test=(atlas(ids,model) for ids in (train_ids,valid_ids,test_ids))
    outputs={}
    for dynamic in (False,True):
        x,y=train_input(train,dynamic)
        v,vy=train_input(val,dynamic)
        h,hy=train_input(test,dynamic)
        scaler=StandardScaler().fit(x)
        trials=[]
        for strength in (0.01,0.1,1.0):
            lr=LogisticRegression(C=strength,max_iter=500).fit(scaler.transform(x),y)
            weights={"mean":scaler.mean_.tolist(),"scale":scaler.scale_.tolist(),
                     "coef":lr.coef_[0].tolist(),"intercept":float(lr.intercept_[0]),"C":strength}
            trials.append((metric(vy,predict(v,weights))["log_loss"],weights))
        _,selected=min(trials,key=lambda p:p[0])
        outputs["history" if dynamic else "static"]={
            "model":selected,"validation":metric(vy,predict(v,selected)),
            "test":metric(hy,predict(h,selected)),
            "test_by_horizon":{t:metric(test[3][:,i],predict(design(*test[:3],t,dynamic),selected))
                              for i,t in enumerate(HORIZONS)}}
    return {"train":train_ids,"validation":valid_ids,"test":test_ids,"arms":outputs}


def external(model,record):
    pdbs,tracks=unpack(ROOT/"FLuc_d4-110.zip",ROOT/"fluc_input")
    pools={ns:[] for ns in NS}
    for track in tracks:
        pdb=find_topology(pdbs,track)
        stream=mda.Universe(str(pdb),str(track))
        times=np.array([ts.time for ts in stream.trajectory])
        if np.any(np.diff(times)<=0):
            continue
        np.testing.assert_allclose(times[:11]-times[0],np.arange(11)*100,atol=20)
        x,pairs,stamp=static_input(track.stem,pdb,track,stream,10)
        base=expit(model.inplace_predict(x,predict_type="margin"))
        a,b=pairs.T
        h=[]
        for index in range(11):
            _,pos,box=frame(stream,index)
            h.append(mic_dist(pos[a],pos[b],box))
        h=np.column_stack(h)
        for ns in NS:
            target=stamp+ns*1000
            index=int(np.argmin(np.abs(times-target)))
            if abs(times[index]-target)>20:
                continue
            _,pos,box=frame(stream,index)
            labels=mic_dist(pos[a],pos[b],box)<=3.5
            p0=predict(design(base,x[:,0],h,ns,False),record["arms"]["static"]["model"])
            p1=predict(design(base,x[:,0],h,ns,True),record["arms"]["history"]["model"])
            pools[ns].append((labels,base,p0,p1))
    output={}
    for ns,rows in pools.items():
        y,raw,static,history=(np.concatenate(p) for p in zip(*rows,strict=True))
        output[ns]={name:metric(y,score) for name,score in (("T3",raw),("static_calibrated",static),("history",history))}
    return output


def main():
    directory=OUT/"static_catboost_augmented"
    recipe=json.loads((directory/"results.json").read_text())
    tree=xgb.Booster()
    tree.load_model(OUT/recipe["reference_model"])
    tree.set_param({"device":"cpu"})
    model=CatHybrid(tree,directory)
    record=train_and_score(model)
    record["external_fluc"]=external(model,record)
    (ROOT/"history_correction_results.json").write_text(json.dumps(record,indent=2)+"\n")
    print({k:v["test"] for k,v in record["arms"].items()},flush=True)
    print(record["external_fluc"],flush=True)


if __name__=="__main__":
    main()
