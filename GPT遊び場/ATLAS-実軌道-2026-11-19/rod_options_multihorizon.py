"""ROD-inspired option relation model: multiple time horizons (0.1--90ns).

Experimental extension of rod_options_relational.py, NOT a change to the
production MolCasta/ROD specification. Uses existing ATLAS A, 92 current-frame
features, exactly the same donor/acceptor chemistry and graph construction.

Each horizon is trained independently; temporal conditioning in a *single*
model is NOT claimed by this experiment. No future coordinate is an input.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from catboost import CatBoostClassifier

import atlas_minitopol_models as exp
import sweep_093_round2_rich as rich
import rod_options_relational as rod

LAGS=(1,2,5,10,20,50,100,200,500,900)
TRAIN=rod.TRAIN
TEST=rod.TEST
SEED=rod.RNG_SEED


def records_replicate(protein, replica, requested_lags):
    tid=f"atlas-{protein}-analysis-R{replica}"
    X, y_1ns, _=rich.rich_build(tid)
    blocks=list(exp.REG.blocks(tid,chunk_frames=128))
    pos=np.concatenate([b.positions for b in blocks],axis=0)
    box=np.concatenate([b.box for b in blocks],axis=0)
    _, donors,acceptors=exp.atom_layout(tid)
    d_at,d_res,_,_=np.asarray(donors,dtype=np.int64).T
    a_at,a_res,_,_=np.asarray(acceptors,dtype=np.int64).T
    cross=d_res[:,None] != a_res[None,:]
    rows=[]
    start=0
    # Gate audit samples one in five origins (stride 25 frames).
    audit={lag:{"possible":0,"retained":0,"origins":0} for lag in requested_lags}
    for t in range(49,len(pos)-10,5):
        current=exp.distance(
            pos[t][d_at][:,None,:]-pos[t][a_at][None,:,:],box[t])
        candidate=cross & (current>3.5) & (current<=6.0)
        di,aj=np.where(candidate)
        n=len(di)
        if not n:
            continue
        if not np.allclose(X[start:start+n,0],current[di,aj],atol=2e-4):
            raise AssertionError(f"{tid} t{t}: feature ordering mismatch")
        if n!=len(X[start:start+n]):
            raise AssertionError(f"{tid} t{t}: feature row length mismatch")
        label_map={}
        for lag in requested_lags:
            if t+lag>=len(pos):
                continue
            future=exp.distance(
                pos[t+lag][d_at[di]]-pos[t+lag][a_at[aj]],box[t+lag])
            label=(future<=3.5).astype(np.float32)
            label_map[lag]=label
            if lag==10 and not np.array_equal(
                    label.astype(np.uint8),y_1ns[start:start+n]):
                raise AssertionError(f"{tid} t{t}: original 1ns labels mismatch")
            if (t-49)%25==0:
                ff=exp.distance(
                    pos[t+lag][d_at][:,None,:]-pos[t+lag][a_at][None,:,:],
                    box[t+lag])
                newly_formed=(ff<=3.5) & (current>3.5) & cross
                audit[lag]["origins"]+=1
                audit[lag]["possible"]+=int(newly_formed.sum())
                audit[lag]["retained"]+=int((newly_formed & (current<=6)).sum())
        g=rod.Graph(x=np.ascontiguousarray(X[start:start+n],np.float32),
                     y=np.ascontiguousarray(y_1ns[start:start+n],np.float32),
                     donor=di.astype(np.int32),acceptor=aj.astype(np.int32),
                     n_donors=len(d_at),n_acceptors=len(a_at),
                     protein=protein,replica=replica,origin=t)
        rows.append((g,label_map))
        start+=n
    if start!=len(X):
        raise AssertionError(f"{tid}: {start} option rows != {len(X)} feature rows")
    print("EXTRACT",tid,"graphs",len(rows),"rows",start,
          "horizon_lags",",".join(map(str,requested_lags)),flush=True)
    return rows,audit


def load_all(lags):
    out={}
    audits={}
    for protein in (*TRAIN,*TEST):
        parts=[]
        paudit={lag:{"possible":0,"retained":0,"origins":0} for lag in lags}
        for replica in (1,2,3):
            graphs,per_audit=records_replicate(protein,replica,lags)
            parts.extend(graphs)
            for lag in lags:
                for k in ("possible","retained","origins"):
                    paudit[lag][k]+=per_audit[lag][k]
        out[protein]=parts
        audits[protein]=paudit
    return out,audits


def assemble(records,lag,cap,seed):
    eligible=[replace(g,y=labels[lag]) for g,labels in records
              if lag in labels and len(labels[lag])]
    return rod.choose_complete_graphs(eligible,cap,seed)


def save_model(model,root,name,mean,std,horizon_ns,epochs):
    f=root/name
    torch.save({"model_state_dict":model.state_dict(),
                "feature_mean":torch.from_numpy(mean.copy()),
                "feature_std":torch.from_numpy(std.copy()),
                "hidden":48,"steps":model.steps,
                "n_features":int(len(mean)),
                "horizon_ns":horizon_ns,
                "train_proteins":list(TRAIN),
                "epochs":epochs,"seed":SEED},f)
    checkpoint=torch.load(f,map_location="cpu",weights_only=True)
    m=rod.RelationalOptionsDiffusion(
        n_features=checkpoint["n_features"],
        hidden=checkpoint["hidden"],
        steps=checkpoint["steps"])
    m.load_state_dict(checkpoint["model_state_dict"])
    m.eval();model.eval()
    # State dict exact equality; deterministic predictions in eval mode.
    for key,value in model.state_dict().items():
        if not torch.equal(value,m.state_dict()[key]):
            raise AssertionError("Reloaded model differs from original: "+key)
    return {"file":name,"sha256":hashlib.sha256(f.read_bytes()).hexdigest(),
            "bytes":f.stat().st_size,"reload_verified":True}


def run_lag(lag,stored,audits,args,output):
    start=time.monotonic()
    graphs={p:assemble(stored[p],lag,args.cap,SEED+i+lag*101)
            for i,p in enumerate((*TRAIN,*TEST))}
    train=[g for p in TRAIN for g in graphs[p]]
    if len(train)==0:
        raise RuntimeError(f"{lag} frames: no training graph")
    mean,std=rod.norm_from(train)
    Xtr,Ytr=rod.collect_flat(train)
    label_base_rate=float(np.mean(Ytr))
    base=CatBoostClassifier(iterations=args.catboost_trees,depth=8,
        learning_rate=.037,l2_leaf_reg=10,thread_count=2,
        random_seed=0,verbose=False)
    base.fit(Xtr,Ytr)
    model0,loss0=rod.train_nn(
        train,mean,std,steps=0,epochs=args.epochs,seed=SEED,
        batch_edges=args.batch_edges)
    model3,loss3=rod.train_nn(
        train,mean,std,steps=3,epochs=args.epochs,seed=SEED,
        batch_edges=args.batch_edges)
    metrics={}
    for p in TEST:
        x,y=rod.collect_flat(graphs[p])
        if len(np.unique(y))!=2:
            raise RuntimeError(f"{p} lag{lag}: one-class test labels")
        predictions={"CatBoost":base.predict_proba(x)[:,1]}
        for name,m in (("NN_T0",model0),("ROD_T3",model3)):
            yy,pp=rod.predict_nn(m,graphs[p],mean,std)
            if not np.array_equal(y,yy):
                raise AssertionError("Misaligned prediction row labels")
            predictions[name]=pp
        predictions["constant_train_rate"]=np.full(len(y),label_base_rate)
        metrics[p]={n:rod.eval_metrics(y,pred) for n,pred in predictions.items()}
        np.savez_compressed(output/f"pred_h{lag}_{p}.npz",y=y,
                            **{key:np.asarray(v,dtype=np.float32)
                               for key,v in predictions.items()})
        print("SCORE",lag,p,"n",len(y),"positive",round(float(y.mean()),6),
              "AUC CatBoost",round(metrics[p]["CatBoost"]["auc"],6),
              "T0",round(metrics[p]["NN_T0"]["auc"],6),
              "T3",round(metrics[p]["ROD_T3"]["auc"],6),
              "Brier T3",round(metrics[p]["ROD_T3"]["brier"],6),flush=True)
    ckpt={}
    for steps,model in [(0,model0),(3,model3)]:
        ckpt[f"T{steps}"]=save_model(
            model,output,f"ROD_h{lag}_T{steps}.pt",
            mean,std,lag*.1,args.epochs)
    path=output/f"CatBoost_h{lag}.cbm"
    base.save_model(str(path))
    reloaded=CatBoostClassifier()
    reloaded.load_model(str(path))
    if not np.array_equal(
            reloaded.predict_proba(Xtr[:100]),
            base.predict_proba(Xtr[:100])):
        raise AssertionError("CatBoost model reload differs")
    ckpt["CatBoost"]={"file":path.name,
                       "sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                       "bytes":path.stat().st_size,"reload_verified":True}
    result={
        "horizon_frames":lag,"horizon_ns":lag/10,
        "task":"D-A heavy-atom distance <=3.5A at t+lag, initial distance >3.5 and <=6A",
        "condition":"Single frame; 92 features; no MD history or coordinate rollout",
        "train_proteins":list(TRAIN),"test_proteins":list(TEST),
        "training_pairs":int(len(Ytr)),"training_graphs":len(train),
        "training_positive_rate":label_base_rate,
        "test_counts":{p:{"pairs":int(sum(g.n_edges for g in graphs[p])),
                           "origin_graphs":len(graphs[p])} for p in TEST},
        "filter_audit":{p:{
            "checked_origins":audits[p][lag]["origins"],
            "possible_new_events":audits[p][lag]["possible"],
            "retained_new_events":audits[p][lag]["retained"],
            "recall":(audits[p][lag]["retained"]/audits[p][lag]["possible"]
                       if audits[p][lag]["possible"] else None)}
            for p in (*TRAIN,*TEST)},
        "selection":"whole origin graphs sampled independently per time to cap 90k pairs per protein",
        "model":{"T0_hidden":48,"T3_hidden":48,
                 "epochs":args.epochs,"T3_relation_update_steps":3,
                 "catboost_trees":args.catboost_trees,
                 "catboost_depth":8},
        "checkpoints":ckpt,
        "train_losses":{"T0":loss0,"T3":loss3},
        "test_metrics":metrics,
        "elapsed_seconds":round(time.monotonic()-start,2),
        "limitations":[
            "The 6Å origin filter is not lossless; audit tests one in five origins.",
            "Distinct horizons are fitted as independent models, not one "
            "continuous-time conditioned MolCasta network.",
            "90ns uses only early origin frames from 100ns trajectories; "
            "its data and frame coverage are much smaller.",
            "Reused test proteins were seen in earlier exploration.",
            "No angle criterion in distance-proxy H-bond target.",
            "T3 has a larger network and different auxiliary loss than T0."
        ]
    }
    outfile=output/f"ROD_multihorizon_lag{lag}.json"
    outfile.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    print("COMPLETE",lag,"ns",lag/10,"train_pairs",len(Ytr),
          "duration",result["elapsed_seconds"],flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--lags",default="1,2,5,10,20,50,100,200,500,900")
    parser.add_argument("--epochs",type=int,default=12)
    parser.add_argument("--cap",type=int,default=90000)
    parser.add_argument("--batch-edges",type=int,default=10000)
    parser.add_argument("--catboost-trees",type=int,default=450)
    parser.add_argument("--out",default="output")
    args=parser.parse_args()
    lags=tuple(int(t) for t in args.lags.split(","))
    if not lags or any(lag not in LAGS for lag in lags):
        parser.error("lags must be in the predefined 0.1-90ns grid")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    stored,audits=load_all(lags)
    for lag in lags:
        run_lag(lag,stored,audits,args,out)
    print("MULTIHORIZON_DONE",",".join(map(str,lags)),flush=True)


if __name__=="__main__":
    main()
