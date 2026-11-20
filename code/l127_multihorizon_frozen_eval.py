"""Evaluate the exact existing 1ns L127 and trial38 models at all ten ATLAS horizons.

No retraining, no future-derived features. The same current-frame candidate
definition is used, with horizon-specific target validity and labels.
The 1ns subset is checked against the archived 591546-row execution.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from minitopol import Workspace
from minitopol.registry import Registry

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"code"))
import win_build
import rich_build

LAGS=(1,2,5,10,20,50,100,200,500,900)
TRIAL38_SHA="bff480dc45fc376067fc9ff8a377542780f3bd891b5bc671febf55700accc1db"
AUC_L127_1NS=.9296977332955867
AUC_T38_1NS=.9292065891959389

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()

def scoring(y,p):
    y=np.asarray(y,dtype=np.uint8)
    p=np.clip(np.asarray(p,dtype=np.float32),1e-15,1-1e-15)
    if int(y.sum())==0 or int(y.sum())==len(y):
        return {"auc":None,"auprc":None,"brier":float(brier_score_loss(y,p)),
                "logloss":float(log_loss(y,p,labels=[0,1]))}
    return {
        "auc":float(roc_auc_score(y,p)),
        "auprc":float(average_precision_score(y,p)),
        "brier":float(brier_score_loss(y,p)),
        "logloss":float(log_loss(y,p,labels=[0,1])),
    }

def make_test():
    reg=Registry(Workspace(Path("atlas-ws/storage")))
    xs=[];ys=[];valids=[];replicas=[];origins=[];keys=[]
    for replica in (1,2,3):
        tid=f"atlas-1mix_A-analysis-R{replica}"
        wp=win_build.build_win(tid)
        rp=rich_build.build_rich(tid)
        with np.load(wp) as w,np.load(rp) as r:
            assert np.array_equal(w["lags"],np.asarray(LAGS))
            mask=~w["state"]
            x=np.concatenate((w["X"][mask],r["R"][mask]),axis=1).astype(np.float32)
            y=w["Y"][mask].astype(np.uint8)
            v=w["valid"][mask].astype(bool)
            n=len(reg.atoms(tid).to_pydict()["name"])
            da=w["d_atom"][mask].astype(np.int64)
            aa=w["a_atom"][mask].astype(np.int64)
            key=np.minimum(da,aa)*n+np.maximum(da,aa)
            origin=w["origin"][mask].astype(np.int16)
        assert x.shape[1]==118 and y.shape[1]==len(LAGS)
        xs.append(x);ys.append(y);valids.append(v)
        replicas.append(np.full(len(x),replica,dtype=np.int8))
        origins.append(origin);keys.append(key)
        print("LOADED",tid,"eligible_initial_pairs",len(x),flush=True)
    d=dict(X=np.concatenate(xs),Y=np.concatenate(ys),valid=np.concatenate(valids),
           replica=np.concatenate(replicas),origin=np.concatenate(origins),pairkey=np.concatenate(keys))
    order=np.lexsort((d["pairkey"],d["origin"],d["replica"]))
    return {k:val[order] for k,val in d.items()}

def verify_archived(d,old,p_l127,p_t38):
    idx=LAGS.index(10)
    sel=d["valid"][:,idx]
    assert int(sel.sum())==591546,int(sel.sum())
    assert int(d["Y"][sel,idx].sum())==38993
    with np.load(old) as r:
        for key in ("replica","origin","pairkey"):
            assert np.array_equal(d[key][sel],r[key]),"row identity drift "+key
        assert np.array_equal(d["Y"][sel,idx],r["label"]),"target label drift"
        # The existing model must reproduce the original 1ns prediction,
        # barring tiny floating-point variation across library installs.
        assert np.max(np.abs(p_l127[sel]-r["L127_mid"]))<3e-6,"new L127 inference mismatch"
    assert abs(scoring(d["Y"][sel,idx],p_l127[sel])["auc"]-AUC_L127_1NS)<2e-7
    assert abs(scoring(d["Y"][sel,idx],p_t38[sel])["auc"]-AUC_T38_1NS)<2e-7
    return {"matched_591546_candidate_identities":True,
            "matched_591546_labels":True,
            "matched_archived_L127_probabilities":True,
            "matched_archived_1ns_AUCs":True}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--l127",type=Path,required=True)
    ap.add_argument("--trial38",type=Path,required=True)
    ap.add_argument("--archived",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    assert sha(args.trial38)==TRIAL38_SHA
    l127=joblib.load(args.l127)
    with open(args.trial38,"rb") as f:trial38=pickle.load(f)
    assert int(l127.n_features_in_)==118
    assert int(trial38.n_features_in_)==118
    d=make_test()
    print("INFERENCE",len(d["X"]),flush=True)
    p_l127=l127.predict_proba(d["X"])[:,1].astype(np.float32)
    p_t38=trial38.predict_proba(d["X"])[:,1].astype(np.float32)
    audit=verify_archived(d,args.archived,p_l127,p_t38)
    reports=[]
    for lag_i,lag in enumerate(LAGS):
        sel=d["valid"][:,lag_i]
        y=d["Y"][sel,lag_i]
        l127score=scoring(y,p_l127[sel])
        t38score=scoring(y,p_t38[sel])
        constant=np.full(len(y),y.mean(),dtype=np.float32)
        reports.append({
            "horizon_frames":lag,"horizon_ns":lag/10,
            "candidates":int(len(y)),"positives":int(y.sum()),
            "positive_fraction":float(y.mean()),
            "L127_1ns_frozen":l127score,
            "Trial38_1ns_frozen":t38score,
            "constant_prevalence":scoring(y,constant),
        })
        print("HORIZON",lag/10,"ns rows",len(y),"pos",int(y.sum()),
              "L127 AUC",l127score["auc"],"trial38 AUC",t38score["auc"],flush=True)
    obj={
        "completed":True,
        "task":"horizon transfer of two exactly preserved 1ns checkpoints",
        "trajectory":"ATLAS 1mix_A analysis, R1-R3",
        "candidate_population":"initial unformed HB candidate distance 3.5-6.0 A; valid future frames only",
        "horizons_ns":[x/10 for x in LAGS],
        "label_definition":"pair donor-acceptor distance <=3.5A at t+lag, no future coordinates as model inputs",
        "single_frame_features":118,
        "original_1ns_sample_verified":audit,
        "artifact_sha256":{"l127":sha(args.l127),"trial38":sha(args.trial38)},
        "no_retraining":True,
        "points":reports,
        "caveats":[
            "These two models were trained for 1 ns; transfer to other horizons is not horizon-specific retraining.",
            "Horizon-dependent valid row counts and label prevalence make absolute AUC comparison across horizons non-identical populations.",
            "1mix_A has been used during development, not an untouched test protein.",
            "Historic scalar-box distance/label semantics retained.",
        ]
    }
    (args.out/"multihorizon_frozen.json").write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n")
    md=["# 1ns-frozen L127 vs trial38: multi-horizon transfer","",
        "| Horizon (ns) | Valid candidates | Positives | L127 AUC | Trial38 AUC | L127 Brier | Trial38 Brier |",
        "|---:|---:|---:|---:|---:|---:|---:|"]
    for t in reports:
        a=t["L127_1ns_frozen"];b=t["Trial38_1ns_frozen"]
        md.append(f"| {t['horizon_ns']:g} | {t['candidates']:,} | {t['positives']:,} | {a['auc']:.6f} | {b['auc']:.6f} | {a['brier']:.6f} | {b['brier']:.6f} |")
    md += ["","Model weights are held fixed from 1ns training. This is transfer, not retraining.","",
           "Candidate identity and 1ns historical prediction checks are asserted in the JSON report."]
    (args.out/"multihorizon_frozen.md").write_text("\n".join(md)+"\n")
    print("FROZEN_MULTIHORIZON_SUCCESS",flush=True)

if __name__=="__main__":
    main()
