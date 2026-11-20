"""Independent real-trajectory learning at all ten validated ATLAS time horizons.

Two fixed model families are trained at EACH horizon: the L127 LightGBM
successor (validation-based iteration count) and trial38-config HGB (no
horizon-by-horizon hyperparameter optimization). The same source training
rows and same 1mix_A held-out target rows are used within each horizon.
No future trajectory coordinates are fed into either estimator.

This experiment is developmental: both the 1mix_A target protein and its
reported 1ns success have informed previous architecture exploration.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss, average_precision_score
from minitopol import Workspace
from minitopol.registry import Registry

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"code"))
import win_build,rich_build

PROTEINS=("1bgf_A","1ifg_A","1j8r_A","1msc_A","1qw2_A","2b0a_A",
          "2cg7_A","2j6b_A","2qev_A","2qt4_A","2w0g_A","3hvv_A","5ydn_A")
VALID="2qt4_A"
TEST="1mix_A"
LAGS=(1,2,5,10,20,50,100,200,500,900)
MAX_PER_PROTEIN=120000
SAMPLE_SEED=30327
TEST_ROWS_1NS=591546
TEST_POS_1NS=38993
START=time.monotonic()

def scoring(y,p):
    y=np.asarray(y,dtype=np.uint8)
    p=np.clip(np.asarray(p,dtype=np.float32),1e-15,1-1e-15)
    return {
        "auc":float(roc_auc_score(y,p)) if y.min()!=y.max() else None,
        "brier":float(brier_score_loss(y,p)),
        "logloss":float(log_loss(y,p,labels=[0,1])),
        "auprc":float(average_precision_score(y,p)) if y.min()!=y.max() else None,
        "rows":int(len(y)),"positives":int(y.sum())
    }

def file_sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()

def load_one(protein,lag,registry,for_test=False,for_valid=False):
    feats=[];labels=[];times=[];keys=[];reps=[];val_feats=[];val_labels=[]
    for replica in (1,2,3):
        tid=f"atlas-{protein}-analysis-R{replica}"
        wp=win_build.build_win(tid)
        rp=rich_build.build_rich(tid)
        with np.load(wp) as w,np.load(rp) as r:
            ix=int(np.flatnonzero(w["lags"]==lag)[0])
            select=(~w["state"]) & w["valid"][:,ix]
            x=np.concatenate((w["X"][select],r["R"][select]),axis=1).astype(np.float32)
            y=w["Y"][select,ix].astype(np.uint8)
            assert x.shape[1]==118
            feats.append(x);labels.append(y)
            if for_valid:
                origin=w["origin"][select]
                sparse=(((origin-49)%20)==0) | np.isin(origin,[49,79,299,449])
                val_feats.append(x[sparse]);val_labels.append(y[sparse])
            if for_test:
                n=len(registry.atoms(tid).to_pydict()["name"])
                d=w["d_atom"][select].astype(np.int64)
                a=w["a_atom"][select].astype(np.int64)
                keys.append(np.minimum(d,a)*n+np.maximum(d,a))
                times.append(w["origin"][select].astype(np.int16))
                reps.append(np.full(len(y),replica,dtype=np.int8))
    X=np.concatenate(feats)
    y=np.concatenate(labels)
    if for_test:
        info=dict(X=X,y=y,origin=np.concatenate(times),pairkey=np.concatenate(keys),
                  replica=np.concatenate(reps))
        ix=np.lexsort((info["pairkey"],info["origin"],info["replica"]))
        return {key:val[ix] for key,val in info.items()}
    n=len(y)
    ids=(np.arange(n) if n<=MAX_PER_PROTEIN else
         np.random.default_rng(SAMPLE_SEED).choice(n,MAX_PER_PROTEIN,replace=False))
    out=dict(X=X[ids].copy(),y=y[ids].copy(),
             available=int(n),sampled=int(len(ids)),positives=int(y[ids].sum()))
    if for_valid:
        out["valid_X"]=np.concatenate(val_feats)
        out["valid_y"]=np.concatenate(val_labels)
    return out

def l127(stop_iterations=1600):
    return lgb.LGBMClassifier(
        objective="binary",metric="auc",verbosity=-1,n_jobs=2,
        random_state=27182,subsample_for_bin=250000,
        n_estimators=int(stop_iterations),num_leaves=127,
        min_child_samples=110,learning_rate=.035,
        reg_lambda=5.0,feature_fraction=.95
    )

def trial38_config():
    return HistGradientBoostingClassifier(
        max_iter=1500,learning_rate=.02,max_leaf_nodes=127,
        min_samples_leaf=60,l2_regularization=0.0,random_state=0
    )

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--lags",nargs="*",type=int,default=list(LAGS))
    parser.add_argument("--archived",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    lags=tuple(args.lags)
    assert all(lag in LAGS for lag in lags) and len(set(lags))==len(lags)
    reg=Registry(Workspace(Path("atlas-ws/storage")))
    with np.load(args.archived) as old:
        old1ns={key:old[key].copy() for key in ("label","replica","origin","pairkey")}
    results={
        "completed":False,
        "horizons_frames":list(lags),
        "horizons_ns":[l/10 for l in lags],
        "train_proteins":list(PROTEINS),
        "validation_protein":VALID,
        "test_protein":TEST,
        "max_rows_per_source_protein":MAX_PER_PROTEIN,
        "random_sample_seed":SAMPLE_SEED,
        "feature_count":118,
        "task":"Hydrogen-bond formation (>3.5 and <=6A origin, <=3.5A at future lag)",
        "steps":[],"caveats":[
          "Each horizon is an independent model; not a single time-conditioned model.",
          "All models use only structural features from the origin, without future coordinates.",
          "Longer horizons exclude source rows lacking a future frame; test row counts differ.",
          "1mix_A has already been used for model development, so this is not a blind holdout.",
          "Historical scalar-box PBC reconstruction used to keep campaign semantics.",
          "Hyperparameters fixed from 1ns; LightGBM stopping iteration determined on held-out 2qt4_A.",
        ]
    }
    def save():
        results["elapsed_seconds"]=round(time.monotonic()-START,2)
        (args.out/"multihorizon_retrained.json").write_text(
            json.dumps(results,ensure_ascii=False,indent=2)+"\n")
    save()
    for lag in lags:
        phase_start=time.monotonic()
        print("START_HORIZON",lag,"=",lag/10,"ns",flush=True)
        srcX=[];srcY=[];per_protein={}
        val_X=val_y=None
        for protein in PROTEINS:
            d=load_one(protein,lag,reg,for_valid=(protein==VALID))
            srcX.append(d["X"]);srcY.append(d["y"])
            per_protein[protein]={
                "available":d["available"],"sampled":d["sampled"],
                "positives":d["positives"]
            }
            if protein==VALID:
                val_X=d["valid_X"];val_y=d["valid_y"]
            del d
            gc.collect()
        x13=np.concatenate(srcX);y13=np.concatenate(srcY)
        x12=np.concatenate([x for x,p in zip(srcX,PROTEINS) if p!=VALID])
        y12=np.concatenate([y for y,p in zip(srcY,PROTEINS) if p!=VALID])
        del srcX,srcY
        gc.collect()
        test=load_one(TEST,lag,reg,for_test=True)
        if lag==10:
            assert len(test["y"])==TEST_ROWS_1NS
            assert int(test["y"].sum())==TEST_POS_1NS
            assert all(np.array_equal(test[key],old1ns[key])
                       for key in ("replica","origin","pairkey"))
            assert np.array_equal(test["y"],old1ns["label"])
            assert len(val_y)==95237 and int(val_y.sum())==4718
        assert 0<val_y.sum()<len(val_y)
        assert 0<test["y"].sum()<len(test["y"])
        print("DATA_READY",lag,"train12",len(y12),"train13",len(y13),
              "val",len(val_y),"test",len(test["y"]),"test positive",int(test["y"].sum()),flush=True)

        # Determine stopping time without using the 1mix_A target protein.
        tuning=l127()
        tuning.fit(x12,y12,eval_set=[(val_X,val_y)],
                   callbacks=[lgb.early_stopping(125,first_metric_only=True,verbose=False)])
        best_iter=int(tuning.best_iteration_)
        val_score=scoring(val_y,tuning.predict_proba(val_X)[:,1])
        del tuning,x12,y12
        gc.collect()
        print("L127_EARLY_STOP",lag,best_iter,val_score,flush=True)

        l127_full=l127(best_iter)
        l127_full.fit(x13,y13)
        pt_l127=l127_full.predict_proba(test["X"])[:,1].astype(np.float32)
        l127_score=scoring(test["y"],pt_l127)
        p_l127=args.out/f"L127_h{lag}.joblib"
        joblib.dump(l127_full,p_l127,compress=3)
        assert np.allclose(joblib.load(p_l127).predict_proba(test["X"][:300])[:,1],
                           pt_l127[:300],atol=1e-7,rtol=1e-6)
        l127_artifact={"path":p_l127.name,"bytes":p_l127.stat().st_size,
                       "sha256":file_sha(p_l127),"reload_verified":True}
        print("L127_COMPLETE",lag,l127_score,flush=True)
        del l127_full
        gc.collect()

        # Same horizon-specific source rows and label targets, separate
        # recorded trial38 GBM configuration as a controlled comparator.
        hgb=trial38_config()
        hgb.fit(x13,y13)
        pt_hgb=hgb.predict_proba(test["X"])[:,1].astype(np.float32)
        hgb_score=scoring(test["y"],pt_hgb)
        p_hgb=args.out/f"Trial38_config_h{lag}.joblib"
        joblib.dump(hgb,p_hgb,compress=3)
        assert np.allclose(joblib.load(p_hgb).predict_proba(test["X"][:300])[:,1],
                           pt_hgb[:300],atol=1e-7,rtol=1e-6)
        hgb_artifact={"path":p_hgb.name,"bytes":p_hgb.stat().st_size,
                      "sha256":file_sha(p_hgb),"reload_verified":True}
        del hgb,x13,y13
        gc.collect()
        np.savez_compressed(args.out/f"pred_h{lag}.npz",
            replica=test["replica"],origin=test["origin"],pairkey=test["pairkey"],
            label=test["y"],L127=pt_l127,trial38_config=pt_hgb)
        point={
            "horizon_frames":lag,"horizon_ns":lag/10,
            "test_rows":int(len(test["y"])),"test_positives":int(test["y"].sum()),
            "test_positive_rate":float(test["y"].mean()),
            "validation_rows":int(len(val_y)),
            "train13_rows":int(sum(t["sampled"] for t in per_protein.values())),
            "train_per_protein":per_protein,
            "L127":{
                "validation":val_score,"test":l127_score,
                "best_iterations_on_2qt4":best_iter,"artifact":l127_artifact},
            "trial38_config":{
                "test":hgb_score,"artifact":hgb_artifact},
            "difference_L127_minus_Trial38":{
                key:l127_score[key]-hgb_score[key]
                for key in ("auc","brier","logloss","auprc")
            },
            "seconds":round(time.monotonic()-phase_start,2),
        }
        results["steps"].append(point)
        print("HORIZON_COMPLETE",lag,point["difference_L127_minus_Trial38"],flush=True)
        save()
        del test,val_X,val_y,pt_l127,pt_hgb
        gc.collect()
    results["completed"]=True
    save()
    text=[
        "# Horizon-specific retraining: L127 vs recorded trial38 hyperparameters",
        "","ATLAS 1mix_A water-free HB formation, current-frame 118 features, 13 source proteins.",
        "","| Horizon (ns) | Test rows | Positive | L127 AUC | Trial38-config AUC | L127 Brier | Trial38-config Brier |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pt in results["steps"]:
        a=pt["L127"]["test"];b=pt["trial38_config"]["test"]
        text.append(f"| {pt['horizon_ns']:g} | {pt['test_rows']:,} | {pt['test_positives']:,} | {a['auc']:.6f} | {b['auc']:.6f} | {a['brier']:.6f} | {b['brier']:.6f} |")
    text += ["","Each horizon retrains its own models, unlike the fixed-1ns-checkpoint transfer experiment.",
             "Trial38-config is retrained here using the same horizon-specific training population as L127; it is not the historic original unsaved estimator.",
             "Future coordinates are used only to construct labels; no coordinate rollout is performed."]
    (args.out/"multihorizon_retrained.md").write_text("\n".join(text)+"\n")
    print("ALL_HORIZONS_RETRAINED",len(results["steps"]),flush=True)

if __name__=="__main__":
    main()
