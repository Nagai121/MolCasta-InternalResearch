"""T1_02 experimental relational GraphBoost successor, all historical 6A HB candidates.

Goal: exceed Muse trial38 recorded-config retrained checkpoint AUC 0.929206589
with exactly the same 591546 1mix_A 1ns atom pair/label identities.
Architecture: 118 origin-structure features (high-performing L127 input)
plus graph-wide atom-competitor descriptors derived from EVERY eligible
unformed pair within 6A, followed by learned LightGBM option ranking.

This is a graph-feature ROD head EXPERIMENT; it does not replace the full
combinatorial expansion gate built in T1_01 or decide final ROD mathematics.
No coordinates after t as features and no target test labels for model selection.
Validation protein 2qt4_A is completely excluded from 12-protein fits.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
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
MAX_PER_PROTEIN=120000
SAMPLE_SEED=30327

def baseline_l127(iterations=586):
    return lgb.LGBMClassifier(
        objective="binary",metric="auc",verbosity=-1,n_jobs=2,
        random_state=27182,subsample_for_bin=250000,
        n_estimators=int(iterations),num_leaves=127,
        min_child_samples=110,learning_rate=.035,
        reg_lambda=5.0,feature_fraction=.95
    )

LAG=10
TARGET=.9292065891959389
REFERENCE_L127=.9296977332955867
EXPECTED_N=591546
EXPECTED_POS=38993
T0=time.monotonic()
GRAPH_COLS=("d_count","a_count","count_total","count_abs_diff",
            "d_competitor_mass","a_competitor_mass","mass_total","mass_abs_diff",
            "d_best_distance","a_best_distance","best_distance_abs_diff",
            "d_competitor_mean_distance","a_competitor_mean_distance",
            "d_best_score","a_best_score","best_score_abs_diff",
            "relative_nearest_d","relative_nearest_a",
            "compete_ratio_d","compete_ratio_a","compete_ratio_geom",
            "diffuse_mass_1","diffuse_mass_2","diffuse_rank_1")
FEATURE_DIM=118+len(GRAPH_COLS)
assert FEATURE_DIM==142


def digest(file):
    h=hashlib.sha256()
    with open(file,"rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
    return h.hexdigest()


def score(y,p):
    y=np.asarray(y,dtype=np.uint8)
    p=np.clip(np.asarray(p,dtype=np.float32),1e-15,1-1e-15)
    return {
        "auc":float(roc_auc_score(y,p)),
        "auprc":float(average_precision_score(y,p)),
        "brier":float(brier_score_loss(y,p)),
        "logloss":float(log_loss(y,p,labels=[0,1])),
        "rows":int(len(y)),"positives":int(y.sum())
    }


def feature_graph(x,donors,acceptors,origins,n_atoms):
    """Pair-context features from all 6A initially-unformed atom options.

    Endpoints remain donor/acceptor typed. 2 rounds of deterministic relation
    transport through shared endpoints, then learned boosting learns how to use
    these option-graph descriptors. Entire graph populated *before* sampling.
    """
    assert len(x)==len(donors)==len(acceptors)==len(origins)
    assert not len(x) or np.all(np.diff(origins)>=0)
    extra=np.empty((len(x),len(GRAPH_COLS)),dtype=np.float32)
    places=np.flatnonzero(np.r_[True,origins[1:]!=origins[:-1],True])
    for start,stop in zip(places[:-1],places[1:]):
        d=donors[start:stop].astype(np.int64)
        a=acceptors[start:stop].astype(np.int64)
        dist=x[start:stop,0].astype(np.float64)
        assert np.all((dist>3.5-1e-4)&(dist<=6+1e-4))
        prox=np.exp(np.clip((3.5-dist)/.95,-20,0))
        dn=np.bincount(d,minlength=n_atoms).astype(np.float64)
        an=np.bincount(a,minlength=n_atoms).astype(np.float64)
        md=np.bincount(d,weights=prox,minlength=n_atoms)
        ma=np.bincount(a,weights=prox,minlength=n_atoms)
        ds=np.bincount(d,weights=dist,minlength=n_atoms)
        ass=np.bincount(a,weights=dist,minlength=n_atoms)
        maxd=np.zeros(n_atoms);maxa=np.zeros(n_atoms)
        np.maximum.at(maxd,d,prox)
        np.maximum.at(maxa,a,prox)
        mind=np.full(n_atoms,6.5);mina=np.full(n_atoms,6.5)
        np.minimum.at(mind,d,dist)
        np.minimum.at(mina,a,dist)
        dcount=np.maximum(dn[d]-1,0)
        acount=np.maximum(an[a]-1,0)
        dmass=np.maximum(md[d]-prox,0)
        amass=np.maximum(ma[a]-prox,0)
        bestd=mind[d];besta=mina[a]
        mean_d=np.where(dcount>0,(ds[d]-dist)/np.maximum(dcount,1),dist)
        mean_a=np.where(acount>0,(ass[a]-dist)/np.maximum(acount,1),dist)
        competition_d=prox/(prox+dmass+1e-4)
        competition_a=prox/(prox+amass+1e-4)
        # Two contextual relation updates: probability mass distributed across
        # each endpoint's alternative candidates, iterated over the graph.
        current=prox.copy()
        layers=[]
        for _ in range(2):
            dsum=np.bincount(d,weights=current,minlength=n_atoms)[d]
            asum=np.bincount(a,weights=current,minlength=n_atoms)[a]
            alternative=np.maximum(dsum+asum-2*current,0)
            current=prox/(1+alternative)
            layers.append(alternative)
        value=np.column_stack((
            np.log1p(dcount),np.log1p(acount),
            np.log1p(dcount+acount),np.log1p(np.abs(dcount-acount)),
            np.log1p(dmass),np.log1p(amass),
            np.log1p(dmass+amass),np.log1p(np.abs(dmass-amass)),
            bestd,besta,np.abs(bestd-besta),
            mean_d,mean_a,
            maxd[d],maxa[a],np.abs(maxd[d]-maxa[a]),
            dist-bestd,dist-besta,
            competition_d,competition_a,
            np.sqrt(competition_d*competition_a),
            np.log1p(layers[0]),np.log1p(layers[1]),current
        ))
        assert value.shape==(stop-start,len(GRAPH_COLS))
        extra[start:stop]=value.astype(np.float32)
    assert np.isfinite(extra).all()
    return extra


def load_protein(protein,reg,for_test=False,for_validation=False):
    xlist=[];ys=[];reps=[];times=[];pairs=[];valx=[];valy=[]
    for replica in (1,2,3):
        tid=f"atlas-{protein}-analysis-R{replica}"
        wc=win_build.build_win(tid)
        rc=rich_build.build_rich(tid)
        n_atoms=len(reg.atoms(tid).to_pydict()["name"])
        with np.load(wc) as w,np.load(rc) as r:
            lagid=int(np.flatnonzero(w["lags"]==LAG)[0])
            select=(~w["state"])&w["valid"][:,lagid]
            origin=w["origin"][select].astype(np.int16)
            d=w["d_atom"][select].astype(np.int32)
            a=w["a_atom"][select].astype(np.int32)
            xb=w["X"][select].astype(np.float32)
            assert len(xb)==len(r["R"][select])
            xc=np.concatenate((xb,r["R"][select]),axis=1).astype(np.float32)
            assert xc.shape[1]==118
            addon=feature_graph(xb,d,a,origin,n_atoms)
            xf=np.concatenate((xc,addon),axis=1).astype(np.float32)
            assert xf.shape[1]==FEATURE_DIM
            y=w["Y"][select,lagid].astype(np.uint8)
            xlist.append(xf);ys.append(y)
            if for_validation:
                subset=(((origin-49)%20)==0)|np.isin(origin,[49,79,299,449])
                valx.append(xf[subset]);valy.append(y[subset])
            if for_test:
                key=np.minimum(d,a).astype(np.int64)*n_atoms+np.maximum(d,a)
                reps.append(np.full(len(y),replica,dtype=np.int8))
                times.append(origin);pairs.append(key)
        print("SOURCE",protein,replica,len(y),int(y.sum()),flush=True)
    total_X=np.concatenate(xlist)
    total_y=np.concatenate(ys)
    del xlist,ys
    if for_test:
        data=dict(X=total_X,y=total_y,replica=np.concatenate(reps),
                  origin=np.concatenate(times),pairkey=np.concatenate(pairs))
        ix=np.lexsort((data["pairkey"],data["origin"],data["replica"]))
        return {k:v[ix] for k,v in data.items()}
    n=len(total_y)
    indices=(np.arange(n) if n<=MAX_PER_PROTEIN else
             np.random.default_rng(SAMPLE_SEED).choice(n,MAX_PER_PROTEIN,replace=False))
    data={"X":total_X[indices].copy(),"y":total_y[indices].copy(),
          "available":int(n),"sampled":int(len(indices)),
          "positives":int(total_y[indices].sum())}
    if for_validation:
        data["valX"]=np.concatenate(valx)
        data["valY"]=np.concatenate(valy)
    return data


def model_for(name,iterations=1700):
    options={
        "L127_relation":dict(num_leaves=127,min_child_samples=110,reg_lambda=5.0,
                             learning_rate=.035,feature_fraction=.95),
        "L63_relation":dict(num_leaves=63,min_child_samples=65,reg_lambda=1.0,
                            learning_rate=.035,feature_fraction=.90),
        "L31_relation":dict(num_leaves=31,min_child_samples=35,reg_lambda=.3,
                            learning_rate=.045,feature_fraction=.95),
    }
    return lgb.LGBMClassifier(objective="binary",metric="auc",verbosity=-1,
                              n_jobs=2,random_state=27182,
                              subsample_for_bin=250000,
                              n_estimators=int(iterations),**options[name])


def blend(p,q,weight):
    return ((1.-weight)*np.asarray(p,dtype=np.float64)+
            weight*np.asarray(q,dtype=np.float64)).astype(np.float32)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--prior",type=Path,required=True)
    ap.add_argument("--trial38",type=Path,required=True)
    ap.add_argument("--baseline-model",type=Path,required=True)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    out=args.out
    reg=Registry(Workspace(Path("atlas-ws/storage")))
    with np.load(args.prior) as r:
        prior={k:r[k].copy() for k in ("label","replica","origin","pairkey","L127_mid")}
    with np.load(args.trial38) as r:
        t38={k:r[k].copy() for k in ("label","replica","origin","pairkey","Trial38_retrained")}
    for key in ("label","replica","origin","pairkey"):
        assert np.array_equal(prior[key],t38[key]),"Archive mismatch: "+key
    baseline_score=score(prior["label"],prior["L127_mid"])
    trial_score=score(t38["label"],t38["Trial38_retrained"])
    assert abs(baseline_score["auc"]-REFERENCE_L127)<2e-7
    assert abs(trial_score["auc"]-TARGET)<2e-7
    assert len(prior["label"])==EXPECTED_N and prior["label"].sum()==EXPECTED_POS

    report={
      "status":"running","model_family":"T1_02 ROD relational GraphBoost",
      "evaluation":"1mix_A 1ns hydrogen bond formation, all 3.5-6A unformed donor-acceptor pairs",
      "target":"Muse trial38 recorded-config retrained checkpoint",
      "trial38":trial_score,
      "l127_reference":baseline_score,
      "source_proteins":list(PROTEINS),
      "holdout_validation_protein":VALID,
      "evaluation_protein":TEST,
      "features":{"original_origin_structure":118,"new_relation_features":list(GRAPH_COLS),
                  "total":FEATURE_DIM,"relational_transport_iterations":2},
      "training_cap_per_protein":MAX_PER_PROTEIN,
      "training_sample_seed":SAMPLE_SEED,
      "validation_candidates":[],"model_candidates":[],
      "selection":None,"test_results":[],
      "audit":{},
      "caveats":[
        "T1_02 graph-relational LightGBM head is an experimental ROD branch; not definitive diffusion mathematics.",
        "T1_02 uses full 6A compatible options as graph context and candidate rows; no R8 top-K screening.",
        "Graph descriptors read ONLY current-frame features and same-origin atom pair connections; no future coordinates or labels.",
        "The 118 input features match L127's single origin frame; no molecular history is used.",
        "2qt4_A is held out from candidate selection model fitting; full 13-source model is refit after selection.",
        "1mix_A is a developmental test protein reused in earlier experiments, not an independent blind holdout.",
        "Historical scalar x-box semantics are preserved in all features/targets; chemistry is distance-proxy.",
      ]
    }
    def save():
        report["elapsed_seconds"]=round(time.monotonic()-T0,1)
        (out/"t1_02_graphboost_results.json").write_text(json.dumps(
            report,ensure_ascii=False,indent=2)+"\n")
    save()
    parts=[]
    valX=valY=None
    for p in PROTEINS:
        a=load_protein(p,reg,for_validation=p==VALID)
        report["audit"][p]={k:a[k] for k in ("available","sampled","positives")}
        parts.append((p,a["X"],a["y"]))
        if p==VALID:
            valX=a["valX"];valY=a["valY"]
        del a
        gc.collect()
        save()
    test=load_protein(TEST,reg,for_test=True)
    assert test["X"].shape==(EXPECTED_N,FEATURE_DIM)
    identity={k:bool(np.array_equal(test[tk],prior[k]))
              for k,tk in (("label","y"),("replica","replica"),
                           ("origin","origin"),("pairkey","pairkey"))}
    assert all(identity.values()),"TEST ROW IDENTITY MISMATCH "+str(identity)
    report["identity_checks"]=identity
    assert len(valY)==95237 and valY.sum()==4718
    x12=np.concatenate([x for p,x,y in parts if p!=VALID])
    y12=np.concatenate([y for p,x,y in parts if p!=VALID])
    report["training_rows_12"]=int(len(y12))
    report["training_rows_13"]=int(sum(len(y) for p,x,y in parts))
    print("DATA_READY",len(y12),"valid",len(valY),"test",len(test["y"]),flush=True)
    save()

    # A protein-held-out baseline used solely for validation-side selection.
    base12=baseline_l127(586)
    base12.fit(x12[:,:118],y12)
    val_base=base12.predict_proba(valX[:,:118])[:,1].astype(np.float32)
    val_base_metrics=score(valY,val_base)
    report["validation_reference_L127_12_protein"]=val_base_metrics
    del base12
    gc.collect()
    print("BASELINE_VALID",val_base_metrics,flush=True)
    save()

    candidates={}
    for name in ("L127_relation","L63_relation","L31_relation"):
        model=model_for(name)
        start=time.monotonic()
        model.fit(x12,y12,eval_set=[(valX,valY)],callbacks=[
            lgb.early_stopping(110,first_metric_only=True,verbose=False)])
        iterations=int(model.best_iteration_)
        predictions=model.predict_proba(valX)[:,1].astype(np.float32)
        metric=score(valY,predictions)
        candidates[name]=(iterations,predictions,metric)
        report["validation_candidates"].append({
            "name":name,"iterations":iterations,"metrics":metric,
            "seconds":round(time.monotonic()-start,1)
        })
        print("RELATIONAL_VALID",name,iterations,metric,flush=True)
        del model
        gc.collect()
        save()

    # Selection uses validation protein only. The tested 1mix_A labels do not
    # influence model family, blend weight, or stopping iteration.
    all_selection=[]
    for name,(iters,pred,metric) in candidates.items():
        for w in (.15,.3,.5,.7,1.0):
            v=score(valY,blend(val_base,pred,w))
            all_selection.append({
                "name":name,"weight":w,"iterations":iters,
                "validation":v
            })
    # Ranking based on AUC then Brier; logloss as third tiebreaker.
    all_selection.sort(key=lambda c:(
        c["validation"]["auc"],-c["validation"]["brier"],
        -c["validation"]["logloss"]),reverse=True)
    report["selection"]={
        "criterion":"validation protein 2qt4_A AUC (then Brier, Log Loss)",
        "best":all_selection[0],
        "top_10":all_selection[:10],
        "evaluated":len(all_selection)
    }
    save()

    # Fit full 13-protein models using validation-selected tree counts.
    x13=np.concatenate([x for p,x,y in parts])
    y13=np.concatenate([y for p,x,y in parts])
    del parts,x12,y12
    gc.collect()
    best_candidates=sorted(report["validation_candidates"],
                           key=lambda a:(a["metrics"]["auc"],-a["metrics"]["brier"]),
                           reverse=True)[:2]
    finalists=set([c["name"] for c in best_candidates]+[report["selection"]["best"]["name"]])
    predictions={}
    for name in sorted(finalists):
        niter=candidates[name][0]
        m=model_for(name,niter)
        start=time.monotonic()
        m.fit(x13,y13)
        path=out/f"T1_02_{name}.joblib"
        joblib.dump(m,path,compress=3)
        restored=joblib.load(path)
        assert np.allclose(m.predict_proba(test["X"][:300])[:,1],
                           restored.predict_proba(test["X"][:300])[:,1],
                           atol=1e-7,rtol=1e-6)
        p=m.predict_proba(test["X"])[:,1].astype(np.float32)
        predictions[name]=p
        result=score(test["y"],p)
        report["model_candidates"].append({
            "name":name,"validation":candidates[name][2],
            "test":result,"iterations":niter,
            "checkpoint":path.name,"sha256":digest(path),
            "reload_verified":True,
            "fit_seconds":round(time.monotonic()-start,1)
        })
        print("RELATIONAL_TEST",name,result,flush=True)
        del m,restored
        gc.collect()
        save()

    for candidate in report["selection"]["top_10"]:
        name=candidate["name"];w=candidate["weight"]
        if name not in predictions:continue
        p=blend(prior["L127_mid"],predictions[name],w)
        m=score(test["y"],p)
        report["test_results"].append({
            "name":f"T1_02_{name}_blend_{w}",
            "component_graph_model":name,
            "relation_weight":w,
            "validation":candidate["validation"],
            "test":m,
            "delta_auc_trial38":float(m["auc"]-trial_score["auc"]),
            "delta_auc_L127":float(m["auc"]-baseline_score["auc"])
        })
        print("RELATIONAL_BLEND_TEST",name,w,m["auc"],flush=True)
        save()

    selected=report["selection"]["best"]
    name=selected["name"];w=selected["weight"]
    prediction=blend(prior["L127_mid"],predictions[name],w)
    final=score(test["y"],prediction)
    report["selected_model"]={
        "name":f"T1_02_{name}_blend_{w}",
        "relation_model":name,"weight":w,"validation":selected["validation"],
        "test":final,"above_trial38":final["auc"]>trial_score["auc"],
        "above_L127":final["auc"]>baseline_score["auc"],
        "model_artifact":f"T1_02_{name}.joblib",
        "baseline_artifact_SHA256":digest(args.baseline_model)
    }
    baseline=joblib.load(args.baseline_model)
    assert np.allclose(baseline.predict_proba(test["X"][:200,:118])[:,1],
                       prior["L127_mid"][:200],atol=1e-6,rtol=1e-5)
    del baseline
    np.savez_compressed(out/"t1_02_predictions.npz",
        label=test["y"],replica=test["replica"],origin=test["origin"],
        pairkey=test["pairkey"],Trial38_retrained=t38["Trial38_retrained"],
        L127_reference=prior["L127_mid"],selected_T1_02=prediction,
        **{f"T1_02_{k}":p for k,p in predictions.items()})
    report["status"]="completed"
    save()
    lines=["# T1_02 all-six-Angstrom relational learning vs Muse trial38",
           "",
           f"Strict 1mix_A 1 ns full set: **{len(test['y']):,} rows; {test['y'].sum():,} positives**.",
           f"Selected strictly from 2qt4_A validation: {name}, weight {w}.",
           "",
           "| Model | AUC | AUPRC | Brier | Log Loss |",
           "|---|---:|---:|---:|---:|"]
    for label,v in (("Muse trial38 retrained",trial_score),
                    ("L127 reference",baseline_score),
                    (report["selected_model"]["name"],final)):
        lines.append(f"| {label} | {v['auc']:.6f} | {v['auprc']:.6f} | {v['brier']:.6f} | {v['logloss']:.6f} |")
    lines+=["","T1_02's relational option graph includes all 6A current unformed candidates, not R8 top-K.",
            "The model uses 118 origin-frame features + 24 graph relation descriptors.",
            "The selected ensemble includes the saved L127 baseline plus a separately trained 13-protein relational LightGBM head.",
            "T1_02 is an experimental GraphBoost ROD head, not a final mathematical ROD implementation.",
            "The historical test protein 1mix_A was previously used during model development."]
    (out/"t1_02_graphboost_results.md").write_text("\n".join(lines)+"\n")
    print("T1_02_DONE",report["selected_model"],flush=True)

if __name__=="__main__":
    main()
