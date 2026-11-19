"""Measured three-stage refinement of Muse iteration9 probabilities with original R8 T3.

A genuinely re-fitted iteration9 configuration on the 12 training proteins not
including validation protein 2qt4_A supplies validation predictions. Its
already-executed 13-protein 1mix_A probabilities are loaded from immutable
run 44568425238. The original frozen R8 T3 predictions are used throughout.

Choice of model/calibration parameters is exclusively from 2qt4_A.
1mix_A is measured once for every predeclared arm, never used to choose it.
The rows are matched by replica, origin, atom-pair key and target label.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "GPT遊び場" / "ATLAS-実軌道-2026-11-19"))
import win_build
import rich_build
import r8_gap_protein_diversity_ablation as data_source
import trial38_r8_real_hybrid_3loops as original_hybrid
from minitopol.registry import Registry
from minitopol import Workspace

ITER9 = {
    "kind": "base+rich", "max_iter": 2146,
    "lr": 0.040671407048945535, "leaves": 31,
    "min_leaf": 97, "l2": 0.36318733227681754,
    "cap": 120000, "seed": 30327, "ntrain": 13,
}
VAL = "2qt4_A"
TEST = "1mix_A"
TRAIN = tuple(p for p in data_source.SOURCE13 if p != VAL)
EXPECTED = (591546, 38993)
START = time.monotonic()

def metric(y, prob):
    y = np.asarray(y, np.uint8)
    p = np.clip(np.asarray(prob, dtype=np.float32), 1e-15, 1-1e-15)
    return dict(
        auc=float(roc_auc_score(y,p)),
        brier=float(brier_score_loss(y,p)),
        logloss=float(log_loss(y,p,labels=[0,1])),
        auprc=float(average_precision_score(y,p)),
        rows=int(len(y)), positives=int(y.sum()))

def logit(p):
    p=np.clip(np.asarray(p,dtype=np.float64),1e-5,1-1e-5)
    return np.log(p)-np.log1p(-p)

def expit(v):
    v=np.clip(np.asarray(v,dtype=np.float64),-35,35)
    return 1/(1+np.exp(-v))

def feature_matrix(base, rod, selected, geom, kind):
    b=logit(base)
    d=np.clip(logit(rod)-b,-6,6)*selected
    if kind=="calibration":
        return b.reshape(-1,1)
    if kind=="R8_global":
        return np.column_stack((b,d,selected))
    if kind=="R8_contextual":
        distance=np.asarray(geom[:,0],dtype=np.float64)
        seq=np.asarray(geom[:,2],dtype=np.float64)
        ca=np.asarray(geom[:,1],dtype=np.float64)
        # Include interaction terms; R8 contribution is zero when gate rejects pair.
        return np.column_stack((
            b,d,selected,d*(distance-4.0),d*np.clip(seq,0,8),
            d*np.clip(ca,0,25)/10,
            d*np.asarray(geom[:,6]),d*np.asarray(geom[:,7]),
            d*np.minimum(np.asarray(geom[:,12])+np.asarray(geom[:,13]),30)/10,
        ))
    raise ValueError(kind)

def train_iteration9_validation():
    xx,yy,counts=[],[],{}
    for protein in TRAIN:
        for replica in (1,2,3):
            tid=f"atlas-{protein}-analysis-R{replica}"
            wp=win_build.build_win(tid)
            rp=rich_build.build_rich(tid)
            with np.load(wp) as w, np.load(rp) as r:
                li=int(np.flatnonzero(w["lags"]==10)[0])
                take=np.flatnonzero((~w["state"])&w["valid"][:,li])
                # Same per-protein 120000 cap as original run; first concatenate replicas.
                x=np.concatenate((w["X"][take],r["R"][take]),axis=1).astype(np.float32)
                y=w["Y"][take,li].astype(np.uint8)
                xx.append((protein,x,y))
        print("LOADED_SOURCE",protein,"rows",sum(len(x) for p,x,y in xx if p==protein),flush=True)
    xs,ys=[],[]
    for protein in TRAIN:
        parts=[(x,y) for p,x,y in xx if p==protein]
        X=np.concatenate([x for x,y in parts])
        Y=np.concatenate([y for x,y in parts])
        n=len(Y)
        ids=(np.arange(n) if n<=ITER9["cap"] else
             np.random.default_rng(ITER9["seed"]).choice(n,ITER9["cap"],replace=False))
        xs.append(X[ids]);ys.append(Y[ids])
        counts[protein]=int(len(ids))
    del xx
    x=np.concatenate(xs)
    y=np.concatenate(ys)
    print("FIT_ITER9_12_PROTEINS",len(y),int(y.sum()),flush=True)
    t=time.monotonic()
    clf=HistGradientBoostingClassifier(
        max_iter=ITER9["max_iter"],
        learning_rate=ITER9["lr"],
        max_leaf_nodes=ITER9["leaves"],
        min_samples_leaf=ITER9["min_leaf"],
        l2_regularization=ITER9["l2"],
        random_state=ITER9["seed"])
    clf.fit(x,y)
    print("VALID_ITER9_TRAINED",clf.n_iter_,"seconds",round(time.monotonic()-t,2),flush=True)
    return clf,counts

def validation_dataset():
    # This is the same 2qt4_A validation-origin subset as the earlier R8+trial38 experiment.
    d=data_source.load(VAL)
    m=data_source.matrix(d,"base_plus_rich")
    y=d["y"]
    rr=[]
    for replica in (1,2,3):
        tid=f"atlas-{VAL}-analysis-R{replica}"
        with np.load(data_source.win.build_win(tid)) as w:
            li=int(np.flatnonzero(w["lags"]==10)[0])
            keep=(~w["state"])&w["valid"][:,li]
            rr.append(np.full(int(keep.sum()),replica,np.int8))
    replica=np.concatenate(rr)
    assert len(replica)==len(y)==len(m)
    return dict(x=m,y=y,replica=replica,geom=d["base"])

def test_dataset(matched,r8):
    with np.load(matched) as f:
        d={k:f[k] for k in f.files}
    with np.load(r8) as f:
        r={k:f[k] for k in f.files}
    assert len(d["label"])==len(r["label"])==EXPECTED[0]
    assert int(d["label"].sum())==EXPECTED[1]
    # R8 raw release may have a different order; sort both by unique identity keys.
    rsort=np.lexsort((r["key"],r["origin"],r["replica"]))
    for k,other in (("replica","replica"),("origin","origin"),("pairkey","key"),("label","label")):
        assert np.array_equal(d[k],r[other][rsort]),"Prior R8 release row mismatch: "+k
    # Feature row keys are reconstructed independently, then compared to the released model rows.
    reg=Registry(Workspace(Path("atlas-ws/storage")))
    rep,origin,key,label,geom=[],[],[],[],[]
    for replica in (1,2,3):
        tid=f"atlas-{TEST}-analysis-R{replica}"
        with np.load(data_source.win.build_win(tid)) as w:
            li=int(np.flatnonzero(w["lags"]==10)[0])
            keep=(~w["state"])&w["valid"][:,li]
            n=len(reg.atoms(tid).to_pydict()["name"])
            donor=w["d_atom"][keep].astype(np.int64)
            acceptor=w["a_atom"][keep].astype(np.int64)
            key.append(np.minimum(donor,acceptor)*n+np.maximum(donor,acceptor))
            rep.append(np.full(int(keep.sum()),replica,np.int8))
            origin.append(w["origin"][keep].astype(np.int16))
            label.append(w["Y"][keep,li].astype(np.uint8))
            geom.append(w["X"][keep].astype(np.float32))
    test={k:np.concatenate(v) for k,v in dict(
        replica=rep,origin=origin,pairkey=key,label=label,geom=geom).items()}
    order=np.lexsort((test["pairkey"],test["origin"],test["replica"]))
    identities={k:bool(np.array_equal(test[k][order],d[k]))
                for k in ("replica","origin","pairkey","label")}
    if not all(identities.values()):
        raise ValueError("1mix_A evaluation row identities or labels did not match")
    assert d["Muse_iter9"].shape==(EXPECTED[0],)
    result=dict(
        base=d["Muse_iter9"],rod=d["R8_T3"],selected=r["selected"][rsort],
        geom=test["geom"][order],y=d["label"],replica=d["replica"])
    return result,identities

def fixed_predict(base,rod,selected,kind,weight):
    if kind=="arithmetic_retained":
        return np.where(selected,(1-weight)*base+weight*rod,base)
    if kind=="arithmetic_all":
        return (1-weight)*base+weight*rod
    if kind=="logit_retained":
        d=np.clip(logit(rod)-logit(base),-6,6)
        return expit(logit(base)+weight*d*selected)
    raise ValueError(kind)

def crossfit(model_kind,C,data):
    features=feature_matrix(data["base"],data["rod"],data["selected"],data["geom"],model_kind)
    p=np.zeros(len(data["y"]),dtype=np.float64)
    for replica in (1,2,3):
        train=(data["replica"]!=replica)
        test=~train
        clf=make_pipeline(StandardScaler(),LogisticRegression(
            C=C,max_iter=400,solver="lbfgs"))
        clf.fit(features[train],data["y"][train])
        p[test]=clf.predict_proba(features[test])[:,1]
    return p

def train_calibrator(kind,C,validation,test):
    xval=feature_matrix(validation["base"],validation["rod"],validation["selected"],validation["geom"],kind)
    xtest=feature_matrix(test["base"],test["rod"],test["selected"],test["geom"],kind)
    model=make_pipeline(StandardScaler(),LogisticRegression(
        C=C,max_iter=400,solver="lbfgs"))
    model.fit(xval,validation["y"])
    return model.predict_proba(xtest)[:,1]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--r8-checkpoints",type=Path,required=True)
    ap.add_argument("--matched-predictions",type=Path,required=True)
    ap.add_argument("--r8-row-predictions",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    def store(name,obj):
        (args.out/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n")
    print("CREATE_VALIDATION_ITER9",flush=True)
    val_model,train_counts=train_iteration9_validation()
    val=validation_dataset()
    val["base"]=val_model.predict_proba(val["x"])[:,1].astype(np.float32)
    del val_model
    print("RUN_FROZEN_R8_ON_VALIDATION",flush=True)
    val["rod"],val["selected"],yr8,diagnostics=original_hybrid.infer_r8(VAL,args.r8_checkpoints)
    if not np.array_equal(yr8,val["y"]):
        raise RuntimeError("R8 and iteration9 validation labels mismatch")
    test,matched=test_dataset(args.matched_predictions,args.r8_row_predictions)
    original=metric(test["y"],test["base"])
    assert abs(original["auc"]-0.9285940356918274)<1e-7
    assert abs(metric(test["y"],test["rod"])["auc"]-0.9028791880935766)<1e-7
    print("IDENTITIES_AND_BASELINE_VERIFIED",matched,original,flush=True)
    base_val=metric(val["y"],val["base"])
    records=[dict(round=1,kind="original_iteration9",validation=base_val,test=original)]
    store("partial.json",records)

    # Round 2: fixed contributions of original R8 T3 on the validation protein.
    fixed=[]
    for name in ("arithmetic_retained","arithmetic_all","logit_retained"):
        for weight in (0.0,0.02,0.05,0.1,0.15,0.2,0.35,0.5):
            prob=fixed_predict(val["base"],val["rod"],val["selected"],name,weight)
            fixed.append(dict(variant=name,weight=weight,validation=metric(val["y"],prob)))
    best_fixed=max(fixed,key=lambda q:(q["validation"]["auc"],-q["validation"]["logloss"]))
    fixed_test=fixed_predict(test["base"],test["rod"],test["selected"],best_fixed["variant"],best_fixed["weight"])
    records.append(dict(round=2,kind="fixed_R8_blend",
                        chosen={k:v for k,v in best_fixed.items() if k!="validation"},
                        validation=best_fixed["validation"],test=metric(test["y"],fixed_test)))
    store("fixed_sweep.json",fixed)
    store("partial.json",records)
    print("ROUND2_FIXED_BEST",records[-1],flush=True)

    # Round 3: group-held-out-by-replica correction, with no test labels used in fitting/selection.
    cv=[]
    for kind in ("calibration","R8_global","R8_contextual"):
        for C in (0.01,0.1,1.0):
            p=crossfit(kind,C,val)
            cv.append(dict(kind=kind,C=C,validation_cv=metric(val["y"],p)))
            print("VALID_CV",kind,C,cv[-1]["validation_cv"]["auc"],flush=True)
    store("cv_sweep.json",cv)
    baseline_control=max((x for x in cv if x["kind"]=="calibration"),
                         key=lambda q:(q["validation_cv"]["auc"],-q["validation_cv"]["logloss"]))
    best_rod=max((x for x in cv if x["kind"]!="calibration"),
                 key=lambda q:(q["validation_cv"]["auc"],-q["validation_cv"]["logloss"]))
    corrected_base=train_calibrator(baseline_control["kind"],baseline_control["C"],val,test)
    corrected_rod=train_calibrator(best_rod["kind"],best_rod["C"],val,test)
    records.append(dict(round=3,kind="replica_crossfit_R8_correction",
                        baseline_calibrator=baseline_control,
                        chosen_R8_calibrator=best_rod,
                        test_without_R8=metric(test["y"],corrected_base),
                        test_with_R8=metric(test["y"],corrected_rod)))
    store("partial.json",records)
    print("ROUND3_R8_CORRECTION",records[-1],flush=True)

    # Compare predeclared candidate methods using only the validation scores.
    candidates=[
      dict(name="original_iteration9",validation=base_val,test=original,pred=test["base"]),
      dict(name="fixed_R8_blend",validation=best_fixed["validation"],
           test=metric(test["y"],fixed_test),pred=fixed_test),
      dict(name="calibration_control",validation=baseline_control["validation_cv"],
           test=metric(test["y"],corrected_base),pred=corrected_base),
      dict(name="R8_crossfit_correction",validation=best_rod["validation_cv"],
           test=metric(test["y"],corrected_rod),pred=corrected_rod),
    ]
    # AUC first, prefer non-degraded calibration; all are selected on 2qt4_A only.
    eligible=[z for z in candidates if z["validation"]["brier"]<=base_val["brier"]+0.00015]
    if not eligible: eligible=[candidates[0]]
    chosen=max(eligible,key=lambda z:(z["validation"]["auc"],-z["validation"]["logloss"]))
    rows=[{k:v for k,v in c.items() if k!="pred"} for c in candidates]
    report=dict(
        status="completed",experiment="Muse documented iteration9 + frozen original R8 T3 refinement",
        run_type="real ATLAS trajectories, original frozen R8 predictions",
        validation_protein=VAL,test_protein=TEST,
        iteration9_parameters=ITER9,validation_training_counts=train_counts,
        validation_rows=len(val["y"]),test_rows=len(test["y"]),
        test_positive=int(test["y"].sum()),
        exact_test_identity_match=matched,
        original_R8_test=metric(test["y"],test["rod"]),
        validation_R8=metric(val["y"],val["rod"]),
        rounds=records,all_final_candidates=rows,
        chosen_by_validation=chosen["name"],
        chosen_test=chosen["test"],
        improvement_over_iteration9={
          metric_name:chosen["test"][metric_name]-original[metric_name]
          for metric_name in ("auc","brier","logloss","auprc")},
        controls={
          "original_iteration9_test_predictions_from":"GitHub run 44568425238 saved matched_predictions.npz",
          "original_R8_test_predictions_from":"GitHub run 44568425238 saved matched_predictions.npz",
          "R8_selected_mask_from":"GitHub run 44568425238 saved r8_matched_row_predictions.npz",
          "validation_iteration9_fit":"12 proteins excluding validation 2qt4_A; same 118 input features, 120000 max per protein and documented iteration9 hyperparameters",
          "validation_R8":"Original trained R8 gate and T3 reloaded, run on 2qt4_A; same validation rows as trial38 R8 hybrid study",
          "test_is_development_protein":True,
          "validation_2qt4_seen_in_original_test_iteration9_training":True,
          "scalar_box_historical_semantics":True,
        },
        caveats=[
          "Development protein 1mix_A was previously used during the campaign; not a pristine holdout.",
          "Validation trial9 fit excludes 2qt4_A, but the saved 13-protein final iteration9 model includes 2qt4_A.",
          "Validation uses every-20th-frame subset for 2qt4_A, while test 1mix_A uses all frame origins.",
          "The R8 checkpoint itself is frozen; this experiment improves the iteration9+R8 combination, not the internal R8 training.",
          "The original data pipeline retained the scalar x-box bug in some training proteins; 1mix_A labels are unaffected."
        ],
        seconds=round(time.monotonic()-START,2))
    store("iteration9_r8_refinement.json",report)
    np.savez_compressed(args.out/"iteration9_r8_refinement_predictions.npz",
        label=test["y"],replica=test["replica"],original_iteration9=test["base"],
        frozen_R8_T3=test["rod"],fixed=fixed_test,calibration_control=corrected_base,
        R8_crossfit=corrected_rod,selected_by_validation=chosen["pred"])
    lines=[
      "# Muse iteration 9 + original frozen R8 T3: three measured refinement rounds",
      "",
      "Validation is 2qt4_A. All 591,546 1mix_A evaluation candidates match by atom pair, frame, replica and label.",
      "The original Muse iteration9 output and original R8 T3 output are from the verified previous Actions run.",
      "",
      "| Variant | Validation AUC | Test AUC | Test Brier | Test Log Loss | Test AUPRC |",
      "|---|---:|---:|---:|---:|---:|"
    ]
    for c in candidates:
        m=c["test"]
        lines.append(f"| {c['name']} | {c['validation']['auc']:.6f} | {m['auc']:.6f} | {m['brier']:.6f} | {m['logloss']:.6f} | {m['auprc']:.6f} |")
    lines += [
      "",
      f"Selected by validation: **{chosen['name']}**.",
      "",
      "This is a combination/refinement experiment. It does not change the original R8 checkpoint.",
      "The 1mix_A protein is not a blind independent test.",
    ]
    (args.out/"iteration9_r8_refinement.md").write_text("\n".join(lines)+"\n")
    print("THREE_ROUNDS_COMPLETE",json.dumps(
        {c["name"]:c["test"] for c in candidates}),flush=True)

if __name__=="__main__":
    main()
