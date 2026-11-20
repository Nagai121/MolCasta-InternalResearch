"""Three actual measured sequential T1_02 refinement loops on real ATLAS data.

Run loop 1: diverse regularized full-6A relational learners.
Run loop 2: new second-order atom-competition/geometry interaction features.
Run loop 3: stochastic/deeper relation learner and protein-held-out ensemble.

Each loop trains on 12 source proteins, selects model and blending weights
using only 2qt4_A; then fits the selected relational learner on all 13 source
proteins and runs a full 591546-row 1mix_A test. The same test protein MUST
NEVER affect selection. Every completed loop archives metrics, probabilities,
model and validation configuration. Trial38 and T1_02 historical probabilities
are immutable references. No future coordinates in input.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import math
import sys
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,log_loss
from minitopol import Workspace
from minitopol.registry import Registry

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"code"))
import t1_02_full6a_graphboost as base

BEGIN=time.monotonic()
SEED=20261120
TARGET=.9292065891959389
BASELINE=.9296977332955867
T102=.9298987738361636
EXPECTED_N=591546
EXPECTED_POS=38993
REL_COLS=(
    "pair_advantage_distance_D","pair_advantage_distance_A",
    "competitor_geomean_count","competitor_count_multiplicative",
    "competitor_density_mean","competitor_density_difference",
    "relative_score_to_best_D","relative_score_to_best_A",
    "score_mass_ratio_D","score_mass_ratio_A",
    "two_hop_mass_difference","two_hop_mass_ratio",
    "log_d_count_x_score","log_a_count_x_score",
    "geometric_rivalry","endpoint_mean_proximity",
    "prox_times_rivalry","dist_times_rivalry",
    "packing_x_density","packing_y_density",
    "nonlinear_angular_dist","nonlinear_donor_acc_geometry",
    "competitor_information","competition_risk",
)
assert len(REL_COLS)==24
D=142+len(REL_COLS)
VALIDATION_WEIGHTS=(0.1,0.2,0.3,0.4,0.5,0.65,0.8,1.0)

def checksum(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for piece in iter(lambda:f.read(1<<20),b""):h.update(piece)
    return h.hexdigest()


def metrics(y,p):
    pp=np.clip(np.asarray(p,dtype=np.float32),1e-15,1-1e-15)
    yy=np.asarray(y,dtype=np.uint8)
    return {
        "auc":float(roc_auc_score(yy,pp)),
        "auprc":float(average_precision_score(yy,pp)),
        "brier":float(brier_score_loss(yy,pp)),
        "logloss":float(log_loss(yy,pp,labels=[0,1])),
        "n":int(len(yy)),
        "positive":int(yy.sum()),
    }


def enriched_features(X):
    """Origin-only relation interactions over ALL eligible 6A options.

    Base columns 118:142 already aggregate a full graph of donor/acceptor
    alternatives (not gate-selected). This block adds higher-order
    competition and geometry interactions without any target information.
    """
    z=np.asarray(X,dtype=np.float32)
    assert z.shape[1]==142
    g=z[:,118:].astype(np.float64)
    eps=1e-5
    distance=np.maximum(z[:,0].astype(np.float64),eps)
    prox=np.exp(np.clip((3.5-distance)/.95,-20,0))
    d_count=np.expm1(g[:,0]);a_count=np.expm1(g[:,1])
    mass_d=np.expm1(g[:,4]);mass_a=np.expm1(g[:,5])
    best_d=g[:,8];best_a=g[:,9]
    mean_d=g[:,11];mean_a=g[:,12]
    max_d=g[:,13];max_a=g[:,14]
    advantage_d=distance-best_d;advantage_a=distance-best_a
    c_d=g[:,18];c_a=g[:,19]
    first_mass=np.expm1(g[:,21]);second_mass=np.expm1(g[:,22])
    ratio=(mass_d+eps)/(mass_a+eps)
    rival=1-np.sqrt(np.clip(c_d*c_a,0,1))
    burial_d=np.maximum(z[:,12].astype(np.float64),0)
    burial_a=np.maximum(z[:,13].astype(np.float64),0)
    angle_d=z[:,7].astype(np.float64)
    angle_a=z[:,6].astype(np.float64)
    fields=[
        advantage_d,advantage_a,
        np.sqrt((d_count+1)*(a_count+1)),
        np.log1p(d_count*a_count),
        .5*(mass_d/(d_count+eps)+mass_a/(a_count+eps)),
        np.abs(mass_d/(d_count+eps)-mass_a/(a_count+eps)),
        prox/(max_d+eps),prox/(max_a+eps),
        mass_d/(mass_d+prox+eps),mass_a/(mass_a+prox+eps),
        np.log1p(np.abs(first_mass-second_mass)),
        (second_mass+eps)/(first_mass+eps),
        np.log1p(d_count)*prox,np.log1p(a_count)*prox,
        rival*.5*(1+np.abs(advantage_d-advantage_a)),
        .5*(max_d+max_a),
        rival*prox,rival*distance,
        np.log1p(burial_d)*np.log1p(d_count+1),
        np.log1p(burial_a)*np.log1p(a_count+1),
        angle_a*angle_d/distance,
        (angle_a+angle_d)*prox,
        np.log1p(d_count+a_count)*(1-c_d*c_a),
        rival*(.5*(mean_d+mean_a)-distance),
    ]
    extra=np.column_stack(fields).astype(np.float32)
    assert extra.shape==(len(z),len(REL_COLS))
    assert np.isfinite(extra).all()
    return np.concatenate((z,extra),axis=1)


def model_config(label):
    configurations={
        # Loop 1: capacity and regularization, original 142 graph columns
        "R1_tiny":dict(num_leaves=23,min_child_samples=30,learning_rate=.048,
                       reg_lambda=1.0,feature_fraction=.88,max_depth=-1),
        "R1_dense":dict(num_leaves=47,min_child_samples=85,learning_rate=.028,
                        reg_lambda=6.0,feature_fraction=.9,max_depth=-1),
        # Loop 2: 166 columns with second-order relation interactions
        "R2_sparse":dict(num_leaves=31,min_child_samples=90,learning_rate=.035,
                         reg_lambda=3.0,feature_fraction=.84,max_depth=-1),
        "R2_wide":dict(num_leaves=63,min_child_samples=135,learning_rate=.028,
                       reg_lambda=8.0,feature_fraction=.9,max_depth=-1),
        # Loop 3: structural diversity / stochastic feature search
        "R3_small":dict(num_leaves=15,min_child_samples=35,learning_rate=.05,
                        reg_lambda=2.0,feature_fraction=.8,max_depth=-1),
        "R3_deep":dict(num_leaves=95,min_child_samples=150,learning_rate=.025,
                       reg_lambda=12.0,feature_fraction=.82,
                       feature_fraction_bynode=.8,max_depth=-1),
    }
    d=configurations[label]
    return lgb.LGBMClassifier(
        objective="binary",metric="auc",verbosity=-1,n_jobs=2,
        random_state=SEED+len(label),subsample_for_bin=250000,
        n_estimators=1700,**d)


def mix_components(p_map,weights):
    assert weights and set(weights).issubset(p_map)
    assert sum(weights.values())>0
    result=np.zeros(len(next(iter(p_map.values()))),dtype=np.float64)
    for name,w in weights.items():
        assert name in p_map
        result+=float(w)*np.asarray(p_map[name],dtype=np.float64)
    result/=sum(weights.values())
    return result.astype(np.float32)


def choose(ys,valid_predictions,baseline_name="base",required_new=()):
    """Constrained <=3-component validation-only ensemble selection.

    No 1mix_A targets or probabilities enter this function. Final selection
    among rounds occurs on the same protein holdout 2qt4_A.
    """
    names=[n for n in valid_predictions if n!=baseline_name]
    proposals=[({baseline_name:1.},)]
    for name in names:
        for w in VALIDATION_WEIGHTS:
            proposals.append(({baseline_name:1-w,name:w},))
    for u,v in itertools.combinations(names,2):
        for wa in (.15,.3,.45):
            for wb in (.15,.3,.45):
                if wa+wb>.85:continue
                proposals.append(({baseline_name:1-wa-wb,u:wa,v:wb},))
    selected=None
    outcomes=[]
    for (weights,) in proposals:
        if required_new and not any(weights.get(n,0)>0 for n in required_new):
            continue
        p=mix_components(valid_predictions,weights)
        m=metrics(ys,p)
        o={"weights":weights,"validation":m}
        outcomes.append(o)
        key=(m["auc"],-m["brier"],-m["logloss"])
        if selected is None or key>selected[0]:
            selected=(key,o)
    outcomes.sort(key=lambda x:(
        x["validation"]["auc"],-x["validation"]["brier"]),reverse=True)
    return selected[1],outcomes[:8],len(outcomes)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--prior",type=Path,required=True)
    ap.add_argument("--trial38",type=Path,required=True)
    ap.add_argument("--t102",type=Path,required=True)
    ap.add_argument("--t102-checkpoint",type=Path,required=True)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    out=args.out
    with np.load(args.prior) as r:
        prior={k:r[k].copy() for k in ("label","replica","origin","pairkey","L127_mid")}
    with np.load(args.trial38) as r:
        trial={k:r[k].copy() for k in ("label","replica","origin","pairkey","Trial38_retrained")}
    with np.load(args.t102) as r:
        old={k:r[k].copy() for k in ("label","replica","origin","pairkey","selected_T1_02")}
    for k in ("label","replica","origin","pairkey"):
        assert np.array_equal(prior[k],trial[k]) and np.array_equal(prior[k],old[k]),k
    assert len(prior["label"])==EXPECTED_N
    assert int(prior["label"].sum())==EXPECTED_POS
    references={
        "trial38":metrics(prior["label"],trial["Trial38_retrained"]),
        "L127":metrics(prior["label"],prior["L127_mid"]),
        "T1_02_original":metrics(prior["label"],old["selected_T1_02"]),
    }
    assert abs(references["trial38"]["auc"]-TARGET)<2e-7
    assert abs(references["L127"]["auc"]-BASELINE)<2e-7
    assert abs(references["T1_02_original"]["auc"]-T102)<2e-7

    report={
        "status":"running",
        "name":"T1_02 three sequential measured refinement loops",
        "test_protein":"1mix_A","validation_protein":"2qt4_A",
        "training_proteins":list(base.PROTEINS),
        "target":"1ns hydrogen-bond formation, 3.5A<current distance<=6A, complete eligible population",
        "test_rows":EXPECTED_N,"test_positive":EXPECTED_POS,
        "comparison":references,
        "old_T1_02_checkpoint_sha256":checksum(args.t102_checkpoint),
        "feat_orig":142,"feat_second_order":D,
        "extra_relation_descriptors":list(REL_COLS),
        "training_cap_each_protein":base.MAX_PER_PROTEIN,
        "phases":[
            {"loop":1,"hypothesis":"change boosted tree capacity and regularization while retaining original all-6A graph features","status":"not_started"},
            {"loop":2,"hypothesis":"enrich shared-endpoint candidate competition through second-order relation interactions","status":"not_started"},
            {"loop":3,"hypothesis":"model diversity with shallow and wider boosted relation learners and validation-only 3-way ensembles","status":"not_started"},
        ],
        "strict_candidate_identity":None,
        "selection_rule":"validation 2qt4_A only; AUC then Brier then LogLoss; test never selects model or blend weights",
        "caveats":[
            "Three algorithmic rounds refine the T1_02 *experimental* GraphBoost head; they do not approve ROD canonical mathematics.",
            "All modeled candidates remain the complete 3.5-6A population, never a learned top-K subset.",
            "1mix_A was previously used for algorithm development; this is a development benchmark not blind generalization.",
            "Historically recorded trial38 retrained checkpoint is used as the frozen reference, not the lost original Muse estimator.",
            "Selecting the best test score across three measured rounds would bias reporting; selection is validation-only and all rounds are reported.",
            "Ensemble stage uses fixed validation-protein-only weights; no target-protein labels are fed to the learner.",
            "The current 118 feature archive contains geometry and rich descriptors from the initial structure; its 50-frame window features are NOT part of this 118-dimensional input.",
        ],
    }
    def persist():
        report["elapsed_seconds"]=round(time.monotonic()-BEGIN,2)
        (out/"t1_02_three_loops.json").write_text(
            json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    persist()

    # Load source proteins once, use 12-protein fits and separate 13-protein
    # refits throughout all three loops.
    reg=Registry(Workspace(Path("atlas-ws/storage")))
    parts=[]
    valX=valY=None
    for prot in base.PROTEINS:
        d=base.load_protein(prot,reg,for_validation=(prot==base.VALID))
        if prot==base.VALID:
            valX=d["valX"];valY=d["valY"]
        parts.append((prot,d["X"],d["y"]))
        print("TRAIN_SOURCE",prot,len(d["y"]),int(d["y"].sum()),flush=True)
        del d
        gc.collect()
    test=base.load_protein(base.TEST,reg,for_test=True)
    identity={k:bool(np.array_equal(test[k if k!="label" else "y"],prior[k]))
              for k in ("label","replica","origin","pairkey")}
    assert all(identity.values()),identity
    assert test["X"].shape==(EXPECTED_N,142)
    assert len(valY)==95237 and valY.sum()==4718
    report["strict_candidate_identity"]=identity
    report["train_rows_12"]=int(sum(len(y) for n,x,y in parts if n!=base.VALID))
    report["train_rows_13"]=int(sum(len(y) for n,x,y in parts))
    persist()

    x13=np.concatenate([x for n,x,y in parts],axis=0)
    y13=np.concatenate([y for n,x,y in parts],axis=0)
    x12=np.concatenate([x for n,x,y in parts if n!=base.VALID],axis=0)
    y12=np.concatenate([y for n,x,y in parts if n!=base.VALID],axis=0)
    del parts
    gc.collect()
    assert x13.shape==(1560000,142)
    assert x12.shape[1]==142

    # Baseline: held-out validation predictions from 12-source original model.
    baseline=base.baseline_l127(586)
    baseline.fit(x12[:,:118],y12)
    p_base_val=baseline.predict_proba(valX[:,:118])[:,1].astype(np.float32)
    report["heldout_baseline_validation"]=metrics(valY,p_base_val)
    print("PROTEIN_HOLDOUT_BASE",report["heldout_baseline_validation"],flush=True)
    del baseline
    gc.collect()

    # All graph feature refinements happen deterministically before R2.
    transformed={}
    valid_preds={"base":p_base_val}
    test_preds={
        "base":prior["L127_mid"],
        "T1_02_original":old["selected_T1_02"],
    }
    reference_test=metrics(test["y"],test_preds["T1_02_original"])
    assert abs(reference_test["auc"]-T102)<2e-7
    selected_loop_compositions={}

    for phase in report["phases"]:
        i=phase["loop"]
        phase["status"]="running"
        phase["start_elapsed_seconds"]=round(time.monotonic()-BEGIN,1)
        persist()
        if i==1:
            feature_set="original_graph_142"
            train12=x12;train13=x13
            valid=valX;testing=test["X"]
            candidates=("R1_tiny","R1_dense")
        else:
            if not transformed:
                print("SECOND_ORDER_GRAPH_FEATURES_START",flush=True)
                transformed["x12"]=enriched_features(x12)
                del x12
                gc.collect()
                transformed["x13"]=enriched_features(x13)
                del x13
                gc.collect()
                transformed["val"]=enriched_features(valX)
                del valX
                transformed["test"]=enriched_features(test["X"])
                del test["X"]
                gc.collect()
                assert transformed["x12"].shape[1]==D
                print("SECOND_ORDER_GRAPH_FEATURES_READY",flush=True)
            feature_set="enriched_graph_166"
            train12=transformed["x12"];train13=transformed["x13"]
            valid=transformed["val"];testing=transformed["test"]
            if i==2:
                # Free original 142-column copies after converting all source,
                # validation and test rows; retain immutable labels and keys.
                x12=x13=valX=None
                test["X"]=None
                gc.collect()
            candidates=(("R2_sparse","R2_wide") if i==2
                        else ("R3_small","R3_deep"))
        phase["feature_set"]=feature_set
        phase["candidates"]=[]
        val_by_candidate={}
        iteration_count={}
        for name in candidates:
            classifier=model_config(name)
            start=time.monotonic()
            classifier.fit(train12,y12,eval_set=[(valid,valY)],callbacks=[
                lgb.early_stopping(95,first_metric_only=True,verbose=False)])
            best_iteration=int(classifier.best_iteration_)
            val_p=classifier.predict_proba(valid)[:,1].astype(np.float32)
            assert 10<=best_iteration<=1700
            val_by_candidate[name]=val_p
            iteration_count[name]=best_iteration
            phase["candidates"].append({
                "name":name,"best_iteration":best_iteration,
                "validation":metrics(valY,val_p),
                "fit_seconds":round(time.monotonic()-start,1)
            })
            print("LOOP_VALIDATION",i,name,best_iteration,phase["candidates"][-1]["validation"],flush=True)
            del classifier
            gc.collect()
            persist()

        # Compare new learner AND blends with previous validation winners.
        available={**valid_preds,**val_by_candidate}
        # Require a nonzero new learner component, even if it is weaker than
        # the historical baseline. Three REAL refinement attempts are measured.
        selection,top,evaluated=choose(valY,available,required_new=candidates)
        phase["validation_selection"]={
            "best":selection,"top_eight":top,
            "number_of_validation_blends":evaluated}
        phase["comparison_holdout_AUC_change_from_previous"] = (
            selection["validation"]["auc"]-
            metrics(valY,mix_components(valid_preds,selected_loop_compositions[i-1]))["auc"]
            if i>1 else
            selection["validation"]["auc"]-report["heldout_baseline_validation"]["auc"])
        print("LOOP_SELECTED",i,selection,flush=True)
        persist()

        # Full source refit only for chosen NEW component from the current
        # round. Earlier selected loop full models remain frozen and reusable.
        new_names=[n for n in selection["weights"] if n in candidates]
        assert new_names,"Selected model did not include actual loop learner"
        for name in new_names:
            classifier=model_config(name)
            classifier.set_params(n_estimators=iteration_count[name])
            start=time.monotonic()
            classifier.fit(train13,y13)
            checkpoint=out/f"{name}.joblib"
            joblib.dump(classifier,checkpoint,compress=3)
            reload=joblib.load(checkpoint)
            assert np.allclose(reload.predict_proba(testing[:300])[:,1],
                               classifier.predict_proba(testing[:300])[:,1],
                               atol=1e-7,rtol=1e-6)
            test_p=classifier.predict_proba(testing)[:,1].astype(np.float32)
            test_preds[name]=test_p
            valid_preds[name]=val_by_candidate[name]
            phase.setdefault("trained_new_models",[]).append({
                "name":name,"fit_seconds":round(time.monotonic()-start,1),
                "checkpoint":checkpoint.name,"sha256":checksum(checkpoint),
                "reload_verified":True,
                "test":metrics(test["y"],test_p),
            })
            del classifier,reload
            gc.collect()
            persist()

        # Previous stage valid_preds contains only all-source checkpoint
        # families originally selected using protein-held-out validation.
        selected_p=mix_components(test_preds,selection["weights"])
        phase["test"]=metrics(test["y"],selected_p)
        phase["improvement_over_trial38_auc"]=phase["test"]["auc"]-report["comparison"]["trial38"]["auc"]
        phase["improvement_over_T1_02_auc"]=phase["test"]["auc"]-reference_test["auc"]
        phase["improvement_over_previous_stage_auc"]=(
            phase["test"]["auc"]-report["phases"][i-2]["test"]["auc"]
            if i>1 else phase["test"]["auc"]-reference_test["auc"])
        phase["status"]="completed"
        phase["finish_elapsed_seconds"]=round(time.monotonic()-BEGIN,1)
        selected_loop_compositions[i]=selection["weights"]
        np.savez_compressed(
            out/f"round_{i}_predictions.npz",
            label=test["y"],replica=test["replica"],
            origin=test["origin"],pairkey=test["pairkey"],
            prediction=selected_p,
            Trial38_retrained=trial["Trial38_retrained"],
            T1_02_original=old["selected_T1_02"])
        print("REFINEMENT_LOOP_DONE",i,phase["test"],flush=True)
        persist()
        del train12,train13,valid,testing
        gc.collect()

    assert len(report["phases"])==3
    assert all(p["status"]=="completed" for p in report["phases"])
    # Select only using protein-held-out validation, never best 1mix_A.
    candidates=[
        {"name":"original_T1_02","auc":None,
         "test":reference_test,"selection_basis":"original T1_02 checkpoint"},
    ]
    for ph in report["phases"]:
        candidates.append({"name":f"loop_{ph['loop']}",
                           "auc":ph["validation_selection"]["best"]["validation"]["auc"],
                           "test":ph["test"]})
    valid_best=max((x for x in candidates if x["auc"] is not None),
                   key=lambda x:x["auc"])
    report["best_refinement_by_holdout_validation"]=valid_best
    report["status"]="completed"
    persist()
    lines=[
        "# Three real T1_02 improvement rounds compared on exact 591546 test candidates",
        "",
        "Selected family/ensemble and weights in every round using only held-out 2qt4_A.",
        "The target 1mix_A is an established developmental benchmark, not a clean blind test.",
        "",
        "| Candidate | Holdout-validation AUC | 1mix_A AUC | AUPRC | Brier | Log Loss |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name,v,va in [
        ("Muse trial38",report["comparison"]["trial38"],None),
        ("Original L127",report["comparison"]["L127"],None),
        ("Starting T1_02",reference_test,None),
    ]+[(f"Loop {ph['loop']}",ph["test"],
         ph["validation_selection"]["best"]["validation"]["auc"]) for ph in report["phases"]]:
        s=("" if va is None else f"{va:.6f}")
        lines.append(f"| {name} | {s} | {v['auc']:.6f} | {v['auprc']:.6f} | {v['brier']:.6f} | {v['logloss']:.6f} |")
    lines += ["",f"Best refinement according to heldout 2qt4_A: {valid_best['name']}.",
              "Each loop has full 1mix_A probabilities, trained checkpoint(s), and identity checks.",
              "These three rounds retain the full 3.5–6A initially-unformed candidate set and report every loop, including failed improvements.",
              "This is a T1_02 GraphBoost ROD experimental refinement, not a complete formal ROD mathematics decision."]
    (out/"t1_02_three_loops.md").write_text("\n".join(lines)+"\n")
    print("THREE_REFINEMENT_LOOPS_COMPLETED",json.dumps(
        {f"R{p['loop']}":p["test"]["auc"] for p in report["phases"]}),flush=True)

if __name__=="__main__":
    main()
