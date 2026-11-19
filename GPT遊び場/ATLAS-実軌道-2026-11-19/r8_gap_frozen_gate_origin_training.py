"""Controlled experiment on model training data, R8-frozen learned gate.

Train equal CatBoost models on the identical R8 descriptors and original
4 proteins, varying only HB-1ns training origin coverage. Keep evaluation
fixed to the original 591546 Muse campaign rows, matching (origin,pair).
"""
import argparse
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

import atlas_minitopol_models as exp
import rod_full_options_relation_loops as base
from r8_t0_t3_campaign_replay import (
    load_model, campaign_rows, update_snapshot,
    EXPECTED_N, EXPECTED_POS, EXPECTED_MISSING, EXPECTED_MISSING_POS,
    measured)
TRAIN=("1bgf_A","1ifg_A","1j8r_A","2b0a_A")
TEST="1mix_A"
ORIGINAL=(49,79,299,449)
SEED=20261119
CATBOOST=dict(iterations=450,depth=7,learning_rate=.045,
              l2_leaf_reg=9,thread_count=2,random_seed=0,verbose=False)

def trajectories(protein,replica):
    tid=f"atlas-{protein}-analysis-R{replica}"
    blocks=list(exp.REG.blocks(tid,chunk_frames=128))
    pos=np.concatenate([b.positions for b in blocks],axis=0)
    box=np.concatenate([b.box for b in blocks],axis=0)
    del blocks
    s=base.make_snapshots(protein,replica)[0]
    residue_first=np.unique(s.atom_res,return_index=True)[1]
    ca=s.atom_ca[residue_first]
    return tid,pos,box,s,ca

def construct_graphs(gate,gm,gs):
    grouped={"original_4":[],"uniform_plus_original":[]}
    records={"original_4":[],"uniform_plus_original":[]}
    for protein in TRAIN:
        for r in (1,2,3):
            tid,pos,boxes,s,ca=trajectories(protein,r)
            selected=sorted(set(ORIGINAL) |
                            set(range(49,len(pos)-10,20)))
            for t in selected:
                update_snapshot(s,t,pos,boxes,ca)
                graph,audit=base.gate_all(s,0,10,gate,gm,gs,topk=2400,
                                          hybrid_fraction=.20)
                if graph is None:
                    continue
                grouped["uniform_plus_original"].append(graph)
                records["uniform_plus_original"].append({
                    "protein":protein,"replica":r,"frame":t,
                    "rows":int(len(graph.y)), "positive":int(graph.y.sum()),
                    "full_physical":audit["initially_unformed_physical"],
                    "full_events":audit["formation_events_in_physical_space"]})
                if t in ORIGINAL:
                    grouped["original_4"].append(graph)
                    records["original_4"].append({
                        "protein":protein,"replica":r,"frame":t,
                        "rows":int(len(graph.y)),"positive":int(graph.y.sum()),
                        "full_physical":audit["initially_unformed_physical"],
                        "full_events":audit["formation_events_in_physical_space"]})
            print("LOADED_TRAIN",tid,len(selected),flush=True)
            del s,pos,boxes,ca
            gc.collect()
    return grouped,records

def train(graphs,label):
    X=np.concatenate([g.x for g in graphs],axis=0)
    y=np.concatenate([g.y for g in graphs],axis=0)
    assert len(y)>10000 and y.sum()>100
    print("FIT",label,len(y),"positives",int(y.sum()),
          "graphs",len(graphs),flush=True)
    model=CatBoostClassifier(**CATBOOST)
    now=time.monotonic()
    model.fit(X,y)
    print("FIT_FINISHED",label,round(time.monotonic()-now,2),flush=True)
    return model,{"training_rows":int(len(y)),"positives":int(y.sum()),
                  "graphs":len(graphs),"seconds":round(time.monotonic()-now,2)}

def evaluate_models(models,gate,gm,gs):
    labels=[];foundflags=[];preds={k:[] for k in models}
    records=[]
    for replica in (1,2,3):
        tid,pos,boxes,s,ca=trajectories(TEST,replica)
        _,ds,acs=exp.atom_layout(tid)
        da=np.asarray([x[0] for x in ds],np.int32)
        aa=np.asarray([x[0] for x in acs],np.int32)
        dr=np.asarray([x[1] for x in ds],np.int32)
        ar=np.asarray([x[1] for x in acs],np.int32)
        for t in range(49,len(pos)-10,5):
            update_snapshot(s,t,pos,boxes,ca)
            g,_=base.gate_all(s,0,10,gate,gm,gs,2400,hybrid_fraction=.2)
            key,y=campaign_rows(pos,boxes,da,aa,dr,ar,t)
            selected=g.i.astype(np.int64)*s.n+g.j.astype(np.int64)
            ix=np.searchsorted(selected,key)
            mask=ix<len(selected)
            mask[mask]&=selected[ix[mask]]==key[mask]
            labels.append(y);foundflags.append(mask)
            for label,model in models.items():
                a=model.predict_proba(g.x)[:,1]
                p=np.zeros(len(y),np.float32)
                p[mask]=a[ix[mask]]
                preds[label].append(p)
            records.append({"replica":replica,"origin":t,"rows":len(y),
                            "positives":int(y.sum()),
                            "discarded":int((~mask).sum()),
                            "discarded_positives":int(y[~mask].sum())})
        print("TEST_REPLICA_DONE",replica,flush=True)
        del s,pos,boxes,ca
        gc.collect()
    y=np.concatenate(labels);m=np.concatenate(foundflags)
    counts={"rows":len(y),"positives":int(y.sum()),
            "discarded_rows":int((~m).sum()),
            "discarded_positives":int(y[~m].sum()),
            "origins":len(records)}
    expected={"rows":EXPECTED_N,"positives":EXPECTED_POS,
              "discarded_rows":EXPECTED_MISSING,
              "discarded_positives":EXPECTED_MISSING_POS,
              "origins":567}
    assert counts==expected,(counts,expected)
    return {"counts":counts,"metrics":{
        name:{
            "full_rows_zero_discarded":measured(y,np.concatenate(p)),
            "retained_rows_only":measured(y[m],np.concatenate(p)[m])
        } for name,p in preds.items()},"per_origin":records}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--checkpoints",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    tic=time.monotonic()
    base.ORIGINS=(49,)
    base.USE_CONTEXT=True
    gate,gm,gs=load_model(args.checkpoints/"ROD_full_stage1_gate.pt","gate")
    original=CatBoostClassifier()
    original.load_model(str(args.checkpoints/"ROD_full_CatBoost.cbm"))
    data,records=construct_graphs(gate,gm,gs)
    models={"R8_original_multitask_CatBoost":original}
    train_info={}
    for key in ("original_4","uniform_plus_original"):
        model,info=train(data[key],key)
        models["HB_only_"+key]=model
        train_info[key]=info
        model.save_model(str(args.out/("catboost_"+key+".cbm")))
    del data
    gc.collect()
    comparison=evaluate_models(models,gate,gm,gs)
    baseline=comparison["metrics"]["R8_original_multitask_CatBoost"]["full_rows_zero_discarded"]
    assert abs(baseline["auc"]-0.906121769087663)<1e-6,baseline
    effects={
        "HB_only_original4_minus_R8_multitask_CatBoost_auc":(
            comparison["metrics"]["HB_only_original_4"]["full_rows_zero_discarded"]["auc"]
            -baseline["auc"]),
        "HB_only_more_origins_minus_HB_only_original4_auc":(
            comparison["metrics"]["HB_only_uniform_plus_original"]["full_rows_zero_discarded"]["auc"]
            -comparison["metrics"]["HB_only_original_4"]["full_rows_zero_discarded"]["auc"]),
        "R8_T3_auc_reference":.9028791880935766,
        "Muse_13protein_GBM_auc_reference":.9293
    }
    result={
        "experiment":"R8 gap: frozen gate and descriptors, training-origin ablation",
        "same_training_proteins":TRAIN,
        "same_R8_gate_and_features":True,
        "same_CatBoost_hyperparameters":CATBOOST,
        "original_four_origins":ORIGINAL,
        "broader_origins":"same four plus all origins every 20 frames from 49",
        "same_evaluation_population":True,
        "training_samples":train_info,
        "eval":{k:v for k,v in comparison.items() if k!="per_origin"},
        "effects":effects,
        "references":{
            "R8_original_T3":.9028791880935766,
            "R8_original_CatBoost":.906121769087663,
            "Muse_13protein_GBM":.9293
        },
        "limitations":[
            "Specializing to HB-formation 1 ns instead of pooled multi-task learning is a separate factor; compare the two specialized arms to isolate temporal coverage.",
            "Extra origins are from the same 4 proteins and 3 replicas; temporal autocorrelation is retained.",
            "The gate remains the original R8 frozen four-protein model; no end-to-end gate retraining is done.",
            "The new labels originate from correct 3D box; campaign evaluation on 1mix_A matches exactly.",
            "The experiment cannot by itself isolate the effect of 13 vs 4 proteins."
        ],
        "wall_seconds":round(time.monotonic()-tic,2)
    }
    (args.out/"origin_training_control.json").write_text(
        json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    (args.out/"origin_training_test_counts.json").write_text(
        json.dumps(comparison["per_origin"],ensure_ascii=False,indent=2)+"\n")
    (args.out/"origin_training_training_graphs.json").write_text(
        json.dumps(records,ensure_ascii=False,indent=2)+"\n")
    print("ORIGIN_TRAINING_COMPLETE",json.dumps(effects),flush=True)

if __name__=="__main__":
    main()
