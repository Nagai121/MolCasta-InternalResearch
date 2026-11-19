"""Measured cause ablation: fixed 4 proteins, campaign features and R8 4 origins.

Factor A: four original R8 training origins per replica vs those plus
uniformly spread other origins on exactly the same four proteins.
Factor B: campaign's base14 vs base14+rich104 on exactly the same rows.
The evaluation is always the unchanged Muse 1mix_A 591546 rows.
No claim that the 13-protein campaign model is retrained here.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"code"))
sys.path.insert(0,str(Path(__file__).resolve().parent))

import ablation_win_build as win
import ablation_rich_build as rich

TRAIN=("1bgf_A","1ifg_A","1j8r_A","2b0a_A")
TEST=("1mix_A",)
ORIGINAL_ORIGINS=(49,79,299,449)
CFG={"max_iter":400,"learning_rate":.06,"max_leaf_nodes":63,
     "min_samples_leaf":20,"l2_regularization":0.0,
     "random_state":0,"early_stopping":False}
EXPECTED={"eval_rows":591546,"eval_positives":38993,"eval_origins":567}

def compute(y,p):
    p=np.clip(np.asarray(p,dtype=np.float64),1e-15,1-1e-15)
    y=np.asarray(y,dtype=np.uint8)
    return {"auc":float(roc_auc_score(y,p)),
            "brier":float(brier_score_loss(y,p)),
            "logloss":float(log_loss(y,p,labels=[0,1])),
            "n":int(len(y)),
            "positives":int(y.sum())}

def read_one(protein,replica):
    tid=f"atlas-{protein}-analysis-R{replica}"
    a=win.build_win(tid)
    b=rich.build_rich(tid)
    with np.load(a) as z, np.load(b) as zz:
        lag_idx=int(np.where(z["lags"]==10)[0][0])
        mask=(~z["state"]) & z["valid"][:,lag_idx]
        return (z["X"][mask].astype(np.float32),
                zz["R"][mask].astype(np.float32),
                z["Y"][mask,lag_idx].astype(np.uint8),
                z["origin"][mask].astype(np.int32))

def prepare():
    collection={}
    for protein in (*TRAIN,*TEST):
        chunks=[read_one(protein,r) for r in (1,2,3)]
        collection[protein]={k:np.concatenate([v[i] for v in chunks])
                             for i,k in enumerate(("base","rich","y","origin"))}
        d=collection[protein]
        if protein in TRAIN:
            allowed=set(ORIGINAL_ORIGINS)
            assert all(x in set(d["origin"]) for x in ORIGINAL_ORIGINS)
        print("PREPARED",protein,len(d["y"]),
              int(d["y"].sum()),"unique_origins",np.unique(d["origin"]).size,
              "base_dim",d["base"].shape[1],"rich_dim",d["rich"].shape[1],
              flush=True)
    test=collection["1mix_A"]
    observed={"eval_rows":len(test["y"]),
              "eval_positives":int(test["y"].sum()),
              "eval_origins":int(len(np.unique(test["origin"])))*3}
    assert observed==EXPECTED,(observed,EXPECTED)
    return collection

def feature_matrix(d,feature):
    if feature=="base14":return d["base"]
    if feature=="rich104":return d["rich"]
    if feature=="base_plus_rich":return np.concatenate([d["base"],d["rich"]],axis=1)
    raise ValueError(feature)

def train_and_test(data,feature,origins,cap):
    trainx=[];trainy=[];counts={}
    for protein in TRAIN:
        d=data[protein]
        if origins=="original_4":
            keep=np.isin(d["origin"],ORIGINAL_ORIGINS)
        else:
            keep=np.ones(len(d["y"]),bool)
        avail=np.flatnonzero(keep)
        if len(avail)>cap:
            avail=np.random.default_rng(0).choice(avail,cap,replace=False)
        counts[protein]=int(len(avail))
        trainx.append(feature_matrix(d,feature)[avail])
        trainy.append(d["y"][avail])
    xx=np.concatenate(trainx)
    yy=np.concatenate(trainy)
    print("TRAIN",feature,origins,cap,len(yy),
          "positive_rate",yy.mean(),flush=True)
    model=HistGradientBoostingClassifier(**CFG)
    start=time.monotonic()
    model.fit(xx,yy)
    xt=feature_matrix(data["1mix_A"],feature)
    pred=model.predict_proba(xt)[:,1]
    metrics=compute(data["1mix_A"]["y"],pred)
    del xt,xx,yy,model,pred
    print("RESULT",feature,origins,cap,metrics,
          "seconds",time.monotonic()-start,flush=True)
    return {"feature":feature,"origins":origins,"cap_per_protein":cap,
            "train_counts":counts,"n_train":sum(counts.values()),
            "metrics":metrics,
            "seconds":round(time.monotonic()-start,2)}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path("outputs"))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    begin=time.monotonic()
    data=prepare()
    settings=[
        ("base14","original_4",40000),
        ("base_plus_rich","original_4",40000),
        ("base14","uniform_plus_original",40000),
        ("base_plus_rich","uniform_plus_original",40000),
        ("rich104","uniform_plus_original",40000),
        ("base_plus_rich","uniform_plus_original",80000),
    ]
    results=[]
    for feature,origins,cap in settings:
        one=train_and_test(data,feature,origins,cap)
        results.append(one)
        (args.out/"feature_origin_ablation_partial.json").write_text(
            json.dumps({"done":len(results),"results":results},indent=2))
    lookup={(x["feature"],x["origins"],x["cap_per_protein"]):x for x in results}
    b4=lookup["base14","original_4",40000]["metrics"]["auc"]
    r4=lookup["base_plus_rich","original_4",40000]["metrics"]["auc"]
    bfull=lookup["base14","uniform_plus_original",40000]["metrics"]["auc"]
    rfull=lookup["base_plus_rich","uniform_plus_original",40000]["metrics"]["auc"]
    more=lookup["base_plus_rich","uniform_plus_original",80000]["metrics"]["auc"]
    effect={
        "features_at_original_4_origins_rich_minus_base":r4-b4,
        "features_at_broader_origins_rich_minus_base":rfull-bfull,
        "more_origins_with_base14":bfull-b4,
        "more_origins_with_rich118":rfull-r4,
        "cap_80k_minus_40k_with_rich118":more-rfull,
        "old_R8_T3_auc":.9028791880935766,
        "old_R8_CatBoost_auc":.906121769087663,
        "reported_campaign_GBM_13protein_auc":.9293,
        "remaining_gap_from_4_protein_rich118_40k_to_13_protein_reported":.9293-rfull
    }
    result={
        "experiment":"R8 accuracy gap: four-protein controlled feature x temporal origin ablation",
        "train_proteins":TRAIN,
        "eval_protein":"1mix_A",
        "eval_rows":len(data["1mix_A"]["y"]),
        "eval_positives":int(data["1mix_A"]["y"].sum()),
        "protocol":{
            "source":"same six-protein ATLAS MiniTopol A saved release; four-protein subset used",
            "training_origin_original_4":ORIGINAL_ORIGINS,
            "training_origin_broad":"original four plus every 20 frames from frame 49",
            "eval_origins_per_replica":189,
            "box_distance":"original campaign fixed x box scalar, to match 1mix_A campaign exactly",
            "sample_seed":0,
            "model":"scikit-learn HistGradientBoostingClassifier",
            "model_config":CFG,
            "feature_builder":"the campaign original win_build and rich_build with only training origin list adapted",
            "predictor_at_inference":"single structure, no realised trajectory history",
            "test_not_reselected":True
        },
        "results":results,
        "effects_AUC":effect,
        "wall_seconds":round(time.monotonic()-begin,2),
        "cautions":[
            "The old R8 CatBoost and ROD checkpoints used shared training over three phenomena and five horizons; the new GBMs are HB-formation 1ns specialists, so comparisons to R8 involve more than features alone.",
            "The new training-origin ablation uses selected time origins for the same four proteins; it is not the 13-protein test.",
            "The old campaign iteration 38 used a separately tuned classifier; the new fixed HGB configuration is not necessarily its exact hyperparameters.",
            "Some original campaign train labels had scalar-box distortions, but the evaluation 1mix_A is unaffected under the earlier audit; a separate corrected-data training test is still needed.",
            "All evaluation rows are correlated by protein, replica and time.",
            "This is an ablation study and does not choose MolCasta's design."
        ]}
    (args.out/"r8_gap_feature_origin_ablation.json").write_text(
        json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    lines=["# R8 vs campaign accuracy: 4-protein controlled feature and origin audit",
           "",
           "All models below use the same 1mix_A HB formation 1ns evaluation rows (591,546).",
           "Training proteins: same four as R8. HGB parameters fixed across arms.",
           "",
           "| Features | Training origins per replica | Cap/protein | AUC | Brier | Log Loss |",
           "|---|---|---:|---:|---:|---:|"]
    for r in results:
        m=r["metrics"]
        lines.append(f"| {r['feature']} | {r['origins']} | {r['cap_per_protein']:,} | "
                     f"{m['auc']:.5f} | {m['brier']:.5f} | {m['logloss']:.5f} |")
    lines+=["","## Controlled AUC differences",""]
    for key,val in effect.items():
        lines.append(f"- {key}: {val:+.6f}")
    lines+=["","## Limits","",*[f"- {x}" for x in result["cautions"]],""]
    (args.out/"r8_gap_feature_origin_ablation.md").write_text(
        "\n".join(lines),encoding="utf-8")
    print("ABLATION_COMPLETE",json.dumps(effect),flush=True)

if __name__=="__main__":
    main()
