"""Fixed-model same-test study of data diversity: 4 vs 13 ATLAS proteins.

Every condition uses the original campaign base14+rich104 static features,
a fixed GBM implementation and fixed evaluation on original 1mix_A rows.
13-protein capped-to-4-volume separates diversity from row-count effects.
"""
from __future__ import annotations
import argparse,json,sys,time
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score,brier_score_loss,log_loss

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"code"))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ablation_win_build as win
import ablation_rich_build as rich

SOURCE4=("1bgf_A","1ifg_A","1j8r_A","2b0a_A")
SOURCE13=("1bgf_A","1ifg_A","1j8r_A","1msc_A","1qw2_A","2b0a_A","2cg7_A",
          "2j6b_A","2qev_A","2qt4_A","2w0g_A","3hvv_A","5ydn_A")
PROTEINS=(*SOURCE13,"1mix_A")
CONF=dict(max_iter=400,learning_rate=.06,max_leaf_nodes=63,
          min_samples_leaf=20,l2_regularization=0.,
          random_state=0,early_stopping=False)

def metrics(y,p):
    y=y.astype(np.uint8)
    p=np.clip(p,1e-15,1-1e-15)
    return dict(auc=float(roc_auc_score(y,p)),
                brier=float(brier_score_loss(y,p)),
                logloss=float(log_loss(y,p,labels=[0,1])),
                n=int(len(y)),positive=int(y.sum()))

def load(protein):
    data=[]
    for r in (1,2,3):
        tid=f"atlas-{protein}-analysis-R{r}"
        wpath=win.build_win(tid)
        rpath=rich.build_rich(tid)
        with np.load(wpath) as a,np.load(rpath) as b:
            i=int(np.where(a["lags"]==10)[0][0])
            keep=(~a["state"]) & a["valid"][:,i]
            data.append((
                a["X"][keep].astype(np.float32),
                b["R"][keep].astype(np.float32),
                a["Y"][keep,i].astype(np.uint8)
            ))
    out={k:np.concatenate([x[i] for x in data],axis=0)
         for i,k in enumerate(("base","rich","y"))}
    print("LOADED",protein,"n",len(out["y"]),"pos",int(out["y"].sum()),
          flush=True)
    return out

def matrix(d,kind):
    if kind=="base14":return d["base"]
    if kind=="rich104":return d["rich"]
    if kind=="base_plus_rich":return np.concatenate([d["base"],d["rich"]],axis=1)
    raise ValueError(kind)

def fit(data,prots,kind,cap):
    features=[];labels=[];n={}
    for p in prots:
        d=data[p]
        k=len(d["y"])
        idx=(np.arange(k) if k<=cap else
             np.random.default_rng(0).choice(k,cap,replace=False))
        features.append(matrix(d,kind)[idx])
        labels.append(d["y"][idx])
        n[p]=int(len(idx))
    X=np.concatenate(features,axis=0)
    y=np.concatenate(labels,axis=0)
    assert len(y)>10000 and 0<y.sum()<len(y)
    print("TRAIN",len(prots),"proteins",kind,cap,
          "rows",len(y),"positive_rate",y.mean(),flush=True)
    t=time.monotonic()
    model=HistGradientBoostingClassifier(**CONF)
    model.fit(X,y)
    xt=matrix(data["1mix_A"],kind)
    scores=model.predict_proba(xt)[:,1]
    result={"source_proteins":prots,"feature":kind,"max_per_protein":cap,
            "train_counts":n,"train_total":len(y),"train_positive":int(y.sum()),
            "test":metrics(data["1mix_A"]["y"],scores),
            "train_eval_seconds":round(time.monotonic()-t,2)}
    print("RESULT",len(prots),kind,cap,result["test"],flush=True)
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path("output"))
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    t=time.monotonic()
    all_data={}
    for p in PROTEINS:
        all_data[p]=load(p)
    assert len(all_data["1mix_A"]["y"])==591546
    assert int(all_data["1mix_A"]["y"].sum())==38993
    tests=[
        ("4_proteins_40k",SOURCE4,"base_plus_rich",40000),
        ("13_proteins_equal_volume",SOURCE13,"base_plus_rich",12307),
        ("13_proteins_40k",SOURCE13,"base_plus_rich",40000),
        ("13_proteins_base14",SOURCE13,"base14",40000),
    ]
    out=[]
    for name,train,kind,cap in tests:
        res=fit(all_data,train,kind,cap)
        res["arm"]=name
        out.append(res)
        (args.out/"protein_diversity_partial.json").write_text(
            json.dumps({"completed":len(out),"results":out},
                       ensure_ascii=False,indent=2))
    k={z["arm"]:z["test"]["auc"] for z in out}
    effects={
        "data_diversity_13_equal_volume_minus_4_proteins":(
            k["13_proteins_equal_volume"]-k["4_proteins_40k"]),
        "sample_count_13_40k_minus_13_equal_volume":(
            k["13_proteins_40k"]-k["13_proteins_equal_volume"]),
        "rich_features_13_proteins_minus_base14":(
            k["13_proteins_40k"]-k["13_proteins_base14"]),
        "old_R8_T3":.9028791880935766,
        "old_R8_CatBoost":.906121769087663,
        "old_Muse_GBM_iter38":.9293
    }
    result={
        "study":"Fixed 14/118 campaign descriptor GBM on 4 vs 13 proteins",
        "test":"1mix_A HB formation 1ns",
        "rows":591546,"positive":38993,
        "source_4":SOURCE4,"source_13":SOURCE13,
        "configuration":CONF,
        "data":"ATLAS analysis original; MiniTopol converted A; scalar-box campaign label recreation",
        "training_origin_selection":"R8 4 original plus every 20th frame; 1mix_A all 189 origins/replica",
        "results":out,"effects":effects,
        "warnings":[
            "The R8 T3 is a neural relational model; a separate R8 CatBoost baseline controls much, but not all, model differences.",
            "The original Muse trial 38 used independently tuned HGB hyperparameters; compare our four new arms internally.",
            "The campaign's scalar x-box distance label bug may affect some of the 13 training proteins; the test 1mix_A remains unchanged.",
            "Equal total row cap distributes data evenly across all 13 proteins but is not identical to four-protein sampling geometry.",
            "Training-origin subsampling is uniform along each full ATLAS trajectory and documented; the original campaign had more origin frames.",
            "No independent pristine test protein is introduced."
        ],
        "seconds":round(time.monotonic()-t,2)}
    (args.out/"protein_diversity_ablation.json").write_text(
        json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    summary=["# R8 accuracy gap: 4-vs-13-protein diversity and sample-size experiment","",
             "All evaluation uses the exact original 591546 Muse 1mix_A HB-formation 1ns rows.",
             "Fixed HGB hyperparameters. Input representation base14+rich104 except one base-only arm.","",
             "| Arm | Source proteins | Features | N training | AUC | Brier | Log Loss |",
             "|---|---:|---|---:|---:|---:|---:|"]
    for z in out:
        m=z["test"]
        summary.append(
            f"| {z['arm']} | {len(z['source_proteins'])} | {z['feature']} | "
            f"{z['train_total']:,} | {m['auc']:.5f} | {m['brier']:.5f} | "
            f"{m['logloss']:.5f} |")
    summary+=["","## Measured differences",""]
    summary += [f"- {key}: {value:+.6f}" for key,value in effects.items()]
    summary+=["","## Limits",""]
    summary += [f"- {line}" for line in result["warnings"]]
    (args.out/"protein_diversity_ablation.md").write_text(
        "\n".join(summary)+"\n",encoding="utf-8")
    print("DIVERSITY_ABLATION_COMPLETE",json.dumps(effects),flush=True)

if __name__=="__main__":
    main()
