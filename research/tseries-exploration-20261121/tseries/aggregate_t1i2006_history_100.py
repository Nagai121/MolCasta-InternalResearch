"""Merge four held-out 25-protein shards into exact micro- and protein-macro statistics."""
import csv, json, math, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss,log_loss

ROOT=Path(sys.argv[1]) if len(sys.argv)>1 else Path("collected")
OUT=Path(sys.argv[2]) if len(sys.argv)>2 else Path("t1i2006_history_100_results")
OUT.mkdir(parents=True,exist_ok=True)
HORIZONS=(1,5,10,30,50,90)
MODELS=("frozen","static_sidecar","history_sidecar")
COLUMNS=("frozen","static","history")
r=[]
pool=[]
for i in range(4):
    path=ROOT/f"t1i2006-shard-{i}"
    d=json.loads((path/"results.json").read_text())
    selected=json.loads((path/"screened_pool.json").read_text())
    assert d["selection"]=="T1I2006" and d["shard_index"]==i and d["history_ns"]==[0,1]
    assert d["calibration_replicas"]==24 and d["test_replicas"]==75
    assert d["test_protein_count"]==25
    assert list(d["by_horizon"])==list(map(str,HORIZONS))
    assert len(d["test_proteins"])==25
    assert selected["selected"][:8]==d["calibration_proteins"]
    assert selected["selected"][8:]==d["test_proteins"]
    assert selected["overall_first_100"][25*i:25*(i+1)]==d["test_proteins"]
    pool.append(selected["overall_first_100"])
    r.append((path,d))
assert all(x==pool[0] for x in pool)
assert len(set(pool[0]))==100
calibration=r[0][1]["calibration_proteins"]
assert all(x[1]["calibration_proteins"]==calibration for x in r)
proteins=[p for _,d in r for p in d["test_proteins"]]
assert len(proteins)==100 and len(set(proteins))==100 and not set(proteins)&set(calibration)

def metrics(y,p):
    y=np.asarray(y,dtype=np.uint8);p=np.asarray(p,dtype=np.float64)
    p=np.clip(p,1e-7,1-1e-7)
    n=len(y); positives=int(y.sum())
    review80=None
    if positives:
        order=np.argsort(-p,kind="stable")
        review80=int(np.flatnonzero(np.cumsum(y[order])>=math.ceil(.8*positives))[0]+1)
    return dict(n=n,positives=positives,prevalence=float(y.mean()),
        auc=float(roc_auc_score(y,p)) if 0<positives<n else None,
        auprc=float(average_precision_score(y,p)) if 0<positives<n else None,
        brier=float(brier_score_loss(y,p)),logloss=float(log_loss(y,p,labels=[0,1])),
        review_at_80=review80)

def mean(values):
    valid=[x for x in values if x is not None]
    return float(np.mean(valid)) if valid else None

rng=np.random.default_rng(20261121)
results={"selection":"T1I2006","history_ns":[0,1],
         "horizons_after_origin_ns":list(HORIZONS),
         "target_absolute_ns":[2,6,11,31,51,91],
         "task":"heavy atom donor-acceptor hydrogen bond formation proxy 3.5 A",
         "calibration_proteins":calibration,
         "test_proteins":proteins,
         "test_protein_count":100,"test_replicas":300,
         "source_runs":4,"frozen_original_model":True,
         "sidecars":"HistGradientBoosting: static-only vs static+0..1ns trajectory, identical eight calibration proteins",
         "by_horizon":{}}
table=[]
for h in HORIZONS:
    arrays={k:[] for k in ("labels","frozen","static","history")}
    individual={}
    for path,d in r:
        with np.load(path/f"predictions_{h}.npz") as z:
            for k in arrays:arrays[k].append(z[k])
        row=d["by_horizon"][str(h)]
        assert len(arrays["labels"][-1])==row["test_n"]
        assert int(arrays["labels"][-1].sum())==row["test_positives"]
        for p,item in row["by_protein"].items():
            assert p not in individual
            individual[p]=item
    assert set(individual)==set(proteins)
    flat={k:np.concatenate(v) for k,v in arrays.items()}
    assert len(set(len(x) for x in flat.values()))==1
    np.savez_compressed(OUT/f"predictions_{h}ns.npz",**flat)
    global_metrics={model:metrics(flat["labels"],flat[col]) for model,col in zip(MODELS,COLUMNS)}
    per_protein={p:individual[p] for p in proteins}
    macro={metric:{model:mean([per_protein[p][model][metric] for p in proteins])
                         for model in MODELS}
                 for metric in ("auc","auprc","brier","logloss")}
    improvements={}
    for metric in ("auc","auprc","brier","logloss"):
        diffs=np.asarray([per_protein[p]["history_sidecar"][metric]-per_protein[p]["static_sidecar"][metric]
                          if per_protein[p]["history_sidecar"][metric] is not None
                          and per_protein[p]["static_sidecar"][metric] is not None else np.nan for p in proteins])
        if metric in ("brier","logloss"):diffs=-diffs
        diffs=diffs[np.isfinite(diffs)]
        if not len(diffs):continue
        batch=diffs[rng.integers(0,len(diffs),size=(3000,len(diffs)))].mean(axis=1)
        improvements[metric]={"better_proteins":int((diffs>0).sum()),
                              "equal_proteins":int((diffs==0).sum()),
                              "evaluated_proteins":int(len(diffs)),
                              "mean_gain":float(np.mean(diffs)),
                              "macro_gain_95percent_bootstrap_CI":[float(x) for x in np.quantile(batch,[.025,.975])]}
    result={"test_n":len(flat["labels"]),"test_positives":int(flat["labels"].sum()),
            "micro":global_metrics,"macro":macro,"improvement_vs_static":improvements,
            "by_protein":per_protein}
    results["by_horizon"][str(h)]=result
    row=[h,len(flat["labels"]),int(flat["labels"].sum()),
         *[global_metrics[k]["auc"] for k in MODELS],
         *[global_metrics[k]["auprc"] for k in MODELS],
         improvements["auc"]["better_proteins"], improvements["auprc"]["better_proteins"]]
    table.append(row)
    print("AGGREGATED",h,"ns","N",result["test_n"],"positives",result["test_positives"],
          "AUC",[round(global_metrics[k]["auc"],6) for k in MODELS],
          "AUPRC",[round(global_metrics[k]["auprc"],6) for k in MODELS],flush=True)
assert all(results["by_horizon"][str(h)]["test_n"]>0 for h in HORIZONS)
(OUT/"results_100.json").write_text(json.dumps(results,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
hdr=["horizon_ns","test_n","test_positives","auc_T1I2006","auc_structure_sidecar",
     "auc_initial_history_sidecar","auprc_T1I2006","auprc_structure_sidecar",
     "auprc_initial_history_sidecar","n_proteins_auc_improved","n_proteins_auprc_improved"]
with (OUT/"summary.csv").open("w",newline="") as fh:
    w=csv.writer(fh);w.writerow(hdr);w.writerows(table)
def f(v):return "NA" if v is None else f"{v:.5f}"
lines=["# T1I2006 initial trajectory: 100-protein independent test","",
       "Data: 100 distinct held-out proteins, 300 ATLAS real-MD replicas; eight separate calibration proteins.",
       "Origin: absolute 1ns. Observed history fixed to 0..1ns for every horizon.",
       "Targets: absolute 2/6/11/31/51/91ns. Frozen original T1I2006 plus paired sidecars.",
       "Phenomenon: donor-acceptor heavy atom contact proxy for H-bond formation (distance <=3.5 A).","",
       "| Horizon (ns) | N candidates | AUC T1I2006 | AUC static | AUC initial trajectory | AUPRC T1I2006 | AUPRC static | AUPRC initial trajectory | Proteins with AUC gain | Proteins with AUPRC gain |",
       "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
for h,n,pos,af,as_,ah,pf,ps,ph,impa,impp in table:
    lines.append(f"| {h} | {n} | {f(af)} | {f(as_)} | {f(ah)} | {f(pf)} | {f(ps)} | {f(ph)} | {impa}/100 | {impp}/100 |")
lines.extend(["",
     "Confidence intervals are paired, protein-level 3000-replicate bootstrap estimates on macro gains.",
     "Detailed per-protein results and all raw candidate predictions are provided in JSON/NPZ."])
(OUT/"summary.md").write_text("\n".join(lines)+"\n")
print("VERIFIED_100_DISTINCT_HELDOUT_PROTEINS_300_REPLICAS_6_HORIZONS",flush=True)
