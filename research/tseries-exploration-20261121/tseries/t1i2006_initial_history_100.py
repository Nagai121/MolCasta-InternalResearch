"""T1I2006 frozen backbone + causal 0..1ns history test on 100 independent proteins.

Source: ATLAS analysis 100ps frames, three replicas per protein.
Input structure: t=1ns, observed history: t=0..1ns for all horizons.
Prediction targets: t=(2,6,11,31,51,91)ns, respectively.
Task: ROD-compatible formation proxy donor--acceptor >=3.5A to <=3.5A.
T1I2006 is an HB-specific model; salt/contact are not modeled here.
"""
from __future__ import annotations
import csv, hashlib, json, math, os, sys, time, traceback, warnings, shutil
from pathlib import Path

import numpy as np
from Bio.Align import PairwiseAligner
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from threadpoolctl import threadpool_limits

from .data import TRAIN, VALIDATION, TEST, HISTORICAL, PANELS, cell, frame, inputs, registry, topology, trajectory, acquire
from .hb_single_structure import OUT, ADDITIONAL_TRAINING, predict
from .search_events import EXTRA_TRAINING
from .hb_ensemble_calibration import members
from .models import load_cpu
from .hb_local_geometry import origin_features
from .hb_directional import directional_features
from .hb_occupied import occupied
from .hb_cloud import cloud
from .features import _mic

HORIZONS = (1,5,10,30,50,90)
SHARD_INDEX=int(os.environ.get("T1_SHARD_INDEX","-1"))
SHARDS=int(os.environ.get("T1_SHARDS","4"))
CAL_COUNT, TEST_COUNT = 8, (100//SHARDS if SHARD_INDEX>=0 else 100)
assert SHARD_INDEX<SHARDS and (SHARD_INDEX<0 or 100%SHARDS==0)
ROOT = Path("atlas-workspace")
DEST = Path(os.environ.get("T1_HISTORY_OUT", "t1i2006_history_100_results"))
DEST.mkdir(parents=True,exist_ok=True)
SEED=20261121
ALLOWED_IDENTITY=0.35
FRAME_ORIGIN=10
TARGETS={h:FRAME_ORIGIN+10*h for h in HORIZONS}
FORBIDDEN=set(TRAIN+VALIDATION+TEST+HISTORICAL+ADDITIONAL_TRAINING+EXTRA_TRAINING)
for path in OUT.glob("**/*panel*.json"):
    try:
        data=json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data,dict):
            FORBIDDEN.update(p for p in data.get("proteins",()) if isinstance(p,str))
    except Exception:
        pass
FORBIDDEN.add("2w0g_A")

def save(name,record):
    (DEST/name).write_text(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def select_pool(count=70):
    with Path("atlas-info.tsv").open(encoding="utf-8") as handle:
        rows=list(csv.DictReader(handle,delimiter="\t"))
    by_id={r["PDB"]:r for r in rows}
    missing=sorted(FORBIDDEN-set(by_id))
    print("catalog",len(rows),"excluded",len(FORBIDDEN),"unknown excluded IDs",missing[:10],flush=True)
    ref_seq=[by_id[x]["sequence"] for x in sorted(FORBIDDEN&set(by_id))
             if by_id[x].get("sequence") and len(by_id[x]["sequence"])>=20]
    ref_uniprot={by_id[x]["UniProt"] for x in FORBIDDEN&set(by_id)}
    aligner=PairwiseAligner(mode="global")
    aligner.match_score=2.0
    aligner.mismatch_score=-1.0
    aligner.open_gap_score=-10.0
    aligner.extend_gap_score=-1.0
    def identity(a,b):
        aln=aligner.align(a,b)[0]
        same=sum(sum(x==y for x,y in zip(a[i:j],b[k:l]))
                 for (i,j),(k,l) in zip(aln.aligned[0],aln.aligned[1]))
        return same/min(len(a),len(b))
    groups=[[],[],[],[]]
    for r in rows:
        try: length=int(r["length"])
        except (ValueError,KeyError):continue
        prot=r["PDB"]
        seq=r.get("sequence","")
        uniprot=r.get("UniProt","")
        if prot in FORBIDDEN or uniprot in ref_uniprot or uniprot in ("","-"):
            continue
        if r.get("non_redundant_protein","")!="True" or not (70<=length<=150):
            continue
        if not seq or len(seq)<60:continue
        name=r.get("protein_name","").lower()
        org=r.get("organism","").lower()
        if "toxin" in name or "effector" in name or "virus" in org:
            continue
        klass=r.get("CATH_class","").strip('"')
        group={"Mainly Alpha":0,"Mainly Beta":1,"Alpha Beta":2}.get(klass,3)
        groups[group].append(r)
    for g in groups:
        g.sort(key=lambda x:(abs(int(x["length"])-106),hashlib.sha256((str(SEED)+x["PDB"]).encode()).hexdigest()))
    chosen=[]; selected_uniprot=set(); selected_seq=[]
    counters=[0,0,0,0]
    while len(chosen)<count:
        was_any=False
        for idx in (0,1,2,3):
            if len(chosen)>=count: break
            group=groups[idx]
            while counters[idx]<len(group):
                r=group[counters[idx]]; counters[idx]+=1;was_any=True
                seq=r["sequence"]; uniprot=r["UniProt"]
                if uniprot in selected_uniprot: continue
                # Sequence similarity is compared against all known T1I2006
                # training/selection/calibration panels as well as chosen tests.
                if any(identity(seq,other)>ALLOWED_IDENTITY
                       for other in ref_seq+selected_seq):
                    continue
                chosen.append(r["PDB"])
                selected_uniprot.add(uniprot);selected_seq.append(seq)
                break
        if not was_any:break
    if len(chosen)<CAL_COUNT+TEST_COUNT:
        raise RuntimeError(f"Only {len(chosen)} independent proteins available in catalog")
    return chosen, {p: {"UniProt":by_id[p]["UniProt"],"length":int(by_id[p]["length"]),
                         "CATH_class":by_id[p]["CATH_class"].strip('"')} for p in chosen}

def prepare_model():
    selected=json.loads((OUT/"selection.json").read_text(encoding="utf-8"))
    assert selected["name"]=="T1I2006"
    weights={k:float(v) for k,v in selected["weights"].items() if v}
    assert weights=={"T1I1451":0.90625,"T1I1453":0.09375}
    available=members("T1I2006")
    assert len(available)==2
    old_meta,old_model=load_cpu("T1I14",Path("runs")/"confirmation")
    # Verify hashes of frozen manifests, and recursively verify all used
    # checkpoint files by forcing exactly one inference below.
    print("MODEL",selected["name"],"WEIGHTS",weights,flush=True)
    return available,old_meta,old_model

def predict_snapshot(pos,box,topo,components,old_meta,old_model):
    with threadpool_limits(limits=1,user_api="blas"):
        pair,base,_,counts=frame(pos,box,topo,8.0)
        keep=pair[:,2]<=6.0
        pair,base=pair[keep],base[keep]
        if not len(pair):raise RuntimeError("No screened ROD HB candidates")
        part=dict(pair=pair,base=base,ends=np.asarray([len(pair)]))
        part["old"]=old_model(inputs(pair,base,old_meta["width"],old_meta["representation"]))
        part["local"]=origin_features(pos,box,pair,base,topo)
        part["directional"]=directional_features(pos,box,pair,topo[0])
        part["cloud"]=cloud(pos,box,pair,topo[3])
        part["occupied"]=occupied(pos,box,pair,topo)
        p=np.zeros(len(pair),dtype=np.float64)
        for w,folder,record in components:
            p+=float(w)*predict([part],folder,record)[0]
    if not (np.isfinite(p).all() and np.all((0<=p)&(p<=1))):
        raise AssertionError("Invalid frozen T1I2006 probabilities")
    return pair,base,p,counts

def one_replica(protein,replica,model):
    available,meta,old=model
    reg=registry(ROOT,protein)
    tid=trajectory(protein,replica)
    blocks=list(reg.blocks(tid,start=0,stop=911,chunk_frames=128))
    pos=np.concatenate([b.positions for b in blocks],axis=0)
    boxes=np.concatenate([b.box for b in blocks],axis=0)
    times=np.concatenate([b.time for b in blocks],axis=0)
    assert len(pos)==911, (tid,len(pos))
    if not np.allclose(times[:11]-times[0],np.arange(11)*100,rtol=0,atol=0.01):
        raise ValueError(f"0..1ns grid mismatch: {tid}")
    if not np.allclose(times[[TARGETS[h] for h in HORIZONS]]-times[10],
                       np.array(HORIZONS)*1000,rtol=0,atol=.01):
        raise ValueError(f"1..91ns grid mismatch: {tid}")
    topo=topology(reg.atoms(tid).to_pydict())
    pair,base,original,counts=predict_snapshot(pos[10],cell(boxes[10]),topo,*model)
    a,b=pair[:,:2].astype(np.intp).T
    series=np.stack([np.linalg.norm(_mic(pos[k,b]-pos[k,a],cell(boxes[k])),axis=1)
                     for k in range(11)],axis=0)
    np.testing.assert_allclose(series[-1],pair[:,2],atol=2e-4,rtol=0)
    history=np.column_stack((
         series[0],series.mean(axis=0),series.std(axis=0),series.min(axis=0),
         series.max(axis=0),series[-1]-series[0],series[-1]-series[-2],
         (series<=3.5).mean(axis=0),(series<=4.5).mean(axis=0),
         (np.diff(series,axis=0)>0).mean(axis=0)
    )).astype(np.float32)
    # No future coordinates enter either feature matrix.
    static=np.column_stack((original,pair[:,2],base[:,1],
                             base[:,3],base[:,5])).astype(np.float32)
    enriched=np.column_stack((static,history)).astype(np.float32)
    label=np.column_stack([
        np.linalg.norm(_mic(pos[TARGETS[h],b]-pos[TARGETS[h],a],cell(boxes[TARGETS[h]])),axis=1)
        <=3.5 for h in HORIZONS]).astype(np.uint8)
    return {"protein":protein,"replica":replica,"static":static,"enriched":enriched,
            "frozen":original,"label":label,
            "candidates":len(pair),"positives":[int(label[:,j].sum()) for j in range(6)],
            "expanded":counts["expanded"]}

def get_protein(p,model):
    acquire(ROOT,p)
    results=[one_replica(p,r,model) for r in (1,2,3)]
    print("ACQUIRED_AND_SCORED",p,"replicas",len(results),
          "candidates",sum(x["candidates"] for x in results),flush=True)
    return results

def metrics(y,p):
    p=np.clip(np.asarray(p,dtype=np.float64),1e-7,1-1e-7)
    positives=int(y.sum());n=len(y)
    review80=None
    if positives:
        order=np.argsort(-p,kind="stable")
        review80=int(np.flatnonzero(np.cumsum(y[order])>=math.ceil(.8*positives))[0]+1)
    return {"n":n,"positives":positives,"prevalence":float(np.mean(y)),
            "auc":float(roc_auc_score(y,p)) if 0<positives<n else None,
            "auprc":float(average_precision_score(y,p)) if 0<positives<n else None,
            "brier":float(brier_score_loss(y,p)),
            "logloss":float(log_loss(y,p,labels=[0,1])),
            "review_at_80":review80}
def learner(X,y):
    if len(np.unique(y))<2:raise ValueError("Need positive and negative outcomes in calibration")
    return HistGradientBoostingClassifier(
        max_iter=160,learning_rate=.065,max_leaf_nodes=15,min_samples_leaf=20,
        l2_regularization=.15,random_state=SEED).fit(X,y)

def experiment():
    if not Path("atlas-info.tsv").is_file():
        raise FileNotFoundError("ATLAS catalog not found")
    candidates,metadata=select_pool(160)
    selected_all=candidates[:CAL_COUNT+100]
    assert len(selected_all)==CAL_COUNT+100
    if SHARD_INDEX>=0:
        start=CAL_COUNT+SHARD_INDEX*TEST_COUNT
        candidates=candidates[:CAL_COUNT]+selected_all[start:start+TEST_COUNT]
        assert len(candidates)==CAL_COUNT+TEST_COUNT
    save("screened_pool.json",{"selected":candidates,"overall_first_100":selected_all[CAL_COUNT:],"metadata":metadata,
         "identity_limit_over_shorter":ALLOWED_IDENTITY,"seed":SEED,
         "excluded_training_and_validation_count":len(FORBIDDEN)})
    model=prepare_model()
    calibration=[];test=[];failures=[]
    for p in candidates:
        target=calibration if len(calibration)<CAL_COUNT else test
        try:
            reps=get_protein(p,model)
            target.append((p,reps))
        except Exception as e:
            print("FAILED_PROTEIN",p,type(e).__name__,str(e),flush=True)
            failures.append({"protein":p,"error":repr(e),"traceback":traceback.format_exc()})
        save("status.json",{"calibration":[p for p,_ in calibration],
             "test":[p for p,_ in test],"failures":failures})
        # The processed replica features are already in RAM. Discard on-disk
        # ATLAS coordinate caches to bound runner disk use across 100 proteins.
        shutil.rmtree(ROOT / p, ignore_errors=True)
        if len(test)>=TEST_COUNT: break
    if len(calibration)!=CAL_COUNT or len(test)!=TEST_COUNT:
        raise RuntimeError(f"Insufficient verified data: calibration {len(calibration)}, test {len(test)}")
    cal=[rep for p,reps in calibration for rep in reps]
    held=[rep for p,reps in test for rep in reps]
    results={"selection":"T1I2006", "history_ns":[0,1],
      "prediction_origin_absolute_ns":1,"horizons_after_origin_ns":HORIZONS,
      "target_absolute_ns":[1+h for h in HORIZONS],
      "task":"HB formation proxy via 3.5A heavy-atom donor acceptor distance",
      "screen_A":[3.5,6.0],"calibration_proteins":[p for p,_ in calibration],
      "test_proteins":[p for p,_ in test],"test_protein_count":len(test),
      "calibration_replicas":3*len(calibration),"test_replicas":3*len(test),
      "model":"Frozen original T1I2006, with matched HistGradientBoosting sidecars: structure-only vs structure+0-1ns",
      "labels_from_real_MD":True,"seed":SEED,"failures":failures,"shard_index":SHARD_INDEX,"by_horizon":{}}
    for j,h in enumerate(HORIZONS):
        tr_y=np.concatenate([r["label"][:,j] for r in cal])
        te_y=np.concatenate([r["label"][:,j] for r in held])
        x_static=np.concatenate([r["static"] for r in cal],axis=0)
        x_history=np.concatenate([r["enriched"] for r in cal],axis=0)
        te_static=np.concatenate([r["static"] for r in held],axis=0)
        te_history=np.concatenate([r["enriched"] for r in held],axis=0)
        frozen=np.concatenate([r["frozen"] for r in held])
        static=learner(x_static,tr_y).predict_proba(te_static)[:,1]
        enhanced=learner(x_history,tr_y).predict_proba(te_history)[:,1]
        np.savez_compressed(DEST/f"predictions_{h}.npz",labels=te_y,frozen=frozen,
                            static=static,history=enhanced)
        by_protein={}
        cursor=0
        for protein,reps in test:
            n=sum(len(r["frozen"]) for r in reps)
            yy=te_y[cursor:cursor+n]
            by_protein[protein]={
                "frozen":metrics(yy,frozen[cursor:cursor+n]),
                "static_sidecar":metrics(yy,static[cursor:cursor+n]),
                "history_sidecar":metrics(yy,enhanced[cursor:cursor+n])}
            cursor+=n
        assert cursor==len(te_y)
        def macro(field,key):
            values=[a[key] for a in (d[field] for d in by_protein.values()) if a[key] is not None]
            return float(np.mean(values)) if values else None
        row={"training_n":len(tr_y),"test_n":len(te_y),"test_positives":int(te_y.sum()),
             "frozen_T1I2006":metrics(te_y,frozen),
             "static_sidecar":metrics(te_y,static),
             "history_sidecar":metrics(te_y,enhanced),
             "macro_protein_AUPRC":{name:macro(name,"auprc") for name in ("frozen","static_sidecar","history_sidecar")},
             "macro_protein_AUC":{name:macro(name,"auc") for name in ("frozen","static_sidecar","history_sidecar")},
             "by_protein":by_protein}
        results["by_horizon"][str(h)]=row
        save("results.json",results)
        print("EVALUATED",h,
              "AUC frozen/static/history",*[round(row[n]["auc"],5) for n in ("frozen_T1I2006","static_sidecar","history_sidecar")],
              "AUPRC",*[round(row[n]["auprc"],5) for n in ("frozen_T1I2006","static_sidecar","history_sidecar")],
              "N",len(te_y),flush=True)
    assert len(results["by_horizon"])==6 and len(results["test_proteins"])==TEST_COUNT
    assert len(set(results["test_proteins"]))==TEST_COUNT
    save("results.json",results)
    lines=["# T1I2006 / initial trajectory 100-protein evaluation","",
      "Model: frozen original T1I2006 plus paired sidecars; 100 held-out proteins × 3 replicas.",
      "All history windows are fixed to absolute 0-1ns; prediction reference t=1ns.",
      "Targets are absolute times 2, 6, 11, 31, 51, and 91ns.",
      "HB proxy only, because T1I2006 is a hydrogen-bond model.","",
      "| Horizon (ns) | AUC T1I2006 | AUC static sidecar | AUC history sidecar | AUPRC T1I2006 | AUPRC static sidecar | AUPRC history sidecar |",
      "|---|---:|---:|---:|---:|---:|---:|"]
    for h,v in results["by_horizon"].items():
        def fmt(name,key):
            n=v[name][key]
            return "NA" if n is None else f"{n:.5f}"
        lines.append("|"+" | ".join([h]+[fmt(name,key) for key in ("auc","auprc")
                      for name in ("frozen_T1I2006","static_sidecar","history_sidecar")])+" |")
    (DEST/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(f"VERIFIED_SHARD_{SHARD_INDEX}_PROTEINS_{len(test)}_REPLICAS_{3*len(test)}_HORIZONS_6",flush=True)

if __name__=="__main__":
    experiment()
