"""Three measured refinement cycles: Muse trial38 HGB + frozen, original R8 ROD.
All selection is on protein 2qt4_A; 1mix_A is NEVER used to select variants.
Training reproduces campaign095 single-frame 14+104 descriptor semantics,
with 40k per protein, historical GBM parameters, and actual ATLAS trajectories.
Original R8 weights are loaded from the verified release; NO proxy ROD.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"GPT遊び場/ATLAS-実軌道-2026-11-19"))
import r8_gap_protein_diversity_ablation as data_source
import r8_t0_t3_campaign_replay as replay
import rod_full_options_relation_loops as r8
from atlas_minitopol_models import REG

TRAIN=list(data_source.SOURCE13)
VAL="2qt4_A"
TEST="1mix_A"
CONFIG=dict(max_iter=1500,learning_rate=.02,max_leaf_nodes=127,
            min_samples_leaf=60,l2_regularization=0.,random_state=0)
torch.set_num_threads(2)

def metrics(y,p):
    y=np.asarray(y,dtype=np.uint8)
    p=np.clip(np.asarray(p,dtype=np.float64),1e-15,1-1e-15)
    return dict(auc=float(roc_auc_score(y,p)),
                brier=float(brier_score_loss(y,p)),
                logloss=float(log_loss(y,p,labels=[0,1])),
                rows=int(len(y)),positives=int(y.sum()))

def fit_gbm(data,excluded):
    pieces=[];ys=[];counts={}
    for protein in TRAIN:
        if protein in excluded:continue
        d=data[protein]
        n=len(d["y"]); k=min(n,40000)
        idx=np.arange(n) if k==n else np.random.default_rng(0).choice(n,k,replace=False)
        pieces.append(data_source.matrix(d,"base_plus_rich")[idx])
        ys.append(d["y"][idx])
        counts[protein]=int(k)
    x=np.concatenate(pieces);y=np.concatenate(ys)
    model=HistGradientBoostingClassifier(**CONFIG)
    tic=time.monotonic()
    model.fit(x,y)
    print("GBM_FIT",len(y),"positives",int(y.sum()),"seconds",time.monotonic()-tic,flush=True)
    return model,counts

def infer_r8(protein,checkpoints):
    """Score source-cache rows, matched by replica, origin and undirected atom pair."""
    gate,gm,gs=replay.load_model(checkpoints/"ROD_full_stage1_gate.pt","gate")
    models={"T3":replay.load_model(checkpoints/"ROD_full_T3.pt","T3")}
    r8.ORIGINS=(49,)
    r8.USE_CONTEXT=True
    ps=[];ms=[];ys=[];report=[]
    for replica in (1,2,3):
        tid=f"atlas-{protein}-analysis-R{replica}"
        with np.load(data_source.win.build_win(tid)) as z:
            li=int(np.where(z["lags"]==10)[0][0])
            keep=(~z["state"]) & z["valid"][:,li]
            origins=z["origin"][keep]
            da=z["d_atom"][keep]
            aa=z["a_atom"][keep]
            labels=z["Y"][keep,li].astype(np.uint8)
        blocks=list(REG.blocks(tid,chunk_frames=128))
        pos=np.concatenate([b.positions for b in blocks],axis=0)
        boxes=np.concatenate([b.box for b in blocks],axis=0)
        del blocks
        snapshots=r8.make_snapshots(protein,replica)
        assert len(snapshots)==1
        s=snapshots[0]
        residue_first=np.unique(s.atom_res,return_index=True)[1]
        ca=s.atom_ca[residue_first]
        output=np.zeros(len(labels),dtype=np.float32)
        found_all=np.zeros(len(labels),dtype=bool)
        unique,starts,counts=np.unique(origins,return_index=True,return_counts=True)
        assert int(counts.sum())==len(labels)
        for t,start,count in zip(unique,starts,counts):
            t=int(t);start=int(start);count=int(count)
            assert np.all(origins[start:start+count]==t)
            replay.update_snapshot(s,t,pos,boxes,ca)
            graph,gstats=r8.gate_all(s,0,10,gate,gm,gs,topk=2400,hybrid_fraction=.2)
            assert graph is not None
            pred=replay.predict_on_graph(s,graph,models)["T3"]
            selected=graph.i.astype(np.int64)*s.n+graph.j
            assert np.all(selected[:-1] < selected[1:])
            key=np.minimum(da[start:start+count],aa[start:start+count]).astype(np.int64)*s.n+np.maximum(da[start:start+count],aa[start:start+count])
            idx=np.searchsorted(selected,key)
            match=(idx<len(selected))
            match[match] &= (selected[idx[match]]==key[match])
            output[start:start+count][match]=pred[idx[match]]
            found_all[start:start+count]=match
            if t==49 or t%200==49:
                print("R8_ORIGIN",protein,replica,t,"matched",int(match.sum()),"rows",count,flush=True)
        print("R8_REPLICA",protein,replica,len(labels),"discarded",int((~found_all).sum()),flush=True)
        ps.append(output);ms.append(found_all);ys.append(labels)
        report.append(dict(protein=protein,replica=replica,origins=len(unique),
                           rows=int(len(labels)),discarded=int((~found_all).sum()),
                           positives=int(labels.sum()),discarded_positives=int(labels[~found_all].sum())))
    return np.concatenate(ps),np.concatenate(ms),np.concatenate(ys),report

def fusion(base,rod,mask,weight,mode,upper=None):
    active=np.ones(len(base),dtype=bool)
    if mode=="retained":active &= mask
    if upper is not None:active &= (base<=upper)
    p=np.asarray(base,dtype=np.float64).copy()
    p[active]=(1-weight)*p[active]+weight*rod[active]
    return p

def choose(candidates,y):
    # Strict primary metric AUC, tie break by log loss; no TEST labels accepted.
    return max(candidates,key=lambda c:(c["valid"]["auc"],-c["valid"]["logloss"]))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--checkpoints",type=Path,required=True)
    ap.add_argument("--out",type=Path,default=Path("output"))
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    records=[]
    def save():
        (args.out/"trial38_r8_hybrid_three_loops.json").write_text(
            json.dumps(dict(experiment="trial38 base14+rich104 x original R8 T3",
                training_proteins=TRAIN,valid_protein=VAL,test_protein=TEST,
                trial38_configuration=CONFIG,rounds=records,
                notes=["Validation GBM excludes 2qt4_A; test GBM trains on all 13 sources.",
                       "R8 is original frozen stage1 gate and T3 checkpoint, not a stand-in.",
                       "Training origins on source proteins are subsampled in the verified ATLAS cache reconstruction.",
                       "Only the validation protein selects combination parameters; test protein is evaluated once per round.",
                       "AUC values are on all original-style candidate rows, not only R8 retained rows."]),
                elapsed_seconds=round(time.monotonic()-start,2)),indent=2,ensure_ascii=False)+"\n")
    print("LOAD_ATLAS_CACHE",flush=True)
    data={protein:data_source.load(protein) for protein in data_source.PROTEINS}
    assert len(data[TEST]["y"])==591546 and int(data[TEST]["y"].sum())==38993
    print("ROUND_1_TRAIN",flush=True)
    valid_model,valid_counts=fit_gbm(data,{VAL})
    test_model,test_counts=fit_gbm(data,set())
    gbm_val=valid_model.predict_proba(data_source.matrix(data[VAL],"base_plus_rich"))[:,1]
    gbm_test=test_model.predict_proba(data_source.matrix(data[TEST],"base_plus_rich"))[:,1]
    first=dict(round=1,method="Muse trial38 GBM",valid=metrics(data[VAL]["y"],gbm_val),
               test=metrics(data[TEST]["y"],gbm_test),sample_counts_valid=valid_counts,
               sample_counts_test=test_counts)
    records.append(first);save()
    print("ROUND_1_COMPLETE",json.dumps(first,ensure_ascii=False),flush=True)
    print("R8_CHECKPOINT_INFERENCE",flush=True)
    rod_val,mask_val,label_val,report_val=infer_r8(VAL,args.checkpoints)
    rod_test,mask_test,label_test,report_test=infer_r8(TEST,args.checkpoints)
    assert np.array_equal(label_val,data[VAL]["y"])
    assert np.array_equal(label_test,data[TEST]["y"])
    assert len(rod_test)==591546
    assert sum(z["discarded"] for z in report_test)==29414
    assert sum(z["discarded_positives"] for z in report_test)==8
    (args.out/"r8_matching.json").write_text(json.dumps(
        dict(val=report_val,test=report_test,
             r8_checkpoint_sha256={p.name:replay.sha256(p) for p in args.checkpoints.glob("ROD_full_*.pt")},
             pure_r8_val=metrics(label_val,rod_val),pure_r8_test=metrics(label_test,rod_test)),
        indent=2,ensure_ascii=False)+"\n")
    print("ROUND_2_FUSION",flush=True)
    candidates=[]
    for mode in ("retained","all"):
        for weight in (0,.05,.1,.2,.35,.5,.75,1.):
            val=metrics(label_val,fusion(gbm_val,rod_val,mask_val,weight,mode))
            candidates.append(dict(method="fixed",mode=mode,weight=weight,valid=val))
    best2=choose(candidates,label_val)
    p2=fusion(gbm_test,rod_test,mask_test,best2["weight"],best2["mode"])
    second=dict(round=2,**best2,test=metrics(label_test,p2),candidate_count=len(candidates))
    records.append(second);save()
    (args.out/"round2_validation_candidates.json").write_text(json.dumps(candidates,indent=2)+"\n")
    print("ROUND_2_COMPLETE",json.dumps(second,ensure_ascii=False),flush=True)
    print("ROUND_3_ADAPTIVE",flush=True)
    adaptive=list(candidates)
    for mode in ("retained","all"):
        for upper in (.01,.025,.05,.1,.2,.4,.7):
            for weight in (.05,.1,.2,.35,.5,.75,1.):
                val=metrics(label_val,fusion(gbm_val,rod_val,mask_val,weight,mode,upper))
                adaptive.append(dict(method="conditional",mode=mode,upper=upper,
                                     weight=weight,valid=val))
    best3=choose(adaptive,label_val)
    p3=fusion(gbm_test,rod_test,mask_test,best3["weight"],best3["mode"],best3.get("upper"))
    third=dict(round=3,**best3,test=metrics(label_test,p3),candidate_count=len(adaptive))
    records.append(third);save()
    (args.out/"round3_validation_candidates.json").write_text(json.dumps(adaptive,indent=2)+"\n")
    print("ROUND_3_COMPLETE",json.dumps(third,ensure_ascii=False),flush=True)
    assert len(records)==3
    print("THREE_REAL_ROUNDS_COMPLETE",flush=True)

if __name__=="__main__":main()
