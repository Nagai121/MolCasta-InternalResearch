"""Direct, checkpoint-frozen R8 T0-vs-T3 comparison on campaign rows.

Reconstruct 1mix_A HB formation/1ns, 189 origins x 3 replicas from
the same ATLAS MiniTopol-A trajectories. Score full physical graph with
R8 original trained gate; on exactly the same gate-selected graph infer
the original independent NN (T0) and relational ROD (T3). Match scores
to campaign donor/acceptor rows by origin and atom-pair identity.
Rows absent from the selected graph receive 0 as specified by Muse.
"""
from __future__ import annotations
import argparse, hashlib, json, time
from pathlib import Path

import numpy as np
import torch
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

import atlas_minitopol_models as exp
import rod_full_options_relation_loops as base

EXPECTED_N=591546
EXPECTED_POS=38993
EXPECTED_MISSING=29414
EXPECTED_MISSING_POS=8
BASELINE_GBM={"auc":.9293,"brier":.0441,"logloss":.1454}
EXPERIMENT={"protein":"1mix_A","lag_frames":10,"lag_ns":1,
            "phenomenon":"hb_formation","threshold_angstrom":3.5,
            "candidate_reach_angstrom":6.0,
            "replicas":[1,2,3],"first_origin":49,"stride_frames":5,
            "R8_gate_topk":2400,"R8_hybrid_fraction":.2,
            "selection_rule":"per-origin complete chemistry-compatible space",
            "inference":"T0/T3 on identical R8 chosen graph; scores joined by atom indices",
            "discarded_rows":"exact probability zero for primary evaluation"}

def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for data in iter(lambda:f.read(1024*1024),b""):
            h.update(data)
    return h.hexdigest()

def load_model(path, cls):
    obj=torch.load(path,map_location="cpu",weights_only=True)
    mu=obj["feature_mean"].numpy()
    sigma=obj["feature_std"].numpy()
    if cls == "gate":
        network=base.Gate(len(mu))
    else:
        assert obj["hidden"]==96 and obj["mode"]=="baseline"
        assert obj["steps"]==(0 if cls=="T0" else 3)
        network=base.OptionsNetwork(len(mu),obj["steps"],hidden=96,mode="baseline")
    network.load_state_dict(obj["state"],strict=True)
    network.eval()
    return network,mu,sigma

def measured(y, scores):
    clipped=np.clip(np.asarray(scores,dtype=np.float64),1e-15,1-1e-15)
    y=np.asarray(y,dtype=np.uint8)
    return {
        "auc":float(roc_auc_score(y,clipped)),
        "brier":float(brier_score_loss(y,clipped)),
        "logloss":float(log_loss(y,clipped,labels=[0,1])),
        "n":int(len(y)),"positives":int(y.sum())
    }

def update_snapshot(s, t, pos, boxes, ca):
    s.t=t
    s.pos=pos[t].astype(np.float32)
    s.box=np.asarray(boxes[t])
    s.future={10:pos[t+10].astype(np.float32)}
    s.future_boxes={10:np.asarray(boxes[t+10])}
    ca_xyz=pos[t][ca]
    dd=exp.distance(ca_xyz[:,None,:]-ca_xyz[None,:,:],boxes[t])
    nonself=~np.eye(len(ca),dtype=bool)
    s.density8=np.count_nonzero((dd<=8)&nonself,axis=1)[s.atom_res].astype(np.float32)
    s.density12=np.count_nonzero((dd<=12)&nonself,axis=1)[s.atom_res].astype(np.float32)

def predict_on_graph(s, graph, models):
    x0=graph.x
    ends=torch.from_numpy(np.column_stack([graph.i,graph.j]).astype(np.int64))
    answer={"R8_CatBoost":models["R8_CatBoost"].predict_proba(x0)[:,1].astype(np.float32)}
    with torch.no_grad():
        for name,obj in models.items():
            if name == 'R8_CatBoost':
                continue
            model,mu,sigma=obj
            x=torch.from_numpy(np.clip((x0-mu)/sigma,-12,12))
            answer[name]=torch.sigmoid(model(x,ends,s.n)).numpy()
    return answer

def campaign_rows(pos, boxes, donor_atoms,acceptor_atoms,donor_res,acceptor_res,t):
    # Reproduce campaign win_build.py rather than changing its label semantics:
    # scalar x-box length of the first frame, fixed for all 189 origins.
    box=float(np.asarray(boxes[0]).reshape(-1)[0])
    now=pos[t]
    diff=now[donor_atoms,None,:]-now[None,acceptor_atoms,:]
    diff=diff-box*np.round(diff/box)
    dist=np.linalg.norm(diff,axis=-1)
    different=donor_res[:,None]!=acceptor_res[None,:]
    di,aj=np.where((dist<=6.0)&different&(dist>3.5))
    future_diff=pos[t+10,donor_atoms[di]]-pos[t+10,acceptor_atoms[aj]]
    future_diff-=box*np.round(future_diff/box)
    y=(np.linalg.norm(future_diff,axis=1)<=3.5).astype(np.uint8)
    first=np.minimum(donor_atoms[di],acceptor_atoms[aj])
    second=np.maximum(donor_atoms[di],acceptor_atoms[aj])
    keys=first.astype(np.int64)*pos.shape[1]+second.astype(np.int64)
    return keys,y

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--checkpoints",type=Path,required=True)
    ap.add_argument("--out",type=Path,default=Path("out"))
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    tic=time.monotonic()

    gate,gm,gs=load_model(args.checkpoints/"ROD_full_stage1_gate.pt","gate")
    options={
        n:load_model(args.checkpoints/("ROD_full_"+n+".pt"),n)
        for n in ("T0","T3")
    }
    catboost=CatBoostClassifier()
    catboost.load_model(str(args.checkpoints/"ROD_full_CatBoost.cbm"))
    options["R8_CatBoost"]=catboost
    base.ORIGINS=(49,)
    base.USE_CONTEXT=True
    y_list=[];p0_list=[];p3_list=[];pb_list=[];kept_list=[]
    origin_report=[]
    for replica in (1,2,3):
        tid="atlas-1mix_A-analysis-R"+str(replica)
        blocks=list(exp.REG.blocks(tid,chunk_frames=128))
        pos=np.concatenate([b.positions for b in blocks],axis=0)
        boxes=np.concatenate([b.box for b in blocks],axis=0)
        del blocks
        snaps=base.make_snapshots("1mix_A",replica)
        assert len(snaps)==1
        s=snaps[0]
        residue_first=np.unique(s.atom_res,return_index=True)[1]
        ca=s.atom_ca[residue_first]
        _,donors,acceptors=exp.atom_layout(tid)
        da=np.asarray([z[0] for z in donors],dtype=np.int32)
        aa=np.asarray([z[0] for z in acceptors],dtype=np.int32)
        dr=np.asarray([z[1] for z in donors],dtype=np.int32)
        ar=np.asarray([z[1] for z in acceptors],dtype=np.int32)
        assert len(da)>0 and len(aa)>0

        for t in range(49,len(pos)-10,5):
            update_snapshot(s,t,pos,boxes,ca)
            graph,gate_stats=base.gate_all(
                s,0,10,gate,gm,gs,topk=2400,hybrid_fraction=.2)
            assert graph is not None
            preds=predict_on_graph(s,graph,options)
            keys,labels=campaign_rows(pos,boxes,da,aa,dr,ar,t)
            selected=graph.i.astype(np.int64)*s.n+graph.j.astype(np.int64)
            assert len(np.unique(selected))==len(selected)
            ix=np.searchsorted(selected,keys)
            found=(ix<len(selected))
            found[found] &= selected[ix[found]]==keys[found]
            out0=np.zeros(len(keys),dtype=np.float32)
            out3=np.zeros(len(keys),dtype=np.float32)
            outb=np.zeros(len(keys),dtype=np.float32)
            out0[found]=preds["T0"][ix[found]]
            out3[found]=preds["T3"][ix[found]]
            outb[found]=preds["R8_CatBoost"][ix[found]]
            y_list.append(labels)
            p0_list.append(out0)
            p3_list.append(out3)
            pb_list.append(outb)
            kept_list.append(found)
            origin_report.append({
                "replica":replica,"origin_frame":t,
                "campaign_rows":int(len(keys)),
                "campaign_positives":int(labels.sum()),
                "gate_discarded_rows":int((~found).sum()),
                "gate_discarded_positives":int(labels[~found].sum()),
                "gate_selected_graph_size":int(len(selected)),
                "full_physical_events":gate_stats["formation_events_in_physical_space"]
            })
            if t==49 or t%100==49:
                print("ORIGIN",replica,t,
                      "rows",len(keys),"positive",int(labels.sum()),
                      "miss",int((~found).sum()),flush=True)
        print("REPLICA_DONE",replica,len(origin_report),flush=True)
        del pos,boxes,s

    y=np.concatenate(y_list)
    p0=np.concatenate(p0_list)
    p3=np.concatenate(p3_list)
    pb=np.concatenate(pb_list)
    mask=np.concatenate(kept_list)
    # Validate candidate construction BEFORE making any 'same campaign rows' claim.
    observed_counts={
        "rows":int(len(y)),"positives":int(y.sum()),
        "discarded_rows":int((~mask).sum()),
        "discarded_positives":int(y[~mask].sum()),
        "retained_rows":int(mask.sum()),
        "origins":len(origin_report)}
    expected={
        "rows":EXPECTED_N,"positives":EXPECTED_POS,
        "discarded_rows":EXPECTED_MISSING,
        "discarded_positives":EXPECTED_MISSING_POS,
        "origins":567}
    exact={k:observed_counts[k]==v for k,v in expected.items()}
    scores={
        "full_rows_zero_for_unselected":{
            "T0":measured(y,p0),"T3":measured(y,p3),
            "R8_CatBoost":measured(y,pb)},
        "retained_rows_only":{
            "T0":measured(y[mask],p0[mask]),
            "T3":measured(y[mask],p3[mask]),
            "R8_CatBoost":measured(y[mask],pb[mask])}
    }
    differences={}
    for view,variants in scores.items():
        a,b=variants["T0"],variants["T3"]
        delta={k:b[k]-a[k] for k in ("auc","brier","logloss")}
        differences[view]=delta
        differences[view]["CatBoost_minus_T3"]={key:variants["R8_CatBoost"][key]-b[key] for key in ("auc","brier","logloss") }
        differences[view]["passes_proposed_auc_threshold"]=delta["auc"]>=.003
        differences[view]["passes_proposed_all_metrics"]=(
            delta["auc"]>=.003 and delta["brier"]<=0 and delta["logloss"]<=0)
    result={
        "task":"R8 checkpoint-frozen direct T0-vs-T3 on original Muse HB formation 1ns campaign evaluation population",
        "protocol":EXPERIMENT,"expected_counts":expected,
        "observed_counts":observed_counts,
        "count_checks":exact,
        "all_expected_counts_match":all(exact.values()),
        "note":"If count checks fail, same-population equivalence has NOT been established.",
        "scores":scores,
        "T3_minus_T0":differences,
        "campaign_previously_reported_R8_T3":{"auc":.9029,"brier":.0479,"logloss":.1635},
        "campaign_previously_reported_GBM_iter38":BASELINE_GBM,
        "R8_model_sha256":{
            f.name:sha256(f) for f in args.checkpoints.glob("ROD_full_*.pt")
        },
        "source":"ATLAS MiniTopol-A real trajectories, 1mix_A R1-R3, campaign win_build reconstruction",
        "runtime_seconds":round(time.monotonic()-tic,2),
        "limitations":[
            "T0 and T3 have different parameter count; this controls the candidate set, not model capacity.",
            "Predictions are correlated by protein, replica and origin; row-wise independence is not assumed.",
            "Campaign labels use a fixed first-frame scalar x box by its historical protocol; compare 3D box labels separately if necessary.",
            "Evaluation proteins are reused development examples, not pristine holdouts."
        ]}
    output=args.out/"r8_t0_t3_catboost_campaign_replay.json"
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (args.out/"r8_t0_t3_catboost_origin_diagnostics.json").write_text(
        json.dumps(origin_report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("REPLAY_COUNTS",json.dumps(observed_counts),flush=True)
    print("REPLAY_CHECKS",json.dumps(exact),flush=True)
    print("REPLAY_SCORES",json.dumps(scores),flush=True)
    print("REPLAY_DIFFERENCES",json.dumps(differences),flush=True)
    if abs(scores['full_rows_zero_for_unselected']['T3']['auc']-0.9028791880935766)>1e-6:
        raise RuntimeError('R8 T3 replay drifted from exact published checkpoint.')
    if not all(exact.values()):
        raise RuntimeError("Original Muse sample sizes/labels/retention not fully reproduced; see diagnostics")
    print("EXPERIMENT_VERIFIED",flush=True)

if __name__=="__main__":
    main()
