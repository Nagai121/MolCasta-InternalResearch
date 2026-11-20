"""Evaluate T1_01 on the ENTIRE exact trial38 6A unformed 1ns candidate population.

This is the matching evaluation protocol requested for subsequent T1 runs:
- reconstruct all historical (3.5, 6.0] Angstrom current-frame donor/acceptor
  candidate rows from the same ATLAS trajectories as trial38,
- infer frozen T1_01 A/B/C checkpoints on all rows as relational graphs, not
  just the R8 top-K gate subset,
- compare against frozen trial38 checkpoint predictions on identical atom-pair
  identities, origin times, replicas and labels,
- reject any missing candidate or reference mismatch instead of imputing 0.

The comparison holds *the candidate population and target labels* fixed.
T1 was trained on R8-selected graphs, so evaluating all 6A rows changes its
inference graph/competitive context and may have an out-of-distribution effect.
The historical trial38 campaign uses a fixed scalar x-box in win_build; T1
features use R8's original full-box PBC current-frame geometry. The difference
is audited, not silently hidden.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss, average_precision_score
from minitopol import Workspace
from minitopol.registry import Registry

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"code"))
sys.path.insert(0,str(ROOT/"GPT遊び場"/"ATLAS-実軌道-2026-11-19"))
import win_build
import t1_01_full_rod as t1

EXPECTED_ROWS=591546
EXPECTED_POS=38993
EXPECTED_TRIAL38_AUC=.9292065891959389
EXPECTED_TRIAL38_SHA="bff480dc45fc376067fc9ff8a377542780f3bd891b5bc671febf55700accc1db"
MODEL_ORDER=("T1_A_shared","T1_B_symmetric","T1_C_deep")
LAG=10
TASK_ID=0
START=time.monotonic()
torch.set_num_threads(2)


def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()


def metrics(y,p):
    y=np.asarray(y,dtype=np.uint8)
    p=np.clip(np.asarray(p,dtype=np.float32),1e-15,1-1e-15)
    return {"auc":float(roc_auc_score(y,p)),
            "auprc":float(average_precision_score(y,p)),
            "brier":float(brier_score_loss(y,p)),
            "logloss":float(log_loss(y,p,labels=[0,1])),
            "rows":int(len(y)),
            "positives":int(y.sum())}


def load_models(model_directory):
    models={}
    details={}
    for name in MODEL_ORDER:
        file=model_directory/f"{name}.pt"
        ckpt=torch.load(file,map_location="cpu",weights_only=True)
        assert ckpt["architecture"]=="T1_NN","Unexpected archived model family"
        assert int(ckpt["hidden"])==96 and ckpt["relation"] in ("symmetric","shared")
        mu=ckpt["input_feature_mean"].numpy()
        std=ckpt["input_feature_std"].numpy()
        assert len(mu)==len(std)==54
        model=t1.T1_01(len(mu),hidden=ckpt["hidden"],steps=int(ckpt["steps"]),
                       relation=ckpt["relation"],dropout=.04)
        model.load_state_dict(ckpt["state"],strict=True)
        model.eval()
        models[name]=(model,mu,std)
        details[name]={
            "sha256":sha(file),
            "input_features":len(mu),
            "steps":int(ckpt["steps"]),
            "relation":ckpt["relation"],
            "parameters":sum(p.numel() for p in model.parameters()),
            "training_source":"4 source proteins, R8 original top-K selected candidates",
            "checkpoint_name_from_original_release":file.name,
        }
    return models,details


def updated_snapshot(s,t,pos,boxes,ca):
    s.t=int(t)
    s.pos=pos[t].astype(np.float32)
    s.box=np.asarray(boxes[t])
    s.future={}
    s.future_boxes={}
    pc=s.pos[ca]
    d=t1.r8.exp.distance(pc[:,None,:]-pc[None,:,:],s.box)
    nonself=~np.eye(len(ca),dtype=bool)
    s.density8=np.count_nonzero((d<=8.)&nonself,axis=1)[s.atom_res].astype(np.float32)
    s.density12=np.count_nonzero((d<=12.)&nonself,axis=1)[s.atom_res].astype(np.float32)


def predict_one_graph(g,models):
    out={}
    ends=torch.from_numpy(np.column_stack((g.i,g.j)).astype(np.int64))
    with torch.no_grad():
        for name,(model,mu,std) in models.items():
            assert g.x.shape[1]==len(mu)
            arr=np.clip((g.x-mu)/std,-12,12).astype(np.float32)
            raw=model(torch.from_numpy(arr),ends,g.n_atoms)
            out[name]=torch.sigmoid(raw).numpy().astype(np.float32)
            assert np.isfinite(out[name]).all()
    return out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--models",type=Path,required=True)
    ap.add_argument("--trial38-predictions",type=Path,required=True)
    ap.add_argument("--trial38-checkpoint",type=Path,required=True)
    ap.add_argument("--r8-gate",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    assert sha(args.trial38_checkpoint)==EXPECTED_TRIAL38_SHA
    models,model_meta=load_models(args.models)
    gate,gm,gs=t1.load_r8(args.r8_gate,"gate")
    gate.eval()
    t1.r8.USE_CONTEXT=True
    reference=np.load(args.trial38_predictions)
    for key in ("replica","origin","pairkey","label","Trial38_retrained"):
        assert key in reference.files
    ref={k:reference[k].copy() for k in reference.files}
    reference.close()
    assert len(ref["label"])==EXPECTED_ROWS
    assert int(ref["label"].sum())==EXPECTED_POS
    assert abs(metrics(ref["label"],ref["Trial38_retrained"])["auc"]-
               EXPECTED_TRIAL38_AUC)<2e-7
    assert np.all(np.lexsort((ref["pairkey"],ref["origin"],ref["replica"]))==
                  np.arange(EXPECTED_ROWS)),"Reference must be sorted by candidate identity"

    results={
        "status":"running",
        "protocol":"same 591546 complete trial38 6A unformed HB candidate rows, no gate omission",
        "task":"ATLAS 1mix_A 1 ns hydrogen-bond-formation heavy-atom distance proxy",
        "protein":"1mix_A",
        "replicas":[1,2,3],
        "horizon_ns":1.0,
        "candidate_rule":"3.5A < origin scalar-box distance <= 6.0A, donor/acceptor inter-residue pairs; match trial38 dataset exactly",
        "reference_model":"Muse trial38 recorded-config retrained checkpoint, NOT original lost campaign model",
        "reference_checkpoint_sha256":EXPECTED_TRIAL38_SHA,
        "reference_metrics":metrics(ref["label"],ref["Trial38_retrained"]),
        "t1_models":model_meta,
        "audit":{},
        "caveats":[
            "T1_01 A/B/C trained on R8 gate-selected examples; evaluating ALL 6A candidate rows changes neighborhood competition graph.",
            "6A full set uses the historical trial38 fixed scalar x-box at all origins. T1 model features use the actual 3x3 frame-specific PBC box.",
            "The training and test input feature sets are different across trial38 (118) vs T1_01 (54). Candidate ids and labels are identical.",
            "Dataset is development 1mix_A, not an untouched holdout.",
            "All formation events are 3.5A heavy-atom distance proxies without angle checks.",
            "This comparison evaluates 1ns frozen T1 models; it does not retrain T1 on unselected 6A rows.",
            "T1 model checkpoints were published under earlier T1_NN naming and correspond to numbered T1_01 experiment variants.",
        ],
    }
    def save():
        results["elapsed_seconds"]=round(time.monotonic()-START,2)
        (args.out/"t1_vs_trial38_all6a.json").write_text(
            json.dumps(results,indent=2,ensure_ascii=False)+"\n")
    save()

    row_p=[];row_t=[];row_key=[];row_y=[];row_campaign_distance=[];row_exact_distance=[]
    all_preds={name:[] for name in MODEL_ORDER}
    registry=Registry(Workspace(Path("atlas-ws/storage")))
    for replica in (1,2,3):
        tid=f"atlas-1mix_A-analysis-R{replica}"
        print("REPLICA_BEGIN",tid,flush=True)
        wp=win_build.build_win(tid)
        with np.load(wp) as w:
            li=int(np.flatnonzero(w["lags"]==LAG)[0])
            selection=(~w["state"]) & w["valid"][:,li]
            origins=w["origin"][selection].astype(np.int16)
            donors=w["d_atom"][selection].astype(np.int64)
            acceptors=w["a_atom"][selection].astype(np.int64)
            y=w["Y"][selection,li].astype(np.uint8)
            distances=w["X"][selection,0].astype(np.float32)
        assert len(origins)>0
        assert np.all(np.diff(origins)>=0),"Expected increasing origin frame order"
        assert np.all((distances>3.5)&(distances<=6.0))
        print("REPLICA_CANDIDATES",replica,len(y),int(y.sum()),flush=True)

        initial=t1.r8.make_snapshots("1mix_A",replica)[0]
        n=initial.n
        topology_atoms=len(registry.atoms(tid).to_pydict()["name"])
        assert n==topology_atoms
        ca=np.empty(int(initial.atom_res.max())+1,dtype=np.int64)
        unique,first=np.unique(initial.atom_res,return_index=True)
        assert np.array_equal(unique,np.arange(len(ca)))
        ca[:]=initial.atom_ca[first]
        blocks=list(t1.r8.exp.REG.blocks(tid,chunk_frames=128))
        pos=np.concatenate([b.positions for b in blocks],axis=0)
        boxes=np.concatenate([b.box for b in blocks],axis=0)
        del blocks

        pair_i=np.minimum(donors,acceptors)
        pair_j=np.maximum(donors,acceptors)
        pairkey=pair_i*n+pair_j
        flat=pair_i*(2*n-pair_i-1)//2+(pair_j-pair_i-1)
        assert np.array_equal(initial.i[flat],pair_i.astype(np.int32))
        assert np.array_equal(initial.j[flat],pair_j.astype(np.int32))
        chem_mask=np.zeros(len(initial.i),dtype=bool)
        chem_mask[initial.physics_ids["hb"]]=True
        assert np.all(chem_mask[flat]),"Trial38 candidate outside T1 R8 chemical mask"

        uni,starts,counts=np.unique(origins,return_index=True,return_counts=True)
        initial_not_unformed=0
        outside_6A_r8=0
        replica_event=0
        for k,(t,start,count) in enumerate(zip(uni,starts,counts)):
            end=start+count
            ids=flat[start:end]
            updated_snapshot(initial,t,pos,boxes,ca)
            features=t1.r8.features(initial,ids,TASK_ID,LAG)
            assert features.shape==(count,35),(t,features.shape)
            current=features[:,0]
            initial_not_unformed+=int((current<=3.5).sum())
            outside_6A_r8+=int((current>6.).sum())
            with torch.no_grad():
                gate_prob=torch.sigmoid(gate(torch.from_numpy(
                    np.clip((features-gm)/gs,-12,12).astype(np.float32)))).numpy()
            g=t1.r8.Options(
                np.column_stack((features,gate_prob)).astype(np.float32),
                y[start:end].astype(np.float32),
                pair_i[start:end].astype(np.int32),
                pair_j[start:end].astype(np.int32),
                n,"1mix_A",int(t),LAG,"hb")
            eg=t1.enrich(initial,g)
            assert eg.x.shape==(count,54)
            p=predict_one_graph(eg,models)
            for name in MODEL_ORDER:all_preds[name].append(p[name])
            replica_event+=int(y[start:end].sum())
            row_exact_distance.append(current)
            if (k+1)%35==0 or k+1==len(uni):
                print("REPLICA_PROGRESS",replica,k+1,"of",len(uni),
                      "rows",end,"events",replica_event,flush=True)
        row_p.append(np.full(len(y),replica,np.int8))
        row_t.append(origins)
        row_key.append(pairkey)
        row_y.append(y)
        row_campaign_distance.append(distances)
        results["audit"][f"R{replica}"]={
            "rows":int(len(y)),"positives":int(y.sum()),
            "origin_frames":len(uni),
            "PBC_6A_mismatch_current_distance_over_6A":outside_6A_r8,
            "PBC_current_distance_below_or_equal_3p5A":initial_not_unformed,
            "chemistry_mask_all_passed":True,
            "every_candidate_received_T1_probabilities":True}
        del initial,pos,boxes
        save()

    combined={
        "replica":np.concatenate(row_p),
        "origin":np.concatenate(row_t),
        "pairkey":np.concatenate(row_key),
        "label":np.concatenate(row_y),
    }
    order=np.lexsort((combined["pairkey"],combined["origin"],combined["replica"]))
    assert len(order)==EXPECTED_ROWS and int(combined["label"].sum())==EXPECTED_POS
    identity={k:bool(np.array_equal(combined[k][order],ref[k]))
              for k in ("replica","origin","pairkey","label")}
    assert all(identity.values()),"STRICT TRIAL38 CANDIDATE IDENTITY CHECK FAILED: "+str(identity)
    results["identity_checks"]=identity

    outputs={}
    for name in MODEL_ORDER:
        probs=np.concatenate(all_preds[name])[order]
        assert len(probs)==EXPECTED_ROWS
        outputs[name]=probs
        report=metrics(ref["label"],probs)
        reference=results["reference_metrics"]
        results.setdefault("comparison",{})[name]={
            "model":report,
            "delta_t1_minus_trial38":{
                key:report[key]-reference[key] for key in ("auc","auprc","brier","logloss")
            },
            "strictly_better_auc":report["auc"]>reference["auc"],
        }
        print("FULL_6A_RESULT",name,report,"TRIAL38",reference,flush=True)

    results["status"]="completed"
    results["number_of_predicted_candidate_rows_per_model"]=EXPECTED_ROWS
    results["all_origin_frames_per_replica"]=int(len(uni))
    save()
    np.savez_compressed(args.out/"t1_vs_trial38_all6a_predictions.npz",
                        **{k:v[order] for k,v in combined.items()},
                        Trial38_retrained=ref["Trial38_retrained"],
                        **outputs)
    summary=[
        "# T1_01 vs Muse trial38 — identical full 6 Angstrom candidate population",
        "",
        "ATLAS 1mix_A, all three replicas, hydrogen-bond formation at 1 ns.",
        "Candidate pairs are the **complete trial38 historical 3.5–6A unformed set**.",
        f"Exact identity checked: {EXPECTED_ROWS:,} rows, {EXPECTED_POS:,} positive labels.",
        "",
        "| Model | AUC | AUPRC | Brier | Log Loss |",
        "|---|---:|---:|---:|---:|",
    ]
    base=results["reference_metrics"]
    summary.append(f"| Muse trial38 retrained | {base['auc']:.6f} | {base['auprc']:.6f} | {base['brier']:.6f} | {base['logloss']:.6f} |")
    for name in MODEL_ORDER:
        scores=results["comparison"][name]["model"]
        summary.append(f"| T1_01 / {name} | {scores['auc']:.6f} | {scores['auprc']:.6f} | {scores['brier']:.6f} | {scores['logloss']:.6f} |")
    summary += [
        "","T1 predictions are calculated on **all** candidate rows, without imputing zero to gate-discarded examples.",
        "The candidate neighborhood itself is the full trial38 six-Angstrom graph rather than the previous R8 top-K-selected graph.",
        "T1 checkpoints have NOT been retrained for this new evaluation distribution.",
        "The original Muse trial38 campaign's model was not saved; this comparison uses the verified retrained checkpoint.",
        "Cross-model difference in current-frame PBC handling is measured in the JSON audit."
    ]
    (args.out/"t1_vs_trial38_all6a.md").write_text("\n".join(summary)+"\n")
    print("FULL_6A_COMPLETE",json.dumps({n:x["model"]["auc"] for n,x in results["comparison"].items()}),flush=True)

if __name__=="__main__":
    main()
