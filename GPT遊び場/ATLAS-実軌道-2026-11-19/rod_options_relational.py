"""ROD-inspired candidate-option relational learning on real ATLAS MD.

Exploratory implementation, NOT a normative implementation of ROD.

Physics:
  1. Enumerate chemically typed donor/acceptor options in the current frame.
  2. Hard gate: distinct residues, 3.5 < D--A distance <= 6.0 Angstrom.
  3. Initial per-option logit from 92 single-frame geometric/chemical features.
  4. Optional iterative (T=3) relational message passing over options
     sharing the SAME donor or acceptor atom at the SAME origin frame.
  5. Predict P(distance(D,A,t+1 ns) <=3.5 Angstrom) directly, no coordinates
     propagated and no historical trajectory as model input.

Controls: T=0 independent neural option predictor and CatBoost on identical
selected rows. Test proteins 1mix_A/2qt4_A entirely unseen at training time.
Graph selection samples WHOLE origin frames, not isolated option rows.
Filter false-negative fraction computed against all typed cross-residue pairs,
including origin distances beyond 6A (for audit only, never model features).

Run: python rod_options_relational.py [--epochs 12] [--cap 90000]
Requires MiniTopol data in ATLAS_EXPERIMENT_DIR/workspace.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import (roc_auc_score, brier_score_loss,
                             log_loss, average_precision_score)
from catboost import CatBoostClassifier

import atlas_minitopol_models as exp
import sweep_093_round2_rich as rich


TRAIN = ("1bgf_A", "1ifg_A", "1j8r_A", "2b0a_A")
TEST = ("1mix_A", "2qt4_A")
RNG_SEED = 20261119
torch.set_num_threads(2)


@dataclass
class Graph:
    x: np.ndarray
    y: np.ndarray
    donor: np.ndarray
    acceptor: np.ndarray
    n_donors: int
    n_acceptors: int
    protein: str
    replica: int
    origin: int

    @property
    def n_edges(self):
        return len(self.y)


def extract_replicate(protein: str, replica: int):
    tid = f"atlas-{protein}-analysis-R{replica}"
    # The identical 92-feature source extraction used by the previous AUC
    # study; no modifications to that source are necessary.
    X, y, future_distance = rich.rich_build(tid)
    blocks = list(exp.REG.blocks(tid, chunk_frames=128))
    p = np.concatenate([b.positions for b in blocks], axis=0)
    boxes = np.concatenate([b.box for b in blocks], axis=0)
    maps, donors, acceptors = exp.atom_layout(tid)
    d_at, d_res, _, _ = np.asarray(donors, dtype=np.int64).T
    a_at, a_res, _, _ = np.asarray(acceptors, dtype=np.int64).T
    cross = d_res[:, None] != a_res[None, :]
    result = []
    offset = 0
    filter_possible = 0
    filter_recovered = 0
    raw_candidates = 0
    for t in range(49, len(p) - 10, 5):
        current_distance = exp.distance(
            p[t][d_at][:, None, :] - p[t][a_at][None, :, :], boxes[t])
        initial_formed = (current_distance <= 3.5) & cross
        future = exp.distance(
            p[t + 10][d_at][:, None, :] - p[t + 10][a_at][None, :, :],
            boxes[t + 10])
        future_new = (future <= 3.5) & (~initial_formed) & cross
        filter_possible += int(future_new.sum())
        filter_recovered += int((future_new & (current_distance <= 6.0)).sum())
        selection = cross & (current_distance > 3.5) & (current_distance <= 6.0)
        di, aj = np.where(selection)
        n = len(di)
        if not n:
            continue
        # Reconstruct option connectivity independently and ASSERT the ordering
        # is the same as the feature/label builder. This is the critical gate.
        if not np.array_equal((future[di, aj] <= 3.5).astype(np.uint8),
                              y[offset:offset+n]):
            raise AssertionError(f"{tid}, frame {t}: pair-label order mismatch")
        if not np.allclose(current_distance[di, aj],
                           X[offset:offset+n, 0], atol=2e-4):
            raise AssertionError(f"{tid}, frame {t}: pair-feature order mismatch")
        result.append(Graph(
            x=np.ascontiguousarray(X[offset:offset+n], dtype=np.float32),
            y=np.ascontiguousarray(y[offset:offset+n], dtype=np.float32),
            donor=di.astype(np.int32), acceptor=aj.astype(np.int32),
            n_donors=len(d_at), n_acceptors=len(a_at),
            protein=protein, replica=replica, origin=t))
        raw_candidates += n
        offset += n
    if offset != len(y):
        raise AssertionError(f"{tid}: graph rows {offset} != feature rows {len(y)}")
    return result, {
        "trajectory":tid, "raw_candidates":raw_candidates,
        "raw_origin_graphs":len(result), "filter_new_bonds_all":filter_possible,
        "filter_new_bonds_retained":filter_recovered,
        "filter_recall":float(filter_recovered / filter_possible) if filter_possible else None,
        "note":"The filter audit uses ALL donor-acceptor pairs at each origin, "
               "including pairs not seen by the ML model."
    }


def choose_complete_graphs(graphs, row_cap, seed):
    # Never split graphs into disconnected partial options. A frame is the
    # atomic sampling unit, and each selected frame includes all candidates.
    if sum(g.n_edges for g in graphs) <= row_cap:
        return graphs
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(graphs))
    selected = []
    count = 0
    for idx in order:
        g = graphs[int(idx)]
        if selected and count + g.n_edges > row_cap:
            continue
        selected.append(g)
        count += g.n_edges
    return sorted(selected, key=lambda g:(g.replica,g.origin))


def build_data(row_cap):
    all_graphs, audit = {}, {}
    for i, name in enumerate((*TRAIN, *TEST)):
        gset = []
        audits = []
        for r in (1,2,3):
            graphs, info = extract_replicate(name, r)
            gset.extend(graphs)
            audits.append(info)
        chosen = choose_complete_graphs(gset, row_cap, RNG_SEED + i)
        all_graphs[name] = chosen
        audit[name] = {
            "raw_rows":sum(g.n_edges for g in gset),
            "selected_rows":sum(g.n_edges for g in chosen),
            "origin_graphs_raw":len(gset),
            "origin_graphs_selected":len(chosen),
            "replicas":audits,
            "candidate_filter_recall_all_origins":(
                sum(x["filter_new_bonds_retained"] for x in audits)/
                sum(x["filter_new_bonds_all"] for x in audits)
                if sum(x["filter_new_bonds_all"] for x in audits) else None),
        }
        print("DATA",name,"rows",audit[name]["selected_rows"],
              "graphs",len(chosen),
              "pos",int(sum(g.y.sum() for g in chosen)),
              "gate_recall",round(audit[name]["candidate_filter_recall_all_origins"],6),
              flush=True)
    return all_graphs, audit


def norm_from(graphs):
    X=np.concatenate([g.x for g in graphs])
    mean=X.mean(axis=0,dtype=np.float64).astype(np.float32)
    std=X.std(axis=0,dtype=np.float64).astype(np.float32)
    std=np.where(std<1e-5,1.,std)
    return mean,std


def batch_iterator(graphs, mean, std, max_edges=12000, shuffle=False, seed=0):
    order=np.arange(len(graphs))
    if shuffle:
        np.random.default_rng(seed).shuffle(order)
    buffer=[]
    count=0
    def compile_batch(chosen):
        X=[]; Y=[]; donor=[]; acceptor=[]
        d_offset=a_offset=0
        for g in chosen:
            X.append(np.clip((g.x-mean)/std,-12,12))
            Y.append(g.y)
            donor.append(g.donor.astype(np.int64)+d_offset)
            acceptor.append(g.acceptor.astype(np.int64)+a_offset)
            d_offset += g.n_donors
            a_offset += g.n_acceptors
        return (torch.from_numpy(np.concatenate(X)),
                torch.from_numpy(np.concatenate(Y)),
                torch.from_numpy(np.concatenate(donor)),
                torch.from_numpy(np.concatenate(acceptor)),
                d_offset,a_offset)
    for idx in order:
        g=graphs[int(idx)]
        if buffer and count+g.n_edges>max_edges:
            yield compile_batch(buffer)
            buffer=[];count=0
        buffer.append(g);count+=g.n_edges
    if buffer:
        yield compile_batch(buffer)


class RelationalOptionsDiffusion(nn.Module):
    """Candidate-option GNN with donor/acceptor competition messages.

    Each edge is a physical candidate option. No atom coordinates are advanced.
    A step exchanges weighted representations among alternative options that
    share a donor or acceptor, then refines each option's event probability.

    No softmax exclusivity: several H-bonds may coexist. Competing option
    probabilities provide a learned *signal*, not a hard capacity constraint.
    """
    def __init__(self, n_features, hidden=48, steps=3):
        super().__init__()
        self.steps=steps
        self.encoder=nn.Sequential(nn.Linear(n_features,hidden),
                                   nn.SiLU(),
                                   nn.Linear(hidden,hidden),
                                   nn.SiLU())
        self.head0=nn.Linear(hidden,1)
        self.updates=nn.ModuleList([
            nn.Sequential(nn.Linear(hidden*3+4,hidden),
                          nn.SiLU(),nn.Linear(hidden,hidden))
            for _ in range(steps)
        ])
        self.heads=nn.ModuleList([nn.Linear(hidden,1) for _ in range(steps)])

    def forward(self,x,donor,acceptor,n_d,n_a):
        h=self.encoder(x)
        initial=self.head0(h).squeeze(1)
        logits=initial
        for update,head in zip(self.updates,self.heads):
            p=torch.sigmoid(logits).unsqueeze(1)
            weighted=h*p
            d_sum=h.new_zeros((n_d,h.shape[1])).index_add(0,donor,weighted)
            a_sum=h.new_zeros((n_a,h.shape[1])).index_add(0,acceptor,weighted)
            d_mass=h.new_zeros((n_d,1)).index_add(0,donor,p)
            a_mass=h.new_zeros((n_a,1)).index_add(0,acceptor,p)
            # Excluding the current option prevents self-reinforcement.
            d_other_mass=(d_mass[donor]-p).clamp_min(0)
            a_other_mass=(a_mass[acceptor]-p).clamp_min(0)
            d_other=(d_sum[donor]-weighted)/d_other_mass.clamp_min(1e-4)
            a_other=(a_sum[acceptor]-weighted)/a_other_mass.clamp_min(1e-4)
            d_cnt=h.new_zeros((n_d,1)).index_add(0,donor,torch.ones_like(p))
            a_cnt=h.new_zeros((n_a,1)).index_add(0,acceptor,torch.ones_like(p))
            context=torch.cat((h,d_other,a_other,
                torch.log1p(d_other_mass),torch.log1p(a_other_mass),
                torch.log1p((d_cnt[donor]-1).clamp_min(0)),
                torch.log1p((a_cnt[acceptor]-1).clamp_min(0))),dim=1)
            h=h+0.35*torch.tanh(update(context))
            logits=head(h).squeeze(1)
        return initial,logits


def eval_metrics(y,p):
    y=np.asarray(y,dtype=np.uint8)
    p=np.clip(np.asarray(p,dtype=float),1e-8,1-1e-8)
    ece=0.
    for b in range(15):
        take=np.minimum((p*15).astype(int),14)==b
        if take.any():
            ece+=float(take.mean())*abs(float(y[take].mean()-p[take].mean()))
    return {
        "n":int(len(y)), "positive_rate":float(y.mean()),
        "auc":float(roc_auc_score(y,p)),
        "average_precision":float(average_precision_score(y,p)),
        "brier":float(brier_score_loss(y,p)),
        "logloss":float(log_loss(y,p,labels=[0,1])),
        "ece_15_equal_width":ece,
        "accuracy_at_0.5":float(np.mean((p>=0.5)==y)),
        "recall_at_0.5":float(np.mean(p[y==1]>=0.5)) if (y==1).any() else None,
    }


def predict_nn(model,graphs,mean,std):
    model.eval()
    ps=[]; ys=[]
    with torch.no_grad():
        for X,y,d,a,nd,na in batch_iterator(graphs,mean,std):
            init,final=model(X,d,a,nd,na)
            ps.append(torch.sigmoid(final).numpy())
            ys.append(y.numpy())
    return np.concatenate(ys),np.concatenate(ps)


def train_nn(graphs, mean, std, steps, epochs, seed, batch_edges, lr=0.001):
    torch.manual_seed(seed)
    model=RelationalOptionsDiffusion(n_features=graphs[0].x.shape[1],steps=steps)
    optim=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=2e-4)
    history=[]
    for epoch in range(epochs):
        model.train()
        running=0.
        total=0
        for X,y,d,a,nd,na in batch_iterator(
                graphs,mean,std,max_edges=batch_edges,
                shuffle=True,seed=seed+epoch):
            initial,final=model(X,d,a,nd,na)
            loss=F.binary_cross_entropy_with_logits(final,y)
            if steps:
                loss=loss+0.25*F.binary_cross_entropy_with_logits(initial,y)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            optim.step()
            running+=float(loss.item())*len(y)
            total+=len(y)
        mean_loss=running/max(1,total)
        history.append(mean_loss)
        print("EPOCH","T"+str(steps),epoch+1,round(mean_loss,6),flush=True)
    return model,history


def collect_flat(graphs):
    return np.concatenate([g.x for g in graphs]),np.concatenate([g.y for g in graphs])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--epochs",type=int,default=12)
    parser.add_argument("--cap",type=int,default=90000)
    parser.add_argument("--batch-edges",type=int,default=10000)
    args=parser.parse_args()
    start=time.monotonic()
    np.random.seed(RNG_SEED)
    torch.manual_seed(RNG_SEED)
    root=Path(os.environ.get("ATLAS_EXPERIMENT_DIR","atlas_experiment"))
    root.mkdir(parents=True,exist_ok=True)
    all_graphs, audit=build_data(args.cap)
    train=[g for p in TRAIN for g in all_graphs[p]]
    mean,std=norm_from(train)
    Xtr,Ytr=collect_flat(train)
    baseline=CatBoostClassifier(iterations=650,depth=8,learning_rate=.037,
        l2_leaf_reg=10,thread_count=2,random_seed=0,verbose=False)
    t0=time.monotonic()
    baseline.fit(Xtr,Ytr)
    baseline_fit_seconds=round(time.monotonic()-t0,2)
    print("BASELINE fitted",baseline_fit_seconds,flush=True)
    model0,h0=train_nn(train,mean,std,steps=0,epochs=args.epochs,
                      seed=RNG_SEED,batch_edges=args.batch_edges)
    model3,h3=train_nn(train,mean,std,steps=3,epochs=args.epochs,
                      seed=RNG_SEED,batch_edges=args.batch_edges)
    # Reusable, self-describing checkpoints. The same script can reconstruct
    # the model from the saved feature count/width/step metadata.
    import hashlib
    import shutil
    ckpts={}
    for stage,model in ((0,model0),(3,model3)):
        filename=f"ROD_options_T{stage}_checkpoint.pt"
        path=root/filename
        torch.save({
            "model_state_dict":model.state_dict(),
            "feature_mean":torch.as_tensor(mean),
            "feature_std":torch.as_tensor(std),
            "n_features":int(len(mean)),
            "hidden":48,"steps":stage,
            "train_proteins":list(TRAIN),
            "task":"1ns HB proxy formation (3.5A distance)",
            "seed":RNG_SEED,"epochs":args.epochs,
        },path)
        restored=torch.load(path,map_location="cpu",weights_only=True)
        reloaded=RelationalOptionsDiffusion(
            restored["n_features"],hidden=restored["hidden"],
            steps=restored["steps"])
        reloaded.load_state_dict(restored["model_state_dict"])
        reloaded.eval(); model.eval()
        px,py,pd,pa,pnd,pna=next(batch_iterator(
            all_graphs[TEST[0]][:1],mean,std))
        with torch.no_grad():
            original_logits=model(px,pd,pa,pnd,pna)[1]
            reloaded_logits=reloaded(px,pd,pa,pnd,pna)[1]
        if not torch.equal(original_logits,reloaded_logits):
            raise AssertionError(f"T{stage}: checkpoint reload mismatch")
        sha256=hashlib.sha256(path.read_bytes()).hexdigest()
        ckpts[f"T{stage}"]={"file":filename,"sha256":sha256,
                           "bytes":path.stat().st_size,
                           "reload_verified":True}
        if Path("output").is_dir():
            shutil.copy2(path,Path("output")/filename)
    catboost_name="ROD_options_CatBoost_reference.cbm"
    cbpath=root/catboost_name
    baseline.save_model(str(cbpath))
    reference=CatBoostClassifier()
    reference.load_model(str(cbpath))
    if not np.array_equal(reference.predict_proba(Xtr[:100]),
                          baseline.predict_proba(Xtr[:100])):
        raise AssertionError("CatBoost checkpoint reload mismatch")
    ckpts["CatBoost"]={"file":catboost_name,"bytes":cbpath.stat().st_size,
                        "sha256":hashlib.sha256(cbpath.read_bytes()).hexdigest(),
                        "reload_verified":True}
    if Path("output").is_dir():
        shutil.copy2(cbpath,Path("output")/catboost_name)
    print("CHECKPOINTS",json.dumps(ckpts),flush=True)
    result={
        "title":"ROD-like options + iterative relational diffusion",
        "scope":"experimental model, not MolCasta production ROD",
        "input":"single origin frame 92 chemical / geometry features, no history",
        "target":"1ns later D-A heavy atom distance <=3.5A",
        "filter":"typed D/A; different residues; 3.5A < initial distance <=6A",
        "graph":"one origin frame, option edges connected by shared donor or acceptor",
        "iterations":[0,3],
        "no_coordinate_propagation":True,
        "no_model_input_from_future_frames":True,
        "sample_policy":"complete origin graphs selected up to per-protein cap",
        "train_proteins":list(TRAIN),"test_proteins":list(TEST),
        "cap_pairs_per_protein":args.cap,
        "epochs":args.epochs,"batch_max_pairs":args.batch_edges,
        "nn_hidden":48,"seed":RNG_SEED,
        "training_graphs":len(train),
        "training_pairs":len(Ytr),
        "physical_filter_audit":audit,
        "baseline_catboost_fit_seconds":baseline_fit_seconds,
        "checkpoints":ckpts,
        "training_losses":{"T0":h0,"T3":h3},
        "results":{},
        "limitations":[
            "Distances define proxy hydrogen bonds (no H/angle condition).",
            "The per-origin frame graphs contain only initial 3.5-6A candidates.",
            "Candidate edges beyond 6A are excluded by the geometric filter; "
            "their false negatives are separately audited.",
            "Test results from the same two proteins have been revisited in "
            "past experiments: do not treat repeated model searches as untouched.",
            "T0 and T3 are trained independently, same samples, epochs, and optimizer.",
            "This is an experiment with learned message passing and not the "
            "normative ROD algorithm/specification.",
        ]
    }
    for protein in TEST:
        graphs=all_graphs[protein]
        x,y=collect_flat(graphs)
        predictions={"CatBoost_independent":baseline.predict_proba(x)[:,1]}
        for name,model in [("option_MLP_T0",model0),("relation_diffusion_T3",model3)]:
            yy,pp=predict_nn(model,graphs,mean,std)
            if not np.array_equal(yy,y):
                raise AssertionError(f"{protein}: different sample ordering")
            predictions[name]=pp
        predictions["constant_train_frequency"]=np.full(len(y),float(Ytr.mean()))
        result["results"][protein]={name:eval_metrics(y,p)
                    for name,p in predictions.items()}
        np.savez_compressed(root / f"rod_options_predictions_{protein}.npz",
                            y=y,**{name:np.asarray(p,dtype=np.float32)
                                   for name,p in predictions.items()})
        for name,metrics in result["results"][protein].items():
            print("RESULT",protein,name,
                  "AUC",round(metrics["auc"],6),
                  "AP",round(metrics["average_precision"],6),
                  "Brier",round(metrics["brier"],6),
                  "LogLoss",round(metrics["logloss"],6),
                  flush=True)
    result["elapsed_seconds"]=round(time.monotonic()-start,2)
    outfile=root/"ROD_options_relational_report.json"
    outfile.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print("FINISHED",json.dumps({
        "secs":result["elapsed_seconds"],
        "train_pairs":result["training_pairs"],
        "scores":{p:{k:round(v["auc"],6) for k,v in d.items()}
                  for p,d in result["results"].items()},
    },ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
