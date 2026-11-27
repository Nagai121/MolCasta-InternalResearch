"""Evaluate released ESMDynamic heads on native labels and audit label discordance."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score
import torch

from score import metrics


def compare(pairs, y, p):
    outcome=metrics(y,p)
    binary=p>.5
    outcome.update({
        "balanced_accuracy_at_0_5":float(balanced_accuracy_score(y,binary)) if np.unique(y).size==2 else None,
        "f1_at_0_5":float(f1_score(y,binary,zero_division=0)),
        "precision_at_0_5":float(precision_score(y,binary,zero_division=0)),
        "recall_at_0_5":float(recall_score(y,binary,zero_division=0)),
    })
    if y.any() and binary.any():
        l1=cKDTree(pairs[y]).query(pairs[binary],p=1)[0]
        outcome["nearest_positive_l1"]={"mean":float(l1.mean()),"median":float(np.median(l1)),
                                      "within_5_fraction":float((l1<=5).mean()),
                                      "counts":np.bincount(l1.astype(int)).tolist()}
    return outcome


def case(folder, raw):
    with np.load(folder/"truth.npz") as gt, np.load(folder/"molcasta.npz") as t3m:
        pairs=gt["pairs"]
        i,j=pairs.T
        head=np.asarray(raw["dynamic_prob"][0],dtype=float)
        e=(head[i,j]+head[j,i])/2
        occ=np.asarray(raw["frequency_pred"][0],dtype=float)
        e_occ=(occ[i,j]+occ[j,i])/2
        slots={tuple(p):i for i,p in enumerate(pairs)}
        heavy=gt["heavy_distance"]<=4.5
        ca=gt["ca_distance"]<8
        picked, snapshots, t_occ = [], [], []
        for arm in ("ct_form","ct_diss"):
            row=np.array([slots[tuple(p)] for p in np.sort(t3m[arm+"_pair"],axis=1)])
            agree=heavy[row,0]==ca[row,0]
            p=t3m[arm+"_probs"][agree].astype(float)
            picked.extend(row[agree])
            snapshots.extend(1-np.prod(1-p,axis=1))
            t_occ.extend(p.mean(1) if arm=="ct_form" else 1-p.mean(1))
        take=np.asarray(picked)
        p_t=np.asarray(snapshots)
        occ_t=np.asarray(t_occ)
        if len(set(take))!=len(take):
            raise ValueError("Duplicated T3M candidate")
        results={}
        for tag in ("", "_90"):
            if "dynamic"+tag not in gt.files:
                continue
            y=gt["dynamic"+tag]
            f=gt["occupancy"+tag]
            d=compare(pairs,y,e)
            d["occupancy_rmse"]=float(np.sqrt(np.mean((f-e_occ)**2)))
            e_subset=compare(pairs[take],y[take],e[take])
            e_subset["occupancy_rmse"]=float(np.sqrt(np.mean((f[take]-e_occ[take])**2)))
            t_subset=compare(pairs[take],y[take],p_t)
            t_subset["six_snapshot_proxy_occupancy_rmse"]=float(np.sqrt(np.mean((f[take]-occ_t)**2)))
            results[tag or "full_window"]={"esm_all_pairs":d,"esm_common":e_subset,"t3m_proxy_common":t_subset}
        for col, horizon in enumerate(gt["times_ns"],start=1):
            results.setdefault("label_discordance",{})[int(horizon)]={
                "n":len(take),"n_disagree":int(np.sum(heavy[take,col]!=ca[take,col])),
                "n_positive_heavy":int(heavy[take,col].sum()),"n_positive_ca":int(ca[take,col].sum())}
    return results


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("cases",type=Path)
    cli.add_argument("esm",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--include",nargs="+")
    args=cli.parse_args()
    all_cases={}
    for folder in sorted(args.cases.iterdir()):
        if args.include is not None and folder.name not in args.include:
            continue
        if not (folder/"molcasta.npz").exists():
            continue
        name=folder.name
        bundle=args.esm/name/(name+"_all_outputs.pt")
        all_cases[name]=case(folder,torch.load(bundle,weights_only=False,map_location="cpu"))
    args.out.write_text(json.dumps(all_cases,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
