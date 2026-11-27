"""Evaluate frozen, static T3 configurations across the complete E05 roster."""
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from run_1_to_30ns import evaluate
from train_t3i0001 import M01, PRIOR, roster
from train_target_anchored import frozen_score
from train_target_backbone_blend import inputs
from train_target_boosted import OUT, CENTERS, curve, joint_with_marginals
from train_target_dense_blend import load_heads
from train_target_static_gating import CatHybrid, context, features


def main():
    directory = OUT / "static_catboost_augmented"
    record = json.loads((directory/"results.json").read_text())
    gate = json.loads((directory/"gating/results.json").read_text())["gate"]
    booster = xgb.Booster()
    booster.load_model(OUT/record["reference_model"])
    booster.set_param({"device":"cpu"})
    model = CatHybrid(booster, directory)
    with np.load(M01/"runs_t1i2007_e05/t1i2007_e05_preds.npz") as archive:
        proteins = sorted(key.removesuffix("_p2007") for key in archive.files if key.endswith("_p2007"))
    x,y,groups = inputs(proteins, include_network=True)
    base = logit(frozen_score(groups).clip(1e-6,1-1e-6))
    scratch = model.inplace_predict(x, predict_type="margin")
    t2 = np.broadcast_to(expit(base[:,None]), y.shape)
    direct = np.broadcast_to(expit(scratch[:,None]), y.shape)
    w = record["weight_scratch"]
    blended = np.broadcast_to(expit(((1-w)*base+w*scratch)[:,None]), y.shape)
    if "fixed" in gate:
        coeff = gate["fixed"]
    else:
        scale = StandardScaler()
        scale.mean_,scale.scale_=np.asarray(gate["context_mean"]),np.asarray(gate["context_scale"])
        scale.n_features_in_=len(scale.mean_)
        design = features(context(x,groups),np.clip(scratch-base,-4,4),
                          np.linspace(-1,1,30),scale)
        coeff = expit(design[...,gate["columns"]]@np.asarray(gate["coef"]))
    timed = np.broadcast_to(expit(base[:,None]+coeff*(scratch-base)[:,None]),y.shape)

    prior = PRIOR/"runs/hb_single_structure"
    def ids(values):
        return {p.split("_")[0] for p in values}
    known = ids(
        item for file in (*prior.glob("*panel.json"),prior/"validation10.json",prior/"selections/T1I2007/test.json")
        for item in json.loads(file.read_text())["proteins"]
    )
    splits = roster()
    selection_overlap = known | ids([*splits["train"],*splits["val"],*record["blend_panel"]])
    study = {"all": np.ones(len(y),bool),
             "excludes_known_model_selection_pdbs": np.array([p.split("_")[0] not in selection_overlap for p in groups]),
             "also_excludes_previous_t3_exploration_pdbs": np.array([
                 p.split("_")[0] not in selection_overlap|ids(splits["test"]) for p in groups
             ])}
    relation = load_heads("dense_static_relation",len(CENTERS))
    both = curve(np.column_stack([m.inplace_predict(x[:,:290]) for m in relation]),np.arange(1,30))
    reports = {}
    for name, mask in study.items():
        result = {"pdbs": np.unique(groups[mask]).tolist(), "candidates": int(mask.sum()), "models": {}}
        for label, p in (("2007",t2),("scratch",direct),("fixed_mix",blended),("time_gate",timed)):
            expanded = p[mask]
            joint = None if label == "2007" else joint_with_marginals(expanded,both[mask])
            if joint is not None:
                np.testing.assert_allclose(joint.sum(-1),1,atol=1e-6)
                np.testing.assert_allclose(joint[...,2:].sum(-1),expanded[:,:-1],atol=1e-6)
                np.testing.assert_allclose(joint[...,1]+joint[...,3],expanded[:,1:],atol=1e-6)
            m=evaluate(y[mask],expanded,groups[mask],joint)
            result["models"][label] = m
        reports[name] = result
        print(name,len(result["pdbs"]),result["candidates"],
              [(k,round(v["mean"]["auprc"],6),round(v["mean"]["review_at_80"],1))
               for k,v in result["models"].items()],flush=True)
    (OUT/"eval_e05_49_static.json").write_text(json.dumps(reports,indent=2)+"\n")


if __name__ == "__main__":
    main()
