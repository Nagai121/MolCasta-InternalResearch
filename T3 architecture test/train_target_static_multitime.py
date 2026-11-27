"""Use shared CatBoost splits for three horizon bands, with no inference MD."""
import json
import numpy as np
from catboost import CatBoostRegressor
from scipy.special import expit, logit

from run_1_to_30ns import evaluate
from train_t3i0001 import roster
from train_target_anchored import frozen_score
from train_target_backbone_blend import inputs
from train_target_boosted import OUT, CENTERS, curve, joint_with_marginals
from train_target_contact_network import dataset
from train_target_dense_blend import load_heads
from train_target_static_gating import CatHybrid
import xgboost as xgb

DEST = OUT / "static_multitime"


def expand(anchors):
    anchors = anchors.clip(1e-6, 1-1e-6)
    src = logit(anchors)
    t = np.arange(1, 31)
    i = np.where(t <= 15, 0, 1)
    w = ((t - np.array([5, 15])[i]) / 10).clip(0, 1)
    return expit((1-w)*src[:,i] + w*src[:,i+1])


def main():
    DEST.mkdir(exist_ok=True)
    split = roster()
    train, val, test = (dataset(s, split[s]) for s in ("train","val","test"))
    rx, ry = [], []
    for replicate in ("r2", "r3"):
        for p in split["train"]:
            with np.load(OUT/"replica_augmentation"/replicate/f"{p}.npz") as cache:
                rx.append(cache["x"])
                ry.append(cache["y"])
    x = np.concatenate((train[0], *rx))
    y = np.concatenate((train[1], *ry))
    weight = np.r_[np.ones(len(train[1])), np.full(len(y)-len(train[1]), 0.5)]
    targets = y.reshape(len(y),3,10).mean(-1)
    del rx, ry, y
    config = OUT/"static_catboost_augmented"
    metadata = json.loads((config/"results.json").read_text())
    existing = xgb.Booster()
    existing.load_model(OUT/metadata["reference_model"])
    existing.set_param({"device":"cpu"})
    reference = CatHybrid(existing, config)

    def base(data):
        p = expit(reference.inplace_predict(data[0], predict_type="margin"))
        return np.broadcast_to(p[:,None], data[1].shape)

    base_val = base(val)
    trials = {"reference": evaluate(val[1], base_val, val[2])["mean"]}
    models, choices = {}, {"reference": (None, 0)}
    columns = np.sort(np.array([int(k[1:]) for k,v in sorted(
        existing.get_score(importance_type="total_gain").items(), key=lambda row: -row[1])[:128]]))
    for d in (6, 8):
        model = CatBoostRegressor(
            loss_function="MultiRMSE", iterations=420, depth=d, learning_rate=0.08,
            random_seed=17, l2_leaf_reg=8, task_type="GPU", devices="0",
            verbose=False, allow_writing_files=False,
        )
        model.fit(x[:, columns], targets, sample_weight=weight)
        model.save_model(str(DEST/f"depth{d}.cbm"))
        models[d] = model
        candidate = expand(model.predict(val[0][:,columns]))
        for w in (0.2,0.4,0.6,1):
            key = f"depth{d}_w{w}"
            trials[key] = evaluate(val[1],(1-w)*base_val+w*candidate,val[2])["mean"]
            choices[key] = (d,w)
        print(d,trials[f"depth{d}_w0.2"],flush=True)
    best = max(trials,key=lambda k:trials[k]["auprc"])
    depth, alpha = choices[best]

    def score(data):
        baseline = base(data)
        return baseline if depth is None else (1-alpha)*baseline+alpha*expand(models[depth].predict(data[0][:,columns]))

    seen = {p.split("_")[0] for names in split.values() for p in names}
    candidates = json.loads((OUT/"physical_results.json").read_text())["split"]["validation"]
    tune_ids = [p for p in candidates if p.split("_")[0] not in seen]
    tune = inputs(tune_ids,include_network=True)
    a,b = score(tune), frozen_score(tune[2])
    tuned = {w:evaluate(tune[1], mix(a,b,w), tune[2])["mean"] for w in (0,0.1,0.2,0.35,0.5,0.65,0.8,1)}
    w = max(tuned,key=lambda k:tuned[k]["auprc"])
    scratch = score(test)
    p = mix(scratch,frozen_score(test[2]),w)
    heads = load_heads("dense_static_relation",len(CENTERS))
    both = curve(np.column_stack([m.inplace_predict(test[0][:,:290]) for m in heads]),np.arange(1,30))
    j = joint_with_marginals(p,both)
    np.testing.assert_allclose(j.sum(-1),1,atol=1e-6)
    np.testing.assert_allclose(j[...,2:].sum(-1),p[:,:-1],atol=1e-6)
    np.testing.assert_allclose(j[...,1]+j[...,3],p[:,1:],atol=1e-6)
    record = {"training_rows":len(x),"columns":columns.tolist(),"selected":best,"validation":trials,
              "blend_weight":w,"blend_panel":tune_ids,"blend_validation":tuned,
              "scratch_test":evaluate(test[1],scratch,test[2])["mean"],
              "test":evaluate(test[1],p,test[2],j)}
    (DEST/"results.json").write_text(json.dumps(record,indent=2)+"\n")
    np.savez_compressed(DEST/"predictions.npz",groups=test[2],p_formed=p,p_states=j)
    print(best,trials[best],w,record["scratch_test"],record["test"]["mean"],flush=True)


def mix(a,b,w):
    return expit(w*logit(a.clip(1e-6,1-1e-6))+(1-w)*logit(b.clip(1e-6,1-1e-6))[:,None])


if __name__ == "__main__":
    main()
