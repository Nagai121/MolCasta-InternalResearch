"""Distill an observed-history correction into a static-input model on ATLAS."""
import json

from joblib import load
import numpy as np
from scipy.special import expit, logit
import xgboost as xgb

from eval_fluc import metric
from research_history import DEST,columns,collect_atlas,eligible,frozen
from train_history_correction import HORIZONS
from train_target_backbone_blend import inputs

DIR=DEST/"static_distillation"


def load_features(name, roster, model):
    observed=collect_atlas(roster,model,name)
    path=DIR/f"{name}_features.npz"
    if path.exists():
        with np.load(path) as z:
            np.testing.assert_array_equal(z["groups"],observed[-1])
            return z["x"],observed
    x,_,groups=inputs(roster,include_network=True)
    np.testing.assert_array_equal(groups,observed[-1])
    np.testing.assert_allclose(x[:,0],observed[1],atol=1e-5)
    np.savez_compressed(path,x=x,groups=groups)
    return x,observed


def targets(observed,names):
    meta=json.loads((DEST/"frozen_selection.json").read_text())["chosen"]
    models={name:load(DEST/f"{name}.joblib") for name in names}
    predictions={}
    for name,estimator in models.items():
        spec=meta[name]
        predictions[name]=np.column_stack([
            estimator.predict_proba(columns(*observed[:3],t,spec["lookback_steps"],spec["summary"]))[:,1]
            for t in HORIZONS])
    return predictions


def pooled(y,p):
    return metric(y.ravel(),p.ravel())


def main():
    DIR.mkdir(exist_ok=True)
    raw=frozen()
    data={key:load_features(key,ids,raw) for key,ids in eligible().items()}
    predictions={key:targets(parts,("static","history")) for key,(_,parts) in data.items()}
    x,observed=data["train"]
    base=predictions["train"]["static"]
    teacher=predictions["train"]["history"]
    delta=logit(teacher.clip(1e-6,1-1e-6))-logit(base.clip(1e-6,1-1e-6))
    labels=observed[3]
    models={}
    trials={"static_control":pooled(data["validation"][1][3],predictions["validation"]["static"])}
    settings={"static_control":(None,0)}
    for col,depth in ((20,3),(290,3),(708,3),(708,5)):
        for mode in ("expected_shift","observed_history_soft"):
            name=f"{mode}_{col}_{depth}"
            if mode=="expected_shift":
                objective="reg:squarederror"
                train_value=delta.mean(axis=1)
                margin=None
            else:
                objective="binary:logistic"
                train_value=(0.5*teacher+0.5*labels).mean(axis=1)
                margin=logit(base.mean(axis=1).clip(1e-6,1-1e-6))
            train=xgb.QuantileDMatrix(x[:,:col],label=train_value,base_margin=margin,
                                     weight=np.sqrt(np.maximum(base.mean(axis=1)*(1-base.mean(axis=1)),.005)))
            m=xgb.train({"objective":objective,"tree_method":"hist","device":"cuda","nthread":4,
                         "max_depth":depth,"eta":.045,"min_child_weight":10,"lambda":12,
                         "subsample":.85,"colsample_bytree":.8},train,num_boost_round=220)
            m.set_param({"device":"cpu"})
            m.save_model(DIR/f"{name}.json")
            models[name]=(m,col,mode)
            for s in (0.15,0.35,0.65,1.):
                k=f"{name}_{s}"
                q=predict(models[name],data["validation"][0],predictions["validation"]["static"],s)
                trials[k]=pooled(data["validation"][1][3],q)
                settings[k]=(name,s)
            print(name,min(trials[k]["log_loss"] for k in trials if k.startswith(name)),flush=True)
    pick=min(trials,key=lambda k:trials[k]["log_loss"])
    name,s=settings[pick]
    base=predictions["test"]["static"]
    pp=base if name is None else predict(models[name],data["test"][0],base,s)
    y=data["test"][1][3]
    report={"selected":pick,"validation":trials,"test":{
        "static":pooled(y,base),"teacher":pooled(y,predictions["test"]["history"]),"student":pooled(y,pp)},
        "student_at90":metric(y[:,-1],pp[:,-1]),"static_at90":metric(y[:,-1],base[:,-1])}
    (DIR/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(pick,report["test"],report["student_at90"],flush=True)


def predict(model,x,p,strength):
    booster,col,mode=model
    if mode=="expected_shift":
        signal=booster.inplace_predict(x[:,:col])
    else:
        matrix=xgb.DMatrix(x[:,:col],base_margin=np.zeros(len(x)))
        signal=booster.predict(matrix,output_margin=True)
    return expit(logit(p.clip(1e-6,1-1e-6))+strength*signal[:,None])


if __name__=="__main__":
    main()
