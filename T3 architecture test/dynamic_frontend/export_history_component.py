"""Export research-selected calibrators and verify portable inference."""
import json

from joblib import load
import numpy as np

from predict_history_component import marginal,pair_states
from research_history import DEST,columns


def main():
    record=json.loads((DEST/"frozen_selection.json").read_text())["chosen"]
    relation=json.loads((DEST/"coherent_relations.json").read_text())
    model={"model":"T3 observed-history research component","time_unit":"ns",
           "horizon_input_cap_ns":90,"lookback_spacing_ps":100,"lookback_frames":11,
           "coupling":{k:relation[k] for k in ("selected","parameters","parameter_names")}}
    with np.load(DEST/"atlas_test.npz") as z:
        p0,d0,h=z["a0"],z["a1"],z["a2"]
    times=[1,15,30,90,100,990]
    for name,cfg in record.items():
        estimator=load(DEST/f"{name}.joblib")
        scaler,regression=estimator.named_steps["standardscaler"],estimator.named_steps["logisticregression"]
        config={**cfg,"mean":scaler.mean_.tolist(),"scale":scaler.scale_.tolist(),
                "coef":regression.coef_[0].tolist(),"intercept":float(regression.intercept_[0])}
        forecast=marginal(p0,d0,times,config,h)
        expected=np.column_stack([estimator.predict_proba(columns(
            p0,d0,h,t,cfg["lookback_steps"],cfg["summary"]))[:,1] for t in times])
        np.testing.assert_allclose(forecast,expected,atol=1e-7)
        j=pair_states(forecast[:,:-1],forecast[:,1:],np.diff(times),model["coupling"]["parameters"])
        np.testing.assert_allclose(j.sum(-1),1,atol=1e-7)
        np.testing.assert_allclose(j[...,2]+j[...,3],forecast[:,:-1],atol=1e-7)
        np.testing.assert_allclose(j[...,1]+j[...,3],forecast[:,1:],atol=1e-7)
        model[name]=config
    (DEST/"component_model.json").write_text(json.dumps(model,indent=2)+"\n")
    np.savez_compressed(DEST/"component_example_input.npz",score=p0[:25],d0=d0[:25],history=h[:25])
    print("Portable component: verified",len(p0),"candidates across",len(times),"query times")


if __name__=="__main__":
    main()
