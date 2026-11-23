"""Isolate the evidence features from the calibration/readout change."""
import json

import numpy as np
import torch

from tseries.data import TEST
from .audit import paired_ap
from .explore import record,score
from .ga_evidence300 import DEST,arrays,infer
from .ga_native240 import CONFIRM,simulate


def main():
    torch.set_num_threads(3)
    log=json.loads((DEST/"development.json").read_bytes())
    pairs=(("100/window_stability/gated","100/basic/gated"),
           ("100/agreement_gate/temperature","100/basic/temperature"),
           ("100/competition/temperature","100/basic/temperature"),
           ("100/rod_control/temperature","100/basic/temperature"))
    results={}
    for ids,label in ((CONFIRM,"new_native"),(TEST,"previous")):
        rows,_=simulate(ids)
        p=np.concatenate([r["frozen"] for r in rows])
        views=arrays(rows,100)
        predictions={}
        for key in dict.fromkeys(k for pair in pairs for k in pair):
            _,view,_=key.split("/")
            state=torch.load(DEST/log["trials"][key]["checkpoint"],map_location="cpu",weights_only=True)
            predictions[key]=infer(views[view],p,state)
        result={}
        for kind,reference in pairs:
            a,b=predictions[kind],predictions[reference]
            result[kind]=dict(reference=reference,score=score(rows,a),reference_score=score(rows,b),
                              ap_delta_ci=paired_ap(rows,a,{"matched_basic":b}))
        results[label]=result
    record(DEST/"ablation.json",results)


if __name__=="__main__":
    main()
