"""Paired uncertainty and fixed-work audit for equivalent native-MD budgets."""
import json

import numpy as np
import torch

from tseries.data import TEST
from .audit import paired_ap
from .explore import record,score
from .ga_evidence300 import arrays,infer
from .ga_native240 import CONFIRM
from .t2i0001_speed_fresh import PROTEINS
from .t2i_budget300 import DEST,SCHEDULES,acquire,matrix,old_model


def main():
    torch.set_num_threads(3)
    d=json.loads((DEST/"development.json").read_bytes())["trial"]
    if len(d)!=300:
        raise RuntimeError("300 runs required")
    old=old_model()
    report={}
    for ids,label in ((CONFIRM,"earlier3"),(TEST,"earlier4"),(PROTEINS,"earlier2")):
        rows,_=acquire(ids)
        y=np.concatenate([r["y"] for r in rows])
        base=np.concatenate([r["frozen"] for r in rows])
        reference=infer(arrays(rows,100)["basic"],base,old)
        reference_score=score(rows,reference)
        k=reference_score["r80"]
        def positives(p):
            return int(y[np.argsort(-p,kind="stable")[:k]].sum())
        panel={}
        for w,n in SCHEDULES[:3]:
            key=f"{w}/{n}/basic/temperature"
            state=torch.load(DEST/d[key]["checkpoint"],map_location="cpu",weights_only=True)
            p=infer(matrix(rows,w,n)["basic"],base,state)
            panel[key]=dict(metrics=score(rows,p),ci95_ap_delta=paired_ap(rows,p,{"T2I0001":reference}),
                            same_work=dict(candidates=k,current_positives=positives(reference),
                                           candidate_positives=positives(p)))
        report[label]=panel
    record(DEST/"matched_audit.json",report)


if __name__=="__main__":
    main()
