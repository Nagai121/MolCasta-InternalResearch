"""Paired cost and incremental distance-ROD checks for the native MD sweep."""
import json

import numpy as np
from scipy.special import expit, logit

from tseries.data import TEST
from .audit import paired_ap
from .explore import record, score
from .ga_native240 import CONFIRM, DEST, DEV, SAMPLES, WINDOWS, signals, simulate


def main():
    selection=json.loads((DEST/"locked.json").read_bytes())["selection"]
    key=next(n for n in selection if "/md_plus_rod/" in n)
    w,b,_,strength=key.split("/")
    window,branches=int(w[:-2]),int(b[0])
    paired={}
    for proteins,label in ((DEV,"development"),(CONFIRM,"first_native"),(TEST,"previous_pilot")):
        rows,timing=simulate(proteins)
        p=np.concatenate([r["frozen"] for r in rows])
        fields=[signals(p,window,branches) for p in rows]
        lo=logit(p.clip(1e-6,1-1e-6))
        def apply(k):
            return expit(lo+float(strength)*np.concatenate([r[k] for r in fields]))
        md,hybrid=apply("closing"),apply("md_plus_rod")
        delta=paired_ap(rows,hybrid,{"same_md_only":md,"frozen":p})
        duration_curve={}
        for t in WINDOWS:
            q=np.concatenate([signals(row,t,2)["occupancy"] for row in rows])
            duration_curve[str(t)]=score(rows,expit(lo+.5*q))
        costs={}
        for n in (1,2):
            for t in (5,10,25,50,100):
                i=SAMPLES.index(t)
                total=[r["prep"]+sum(r["contexts"][:n])+
                       np.asarray(r["integrated_seconds"])[:n,i].sum() for r in timing]
                production=[np.asarray(r["integrated_seconds"])[:n,i].sum() for r in timing]
                costs[f"{t}ps/{n}seed"]=dict(total_median=float(np.median(total)),
                                            production_median=float(np.median(production)))
        paired[label]=dict(proteins=proteins,md=score(rows,md),hybrid=score(rows,hybrid),
                           paired_delta_ci95=delta,cost=costs,
                           fixed_occupancy_duration_curve=duration_curve)
    record(DEST/"paired_audit.json",dict(locked=key,panels=paired))


if __name__=="__main__":
    main()
