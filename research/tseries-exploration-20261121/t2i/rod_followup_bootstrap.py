"""Descriptive paired protein-bootstrap intervals for locked ROD follow-up models."""
import json

import numpy as np
from sklearn.metrics import average_precision_score

from . import rod_scratch50 as pilot
from .rod_scratch240 import OUT


def compare(y, p, q, proteins, draws=1600):
    names,groups=np.unique(proteins,return_inverse=True)
    by={}
    for i,name in enumerate(names):
        keep=groups==i
        if y[keep].any():
            by[str(name)]=float(average_precision_score(y[keep],p[keep])-
                                average_precision_score(y[keep],q[keep]))
    rng=np.random.default_rng(8190)
    boots=[]
    for counts in rng.multinomial(len(names),np.full(len(names),1/len(names)),size=draws):
        w=counts[groups]
        if w@y and w@(~y):
            boots.append(average_precision_score(y,p,sample_weight=w)-
                         average_precision_score(y,q,sample_weight=w))
    return dict(pooled_delta=float(average_precision_score(y,p)-average_precision_score(y,q)),
                percentile_95=np.quantile(boots,[.025,.975]).tolist(),by_protein=by,
                improved=sum(v>0 for v in by.values()),protein_count=len(by),bootstrap_draws=len(boots))


def main():
    scratch=json.loads((OUT/"selection.json").read_bytes())["best"]["id"]
    anchored=OUT/"anchored-selection.json"
    adapter=json.loads(anchored.read_bytes())["best"]["id"] if anchored.exists() else None
    report={}
    for tag in ("ga841-fresh-panel","ga1145-prospective"):
        with np.load(pilot.OUT/f"{tag}-S50.npz") as base,np.load(OUT/f"{tag}-{scratch}.npz") as new:
            for k in ("pair","label","protein","origin"):
                np.testing.assert_array_equal(base[k],new[k])
            y=base["label"]
            gp=base["protein"]
            values={f"{scratch}-S50":compare(y,new["prediction"],base["prediction"],gp)}
            if adapter:
                with np.load(OUT/"frozen-aligned.npz") as ref,np.load(OUT/f"{tag}-{adapter}.npz") as mm:
                    for k in ("pair","label","protein","origin"):
                        np.testing.assert_array_equal(base[k],mm[k])
                    values[f"{adapter}-T1I2007"]=compare(y,mm["prediction"],ref[tag],gp)
                    values[f"{scratch}-T1I2007"]=compare(y,new["prediction"],ref[tag],gp)
            report[tag]=values
    additional=OUT/"ga351-panel.npz"
    if additional.exists():
        with np.load(additional) as z:
            pairs=[(scratch,"S50"),(scratch,"T1I2007")]
            if adapter:
                pairs.append((adapter,"T1I2007"))
            report["ga351"]={f"{a}-{b}":compare(z["label"],z[a],z[b],z["protein"]) for a,b in pairs}
    (OUT/"protein-bootstrap.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    for tag, values in report.items():
        print(tag,{k:(v["pooled_delta"],v["percentile_95"],v["improved"],v["protein_count"])
                   for k,v in values.items()},flush=True)


if __name__=="__main__":
    main()

