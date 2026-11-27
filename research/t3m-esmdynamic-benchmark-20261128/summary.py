"""Aggregate performance by protein, preserving pairing and shared trajectories."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

METRICS = {"auprc": 1, "auroc": 1, "brier": -1, "log_loss": -1, "ece_10": -1}
BRIDGES=("occupancy_only","occupancy_ctmc_tail600","occupancy_mixture_ctmc_tail600",
         "kinetic_ctmc_tail600","dynamic_head_time_agnostic")
HORIZONS=(1,5,10,30,50,90)


def paired_summary(rows, seed=811):
    out={}
    for k in METRICS:
        values=np.array([v[k] for v in rows.values() if k in v])
        signed=values[np.abs(values)>1e-10]
        result={"n_proteins":len(values), "delta_by_protein":{name:v[k] for name,v in rows.items() if k in v}}
        if len(values):
            result["mean_delta_favors_t3m_if_positive"]=float(values.mean())
        if len(signed)>=5:
            result["paired_two_sided_sign_p"]=float(binomtest((signed>0).sum(),len(signed),.5).pvalue)
        if len(values)>=5:
            ix=np.random.default_rng(seed).integers(len(values),size=(10000,len(values)))
            result["cluster_percentile_95"]=np.quantile(values[ix].mean(1),[.025,.975]).tolist()
        out[k]=result
    return out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("metrics",type=Path,nargs="+")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--include",nargs="+")
    args=ap.parse_args()
    data={}
    for p in args.metrics:
        record=json.loads(p.read_text())
        if record["status"]!="paired":
            raise ValueError(f"{p} is not a paired result")
        data.update(record["cases"])
    if args.include is not None and not set(args.include).issubset(data):
        raise ValueError("Missing requested cases")
    names=sorted(args.include or data)
    result={}
    for definition in ("ca_8_common","heavy_4.5_common"):
        result[definition]={}
        for phenom in ("ct_form","ct_diss"):
            result[definition][phenom]={}
            for bridge in BRIDGES:
                rows={}
                for case in names:
                    scores=data[case]["scores"][phenom][definition]
                    values={k:[] for k in METRICS}
                    for h in HORIZONS:
                        t=scores[str(h)]["t3m"]
                        e=scores[str(h)][bridge]
                        for k,sign in METRICS.items():
                            if t.get(k) is not None and e.get(k) is not None:
                                values[k].append(sign*(t[k]-e[k]))
                    rows[case]={k:float(np.mean(v)) for k,v in values.items() if v}
                result[definition][phenom][bridge]=paired_summary(rows)
    primary = []
    for definition, phenomena in result.items():
        for event, bridges in phenomena.items():
            row=bridges["occupancy_ctmc_tail600"]["auprc"]
            if "paired_two_sided_sign_p" in row:
                primary.append((row["paired_two_sided_sign_p"], definition, event, row))
    adjusted=0.
    for rank,(p, _, _, row) in enumerate(sorted(primary, key=lambda item:item[:3])):
        adjusted=max(adjusted,min(1.,p*(len(primary)-rank)))
        row["holm_p_for_four_primary_auprc_comparisons"]=adjusted
    protocol={"cases":names,"time_horizons":HORIZONS,
              "target":"Mean of valid times per protein, then equal protein weight. The four primary AUPRC sign tests use Holm correction when available; all other tests and 95% intervals are exploratory. Input must contain at most one case per protein family."}
    args.out.write_text(json.dumps({"protocol":protocol,"results":result},indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
