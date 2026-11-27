"""Verify the same T3 time relationship in the absence of observed history."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, log_loss

from predict_history_component import marginal, pair_states

ROOT = Path(__file__).resolve().parent / "autonomous_30m"
ATLAS_TIMES = np.array([1, 5, 10, 30, 50, 90])
INDEPENDENT = (0, 0, 1)


def summarize(p, y, times, groups, coupling):
    marginal_scores = {}
    for i, time in enumerate(times):
        mask = np.isfinite(y[:, i])
        truth, pred = y[mask, i], p[mask, i]
        per_protein_ap = [average_precision_score(truth[g], pred[g])
                          for name in np.unique(groups[mask])
                          if (g := groups[mask] == name).any() and truth[g].any()]
        marginal_scores[str(int(time))] = {
            "AP": float(average_precision_score(truth, pred)),
            "macro_AP_positive_groups": float(np.mean(per_protein_ap)) if per_protein_ap else None,
            "log_loss": float(log_loss(truth, pred, labels=[0, 1])),
            "rows": len(truth)
        }

    losses = {"independent": [], "coherent": []}
    for i in range(len(times)-1):
        for j in range(i+1, len(times)):
            ok = np.isfinite(y[:, i]) & np.isfinite(y[:, j])
            state = (2*y[ok, i]+y[ok, j]).astype(int)
            for name, parameters in (("independent", INDEPENDENT), ("coherent", coupling)):
                pmf = pair_states(p[ok, i], p[ok, j], times[j]-times[i], parameters)
                losses[name].append(-np.log(pmf[np.arange(len(state)), state].clip(1e-12)))
    return {"marginal": marginal_scores,
            "pair_joint_log_loss": {k: float(np.concatenate(v).mean()) for k, v in losses.items()}}


def assess(score, d0, history, y, times, groups, model):
    coupler = model["coupling"]["parameters"]
    return {
        "static": summarize(marginal(score, d0, times, model["static"]), y, times, groups, coupler),
        "history": summarize(marginal(score, d0, times, model["history"], history), y, times, groups, coupler),
    }


def main():
    model = json.loads((ROOT / "component_model.json").read_text())
    records = {}
    with np.load(ROOT/"atlas_test.npz") as z:
        records["atlas_held"] = assess(z["a0"], z["a1"], z["a2"], z["a3"], ATLAS_TIMES, z["a4"], model)
    for name in ("80", "110", "150", "bpti", "fs"):
        with np.load(ROOT/"history_ablation"/f"evidence_{name}.npz") as z:
            records[name] = assess(z["score"],z["d0"],z["history"],z["y"],z["horizons"],z["g"],model)
    for name, record in records.items():
        print(name, {arm: row["pair_joint_log_loss"] for arm,row in record.items()})
    (ROOT/"static_relation_audit.json").write_text(json.dumps(records, indent=2)+"\n")


if __name__ == "__main__":
    main()
