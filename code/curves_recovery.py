"""Run only the curve fits missing from results/curve_results.csv
(the original grid_run.py was killed by a runtime restart after
finishing the grid and 23 of 36 curve fits)."""
import sys, csv, os
import numpy as np
sys.path.insert(0, ".")
from grid_run import load_all, cap_mask, TRAIN, TEST, GBM
from phenomena import LAGS
from rod_eval import evaluate
from sklearn.ensemble import HistGradientBoostingClassifier

path = "results/curve_results.csv"
rows = list(csv.DictReader(open(path)))
have = {(r["phenomenon"], r["task"], float(r["lag_ns"]), int(r["n_proteins"])) for r in rows}
cf = open(path, "a", newline="")
cw = csv.writer(cf)
for phen, group in (("hb", "bond"), ("contact", "form")):
    Xtr, Str, Ytr, Vtr, pidtr = load_all(phen, TRAIN)
    Xte, Ste, Yte, Vte, _ = load_all(phen, TEST)
    for li in (2, 5, 8):
        lag = int(LAGS[li])
        if group == "form":
            mtr = Vtr[:, li] & ~Str; mte = Vte[:, li] & ~Ste
            ytr = Ytr[:, li]; yte = Yte[:, li]; task = "formation"
        else:
            mtr = Vtr[:, li] & Str; mte = Vte[:, li] & Ste
            ytr = ~Ytr[:, li]; yte = ~Yte[:, li]; task = "dissociation"
        for k in (1, 3, 7, 13):
            if (phen, task, lag / 10, k) in have:
                continue
            sel = cap_mask(pidtr, mtr & (pidtr < k))
            m = HistGradientBoostingClassifier(**GBM)
            m.fit(Xtr[sel], ytr[sel])
            p = m.predict_proba(Xte[mte])[:, 1]
            mm = evaluate(yte[mte], p)
            cw.writerow([phen, task, lag, lag / 10, k, len(sel),
                         round(mm["auc"], 4), round(mm["brier"], 4),
                         round(mm["logloss"], 4), round(mm["ece"], 4)])
            cf.flush()
            print(f"curve {phen} {task} lag {lag/10} ns proteins {k}: AUC {mm['auc']:.4f}", flush=True)
cf.close()
print("CURVES_RECOVERY_DONE", flush=True)
