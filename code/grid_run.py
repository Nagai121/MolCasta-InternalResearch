"""Grid evaluation: phenomenon x task x horizon, plus learning curves.
Reads phen_*.npz caches; writes results/grid_results.csv and
results/curve_results.csv incrementally."""
import sys, csv, os
import numpy as np
sys.path.insert(0, ".")
from phenomena import build_phen, LAGS
from rod_eval import evaluate
from sklearn.ensemble import HistGradientBoostingClassifier

TRAIN = ["1bgf_A", "1ifg_A", "1j8r_A", "1msc_A", "1qw2_A", "2b0a_A", "2cg7_A",
         "2j6b_A", "2qev_A", "2qt4_A", "2w0g_A", "3hvv_A", "5ydn_A"]
TEST = ["1mix_A"]
CAP = 40_000
GBM = dict(max_iter=400, learning_rate=0.06, max_leaf_nodes=63, random_state=0)
os.makedirs("results", exist_ok=True)

def load_all(phen, prots):
    X, S, Y, V, pid = [], [], [], [], []
    for pi, p in enumerate(prots):
        for r in ("R1", "R2", "R3"):
            x, s, y, v, _ = build_phen(f"atlas-{p}-analysis-{r}", phen)
            X.append(x); S.append(s); Y.append(y); V.append(v)
            pid.append(np.full(len(s), pi))
    return (np.concatenate(X), np.concatenate(S), np.concatenate(Y),
            np.concatenate(V), np.concatenate(pid))

def cap_mask(pid, mask, cap=CAP, seed=0):
    idx = np.where(mask)[0]
    out = []
    rng = np.random.default_rng(seed)
    for p in np.unique(pid[idx]):
        sel = idx[pid[idx] == p]
        if len(sel) > cap:
            sel = rng.choice(sel, cap, replace=False)
        out.append(sel)
    return np.concatenate(out)

def run_cell(phen, group, li, Xtr, Str, Ytr, Vtr, pidtr, Xte, Ste, Yte, Vte, writer, tag_prefix=""):
    lag = int(LAGS[li])
    if group == "form":
        mtr = Vtr[:, li] & ~Str; mte = Vte[:, li] & ~Ste
        ytr = Ytr[:, li]; yte = Yte[:, li]
    else:  # bonded at t: fit dissociation (label = not bonded later)
        mtr = Vtr[:, li] & Str; mte = Vte[:, li] & Ste
        ytr = ~Ytr[:, li]; yte = ~Yte[:, li]
    if ytr[mtr].sum() < 50 or (~ytr[mtr]).sum() < 50 or mte.sum() < 100:
        print(f"skip {phen} {group} lag{lag}: too few samples", flush=True)
        return
    sel = cap_mask(pidtr, mtr)
    m = HistGradientBoostingClassifier(**GBM)
    m.fit(Xtr[sel], ytr[sel])
    p = m.predict_proba(Xte[mte])[:, 1]
    base = float(ytr[sel].mean())
    met = evaluate(yte[mte], p)
    bmet = evaluate(yte[mte], np.full(mte.sum(), base))
    tasks = [("formation" if group == "form" else "dissociation", met, bmet, yte[mte])]
    if group == "bond":
        pmet = evaluate(~yte[mte], 1 - p)
        pbmet = evaluate(~yte[mte], np.full(mte.sum(), 1 - base))
        tasks.append(("persistence", pmet, pbmet, ~yte[mte]))
    for task, mm, bm, yy in tasks:
        writer.writerow([phen, task, lag, lag / 10, len(sel), int(mte.sum()),
                         round(float(yy.mean()), 4),
                         round(mm["auc"], 4), round(mm["brier"], 4), round(mm["logloss"], 4), round(mm["ece"], 4),
                         round(bm["brier"], 4), round(bm["logloss"], 4), round(bm["ece"], 4)])
        print(f"{phen:8s} {task:12s} lag {lag/10:5.1f} ns  AUC {mm['auc']:.4f}  Brier {mm['brier']:.4f}  "
              f"LogLoss {mm['logloss']:.4f}  ECE {mm['ece']:.4f}  (n_test {int(mte.sum())})", flush=True)

def main():
    grid_path = "results/grid_results.csv"
    new = not os.path.exists(grid_path)
    gf = open(grid_path, "a", newline="")
    gw = csv.writer(gf)
    if new:
        gw.writerow(["phenomenon", "task", "lag_frames", "lag_ns", "n_train", "n_test",
                     "pos_rate_test", "auc", "brier", "logloss", "ece",
                     "base_brier", "base_logloss", "base_ece"])
    for phen in ("hb", "salt", "contact"):
        Xtr, Str, Ytr, Vtr, pidtr = load_all(phen, TRAIN)
        Xte, Ste, Yte, Vte, _ = load_all(phen, TEST)
        for group in ("form", "bond"):
            for li in range(len(LAGS)):
                run_cell(phen, group, li, Xtr, Str, Ytr, Vtr, pidtr, Xte, Ste, Yte, Vte, gw)
        gf.flush()
    gf.close()
    print("GRID_DONE", flush=True)
    # learning curves: vary number of training proteins
    curve_path = "results/curve_results.csv"
    new = not os.path.exists(curve_path)
    cf = open(curve_path, "a", newline="")
    cw = csv.writer(cf)
    if new:
        cw.writerow(["phenomenon", "task", "lag_frames", "lag_ns", "n_proteins", "n_train",
                     "auc", "brier", "logloss", "ece"])
    for phen, group in (("hb", "form"), ("hb", "bond"), ("contact", "form")):
        Xtr, Str, Ytr, Vtr, pidtr = load_all(phen, TRAIN)
        Xte, Ste, Yte, Vte, _ = load_all(phen, TEST)
        for li in (2, 5, 8):  # 0.5, 5, 50 ns
            lag = int(LAGS[li])
            if group == "form":
                mtr = Vtr[:, li] & ~Str; mte = Vte[:, li] & ~Ste
                ytr = Ytr[:, li]; yte = Yte[:, li]; task = "formation"
            else:
                mtr = Vtr[:, li] & Str; mte = Vte[:, li] & Ste
                ytr = ~Ytr[:, li]; yte = ~Yte[:, li]; task = "dissociation"
            for k in (1, 3, 7, 13):
                sel_all = cap_mask(pidtr, mtr & (pidtr < k))
                m = HistGradientBoostingClassifier(**GBM)
                m.fit(Xtr[sel_all], ytr[sel_all])
                p = m.predict_proba(Xte[mte])[:, 1]
                mm = evaluate(yte[mte], p)
                cw.writerow([phen, task, lag, lag / 10, k, len(sel_all),
                             round(mm["auc"], 4), round(mm["brier"], 4),
                             round(mm["logloss"], 4), round(mm["ece"], 4)])
                cf.flush()
                print(f"curve {phen} {task} lag {lag/10} ns proteins {k}: AUC {mm['auc']:.4f}", flush=True)
    cf.close()
    print("CURVES_DONE", flush=True)

if __name__ == "__main__":
    main()
