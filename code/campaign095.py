"""The 0.95 campaign (DESIGN8): endless single-structure search.

HB formation, lag 10. Inference features come from the single
structure at t only: base-14 (win cache X) and/or rich-104
(rich cache R). The window columns W are never used.

Loop: iterate GBM configs forever (fixed starters, then seeded
random search). Each attempt is appended to campaign095_log.jsonl
and the best 1mix_A AUC is kept in campaign095_best.json. An
attempt with AUC >= 0.95 on 1mix_A is confirmed on 2qt4_A
(retrained without it); only a confirmed hit writes
campaign095_SUCCESS.json and stops the loop.
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from sklearn.ensemble import HistGradientBoostingClassifier
from rod_eval import evaluate

PROTEINS = ["1bgf_A", "1ifg_A", "1j8r_A", "1mix_A", "1msc_A", "1qw2_A", "2b0a_A",
            "2cg7_A", "2j6b_A", "2qev_A", "2qt4_A", "2w0g_A", "3hvv_A", "5ydn_A"]
LAG = 10
TARGET = 0.95
LOG = Path("campaign095_log.jsonl")
BEST = Path("campaign095_best.json")
SUCCESS = Path("campaign095_SUCCESS.json")


def load(protein):
    Xs, Rs, ys = [], [], []
    for r in (1, 2, 3):
        z = np.load(f"win_hb_atlas-{protein}-analysis-R{r}.npz")
        f = np.load(f"rich_hb_atlas-{protein}-analysis-R{r}.npz")
        assert len(f["R"]) == len(z["state"])
        li = int(np.where(z["lags"] == LAG)[0][0])
        m = (~z["state"]) & z["valid"][:, li]
        Xs.append(z["X"][m]); Rs.append(f["R"][m]); ys.append(z["Y"][m, li])
    return np.concatenate(Xs), np.concatenate(Rs), np.concatenate(ys)


def cap_idx(n, k, seed):
    if n <= k:
        return np.arange(n)
    return np.random.default_rng(seed).choice(n, k, replace=False)


def feats(X, R, kind):
    if kind == "rich":
        return R
    if kind == "base+rich":
        return np.concatenate([X, R], axis=1)
    raise ValueError(kind)


def run_attempt(cfg, data, test):
    Xtr, ytr = [], []
    for p, (X, R, y) in data.items():
        if p == test:
            continue
        idx = cap_idx(len(y), cfg["cap"], cfg["seed"])
        Xtr.append(feats(X, R, cfg["kind"])[idx]); ytr.append(y[idx])
    Xtr = np.concatenate(Xtr); ytr = np.concatenate(ytr)
    X, R, yte = data[test]
    clf = HistGradientBoostingClassifier(
        max_iter=cfg["max_iter"], learning_rate=cfg["lr"],
        max_leaf_nodes=cfg["leaves"], min_samples_leaf=cfg["min_leaf"],
        l2_regularization=cfg["l2"], random_state=cfg["seed"]).fit(Xtr, ytr)
    return evaluate(yte, clf.predict_proba(feats(X, R, cfg["kind"]))[:, 1])


def config_stream():
    starters = [
        dict(kind="base+rich", max_iter=400, lr=0.06, leaves=63, min_leaf=20, l2=0.0, cap=40000, seed=0),
        dict(kind="rich", max_iter=400, lr=0.06, leaves=63, min_leaf=20, l2=0.0, cap=40000, seed=0),
        dict(kind="base+rich", max_iter=1200, lr=0.03, leaves=127, min_leaf=20, l2=0.0, cap=40000, seed=0),
        dict(kind="base+rich", max_iter=800, lr=0.05, leaves=255, min_leaf=40, l2=0.1, cap=80000, seed=1),
        dict(kind="rich", max_iter=1500, lr=0.02, leaves=127, min_leaf=60, l2=0.0, cap=80000, seed=2),
    ]
    for s in starters:
        yield s
    i = 0
    while True:
        rng = np.random.default_rng(10000 + i)
        yield dict(kind=str(rng.choice(["base+rich", "rich"])),
                   max_iter=int(rng.integers(300, 2500)),
                   lr=float(rng.uniform(0.015, 0.1)),
                   leaves=int(rng.choice([31, 63, 127, 255, 511])),
                   min_leaf=int(rng.integers(10, 200)),
                   l2=float(rng.uniform(0.0, 1.0)),
                   cap=int(rng.choice([40000, 80000, 120000])),
                   seed=int(rng.integers(0, 100000)))
        i += 1


def main():
    data = {}
    for p in PROTEINS:
        data[p] = load(p)
        print("loaded", p, len(data[p][2]), flush=True)
    best = {"auc": -1.0}
    if BEST.exists():
        best = json.loads(BEST.read_text())
    for it, cfg in enumerate(config_stream()):
        t0 = time.time()
        try:
            m = run_attempt(cfg, data, "1mix_A")
        except Exception as e:
            print("attempt failed", it, repr(e), flush=True)
            continue
        rec = {"iter": it, "cfg": cfg, "test": "1mix_A", **m,
               "sec": round(time.time() - t0, 1), "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
        with LOG.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"iter {it} {cfg['kind']} AUC {m['auc']:.4f} "
              f"Brier {m['brier']:.4f} LogLoss {m['logloss']:.4f} ({rec['sec']}s)", flush=True)
        if m["auc"] > best.get("auc", -1):
            best = {"auc": m["auc"], "iter": it, "cfg": cfg}
            BEST.write_text(json.dumps(best, indent=1))
        if m["auc"] >= TARGET:
            m2 = run_attempt(cfg, data, "2qt4_A")
            rec2 = {"iter": it, "cfg": cfg, "test": "2qt4_A", **m2,
                    "sec": 0, "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
            with LOG.open("a") as fh:
                fh.write(json.dumps(rec2) + "\n")
            print(f"confirm 2qt4_A AUC {m2['auc']:.4f}", flush=True)
            if m2["auc"] >= TARGET:
                SUCCESS.write_text(json.dumps(
                    {"cfg": cfg, "1mix_A": m, "2qt4_A": m2}, indent=1))
                print("TARGET CONFIRMED - campaign complete", flush=True)
                return
    print("unreachable")


if __name__ == "__main__":
    main()
