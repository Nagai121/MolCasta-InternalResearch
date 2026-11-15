"""Experiment B: ROD iterative re-evaluation via stacked rounds.

HB formation, lag 10 (1 ns), train 13 proteins / test 1mix_A,
identical samples (win_hb caches). Round 0 = base HistGBM on the
14 base features. Each later round adds, per candidate, its own
previous-round score plus competition statistics of the other
candidates sharing the same donor atom / acceptor atom / donor
residue / acceptor residue at the same origin, computed from
previous-round scores. Training scores are always cross-fitted
by protein (4 folds), so no round sees its own labels.
"""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from sklearn.ensemble import HistGradientBoostingClassifier
from rod_eval import evaluate

GBM = dict(max_iter=400, learning_rate=0.06, max_leaf_nodes=63, random_state=0)
PROTEINS = ["1bgf_A", "1ifg_A", "1j8r_A", "1mix_A", "1msc_A", "1qw2_A", "2b0a_A",
            "2cg7_A", "2j6b_A", "2qev_A", "2qt4_A", "2w0g_A", "3hvv_A", "5ydn_A"]
TEST = "1mix_A"
LAG_IDX = 3  # lag 10 = 1 ns
ROUNDS = 3


def load_all():
    data = {}
    og = 0
    for p in PROTEINS:
        for r in (1, 2, 3):
            z = np.load(f"win_hb_atlas-{p}-analysis-R{r}.npz")
            m = (~z["state"]) & z["valid"][:, LAG_IDX]
            n = int(m.sum())
            origins = z["origin"][m].astype(np.int64)
            uniq, inv = np.unique(origins, return_inverse=True)
            data.setdefault(p, []).append(dict(
                X=z["X"][m], y=z["Y"][m, LAG_IDX],
                og=og + inv, da=z["d_atom"][m].astype(np.int64),
                aa=z["a_atom"][m].astype(np.int64),
                dr=z["d_res"][m].astype(np.int64), ar=z["a_res"][m].astype(np.int64)))
            og += len(uniq)
    return {p: {k: np.concatenate([d[k] for d in ds]) for k in ds[0]}
            for p, ds in data.items()}


def group_stats(key, s):
    """Per-sample competition stats within groups given by key."""
    order = np.lexsort((s, key))
    ks, ss = key[order], s[order]
    uniq, starts, counts = np.unique(ks, return_index=True, return_counts=True)
    sums = np.add.reduceat(ss, starts)
    maxs = np.maximum.reduceat(ss, starts)
    second = np.full(len(uniq), -np.inf)
    big = counts >= 2
    second[big] = ss[starts[big] + counts[big] - 2]
    topcnt = np.add.reduceat((ss == np.repeat(maxs, counts)).astype(np.float64), starts)
    cnt = np.repeat(counts, counts).astype(np.float64)
    gsum = np.repeat(sums, counts); gmax = np.repeat(maxs, counts)
    gsecond = np.repeat(second, counts); gtop = np.repeat(topcnt, counts)
    pos = np.arange(len(ss)) - np.repeat(starts, counts)
    is_top = ss == gmax
    best_other = np.where(is_top & (gtop == 1), gsecond, gmax)
    has_other = cnt > 1
    max_other = np.where(has_other, best_other, 0.0)
    sum_other = gsum - ss
    mean_other = np.where(has_other, sum_other / np.maximum(cnt - 1, 1), 0.0)
    rank_frac = np.where(has_other, pos / np.maximum(cnt - 1, 1), 0.0)
    own_minus = np.where(has_other, ss - best_other, 0.0)
    block = np.stack([max_other, mean_other, sum_other, cnt - 1, rank_frac, own_minus], axis=1)
    out = np.empty_like(block)
    out[order] = block
    return out


def round_features(d, scores):
    blocks = [scores[:, None]]
    for ent in ("da", "aa", "dr", "ar"):
        key = d["og"] * 100000 + d[ent]
        blocks.append(group_stats(key, scores))
    return np.concatenate(blocks, axis=1).astype(np.float32)


def cap_idx(n, capn, seed=0):
    if n <= capn:
        return np.arange(n)
    return np.random.default_rng(seed).choice(n, capn, replace=False)


def main():
    data = load_all()
    train_ps = [p for p in PROTEINS if p != TEST]
    Xtr = np.concatenate([data[p]["X"] for p in train_ps])
    ytr = np.concatenate([data[p]["y"] for p in train_ps])
    dtr = {k: np.concatenate([data[p][k] for p in train_ps]) for k in ("og", "da", "aa", "dr", "ar")}
    Xte, yte, dte = data[TEST]["X"], data[TEST]["y"], data[TEST]
    folds = [train_ps[i::4] for i in range(4)]
    fold_of = np.concatenate([np.full(len(data[p]["y"]), i)
                              for i, grp in enumerate(folds) for p in grp])
    # rebuild protein order to match folds concatenation for fold ids:
    prot_tr = np.concatenate([np.full(len(data[p]["y"]), i)
                              for i, p in enumerate(train_ps)])
    fold_id = np.zeros(len(ytr), dtype=int)
    for i, grp in enumerate(folds):
        for p in grp:
            fold_id[prot_tr == train_ps.index(p)] = i
    keep = np.concatenate([cap_idx(int((prot_tr == i).sum()), 40000) +
                           int((prot_tr < i).sum()) for i in range(len(train_ps))])
    Xtr, ytr = Xtr[keep], ytr[keep]
    dtr = {k: v[keep] for k, v in dtr.items()}
    fold_id = fold_id[keep]
    print("train", len(ytr), "test", len(yte), flush=True)

    def crossfit_predict(Atr_all, Ate_all):
        oof = np.zeros(len(ytr))
        for f in range(4):
            m = HistGradientBoostingClassifier(**GBM).fit(Atr_all[fold_id != f], ytr[fold_id != f])
            oof[fold_id == f] = m.predict_proba(Atr_all[fold_id == f])[:, 1]
        full = HistGradientBoostingClassifier(**GBM).fit(Atr_all, ytr)
        return oof, full.predict_proba(Ate_all)[:, 1]

    results = {}
    Atr, Ate = Xtr, Xte
    oof, pte = crossfit_predict(Atr, Ate)
    results["round0"] = evaluate(yte, pte)
    print("round0", {k: round(v, 4) for k, v in results["round0"].items()}, flush=True)
    acc_tr, acc_te = [], []
    for r in range(1, ROUNDS + 1):
        ftr = round_features(dtr, oof)
        fte = round_features(dte, pte)
        acc_tr.append(ftr); acc_te.append(fte)
        Atr = np.concatenate([Xtr] + acc_tr, axis=1)
        Ate = np.concatenate([Xte] + acc_te, axis=1)
        oof, pte = crossfit_predict(Atr, Ate)
        results[f"round{r}"] = evaluate(yte, pte)
        print(f"round{r}", {k: round(v, 4) for k, v in results[f"round{r}"].items()}, flush=True)
    results["constant"] = evaluate(yte, np.full(len(yte), ytr.mean()))
    results["n_train"], results["n_test"] = int(len(ytr)), int(len(yte))
    Path("results_iter.json").write_text(json.dumps(results, indent=1))
    print("saved results_iter.json")


if __name__ == "__main__":
    main()
