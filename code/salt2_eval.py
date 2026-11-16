"""Salt-bridge diagnostic eval: does adding electrostatics and
proper SASA move the salt-bridge AUC?

Arms: base12 / +coul(5) / +sasa(4) / +coul+sasa(9).
Tasks: formation and dissociation. Lags 10/50/200/900 frames.
Tests: 1mix_A and 2qt4_A. Verdict rule (fixed in advance):
>= +0.01 AUC at lag 10 on either task, same direction on both
tests -> feature poverty was a major cause; <= +0.003 ->
information/physics dominates.
"""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from sklearn.ensemble import HistGradientBoostingClassifier
from rod_eval import evaluate
from window_eval import PROTEINS, GBM

LAG_IDX = {10: 3, 50: 5, 200: 7, 900: 9}
COUL = [0, 1, 2, 3, 4]
SASA = [5, 6, 7, 8]


def load(protein):
    Xs, Es, Ss, Ys, Vs = [], [], [], [], []
    for r in (1, 2, 3):
        tid = f"atlas-{protein}-analysis-R{r}"
        z = np.load(f"phen_salt_{tid}.npz")
        e = np.load(f"salt2_{tid}.npz")
        Xs.append(z["X"]); Es.append(e["E"]); Ss.append(z["state"])
        Ys.append(z["Y"]); Vs.append(z["valid"])
    return (np.concatenate(Xs), np.concatenate(Es), np.concatenate(Ss),
            np.concatenate(Ys), np.concatenate(Vs))


def main():
    out = {}
    for test in ["1mix_A", "2qt4_A"]:
        Xtr, Etr, Str_, Ytr, Vtr = [], [], [], [], []
        for p in PROTEINS:
            if p == test:
                continue
            X, E, S, Y, V = load(p)
            Xtr.append(X); Etr.append(E); Str_.append(S); Ytr.append(Y); Vtr.append(V)
        Xtr = np.concatenate(Xtr); Etr = np.concatenate(Etr); Str_ = np.concatenate(Str_)
        Ytr = np.concatenate(Ytr); Vtr = np.concatenate(Vtr)
        Xte, Ete, Ste, Yte, Vte = load(test)
        entry = {}
        for task in ["formation", "dissociation"]:
            for lag, li in LAG_IDX.items():
                if task == "formation":
                    mtr = (~Str_) & Vtr[:, li]; mte = (~Ste) & Vte[:, li]
                    ytr = Ytr[mtr, li]; yte = Yte[mte, li]
                else:
                    mtr = Str_ & Vtr[:, li]; mte = Ste & Vte[:, li]
                    ytr = ~Ytr[mtr, li]; yte = ~Yte[mte, li]
                arms = {
                    "base": (Xtr[mtr], Xte[mte]),
                    "+coul": (np.concatenate([Xtr[mtr], Etr[mtr][:, COUL]], 1),
                              np.concatenate([Xte[mte], Ete[mte][:, COUL]], 1)),
                    "+sasa": (np.concatenate([Xtr[mtr], Etr[mtr][:, SASA]], 1),
                              np.concatenate([Xte[mte], Ete[mte][:, SASA]], 1)),
                    "+coul+sasa": (np.concatenate([Xtr[mtr], Etr[mtr]], 1),
                                   np.concatenate([Xte[mte], Ete[mte]], 1)),
                }
                res = {}
                for tag, (A, B) in arms.items():
                    m = HistGradientBoostingClassifier(**GBM).fit(A, ytr)
                    res[tag] = evaluate(yte, m.predict_proba(B)[:, 1])
                key = f"{task}@{lag}"
                entry[key] = res
                print(f"{test} {key:16s} n_te {len(yte):6d} " +
                      " ".join(f"{t} {res[t]['auc']:.4f}" for t in arms), flush=True)
        out[test] = entry
        Path("results_salt2.json").write_text(json.dumps(out, indent=1))
    Path("results_salt2.json").write_text(json.dumps(out, indent=1))
    print("saved results_salt2.json")


if __name__ == "__main__":
    main()
