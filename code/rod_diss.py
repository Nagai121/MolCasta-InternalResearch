"""Arm 4 of DESIGN9: ROD iterative evaluation for dissociation.

Same architecture as rod_diffusion.py (DESIGN6), but the task is
dissociation: nodes are all candidates at an origin (context),
loss and evaluation only on currently bonded pairs, label =
dissociated by lag 10. Verdict rule (as DESIGN6): diffusion
counts only if T=3 beats its own T=0 by >= +0.003 AUC on the
held-out protein. HistGBM reference on identical bonded pairs.
Usage: rod_diss.py <test_protein>
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from rod_eval import evaluate
from rod_diffusion import RODDiffusion, batch_tensors, GROUP_KEYS
from window_eval import PROTEINS, GBM, LAG_IDX

LI = LAG_IDX[10]
TEST = sys.argv[1] if len(sys.argv) > 1 else "1mix_A"
torch.manual_seed(0)
np.random.seed(0)
torch.set_num_threads(2)
import torch.nn.functional as F


def load_systems(protein, use_win):
    systems = []
    for r in (1, 2, 3):
        z = np.load(f"win_hb_atlas-{protein}-analysis-R{r}.npz")
        origins = z["origin"]
        valid = z["valid"][:, LI]
        for t in sorted(set(origins.tolist())):
            if (t - 49) % 25 != 0:
                continue
            m = (origins == t) & valid
            bonded = z["state"][m]
            if bonded.sum() < 10 or m.sum() < 20:
                continue
            X = z["X"][m].astype(np.float32)
            if use_win:
                X = np.concatenate([X, z["W"][m]], axis=1)
            groups = []
            for k in GROUP_KEYS:
                _, g = np.unique(z[k][m], return_inverse=True)
                groups.append(g.astype(np.int64))
            y = (~z["Y"][:, LI][m]).astype(np.float32)
            systems.append((X, y, groups, bonded))
    return systems


def run_arm(train_systems, test_systems, steps, mean, std):
    n_feat = train_systems[0][0].shape[1]
    model = RODDiffusion(n_feat, steps)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    n_sys = len(train_systems)
    for ep in range(15):
        model.train()
        perm = np.random.permutation(n_sys)
        tot = 0.0
        for b in range(0, n_sys, 8):
            idxs = perm[b:b + 8]
            # build batch manually to keep the bonded mask
            Xs, ys, gss, bs, off = [], [], [[], [], [], []], [], 0
            for i in idxs:
                X, yy, g, bd = train_systems[i]
                Xs.append((torch.from_numpy(X) - mean) / std)
                ys.append(torch.from_numpy(yy))
                bs.append(torch.from_numpy(bd))
                for t in range(4):
                    gss[t].append(torch.from_numpy(g[t] + off))
                off += len(yy)
            x = torch.cat(Xs); y = torch.cat(ys); bd = torch.cat(bs)
            gs = [torch.cat(g) for g in gss]
            s, s0 = model(x, gs)
            loss = F.binary_cross_entropy_with_logits(s[bd], y[bd]) \
                + 0.3 * F.binary_cross_entropy_with_logits(s0[bd], y[bd])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(idxs)
        if ep in (0, 7, 14):
            print(f"    ep {ep} loss {tot / n_sys:.4f}", flush=True)
    model.eval()
    ps, ys = [], []
    with torch.no_grad():
        for (X, yy, g, bd) in test_systems:
            x = (torch.from_numpy(X) - mean) / std
            s, _ = model(x, [torch.from_numpy(t) for t in g])
            ps.append(torch.sigmoid(s).numpy()[bd]); ys.append(yy[bd])
    return evaluate(np.concatenate(ys), np.concatenate(ps))


def main():
    out = {}
    for use_win in (False, True):
        tag = "base+win" if use_win else "base14"
        train_systems, test_systems = [], []
        for p in PROTEINS:
            ss = load_systems(p, use_win)
            (test_systems if p == TEST else train_systems).extend(ss)
        allX = np.concatenate([s[0] for s in train_systems])
        mean = torch.from_numpy(allX.mean(axis=0))
        std = torch.from_numpy(allX.std(axis=0) + 1e-6)
        print(f"{TEST} {tag}: train systems {len(train_systems)}, "
              f"test systems {len(test_systems)}", flush=True)
        Xtr = np.concatenate([s[0][s[3]] for s in train_systems])
        ytr = np.concatenate([s[1][s[3]] for s in train_systems])
        Xte = np.concatenate([s[0][s[3]] for s in test_systems])
        yte = np.concatenate([s[1][s[3]] for s in test_systems])
        g = HistGradientBoostingClassifier(**GBM).fit(Xtr, ytr)
        r = evaluate(yte, g.predict_proba(Xte)[:, 1])
        out[f"gbm_{tag}"] = r
        print(f"  gbm          AUC {r['auc']:.4f} Brier {r['brier']:.4f} LogLoss {r['logloss']:.4f}", flush=True)
        for steps in (0, 3):
            t0 = time.time()
            r = run_arm(train_systems, test_systems, steps, mean, std)
            out[f"diff_T{steps}_{tag}"] = r
            print(f"  diff T={steps}    AUC {r['auc']:.4f} Brier {r['brier']:.4f} "
                  f"LogLoss {r['logloss']:.4f}  ({time.time() - t0:.0f}s)", flush=True)
    Path(f"results_diss_rod_{TEST}.json").write_text(json.dumps(out, indent=1))
    print("saved", TEST)


if __name__ == "__main__":
    main()
