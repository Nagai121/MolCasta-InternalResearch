"""X5: multi-horizon survival/distributional model. Pre-registered in
outside/CANDIDATES.md.

Mechanism (NOT a single-lag classifier): one shared model predicts the
per-interval hazard h_k for all 10 lags (0.1-90 ns). The survival
curve S_k = prod_{j<=k} (1-h_j) gives the formation probability at
any horizon; p(1 ns) = 1 - S_{lag 10}. Teacher signal is 10x per
sample. Loss is the discrete-time survival negative log-likelihood:
for each interval, BCE on the hazard for rows still at risk, with
per-lag validity masks.

Recorded caveats applied in the design (shared observations in
CANDIDATES.md):
- Trial G: do not bolt fitted recalibration onto the model; the
  probability precision must come from the distributional form.
- Trials F3/F4: do not over-model dwell structure that is actually
  observation noise (label flicker from the distance rule); the
  survival form absorbs the label-noise component rather than
  modelling a fast substate.

Task/protocol identical to the campaign: HB formation, mask
(~state)&valid at lag 10, test 1mix_A, evaluate with rod_eval.py.
Validation is protein-level ({2b0a_A, 1j8r_A}), never replica-level.

Criteria (fixed in CANDIDATES.md):
  hit: 1ns AUC >= 0.9343 OR Log Loss <= 0.1354 -> confirm on 2qt4_A
  fail: AUC < 0.9293 AND Log Loss >= 0.1454 -> this form is closed
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/hatch/workspace/rod-survival-exp")
import torch
import torch.nn as nn

from rod_eval import evaluate

BASE = Path("/home/hatch/workspace/rod-survival-exp")
PROTEINS = ["1bgf_A", "1ifg_A", "1j8r_A", "1mix_A", "1msc_A", "1qw2_A",
            "2b0a_A", "2cg7_A", "2j6b_A", "2qev_A", "2qt4_A", "2w0g_A",
            "3hvv_A", "5ydn_A"]
VAL = {"2b0a_A", "1j8r_A"}
LAG10 = 3  # index of lag 10 (1 ns) in z["lags"] = [1,2,5,10,20,...]
CAP = 20000
TEST = sys.argv[1] if len(sys.argv) > 1 else "1mix_A"
torch.set_num_threads(2)
torch.manual_seed(0)
np.random.seed(0)


def load(protein):
    """(F, Y, V): base+rich features, per-lag labels, per-lag validity."""
    Fs, Ys, Vs = [], [], []
    for r in (1, 2, 3):
        z = np.load(BASE / f"win_hb_atlas-{protein}-analysis-R{r}.npz")
        f = np.load(BASE / f"rich_hb_atlas-{protein}-analysis-R{r}.npz")
        m = (~z["state"]) & z["valid"][:, LAG10]
        Fs.append(np.concatenate([z["X"][m], f["R"][m]], axis=1))
        Ys.append(z["Y"][m])
        Vs.append(z["valid"][m])
    return (np.concatenate(Fs), np.concatenate(Ys), np.concatenate(Vs))


def cap_idx(n, k, seed):
    if n <= k:
        return np.arange(n)
    return np.random.default_rng(seed).choice(n, k, replace=False)


def event_targets(Y, V):
    """First-formation interval per row (10 lags), -1 if never formed.

    Y[:, k] is the HB state at t+lag_k; the event interval is the first
    k with Y=1 among valid lags.
    """
    n, K = Y.shape
    ev = np.full(n, -1, dtype=np.int64)
    formed = np.zeros(n, dtype=bool)
    for k in range(K):
        hit = (~formed) & V[:, k] & Y[:, k]
        ev[hit] = k
        formed |= hit
    return ev


def at_risk_masks(ev, V):
    """risk[k]: rows at risk in interval k (not formed before k, valid)."""
    K = V.shape[1]
    return np.stack([(ev < 0) | (ev >= k) for k in range(K)], axis=1) & V


class Net(nn.Module):
    def __init__(self, n_in=118, K=10):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(n_in, 256), nn.ReLU(),
                                   nn.Linear(256, 128), nn.ReLU(),
                                   nn.Dropout(0.1))
        self.haz = nn.Linear(128, K)

    def hazard(self, F):
        return torch.sigmoid(self.haz(self.trunk(F)))

    def p_by_lag(self, F):
        h = self.hazard(F)
        return 1.0 - torch.cumprod(1.0 - h, dim=1)


def surv_loss(model, Ft, ev_t, risk_t, idx):
    h = model.hazard(Ft[idx])
    ev = ev_t[idx]
    risk = risk_t[idx]
    target = (ev[:, None] == torch.arange(10, device=ev.device)[None, :])
    # BCE per interval, only where at risk
    bce = nn.functional.binary_cross_entropy(
        h, target.float(), reduction="none")
    return (bce * risk).sum() / risk.sum().clamp(min=1)


def predict_p10(model, F, bs=32768):
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(F), bs):
            out.append(model.p_by_lag(
                torch.as_tensor(F[s:s + bs]))[:, LAG10].numpy())
    return np.concatenate(out)


def main():
    t0 = time.time()
    train_prots = [p for p in PROTEINS if p != TEST]
    tr_prots = [p for p in train_prots if p not in VAL]
    va_prots = [p for p in train_prots if p in VAL]

    def stack(prots, cap):
        Fs, evs, risks = [], [], []
        for p in prots:
            F, Y, V = load(p)
            idx = cap_idx(len(Y), cap, 0)
            F, Y, V = F[idx], Y[idx], V[idx]
            ev = event_targets(Y, V)
            Fs.append(F.astype(np.float32))
            evs.append(ev)
            risks.append(at_risk_masks(ev, V))
            print("loaded", p, len(Y), "formed by 1ns:",
                  int((ev >= 0).sum()), flush=True)
        return (np.concatenate(Fs), np.concatenate(evs),
                np.concatenate(risks))

    Ftr, evtr, risktr = stack(tr_prots, CAP)
    Fva, evva, riskva = stack(va_prots, CAP)
    print(f"train {len(evtr)}  val {len(evva)}  ({time.time()-t0:.0f}s)",
          flush=True)
    Ft = torch.as_tensor(Ftr)
    ev_t = torch.as_tensor(evtr)
    risk_t = torch.as_tensor(risktr)
    n = len(evtr)
    model = Net()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_auc, best_state, bad = -1.0, None, 0
    epochs_done = 0
    for ep in range(30):
        model.train()
        perm = torch.randperm(n)
        for s in range(0, n, 8192):
            idx = perm[s:s + 8192]
            opt.zero_grad()
            loss = surv_loss(model, Ft, ev_t, risk_t, idx)
            loss.backward()
            opt.step()
        pv = predict_p10(model, Fva)
        # val label at lag 10: formed by 1 ns
        yva10 = (evva >= 0) & (evva <= LAG10)
        auc = evaluate(yva10, pv)["auc"]
        epochs_done = ep + 1
        print(f"epoch {ep}: val AUC(1ns) {auc:.4f} ({time.time()-t0:.0f}s)",
              flush=True)
        if auc > best_auc:
            best_auc, bad = auc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            ck = BASE / "outside" / "cache" / f"x5_best_{TEST}.pt"
            ck.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state": best_state, "val_auc": best_auc,
                        "epoch": ep}, ck)
        else:
            bad += 1
            if bad >= 5:
                break
    model.load_state_dict(best_state)
    print(f"best val AUC {best_auc:.4f}", flush=True)

    Fte, Yte, Vte = load(TEST)
    evte = event_targets(Yte, Vte)
    pte = predict_p10(model, Fte)
    yte10 = (evte >= 0) & (evte <= LAG10)
    m = evaluate(yte10, pte)
    print(f"TEST {TEST} AUC {m['auc']:.4f}  Brier {m['brier']:.4f}  "
          f"LogLoss {m['logloss']:.4f}  ECE {m['ece']:.4f}", flush=True)
    out = {"trial": "X5", "test_protein": TEST, "lag": 10,
           "val_proteins": sorted(VAL), "best_val_auc": float(best_auc),
           "epochs_done": epochs_done,
           "n_train": int(len(evtr)), "n_test": int(len(evte)),
           "test_pos_rate": float(yte10.mean()), "test": m,
           "reference_trial38_1mix": {"auc": 0.9293, "brier": 0.0441,
                                      "logloss": 0.1454},
           "sec": round(time.time() - t0, 1)}
    path = BASE / "outside" / "results" / f"results_x5_{TEST}.json"
    path.write_text(json.dumps(out, indent=1))
    print("saved", path, flush=True)
    print("X5_DONE", flush=True)


if __name__ == "__main__":
    main()
