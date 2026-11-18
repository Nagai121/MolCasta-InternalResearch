"""X2: ESM-primary neural pair model. Pre-registered in outside/CANDIDATES.md.

Representation: ESM2-650M residue embeddings (1280d, colab_campaign/data/
embeddings.npz) as the PRIMARY input. A shared learned projection maps each
residue embedding to 128d; the pair representation is
[h_d, h_a, h_d*h_a, |h_d-h_a|] plus an RBF expansion of the donor-acceptor
distance only (no base/rich features). Model: PyTorch MLP trained with BCE
(= Log Loss). Early stopping on two fully held-out training proteins
(2b0a_A, 1j8r_A) -- protein-level validation only.

Task/protocol identical to the campaign: HB formation lag 10, mask
(~state)&valid, train = 13 proteins excluding test, cap 30000 rows/protein.

Criteria (fixed in CANDIDATES.md):
  hit: AUC >= 0.9343 on 1mix_A -> confirm on 2qt4_A
  continue-signal: AUC >= 0.9000 (embeddings carry signal a GBM could not read)
  fail: AUC < 0.9000 and a fusion variant < 0.9293 -> ESM2-650M primary closed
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
PROTEINS = ["1bgf_A", "1ifg_A", "1j8r_A", "1mix_A", "1msc_A", "1qw2_A", "2b0a_A",
            "2cg7_A", "2j6b_A", "2qev_A", "2qt4_A", "2w0g_A", "3hvv_A", "5ydn_A"]
VAL = {"2b0a_A", "1j8r_A"}
LAG = 10
CAP = 20000  # attempt 1 OOM: uncapped gathering; attempt 2: cap-first + this size
TEST = sys.argv[1] if len(sys.argv) > 1 else "1mix_A"
torch.set_num_threads(2)
torch.manual_seed(0)
np.random.seed(0)

EMB = np.load(BASE / "colab_campaign" / "data" / "embeddings.npz")
CENT = np.linspace(2.0, 8.0, 16, dtype=np.float32)


def load_index(protein):
    """Small per-row indices only: (d_res, a_res, dist, y), replicas pooled.

    Never gather embeddings for uncapped rows: a full protein is
    ~500k rows x 1280 dims x 2 sides, which OOM-killed attempt 1.
    """
    dr, ar, ds, ys = [], [], [], []
    for r in (1, 2, 3):
        z = np.load(BASE / f"win_hb_atlas-{protein}-analysis-R{r}.npz")
        li = int(np.where(z["lags"] == LAG)[0][0])
        m = (~z["state"]) & z["valid"][:, li]
        dr.append(z["d_res"][m]); ar.append(z["a_res"][m])
        ds.append(z["X"][m, 0]); ys.append(z["Y"][m, li])
    return (np.concatenate(dr), np.concatenate(ar),
            np.concatenate(ds), np.concatenate(ys))


def gather(protein, dr, ar):
    E = EMB[protein]
    return E[dr], E[ar]


def load_pairs(protein, cap=None, seed=0):
    """(E_d, E_a, dist, y); cap is applied to indices BEFORE gathering."""
    dr, ar, ds, ys = load_index(protein)
    if cap is not None:
        idx = cap_idx(len(ys), cap, seed)
        dr, ar, ds, ys = dr[idx], ar[idx], ds[idx], ys[idx]
    Ed, Ea = gather(protein, dr, ar)
    return Ed, Ea, ds, ys


def cap_idx(n, k, seed):
    if n <= k:
        return np.arange(n)
    return np.random.default_rng(seed).choice(n, k, replace=False)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(1280, 256), nn.ReLU(),
                                  nn.Linear(256, 128))
        self.head = nn.Sequential(
            nn.Linear(128 * 4 + 16, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, ed, ea, dist):
        hd, ha = self.proj(ed), self.proj(ea)
        rbf = torch.exp(-((dist[:, None] - torch.as_tensor(CENT)) ** 2) / 2.0)
        x = torch.cat([hd, ha, hd * ha, (hd - ha).abs(), rbf], dim=1)
        return self.head(x).squeeze(-1)


def predict(model, Ed, Ea, ds, bs=8192):
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(ds), bs):
            out.append(torch.sigmoid(model(
                torch.as_tensor(Ed[s:s + bs]).float(),
                torch.as_tensor(Ea[s:s + bs]).float(),
                torch.as_tensor(ds[s:s + bs]))).numpy())
    return np.concatenate(out)


def main():
    t0 = time.time()
    train_prots = [p for p in PROTEINS if p != TEST]
    tr_prots = [p for p in train_prots if p not in VAL]
    va_prots = [p for p in train_prots if p in VAL]

    def stack(prots, cap):
        # Preallocate and fill per protein: np.concatenate of the parts
        # doubles the peak (parts + output ~4.6 GB) and the kernel OOM-
        # killed attempt 2 at exactly that point on this loaded VM.
        idxs = []
        total = 0
        for p in prots:
            dr, ar, ds, ys = load_index(p)
            sel = cap_idx(len(ys), cap, 0)
            idxs.append((p, dr[sel], ar[sel], ds[sel], ys[sel]))
            total += len(sel)
            print("indexed", p, len(sel), flush=True)
        # float16 storage: this VM is memory-contended (several heavy jobs,
        # ~4.6 GB used by others); float32 train+val embeddings (2.7 GB)
        # got the process OOM-killed right after loading. Batches are cast
        # to float32 before the model, so the model math is unchanged.
        Ed = np.empty((total, 1280), dtype=np.float16)
        Ea = np.empty((total, 1280), dtype=np.float16)
        dall = np.empty(total, dtype=np.float32)
        yall = np.empty(total, dtype=np.float32)
        s = 0
        for p, dr, ar, ds, ys in idxs:
            n = len(ys)
            Ed[s:s + n], Ea[s:s + n] = gather(p, dr, ar)
            dall[s:s + n] = ds
            yall[s:s + n] = ys
            s += n
            print("loaded", p, n, flush=True)
        return Ed, Ea, dall, yall

    Edtr, Eatr, dtr, ytr = stack(tr_prots, CAP)
    Edva, Eava, dva, yva = stack(va_prots, CAP)
    print(f"train {len(ytr)}  val {len(yva)}  ({time.time()-t0:.0f}s)", flush=True)

    model = Net()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    Edtr_t, Eatr_t = torch.as_tensor(Edtr), torch.as_tensor(Eatr)
    dtr_t, ytr_t = torch.as_tensor(dtr), torch.as_tensor(ytr)
    n = len(ytr)
    best_auc, best_state, bad = -1.0, None, 0
    for ep in range(30):
        model.train()
        perm = torch.randperm(n)
        for s in range(0, n, 8192):
            idx = perm[s:s + 8192]
            opt.zero_grad()
            loss = lossf(model(Edtr_t[idx].float(), Eatr_t[idx].float(),
                               dtr_t[idx]), ytr_t[idx])
            loss.backward(); opt.step()
        pv = predict(model, Edva, Eava, dva)
        auc = evaluate(yva, pv)["auc"]
        print(f"epoch {ep}: val AUC {auc:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if auc > best_auc:
            best_auc, bad = auc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            ck = BASE / "outside" / "cache" / f"x2_best_{TEST}.pt"
            ck.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state": best_state, "val_auc": best_auc,
                        "epoch": ep}, ck)
        else:
            bad += 1
            if bad >= 5:
                break
    model.load_state_dict(best_state)
    print(f"best val AUC {best_auc:.4f}", flush=True)

    # test: predict in chunks, gathering embeddings per chunk (full-test
    # gathering would need ~6 GB and OOM)
    dr, ar, dte, yte = load_index(TEST)
    ps = []
    for s in range(0, len(yte), 50000):
        Ed_c, Ea_c = gather(TEST, dr[s:s + 50000], ar[s:s + 50000])
        ps.append(predict(model, Ed_c, Ea_c, dte[s:s + 50000]))
        del Ed_c, Ea_c
    pte = np.concatenate(ps)
    m = evaluate(yte, pte)
    print(f"TEST {TEST} AUC {m['auc']:.4f}  Brier {m['brier']:.4f}  "
          f"LogLoss {m['logloss']:.4f}  ECE {m['ece']:.4f}", flush=True)
    out = {"trial": "X2", "test_protein": TEST, "lag": LAG,
           "val_proteins": sorted(VAL), "best_val_auc": float(best_auc),
           "n_train": int(len(ytr)), "n_test": int(len(yte)),
           "test_pos_rate": float(yte.mean()), "test": m,
           "reference_trial38_1mix": {"auc": 0.9293, "brier": 0.0441,
                                      "logloss": 0.1454},
           "sec": round(time.time() - t0, 1)}
    path = BASE / "outside" / "results" / f"results_x2_{TEST}.json"
    path.write_text(json.dumps(out, indent=1))
    print("saved", path, flush=True)
    print("X2_DONE", flush=True)


if __name__ == "__main__":
    main()
