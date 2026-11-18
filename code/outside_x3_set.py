"""X3: candidate-set joint scoring. Pre-registered in
outside/CANDIDATES.md.

Mechanism: score the candidates of one frame JOINTLY. Candidates
sharing a donor residue or an acceptor residue exchange
information through group aggregation; the whole frame's
candidates are also pooled with a learned attention weight.
rich's competition block is only a count and a nearest-neighbour
distance summary, so learned competition handling is a different
mechanism. Per-candidate scoring after the exchange; BCE loss;
protein-level validation.

Data: rows grouped by (protein, replica, origin frame) with the
campaign mask (~state)&valid at lag 10. One frame ~1000-1500
masked rows. Training samples whole frames.

Criteria (fixed in CANDIDATES.md):
  hit: AUC >= 0.9343 on 1mix_A -> confirm on 2qt4_A
  fail: AUC < 0.9293 AND Log Loss improvement < 0.005
        (vs trial 38's 0.1454) -> this joint-scoring form is closed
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
LAG10 = 3
TEST = sys.argv[1] if len(sys.argv) > 1 else "1mix_A"
FRAMES_PER_EPOCH = 150
MAX_EPOCHS = 20
torch.set_num_threads(2)
torch.manual_seed(0)
rng = np.random.default_rng(0)


def load_frames(protein):
    """List of frames; each is a dict with F, y, d_res, a_res."""
    frames = []
    for r in (1, 2, 3):
        z = np.load(BASE / f"win_hb_atlas-{protein}-analysis-R{r}.npz")
        f = np.load(BASE / f"rich_hb_atlas-{protein}-analysis-R{r}.npz")
        m = (~z["state"]) & z["valid"][:, LAG10]
        F = np.concatenate([z["X"][m], f["R"][m]], axis=1)
        y = z["Y"][m, LAG10]
        origin, d_res, a_res = z["origin"][m], z["d_res"][m], z["a_res"][m]
        for o in np.unique(origin):
            sel = origin == o
            frames.append({"F": F[sel].astype(np.float32), "y": y[sel],
                           "d": d_res[sel], "a": a_res[sel]})
    return frames


def group_mean(emb, key):
    """Mean of emb rows grouped by integer key (numpy unique)."""
    _, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
    inv_t = torch.as_tensor(inv)
    out = torch.zeros(int(len(counts)), emb.shape[1], dtype=emb.dtype)
    out.index_add_(0, inv_t, emb)
    return out[inv_t] / torch.as_tensor(counts, dtype=emb.dtype)[inv_t, None]


class SetNet(nn.Module):
    def __init__(self, n_in=118):
        super().__init__()
        self.emb = nn.Sequential(nn.Linear(n_in, 64), nn.ReLU())
        self.att = nn.Linear(64, 1)
        self.head = nn.Sequential(nn.Linear(64 * 4, 128), nn.ReLU(),
                                  nn.Dropout(0.1), nn.Linear(128, 1))

    def forward(self, F, d, a):
        e = self.emb(F)
        dc = group_mean(e, d)
        ac = group_mean(e, a)
        w = torch.softmax(self.att(e).squeeze(-1), dim=0)
        gc = (w[:, None] * e).sum(dim=0, keepdim=True).expand_as(e)
        h = torch.cat([e, dc, ac, gc], dim=1)
        return self.head(h).squeeze(-1)


def frame_tensors(fr):
    return (torch.as_tensor(fr["F"]), fr["d"], fr["a"],
            torch.as_tensor(fr["y"].astype(np.float32)))


def eval_frames(model, frames):
    model.eval()
    ps, ys = [], []
    with torch.no_grad():
        for fr in frames:
            F, d, a, y = frame_tensors(fr)
            ps.append(torch.sigmoid(model(F, d, a)).numpy())
            ys.append(fr["y"])
    return evaluate(np.concatenate(ys), np.concatenate(ps))


def main():
    t0 = time.time()
    train_prots = [p for p in PROTEINS if p != TEST and p not in VAL]
    print("loading train frames...", flush=True)
    tr_frames = []
    for p in train_prots:
        tr_frames += load_frames(p)
        print("loaded", p, len(tr_frames), flush=True)
    print("loading val frames...", flush=True)
    va_frames = []
    for p in sorted(VAL):
        va_frames += load_frames(p)
    print(f"train frames {len(tr_frames)}  val frames {len(va_frames)}  "
          f"({time.time()-t0:.0f}s)", flush=True)
    model = SetNet()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_auc, best_state, bad = -1.0, None, 0
    epochs_done = 0
    for ep in range(MAX_EPOCHS):
        model.train()
        idx = rng.choice(len(tr_frames), size=min(FRAMES_PER_EPOCH,
                                                  len(tr_frames)),
                         replace=False)
        for i in idx:
            F, d, a, y = frame_tensors(tr_frames[i])
            opt.zero_grad()
            p = model(F, d, a)
            loss = nn.functional.binary_cross_entropy_with_logits(p, y)
            loss.backward()
            opt.step()
        m = eval_frames(model, va_frames)
        epochs_done = ep + 1
        print(f"epoch {ep}: val AUC {m['auc']:.4f}  LogLoss "
              f"{m['logloss']:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if m["auc"] > best_auc:
            best_auc, bad = m["auc"], 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            ck = BASE / "outside" / "cache" / f"x3_best_{TEST}.pt"
            ck.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state": best_state, "val_auc": best_auc,
                        "epoch": ep}, ck)
        else:
            bad += 1
            if bad >= 5:
                break
    model.load_state_dict(best_state)
    print(f"best val AUC {best_auc:.4f}", flush=True)
    te_frames = load_frames(TEST)
    m = eval_frames(model, te_frames)
    print(f"TEST {TEST} AUC {m['auc']:.4f}  Brier {m['brier']:.4f}  "
          f"LogLoss {m['logloss']:.4f}  ECE {m['ece']:.4f}", flush=True)
    n_test = int(sum(len(fr["y"]) for fr in te_frames))
    pos = float(np.concatenate([fr["y"] for fr in te_frames]).mean())
    out = {"trial": "X3", "test_protein": TEST, "lag": 10,
           "val_proteins": sorted(VAL), "best_val_auc": float(best_auc),
           "epochs_done": epochs_done, "n_train_frames": len(tr_frames),
           "n_test": n_test, "test_pos_rate": pos, "test": m,
           "reference_trial38_1mix": {"auc": 0.9293, "brier": 0.0441,
                                      "logloss": 0.1454},
           "sec": round(time.time() - t0, 1)}
    path = BASE / "outside" / "results" / f"results_x3_{TEST}.json"
    path.write_text(json.dumps(out, indent=1))
    print("saved", path, flush=True)
    print("X3_DONE", flush=True)


if __name__ == "__main__":
    main()
