"""GNN (coordinate-input) vs no-message-passing ablation for the
backbone H-bond formation task (lag 10 = 1 ns), the same task on
which hand-crafted features saturate at AUC 0.9201 (HistGBM + v2,
7 training proteins). Question: does learned structural context
from coordinates add anything over hand-crafted pair features?

Split: train = 13 proteins (validation replicas 2qt4_A R3 and
2w0g_A R3 held out for early stopping), test = 1mix_A (3 replicas).
"""
import sys, json, time, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
sys.path.insert(0, ".")
from gnn_data import build_gnn, CENT_NO
from rod_eval import evaluate

torch.manual_seed(0)
torch.set_num_threads(2)
np.random.seed(0)
TRAIN = ["1bgf_A", "1ifg_A", "1j8r_A", "1msc_A", "1qw2_A", "2b0a_A", "2cg7_A",
         "2j6b_A", "2qev_A", "2qt4_A", "2w0g_A", "3hvv_A", "5ydn_A"]
VAL_KEYS = {("2qt4_A", "R3"), ("2w0g_A", "R3")}
HID = 48

def load_frames(prots, reps=("R1", "R2", "R3"), skip=()):
    frames = []
    for p in prots:
        for r in reps:
            if (p, r) in skip:
                continue
            z = build_gnn(f"atlas-{p}-analysis-{r}")
            aa = torch.as_tensor(z["aa"]); n = int(z["n_res"])
            ei = torch.as_tensor(z["edge_index"].astype(np.int64))
            ea = torch.as_tensor(z["edge_attr"])
            cand = torch.as_tensor(z["cand"].astype(np.int64))
            pg = torch.as_tensor(z["pair_geom"])
            y = torch.as_tensor(z["y"].astype(np.float32))
            ep, cp = z["edge_ptr"], z["cand_ptr"]
            for f in range(len(ep) - 1):
                frames.append((aa, n, ei[:, ep[f]:ep[f + 1]], ea[ep[f]:ep[f + 1]],
                               cand[:, cp[f]:cp[f + 1]], pg[cp[f]:cp[f + 1]], y[cp[f]:cp[f + 1]]))
    return frames

def batch_frames(frames, idx):
    aa_l, ei_l, ea_l, cand_l, pg_l, y_l = [], [], [], [], [], []
    off = 0
    for k in idx:
        aa, n, ei, ea, cand, pg, y = frames[k]
        aa_l.append(aa); ei_l.append(ei + off); ea_l.append(ea)
        cand_l.append(cand + off); pg_l.append(pg); y_l.append(y)
        off += n
    return (torch.cat(aa_l), torch.cat(ei_l, dim=1), torch.cat(ea_l),
            torch.cat(cand_l, dim=1), torch.cat(pg_l), torch.cat(y_l))

class Net(nn.Module):
    def __init__(self, mp_layers=3):
        super().__init__()
        self.mp_layers = mp_layers
        self.emb = nn.Embedding(21, 32)
        self.inp = nn.Linear(32, HID)
        self.edge_mlps = nn.ModuleList([nn.Linear(24, HID) for _ in range(mp_layers)])
        self.upd_mlps = nn.ModuleList([
            nn.Sequential(nn.Linear(HID, HID), nn.ReLU(), nn.Linear(HID, HID))
            for _ in range(mp_layers)])
        self.head = nn.Sequential(nn.Linear(HID * 3 + 8, HID), nn.ReLU(),
                                  nn.Linear(HID, HID), nn.ReLU(), nn.Linear(HID, 1))

    def forward(self, aa, ei, ea, cand, pg):
        h = self.inp(self.emb(aa))
        for l in range(self.mp_layers):
            msg = F.relu(h[ei[0]] + self.edge_mlps[l](ea))
            agg = torch.zeros_like(h).index_add_(0, ei[1], msg)
            h = h + self.upd_mlps[l](F.relu(h + agg))
        hi, hj = h[cand[0]], h[cand[1]]
        d_no = pg[:, 0:1]
        rbf_no = torch.exp(-((d_no - torch.as_tensor(CENT_NO, dtype=torch.float32)) ** 2) / 2.0)
        pair = torch.cat([rbf_no, pg[:, 1:2] / 12.0, pg[:, 2:3] / 5.0], dim=1)
        x = torch.cat([hi, hj, hi * hj, pair], dim=1)
        return self.head(x).squeeze(-1)

@torch.no_grad()
def predict(model, frames, bs=48):
    model.eval()
    ps, ys = [], []
    for s in range(0, len(frames), bs):
        idx = list(range(s, min(s + bs, len(frames))))
        aa, ei, ea, cand, pg, y = batch_frames(frames, idx)
        ps.append(torch.sigmoid(model(aa, ei, ea, cand, pg)).numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no_mp", action="store_true")
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--tag", default="gnn")
    ap.add_argument("--val_proteins", default="")
    args = ap.parse_args()
    t0 = time.time()
    if args.val_proteins:
        vp = args.val_proteins.split(",")
        train_frames = load_frames([p for p in TRAIN if p not in vp])
        val_frames = load_frames(vp)
    else:
        train_frames = load_frames(TRAIN, skip=VAL_KEYS)
        val_frames = []
        for p, r in sorted(VAL_KEYS):
            val_frames += load_frames([p], reps=(r,))
    test_frames = load_frames(["1mix_A"])
    print(f"frames train {len(train_frames)} val {len(val_frames)} test {len(test_frames)}", flush=True)
    model = Net(mp_layers=0 if args.no_mp else 2)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_par}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best_auc, best_state, bad = -1.0, None, 0
    rng = np.random.default_rng(0)
    for ep in range(args.epochs):
        model.train()
        order = rng.permutation(len(train_frames))[: int(0.6 * len(train_frames))]
        tot, nb = 0.0, 0
        for s in range(0, len(order), 24):
            idx = order[s:s + 24]
            aa, ei, ea, cand, pg, y = batch_frames(train_frames, list(idx))
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(aa, ei, ea, cand, pg), y)
            loss.backward()
            opt.step()
            tot += float(loss); nb += 1
        sched.step()
        yv, pv = predict(model, val_frames)
        mv = evaluate(yv.astype(int), pv)
        print(f"epoch {ep + 1}: loss {tot / nb:.4f} val AUC {mv['auc']:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if mv["auc"] > best_auc:
            best_auc, bad = mv["auc"], 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            torch.save(best_state, f"gnn_{args.tag}.pt")
        else:
            bad += 1
            if bad >= 7:
                print("early stop", flush=True)
                break
    model.load_state_dict(best_state)
    yt, pt = predict(model, test_frames)
    mt = evaluate(yt.astype(int), pt)
    print("TEST", json.dumps(mt), flush=True)
    out = {"variant": args.tag, "no_mp": args.no_mp, "parameters": n_par,
           "val_auc_best": best_auc, "test": mt,
           "comparators": {"gbm_v2_7prot": {"auc": 0.9201, "brier": 0.0651, "logloss": 0.2010, "ece": 0.0055},
                           "distance_only_logreg": {"auc": 0.896, "brier": 0.0716, "logloss": 0.2211, "ece": 0.0047}}}
    json.dump(out, open(f"results/gnn_{args.tag}.json", "w"), indent=1)
    torch.save(model.state_dict(), f"gnn_{args.tag}.pt")
    print("GNN_RUN_DONE", args.tag, flush=True)

if __name__ == "__main__":
    main()
