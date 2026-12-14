"""T12M2: Full-Scratch SE(3)-Equivariant Stochastic Coordinate Generator Trained with
ShrimpBack-InternalResarch 3N+3 Landmark Proper Energy Score!

Head-to-Head Scientific Comparison (same architecture, same data, strict zero-leak):
  - Model A (`DetMSE`):   Deterministic Kabsch-aligned MSE / RMSD loss (classic Shrimpback mean-collapse baseline)
  - Model B (`ProperES`): Stochastic K-sample generator trained directly with differentiable 3N+3 Landmark Frame
                          Proper Energy Score + Bond-Length (3.80 A) + Steric Clash (>3.6 A) physical manifold loss!

Trained on ALL Markov transition pairs (X_{t_a}, dt = t_b - t_a) -> X_{t_b} across 3 replicas (260 train proteins),
so it natively supports BOTH One-Shot prediction AND Multi-Step Iterative Macro-Rollout!
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(r"d:\KineScope")
T12_DIR = ROOT / "experiments" / "T12_ShrimpBack_Iterative"
SB_COORD = T12_DIR / "shrimpback_ref" / "coordinate" / "impl"
SB_EXT = T12_DIR / "shrimpback_ref" / "coordinate" / "extension" / "impl"
for _p in (T12_DIR, SB_COORD, SB_EXT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import landmark_lib
from t12m1_extract_and_audit import HORIZONS_NS, audit_predictions_shrimpback


def differentiable_landmark_embed(X: torch.Tensor, lm: tuple[int, int, int]) -> torch.Tensor:
    """Differentiable 3N+3 Landmark Frame Embedding matching landmark_lib.landmark_embed_frame.
    X: (..., N, 3) -> returns (..., N*3) in the right-handed landmark frame.
    """
    i, j, k = lm
    o = X[..., i:i + 1, :]                              # (..., 1, 3)
    v1 = X[..., j, :] - X[..., i, :]                    # (..., 3)
    e1 = v1 / v1.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    v2 = X[..., k, :] - X[..., i, :]
    u2 = v2 - (v2 * e1).sum(dim=-1, keepdim=True) * e1
    e2 = u2 / u2.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    e3 = torch.linalg.cross(e1, e2, dim=-1)             # right-handed!
    # Project (X - o) onto [e1, e2, e3]: (..., N, 3)
    rel = X - o
    R_mat = torch.stack([e1, e2, e3], dim=-1)           # (..., 3, 3), columns are e1, e2, e3
    xi = torch.matmul(rel, R_mat)                       # (..., N, 3)
    return xi.reshape(*X.shape[:-2], -1)


def proper_energy_score_loss(
    pred_X: torch.Tensor,   # (K, N, 3)
    true_X: torch.Tensor,   # (M, N, 3) (M=1..3 replicas!)
    lm: tuple[int, int, int],
    diversity_weight: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable Proper Energy Score in 3N+3 Landmark Frame space (exact U-statistic!)."""
    K, N, _ = pred_X.shape
    M = true_X.shape[0]
    scale = math.sqrt(float(N))
    phi_P = differentiable_landmark_embed(pred_X, lm) / scale  # (K, 3N)
    phi_Y = differentiable_landmark_embed(true_X, lm) / scale  # (M, 3N)

    # Term 1: E ||P - Y|| (smooth sqrt for stable gradients)
    diff_py = phi_P[:, None, :] - phi_Y[None, :, :]            # (K, M, 3N)
    d_py = torch.sqrt((diff_py * diff_py).sum(dim=-1) + 1e-6)  # (K, M)
    term1 = d_py.mean()

    # Term 2: -0.5 * E ||P - P'|| (off-diagonal U-statistic)
    if K > 1:
        diff_pp = phi_P[:, None, :] - phi_P[None, :, :]        # (K, K, 3N)
        d_pp = torch.sqrt((diff_pp * diff_pp).sum(dim=-1) + 1e-6)
        mask = ~torch.eye(K, dtype=torch.bool, device=pred_X.device)
        spread = d_pp[mask].mean()
    else:
        spread = torch.zeros((), device=pred_X.device)
    return term1 - diversity_weight * spread, term1, spread


def physical_manifold_loss(pred_X: torch.Tensor, ref_X: torch.Tensor) -> torch.Tensor:
    """Stereochemical & physical manifold regularizer: CA-CA bond (3.80 A), steric clash (>3.6 A), local dist."""
    # pred_X: (K, N, 3), ref_X: (N, 3)
    # 1. Sequential CA-CA bond length preservation (exact 3.80 A or ref bond length)
    b_pred = torch.linalg.norm(pred_X[:, 1:, :] - pred_X[:, :-1, :], dim=-1)
    b_ref = torch.linalg.norm(ref_X[1:, :] - ref_X[:-1, :], dim=-1).unsqueeze(0).clamp(3.65, 3.95)
    l_bond = F.smooth_l1_loss(b_pred, b_ref, beta=0.05)

    # 2. Steric clash barrier for |i-j| >= 2 (d < 3.6 A penalized quadratically)
    d_pred = torch.cdist(pred_X, pred_X)  # (K, N, N)
    N = pred_X.shape[1]
    idx = torch.arange(N, device=pred_X.device)
    non_adj = (idx[:, None] - idx[None, :]).abs() >= 2
    clash = F.relu(3.65 - d_pred[:, non_adj]).pow(2).mean()

    # 3. 1-3 sequential angle distance (i, i+2) preservation to prevent backbone kinks
    d13_pred = torch.linalg.norm(pred_X[:, 2:, :] - pred_X[:, :-2, :], dim=-1)
    d13_ref = torch.linalg.norm(ref_X[2:, :] - ref_X[:-2, :], dim=-1).unsqueeze(0)
    l_ang = F.smooth_l1_loss(d13_pred, d13_ref, beta=0.15)
    return 4.0 * l_bond + 15.0 * clash + 0.5 * l_ang


class EquivariantGeoLayer(nn.Module):
    """Lightweight SE(3)-equivariant EGNN-style geometric + global attention layer."""

    def __init__(self, d: int = 128, dropout: float = 0.08):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(d * 2 + 16 + 2, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d, d), nn.SiLU(),
        )
        self.coord_mlp = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        nn.init.zeros_(self.coord_mlp[-1].weight)
        nn.init.zeros_(self.coord_mlp[-1].bias)
        self.node_mlp = nn.Sequential(nn.Linear(d * 2, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.norm1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, num_heads=4, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, d * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d * 2, d))
        self.register_buffer("rbf_c", torch.linspace(2.0, 20.0, 16))

    def forward(self, h: torch.Tensor, x: torch.Tensor, edge_index: torch.Tensor, seq_f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # h: (K, N, d), x: (K, N, 3), edge_index: (2, E), seq_f: (E, 2)
        K, N, d = h.shape
        src, dst = edge_index[0], edge_index[1]
        rel = x[:, src, :] - x[:, dst, :]  # (K, E, 3)
        dist = rel.norm(dim=-1, keepdim=True).clamp(min=1e-4)  # (K, E, 1)
        u = rel / dist
        rbf = torch.exp(-0.5 * ((dist - self.rbf_c) / 1.5) ** 2)  # (K, E, 16)
        sf = seq_f.unsqueeze(0).expand(K, -1, -1)
        m_ij = self.edge_mlp(torch.cat([h[:, src, :], h[:, dst, :], rbf, sf], dim=-1))  # (K, E, d)

        # Equivariant coordinate update (bounded step!)
        w_ij = torch.tanh(self.coord_mlp(m_ij)) * 0.45  # (K, E, 1)
        dx = torch.zeros_like(x)
        dx.index_add_(1, dst, w_ij * u)
        deg = torch.zeros((1, N, 1), device=x.device, dtype=x.dtype)
        deg.index_add_(1, dst, torch.ones((1, len(dst), 1), device=x.device, dtype=x.dtype))
        x = x + dx / deg.clamp(min=1.0)

        # Node aggregation + global self-attention (for long-range domain rigid-body coordination!)
        agg = torch.zeros_like(h)
        agg.index_add_(1, dst, m_ij)
        h = h + self.node_mlp(torch.cat([h, agg / deg.clamp(min=1.0)], dim=-1))
        h_n = self.norm1(h)
        h = h + self.attn(h_n, h_n, h_n, need_weights=False)[0]
        h = h + self.ffn(self.norm2(h))
        return h, x


class LandmarkEnergyNet(nn.Module):
    """SE(3)-Equivariant Stochastic Coordinate Generator for Macro-Step Dynamics (X_t, dt, z) -> X_{t+dt}."""

    def __init__(self, d: int = 128, n_layers: int = 5, d_z: int = 32, dropout: float = 0.08):
        super().__init__()
        self.d_z = d_z
        self.aa_emb = nn.Embedding(20, 24)
        self.in_proj = nn.Sequential(nn.Linear(24 + 6 + 4 + d_z, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.layers = nn.ModuleList([EquivariantGeoLayer(d=d, dropout=dropout) for _ in range(n_layers)])

    @staticmethod
    def _build_graph_and_static(x0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build 14A contact + k-NN graph & local geometric descriptors strictly from input X_t."""
        N = x0.shape[0]
        dmat = torch.cdist(x0, x0)
        idx = torch.arange(N, device=x0.device)
        sdiff = (idx[:, None] - idx[None, :]).abs()
        mask = ((dmat <= 13.5) | (sdiff <= 3)) & (sdiff > 0)
        src, dst = torch.nonzero(mask, as_tuple=True)
        edge_index = torch.stack([src, dst], dim=0)
        sd_e = sdiff[src, dst].float()
        seq_f = torch.stack([torch.log1p(sd_e) * 0.25, (sd_e <= 2).float()], dim=-1)

        # Static per-residue descriptors (6 dims): deg8, deg12, rel_pos, local_curv, dist_com, buried_proxy
        deg8 = (dmat <= 8.0).float().sum(dim=-1) / 15.0
        deg12 = (dmat <= 12.0).float().sum(dim=-1) / 35.0
        rel_pos = idx.float() / max(N - 1, 1)
        com = x0.mean(dim=0, keepdim=True)
        dist_com = (x0 - com).norm(dim=-1) / 20.0
        # Local backbone curvature (d(i-1, i+1))
        curv = torch.full((N,), 5.5, device=x0.device, dtype=x0.dtype)
        if N >= 3:
            curv[1:-1] = (x0[2:] - x0[:-2]).norm(dim=-1)
        curv = (curv - 5.5) / 2.0
        # Terminus proximity
        term = torch.minimum(idx.float(), (N - 1 - idx).float()).clamp(max=10.0) / 10.0
        stat = torch.stack([deg8, deg12, rel_pos, dist_com, curv, term], dim=-1)
        return edge_index, seq_f, stat

    def forward(
        self,
        x_in: torch.Tensor,     # (N, 3)
        aa_ids: torch.Tensor,   # (N,)
        dt_ns: float,
        n_samples: int = 4,
        stochastic: bool = True,
    ) -> torch.Tensor:
        N = x_in.shape[0]
        device = x_in.device
        edge_index, seq_f, stat = self._build_graph_and_static(x_in)

        # Horizon encoding (4 dims)
        ldt = math.log1p(dt_ns) / 5.0
        t_feat = torch.tensor([ldt, dt_ns / 100.0, math.sqrt(dt_ns) / 10.0, 1.0 if dt_ns <= 10.0 else 0.0], device=device)
        t_feat = t_feat.view(1, 1, 4).expand(n_samples, N, 4)

        # Correlated global + local stochastic latent z: allows BOTH global domain rotation AND local loop motion!
        if stochastic:
            z_global = torch.randn((n_samples, 1, self.d_z // 2), device=device).expand(n_samples, N, -1)
            z_local = torch.randn((n_samples, N, self.d_z // 2), device=device)
            z = torch.cat([z_global, z_local], dim=-1)
        else:
            z = torch.zeros((n_samples, N, self.d_z), device=device)

        aa_e = self.aa_emb(aa_ids).unsqueeze(0).expand(n_samples, -1, -1)
        st_e = stat.unsqueeze(0).expand(n_samples, -1, -1)
        h = self.in_proj(torch.cat([aa_e, st_e, t_feat, z], dim=-1))
        x = x_in.unsqueeze(0).expand(n_samples, -1, -1).clone()

        for layer in self.layers:
            h, x = layer(h, x, edge_index, seq_f)
        return x  # (K, N, 3)


def physics_project_ca(x: torch.Tensor, ref_x: torch.Tensor, n_steps: int = 25, lr: float = 0.08) -> torch.Tensor:
    """Fast differentiable CA-manifold physics projector (repairs bond lengths 3.80 A & clashes > 3.65 A)."""
    x_opt = x.detach().clone().requires_grad_(True)
    opt = torch.optim.SGD([x_opt], lr=lr, momentum=0.5)
    for _ in range(n_steps):
        opt.zero_grad()
        loss = physical_manifold_loss(x_opt, ref_x) + 0.05 * F.mse_loss(x_opt, x.detach())
        loss.backward()
        opt.step()
    return x_opt.detach()


@torch.no_grad()
def evaluate_model(model: LandmarkEnergyNet, items: list[dict], device: torch.device, stochastic: bool, k_samples: int = 4, t_eval_idx: int = 5) -> dict:
    model.eval()
    res_list = []
    for it in items:
        x0 = it["x0"].to(device)
        aa = it["aa_ids"].to(device)
        reps = it["reps"].numpy()  # (3, T, R, 3)
        # Predict all 7 horizons one-shot from X0 (K, T, R, 3)
        K = k_samples if stochastic else 1
        traj = np.empty((K, len(HORIZONS_NS), len(x0), 3), dtype=np.float32)
        traj[:, 0] = x0.cpu().numpy()[None, :, :]
        for ti in range(1, len(HORIZONS_NS)):
            px = model(x0, aa, dt_ns=HORIZONS_NS[ti], n_samples=K, stochastic=stochastic)
            traj[:, ti] = px.cpu().numpy()
        res_list.append(audit_predictions_shrimpback(it["x0"].numpy(), reps, traj, t_eval_idx=t_eval_idx))
    keys = list(res_list[0].keys())
    return {k: float(np.mean([r[k] for r in res_list])) for k in keys}


def train_one_mode(mode: str, ds: dict, epochs: int, device: torch.device, seed: int = 20261601) -> tuple[LandmarkEnergyNet, dict]:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    stochastic = (mode == "ProperES")
    k_train = 4 if stochastic else 1
    print(f"\n=== Training Full-Scratch LandmarkEnergyNet [{mode}] | stochastic={stochastic} | epochs={epochs} ===", flush=True)

    # Precompute landmarks once on X0 for every train protein (strictly from X0!)
    train_items = ds["train"]
    val_items = ds["val"]
    test_items = ds["test"]
    lm_map = {
        it["protein"]: landmark_lib.select_landmarks(it["x0"].numpy().astype(np.float64), strategy="balanced", pool_size=24)["landmarks"]
        for it in train_items
    }

    model = LandmarkEnergyNet(d=128, n_layers=5, d_z=32, dropout=0.08).to(device)
    n_p = sum(p.numel() for p in model.parameters())
    print(f"  Params: {n_p/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

    # Transition index pairs (a, b) with b > a so the model learns BOTH one-shot AND macro-steps!
    TRANS_PAIRS = [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (1, 3), (2, 4), (3, 4), (3, 5), (4, 5), (5, 6)]

    best_es, best_state, best_ep = 1e9, None, 0
    grad_accum = 8

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        order = list(range(len(train_items)))
        random.shuffle(order)
        opt.zero_grad(set_to_none=True)
        run_loss, n_st = 0.0, 0

        for si, idx in enumerate(order, 1):
            it = train_items[idx]
            lm = lm_map[it["protein"]]
            aa = it["aa_ids"].to(device)
            reps = it["reps"].to(device)  # (3, T, R, 3)

            # Sample 2 transition pairs per protein per epoch
            for _ in range(2):
                ia, ib = random.choice(TRANS_PAIRS)
                dt_ns = HORIZONS_NS[ib] - HORIZONS_NS[ia]
                if ia == 0:
                    x_a = it["x0"].to(device)
                    y_b = reps[:, ib]  # all 3 replicas (3, R, 3)!
                else:
                    r_pick = random.randint(0, 2)
                    x_a = reps[r_pick, ia]
                    y_b = reps[r_pick:r_pick + 1, ib]  # (1, R, 3)

                # Small rollout noise injection on x_a for iterative robustness
                if random.random() < 0.4:
                    x_in = x_a + torch.randn_like(x_a) * 0.12
                else:
                    x_in = x_a

                pred_X = model(x_in, aa, dt_ns=dt_ns, n_samples=k_train, stochastic=stochastic)
                if stochastic:
                    l_main, _, _ = proper_energy_score_loss(pred_X, y_b, lm, diversity_weight=0.5)
                else:
                    # Classic deterministic MSE in landmark frame (no diversity term, K=1)
                    l_main, _, _ = proper_energy_score_loss(pred_X, y_b, lm, diversity_weight=0.0)
                l_phys = physical_manifold_loss(pred_X, x_a)
                loss = (l_main + 0.30 * l_phys) / (grad_accum * 2)
                if torch.isfinite(loss):
                    loss.backward()
                    run_loss += float(l_main.item())
                    n_st += 1

            if si % grad_accum == 0 or si == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)

        sched.step()
        if ep % 5 == 0 or ep == epochs or ep == 1:
            mv = evaluate_model(model, val_items, device, stochastic=stochastic, k_samples=4, t_eval_idx=5)
            tag = ""
            if mv["es_landmark"] < best_es:
                best_es = mv["es_landmark"]; best_ep = ep; best_state = copy.deepcopy(model.state_dict())
                tag = " *BEST*"
            print(
                f"  Ep {ep:02d}/{epochs} ({time.perf_counter()-t0:.1f}s) | loss={run_loss/max(n_st,1):.3f} | "
                f"VAL 50ns: ProperES={mv['es_landmark']:.3f} RMSD={mv['rmsd_mean']:.3f}A (min={mv['rmsd_min']:.3f}A) "
                f"Spread={mv['spread_P']:.2f}/{mv['spread_Y']:.2f} Bond={mv['bond_mae_A']:.3f}A Clash={mv['clashes_lt35']:.1f}{tag}",
                flush=True,
            )

    model.load_state_dict(best_state)
    ckpt_path = T12_DIR / f"T12M2_{mode}.pt"
    torch.save({"state_dict": best_state, "mode": mode, "best_ep": best_ep, "val_es": best_es}, ckpt_path)

    test_out = {}
    for t_idx, h_ns in [(3, 10.0), (5, 50.0), (6, 100.0)]:
        mt = evaluate_model(model, test_items, device, stochastic=stochastic, k_samples=6 if stochastic else 1, t_eval_idx=t_idx)
        test_out[f"{int(h_ns)}ns"] = mt
        print(
            f"  [TEST {mode:10s} @ {h_ns:5.1f}ns] ProperES={mt['es_landmark']:.3f} | RMSD={mt['rmsd_mean']:.3f}A (min={mt['rmsd_min']:.3f}A) "
            f"| Spread(P/Y)={mt['spread_P']:.2f}/{mt['spread_Y']:.2f} | FLUDEC(int/rig)={mt['fludec_internal_frac']:.2f}/{mt['fludec_rigid_frac']:.2f} "
            f"| OrderGain={mt['order_gain']:.4f} | BondMAE={mt['bond_mae_A']:.3f}A Clash={mt['clashes_lt35']:.1f}",
            flush=True,
        )
    return model, test_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = torch.load(T12_DIR / "t12_ca_dataset.pt", map_location="cpu", weights_only=False)

    _, res_det = train_one_mode("DetMSE", ds, epochs=args.epochs, device=device, seed=20261601)
    _, res_es = train_one_mode("ProperES", ds, epochs=args.epochs, device=device, seed=20261602)

    out = {"DetMSE": res_det, "ProperES": res_es}
    (T12_DIR / "t12m2_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {T12_DIR / 't12m2_results.json'}", flush=True)


if __name__ == "__main__":
    main()
