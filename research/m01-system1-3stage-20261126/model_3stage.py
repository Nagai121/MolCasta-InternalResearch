"""MolCasta M01 — Stage 2 (Full-Atom SE(3)-Equivariant EGNN + Symmetric ROD Readout)
& Stage 3 (Uncertainty-Aware Heteroscedastic Calibration).

Supports all 3 experimental arms on identical data:
  - Arm 1 (system1_0ps): Static 3D heavy-atom EGNN + neural displacement readout (0 ps MD, ~10 ms/prot)
  - Arm 2 (raw_100ps)  : Compact MLP on static + Stage 1 100 ps GBn2 features only (no 3D GNN)
  - Arm 3 (full_3stage): Full-Atom 3D EGNN + Stage 1 100 ps GBn2 gated fusion + Stage 3 Calibration

Key design properties:
  - O(N) sparse radius cutoff graph (r_cut = 5.5 A, max_deg = 24): fits in 8 GB RTX 4060 Ti AND 24 GB L4
  - E(n)-equivariant coordinate update predicts neural local relaxation shift dx_i directly!
  - Multi-task supervision across ALL 6 phenomena x (6 binary horizons + 3 continuous 0-100 ns eq targets)
  - Stage 3 learns per-candidate, per-horizon temperature T(u) > 0 from physical uncertainty (seed_std,
    temporal std, d0, burial) on held-out val proteins, fixing Trial G's salt-bridge/90 ns overconfidence.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn as nn
import torch.nn.functional as F

from common_rod import MODES, ATOM_VOCAB, RES_VOCAB
from stage1_md import N_STAGE1_FEATS

N_HORIZONS = 6
N_CONT_TARGETS = 3  # [d_mean_all - d0, d_mean_long - d0, occ_all]
STATIC_DIMS = {
    "hb_form": 20, "hb_diss": 20,
    "ct_form": 10, "ct_diss": 10,
    "sb_form": 10, "sb_diss": 10,
}


def build_sparse_radius_graph(pos: np.ndarray, res_idx: np.ndarray,
                              r_cut: float = 5.5, max_deg: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Build O(N) directed sparse 3D radius graph (src, dst) and edge attributes."""
    n = len(pos)
    tree = cKDTree(pos)
    k = min(max_deg + 1, n)
    dists, nbrs = tree.query(pos, k=k, distance_upper_bound=r_cut)
    if k == 1:
        dists = dists[:, None]
        nbrs = nbrs[:, None]

    # Exclude self (col 0) and inf entries
    valid = (nbrs < n) & (dists > 1e-5) & np.isfinite(dists)
    src_i, col_j = np.where(valid)
    dst_i = nbrs[src_i, col_j]
    d_ij = dists[src_i, col_j].astype(np.float32)

    same_res = (res_idx[src_i] == res_idx[dst_i]).astype(np.float32)
    seq_sep = np.abs(res_idx[src_i] - res_idx[dst_i]).astype(np.float32)
    is_cov = ((d_ij < 1.9) & (seq_sep <= 1)).astype(np.float32)
    edge_index = np.stack([src_i, dst_i], axis=0).astype(np.int64)
    edge_meta = np.column_stack([
        d_ij,
        same_res,
        is_cov,
        np.log1p(seq_sep),
    ]).astype(np.float32)
    return edge_index, edge_meta


class GaussianRBF(nn.Module):
    def __init__(self, n_rbf: int = 16, r_min: float = 0.5, r_max: float = 6.0):
        super().__init__()
        centers = torch.linspace(r_min, r_max, n_rbf)
        gamma = 1.0 / ((r_max - r_min) / n_rbf) ** 2
        self.register_buffer("centers", centers)
        self.gamma = float(gamma)

    def forward(self, d: torch.Tensor) -> torch.Tensor:
        diff = d.unsqueeze(-1) - self.centers
        return torch.exp(-self.gamma * diff * diff)


class EGNNLayer(nn.Module):
    """Memory-efficient E(n)-Equivariant Graph Neural Network layer with bounded coord update."""

    def __init__(self, hidden_dim: int, edge_feat_dim: int, dropout: float = 0.05):
        super().__init__()
        self.rbf = GaussianRBF(16, 0.5, 6.0)
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 16 + edge_feat_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.edge_gate = nn.Sequential(nn.Linear(hidden_dim, 1), nn.Sigmoid())
        self.coord_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        nn.init.zeros_(self.coord_mlp[-1].weight)
        nn.init.zeros_(self.coord_mlp[-1].bias)

        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, h: torch.Tensor, x: torch.Tensor,
                edge_index: torch.Tensor, edge_meta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        src, dst = edge_index[0], edge_index[1]
        rel = x[dst] - x[src]  # (E, 3)
        dist = torch.sqrt((rel * rel).sum(dim=-1).clamp_min(1e-6))
        rbf = self.rbf(dist)

        m_in = torch.cat([h[src], h[dst], rbf, edge_meta], dim=-1)
        m_ij = self.edge_mlp(m_in)
        w_ij = self.edge_gate(m_ij)
        msg = m_ij * w_ij

        # Aggregate messages to src (keep fp32 accumulators for AMP/BF16 numerical safety)
        agg = torch.zeros(h.size(0), h.size(1), device=h.device, dtype=torch.float32)
        agg.index_add_(0, src, msg.float())
        deg = torch.zeros(h.size(0), 1, device=h.device, dtype=torch.float32)
        deg.index_add_(0, src, w_ij.float())
        agg = (agg / deg.clamp_min(1.0)).to(h.dtype)

        # Equivariant bounded displacement update (max ~0.35 A per layer)
        unit_rel = rel / dist.unsqueeze(-1).clamp_min(1e-4)
        step = 0.35 * torch.tanh(self.coord_mlp(m_ij)) * unit_rel
        dx = torch.zeros(x.size(0), 3, device=x.device, dtype=torch.float32)
        dx.index_add_(0, src, step.float())
        dx = (dx / deg.clamp_min(1.0)).to(x.dtype)
        x_new = x + dx

        h_new = self.norm(h + self.node_mlp(torch.cat([h, agg], dim=-1)))
        return h_new, x_new


class FullAtomEGNN(nn.Module):
    """Full-atom SE(3)-equivariant 3D encoder returning invariant atom embeddings + neural relaxed coords."""

    def __init__(self, hidden_dim: int = 128, n_layers: int = 5, dropout: float = 0.05):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.atom_emb = nn.Embedding(len(ATOM_VOCAB), 32)
        self.res_emb = nn.Embedding(len(RES_VOCAB), 24)
        self.elem_emb = nn.Embedding(4, 8)
        self.in_proj = nn.Sequential(
            nn.Linear(32 + 24 + 8 + 8, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.layers = nn.ModuleList([
            EGNNLayer(hidden_dim, edge_feat_dim=4, dropout=dropout)
            for _ in range(n_layers)
        ])

    def forward(self, atom_id: torch.Tensor, res_id: torch.Tensor,
                elem_id: torch.Tensor, node_scalar: torch.Tensor,
                pos: torch.Tensor, edge_index: torch.Tensor,
                edge_meta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h0 = torch.cat([
            self.atom_emb(atom_id),
            self.res_emb(res_id),
            self.elem_emb(elem_id),
            node_scalar,
        ], dim=-1)
        h = self.in_proj(h0)
        x = pos
        for layer in self.layers:
            h, x = layer(h, x, edge_index, edge_meta)
        return h, x


class SymmetricPairReadout(nn.Module):
    """T1_NN-inspired symmetric + directional ROD pair readout with optional gated Stage 1 MD fusion."""

    def __init__(self, hidden_dim: int, static_dim: int, use_gnn: bool, use_stage1: bool,
                 pair_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.use_gnn = use_gnn
        self.use_stage1 = use_stage1

        in_dim = static_dim
        self.static_norm = nn.LayerNorm(static_dim)
        self.static_shortcut = nn.Linear(static_dim, N_HORIZONS + N_CONT_TARGETS)
        if use_gnn:
            # [h_a + h_b, |h_a - h_b|, h_a * h_b] (3 * hidden_dim) + neural_relax_feats (4)
            self.gnn_dim = hidden_dim * 3 + 4
            self.gnn_norm = nn.LayerNorm(self.gnn_dim)
            in_dim += self.gnn_dim
        if use_stage1:
            self.s1_norm = nn.LayerNorm(N_STAGE1_FEATS)
            in_dim += N_STAGE1_FEATS

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, pair_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(pair_dim, pair_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        # Gated Stage 1 shortcut (lets 3D GNN cleanly modulate raw Stage 1 physics bias!)
        if use_stage1:
            self.s1_shortcut = nn.Linear(N_STAGE1_FEATS, N_HORIZONS + N_CONT_TARGETS)
            self.s1_gate = nn.Sequential(
                nn.Linear(pair_dim, N_HORIZONS + N_CONT_TARGETS),
                nn.Sigmoid(),
            )
        self.out_head = nn.Linear(pair_dim, N_HORIZONS + N_CONT_TARGETS)

    def forward(self, static_x: torch.Tensor,
                ha: torch.Tensor | None = None,
                hb: torch.Tensor | None = None,
                neural_shift: torch.Tensor | None = None,
                s1_x: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        sx_n = self.static_norm(static_x)
        parts = [sx_n]
        if self.use_gnn:
            g_cat = torch.cat([ha + hb, torch.abs(ha - hb), ha * hb, neural_shift], dim=-1)
            parts.append(self.gnn_norm(g_cat))
        if self.use_stage1:
            s1_n = self.s1_norm(s1_x)
            parts.append(s1_n)
        z = self.mlp(torch.cat(parts, dim=-1))
        raw = self.out_head(z) + self.static_shortcut(sx_n)
        if self.use_stage1:
            raw = raw + self.s1_gate(z) * self.s1_shortcut(s1_n)
        logits = raw[:, :N_HORIZONS]
        cont = raw[:, N_HORIZONS:]  # [d_mean_all-d0, d_mean_long-d0, occ_all_logit]
        return logits, cont


class Stage3UncertaintyCalibrator(nn.Module):
    """Per-candidate, per-horizon regularized linear temperature + bias calibrator (fixes Trial G without small-N overfitting)."""

    def __init__(self, unc_dim: int = 8, hidden: int = 32):
        super().__init__()
        self.norm = nn.LayerNorm(unc_dim)
        self.linear = nn.Linear(unc_dim, N_HORIZONS * 2)
        # Initialize to identity calibration: log_T = 0 (T=1), bias = 0
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, logits: torch.Tensor, unc_feats: torch.Tensor) -> torch.Tensor:
        out = self.linear(self.norm(unc_feats))
        log_T = out[:, :N_HORIZONS].clamp(-0.8, 1.8)  # T in [0.45, 6.0]
        bias = out[:, N_HORIZONS:].clamp(-1.0, 1.0)
        T = torch.exp(log_T)
        return logits / T + bias


class MolCasta3StageModel(nn.Module):
    """Unified MolCasta M01 3-Stage Architecture supporting Arm 1, Arm 2, and Arm 3."""

    def __init__(self, arm: str = "full_3stage", hidden_dim: int = 128,
                 n_layers: int = 5, pair_dim: int = 128, dropout: float = 0.08):
        super().__init__()
        assert arm in ("static_1d", "system1_0ps", "raw_100ps", "full_3stage"), arm
        self.arm = arm
        self.use_gnn = arm in ("system1_0ps", "full_3stage")
        self.use_stage1 = arm in ("raw_100ps", "full_3stage")

        if self.use_gnn:
            self.gnn = FullAtomEGNN(hidden_dim=hidden_dim, n_layers=n_layers, dropout=dropout)
            # Learned attention pooling for residue-level embeddings (CT and SB)
            self.res_attn = nn.Linear(hidden_dim, 1)
            self.charged_attn = nn.Linear(hidden_dim, 1)

        self.heads = nn.ModuleDict({
            m: SymmetricPairReadout(
                hidden_dim=hidden_dim,
                static_dim=STATIC_DIMS[m],
                use_gnn=self.use_gnn,
                use_stage1=self.use_stage1,
                pair_dim=pair_dim,
                dropout=dropout,
            )
            for m in MODES
        })
        # Stage 3 calibrators (one per phenomenon, fitted on held-out val proteins!)
        # unc_feats (8 dims): [d0, log_sep, burial_sum, s1_seed_std, s1_std_d, s1_abs_drift, |logit_mean|, logit_std]
        self.calibrators = nn.ModuleDict({
            m: Stage3UncertaintyCalibrator(unc_dim=8, hidden=32)
            for m in MODES
        })

    def _pool_residues(self, h: torch.Tensor, x0: torch.Tensor, x1: torch.Tensor,
                       res_idx: torch.Tensor, is_charged_sc: torch.Tensor,
                       n_res: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pool heavy-atom embeddings & neural displacements to residue level (fp32-safe under AMP)."""
        dev = h.device
        h_f = h.float()
        x0_f = x0.float()
        x1_f = x1.float()

        w_raw = self.res_attn(h).squeeze(-1).float()
        w_exp = torch.exp(w_raw.clamp(-10.0, 10.0))
        w_sum = torch.zeros(n_res, device=dev, dtype=torch.float32)
        w_sum.index_add_(0, res_idx, w_exp)
        w = (w_exp / w_sum[res_idx].clamp_min(1e-6)).unsqueeze(-1)

        h_res = torch.zeros(n_res, h.size(-1), device=dev, dtype=torch.float32)
        h_res.index_add_(0, res_idx, h_f * w)
        x0_res = torch.zeros(n_res, 3, device=dev, dtype=torch.float32)
        x0_res.index_add_(0, res_idx, x0_f * w)
        x1_res = torch.zeros(n_res, 3, device=dev, dtype=torch.float32)
        x1_res.index_add_(0, res_idx, x1_f * w)

        wc_raw = self.charged_attn(h).squeeze(-1).float()
        wc_exp = torch.exp(wc_raw.clamp(-10.0, 10.0)) * (is_charged_sc > 0.5).float()
        wc_sum = torch.zeros(n_res, device=dev, dtype=torch.float32)
        wc_sum.index_add_(0, res_idx, wc_exp)
        has_sc = (wc_sum > 1e-6).unsqueeze(-1)
        wc = (wc_exp / wc_sum[res_idx].clamp_min(1e-6)).unsqueeze(-1)

        h_sc = torch.zeros(n_res, h.size(-1), device=dev, dtype=torch.float32)
        h_sc.index_add_(0, res_idx, h_f * wc)
        h_sc = torch.where(has_sc, h_sc, h_res)

        x1_sc = torch.zeros(n_res, 3, device=dev, dtype=torch.float32)
        x1_sc.index_add_(0, res_idx, (x1_f - x0_f) * wc)
        return h_res.to(h.dtype), x0_res, x1_res, h_sc.to(h.dtype), x1_sc

    @staticmethod
    def build_uncertainty_features(mode: str, static_x: torch.Tensor,
                                   s1_x: torch.Tensor | None,
                                   logits: torch.Tensor) -> torch.Tensor:
        """Build 8-dim uncertainty descriptor for Stage 3 heteroscedastic calibration."""
        d0 = static_x[:, 0]
        log_sep = static_x[:, 3]
        if mode.startswith("hb"):
            burial = (static_x[:, 14] + static_x[:, 16]) / 60.0
        elif mode.startswith("ct"):
            burial = static_x[:, 7] / 60.0
        else:
            burial = (static_x[:, 7] + static_x[:, 8]) / 60.0

        if s1_x is not None:
            seed_std = s1_x[:, 9]
            temp_std = s1_x[:, 1]
            abs_drift = torch.abs(s1_x[:, 6])
        else:
            z = torch.zeros_like(d0)
            seed_std, temp_std, abs_drift = z, z, z

        abs_logit = torch.abs(logits.mean(dim=-1))
        logit_std = logits.std(dim=-1)
        return torch.stack([d0, log_sep, burial, seed_std, temp_std, abs_drift, abs_logit, logit_std], dim=-1)

    def forward_protein(self, batch: dict, apply_stage3: bool = False) -> dict:
        """Run forward pass on one protein graph + all 6 ROD candidate sets."""
        h = x1 = h_res = x0_res = x1_res = h_sc = dx_sc = None
        if self.use_gnn:
            x0 = batch["heavy_pos"]
            h, x1 = self.gnn(
                batch["heavy_atom_id"],
                batch["heavy_res_id"],
                batch["heavy_elem_id"],
                batch["node_scalar"],
                x0,
                batch["edge_index"],
                batch["edge_meta"],
            )
            h_res, x0_res, x1_res, h_sc, dx_sc = self._pool_residues(
                h, x0, x1, batch["heavy_res_idx"], batch["node_scalar"][:, 4], int(batch["n_res"])
            )

        out = {}
        for m in MODES:
            sx = batch.get(f"{m}_X")
            if sx is None or sx.size(0) == 0:
                continue
            s1 = batch.get(f"{m}_s1") if self.use_stage1 else None
            ha = hb = nshift = None
            if self.use_gnn:
                if m.startswith("hb"):
                    idx = batch[f"{m}_pair_heavy"]
                    ia, ib = idx[:, 0], idx[:, 1]
                    ha, hb = h[ia], h[ib]
                    d_old = torch.norm(x0[ia] - x0[ib], dim=-1)
                    d_new = torch.norm(x1[ia] - x1[ib], dim=-1)
                    da_norm = torch.norm(x1[ia] - x0[ia], dim=-1)
                    db_norm = torch.norm(x1[ib] - x0[ib], dim=-1)
                    nshift = torch.stack([d_new - d_old, da_norm, db_norm, da_norm + db_norm], dim=-1)
                elif m.startswith("ct"):
                    idx = batch[f"{m}_pair"]
                    r1, r2 = idx[:, 0], idx[:, 1]
                    if f"{m}_pair_heavy" in batch:
                        hidx = batch[f"{m}_pair_heavy"]
                        ia, ib = hidx[:, 0], hidx[:, 1]
                        # Combine residue-level context with exact closest-contact heavy-atom embeddings & neural shift
                        ha = 0.5 * (h_res[r1] + h[ia])
                        hb = 0.5 * (h_res[r2] + h[ib])
                        d_old = torch.norm(x0[ia] - x0[ib], dim=-1)
                        d_new = torch.norm(x1[ia] - x1[ib], dim=-1)
                        da_norm = torch.norm(x1[ia] - x0[ia], dim=-1)
                        db_norm = torch.norm(x1[ib] - x0[ib], dim=-1)
                    else:
                        ha, hb = h_res[r1], h_res[r2]
                        d_old = torch.norm(x0_res[r1] - x0_res[r2], dim=-1)
                        d_new = torch.norm(x1_res[r1] - x1_res[r2], dim=-1)
                        da_norm = torch.norm(x1_res[r1] - x0_res[r1], dim=-1)
                        db_norm = torch.norm(x1_res[r2] - x0_res[r2], dim=-1)
                    nshift = torch.stack([d_new - d_old, da_norm, db_norm, da_norm + db_norm], dim=-1)
                else:
                    idx = batch[f"{m}_pair"]
                    r1, r2 = idx[:, 0], idx[:, 1]
                    ha, hb = h_sc[r1], h_sc[r2]
                    d_old = torch.norm(x0_res[r1] - x0_res[r2], dim=-1)
                    d_new = torch.norm((x0_res[r1] + dx_sc[r1]) - (x0_res[r2] + dx_sc[r2]), dim=-1)
                    da_norm = torch.norm(dx_sc[r1], dim=-1)
                    db_norm = torch.norm(dx_sc[r2], dim=-1)
                    nshift = torch.stack([d_new - d_old, da_norm, db_norm, da_norm + db_norm], dim=-1)

            logits, cont = self.heads[m](sx, ha=ha, hb=hb, neural_shift=nshift, s1_x=s1)
            unc = self.build_uncertainty_features(m, sx, s1, logits.detach())
            if apply_stage3:
                logits_cal = self.calibrators[m](logits, unc)
            else:
                logits_cal = logits
            out[m] = {"logits": logits_cal, "raw_logits": logits, "cont": cont, "unc": unc}
        return out
