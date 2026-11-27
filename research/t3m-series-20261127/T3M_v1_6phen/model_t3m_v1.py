"""MolCasta T3M-v1 — Unified 6-Phenomena Standalone Model Architecture.

Unifies the winning innovations from M01 + T3 + T3M-dense90 + T3M0004:
  1. Full-Atom SE(3)-Equivariant 3D EGNN (5 layers, sparse r_cut=5.5 A, BF16-safe).
  2. Dedicated Dual-Probe-40 (Channel A 300K CA-restrained + Channel B 340K low-friction
     sidechain-boosted + B-A response + dynamic competition + H-angle/tight-occ + local RMSF).
  3. Adaptive Context Gate conditioned on [log(n_res), d0, seed_std_A/B, rmsf_A/B, comp_margin_A/B, origin_h_cos]
     — dynamically balances Static+3D-EGNN vs Dual-Probe MD (protects short peptides like Fs while maximizing FLuc/BPTI).
  4. Smooth-8 Log-Time Knot ROD Head ([1, 2, 5, 10, 20, 40, 65, 90] ns) interpolating smoothly
     in log(t) space to ANY query horizon(s) (trained on dense 1..90 ns or 6-horizon + equilibrium targets).
  5. Stage-3 Strongly-Regularized Linear Uncertainty Calibrator.
  6. Phenomenon-specific 2-Component Time-Decay Copula (w0 + w1 * exp(-dt / tau)) for exact
     4-state transition probabilities & arbitrary multi-timepoint sequence likelihoods.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn as nn
import torch.nn.functional as F

from common_rod import ATOM_VOCAB, ELEM_TO_ID, MODES, RES_VOCAB

N_ATOM_TYPES = len(ATOM_VOCAB)
N_RES_TYPES = len(RES_VOCAB)
N_ELEM_TYPES = len(ELEM_TO_ID)

KNOTS8 = np.array([1, 2, 5, 10, 20, 40, 65, 90], dtype=np.float64)
H6_NS = np.array([1, 5, 10, 30, 50, 90], dtype=np.float64)
N_PROBE_FEATS = 40
N_CTX_FEATS = 9


def build_log_interp_matrix(knots: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Piecewise-linear interpolation matrix in log(t) space (capped at [knots[0], knots[-1]])."""
    lk = np.log(knots)
    lt = np.log(np.clip(targets, knots[0], knots[-1]))
    M = np.zeros((len(targets), len(knots)), dtype=np.float32)
    for i, x in enumerate(lt):
        if x <= lk[0]:
            M[i, 0] = 1.0
        elif x >= lk[-1]:
            M[i, -1] = 1.0
        else:
            j = int(np.searchsorted(lk, x) - 1)
            alpha = (x - lk[j]) / (lk[j + 1] - lk[j])
            M[i, j] = 1.0 - alpha
            M[i, j + 1] = alpha
    return M


def build_ctx_features(probe40: np.ndarray, origin_h_cos: np.ndarray, d0: np.ndarray, n_res: int) -> np.ndarray:
    """9-dim adaptive gate context per candidate pair."""
    n = len(d0)
    if n == 0:
        return np.zeros((0, N_CTX_FEATS), dtype=np.float32)
    return np.column_stack([
        np.full(n, np.log1p(n_res) / 5.0, dtype=np.float32),
        d0.astype(np.float32),
        probe40[:, 9],
        probe40[:, 20],
        probe40[:, 36] + probe40[:, 37],
        probe40[:, 38] + probe40[:, 39],
        probe40[:, 28],
        probe40[:, 31],
        origin_h_cos.astype(np.float32),
    ]).astype(np.float32)


def build_sparse_radius_graph(heavy_pos: np.ndarray, heavy_res_idx: np.ndarray,
                              r_cut: float = 5.5, max_deg: int = 24) -> tuple[np.ndarray, np.ndarray]:
    n = len(heavy_pos)
    if n == 0:
        return np.zeros((2, 0), dtype=np.int64), np.zeros((0, 3), dtype=np.float32)
    tree = cKDTree(heavy_pos)
    nbrs = tree.query_ball_point(heavy_pos, r_cut)
    src, dst = [], []
    for i, lst in enumerate(nbrs):
        if len(lst) <= 1:
            continue
        arr = np.array([j for j in lst if j != i], dtype=np.int32)
        if len(arr) > max_deg:
            d2 = ((heavy_pos[arr] - heavy_pos[i]) ** 2).sum(axis=1)
            arr = arr[np.argpartition(d2, max_deg)[:max_deg]]
        src.append(np.full(len(arr), i, dtype=np.int64))
        dst.append(arr.astype(np.int64))
    if not src:
        return np.zeros((2, 0), dtype=np.int64), np.zeros((0, 3), dtype=np.float32)
    edge_index = np.vstack([np.concatenate(src), np.concatenate(dst)])
    r_src = heavy_res_idx[edge_index[0]]
    r_dst = heavy_res_idx[edge_index[1]]
    sep = np.abs(r_src - r_dst).astype(np.float32)
    edge_meta = np.column_stack([
        (sep == 0).astype(np.float32),
        (sep == 1).astype(np.float32),
        np.log1p(sep) / 4.0,
    ]).astype(np.float32)
    return edge_index, edge_meta


class GaussianRBF(nn.Module):
    def __init__(self, n_rbf: int = 16, d_min: float = 0.5, d_max: float = 6.0):
        super().__init__()
        centers = torch.linspace(d_min, d_max, n_rbf)
        width = (d_max - d_min) / max(n_rbf - 1, 1)
        self.register_buffer("centers", centers)
        self.gamma = 1.0 / (width * width)

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        return torch.exp(-self.gamma * (dist.unsqueeze(-1) - self.centers) ** 2)


class EGNNLayer(nn.Module):
    def __init__(self, hidden_dim: int = 128, n_rbf: int = 16, edge_meta_dim: int = 3, dropout: float = 0.05):
        super().__init__()
        self.rbf = GaussianRBF(n_rbf=n_rbf, d_min=0.5, d_max=6.0)
        in_e = 2 * hidden_dim + n_rbf + edge_meta_dim
        self.edge_mlp = nn.Sequential(
            nn.Linear(in_e, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
        )
        self.edge_gate = nn.Linear(hidden_dim, 1)
        self.coord_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.SiLU(), nn.Linear(hidden_dim // 2, 1),
        )
        nn.init.zeros_(self.coord_mlp[-1].weight)
        nn.init.zeros_(self.coord_mlp[-1].bias)
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, h: torch.Tensor, x: torch.Tensor, edge_index: torch.Tensor, edge_meta: torch.Tensor):
        src, dst = edge_index[0], edge_index[1]
        diff = x[src] - x[dst]
        dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-6)
        e_in = torch.cat([h[src], h[dst], self.rbf(dist), edge_meta], dim=-1)
        m_ij = self.edge_mlp(e_in)
        gate = torch.sigmoid(self.edge_gate(m_ij))
        m_w = m_ij * gate

        n_nodes = h.size(0)
        deg = torch.zeros(n_nodes, device=h.device, dtype=torch.float32)
        deg.index_add_(0, dst, torch.ones(dst.size(0), device=h.device, dtype=torch.float32))
        deg = deg.clamp_min(1.0).unsqueeze(-1)

        agg = torch.zeros(n_nodes, h.size(1), device=h.device, dtype=torch.float32)
        agg.index_add_(0, dst, m_w.float())
        agg = (agg / deg).to(h.dtype)

        c_step = torch.tanh(self.coord_mlp(m_ij)) * 0.15
        c_vec = (diff / (dist.unsqueeze(-1) + 1.0)) * c_step
        dx = torch.zeros(n_nodes, 3, device=x.device, dtype=torch.float32)
        dx.index_add_(0, dst, c_vec.float())
        x_new = x + (dx / deg).to(x.dtype)

        h_new = self.norm(h + self.node_mlp(torch.cat([h, agg], dim=-1)))
        return h_new, x_new


class FullAtomEGNN(nn.Module):
    def __init__(self, hidden_dim: int = 128, n_layers: int = 5, dropout: float = 0.05):
        super().__init__()
        self.atom_emb = nn.Embedding(N_ATOM_TYPES, 32)
        self.res_emb = nn.Embedding(N_RES_TYPES, 24)
        self.elem_emb = nn.Embedding(N_ELEM_TYPES, 8)
        self.in_proj = nn.Sequential(
            nn.Linear(32 + 24 + 8 + 8, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim),
        )
        self.layers = nn.ModuleList([EGNNLayer(hidden_dim=hidden_dim, dropout=dropout) for _ in range(n_layers)])

    def forward(self, atom_id, res_id, elem_id, node_scalar, pos, edge_index, edge_meta):
        h0 = torch.cat([self.atom_emb(atom_id), self.res_emb(res_id), self.elem_emb(elem_id), node_scalar], dim=-1)
        h = self.in_proj(h0)
        x = pos
        for layer in self.layers:
            h, x = layer(h, x, edge_index, edge_meta)
        return h, x


class AdaptiveSmooth8PairHead(nn.Module):
    """Per-mode Symmetric Pair Readout with Adaptive Context Gate and Smooth-8 Log-Time ROD."""

    def __init__(self, static_dim: int, gnn_dim: int, probe_dim: int = N_PROBE_FEATS,
                 ctx_dim: int = N_CTX_FEATS, n_knots: int = 8, hidden: int = 128, dropout: float = 0.15):
        super().__init__()
        # Static + 3D EGNN branch (0 ps representation)
        self.static_norm = nn.LayerNorm(static_dim)
        self.gnn_norm = nn.LayerNorm(2 * gnn_dim + 1)
        self.static_3d_mlp = nn.Sequential(
            nn.Linear(static_dim + 2 * gnn_dim + 1, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_knots),
        )
        # Dual-Probe-40 + 3D EGNN dynamic branch
        self.probe_norm = nn.LayerNorm(probe_dim)
        self.dyn_mlp = nn.Sequential(
            nn.Linear(static_dim + 2 * gnn_dim + 1 + probe_dim, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_knots + 3),  # 8 log-time knots + 3 continuous eq targets
        )
        self.probe_shortcut = nn.Linear(probe_dim, n_knots)
        # Adaptive context gate: balances static+3D vs Dual-Probe-40 per candidate & horizon
        self.gate_net = nn.Sequential(
            nn.LayerNorm(ctx_dim),
            nn.Linear(ctx_dim, 32),
            nn.SiLU(),
            nn.Linear(32, n_knots),
        )
        nn.init.zeros_(self.gate_net[-1].weight)
        nn.init.zeros_(self.gate_net[-1].bias)

    def forward(self, static_x: torch.Tensor, ha: torch.Tensor, hb: torch.Tensor,
                neural_shift: torch.Tensor, probe_x: torch.Tensor, ctx_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sx = self.static_norm(static_x)
        sym = self.gnn_norm(torch.cat([ha + hb, torch.abs(ha - hb), neural_shift.unsqueeze(-1)], dim=-1))
        px = self.probe_norm(probe_x)

        s3d_knots = self.static_3d_mlp(torch.cat([sx, sym], dim=-1))
        dyn_out = self.dyn_mlp(torch.cat([sx, sym, px], dim=-1))
        dyn_knots = dyn_out[:, :s3d_knots.size(1)] + self.probe_shortcut(px)
        cont = dyn_out[:, s3d_knots.size(1):]

        g = torch.sigmoid(self.gate_net(ctx_x))
        knots = (1.0 - g) * s3d_knots + g * dyn_knots
        return knots, cont


class Stage3LinearCalibrator(nn.Module):
    def __init__(self, unc_dim: int, n_knots: int = 8):
        super().__init__()
        self.norm = nn.LayerNorm(unc_dim)
        self.linear = nn.Linear(unc_dim, 2 * n_knots)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, logits: torch.Tensor, unc_feats: torch.Tensor) -> torch.Tensor:
        out = self.linear(self.norm(unc_feats))
        k = logits.size(1)
        log_t = out[:, :k].clamp(-0.7, 0.7)
        bias = out[:, k:].clamp(-1.0, 1.0)
        return logits * torch.exp(-log_t) + bias


class MolCastaT3Mv1(nn.Module):
    """Unified 6-Phenomena MolCasta T3M-v1 Model."""

    def __init__(self, hidden_dim: int = 128, n_layers: int = 5, dropout: float = 0.05):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.gnn = FullAtomEGNN(hidden_dim=hidden_dim, n_layers=n_layers, dropout=dropout)
        self.res_attn = nn.Linear(hidden_dim, 1)
        self.charged_attn = nn.Linear(hidden_dim, 1)

        # Static feature dim = original static_dim + 1 (origin_h_cos)
        static_dims = {
            "hb_form": 21, "hb_diss": 21,
            "ct_form": 11, "ct_diss": 11,
            "sb_form": 11, "sb_diss": 11,
        }
        self.heads = nn.ModuleDict({
            m: AdaptiveSmooth8PairHead(static_dim=static_dims[m], gnn_dim=hidden_dim)
            for m in MODES
        })
        self.calibrators = nn.ModuleDict({
            m: Stage3LinearCalibrator(unc_dim=N_CTX_FEATS, n_knots=len(KNOTS8))
            for m in MODES
        })
        self.register_buffer("interp_h6", torch.from_numpy(build_log_interp_matrix(KNOTS8, H6_NS)))

    def _pool_residues(self, h_atom, x_atom, res_idx, n_res, mask=None):
        n_nodes = h_atom.size(0)
        scores = (self.charged_attn(h_atom) if mask is not None else self.res_attn(h_atom)).squeeze(-1).float()
        if mask is not None:
            scores = scores.masked_fill(~mask, -1e4)
        w = torch.exp(scores.clamp(-20.0, 20.0))
        if mask is not None:
            w = w * mask.float()
        w_sum = torch.zeros(n_res, device=h_atom.device, dtype=torch.float32)
        w_sum.index_add_(0, res_idx, w)
        w_norm = w / w_sum[res_idx].clamp_min(1e-6)
        h_res = torch.zeros(n_res, h_atom.size(1), device=h_atom.device, dtype=torch.float32)
        h_res.index_add_(0, res_idx, h_atom.float() * w_norm.unsqueeze(-1))
        x_res = torch.zeros(n_res, 3, device=x_atom.device, dtype=torch.float32)
        x_res.index_add_(0, res_idx, x_atom.float() * w_norm.unsqueeze(-1))
        return h_res.to(h_atom.dtype), x_res.to(x_atom.dtype)

    def forward_protein(self, batch: dict, query_horizons_ns: np.ndarray | None = None,
                        apply_stage3: bool = False) -> dict:
        pos0 = batch["heavy_pos"]
        h_atom, x_atom = self.gnn(
            batch["heavy_atom_id"], batch["heavy_res_id"], batch["heavy_elem_id"],
            batch["node_scalar"], pos0, batch["edge_index"], batch["edge_meta"],
        )
        n_res = batch["n_res"]
        res_idx = batch["heavy_res_idx"]
        h_res, x_res = self._pool_residues(h_atom, x_atom, res_idx, n_res)
        charged_mask = batch["node_scalar"][:, 4] > 0.5
        h_chg, x_chg = self._pool_residues(h_atom, x_atom, res_idx, n_res, mask=charged_mask)
        _, x_res0 = self._pool_residues(h_atom, pos0, res_idx, n_res)
        _, x_chg0 = self._pool_residues(h_atom, pos0, res_idx, n_res, mask=charged_mask)

        if query_horizons_ns is None:
            interp = self.interp_h6
        else:
            interp = torch.from_numpy(build_log_interp_matrix(KNOTS8, np.asarray(query_horizons_ns, dtype=np.float64))).to(pos0.device)

        out = {}
        for m in MODES:
            xk = f"{m}_X"
            if xk not in batch or batch[xk].size(0) == 0:
                continue
            sx = batch[xk]
            px = batch[f"{m}_probe40"]
            cx = batch[f"{m}_ctx"]

            if m.startswith("hb"):
                ph = batch[f"{m}_pair_heavy"]
                ia, ib = ph[:, 0], ph[:, 1]
                ha, hb = h_atom[ia], h_atom[ib]
                d0_n = torch.linalg.norm(pos0[ia] - pos0[ib], dim=-1)
                d1_n = torch.linalg.norm(x_atom[ia] - x_atom[ib], dim=-1)
                nshift = d1_n - d0_n
            elif m.startswith("ct"):
                pr = batch[f"{m}_pair"]
                ra, rb = pr[:, 0], pr[:, 1]
                ha, hb = h_res[ra], h_res[rb]
                if f"{m}_pair_heavy" in batch:
                    ph = batch[f"{m}_pair_heavy"]
                    ha = 0.5 * (ha + h_atom[ph[:, 0]])
                    hb = 0.5 * (hb + h_atom[ph[:, 1]])
                    nshift = torch.linalg.norm(x_atom[ph[:, 0]] - x_atom[ph[:, 1]], dim=-1) - torch.linalg.norm(pos0[ph[:, 0]] - pos0[ph[:, 1]], dim=-1)
                else:
                    nshift = torch.linalg.norm(x_res[ra] - x_res[rb], dim=-1) - torch.linalg.norm(x_res0[ra] - x_res0[rb], dim=-1)
            else:
                pr = batch[f"{m}_pair"]
                ra, rb = pr[:, 0], pr[:, 1]
                ha, hb = h_chg[ra], h_chg[rb]
                nshift = torch.linalg.norm(x_chg[ra] - x_chg[rb], dim=-1) - torch.linalg.norm(x_chg0[ra] - x_chg0[rb], dim=-1)

            knots, cont = self.heads[m](sx, ha, hb, nshift, px, cx)
            if apply_stage3:
                knots = self.calibrators[m](knots, cx)
            logits = knots @ interp.T
            out[m] = {"knots": knots, "logits": logits, "cont": cont, "ctx": cx}
        return out


# --- Standalone 2-Component Time-Decay Copula (NumPy, zero external deps) ---

def copula_pair_states(earlier: np.ndarray, later: np.ndarray, gap_ns: float | np.ndarray,
                       params: tuple[float, float, float]) -> np.ndarray:
    """Exact 4-state joint distribution [P(00), P(01), P(10), P(11)] preserving exact marginals."""
    a, b = np.broadcast_arrays(earlier, later)
    w0, w1, tau = params
    strength = w0 + w1 * np.exp(-np.asarray(gap_ns, dtype=np.float64) / max(tau, 1e-3))
    indep = a * b
    p11 = indep + strength * (np.minimum(a, b) - indep)
    return np.stack((1.0 - a - b + p11, b - p11, a - p11, p11), axis=-1).clip(0.0, 1.0)


def copula_sequence_probability(p: np.ndarray, y: np.ndarray, times_ns: np.ndarray,
                                params: tuple[float, float, float]) -> np.ndarray:
    """Exact sequence likelihood for arbitrary binary trajectories under 2-component copula."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=bool)
    times = np.asarray(times_ns, dtype=np.float64)
    fixed, reset, tau = params

    def interval(start: int, end: int) -> np.ndarray:
        up = np.where(y[:, start:end], p[:, start:end], 1.0).min(axis=1)
        down = np.where(y[:, start:end], 0.0, p[:, start:end]).max(axis=1)
        return np.maximum(0.0, up - down)

    indep = np.where(y, p, 1.0 - p).prod(axis=1)
    total = (1.0 - fixed - reset) * indep + fixed * interval(0, len(times))
    if reset > 0.0:
        t = len(times)
        prefix = np.zeros((len(p), t + 1), dtype=np.float64)
        prefix[:, 0] = 1.0
        for end in range(1, t + 1):
            for start in range(end):
                survival = math.exp(-(times[end - 1] - times[start]) / tau)
                restart = -math.expm1(-(times[start] - times[start - 1]) / tau) if start else 1.0
                prefix[:, end] += prefix[:, start] * restart * survival * interval(start, end)
        total += reset * prefix[:, -1]
    return total
