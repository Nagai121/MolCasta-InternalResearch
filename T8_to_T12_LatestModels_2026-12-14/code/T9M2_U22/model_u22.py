"""T9M2 (Package 2): U22NextGenCore — Uniting Next-Gen LLM/Small-AI & MolCasta-Specific Breakthroughs!

Architecture innovations over U21TriangleUnifiedCore (T8M1), strictly within 8 GB VRAM (~5.5M params):
  1. 2.2 Spatial-Physical Engram (~0.5 MB, O(1) hashed multi-head motif memory)
  2. 2.5 mHC (Manifold-Constrained Hyper-Connections: 4 parallel streams [Geometry / Physics / Evolution+Engram / Dynamics]
         mixed via Sinkhorn doubly-stochastic matrices -> 3.6 Physics vs. Statistical separation built in!)
  3. 2.4 Block AttnRes (input-dependent softmax attention over 5 distinct depth blocks, zero PreNorm dilution)
  4. 2.1 Looped 2D Triangle + 3.1 Dynamic Triangle Update (1 weight-tied FastTriangleBlock looped 2 static + 1 DYNAMIC
         step after injecting 6-frame MD / hallucinated pair distance deltas into Z_pair!)
  5. 2.3 TRM Recursive Refinement (weight-tied internal state z <-> tentative answer y loop, supports test-time K scaling!)
  6. 3.3 Multi-Modal Latent Futures (K=4 trajectory branches with mixture weights pi_k -> marginalized ROD probabilities
         AND multi-modal Shrimpback distance distributions!)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(r"d:\KineScope")
T7M2_DIR = ROOT / "experiments" / "T7M2_U20_Core"
T8M1_DIR = ROOT / "experiments" / "T8M1_U21_TriangleCore"
T9M1_DIR = ROOT / "experiments" / "T9M1_Package1_FrozenU21"

for _p in (T7M2_DIR, T8M1_DIR, T9M1_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from model_u20 import (
    ALL_19_MODES,
    HEAVY_PAIR_MODES,
    N_KNOTS,
    PAIR_MODES,
    PAIR_STATIC_DIMS,
    RES_MODES,
    DistanceBiasedAllostericAttention,
    MultiVectorEquivLayer,
    ShrimpbackLatentReasoner,
    compute_atom_traj_invariants,
    compute_pair_traj_invariants,
    compute_res_traj_invariants,
    scatter_mean_max,
)
from model_u20_v2 import ResidueGNNLayer
from model_u21 import FastTriangleBlock, U21PairHead, U21ResHead
from train_package1_frontend import SpatialPhysicalEngram


# ---------------------------------------------------------------------------
# 2.5 mHC: Manifold-Constrained Hyper-Connections (4 Parallel Streams, Sinkhorn)
# ---------------------------------------------------------------------------
def sinkhorn_doubly_stochastic(logits: torch.Tensor, n_iters: int = 4) -> torch.Tensor:
    """Project (..., S, S) matrix onto the Birkhoff polytope (doubly stochastic manifold)."""
    M = torch.exp(logits.clamp(-8.0, 8.0))
    for _ in range(n_iters):
        M = M / M.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        M = M / M.sum(dim=-2, keepdim=True).clamp(min=1e-6)
    return M


class mHCStreamMixer(nn.Module):
    """Manifold-Constrained Hyper-Connection mixing 4 streams [Geom, Phys, Evol+Engram, Dyn] (4 x 40 = 160)."""

    def __init__(self, n_streams: int = 4, d_s: int = 40):
        super().__init__()
        self.n_streams = n_streams
        self.d_s = d_s
        # Initialize near identity matrix so streams stay cleanly separated unless mixing helps!
        self.base_logits = nn.Parameter(torch.eye(n_streams) * 2.5)
        self.dyn_gate = nn.Linear(n_streams * d_s, n_streams * n_streams)
        nn.init.zeros_(self.dyn_gate.weight)
        nn.init.zeros_(self.dyn_gate.bias)

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        # streams: (R, S, d_s)
        R, S, ds = streams.shape
        flat = streams.reshape(R, S * ds)
        logits = self.base_logits.unsqueeze(0) + 0.25 * self.dyn_gate(flat).view(R, S, S)
        P = sinkhorn_doubly_stochastic(logits.float(), n_iters=4).to(streams.dtype)  # (R, S, S)
        return torch.einsum("rij,rjd->rid", P, streams)


# ---------------------------------------------------------------------------
# 2.4 Block AttnRes: Depth-Wise Softmax Attention over Preceding Blocks
# ---------------------------------------------------------------------------
class BlockAttnRes(nn.Module):
    """Input-dependent softmax attention over a stack of B block outputs (B, R, d)."""

    def __init__(self, d: int = 160):
        super().__init__()
        self.q_proj = nn.Linear(d, d // 4)
        self.k_proj = nn.Linear(d, d // 4)
        self.norm = nn.LayerNorm(d)

    def forward(self, blocks: list[torch.Tensor]) -> torch.Tensor:
        # blocks: list of B tensors each (R, d)
        stack = torch.stack(blocks, dim=0)                         # (B, R, d)
        q = self.q_proj(blocks[-1])                                # (R, d/4)
        k = self.k_proj(stack)                                     # (B, R, d/4)
        scores = (k * q.unsqueeze(0)).sum(-1) / math.sqrt(q.size(-1))  # (B, R)
        w = torch.softmax(scores, dim=0).unsqueeze(-1)             # (B, R, 1)
        return self.norm((w * stack).sum(dim=0))


# ---------------------------------------------------------------------------
# 3.3 Multi-Modal Latent Futures (K=4 branches, marginalized logits)
# ---------------------------------------------------------------------------
class MultiModalFutureHead(nn.Module):
    """Generates K=4 latent future branches + mixture weights pi_k for marginalized 19-mode ROD."""

    def __init__(self, d: int = 160, n_modes_k: int = 4):
        super().__init__()
        self.K = n_modes_k
        self.pi_head = nn.Sequential(nn.Linear(d * 2, d // 2), nn.SiLU(), nn.Linear(d // 2, n_modes_k))
        self.branch_delta = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, n_modes_k * N_KNOTS))
        nn.init.zeros_(self.branch_delta[-1].weight)
        nn.init.zeros_(self.branch_delta[-1].bias)

    def marginalize(self, base_knots: torch.Tensor, h_feat: torch.Tensor, pi: torch.Tensor) -> torch.Tensor:
        """base_knots: (M, 16), h_feat: (M, d), pi: (K,) -> marginalized logits (M, 16)."""
        dk = self.branch_delta(h_feat).view(-1, self.K, N_KNOTS)   # (M, K, 16)
        k_logits = base_knots.unsqueeze(1) + 0.5 * dk              # (M, K, 16)
        probs = torch.sigmoid(k_logits.float())
        p_mix = (probs * pi.float().view(1, self.K, 1)).sum(dim=1).clamp(1e-5, 1.0 - 1e-5)
        return torch.logit(p_mix).to(base_knots.dtype)


# ---------------------------------------------------------------------------
# U22NextGenCore
# ---------------------------------------------------------------------------
class U22NextGenCore(nn.Module):
    """T9M2 Package 2 Full-Scratch Next-Gen Core:
       mHC(4 streams) + Engram + Block AttnRes + Looped Dynamic Triangle + TRM(K) + Multi-Modal Futures(K=4)!"""

    def __init__(self, d: int = 160, d_z: int = 48, dropout: float = 0.15):
        super().__init__()
        self.d = d
        self.d_s = d // 4  # 40 dims x 4 mHC streams = 160!
        self.d_z = d_z

        # L0 Heavy-Atom Equivariant Trunk (with is_ligand flag!)
        self.elem_emb = nn.Embedding(16, 16)
        self.atom_emb = nn.Embedding(64, 24)
        self.res_emb = nn.Embedding(32, 24)
        self.lig_emb = nn.Embedding(2, 8)
        self.atom_in_proj = nn.Sequential(nn.Linear(16 + 24 + 24 + 8 + 8 + 6, d), nn.LayerNorm(d), nn.SiLU())
        self.l0_stat_layers = nn.ModuleList([MultiVectorEquivLayer(d_s=d, n_vec=4, dropout=dropout) for _ in range(3)])

        # 2.2 Spatial-Physical Engram (O(1) hashed motif memory, ~0.4 MB!)
        self.engram = SpatialPhysicalEngram(d_ctx=d, table_size=2048, d_mem=24, n_heads=2)

        # 2.5 mHC + 3.6 Physics/Stats Disentangled 4-Stream Encoders (4 x 40 = 160)
        self.s0_geom = nn.Sequential(nn.Linear(d * 2, self.d_s), nn.LayerNorm(self.d_s), nn.SiLU())
        self.s1_phys = nn.Sequential(nn.Linear(7 + 34 + 11 + 4 + 24 + 32, self.d_s), nn.LayerNorm(self.d_s), nn.SiLU())
        self.s2_evol = nn.Sequential(nn.Linear(64 + d, self.d_s), nn.LayerNorm(self.d_s), nn.SiLU())
        self.s3_dyn_init = nn.Parameter(torch.zeros(1, self.d_s))
        self.mhc_mix1 = mHCStreamMixer(4, self.d_s)
        self.mhc_mix2 = mHCStreamMixer(4, self.d_s)

        # L1 Residue GNN + Allosteric Attention
        self.l1_gnn_layers = nn.ModuleList([ResidueGNNLayer(d=d, dropout=dropout) for _ in range(2)])
        self.l1_stat_attn = nn.ModuleList([DistanceBiasedAllostericAttention(d=d, n_heads=4, dropout=dropout) for _ in range(2)])

        # 2.1 Looped + 3.1 Dynamic 2D Triangle Block (1 WEIGHT-TIED FastTriangleBlock looped 2 static + 1 dynamic!)
        self.h_to_z_l = nn.Linear(d, d_z)
        self.h_to_z_r = nn.Linear(d, d_z)
        self.register_buffer("rbf_centers", torch.linspace(2.0, 26.0, 16))
        self.pair_geom_proj = nn.Sequential(nn.Linear(21, d_z), nn.LayerNorm(d_z), nn.SiLU(), nn.Linear(d_z, d_z))
        self.shared_tri_block = FastTriangleBlock(d_z=d_z, dropout=dropout)
        self.tri_step_emb = nn.Embedding(4, d_z)
        # Dynamic 2D pair update from 6-frame CA trajectory deltas (dd_a, dd_b, std_a, std_b)
        self.dyn_pair_proj = nn.Sequential(nn.Linear(4, d_z), nn.LayerNorm(d_z), nn.SiLU(), nn.Linear(d_z, d_z))
        nn.init.zeros_(self.dyn_pair_proj[-1].weight); nn.init.zeros_(self.dyn_pair_proj[-1].bias)
        self.z_to_h = nn.Sequential(nn.Linear(d_z * 2, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))
        nn.init.zeros_(self.z_to_h[-1].weight); nn.init.zeros_(self.z_to_h[-1].bias)

        # Built-in Zero-MD 3D Dynamics Hallucinator
        self.hall_atom = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d, 14))
        self.hall_res = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d, 26))

        # Core Separation v2 Socket -> Stream 3 (Dynamics) + L0/L1 Dynamic Refinement
        self.gear_mlp = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, d * 2))
        self.atom_traj_proj = nn.Sequential(nn.Linear(14, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.res_traj_proj = nn.Sequential(nn.Linear(26, self.d_s), nn.LayerNorm(self.d_s), nn.SiLU(), nn.Linear(self.d_s, self.d_s))
        self.probe_shell_proj = nn.Sequential(nn.Linear(64, self.d_s), nn.LayerNorm(self.d_s), nn.SiLU(), nn.Linear(self.d_s, self.d_s))
        for mp in (self.atom_traj_proj, self.res_traj_proj, self.probe_shell_proj):
            nn.init.zeros_(mp[-1].weight); nn.init.zeros_(mp[-1].bias)

        self.l0_dyn_layer = MultiVectorEquivLayer(d_s=d, n_vec=4, dropout=dropout)
        self.l1_dyn_attn = DistanceBiasedAllostericAttention(d=d, n_heads=4, dropout=dropout)

        # 2.4 Block AttnRes (selectively attends across 5 depth blocks!)
        self.block_attn_res = BlockAttnRes(d=d)

        # Shrimpback Latent Reasoning
        self.shrimpback = ShrimpbackLatentReasoner(d=d, n_h=10, dropout=dropout)

        # 19-Mode Triangle + Dual-Socket ROD Heads
        self.pair_heads = nn.ModuleDict({m: U21PairHead(PAIR_STATIC_DIMS[m], d=d, d_z=d_z, dropout=dropout) for m in PAIR_MODES})
        self.res_heads = nn.ModuleDict({m: U21ResHead(18, d=d, d_z=d_z, dropout=dropout) for m in RES_MODES})

        # 2.3 TRM Weight-Tied Recursive Refiner (z <-> tentative y loop!)
        self.trm_y_proj = nn.Sequential(nn.Linear(len(ALL_19_MODES) * 2, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d, d))
        self.trm_attn = DistanceBiasedAllostericAttention(d=d, n_heads=4, dropout=dropout)
        self.trm_step_emb = nn.Embedding(4, d)

        # 3.3 Multi-Modal Latent Futures (K=4 branches)
        self.multimodal = MultiModalFutureHead(d=d, n_modes_k=4)

    def encode_static_trunk(self, batch: dict) -> dict:
        device = batch["heavy_pos"].device
        dtype = next(self.parameters()).dtype
        N = batch["heavy_pos"].size(0)
        n_res = int(batch["n_res"])

        elem = batch["heavy_elem_id"].long().clamp(0, 15)
        atom = batch["heavy_atom_id"].long().clamp(0, 63)
        res = batch["heavy_res_id"].long().clamp(0, 31)
        is_lig = batch.get("is_ligand", torch.zeros(N, device=device, dtype=torch.long)).long().clamp(0, 1)
        h_a = self.atom_in_proj(torch.cat([
            self.elem_emb(elem), self.atom_emb(atom), self.res_emb(res), self.lig_emb(is_lig),
            batch["node_scalar"].to(dtype), batch["ff_atom_elec"].to(dtype),
        ], dim=-1))
        v_a = torch.zeros((N, 4, 3), device=device, dtype=dtype)
        pos = batch["heavy_pos"].to(dtype)
        ei, em = batch["edge_index"].long(), batch["edge_meta"].to(dtype)
        for layer in self.l0_stat_layers:
            h_a, v_a = layer(h_a, v_a, pos, ei, em)

        r_idx = batch["heavy_res_idx"].long().clamp(0, n_res - 1)
        h_rmean, h_rmax = scatter_mean_max(h_a, r_idx, n_res)

        anm_lrt = batch.get("res_anm_lrt", torch.zeros((n_res, 24), device=device, dtype=dtype)).to(device=device, dtype=dtype)
        esm150 = batch.get("esm150_pca64", torch.zeros((n_res, 64), device=device, dtype=dtype)).to(device=device, dtype=dtype)
        res_land = batch.get("res_land", torch.zeros((n_res, 32), device=device, dtype=dtype)).to(device=device, dtype=dtype)

        # Build 4 disentangled mHC streams: [Geom, Phys, Evol+Engram, Dyn_init]
        s0 = self.s0_geom(torch.cat([h_rmean, h_rmax], dim=-1))
        s1 = self.s1_phys(torch.cat([
            batch["res_anm"].to(dtype), batch["rigid_void_res"].to(dtype),
            batch["vina_res"].to(dtype), batch["elec_feat"].to(dtype), anm_lrt, res_land,
        ], dim=-1))
        eng_m = self.engram(h_rmean, batch)
        s2 = self.s2_evol(torch.cat([esm150, eng_m], dim=-1))
        s3 = self.s3_dyn_init.to(dtype).expand(n_res, -1)

        streams = self.mhc_mix1(torch.stack([s0, s1, s2, s3], dim=1))  # (R, 4, 40)
        b0_l0 = streams.reshape(n_res, self.d)

        ca_pos = batch["ca_pos"].to(dtype)
        ca_ei, ca_em = batch["ca_edge_index"].long(), batch["ca_edge_meta"].to(dtype)
        h_ca = b0_l0
        for gl in self.l1_gnn_layers:
            h_ca = gl(h_ca, ca_pos, ca_ei, ca_em)
        b1_gnn = h_ca

        for attn in self.l1_stat_attn:
            h_ca = attn(h_ca, ca_pos)
        b2_allo = h_ca

        # 2.1 Looped 2D Triangle (2 static loops with shared weights!)
        diff = ca_pos[:, None, :] - ca_pos[None, :, :]
        dmat = torch.linalg.norm(diff, dim=-1).clamp(min=0.1)
        u_hat = diff / dmat.unsqueeze(-1)
        rbf = torch.exp(-0.5 * ((dmat.unsqueeze(-1) - self.rbf_centers.to(dtype)) / 2.0) ** 2)
        idx = torch.arange(n_res, device=device, dtype=dtype)
        sdiff = (idx[:, None] - idx[None, :]).abs()
        seq_f = torch.stack([torch.log1p(sdiff) * 0.25, (sdiff <= 2).to(dtype)], dim=-1)

        if "res_hess3x3" in batch and "res_soft_vecs" in batch:
            H3 = batch["res_hess3x3"].to(device=device, dtype=dtype)
            hu = torch.einsum("ijb,iab->ija", u_hat, H3)
            stiff_i = (hu * u_hat).sum(-1).clamp(-10.0, 10.0) * 0.1
            sv = batch["res_soft_vecs"].to(device=device, dtype=dtype)
            sp = ((sv[:, None, :, :] - sv[None, :, :, :]) * u_hat.unsqueeze(2)).sum(-1).pow(2).mean(-1).clamp(0.0, 5.0)
            hess_f = torch.stack([(stiff_i + stiff_i.T) * 0.5, (stiff_i - stiff_i.T).abs(), sp], dim=-1)
        else:
            hess_f = torch.zeros((n_res, n_res, 3), device=device, dtype=dtype)

        z = self.h_to_z_l(h_ca).unsqueeze(1) + self.h_to_z_r(h_ca).unsqueeze(0) + self.pair_geom_proj(torch.cat([rbf, seq_f, hess_f], dim=-1))
        for step in range(2):
            z = self.shared_tri_block(z + self.tri_step_emb(torch.tensor(step, device=device)).to(dtype))

        return {
            "h_atom": h_a, "v_atom": v_a, "h_ca": h_ca, "z_pair": z,
            "b0_l0": b0_l0, "b1_gnn": b1_gnn, "b2_allo": b2_allo,
        }

    def forward_from_trunk(
        self,
        batch: dict,
        trunk: dict,
        traj3d: dict | None = None,
        probe_dict: dict | None = None,
        gear_meta: torch.Tensor | None = None,
        lr_pairs: torch.Tensor | None = None,
        trm_steps: int = 2,
    ) -> dict:
        device = batch["heavy_pos"].device
        dtype = trunk["h_atom"].dtype
        N = batch["heavy_pos"].size(0)
        n_res = int(batch["n_res"])
        r_idx = batch["heavy_res_idx"].long().clamp(0, n_res - 1)
        pos = batch["heavy_pos"].to(dtype)
        ca_pos = batch["ca_pos"].to(dtype)

        if gear_meta is None:
            ht = 1.0 if traj3d is not None else 0.0
            hp = 1.0 if probe_dict is not None else 0.0
            gear_meta = torch.tensor([0.0, 0.0, ht, hp], device=device, dtype=dtype)
        else:
            gear_meta = gear_meta.to(device=device, dtype=dtype)

        if traj3d is not None:
            traj3d = {k: (v.to(device=device, dtype=dtype) if torch.is_tensor(v) else v) for k, v in traj3d.items()}

        pred_atom_inv = self.hall_atom(trunk["h_atom"]).clamp(-6.0, 6.0)
        pred_res_inv = self.hall_res(trunk["h_ca"]).clamp(-6.0, 6.0)

        if traj3d is not None and gear_meta[2].item() > 0.0:
            atom_inv = compute_atom_traj_invariants(traj3d, N, device, dtype)
            res_inv = compute_res_traj_invariants(atom_inv, r_idx, batch["heavy_atom_id"].long(), ca_pos, traj3d, n_res)
            eff_t_conf = gear_meta[2].clamp(0.0, 1.0)
        else:
            atom_inv, res_inv = pred_atom_inv, pred_res_inv
            eff_t_conf = torch.tensor(0.45, device=device, dtype=dtype)

        gb = self.gear_mlp(gear_meta)
        gamma, beta = 1.0 + 0.2 * torch.tanh(gb[: self.d]), 0.2 * gb[self.d :]
        p_conf = gear_meta[3].clamp(0.0, 1.0)

        h_a = trunk["h_atom"] + eff_t_conf * (gamma * self.atom_traj_proj(atom_inv) + beta)
        v_a = trunk["v_atom"]
        if traj3d is not None and gear_meta[2].item() > 0.0:
            v_traj = torch.stack([traj3d["disp_a"], traj3d["disp_b"], traj3d["disp_em"], traj3d["f0"] * 0.25], dim=1)
            v_a = v_a + gear_meta[2] * v_traj
        h_a, v_a = self.l0_dyn_layer(h_a, v_a, pos, batch["edge_index"].long(), batch["edge_meta"].to(dtype))
        h_res_dyn, _ = scatter_mean_max(h_a, r_idx, n_res)

        # Inject Dynamic Trajectory & Probe32 shell specifically into Stream 3, then mix via mHC!
        streams = trunk["h_ca"].view(n_res, 4, self.d_s).clone()
        s3_delta = eff_t_conf * self.res_traj_proj(res_inv)
        if probe_dict is not None and p_conf.item() > 0.0:
            p32_full = torch.zeros((n_res, 32), device=device, dtype=dtype)
            c32 = torch.zeros((n_res, 1), device=device, dtype=dtype)
            for rm in RES_MODES:
                pk = f"{rm}_probe32"
                if pk in probe_dict and probe_dict[pk].size(0) > 0 and f"{rm}_res" in batch:
                    ri = batch[f"{rm}_res"].long()
                    pv = probe_dict[pk].to(device=device, dtype=dtype).clamp(-10.0, 10.0)
                    if pv.size(0) == ri.size(0):
                        p32_full.index_add_(0, ri, pv)
                        c32.index_add_(0, ri, torch.ones((ri.size(0), 1), device=device, dtype=dtype))
            p32_full = p32_full / c32.clamp(min=1.0)
            dmat = torch.linalg.norm(ca_pos[:, None, :] - ca_pos[None, :, :], dim=-1)
            m14 = ((dmat > 0.1) & (dmat <= 14.0)).to(dtype)
            w14 = m14 / m14.sum(-1, keepdim=True).clamp(min=1.0)
            s3_delta = s3_delta + p_conf * self.probe_shell_proj(torch.cat([p32_full, w14 @ p32_full], dim=-1))
        streams[:, 3, :] = streams[:, 3, :] + s3_delta
        h_ca = self.mhc_mix2(streams).reshape(n_res, self.d) + 0.25 * (h_res_dyn - trunk["h_ca"])

        # 3.1 Dynamic Triangle Update: inject 6-frame MD pair distance deltas into Z_pair and run 3rd looped step!
        z_pair = trunk["z_pair"]
        if traj3d is not None and "ca_disp6" in traj3d and gear_meta[2].item() > 0.0:
            cd6 = traj3d["ca_disp6"]  # (6, R, 3)
            d0 = torch.linalg.norm(ca_pos[:, None, :] - ca_pos[None, :, :], dim=-1)
            ca_a = ca_pos.unsqueeze(0) + cd6[:3]
            ca_b = ca_pos.unsqueeze(0) + cd6[3:]
            da = torch.linalg.norm(ca_a[:, :, None, :] - ca_a[:, None, :, :], dim=-1) - d0.unsqueeze(0)
            db = torch.linalg.norm(ca_b[:, :, None, :] - ca_b[:, None, :, :], dim=-1) - d0.unsqueeze(0)
            dyn_p = torch.stack([da.mean(0), db.mean(0), da.std(0), db.std(0)], dim=-1).clamp(-6.0, 6.0)
            z_pair = z_pair + gear_meta[2] * self.dyn_pair_proj(dyn_p)
        z_pair = self.shared_tri_block(z_pair + self.tri_step_emb(torch.tensor(2, device=device)).to(dtype))
        z_res = z_pair.mean(dim=1)
        h_ca = h_ca + self.z_to_h(torch.cat([z_res, z_pair.max(dim=1).values], dim=-1))
        h_ca = self.l1_dyn_attn(h_ca, ca_pos)
        b3_dyn = h_ca

        # Shrimpback Latent Reasoning
        modes_u = batch.get("modes_u", None)
        modes_inv_l = batch.get("modes_inv_l", None)
        if modes_u is not None:
            modes_u = modes_u.to(device=device, dtype=dtype)
            modes_inv_l = modes_inv_l.to(device=device, dtype=dtype)
        h_ca, sb_out = self.shrimpback(h_ca, ca_pos, res_inv, traj3d, lr_pairs, modes_u, modes_inv_l)
        b4_sb = h_ca

        # 2.4 Block AttnRes: Selectively attend across all 5 depth blocks!
        h_ca = self.block_attn_res([trunk["b0_l0"], trunk["b1_gnn"], trunk["b2_allo"], b3_dyn, b4_sb])

        # Stage D Pass 1: Initial tentative answer y^(0)
        cur_kn, pass1_h, pass1_rids = {}, {}, {}
        for m in PAIR_MODES:
            xk = f"{m}_X"
            if xk not in batch or batch[xk].size(0) == 0:
                continue
            if m in HEAVY_PAIR_MODES and f"{m}_pair_heavy" in batch:
                is_h = True; pidx = batch[f"{m}_pair_heavy"].long(); ra, rb = r_idx[pidx[:, 0]], r_idx[pidx[:, 1]]
            elif f"{m}_pair" in batch:
                is_h = False; pidx = batch[f"{m}_pair"].long(); ra, rb = pidx[:, 0], pidx[:, 1]
            elif f"{m}_pair_heavy" in batch:
                is_h = True; pidx = batch[f"{m}_pair_heavy"].long(); ra, rb = r_idx[pidx[:, 0]], r_idx[pidx[:, 1]]
            else:
                continue
            ha = h_a[pidx[:, 0]] if is_h else h_ca[pidx[:, 0]]
            hb = h_a[pidx[:, 1]] if is_h else h_ca[pidx[:, 1]]
            z_ij = 0.5 * (z_pair[ra, rb] + z_pair[rb, ra])
            p_traj = compute_pair_traj_invariants(pidx, is_h, pos, ca_pos, r_idx, traj3d, device, dtype)
            p40 = probe_dict.get(f"{m}_probe40") if probe_dict is not None else None
            if p40 is not None and p40.size(0) != pidx.size(0):
                p40 = None
            kn0, hp0 = self.pair_heads[m].forward_pass1(batch[xk].to(dtype), ha, hb, z_ij, p_traj, p40, gear_meta)
            cur_kn[m] = kn0; pass1_h[m] = hp0; pass1_rids[m] = (ra, rb)

        ca_disp10 = sb_out["ca_disp10"]
        for m in RES_MODES:
            xk = f"{m}_X"
            if xk not in batch or batch[xk].size(0) == 0:
                continue
            rid = batch[f"{m}_res"].long()
            p32 = probe_dict.get(f"{m}_probe32") if probe_dict is not None else None
            if p32 is not None and p32.size(0) != rid.size(0):
                p32 = None
            kn0, hr0 = self.res_heads[m].forward_pass1(batch[xk].to(dtype), h_res_dyn[rid], h_ca[rid], z_res[rid], res_inv[rid], ca_disp10[rid], p32, gear_meta)
            cur_kn[m] = kn0; pass1_h[m] = hr0; pass1_rids[m] = rid

        # 2.3 TRM Weight-Tied Recursive Refinement (K=trm_steps cycles of z <-> y!)
        z_state = h_ca
        for k_step in range(max(1, trm_steps)):
            cm_sum = torch.zeros((n_res, len(ALL_19_MODES) * 2), device=device, dtype=dtype)
            cm_cnt = torch.zeros((n_res, len(ALL_19_MODES)), device=device, dtype=dtype)
            for mi, m in enumerate(PAIR_MODES):
                if m not in cur_kn: continue
                ra, rb = pass1_rids[m]
                probs = torch.sigmoid(cur_kn[m].detach()).to(dtype)
                pm, pl = probs.mean(-1), probs[:, -4:].mean(-1)
                cm_sum[:, mi * 2].index_add_(0, ra, pm); cm_sum[:, mi * 2].index_add_(0, rb, pm)
                cm_sum[:, mi * 2 + 1].index_add_(0, ra, pl); cm_sum[:, mi * 2 + 1].index_add_(0, rb, pl)
                ones = torch.ones_like(pm)
                cm_cnt[:, mi].index_add_(0, ra, ones); cm_cnt[:, mi].index_add_(0, rb, ones)
            for rj, m in enumerate(RES_MODES):
                if m not in cur_kn: continue
                mi = len(PAIR_MODES) + rj
                rid = pass1_rids[m]
                probs = torch.sigmoid(cur_kn[m].detach()).to(dtype)
                pm, pl = probs.mean(-1), probs[:, -4:].mean(-1)
                cm_sum[:, mi * 2].index_add_(0, rid, pm)
                cm_sum[:, mi * 2 + 1].index_add_(0, rid, pl)
                cm_cnt[:, mi].index_add_(0, rid, torch.ones_like(pm))

            cm_feat = cm_sum / cm_cnt.clamp(min=1.0).repeat_interleave(2, dim=-1)
            s_emb = self.trm_step_emb(torch.tensor(min(k_step, 3), device=device)).to(dtype)
            dz = self.trm_attn(z_state + self.trm_y_proj(cm_feat) + s_emb, ca_pos) - z_state
            z_state = z_state + 0.5 * dz
            for m in PAIR_MODES:
                if m in cur_kn:
                    ra, rb = pass1_rids[m]
                    cur_kn[m] = cur_kn[m] + (1.0 / trm_steps) * self.pair_heads[m].forward_refine(pass1_h[m], dz[ra], dz[rb])
            for m in RES_MODES:
                if m in cur_kn:
                    rid = pass1_rids[m]
                    cur_kn[m] = cur_kn[m] + (1.0 / trm_steps) * self.res_heads[m].forward_refine(pass1_h[m], dz[rid])

        # 3.3 Multi-Modal Latent Futures (K=4 marginalized probabilities!)
        pi = torch.softmax(self.multimodal.pi_head(torch.cat([z_state.mean(0), z_state.max(0).values], dim=-1)), dim=-1)
        preds = {}
        for m in ALL_19_MODES:
            if m in cur_kn:
                preds[m] = {"knots": self.multimodal.marginalize(cur_kn[m], pass1_h[m], pi)}

        return {
            "modes": preds, "shrimpback": sb_out, "future_pi": pi,
            "pred_atom_inv": pred_atom_inv, "pred_res_inv": pred_res_inv,
        }

    def forward(
        self, batch: dict, traj3d: dict | None = None, probe_dict: dict | None = None,
        gear_meta: torch.Tensor | None = None, lr_pairs: torch.Tensor | None = None, trm_steps: int = 2,
    ) -> dict:
        trunk = self.encode_static_trunk(batch)
        return self.forward_from_trunk(batch, trunk, traj3d=traj3d, probe_dict=probe_dict, gear_meta=gear_meta, lr_pairs=lr_pairs, trm_steps=trm_steps)
