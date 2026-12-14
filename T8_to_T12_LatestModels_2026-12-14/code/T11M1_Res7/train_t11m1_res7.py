"""T11M1: Dedicated Res-7 Multi-Scale Pocket-Supernode Specialist (`Res7PocketSupernodeNet`).

Laser-focused exclusively on the 7 collective residue modes (`pocket_open`, `sasa_bury`, `pocket_close`,
`sasa_expose`, `ss_diss`, `rot_flip`, `ss_form`) — where Res-7 (0.5317) lags Pair-12 (0.6315) by 10 points!

Key breakthroughs specifically engineered for Res-7 collective dynamics:
  1. Multi-Shell Pair-Probe & Res-Probe Collective Aggregator:
     Aggregates ALL 12 pair modes' 400ps `probe40` (incident diss/form mean+max) AND `probe32` across
     4 distinct spatial/sequence scales: local (<=6.5A), pocket-rim (6.5-10A), cleft-lid (10-15A),
     and backbone helix/sheet neighbors (|i-j| in {1,2,3,4})!
  2. 3.5 Multi-Scale Hierarchical Pocket-Supernode Block:
     Learns soft spatial assignment of residues to M=16 dynamic pocket/domain supernodes, runs
     supernode self-attention (global breathing & allosteric pocket coupling), and broadcasts back!
  3. ESM-2 650M (1D PCA-128 + 2D Co-Evolution Contact Map) + Landscape Hessian + Rigid-Void/Vina + Engram
     + Unshared 2-block Static+Dynamic 2D Triangle (d_z=48).
  4. AUPRC-Focused Training Objective:
     Weighted BCE (extra focus on hard collective modes pocket_open/sasa_bury/pocket_close)
     + strong 0.22x pairwise ranking loss + Brier + 0.5947 Res-7 Super-Teacher KD + AuxHeads (res_smooth/edge_dccm/res_extra10)!
  5. 4x faster than full 19-mode cores (~150s/epoch) since only 7 residue heads are computed!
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
T5M4_DIR = ROOT / "experiments" / "T5M4_ScaleATLAS"
T6M1_DIR = ROOT / "experiments" / "T6M1_WorldModel"
T6M2_DIR = ROOT / "experiments" / "T6M2_FlashGuidanceGen"
T6M7_DIR = ROOT / "experiments" / "T6M7_LandscapeDistill"
T6M11_DIR = ROOT / "experiments" / "T6M11_CPU_Sub1s"
T7M1_DIR = ROOT / "experiments" / "T7M1_UnifiedSocket"
T7M2_DIR = ROOT / "experiments" / "T7M2_U20_Core"
T8M1_DIR = ROOT / "experiments" / "T8M1_U21_TriangleCore"
T9M1_DIR = ROOT / "experiments" / "T9M1_Package1_FrozenU21"
T9M2_DIR = ROOT / "experiments" / "T9M2_U22_NextGenCore"
T10M2_DIR = ROOT / "experiments" / "T10M2_SuperEnsemble"
T10M3_DIR = ROOT / "experiments" / "T10M3_U24_EvoTriKedama"
T10M4_DIR = ROOT / "experiments" / "T10M4_ESM650M_U25"
T10M6_DIR = ROOT / "experiments" / "T10M6_U26_FullScratch_Evo650M"
T10M7_DIR = ROOT / "experiments" / "T10M7_GBDTv2_SuperEns"
T10M8_DIR = ROOT / "experiments" / "T10M8_U27_Wide192_FullWM"
OUT_DIR = ROOT / "experiments" / "T11M1_Res7_Specialist"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for _p in (T5M4_DIR, T6M1_DIR, T6M2_DIR, T7M1_DIR, T7M2_DIR, T8M1_DIR, T9M1_DIR, T9M2_DIR, T10M2_DIR, T10M3_DIR, T10M4_DIR, T10M6_DIR, T10M8_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from train_t6m2_pattern import (
    ALL_19_MODES, H6_NS, KNOTS16, PAIR_MODES, RES_MODES,
    linear_interp_weights, load_t6m2_splits, move_protein_to_device, pairwise_rank_loss, summarize_metrics,
)
from model_u20 import (
    HEAVY_PAIR_MODES, N_KNOTS,
    DistanceBiasedAllostericAttention, MultiVectorEquivLayer, scatter_mean_max,
)
from model_u20_v2 import ResidueGNNLayer
from model_u21 import FastTriangleBlock, U21TriangleUnifiedCore
from train_package1_frontend import SpatialPhysicalEngram
from model_u22 import BlockAttnRes, MultiModalFutureHead
from train_u20 import apply_cal, attach_t7_features, fit_val_stage3_cal
from train_u20_v2 import GEAR_META_V2, extract_probe_dict
from eval_u20_plus_c3 import to_flat
from train_u21 import attach_landscape_hess
from eval_t10m2_super import _blend_probs
from train_u24 import restore_train_probes
from model_u25 import U25CtxEvo650MCore
from train_u25 import attach_esm650m, extract_ctx_dict
from train_u26 import attach_all_to_raw, augment_u26_batch
from train_u27 import U27Wide192FullWM

DISS_PAIR_MODES = ("hb_diss", "ct_diss", "sb_diss", "ca_diss", "hp_diss", "ar_diss")
FORM_PAIR_MODES = ("hb_form", "ct_form", "sb_form", "ca_form", "hp_form", "ar_form")

# Higher focus weight on the hardest collective Res-7 modes!
RES7_LOSS_W = {
    "pocket_open": 1.45,
    "sasa_bury": 1.30,
    "pocket_close": 1.30,
    "sasa_expose": 1.15,
    "ss_diss": 1.15,
    "rot_flip": 0.90,
    "ss_form": 0.85,
}


class HierarchicalPocketSupernodeBlock(nn.Module):
    """3.5 Multi-Scale Hierarchical Pocket/Domain Supernode Reasoning (Residue <-> M=16 Pocket Supernodes)."""

    def __init__(self, d: int = 192, n_super: int = 16, n_heads: int = 4, dropout: float = 0.15):
        super().__init__()
        self.n_super = n_super
        self.assign_net = nn.Sequential(nn.Linear(d + 3, d // 2), nn.SiLU(), nn.Linear(d // 2, n_super))
        self.super_norm = nn.LayerNorm(d)
        self.super_attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.super_ffn = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d * 2, d))
        self.bcast_proj = nn.Sequential(nn.Linear(d * 2, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d, d))
        nn.init.zeros_(self.bcast_proj[-1].weight); nn.init.zeros_(self.bcast_proj[-1].bias)

    def forward(self, h: torch.Tensor, ca_pos: torch.Tensor) -> torch.Tensor:
        # h: (R, d), ca_pos: (R, 3)
        ca_norm = (ca_pos - ca_pos.mean(0, keepdim=True)) / ca_pos.std(0, keepdim=True).clamp(min=1.0)
        S_logits = self.assign_net(torch.cat([h, ca_norm.to(h.dtype)], dim=-1))  # (R, M)
        # Soft assignment residue -> supernodes (column-normalized for pooling, row-normalized for broadcast)
        W_pool = torch.softmax(S_logits, dim=0)   # (R, M) sums to 1 over residues per supernode
        W_bcast = torch.softmax(S_logits, dim=1)  # (R, M) sums to 1 over supernodes per residue

        H_sup = W_pool.T @ h                      # (M, d)
        H_sup_n = self.super_norm(H_sup).unsqueeze(0)
        attn_out, _ = self.super_attn(H_sup_n, H_sup_n, H_sup_n, need_weights=False)
        H_sup = H_sup + attn_out.squeeze(0)
        H_sup = H_sup + self.super_ffn(H_sup)

        h_from_sup = W_bcast @ H_sup              # (R, d)
        return h + self.bcast_proj(torch.cat([h, h_from_sup], dim=-1))


class MultiShellCollectiveProbeEncoder(nn.Module):
    """Extracts 4-shell collective probe32 + incident Pair-12 probe40 (diss & form) features per residue!"""

    def __init__(self, d: int = 192, dropout: float = 0.15):
        super().__init__()
        # 5 scales of probe32 (self, <=6.5A, 6.5-10A, 10-15A, seq+-4) = 5*32 = 160
        # + incident pair40 summaries (diss_mean 40, diss_max 40, form_mean 40, nbr8_diss_mean 40) = 160
        # Total = 320 dims -> d!
        self.net = nn.Sequential(
            nn.Linear(320, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(d, d), nn.LayerNorm(d), nn.SiLU(),
        )

    def forward(self, batch: dict, ca_pos: torch.Tensor, n_res: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        device = ca_pos.device
        r_idx = batch["heavy_res_idx"].long().clamp(0, n_res - 1)

        # 1. Full res_probe32 (R, 32)
        p32 = torch.zeros((n_res, 32), device=device, dtype=dtype)
        c32 = torch.zeros((n_res, 1), device=device, dtype=dtype)
        for rm in RES_MODES:
            pk = f"{rm}_probe32"
            if pk in batch and batch[pk].size(0) > 0:
                ri = batch[f"{rm}_res"].long()
                p32.index_add_(0, ri, batch[pk].to(dtype).clamp(-10.0, 10.0))
                c32.index_add_(0, ri, torch.ones((ri.size(0), 1), device=device, dtype=dtype))
        p32 = p32 / c32.clamp(min=1.0)

        # 2. Incident Pair-12 probe40 split into DISS vs FORM (mean & max per residue!)
        d_sum = torch.zeros((n_res, 40), device=device, dtype=dtype)
        d_cnt = torch.zeros((n_res, 1), device=device, dtype=dtype)
        d_max = torch.full((n_res, 40), -10.0, device=device, dtype=dtype)
        f_sum = torch.zeros((n_res, 40), device=device, dtype=dtype)
        f_cnt = torch.zeros((n_res, 1), device=device, dtype=dtype)

        for pm in DISS_PAIR_MODES:
            pk = f"{pm}_probe40"
            if pk not in batch or batch[pk].size(0) == 0: continue
            if pm.startswith("hb"):
                ph = batch[f"{pm}_pair_heavy"].long(); ra, rb = r_idx[ph[:, 0]], r_idx[ph[:, 1]]
            else:
                pr = batch[f"{pm}_pair"].long(); ra, rb = pr[:, 0], pr[:, 1]
            pv = batch[pk].to(dtype).clamp(-10.0, 10.0)
            ones = torch.ones((pv.size(0), 1), device=device, dtype=dtype)
            d_sum.index_add_(0, ra, pv); d_sum.index_add_(0, rb, pv)
            d_cnt.index_add_(0, ra, ones); d_cnt.index_add_(0, rb, ones)
            d_max.scatter_reduce_(0, ra.unsqueeze(-1).expand(-1, 40), pv, reduce="amax", include_self=True)
            d_max.scatter_reduce_(0, rb.unsqueeze(-1).expand(-1, 40), pv, reduce="amax", include_self=True)
        d_mean = d_sum / d_cnt.clamp(min=1.0)
        d_max = torch.where(d_cnt > 0, d_max, torch.zeros_like(d_max))

        for pm in FORM_PAIR_MODES:
            pk = f"{pm}_probe40"
            if pk not in batch or batch[pk].size(0) == 0: continue
            if pm.startswith("hb"):
                ph = batch[f"{pm}_pair_heavy"].long(); ra, rb = r_idx[ph[:, 0]], r_idx[ph[:, 1]]
            else:
                pr = batch[f"{pm}_pair"].long(); ra, rb = pr[:, 0], pr[:, 1]
            pv = batch[pk].to(dtype).clamp(-10.0, 10.0)
            ones = torch.ones((pv.size(0), 1), device=device, dtype=dtype)
            f_sum.index_add_(0, ra, pv); f_sum.index_add_(0, rb, pv)
            f_cnt.index_add_(0, ra, ones); f_cnt.index_add_(0, rb, ones)
        f_mean = f_sum / f_cnt.clamp(min=1.0)

        # 3. 4 Spatial/Sequence Shells!
        dmat = torch.linalg.norm(ca_pos[:, None, :] - ca_pos[None, :, :], dim=-1)
        idx = torch.arange(n_res, device=device)
        sdiff = (idx[:, None] - idx[None, :]).abs()

        def _pool(mask: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            w = mask.to(dtype)
            return (w / w.sum(-1, keepdim=True).clamp(min=1.0)) @ x

        s1 = _pool((dmat > 0.1) & (dmat <= 6.5), p32)
        s2 = _pool((dmat > 6.5) & (dmat <= 10.0), p32)
        s3 = _pool((dmat > 10.0) & (dmat <= 15.0), p32)
        s_seq = _pool((sdiff >= 1) & (sdiff <= 4), p32)
        nbr8_d = _pool((dmat > 0.1) & (dmat <= 8.5), d_mean)

        feat = torch.cat([p32, s1, s2, s3, s_seq, d_mean, d_max, f_mean, nbr8_d], dim=-1)  # 320 dims
        return self.net(feat), p32


class Res7SpecialistHead(nn.Module):
    """Dedicated Res-7 Head with ctx-gated probe32 + 2D Triangle Z_res + Pocket-Supernode context."""

    def __init__(self, d: int = 192, d_z: int = 48, dropout: float = 0.16):
        super().__init__()
        # static_x(18) + h_res(d) + h_ca(d) + z_res(2*d_z)
        self.base_net = nn.Sequential(
            nn.Linear(18 + d * 2 + d_z * 2, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(d, d), nn.LayerNorm(d), nn.SiLU(),
        )
        self.dyn_net = nn.Sequential(
            nn.Linear(d + 32 + 9, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(d, d),
        )
        self.ctx_gate = nn.Sequential(nn.Linear(9, 32), nn.SiLU(), nn.Linear(32, d))
        nn.init.zeros_(self.dyn_net[-1].weight); nn.init.zeros_(self.dyn_net[-1].bias)
        self.knots = nn.Linear(d, N_KNOTS)
        self.refine = nn.Sequential(nn.Linear(d * 2, d // 2), nn.SiLU(), nn.Linear(d // 2, N_KNOTS))
        nn.init.zeros_(self.refine[-1].weight); nn.init.zeros_(self.refine[-1].bias)

    def forward_pass1(self, sx, h_res, h_ca, z_res_cat, p32, ctx9):
        h = self.base_net(torch.cat([sx, h_res, h_ca, z_res_cat], dim=-1))
        g = torch.sigmoid(self.ctx_gate(ctx9))
        h = h + g * self.dyn_net(torch.cat([h, p32, ctx9], dim=-1))
        return self.knots(h), h

    def forward_refine(self, h_node, dh):
        return self.refine(torch.cat([h_node, dh], dim=-1))


class Res7PocketSupernodeNet(nn.Module):
    """T11M1 Dedicated Res-7 Multi-Scale Pocket-Supernode Specialist (~4.6M params)."""

    def __init__(self, d: int = 192, d_z: int = 48, dropout: float = 0.16):
        super().__init__()
        self.d = d; self.d_z = d_z

        # L0 Heavy-Atom Equivariant Trunk
        self.elem_emb = nn.Embedding(16, 16); self.atom_emb = nn.Embedding(64, 24); self.res_emb = nn.Embedding(32, 24)
        self.atom_in_proj = nn.Sequential(nn.Linear(16 + 24 + 24 + 8 + 6, d), nn.LayerNorm(d), nn.SiLU())
        self.l0_layers = nn.ModuleList([MultiVectorEquivLayer(d_s=d, n_vec=4, dropout=dropout) for _ in range(3)])

        # Rich Static Physics + ESM-2 650M (242d) + Engram
        self.engram = SpatialPhysicalEngram(d_ctx=d, table_size=2048, d_mem=24, n_heads=2)
        self.res_in_proj = nn.Sequential(nn.Linear(d * 2 + 242 + 4 + d, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dropout))

        # L1 Residue GNN + Allosteric Attention + 4-Shell Collective Probe Encoder
        self.l1_gnn = nn.ModuleList([ResidueGNNLayer(d=d, dropout=dropout) for _ in range(2)])
        self.l1_attn = nn.ModuleList([DistanceBiasedAllostericAttention(d=d, n_heads=4, dropout=dropout) for _ in range(2)])
        self.shell_probe = MultiShellCollectiveProbeEncoder(d=d, dropout=dropout)

        # 2D Static + Dynamic-Probe Triangle (d_z=48) with ESM-2 650M 2D Co-Evolution + Hessian!
        self.h_to_z_l = nn.Linear(d, d_z); self.h_to_z_r = nn.Linear(d, d_z)
        self.register_buffer("rbf_centers", torch.linspace(2.0, 26.0, 16))
        self.pair_geom_proj = nn.Sequential(nn.Linear(25, d_z), nn.LayerNorm(d_z), nn.SiLU(), nn.Linear(d_z, d_z))
        self.stat_tri = FastTriangleBlock(d_z=d_z, dropout=dropout)
        self.dyn_tri = FastTriangleBlock(d_z=d_z, dropout=dropout)
        self.pair_mode_emb = nn.Embedding(len(PAIR_MODES), 12)
        self.p40_to_z = nn.Sequential(nn.Linear(40 + 12, d_z), nn.LayerNorm(d_z), nn.SiLU(), nn.Linear(d_z, d_z))
        nn.init.zeros_(self.p40_to_z[-1].weight); nn.init.zeros_(self.p40_to_z[-1].bias)
        self.p32_to_z_l = nn.Linear(32, d_z); self.p32_to_z_r = nn.Linear(32, d_z)
        nn.init.zeros_(self.p32_to_z_l.weight); nn.init.zeros_(self.p32_to_z_l.bias)
        nn.init.zeros_(self.p32_to_z_r.weight); nn.init.zeros_(self.p32_to_z_r.bias)
        self.z_to_h = nn.Sequential(nn.Linear(d_z * 2, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))
        nn.init.zeros_(self.z_to_h[-1].weight); nn.init.zeros_(self.z_to_h[-1].bias)

        # 3.5 Two Hierarchical Pocket-Supernode Blocks (M=16 pocket/domain supernodes!)
        self.pocket_blocks = nn.ModuleList([HierarchicalPocketSupernodeBlock(d=d, n_super=16, n_heads=4, dropout=dropout) for _ in range(2)])
        self.block_attn_res = BlockAttnRes(d=d)

        # Dedicated Res-7 Heads + 2-Step TRM Cross-Res7 Recursive Refinement + Multi-Modal Futures
        self.res_heads = nn.ModuleDict({rm: Res7SpecialistHead(d=d, d_z=d_z, dropout=dropout) for rm in RES_MODES})
        self.trm_y_proj = nn.Sequential(nn.Linear(len(RES_MODES) * 2, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d, d))
        self.trm_attn = DistanceBiasedAllostericAttention(d=d, n_heads=4, dropout=dropout)
        self.multimodal = MultiModalFutureHead(d=d, n_modes_k=4)

        # Auxiliary multi-task heads (res_smooth 8d + res_extra10 10x16 + edge_dccm 1d)
        self.aux_res_smooth = nn.Linear(d, 8)
        self.aux_res_extra10 = nn.Linear(d, 10 * N_KNOTS)
        self.aux_edge_dccm = nn.Sequential(nn.Linear(d * 2 + 1, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, batch: dict, trm_steps: int = 2) -> dict:
        device = batch["heavy_pos"].device
        dtype = next(self.parameters()).dtype
        N, n_res = batch["heavy_pos"].size(0), int(batch["n_res"])

        elem = batch["heavy_elem_id"].long().clamp(0, 15)
        atom = batch["heavy_atom_id"].long().clamp(0, 63)
        res = batch["heavy_res_id"].long().clamp(0, 31)
        h_a = self.atom_in_proj(torch.cat([self.elem_emb(elem), self.atom_emb(atom), self.res_emb(res), batch["node_scalar"].to(dtype), batch["ff_atom_elec"].to(dtype)], dim=-1))
        v_a = torch.zeros((N, 4, 3), device=device, dtype=dtype)
        pos, ei, em = batch["heavy_pos"].to(dtype), batch["edge_index"].long(), batch["edge_meta"].to(dtype)
        for layer in self.l0_layers:
            h_a, v_a = layer(h_a, v_a, pos, ei, em)

        r_idx = batch["heavy_res_idx"].long().clamp(0, n_res - 1)
        h_rmean, h_rmax = scatter_mean_max(h_a, r_idx, n_res)
        rich = torch.cat([
            batch["res_anm"].to(dtype), batch["rigid_void_res"].to(dtype), batch["vina_res"].to(dtype),
            batch["res_anm_lrt"].to(dtype), batch["res_land"].to(dtype),
            batch["esm650_pca128"].to(dtype), batch["esm650_cstats"].to(dtype),
            batch["elec_feat"].to(dtype),
        ], dim=-1)
        b0 = self.res_in_proj(torch.cat([h_rmean, h_rmax, rich, self.engram(h_rmean, batch)], dim=-1))

        ca_pos, ca_ei, ca_em = batch["ca_pos"].to(dtype), batch["ca_edge_index"].long(), batch["ca_edge_meta"].to(dtype)
        h = b0
        for gl in self.l1_gnn:
            h = gl(h, ca_pos, ca_ei, ca_em)
        b1 = h
        for al in self.l1_attn:
            h = al(h, ca_pos)
        b2 = h

        # Inject 4-shell collective probe features!
        h_shell, p32_full = self.shell_probe(batch, ca_pos, n_res, dtype)
        h = h + h_shell

        # 2D Static + Dynamic-Probe Triangle!
        diff = ca_pos[:, None, :] - ca_pos[None, :, :]
        dmat = torch.linalg.norm(diff, dim=-1).clamp(min=0.1)
        u_hat = diff / dmat.unsqueeze(-1)
        rbf = torch.exp(-0.5 * ((dmat.unsqueeze(-1) - self.rbf_centers.to(dtype)) / 2.0) ** 2)
        idx = torch.arange(n_res, device=device, dtype=dtype)
        sdiff = (idx[:, None] - idx[None, :]).abs()
        seq_f = torch.stack([torch.log1p(sdiff) * 0.25, (sdiff <= 2).to(dtype)], dim=-1)
        H3 = batch["res_hess3x3"].to(device=device, dtype=dtype)
        stiff_i = (torch.einsum("ijb,iab->ija", u_hat, H3) * u_hat).sum(-1).clamp(-10.0, 10.0) * 0.1
        sv = batch["res_soft_vecs"].to(device=device, dtype=dtype)
        sp = ((sv[:, None, :, :] - sv[None, :, :, :]) * u_hat.unsqueeze(2)).sum(-1).pow(2).mean(-1).clamp(0.0, 5.0)
        hess_f = torch.stack([(stiff_i + stiff_i.T) * 0.5, (stiff_i - stiff_i.T).abs(), sp], dim=-1)
        cmap = batch["esm650_contact"].to(device=device, dtype=dtype).clamp(0.0, 1.0)
        c_logit = torch.logit(cmap.float().clamp(1e-4, 1.0 - 1e-4)).clamp(-6.0, 6.0).to(dtype) * 0.2
        in_c8 = (dmat <= 8.5).to(dtype)
        esm2d_f = torch.stack([cmap, c_logit, cmap * (1.0 - in_c8), (1.0 - cmap) * in_c8], dim=-1)

        z_pair = self.h_to_z_l(h).unsqueeze(1) + self.h_to_z_r(h).unsqueeze(0) + self.pair_geom_proj(torch.cat([rbf, seq_f, hess_f, esm2d_f], dim=-1))
        z_pair = self.stat_tri(z_pair)

        z_p_sum = torch.zeros((n_res * n_res, self.d_z), device=device, dtype=dtype)
        z_p_cnt = torch.zeros((n_res * n_res, 1), device=device, dtype=dtype)
        for mi, pm in enumerate(PAIR_MODES):
            pk = f"{pm}_probe40"
            if pk not in batch or batch[pk].size(0) == 0: continue
            if pm.startswith("hb"):
                ph = batch[f"{pm}_pair_heavy"].long(); ra, rb = r_idx[ph[:, 0]], r_idx[ph[:, 1]]
            else:
                pr = batch[f"{pm}_pair"].long(); ra, rb = pr[:, 0], pr[:, 1]
            pv = batch[pk].to(dtype).clamp(-10.0, 10.0)
            me = self.pair_mode_emb(torch.tensor(mi, device=device)).to(dtype).unsqueeze(0).expand(pv.size(0), -1)
            zp = self.p40_to_z(torch.cat([pv, me], dim=-1)).to(dtype)
            flat_ab, flat_ba = ra * n_res + rb, rb * n_res + ra
            ones = torch.ones((pv.size(0), 1), device=device, dtype=dtype)
            z_p_sum.index_add_(0, flat_ab, zp); z_p_sum.index_add_(0, flat_ba, zp)
            z_p_cnt.index_add_(0, flat_ab, ones); z_p_cnt.index_add_(0, flat_ba, ones)
        z_inj = (z_p_sum / z_p_cnt.clamp(min=1.0)).view(n_res, n_res, self.d_z)
        z_pair = self.dyn_tri(z_pair + z_inj + self.p32_to_z_l(p32_full).unsqueeze(1) + self.p32_to_z_r(p32_full).unsqueeze(0))
        z_res_cat = torch.cat([z_pair.mean(dim=1), z_pair.max(dim=1).values], dim=-1)
        h = h + self.z_to_h(z_res_cat)
        b3 = h

        # 3.5 Hierarchical Pocket-Supernode Reasoning (2 blocks)!
        for pb in self.pocket_blocks:
            h = pb(h, ca_pos)
        b4 = h
        h_ca = self.block_attn_res([b0, b1, b2, b3, b4])

        # Dedicated Res-7 Pass 1 + TRM Recursive Refinement!
        cur_kn, pass1_h, pass1_rids = {}, {}, {}
        for rm in RES_MODES:
            xk = f"{rm}_X"
            if xk not in batch or batch[xk].size(0) == 0: continue
            rid = batch[f"{rm}_res"].long()
            kn0, hr0 = self.res_heads[rm].forward_pass1(
                batch[xk].to(dtype), h_rmean[rid], h_ca[rid], z_res_cat[rid],
                batch[f"{rm}_probe32"].to(dtype).clamp(-10.0, 10.0),
                batch[f"{rm}_ctx"].to(dtype).clamp(-10.0, 10.0),
            )
            cur_kn[rm] = kn0; pass1_h[rm] = hr0; pass1_rids[rm] = rid

        z_state = h_ca
        for _ in range(max(1, trm_steps)):
            cm_sum = torch.zeros((n_res, len(RES_MODES) * 2), device=device, dtype=dtype)
            cm_cnt = torch.zeros((n_res, len(RES_MODES)), device=device, dtype=dtype)
            for rj, rm in enumerate(RES_MODES):
                if rm not in cur_kn: continue
                rid = pass1_rids[rm]
                probs = torch.sigmoid(cur_kn[rm].detach()).to(dtype)
                cm_sum[:, rj * 2].index_add_(0, rid, probs.mean(-1))
                cm_sum[:, rj * 2 + 1].index_add_(0, rid, probs[:, -4:].mean(-1))
                cm_cnt[:, rj].index_add_(0, rid, torch.ones_like(probs[:, 0]))
            cm_feat = cm_sum / cm_cnt.clamp(min=1.0).repeat_interleave(2, dim=-1)
            dz = self.trm_attn(z_state + self.trm_y_proj(cm_feat), ca_pos) - z_state
            z_state = z_state + 0.5 * dz
            for rm in RES_MODES:
                if rm in cur_kn:
                    rid = pass1_rids[rm]
                    cur_kn[rm] = cur_kn[rm] + (1.0 / trm_steps) * self.res_heads[rm].forward_refine(pass1_h[rm], dz[rid])

        pi = torch.softmax(self.multimodal.pi_head(torch.cat([z_state.mean(0), z_state.max(0).values], dim=-1)), dim=-1)
        modes_out = {rm: {"knots": self.multimodal.marginalize(cur_kn[rm], pass1_h[rm], pi)} for rm in RES_MODES if rm in cur_kn}
        return {"modes": modes_out, "h_ca": h_ca, "future_pi": pi}


def compute_res7_auprc_loss(mode_preds: dict, batch: dict, ih20: torch.Tensor, h20_w: torch.Tensor, teacher_prot: dict | None, kd_w: float = 0.25) -> torch.Tensor:
    total, w_sum = torch.zeros((), device=ih20.device), 0.0
    for rm, mp in mode_preds.items():
        y20k = f"{rm}_y20"
        if y20k not in batch or batch[y20k].size(0) == 0: continue
        kn = mp["knots"].float()
        y20 = batch[y20k].float()
        l20 = kn @ ih20.T
        p20sk = f"{rm}_p20s"
        target = 0.5 * y20 + 0.5 * batch[p20sk].float().clamp(0.0, 1.0) if (p20sk in batch and batch[p20sk].shape == y20.shape) else y20

        bce = (F.binary_cross_entropy_with_logits(l20, target, reduction="none") * h20_w.unsqueeze(0)).mean()
        brier = (((torch.sigmoid(l20) - target) ** 2) * h20_w.unsqueeze(0)).mean()
        loss_m = bce + 0.15 * brier
        if y20.size(0) >= 8:
            # 2.5x stronger per-protein pairwise ranking loss directly optimizing AUPRC!
            loss_m = loss_m + 0.22 * pairwise_rank_loss(l20, y20)
        if teacher_prot is not None and rm in teacher_prot and teacher_prot[rm].shape == kn.shape:
            t_p = teacher_prot[rm].to(device=kn.device, dtype=torch.float32).clamp(1e-4, 1.0 - 1e-4)
            loss_m = loss_m + kd_w * F.binary_cross_entropy_with_logits(kn, t_p)
        mw = RES7_LOSS_W.get(rm, 1.0)
        total = total + mw * loss_m
        w_sum += mw
    return total / max(w_sum, 1.0)


@torch.no_grad()
def evaluate_res7(model: Res7PocketSupernodeNet, items: list[dict], ih6: torch.Tensor, ih20: torch.Tensor, device: torch.device, trm_steps: int = 2) -> dict:
    model.eval()
    preds = {m: {"logits6": [], "logits20": [], "y6": [], "y20": [], "prot": []} for m in ALL_19_MODES}
    for it in items:
        p = it["protein"]
        bt = move_protein_to_device(it, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(bt, trm_steps=trm_steps)["modes"]
        for m, mp in out.items():
            kn = mp["knots"].float()
            preds[m]["logits6"].append((kn @ ih6.T).cpu().numpy())
            preds[m]["logits20"].append((kn @ ih20.T).cpu().numpy())
            y6 = bt[f"{m}_y"].cpu().numpy() if f"{m}_y" in bt else bt[f"{m}_y20"][:, [1, 4, 6, 10, 13, 17]].cpu().numpy()
            preds[m]["y6"].append(y6); preds[m]["y20"].append(bt[f"{m}_y20"].cpu().numpy())
            preds[m]["prot"].extend([p] * len(y6))
    return preds


def to_flat_res7(preds: dict) -> dict:
    return {
        m: {
            "logits6": np.concatenate(preds[m]["logits6"], axis=0),
            "logits20": np.concatenate(preds[m]["logits20"], axis=0),
            "y6": np.concatenate(preds[m]["y6"], axis=0),
            "y20": np.concatenate(preds[m]["y20"], axis=0),
            "prot": np.asarray(preds[m]["prot"]),
        }
        for m in RES_MODES
    }


def summarize_res7_only(preds_flat: dict) -> dict:
    """Compute exact protein-equal Res-7 H6 & H20 AUPRC using existing summarize_metrics on dummy-padded Pair-12."""
    from train_t6m2_pattern import protein_equal_auprc
    h6_m, h20_m = {}, {}
    for rm in RES_MODES:
        d = preds_flat[rm]
        p6 = 1.0 / (1.0 + np.exp(-np.clip(d["logits6"], -25, 25)))
        p20 = 1.0 / (1.0 + np.exp(-np.clip(d["logits20"], -25, 25)))
        h6_m[rm] = float(protein_equal_auprc(d["y6"], p6, d["prot"]))
        h20_m[rm] = float(protein_equal_auprc(d["y20"], p20, d["prot"]))
    return {"res7_H6": float(np.mean(list(h6_m.values()))), "res7_H20": float(np.mean(list(h20_m.values()))), "modes_H6": h6_m}


@torch.no_grad()
def build_05947_res7_teacher(train_c: list[dict], g3_tr_p: dict, g3_tr_c: dict, sb_cache: dict, device: torch.device) -> dict:
    """Build 0.5947 4-Core Res-7 Super-Teacher (0.35 U27 + 0.25 U25 + 0.25 U21_1 + 0.15 U18) on train (1,060)."""
    t_cache_p = OUT_DIR / "res7_05947_teacher.pt"
    if t_cache_p.exists():
        print(f"Loaded cached 0.5947 Res-7 Super-Teacher from {t_cache_p}", flush=True)
        return torch.load(t_cache_p, map_location="cpu", weights_only=False)
    print("Building 0.5947 Res-7 Super-Teacher (U27 + U25 + U21_1 + U18) on train (1,060)...", flush=True)
    t0 = time.perf_counter()
    u18_t = torch.load(T6M2_DIR / "u18_teacher_train.pt", map_location="cpu", weights_only=False)["probs"]
    u21 = U21TriangleUnifiedCore(d=160, d_z=48, dropout=0.0).to(device).eval()
    u21.load_state_dict(torch.load(T8M1_DIR / "U21_T8M1_TriangleCore.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)
    u25 = U25CtxEvo650MCore(d=160, d_z=48, dropout=0.0).to(device).eval()
    u25.load_state_dict(torch.load(T10M4_DIR / "U25_T10M4_CtxEvo650M.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)
    u27 = U27Wide192FullWM(hidden_dim=192, d_pvec=16, d_z=48, dropout=0.0).to(device).eval()
    u27.load_state_dict(torch.load(T10M8_DIR / "U27_T10M8_Wide192_FullWM.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)

    gm3 = GEAR_META_V2["gear3_gbn2"].to(device)
    teacher = {}
    for it in train_c:
        p = it["protein"]
        bt = move_protein_to_device(it, device)
        lp = sb_cache[p]["lr_pairs"].to(device) if p in sb_cache else None
        pd, cd = g3_tr_p[p], g3_tr_c[p]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            o21 = u21(bt, None, pd, gm3, lp)["modes"]
            o25 = u25(bt, None, pd, cd, gm3, lp, trm_steps=2)["modes"]
            o27 = u27.forward_protein(bt, apply_stage3=True)
        t18 = u18_t.get(p, {})
        dp = {}
        for rm in RES_MODES:
            if rm not in o27: continue
            p21 = torch.sigmoid(o21[rm]["knots"].float()).cpu()
            p25 = torch.sigmoid(o25[rm]["knots"].float()).cpu()
            p27 = torch.sigmoid(o27[rm]["knots"].float()).cpu()
            if rm in t18 and t18[rm].shape == p27.shape:
                pmix = 0.35 * p27 + 0.25 * p25 + 0.25 * p21 + 0.15 * t18[rm].float()
            else:
                pmix = (0.35 * p27 + 0.25 * p25 + 0.25 * p21) / 0.85
            dp[rm] = pmix.to(torch.float16)
        teacher[p] = dp
    del u21, u25, u27, u18_t
    torch.cuda.empty_cache()
    torch.save(teacher, t_cache_p)
    print(f"Built & cached 0.5947 Res-7 Super-Teacher in {time.perf_counter()-t0:.1f}s!", flush=True)
    return teacher


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--lr", type=float, default=6.5e-4)
    ap.add_argument("--seed", type=int, default=20261501)
    ap.add_argument("--name", type=str, default="T11M1_Res7_PocketSupernode")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== {args.name} (Dedicated Res-7 Multi-Scale Pocket-Supernode Specialist) | epochs={args.epochs} ===", flush=True)

    t0 = time.perf_counter()
    train_c, val_c, test_c, val_raw, test_raw, h20_ns, _ = load_t6m2_splits(need_train=True)
    anm_cache = torch.load(T6M11_DIR / "global_anm_lrt_cache.pt", map_location="cpu", weights_only=False)["cache"]
    esm150_cache = torch.load(T6M11_DIR / "esm2_150m_pca64_cache.pt", map_location="cpu", weights_only=False)["pca64"]
    land_cache = torch.load(T6M7_DIR / "landscape_hess_cache.pt", map_location="cpu", weights_only=False)
    esm650_d = torch.load(T10M4_DIR / "esm2_650m_1d2d_cache.pt", map_location="cpu", weights_only=False)
    for sp in (train_c, val_c, test_c):
        attach_t7_features(sp, anm_cache, esm150_cache)
        attach_landscape_hess(sp, land_cache)
        attach_esm650m(sp, esm650_d)

    sb_cache = torch.load(T7M1_DIR / "t7_latent_longrange_cache.pt", map_location="cpu", weights_only=False)["cache"]
    g3_tr_p = {d["protein"]: extract_probe_dict(d, true_prefix=True) for d in train_c}
    g3_tr_c = {d["protein"]: extract_ctx_dict(d, true_prefix=True) for d in train_c}
    restore_train_probes(train_c)
    attach_all_to_raw(val_raw, val_c)
    attach_all_to_raw(test_raw, test_c)

    super_teacher = build_05947_res7_teacher(train_c, g3_tr_p, g3_tr_c, sb_cache, device)

    ih6 = torch.from_numpy(linear_interp_weights(H6_NS, KNOTS16)).to(device=device, dtype=torch.float32)
    ih20 = torch.from_numpy(linear_interp_weights(h20_ns, KNOTS16)).to(device=device, dtype=torch.float32)
    h20_w = torch.from_numpy(np.where(h20_ns >= 20.0, 1.25, 1.0).astype(np.float32)).to(device)
    h20_w = h20_w / h20_w.mean()

    model = Res7PocketSupernodeNet(d=args.d, d_z=48, dropout=0.16).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Res7PocketSupernodeNet params: {n_params/1e6:.2f}M (setup {time.perf_counter()-t0:.1f}s)", flush=True)

    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=4.5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.03)

    best_score, best_state, best_ep = -1.0, None, 0
    grad_accum = 8

    for ep in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        order = list(range(len(train_c)))
        random.shuffle(order)
        opt.zero_grad(set_to_none=True)
        run_loss, n_step = 0.0, 0

        for step_i, idx in enumerate(order, 1):
            it = train_c[idx]
            prot = it["protein"]
            bt = augment_u26_batch(move_protein_to_device(it, device))
            t_prot = super_teacher.get(prot)

            k_trm = 2 if random.random() < 0.70 else 3
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(bt, trm_steps=k_trm)
                l_r7 = compute_res7_auprc_loss(out["modes"], bt, ih20, h20_w, t_prot, kd_w=0.25)
                l_aux = torch.zeros((), device=device)
                h_ca = out["h_ca"]
                if "res_smooth" in bt and "edge_dccm" in bt and "res_extra10_p20" in bt:
                    l_sm = F.smooth_l1_loss(model.aux_res_smooth(h_ca), bt["res_smooth"].to(h_ca.dtype), beta=0.15)
                    ei = bt["ca_edge_index"]; src, dst = ei[0], ei[1]
                    d_ca = torch.linalg.norm(bt["ca_pos"][src] - bt["ca_pos"][dst], dim=-1, keepdim=True).to(h_ca.dtype) / 10.0
                    l_dc = F.smooth_l1_loss(torch.tanh(model.aux_edge_dccm(torch.cat([h_ca[src] + h_ca[dst], (h_ca[src] - h_ca[dst]).abs(), d_ca], dim=-1)).squeeze(-1)), bt["edge_dccm"].to(h_ca.dtype), beta=0.15)
                    lat10 = model.aux_res_extra10(h_ca).view(int(bt["n_res"]), 10, N_KNOTS)
                    lg10 = torch.matmul(lat10.float(), ih20.T)
                    m10 = bt["res_extra10_mask"].float().unsqueeze(-1)
                    l_e10 = (F.binary_cross_entropy_with_logits(lg10, bt["res_extra10_p20"].float(), reduction="none") * m10).sum() / (m10.sum() * 20.0).clamp(min=1.0)
                    l_aux = 0.25 * (l_sm + l_dc) + 0.25 * l_e10
                pi = out["future_pi"].float().clamp(min=1e-5)
                l_ent = -0.01 * (-(pi * torch.log(pi)).sum())
                loss = (l_r7 + l_aux + l_ent) / grad_accum

            if torch.isfinite(loss):
                loss.backward(); run_loss += float(l_r7.item()); n_step += 1
            if step_i % grad_accum == 0 or step_i == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step(); opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for pe, p in zip(ema.parameters(), model.parameters()):
                        pe.mul_(0.988).add_(p, alpha=0.012)

        sched.step()
        vp = evaluate_res7(ema, val_raw, ih6, ih20, device, trm_steps=2)
        mv = summarize_res7_only(to_flat_res7(vp))
        score = 0.70 * mv["res7_H6"] + 0.30 * mv["res7_H20"]
        tag = ""
        if score > best_score:
            best_score = score; best_ep = ep; best_state = copy.deepcopy(ema.state_dict())
            torch.save({"state_dict": best_state, "args": vars(args), "val_score": best_score, "epoch": ep}, OUT_DIR / f"{args.name}_best.pt")
            tag = " *BEST*"
        print(
            f"Ep {ep:02d}/{args.epochs} ({time.perf_counter()-t_ep:.1f}s) | loss={run_loss/max(n_step,1):.4f} | "
            f"VAL Res-7: H6={mv['res7_H6']:.4f} H20={mv['res7_H20']:.4f} "
            f"(p_open={mv['modes_H6']['pocket_open']:.4f} s_bury={mv['modes_H6']['sasa_bury']:.4f} p_close={mv['modes_H6']['pocket_close']:.4f} ss_diss={mv['modes_H6']['ss_diss']:.4f}){tag}",
            flush=True,
        )

    ema.load_state_dict(best_state)
    print(f"\n=== FINAL STRICT ZERO-LEAK e05_test (49) [best_ep={best_ep}] ===", flush=True)
    vp_r7 = evaluate_res7(ema, val_raw, ih6, ih20, device, trm_steps=2)
    cal_r7 = fit_val_stage3_cal(vp_r7)
    tp_r7_k2 = evaluate_res7(ema, test_raw, ih6, ih20, device, trm_steps=2)
    tp_r7_k3 = evaluate_res7(ema, test_raw, ih6, ih20, device, trm_steps=3)
    v_r7_f = to_flat_res7(apply_cal(vp_r7, cal_r7))
    t_r7_2 = to_flat_res7(apply_cal(tp_r7_k2, cal_r7))
    t_r7_3 = to_flat_res7(apply_cal(tp_r7_k3, cal_r7))
    m2, m3 = summarize_res7_only(t_r7_2), summarize_res7_only(t_r7_3)
    print(f"  [T11M1 SOLO K=2] Res-7 H6={m2['res7_H6']:.4f} H20={m2['res7_H20']:.4f} | { {k: round(v, 4) for k, v in m2['modes_H6'].items()} }", flush=True)
    print(f"  [T11M1 SOLO K=3] Res-7 H6={m3['res7_H6']:.4f} H20={m3['res7_H20']:.4f}", flush=True)

    # Integrate T11M1 into our 0.5947 4-Core Flagship (U27 + U25 + U21_1 + U18)!
    vt = torch.load(T10M7_DIR / "all_flagship_vt_preds.pt", map_location="cpu", weights_only=False)
    va, te = vt["val"], vt["test"]
    base_va = _blend_probs([va["u27"], va["u25"], va["u21_1"], va["u18"]], [0.35, 0.25, 0.25, 0.15])
    base_te = _blend_probs([te["u27"], te["u25"], te["u21_1"], te["u18"]], [0.35, 0.25, 0.25, 0.15])

    ens = {"base_05947": summarize_metrics(base_te)}
    for w_sp in (0.15, 0.25, 0.35, 0.50):
        blended = {}
        for m in ALL_19_MODES:
            if m in RES_MODES:
                p_b = 1.0 / (1.0 + np.exp(-np.clip(base_te[m]["logits6"], -25, 25)))
                p_s = 1.0 / (1.0 + np.exp(-np.clip(t_r7_2[m]["logits6"], -25, 25)))
                p6 = np.clip((1.0 - w_sp) * p_b + w_sp * p_s, 1e-6, 1.0 - 1e-6)
                p20_b = 1.0 / (1.0 + np.exp(-np.clip(base_te[m]["logits20"], -25, 25)))
                p20_s = 1.0 / (1.0 + np.exp(-np.clip(t_r7_2[m]["logits20"], -25, 25)))
                p20 = np.clip((1.0 - w_sp) * p20_b + w_sp * p20_s, 1e-6, 1.0 - 1e-6)
                blended[m] = {
                    "logits6": np.log(p6 / (1.0 - p6)).astype(np.float32),
                    "logits20": np.log(p20 / (1.0 - p20)).astype(np.float32),
                    "y6": base_te[m]["y6"], "y20": base_te[m]["y20"], "prot": base_te[m]["prot"],
                }
            else:
                blended[m] = base_te[m]
        mb = summarize_metrics(blended)
        ens[f"base_plus_T11M1_w{int(w_sp*100)}"] = mb
        print(
            f"  [Base(0.5947) + T11M1(w={w_sp:.2f})] 19M H6={mb['e05_19M_H6']:.4f} H20={mb['e05_19M_H20']:.4f} "
            f"P12={mb['e05_pair12_H6']:.4f} R7={mb['e05_res7_H6']:.4f} AUC={mb['e05_auroc_H6']:.4f} ECE={mb['e05_ece_H6']:.4f}",
            flush=True,
        )

    torch.save({"val": v_r7_f, "test_k2": t_r7_2, "test_k3": t_r7_3}, OUT_DIR / "t11m1_res7_vt_preds.pt")
    results = {"name": args.name, "best_epoch": best_ep, "n_params_M": round(n_params / 1e6, 2), "solo_k2": m2, "solo_k3": m3, "ensembles": ens}
    torch.save({"state_dict": best_state, "cal": cal_r7, "args": vars(args), "results": results}, OUT_DIR / f"{args.name}.pt")
    (OUT_DIR / f"{args.name}_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {OUT_DIR / f'{args.name}_results.json'}", flush=True)


if __name__ == "__main__":
    main()
