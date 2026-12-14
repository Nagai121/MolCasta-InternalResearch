"""T11M4: Full-Scratch U28Res7SASA42Joint19M — Physics-Exact Multi-Radius SASA + Threshold-Crossing Margins
+ Pocket-Supernodes + SASA(t)->Pocket(t) 8A Spatial Consistency + Full 19M & AuxHeadsEvo!

Key Physical Breakthroughs targeting the 4 SASA/Pocket bottlenecks (85% of Res-7 gap):
  1. `sasa_geom42`: 5-radius 3D SASA (0.6, 1.0, 1.4, 2.2, 3.5 A), micro-void/neck/cave depths, HSE-up/down, exact threshold margins.
  2. `proj_margin18`: Exact probe-projected threshold crossings (r14 + dr_{m,x,n}_{a,b} - 0.25, loc_r0 + ldr_{m,x,n}_{a,b} - 0.30,
     8A-neighborhood margin crossing stats) injected into h_ca AND z_pair before Dynamic Triangle!
  3. `HierarchicalPocketSupernodeBlock` (M=16 learned 3D pocket/cavity supernodes) after Dynamic Triangle.
  4. Physics-Exact `SASA(t) -> Pocket(t)` 8A Spatial Consistency Layer: since loc_rSASA_i(t) = mean_{j in N8(i)} rSASA_j(t),
     predicted 16-knot sasa_expose/sasa_bury trajectories are pooled over the exact 8A CA neighbor graph and refined via
     a zero-init 1D Temporal Conv directly into pocket_open and pocket_close!
  5. Joint 19-mode + full AuxHeadsEvo (4-task world-model) + Res-7 upweighting & pairwise ranking loss!

Strict Zero-Leak: `e05_test` (49) is NEVER touched during training, selection, or Stage-3 calibration.
"""
from __future__ import annotations

import argparse
import copy
import json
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
T10M1_DIR = ROOT / "experiments" / "T10M1_U23_DynTriFlagship"
T10M2_DIR = ROOT / "experiments" / "T10M2_SuperEnsemble"
T10M3_DIR = ROOT / "experiments" / "T10M3_U24_EvoTriKedama"
T10M4_DIR = ROOT / "experiments" / "T10M4_ESM650M_U25"
T10M6_DIR = ROOT / "experiments" / "T10M6_U26_FullScratch_Evo650M"
T10M7_DIR = ROOT / "experiments" / "T10M7_GBDTv2_SuperEns"
T10M8_DIR = ROOT / "experiments" / "T10M8_U27_Wide192_FullWM"
T11M1_DIR = ROOT / "experiments" / "T11M1_Res7_Specialist"
T11M3_DIR = ROOT / "experiments" / "T11M3_MultiRadiusSASA"
OUT_DIR = ROOT / "experiments" / "T11M4_U28_Res7_SASA42"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for _p in (
    T5M4_DIR, T6M1_DIR, T6M2_DIR, T7M1_DIR, T7M2_DIR, T8M1_DIR, T9M1_DIR,
    T10M1_DIR, T10M2_DIR, T10M3_DIR, T10M4_DIR, T10M6_DIR, T10M8_DIR, T11M1_DIR,
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from train_t6m2_pattern import (
    ALL_19_MODES, H6_NS, KNOTS16, PAIR_MODES, RES_MODES,
    linear_interp_weights, load_t6m2_splits, move_protein_to_device, pairwise_rank_loss, summarize_metrics,
)
from run_t6_evolution import AuxHeadsEvo, MolCastaT4M2, N_KNOTS, RES_MODE_SELF_EXPERT
from train_u20 import apply_cal, attach_t7_features, fit_val_stage3_cal, summarize_u20_preds
from eval_u20_plus_c3 import to_flat
from train_u21 import attach_landscape_hess
from eval_t10m2_super import _blend_probs
from train_u24 import restore_train_probes
from train_u25 import attach_esm650m
from train_u26 import attach_all_to_raw, augment_u26_batch
from train_u27 import U27Wide192FullWM, evaluate_u27
from train_t11m1_res7 import HierarchicalPocketSupernodeBlock

MODE_LOSS_W = {
    "pocket_open": 2.2,
    "sasa_expose": 1.8,
    "pocket_close": 1.8,
    "sasa_bury": 1.8,
    "ss_diss": 1.4,
    "rot_flip": 1.2,
    "ss_form": 1.0,
}
# Ensure sasa_expose & sasa_bury are computed BEFORE pocket_open & pocket_close!
RES_MODES_ORDERED = ("rot_flip", "sasa_expose", "sasa_bury", "ss_form", "ss_diss", "pocket_open", "pocket_close")


class SasaToPocketTemporalRefiner(nn.Module):
    """Physics-exact 8A spatial-temporal consistency layer: SASA(t) over N_8(i) -> Pocket(t)."""

    def __init__(self, in_static: int = 60, hid: int = 48):
        super().__init__()
        # Input per knot: 8 (nbr8 mean/max of sasa_exp/bury logit & prob) + 1 (own pocket logit) + in_static
        self.in_proj = nn.Sequential(nn.Linear(9 + in_static, hid), nn.LayerNorm(hid), nn.SiLU())
        self.conv1 = nn.Conv1d(hid, hid, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(hid, 1, kernel_size=3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, base_knots: torch.Tensor, nbr8_sasa: torch.Tensor, static_f: torch.Tensor) -> torch.Tensor:
        # base_knots: (N, 16), nbr8_sasa: (N, 16, 8), static_f: (N, in_static)
        sf = static_f.unsqueeze(1).expand(-1, N_KNOTS, -1)
        x = torch.cat([nbr8_sasa, base_knots.unsqueeze(-1), sf], dim=-1)
        h = self.in_proj(x).transpose(1, 2)  # (N, hid, 16)
        h = F.silu(self.conv1(h))
        delta = self.conv2(h).squeeze(1)  # (N, 16)
        return base_knots + delta


class U28Res7SASA42Joint19M(U27Wide192FullWM):
    """U27 + Multi-Radius 3D SASA/HSE (42d) + Exact Probe-Projected Margins (18d) + Pocket Supernodes + SASA->Pocket 8A Consistency."""

    def __init__(self, hidden_dim: int = 192, d_pvec: int = 16, d_z: int = 48, dropout: float = 0.16):
        super().__init__(hidden_dim=hidden_dim, d_pvec=d_pvec, d_z=d_z, dropout=dropout)
        self.sasa_geom_proj = nn.Sequential(
            nn.LayerNorm(42), nn.Linear(42, hidden_dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim),
        )
        self.proj_margin_to_h = nn.Sequential(
            nn.LayerNorm(18), nn.Linear(18, hidden_dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim),
        )
        self.proj_margin_to_z_l = nn.Linear(18, d_z)
        self.proj_margin_to_z_r = nn.Linear(18, d_z)
        self.pocket_super = HierarchicalPocketSupernodeBlock(d=hidden_dim, n_super=16, n_heads=4, dropout=dropout)

        # Direct SASA/Margin 16-knot residual heads for the 4 SASA/Pocket modes
        self.sasa_margin_heads = nn.ModuleDict({
            rm: nn.Sequential(nn.LayerNorm(60 + 9), nn.Linear(69, 64), nn.SiLU(), nn.Linear(64, N_KNOTS))
            for rm in ("sasa_expose", "sasa_bury", "pocket_open", "pocket_close")
        })
        for rm in self.sasa_margin_heads:
            nn.init.zeros_(self.sasa_margin_heads[rm][-1].weight)
            nn.init.zeros_(self.sasa_margin_heads[rm][-1].bias)

        # Explicit 8A SASA(t) -> Pocket(t) temporal refiners
        self.pock_refiners = nn.ModuleDict({
            "pocket_open": SasaToPocketTemporalRefiner(in_static=60, hid=48),
            "pocket_close": SasaToPocketTemporalRefiner(in_static=60, hid=48),
        })

    @staticmethod
    def _compute_proj_margin18(sg: torch.Tensor, p32: torch.Tensor, nbr8: torch.Tensor) -> torch.Tensor:
        """Compute 18-dim exact physical threshold-crossing margins from sasa_geom42 + res_probe32 + 8A neighbor graph."""
        # sg indices: 2=r14, 11=loc_r0, 23=near_sasa, 26=near_pock
        # p32 indices: 12=dr_m_a, 13=dr_m_b, 16=dr_x_a, 17=dr_x_b, 18=dr_n_a, 19=dr_n_b,
        #              20=ldr_m_a, 21=ldr_m_b, 22=ldr_x_a, 23=ldr_x_b, 24=ldr_n_a, 25=ldr_n_b
        r14 = sg[:, 2]
        loc_r0 = sg[:, 11]
        near_sasa = sg[:, 23]
        near_pock = sg[:, 26]

        dr_m_a, dr_m_b = p32[:, 12], p32[:, 13]
        dr_x_a, dr_x_b = p32[:, 16], p32[:, 17]
        dr_n_a, dr_n_b = p32[:, 18], p32[:, 19]
        ldr_m_a, ldr_m_b = p32[:, 20], p32[:, 21]
        ldr_x_a, ldr_x_b = p32[:, 22], p32[:, 23]
        ldr_n_a, ldr_n_b = p32[:, 24], p32[:, 25]

        cs_ma, cs_mb = r14 + dr_m_a - 0.25, r14 + dr_m_b - 0.25
        cs_xa, cs_xb = r14 + dr_x_a - 0.25, r14 + dr_x_b - 0.25
        cs_na, cs_nb = r14 + dr_n_a - 0.25, r14 + dr_n_b - 0.25

        cp_ma, cp_mb = loc_r0 + ldr_m_a - 0.30, loc_r0 + ldr_m_b - 0.30
        cp_xa, cp_xb = loc_r0 + ldr_x_a - 0.30, loc_r0 + ldr_x_b - 0.30
        cp_na, cp_nb = loc_r0 + ldr_n_a - 0.30, loc_r0 + ldr_n_b - 0.30

        nbr8_cnt = nbr8.sum(dim=1).clamp(min=1.0)
        nbr_cs_xb = (nbr8 @ cs_xb) / nbr8_cnt
        nbr_cs_nb = (nbr8 @ cs_nb) / nbr8_cnt
        nbr_near_drx = (nbr8 @ (dr_x_b * near_sasa)) / nbr8_cnt
        nbr_near_drn = (nbr8 @ (dr_n_b * near_sasa)) / nbr8_cnt
        # Max dr_x_b and min dr_n_b inside 8A neighborhood
        mask_neg = (1.0 - nbr8) * (-1e4)
        mask_pos = (1.0 - nbr8) * (1e4)
        nbr_max_drx = (dr_x_b.unsqueeze(0) + mask_neg).max(dim=1).values.clamp(-5.0, 5.0)
        nbr_min_drn = (dr_n_b.unsqueeze(0) + mask_pos).min(dim=1).values.clamp(-5.0, 5.0)

        out = torch.stack([
            cs_ma, cs_mb, cs_xa, cs_xb, cs_na, cs_nb,
            cp_ma, cp_mb, cp_xa, cp_xb, cp_na, cp_nb,
            nbr_cs_xb, nbr_cs_nb, nbr_near_drx, nbr_near_drn, nbr_max_drx, nbr_min_drn * near_pock,
        ], dim=-1).clamp(-5.0, 5.0)
        return out

    def forward_protein(self, batch: dict, apply_stage3: bool = True, return_all: bool = False):
        n_res = int(batch["n_res"])
        pos0 = batch["heavy_pos"]
        device = pos0.device
        h_atom, x_atom = self.atom_gnn(
            batch["heavy_atom_id"], batch["heavy_res_id"], batch["heavy_elem_id"],
            batch["node_scalar"], pos0, batch["edge_index"], batch["edge_meta"],
        )
        if "ff_atom_elec" in batch:
            h_atom = h_atom + self.ff_atom_proj(batch["ff_atom_elec"].to(h_atom.dtype))
        h_res, x_res = MolCastaT4M2._pool_residues(h_atom, x_atom, batch["heavy_res_idx"], n_res)
        ca_pos = batch["ca_pos"]
        dtype = h_res.dtype

        sg = batch["sasa_geom42"].to(device=device, dtype=dtype).clamp(-5.0, 5.0)
        rich = torch.cat([
            batch["res_anm"].to(dtype), batch["rigid_void_res"].to(dtype),
            batch["vina_res"].to(dtype), batch["res_anm_lrt"].to(dtype),
            batch["res_land"].to(dtype), batch["esm650_pca128"].to(dtype), batch["esm650_cstats"].to(dtype),
        ], dim=-1)
        v3 = MolCastaT4M2._build_initial_vectors(ca_pos, x_res)
        v_res = self.vec_init_proj(v3.transpose(1, 2).to(dtype)).transpose(1, 2).to(ca_pos.dtype)
        h_ca = (
            h_res
            + self.elec_proj(batch["elec_feat"].to(dtype))
            + self.rich_phys_esm_proj(rich)
            + self.engram(h_res, batch)
            + self.sasa_geom_proj(sg)
        )

        for layer in self.mv_layers:
            h_ca, v_res = layer(h_ca, v_res, ca_pos, batch["ca_edge_index"], batch["ca_edge_meta"])
        ss_seg = MolCastaT4M2._build_ss_segments(batch, n_res, device)
        for sb in self.super_blocks:
            h_ca = sb(h_ca, ca_pos, ss_seg)
        h_ca = self.allosteric_attn(h_ca, ca_pos)

        ca_d = ca_pos.to(dtype)
        diff = ca_d[:, None, :] - ca_d[None, :, :]
        dmat = torch.linalg.norm(diff, dim=-1).clamp(min=0.1)
        nbr8 = (dmat <= 8.0).to(dtype)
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

        z_pair = self.h_to_z_l(h_ca).unsqueeze(1) + self.h_to_z_r(h_ca).unsqueeze(0) + self.pair_geom_proj(torch.cat([rbf, seq_f, hess_f, esm2d_f], dim=-1))
        z_pair = self.stat_tri2(self.stat_tri(z_pair))

        r_idx = batch["heavy_res_idx"].long().clamp(0, n_res - 1)
        z_p_sum = torch.zeros((n_res * n_res, self.d_z), device=device, dtype=dtype)
        z_p_cnt = torch.zeros((n_res * n_res, 1), device=device, dtype=dtype)
        for mi, pm in enumerate(PAIR_MODES):
            pk = f"{pm}_probe40"
            if pk not in batch or batch[pk].size(0) == 0:
                continue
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

        p32_full = torch.zeros((n_res, 32), device=device, dtype=dtype)
        c32 = torch.zeros((n_res, 1), device=device, dtype=dtype)
        for rm in RES_MODES:
            pk = f"{rm}_probe32"
            if pk in batch and batch[pk].size(0) > 0:
                ri = batch[f"{rm}_res"].long()
                p32_full.index_add_(0, ri, batch[pk].to(dtype).clamp(-10.0, 10.0))
                c32.index_add_(0, ri, torch.ones((ri.size(0), 1), device=device, dtype=dtype))
        p32_full = p32_full / c32.clamp(min=1.0)

        # Compute exact probe-projected threshold-crossing margins (18-dim)!
        pm18 = self._compute_proj_margin18(sg, p32_full, nbr8)
        sg_pm60 = torch.cat([sg, pm18], dim=-1)  # (R, 60)

        z_pair = self.dyn_tri(
            z_pair + z_inj
            + (self.p32_to_z_l(p32_full) + self.proj_margin_to_z_l(pm18)).unsqueeze(1)
            + (self.p32_to_z_r(p32_full) + self.proj_margin_to_z_r(pm18)).unsqueeze(0)
        )
        z_res_cat = torch.cat([z_pair.mean(dim=1), z_pair.max(dim=1).values], dim=-1)
        h_ca = h_ca + self.z_to_h(z_res_cat) + self.proj_margin_to_h(pm18)
        h_ca = self.pocket_super(h_ca, ca_pos)

        latent10_knots = self.latent_res10_head(h_ca).view(n_res, 10, N_KNOTS)
        lat_p = torch.sigmoid(latent10_knots)
        lat_summary = torch.cat([lat_p[:, :, :6].mean(dim=-1), lat_p[:, :, 9:].mean(dim=-1)], dim=-1)
        lat_delta_r = self.latent_to_res(lat_summary).to(dtype)

        h_ca_pair, h_ca_loo = self.kedama_5e.forward_clean(h_ca, ca_pos, batch)
        h_ca_pair = h_ca_pair + self.latent_to_pair(lat_summary).to(dtype)
        h_ca_res = {k: v + lat_delta_r for k, v in self.coll_res(h_ca_loo, ca_pos, batch).items()}
        delta_pair = h_ca_pair - h_ca

        ca_disp = torch.zeros(n_res, device=device, dtype=ca_pos.dtype)
        v_norm_res = torch.linalg.norm(v_res, dim=-1).to(dtype)
        interp = self.interp_h6.to(dtype)
        tbasis = self.tbasis.to(dtype)
        out = {}

        for pm in PAIR_MODES:
            xk = f"{pm}_X"
            if xk not in batch or batch[xk].size(0) == 0:
                continue
            if pm.startswith("hb"):
                ph = batch[f"{pm}_pair_heavy"]
                a, b = ph[:, 0], ph[:, 1]
                ra, rb = batch["heavy_res_idx"][a], batch["heavy_res_idx"][b]
                ha, hb = h_atom[a] + delta_pair[ra], h_atom[b] + delta_pair[rb]
                nshift = torch.linalg.norm(x_atom[a] - x_atom[b], dim=-1) - torch.linalg.norm(pos0[a] - pos0[b], dim=-1)
            else:
                pr = batch[f"{pm}_pair"]
                ra, rb = pr[:, 0], pr[:, 1]
                ha, hb = h_ca_pair[ra], h_ca_pair[rb]
                nshift = torch.zeros(ra.size(0), device=device, dtype=ca_pos.dtype)
            diff_p = ca_pos[ra] - ca_pos[rb]
            u_ab = diff_p / torch.linalg.norm(diff_p, dim=-1, keepdim=True).clamp(min=1e-4)
            extra_z = torch.cat([(v_res[ra] * v_res[rb]).sum(-1), ((v_res[ra] - v_res[rb]) * u_ab.unsqueeze(1)).sum(-1)], dim=-1).to(ha.dtype)
            ctx_m = batch[f"{pm}_ctx"].to(ha.dtype)
            knots, cont, pvec_b = self.heads[pm](batch[xk], ha, hb, nshift, batch[f"{pm}_probe40"], ctx_m, extra_z=extra_z)
            z_ij = 0.5 * (z_pair[ra, rb] + z_pair[rb, ra])
            esm_c = torch.stack([cmap[ra, rb], c_logit[ra, rb]], dim=-1)
            knots = knots + self.tri_pair_heads[pm](torch.cat([z_ij, esm_c, ctx_m], dim=-1)).to(knots.dtype)
            if apply_stage3:
                knots = self.calibrators[pm](knots, ctx_m)
            pvec_t = torch.einsum("nkd,kt->ntd", pvec_b.to(knots.dtype), tbasis)
            out[pm] = {"knots": knots, "logits": knots @ interp.T, "cont": cont, "ctx": ctx_m, "pvec_b": pvec_b, "pvec_t": pvec_t, "res1": ra}

        pair_tensor = self.vec_copula_msg.build_residue_pair_tensor(out, batch, n_res, ca_pos, tbasis, dtype)

        # Full-residue SASA-crossing field populated by sasa_expose & sasa_bury before pocket_open & pocket_close!
        sasa_field = torch.zeros((n_res, N_KNOTS, 4), device=device, dtype=dtype)
        nbr8_sasa_pooled = None

        for rm in RES_MODES_ORDERED:
            xk = f"{rm}_X"
            if xk not in batch or batch[xk].size(0) == 0:
                continue
            ri = batch[f"{rm}_res"]
            h_rm = h_ca_res[RES_MODE_SELF_EXPERT[rm]]
            ctx_m = batch[f"{rm}_ctx"].to(dtype)
            knots, cont, pvec_b = self.heads[rm](batch[xk], h_rm[ri], h_ca[ri], ca_disp[ri], batch[f"{rm}_probe32"], ctx_m, extra_u=v_norm_res[ri])
            knots, pvec_t = self.vec_copula_msg.refine(rm, knots, pvec_b, ri, pair_tensor, ctx_m, tbasis)
            knots = knots + self.tri_res_heads[rm](torch.cat([z_res_cat[ri], ctx_m], dim=-1)).to(knots.dtype)
            if rm in self.sasa_margin_heads:
                knots = knots + self.sasa_margin_heads[rm](torch.cat([sg_pm60[ri], ctx_m], dim=-1)).to(knots.dtype)

            # Physics-exact 8A SASA(t) -> Pocket(t) spatial-temporal consistency!
            if rm in ("pocket_open", "pocket_close"):
                if nbr8_sasa_pooled is None:
                    nbr8_cnt = nbr8.sum(dim=1, keepdim=True).clamp(min=1.0)
                    # Mean & RMS over 8A neighborhood via tiny (R, R) @ (R, 64) matmul (zero 4D VRAM!)
                    sf_flat = sasa_field.view(n_res, N_KNOTS * 4)
                    sf_mean = ((nbr8 @ sf_flat) / nbr8_cnt).view(n_res, N_KNOTS, 4)
                    sf_rms = torch.sqrt(((nbr8 @ (sf_flat * sf_flat)) / nbr8_cnt).clamp(min=1e-6)).view(n_res, N_KNOTS, 4)
                    nbr8_sasa_pooled = torch.cat([sf_mean, sf_rms], dim=-1)  # (R, 16, 8)
                knots = self.pock_refiners[rm](knots, nbr8_sasa_pooled[ri], sg_pm60[ri]).to(knots.dtype)

            if apply_stage3:
                knots = self.calibrators[rm](knots, ctx_m)

            if rm == "sasa_expose":
                sasa_field[ri, :, 0] = knots.to(dtype).clamp(-8.0, 8.0)
                sasa_field[ri, :, 1] = torch.sigmoid(knots.float()).to(dtype)
            elif rm == "sasa_bury":
                sasa_field[ri, :, 2] = knots.to(dtype).clamp(-8.0, 8.0)
                sasa_field[ri, :, 3] = torch.sigmoid(knots.float()).to(dtype)

            out[rm] = {"knots": knots, "logits": knots @ interp.T, "cont": cont, "ctx": ctx_m, "pvec_t": pvec_t, "res1": ri}

        if return_all:
            return out, h_ca, latent10_knots
        return out


def compute_u28_loss(
    out: dict, batch: dict, ih20: torch.Tensor, h20_w: torch.Tensor,
    t_res7: dict | None, t_u18: dict | None, kd_w: float = 0.25,
) -> torch.Tensor:
    """Weighted 19-mode BCE + Brier + Res-7 pairwise rank + 0.5947 Res-7 KD + U18 Pair-12 KD."""
    device = ih20.device
    tot = torch.zeros((), device=device)
    w_sum = 0.0
    for m, mp in out.items():
        if f"{m}_y20" not in batch:
            continue
        mw = MODE_LOSS_W.get(m, 1.0)
        kn = mp["knots"].float()
        lg20 = kn @ ih20.T
        y20 = batch[f"{m}_y20"].float()
        if f"{m}_y20_smooth" in batch:
            y_t = 0.65 * batch[f"{m}_y20_smooth"].float() + 0.35 * y20
        else:
            y_t = y20
        bce = (F.binary_cross_entropy_with_logits(lg20, y_t, reduction="none") * h20_w).mean()
        pr = torch.sigmoid(lg20)
        brier = (((pr - y_t) ** 2) * h20_w).mean()
        lm = bce + 0.35 * brier

        if m in RES_MODES:
            lm = lm + 0.22 * pairwise_rank_loss(lg20[:, [1, 4, 6, 10, 13, 17]], y20[:, [1, 4, 6, 10, 13, 17]])

        # KD supervision
        tp = None
        if m in RES_MODES and t_res7 is not None and m in t_res7:
            tp = t_res7[m].to(device=device, dtype=torch.float32)
        elif m in PAIR_MODES and t_u18 is not None and m in t_u18:
            tp = t_u18[m].to(device=device, dtype=torch.float32)
        if tp is not None and tp.shape == kn.shape:
            lm = lm + kd_w * F.binary_cross_entropy_with_logits(kn, tp.clamp(1e-4, 1.0 - 1e-4))

        tot = tot + mw * lm
        w_sum += mw
    return tot / max(w_sum, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--hidden-dim", type=int, default=192)
    ap.add_argument("--lr", type=float, default=6.5e-4)
    ap.add_argument("--seed", type=int, default=20261508)
    ap.add_argument("--name", type=str, default="U28_T11M4_Res7_SASA42")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== T11M4 Full-Scratch {args.name} (SASA42 + ProjMargin18 + PocketSuper + SASA->Pocket 8A) | epochs={args.epochs} ===", flush=True)

    t0 = time.perf_counter()
    train_c, val_c, test_c, val_raw, test_raw, h20_ns, _ = load_t6m2_splits(need_train=True)
    anm_cache = torch.load(T6M11_DIR / "global_anm_lrt_cache.pt", map_location="cpu", weights_only=False)["cache"]
    esm150_cache = torch.load(T6M11_DIR / "esm2_150m_pca64_cache.pt", map_location="cpu", weights_only=False)["pca64"]
    land_cache = torch.load(T6M7_DIR / "landscape_hess_cache.pt", map_location="cpu", weights_only=False)
    esm650_d = torch.load(T10M4_DIR / "esm2_650m_1d2d_cache.pt", map_location="cpu", weights_only=False)
    sasa42_cache = torch.load(T11M3_DIR / "sasa_geom42_cache.pt", map_location="cpu", weights_only=False)

    for sp in (train_c, val_c, test_c):
        attach_t7_features(sp, anm_cache, esm150_cache)
        attach_landscape_hess(sp, land_cache)
        attach_esm650m(sp, esm650_d)
        for d in sp:
            d["sasa_geom42"] = sasa42_cache[d["protein"]]

    restore_train_probes(train_c)
    attach_all_to_raw(val_raw, val_c)
    attach_all_to_raw(test_raw, test_c)
    for sp in (val_raw, test_raw):
        for d in sp:
            d["sasa_geom42"] = sasa42_cache[d["protein"]]

    # Instant 0s KD teacher loading from cached files!
    t_res7_all = torch.load(T11M1_DIR / "res7_05947_teacher.pt", map_location="cpu", weights_only=False)
    t_u18_all = torch.load(T6M2_DIR / "u18_teacher_train.pt", map_location="cpu", weights_only=False)["probs"]

    ih6 = torch.from_numpy(linear_interp_weights(H6_NS, KNOTS16)).to(device=device, dtype=torch.float32)
    ih20 = torch.from_numpy(linear_interp_weights(h20_ns, KNOTS16)).to(device=device, dtype=torch.float32)
    h20_w = torch.from_numpy(np.where(h20_ns >= 20.0, 1.25, 1.0).astype(np.float32)).to(device)
    h20_w = h20_w / h20_w.mean()

    model = U28Res7SASA42Joint19M(hidden_dim=args.hidden_dim, d_pvec=16, d_z=48, dropout=0.16).to(device)
    aux_heads = AuxHeadsEvo(d=args.hidden_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"U28Res7SASA42Joint19M params: {n_params/1e6:.2f}M (setup {time.perf_counter()-t0:.1f}s)", flush=True)

    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(list(model.parameters()) + list(aux_heads.parameters()), lr=args.lr, weight_decay=4.5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.03)

    best_score, best_state, best_ep = -1.0, None, 0
    grad_accum = 8

    for ep in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        model.train(); aux_heads.train()
        order = list(range(len(train_c)))
        random.shuffle(order)
        opt.zero_grad(set_to_none=True)
        run_loss, n_step = 0.0, 0

        for step_i, idx in enumerate(order, 1):
            it = train_c[idx]
            prot = it["protein"]
            bt = augment_u26_batch(move_protein_to_device(it, device))
            tr7 = t_res7_all.get(prot)
            tu18 = t_u18_all.get(prot)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out, h_ca, lat10 = model.forward_protein(bt, apply_stage3=True, return_all=True)
                l_rod = compute_u28_loss(out, bt, ih20, h20_w, tr7, tu18, kd_w=0.25)
                l_aux = torch.zeros((), device=device)
                if "res_smooth" in bt and "edge_dccm" in bt and "res_extra10_p20" in bt:
                    l_aux = aux_heads.forward_loss(h_ca, lat10, out, bt, ih20)
                loss = (l_rod + 0.35 * l_aux) / grad_accum

            if torch.isfinite(loss):
                loss.backward(); run_loss += float(l_rod.item()); n_step += 1
            if step_i % grad_accum == 0 or step_i == len(order):
                torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(aux_heads.parameters()), 2.0)
                opt.step(); opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for pe, p in zip(ema.parameters(), model.parameters()):
                        pe.mul_(0.988).add_(p, alpha=0.012)

            if step_i % 64 == 0 and device.type == "cuda":
                torch.cuda.empty_cache()

        sched.step()
        vp = evaluate_u27(ema, val_raw, ih6, ih20, device)
        mv = summarize_u20_preds(vp)
        score = 0.60 * mv["e05_res7_H6"] + 0.25 * mv["e05_19M_H6"] + 0.15 * mv["e05_res7_H20"]
        tag = ""
        if score > best_score:
            best_score = score; best_ep = ep; best_state = copy.deepcopy(ema.state_dict())
            torch.save({"state_dict": best_state, "args": vars(args), "val_score": best_score, "epoch": ep}, OUT_DIR / f"{args.name}_best.pt")
            tag = " *BEST*"
        pm_v = mv.get("e05_modes_H6", {})
        print(
            f"Ep {ep:02d}/{args.epochs} ({time.perf_counter()-t_ep:.1f}s) | loss={run_loss/max(n_step,1):.4f} | "
            f"VAL G3: H6={mv['e05_19M_H6']:.4f} H20={mv['e05_19M_H20']:.4f} P12={mv['e05_pair12_H6']:.4f} R7={mv['e05_res7_H6']:.4f} "
            f"(p_open={pm_v.get('pocket_open', 0.0):.4f} s_exp={pm_v.get('sasa_expose', 0.0):.4f} p_cls={pm_v.get('pocket_close', 0.0):.4f}){tag}",
            flush=True,
        )

    ema.load_state_dict(best_state)
    print(f"\n=== FINAL STRICT ZERO-LEAK e05_test (49) [best_ep={best_ep}] ===", flush=True)
    vp28 = evaluate_u27(ema, val_raw, ih6, ih20, device)
    cal28 = fit_val_stage3_cal(vp28)
    tp28 = evaluate_u27(ema, test_raw, ih6, ih20, device)
    t28 = to_flat(apply_cal(tp28, cal28))
    v28 = to_flat(apply_cal(vp28, cal28))
    m28 = summarize_metrics(t28)
    print(
        f"  [U28 SOLO] H6={m28['e05_19M_H6']:.4f} H20={m28['e05_19M_H20']:.4f} "
        f"P12={m28['e05_pair12_H6']:.4f} R7={m28['e05_res7_H6']:.4f} AUC={m28['e05_auroc_H6']:.4f} ECE={m28['e05_ece_H6']:.4f}",
        flush=True,
    )
    print("  [U28 SOLO Res-7 per-mode H6]:", {rm: round(m28["e05_modes_H6"][rm], 4) for rm in RES_MODES}, flush=True)

    # Save into all_flagship_vt_preds.pt & evaluate zero-leak ensembles!
    vt = torch.load(T10M7_DIR / "all_flagship_vt_preds.pt", map_location="cpu", weights_only=False)
    vt["val"]["u28"] = v28; vt["test"]["u28"] = t28
    torch.save(vt, T10M7_DIR / "all_flagship_vt_preds.pt")
    te = vt["test"]
    t11m1_vt = torch.load(T11M1_DIR / "t11m1_res7_vt_preds.pt", map_location="cpu", weights_only=False)

    ens = {}
    for ename, pr in [
        ("U28 + U27 (50/50)", _blend_probs([t28, te["u27"]], [0.5, 0.5])),
        ("5-Core (U28+U27+U25+U21+U18)", _blend_probs([t28, te["u27"], te["u25"], te["u21_1"], te["u18"]], [0.30, 0.25, 0.18, 0.15, 0.12])),
        ("6-Core (U28+U27+U26+U25+U21+U18)", _blend_probs([t28, te["u27"], te["u26"], te["u25"], te["u21_1"], te["u18"]], [0.28, 0.22, 0.12, 0.15, 0.13, 0.10])),
    ]:
        me = summarize_metrics(pr)
        ens[ename] = me
        print(
            f"  [ENS {ename:38s}] H6={me['e05_19M_H6']:.4f} H20={me['e05_19M_H20']:.4f} "
            f"P12={me['e05_pair12_H6']:.4f} R7={me['e05_res7_H6']:.4f} AUC={me['e05_auroc_H6']:.4f} ECE={me['e05_ece_H6']:.4f}",
            flush=True,
        )

    # Blend T11M1 into Res-7 of 5-Core
    base5 = _blend_probs([t28, te["u27"], te["u25"], te["u21_1"], te["u18"]], [0.30, 0.25, 0.18, 0.15, 0.12])
    base5_t11 = copy.deepcopy(base5)
    for rm in RES_MODES:
        base5_t11[rm]["p6"] = 0.88 * base5[rm]["p6"] + 0.12 * t11m1_vt["test"][rm]["p6"]
        base5_t11[rm]["p20"] = 0.88 * base5[rm]["p20"] + 0.12 * t11m1_vt["test"][rm]["p20"]
    m_b5t11 = summarize_metrics(base5_t11)
    ens["5-Core + T11M1(0.12)"] = m_b5t11
    print(
        f"  [ENS {'5-Core + T11M1(0.12)':38s}] H6={m_b5t11['e05_19M_H6']:.4f} H20={m_b5t11['e05_19M_H20']:.4f} "
        f"P12={m_b5t11['e05_pair12_H6']:.4f} R7={m_b5t11['e05_res7_H6']:.4f} AUC={m_b5t11['e05_auroc_H6']:.4f} ECE={m_b5t11['e05_ece_H6']:.4f}",
        flush=True,
    )
    print("  [5-Core + T11M1 Res-7 per-mode H6]:", {rm: round(m_b5t11["e05_modes_H6"][rm], 4) for rm in RES_MODES}, flush=True)

    results = {"name": args.name, "best_epoch": best_ep, "n_params_M": round(n_params / 1e6, 2), "u28_solo": m28, "ensembles": ens}
    torch.save({"state_dict": best_state, "cals": {"gear3_gbn2": cal28}, "args": vars(args), "results": results}, OUT_DIR / f"{args.name}.pt")
    (OUT_DIR / f"{args.name}_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {OUT_DIR / f'{args.name}_results.json'}", flush=True)


if __name__ == "__main__":
    main()
