"""T10M6: Full-Scratch U26Evo650MKedama5E — Complete Full-Scratch Upgrade of U18_Flagship!

Why Full-Scratch (instead of U24 warm-start which overfit at Ep 1)?
  - U18 (0.5802) is our #1 most orthogonal architecture family (n_vec=8 MultiVector + Supernode +
    CleanBidirectionalKedama5E + MultiScaleCollectiveResBranch + FlexPVecPair/Res + FlexVectorPairToResCopula + ctx),
    yet U18 had ZERO ESM-2, ZERO 2D Co-Evolution, ZERO ANM/LRT, ZERO Landscape Hessian, ZERO Rigid-Void/Vina,
    ZERO Engram, and ZERO 2D Dynamic Triangle!
  - Training U26 FULL-SCRATCH from random init with ALL of these + ESM-2 650M (1D PCA-128 + 2D Co-Evolution
    Contact Map) + strong probe/ctx regularization + 0.5909 Super-Teacher KD eliminates Ep-1 overfitting and
    unlocks a massive leap both solo and in the U26 + U25 + U21 + U18 super-ensemble toward >= 0.5940!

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
T9M2_DIR = ROOT / "experiments" / "T9M2_U22_NextGenCore"
T9M3_DIR = ROOT / "experiments" / "T9M3_Package3_Distill_Adaptive"
T10M1_DIR = ROOT / "experiments" / "T10M1_U23_DynTriFlagship"
T10M2_DIR = ROOT / "experiments" / "T10M2_SuperEnsemble"
T10M3_DIR = ROOT / "experiments" / "T10M3_U24_EvoTriKedama"
T10M4_DIR = ROOT / "experiments" / "T10M4_ESM650M_U25"
T10M5_DIR = ROOT / "experiments" / "T10M5_GBDT_Hybrid"
OUT_DIR = ROOT / "experiments" / "T10M6_U26_FullScratch_Evo650M"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for _p in (T5M4_DIR, T6M1_DIR, T6M2_DIR, T7M1_DIR, T7M2_DIR, T8M1_DIR, T9M1_DIR, T9M2_DIR, T9M3_DIR, T10M1_DIR, T10M2_DIR, T10M3_DIR, T10M4_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from train_t6m2_pattern import (
    ALL_19_MODES, H6_NS, KNOTS16, PAIR_MODES, RES_MODES,
    linear_interp_weights, load_t6m2_splits, move_protein_to_device, summarize_metrics,
)
from run_t6_evolution import MolCastaT6Evo, MolCastaT4M2, N_KNOTS, RES_MODE_SELF_EXPERT
from train_u20 import apply_cal, attach_t7_features, fit_val_stage3_cal, summarize_u20_preds
from train_u20_v2 import GEAR_META_V2, extract_probe_dict
from eval_u20_plus_c3 import to_flat
from model_u21 import FastTriangleBlock, U21TriangleUnifiedCore
from train_u21 import attach_landscape_hess, compute_rod_brier_loss
from train_package1_frontend import SpatialPhysicalEngram
from eval_t9m2_ensemble import evaluate_std_core
from model_u23 import U23FlagshipCore
from train_u23 import evaluate_u23
from eval_t10m2_super import _blend_probs, eval_u18_flagship
from train_u24 import restore_train_probes
from model_u25 import U25CtxEvo650MCore
from train_u25 import _blend_p12_gbdt, attach_esm650m, evaluate_u25, extract_ctx_dict


class U26Evo650MKedama5E(MolCastaT6Evo):
    """Full-Scratch MolCastaT6Evo + ESM-2 650M (1D PCA-128 + 2D Co-Evolution) + Physics + Engram + Dynamic 2D Triangle!"""

    def __init__(self, hidden_dim: int = 160, d_pvec: int = 16, d_z: int = 48, dropout: float = 0.16):
        super().__init__(hidden_dim=hidden_dim, d_pvec=d_pvec, dropout=dropout, bidir_latent=True, multiscale_allosteric=True)
        self.d_z = d_z

        # Rich Static Physics + ESM-2 650M (res_anm 7 + rv 34 + vina 11 + anm_lrt 24 + res_land 32 + esm650 128 + cstats 6 = 242)
        self.rich_phys_esm_proj = nn.Sequential(
            nn.Linear(242, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim),
        )
        self.engram = SpatialPhysicalEngram(d_ctx=hidden_dim, table_size=2048, d_mem=24, n_heads=2)

        # 2D Static + Dynamic-Probe Pairwise Triangle (25d pair geom: 16 RBF + 2 seq + 3 Hessian + 4 ESM-650M 2D!)
        self.h_to_z_l = nn.Linear(hidden_dim, d_z)
        self.h_to_z_r = nn.Linear(hidden_dim, d_z)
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

        self.z_to_h = nn.Sequential(nn.Linear(d_z * 2, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        nn.init.zeros_(self.z_to_h[-1].weight); nn.init.zeros_(self.z_to_h[-1].bias)

        # Direct 2D Triangle + 2D Co-Evolution -> 16-knot ctx-conditioned residual heads
        self.tri_pair_heads = nn.ModuleDict()
        for pm in PAIR_MODES:
            h = nn.Sequential(nn.Linear(d_z + 2 + 9, 64), nn.SiLU(), nn.Dropout(dropout), nn.Linear(64, N_KNOTS))
            nn.init.zeros_(h[-1].weight); nn.init.zeros_(h[-1].bias)
            self.tri_pair_heads[pm] = h
        self.tri_res_heads = nn.ModuleDict()
        for rm in RES_MODES:
            h = nn.Sequential(nn.Linear(d_z * 2 + 9, 64), nn.SiLU(), nn.Dropout(dropout), nn.Linear(64, N_KNOTS))
            nn.init.zeros_(h[-1].weight); nn.init.zeros_(h[-1].bias)
            self.tri_res_heads[rm] = h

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

        rich = torch.cat([
            batch["res_anm"].to(dtype), batch["rigid_void_res"].to(dtype),
            batch["vina_res"].to(dtype), batch["res_anm_lrt"].to(dtype),
            batch["res_land"].to(dtype), batch["esm650_pca128"].to(dtype), batch["esm650_cstats"].to(dtype),
        ], dim=-1)
        v3 = MolCastaT4M2._build_initial_vectors(ca_pos, x_res)
        v_res = self.vec_init_proj(v3.transpose(1, 2).to(dtype)).transpose(1, 2).to(ca_pos.dtype)
        h_ca = h_res + self.elec_proj(batch["elec_feat"].to(dtype)) + self.rich_phys_esm_proj(rich) + self.engram(h_res, batch)

        for layer in self.mv_layers:
            h_ca, v_res = layer(h_ca, v_res, ca_pos, batch["ca_edge_index"], batch["ca_edge_meta"])
        ss_seg = MolCastaT4M2._build_ss_segments(batch, n_res, device)
        for sb in self.super_blocks:
            h_ca = sb(h_ca, ca_pos, ss_seg)
        h_ca = self.allosteric_attn(h_ca, ca_pos)

        # 2D Static + Dynamic-Probe Triangle with ESM-2 650M 2D Co-Evolution!
        ca_d = ca_pos.to(dtype)
        diff = ca_d[:, None, :] - ca_d[None, :, :]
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

        z_pair = self.h_to_z_l(h_ca).unsqueeze(1) + self.h_to_z_r(h_ca).unsqueeze(0) + self.pair_geom_proj(torch.cat([rbf, seq_f, hess_f, esm2d_f], dim=-1))
        z_pair = self.stat_tri(z_pair)

        r_idx = batch["heavy_res_idx"].long().clamp(0, n_res - 1)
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

        p32_full = torch.zeros((n_res, 32), device=device, dtype=dtype)
        c32 = torch.zeros((n_res, 1), device=device, dtype=dtype)
        for rm in RES_MODES:
            pk = f"{rm}_probe32"
            if pk in batch and batch[pk].size(0) > 0:
                ri = batch[f"{rm}_res"].long()
                p32_full.index_add_(0, ri, batch[pk].to(dtype).clamp(-10.0, 10.0))
                c32.index_add_(0, ri, torch.ones((ri.size(0), 1), device=device, dtype=dtype))
        p32_full = p32_full / c32.clamp(min=1.0)
        z_pair = self.dyn_tri(z_pair + z_inj + self.p32_to_z_l(p32_full).unsqueeze(1) + self.p32_to_z_r(p32_full).unsqueeze(0))
        z_res_cat = torch.cat([z_pair.mean(dim=1), z_pair.max(dim=1).values], dim=-1)
        h_ca = h_ca + self.z_to_h(z_res_cat)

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
            if xk not in batch or batch[xk].size(0) == 0: continue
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
        for rm in RES_MODES:
            xk = f"{rm}_X"
            if xk not in batch or batch[xk].size(0) == 0: continue
            ri = batch[f"{rm}_res"]
            h_rm = h_ca_res[RES_MODE_SELF_EXPERT[rm]]
            ctx_m = batch[f"{rm}_ctx"].to(dtype)
            knots, cont, pvec_b = self.heads[rm](batch[xk], h_rm[ri], h_ca[ri], ca_disp[ri], batch[f"{rm}_probe32"], ctx_m, extra_u=v_norm_res[ri])
            knots, pvec_t = self.vec_copula_msg.refine(rm, knots, pvec_b, ri, pair_tensor, ctx_m, tbasis)
            knots = knots + self.tri_res_heads[rm](torch.cat([z_res_cat[ri], ctx_m], dim=-1)).to(knots.dtype)
            if apply_stage3:
                knots = self.calibrators[rm](knots, ctx_m)
            out[rm] = {"knots": knots, "logits": knots @ interp.T, "cont": cont, "ctx": ctx_m, "pvec_t": pvec_t, "res1": ri}

        return out


def attach_all_to_raw(raw_items: list[dict], clean_items: list[dict]) -> None:
    cmap = {d["protein"]: d for d in clean_items}
    keys = (
        "res_anm", "rigid_void_res", "vina_res", "res_anm_lrt", "esm150_pca64",
        "esm650_pca128", "esm650_contact", "esm650_cstats",
        "res_land", "res_hess3x3", "res_soft_vecs", "elec_feat", "ff_atom_elec",
    )
    for d in raw_items:
        src = cmap[d["protein"]]
        for k in keys:
            if k in src:
                d[k] = src[k]


def augment_u26_batch(bt: dict) -> dict:
    """Strong anti-overfit probe + ctx regularization (simulates multi-gear dropout!)."""
    out = dict(bt)
    zero_all_probes = random.random() < 0.15  # 15% pure Zero-MD dropout prevents memorizing 1,060 MD probes!
    for m in PAIR_MODES:
        pk, ck = f"{m}_probe40", f"{m}_ctx"
        if pk in out and torch.is_tensor(out[pk]):
            v = out[pk].float()
            out[pk] = torch.zeros_like(v) if (zero_all_probes or random.random() < 0.08) else (v + torch.randn_like(v) * 0.06)
        if ck in out and torch.is_tensor(out[ck]):
            v = out[ck].float()
            out[ck] = torch.zeros_like(v) if zero_all_probes else (v + torch.randn_like(v) * 0.04)
    for m in RES_MODES:
        pk, ck = f"{m}_probe32", f"{m}_ctx"
        if pk in out and torch.is_tensor(out[pk]):
            v = out[pk].float()
            out[pk] = torch.zeros_like(v) if (zero_all_probes or random.random() < 0.08) else (v + torch.randn_like(v) * 0.06)
        if ck in out and torch.is_tensor(out[ck]):
            v = out[ck].float()
            out[ck] = torch.zeros_like(v) if zero_all_probes else (v + torch.randn_like(v) * 0.04)
    return out


@torch.no_grad()
def evaluate_u26(model: U26Evo650MKedama5E, items: list[dict], ih6: torch.Tensor, ih20: torch.Tensor, device: torch.device) -> dict:
    model.eval()
    preds = {m: {"logits6": [], "logits20": [], "y6": [], "y20": [], "prot": []} for m in ALL_19_MODES}
    for it in items:
        p = it["protein"]
        bt = move_protein_to_device(it, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model.forward_protein(bt, apply_stage3=True)
        for m, mp in out.items():
            kn = mp["knots"].float()
            preds[m]["logits6"].append((kn @ ih6.T).cpu().numpy())
            preds[m]["logits20"].append((kn @ ih20.T).cpu().numpy())
            y6 = bt[f"{m}_y"].cpu().numpy() if f"{m}_y" in bt else bt[f"{m}_y20"][:, [1, 4, 6, 10, 13, 17]].cpu().numpy()
            preds[m]["y6"].append(y6); preds[m]["y20"].append(bt[f"{m}_y20"].cpu().numpy())
            preds[m]["prot"].extend([p] * len(y6))
    return preds


@torch.no_grad()
def build_05909_teacher(train_c: list[dict], g3_tr_p: dict, g3_tr_c: dict, sb_cache: dict, device: torch.device) -> dict:
    """Build 0.5909 3-Arch Super-Teacher (1/3 U25 + 1/3 U21_S1 + 1/3 U18) on train (1,060)."""
    print("Building 0.5909 Super-Teacher (U25 + U21_S1 + U18) on train (1,060)...", flush=True)
    t0 = time.perf_counter()
    u18_t = torch.load(T6M2_DIR / "u18_teacher_train.pt", map_location="cpu", weights_only=False)["probs"]

    u21 = U21TriangleUnifiedCore(d=160, d_z=48, dropout=0.0).to(device).eval()
    u21.load_state_dict(torch.load(T8M1_DIR / "U21_T8M1_TriangleCore.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)
    u25 = U25CtxEvo650MCore(d=160, d_z=48, dropout=0.0).to(device).eval()
    u25.load_state_dict(torch.load(T10M4_DIR / "U25_T10M4_CtxEvo650M.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)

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
        t18 = u18_t.get(p, {})
        dp = {}
        for m in o25:
            p21 = torch.sigmoid(o21[m]["knots"].float()).cpu()
            p25 = torch.sigmoid(o25[m]["knots"].float()).cpu()
            if m in t18 and t18[m].shape == p25.shape:
                pmix = (t18[m].float() + p21 + p25) / 3.0
            else:
                pmix = 0.5 * (p21 + p25)
            dp[m] = pmix.to(torch.float16)
        teacher[p] = dp
    del u21, u25, u18_t
    torch.cuda.empty_cache()
    print(f"Built 0.5909 Super-Teacher in {time.perf_counter()-t0:.1f}s!", flush=True)
    return teacher


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=7.5e-4)
    ap.add_argument("--seed", type=int, default=20261406)
    ap.add_argument("--name", type=str, default="U26_T10M6_FullScratch_Evo650M")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== T10M6 Full-Scratch {args.name} | device={device} | epochs={args.epochs} ===", flush=True)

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
    super_teacher = build_05909_teacher(train_c, g3_tr_p, g3_tr_c, sb_cache, device)

    restore_train_probes(train_c)
    attach_all_to_raw(val_raw, val_c)
    attach_all_to_raw(test_raw, test_c)

    ih6 = torch.from_numpy(linear_interp_weights(H6_NS, KNOTS16)).to(device=device, dtype=torch.float32)
    ih20 = torch.from_numpy(linear_interp_weights(h20_ns, KNOTS16)).to(device=device, dtype=torch.float32)
    h20_w = torch.from_numpy(np.where(h20_ns >= 20.0, 1.25, 1.0).astype(np.float32)).to(device)
    h20_w = h20_w / h20_w.mean()

    model = U26Evo650MKedama5E(hidden_dim=160, d_pvec=16, d_z=48, dropout=0.16).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"U26Evo650MKedama5E params: {n_params/1e6:.2f}M (setup {time.perf_counter()-t0:.1f}s)", flush=True)

    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=4e-4)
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

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model.forward_protein(bt, apply_stage3=True)
                l_rod = compute_rod_brier_loss(out, bt, ih20, h20_w, t_prot, kd_w=0.22)
                loss = l_rod / grad_accum

            if torch.isfinite(loss):
                loss.backward(); run_loss += float(l_rod.item()); n_step += 1
            if step_i % grad_accum == 0 or step_i == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step(); opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for pe, p in zip(ema.parameters(), model.parameters()):
                        pe.mul_(0.988).add_(p, alpha=0.012)

        sched.step()
        vp = evaluate_u26(ema, val_raw, ih6, ih20, device)
        mv = summarize_u20_preds(vp)
        score = 0.70 * mv["e05_19M_H6"] + 0.30 * mv["e05_19M_H20"]
        tag = ""
        if score > best_score:
            best_score = score; best_ep = ep; best_state = copy.deepcopy(ema.state_dict())
            torch.save({"state_dict": best_state, "args": vars(args), "val_score": best_score, "epoch": ep}, OUT_DIR / f"{args.name}_best.pt")
            tag = " *BEST*"
        print(
            f"Ep {ep:02d}/{args.epochs} ({time.perf_counter()-t_ep:.1f}s) | loss={run_loss/max(n_step,1):.4f} | "
            f"VAL G3: H6={mv['e05_19M_H6']:.4f} H20={mv['e05_19M_H20']:.4f} P12={mv['e05_pair12_H6']:.4f} R7={mv['e05_res7_H6']:.4f} AUC={mv['e05_auroc_H6']:.4f}{tag}",
            flush=True,
        )

    ema.load_state_dict(best_state)
    print(f"\n=== FINAL STRICT ZERO-LEAK e05_test (49) [best_ep={best_ep}] ===", flush=True)
    vp26 = evaluate_u26(ema, val_raw, ih6, ih20, device)
    cal26 = fit_val_stage3_cal(vp26)
    tp26 = evaluate_u26(ema, test_raw, ih6, ih20, device)
    t26 = to_flat(apply_cal(tp26, cal26))
    m26 = summarize_metrics(t26)
    print(f"  [U26 SOLO] H6={m26['e05_19M_H6']:.4f} H20={m26['e05_19M_H20']:.4f} P12={m26['e05_pair12_H6']:.4f} R7={m26['e05_res7_H6']:.4f} AUC={m26['e05_auroc_H6']:.4f} ECE={m26['e05_ece_H6']:.4f}", flush=True)

    # Full orthogonal super-ensemble check!
    g3_vp = {d["protein"]: extract_probe_dict(d) for d in val_raw}
    g3_tp = {d["protein"]: extract_probe_dict(d) for d in test_raw}
    g3_vc = {d["protein"]: extract_ctx_dict(d) for d in val_raw}
    g3_tc = {d["protein"]: extract_ctx_dict(d) for d in test_raw}

    _, t18 = eval_u18_flagship(val_raw, test_raw, ih6, ih20, device)
    u21 = U21TriangleUnifiedCore(d=160, d_z=48, dropout=0.0).to(device).eval()
    u21.load_state_dict(torch.load(T8M1_DIR / "U21_T8M1_TriangleCore.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)
    t21 = to_flat(apply_cal(evaluate_std_core(u21, test_c, None, g3_tp, "gear3_gbn2", sb_cache, ih6, ih20, device)[0], fit_val_stage3_cal(evaluate_std_core(u21, val_c, None, g3_vp, "gear3_gbn2", sb_cache, ih6, ih20, device)[0]))); del u21

    u25 = U25CtxEvo650MCore(d=160, d_z=48, dropout=0.0).to(device).eval()
    u25.load_state_dict(torch.load(T10M4_DIR / "U25_T10M4_CtxEvo650M.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)
    t25 = to_flat(apply_cal(evaluate_u25(u25, test_c, None, g3_tp, g3_tc, "gear3_gbn2", sb_cache, ih6, ih20, device, trm_steps=3)[0], fit_val_stage3_cal(evaluate_u25(u25, val_c, None, g3_vp, g3_vc, "gear3_gbn2", sb_cache, ih6, ih20, device, trm_steps=2)[0]))); del u25

    gbdt_tp = torch.load(T10M5_DIR / "gbdt_19mode_preds.pt", map_location="cpu", weights_only=False)["test"]

    ens = {}
    for ename, pr in [
        ("U26 + U25 (50/50)", _blend_probs([t26, t25], [0.5, 0.5])),
        ("U26 + U25 + U21_S1 (eq)", _blend_probs([t26, t25, t21], [1/3, 1/3, 1/3])),
        ("U26 + U25 + U21_S1 + U18 (eq)", _blend_probs([t26, t25, t21, t18], [0.25, 0.25, 0.25, 0.25])),
        ("U26+U25+U21+U18 + GBDT_P12(0.12)", _blend_p12_gbdt(_blend_probs([t26, t25, t21, t18], [0.25, 0.25, 0.25, 0.25]), gbdt_tp, 0.12)),
    ]:
        me = summarize_metrics(pr)
        ens[ename] = me
        print(
            f"  [ENS {ename:34s}] H6={me['e05_19M_H6']:.4f} H20={me['e05_19M_H20']:.4f} "
            f"P12={me['e05_pair12_H6']:.4f} R7={me['e05_res7_H6']:.4f} AUC={me['e05_auroc_H6']:.4f} ECE={me['e05_ece_H6']:.4f}",
            flush=True,
        )

    results = {"name": args.name, "best_epoch": best_ep, "n_params_M": round(n_params / 1e6, 2), "u26_solo": m26, "ensembles": ens}
    torch.save({"state_dict": best_state, "cals": {"gear3_gbn2": cal26}, "args": vars(args), "results": results}, OUT_DIR / f"{args.name}.pt")
    (OUT_DIR / f"{args.name}_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {OUT_DIR / f'{args.name}_results.json'}", flush=True)


if __name__ == "__main__":
    main()
