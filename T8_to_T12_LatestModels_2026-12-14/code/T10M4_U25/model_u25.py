"""T10M4: U25CtxEvo650MCore — ESM-2 650M (1D PCA-128 + 2D Co-Evolution Contact Map) + {mode}_ctx Gating
+ Unshared 3-Block Dynamic-Probe 2D Triangle + mHC + Engram + Block AttnRes + TRM + 16-Knot Copula + Multi-Modal!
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
T9M2_DIR = ROOT / "experiments" / "T9M2_U22_NextGenCore"
T10M1_DIR = ROOT / "experiments" / "T10M1_U23_DynTriFlagship"

for _p in (T7M2_DIR, T8M1_DIR, T9M1_DIR, T9M2_DIR, T10M1_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from model_u20 import (
    ALL_19_MODES, HEAVY_PAIR_MODES, N_KNOTS, PAIR_MODES, PAIR_STATIC_DIMS, RES_MODES,
    DistanceBiasedAllostericAttention, MultiVectorEquivLayer, ShrimpbackLatentReasoner,
    compute_atom_traj_invariants, compute_pair_traj_invariants, compute_res_traj_invariants, scatter_mean_max,
)
from model_u20_v2 import ResidueGNNLayer
from model_u21 import FastTriangleBlock
from train_package1_frontend import SpatialPhysicalEngram
from model_u22 import BlockAttnRes, MultiModalFutureHead, mHCStreamMixer
from model_u23 import TimeAlignedPairToResCopula16


class U25CtxPairHead(nn.Module):
    """Pair head with 2D Triangle Z_ij + 2D ESM-650M co-evolution contact + {mode}_ctx-gated probe40!"""

    def __init__(self, static_dim: int, d: int = 160, d_z: int = 48, dropout: float = 0.15):
        super().__init__()
        # static_x + ha+hb + |ha-hb| + z_ij + p_traj(16) + esm_c(2) + gm(4)
        self.base_net = nn.Sequential(
            nn.Linear(static_dim + d * 2 + d_z + 16 + 2 + 4, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(d, d), nn.LayerNorm(d), nn.SiLU(),
        )
        self.probe_net = nn.Sequential(
            nn.Linear(d + 40 + 9 + 4, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(d, d),
        )
        self.ctx_gate = nn.Sequential(nn.Linear(9 + 4, 32), nn.SiLU(), nn.Linear(32, d))
        nn.init.zeros_(self.probe_net[-1].weight); nn.init.zeros_(self.probe_net[-1].bias)
        self.knots = nn.Linear(d, N_KNOTS)
        self.refine = nn.Sequential(nn.Linear(d * 2, d // 2), nn.SiLU(), nn.Linear(d // 2, N_KNOTS))
        nn.init.zeros_(self.refine[-1].weight); nn.init.zeros_(self.refine[-1].bias)

    def forward_pass1(
        self, static_x: torch.Tensor, ha: torch.Tensor, hb: torch.Tensor, z_ij: torch.Tensor,
        p_traj: torch.Tensor, esm_c: torch.Tensor, probe40: torch.Tensor | None, ctx9: torch.Tensor | None, g_meta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        P = static_x.size(0)
        gm = g_meta.unsqueeze(0).expand(P, -1)
        h = self.base_net(torch.cat([static_x, ha + hb, (ha - hb).abs(), z_ij, p_traj, esm_c, gm], dim=-1))
        if probe40 is not None and g_meta[3].item() > 0.0:
            p40 = probe40.to(device=h.device, dtype=h.dtype).clamp(-10.0, 10.0)
            c9 = ctx9.to(device=h.device, dtype=h.dtype).clamp(-10.0, 10.0) if ctx9 is not None else torch.zeros((P, 9), device=h.device, dtype=h.dtype)
            g = torch.sigmoid(self.ctx_gate(torch.cat([c9, gm], dim=-1)))
            h = h + g_meta[3] * g * self.probe_net(torch.cat([h, p40, c9, gm], dim=-1))
        return self.knots(h), h

    def forward_refine(self, h_pair: torch.Tensor, dh_a: torch.Tensor, dh_b: torch.Tensor) -> torch.Tensor:
        return self.refine(torch.cat([h_pair, dh_a + dh_b], dim=-1))


class U25CtxResHead(nn.Module):
    """Residue head with 2D Triangle Z_i + {mode}_ctx-gated probe32!"""

    def __init__(self, static_dim: int, d: int = 160, d_z: int = 48, dropout: float = 0.15):
        super().__init__()
        self.base_net = nn.Sequential(
            nn.Linear(static_dim + d * 2 + d_z + 26 + 10 + 4, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(d, d), nn.LayerNorm(d), nn.SiLU(),
        )
        self.probe_net = nn.Sequential(
            nn.Linear(d + 32 + 9 + 4, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(d, d),
        )
        self.ctx_gate = nn.Sequential(nn.Linear(9 + 4, 32), nn.SiLU(), nn.Linear(32, d))
        nn.init.zeros_(self.probe_net[-1].weight); nn.init.zeros_(self.probe_net[-1].bias)
        self.knots = nn.Linear(d, N_KNOTS)
        self.refine = nn.Sequential(nn.Linear(d * 2, d // 2), nn.SiLU(), nn.Linear(d // 2, N_KNOTS))
        nn.init.zeros_(self.refine[-1].weight); nn.init.zeros_(self.refine[-1].bias)

    def forward_pass1(
        self, static_x: torch.Tensor, h_res: torch.Tensor, h_ca: torch.Tensor, z_i: torch.Tensor,
        r_traj: torch.Tensor, ca_disp10: torch.Tensor, probe32: torch.Tensor | None, ctx9: torch.Tensor | None, g_meta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        M = static_x.size(0)
        gm = g_meta.unsqueeze(0).expand(M, -1)
        h = self.base_net(torch.cat([static_x, h_res, h_ca, z_i, r_traj, ca_disp10, gm], dim=-1))
        if probe32 is not None and g_meta[3].item() > 0.0:
            p32 = probe32.to(device=h.device, dtype=h.dtype).clamp(-10.0, 10.0)
            c9 = ctx9.to(device=h.device, dtype=h.dtype).clamp(-10.0, 10.0) if ctx9 is not None else torch.zeros((M, 9), device=h.device, dtype=h.dtype)
            g = torch.sigmoid(self.ctx_gate(torch.cat([c9, gm], dim=-1)))
            h = h + g_meta[3] * g * self.probe_net(torch.cat([h, p32, c9, gm], dim=-1))
        return self.knots(h), h

    def forward_refine(self, h_node: torch.Tensor, dh_r: torch.Tensor) -> torch.Tensor:
        return self.refine(torch.cat([h_node, dh_r], dim=-1))


class U25CtxEvo650MCore(nn.Module):
    """T10M4 U25: ESM-2 650M (1D PCA-128 + 2D Co-Evolution Contacts) + {mode}_ctx Gating + Unshared 3-Block Dyn-Triangle."""

    def __init__(self, d: int = 160, d_z: int = 48, dropout: float = 0.16):
        super().__init__()
        self.d = d; self.d_s = d // 4; self.d_z = d_z

        self.elem_emb = nn.Embedding(16, 16); self.atom_emb = nn.Embedding(64, 24)
        self.res_emb = nn.Embedding(32, 24); self.lig_emb = nn.Embedding(2, 8)
        self.atom_in_proj = nn.Sequential(nn.Linear(16 + 24 + 24 + 8 + 8 + 6, d), nn.LayerNorm(d), nn.SiLU())
        self.l0_stat_layers = nn.ModuleList([MultiVectorEquivLayer(d_s=d, n_vec=4, dropout=dropout) for _ in range(3)])

        self.engram = SpatialPhysicalEngram(d_ctx=d, table_size=2048, d_mem=24, n_heads=2)

        # 4 disentangled mHC streams: Stream 2 now gets ESM-2 650M PCA-128 + 6d Contact Stats + Engram!
        self.s0_geom = nn.Sequential(nn.Linear(d * 2, self.d_s), nn.LayerNorm(self.d_s), nn.SiLU())
        self.s1_phys = nn.Sequential(nn.Linear(7 + 34 + 11 + 4 + 24 + 32, self.d_s), nn.LayerNorm(self.d_s), nn.SiLU())
        self.s2_evol = nn.Sequential(nn.Linear(128 + 6 + d, self.d_s), nn.LayerNorm(self.d_s), nn.SiLU())
        self.s3_dyn_init = nn.Parameter(torch.zeros(1, self.d_s))
        self.mhc_mix1 = mHCStreamMixer(4, self.d_s); self.mhc_mix2 = mHCStreamMixer(4, self.d_s)

        self.l1_gnn_layers = nn.ModuleList([ResidueGNNLayer(d=d, dropout=dropout) for _ in range(2)])
        self.l1_stat_attn = nn.ModuleList([DistanceBiasedAllostericAttention(d=d, n_heads=4, dropout=dropout) for _ in range(2)])

        # 2D Triangle input: 16 RBF + 2 seq + 3 Hessian + 4 ESM-650M 2D Co-Evolution = 25 dims!
        self.h_to_z_l = nn.Linear(d, d_z); self.h_to_z_r = nn.Linear(d, d_z)
        self.register_buffer("rbf_centers", torch.linspace(2.0, 26.0, 16))
        self.pair_geom_proj = nn.Sequential(nn.Linear(25, d_z), nn.LayerNorm(d_z), nn.SiLU(), nn.Linear(d_z, d_z))
        self.stat_tri_blocks = nn.ModuleList([FastTriangleBlock(d_z=d_z, dropout=dropout) for _ in range(2)])
        self.dyn_tri_block = FastTriangleBlock(d_z=d_z, dropout=dropout)

        self.pair_mode_emb = nn.Embedding(len(PAIR_MODES), 12)
        self.p40_to_z = nn.Sequential(nn.Linear(40 + 12, d_z), nn.LayerNorm(d_z), nn.SiLU(), nn.Linear(d_z, d_z))
        nn.init.zeros_(self.p40_to_z[-1].weight); nn.init.zeros_(self.p40_to_z[-1].bias)
        self.p32_to_z_l = nn.Linear(32, d_z); self.p32_to_z_r = nn.Linear(32, d_z)
        nn.init.zeros_(self.p32_to_z_l.weight); nn.init.zeros_(self.p32_to_z_l.bias)
        nn.init.zeros_(self.p32_to_z_r.weight); nn.init.zeros_(self.p32_to_z_r.bias)
        self.dyn_pair_proj = nn.Sequential(nn.Linear(4, d_z), nn.LayerNorm(d_z), nn.SiLU(), nn.Linear(d_z, d_z))
        nn.init.zeros_(self.dyn_pair_proj[-1].weight); nn.init.zeros_(self.dyn_pair_proj[-1].bias)
        self.z_to_h = nn.Sequential(nn.Linear(d_z * 2, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))
        nn.init.zeros_(self.z_to_h[-1].weight); nn.init.zeros_(self.z_to_h[-1].bias)

        self.hall_atom = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d, 14))
        self.hall_res = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d, 26))

        self.gear_mlp = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, d * 2))
        self.atom_traj_proj = nn.Sequential(nn.Linear(14, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.res_traj_proj = nn.Sequential(nn.Linear(26, self.d_s), nn.LayerNorm(self.d_s), nn.SiLU(), nn.Linear(self.d_s, self.d_s))
        self.probe_shell_proj = nn.Sequential(nn.Linear(64, self.d_s), nn.LayerNorm(self.d_s), nn.SiLU(), nn.Linear(self.d_s, self.d_s))
        for mp in (self.atom_traj_proj, self.res_traj_proj, self.probe_shell_proj):
            nn.init.zeros_(mp[-1].weight); nn.init.zeros_(mp[-1].bias)

        self.l0_dyn_layer = MultiVectorEquivLayer(d_s=d, n_vec=4, dropout=dropout)
        self.l1_dyn_attn = DistanceBiasedAllostericAttention(d=d, n_heads=4, dropout=dropout)
        self.block_attn_res = BlockAttnRes(d=d)
        self.shrimpback = ShrimpbackLatentReasoner(d=d, n_h=10, dropout=dropout)

        self.pair_heads = nn.ModuleDict({m: U25CtxPairHead(PAIR_STATIC_DIMS[m], d=d, d_z=d_z, dropout=dropout) for m in PAIR_MODES})
        self.res_heads = nn.ModuleDict({m: U25CtxResHead(18, d=d, d_z=d_z, dropout=dropout) for m in RES_MODES})

        self.trm_y_proj = nn.Sequential(nn.Linear(len(ALL_19_MODES) * 2, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d, d))
        self.trm_attn = DistanceBiasedAllostericAttention(d=d, n_heads=4, dropout=dropout)
        self.trm_step_emb = nn.Embedding(4, d)

        self.temporal_copula = TimeAlignedPairToResCopula16(d_res=d, hidden_ch=32, dropout=dropout)
        self.multimodal = MultiModalFutureHead(d=d, n_modes_k=4)

    def encode_static_trunk(self, batch: dict) -> dict:
        device = batch["heavy_pos"].device
        dtype = next(self.parameters()).dtype
        N, n_res = batch["heavy_pos"].size(0), int(batch["n_res"])

        elem = batch["heavy_elem_id"].long().clamp(0, 15)
        atom = batch["heavy_atom_id"].long().clamp(0, 63)
        res = batch["heavy_res_id"].long().clamp(0, 31)
        is_lig = batch.get("is_ligand", torch.zeros(N, device=device, dtype=torch.long)).long().clamp(0, 1)
        h_a = self.atom_in_proj(torch.cat([
            self.elem_emb(elem), self.atom_emb(atom), self.res_emb(res), self.lig_emb(is_lig),
            batch["node_scalar"].to(dtype), batch["ff_atom_elec"].to(dtype),
        ], dim=-1))
        v_a = torch.zeros((N, 4, 3), device=device, dtype=dtype)
        pos, ei, em = batch["heavy_pos"].to(dtype), batch["edge_index"].long(), batch["edge_meta"].to(dtype)
        for layer in self.l0_stat_layers:
            h_a, v_a = layer(h_a, v_a, pos, ei, em)

        r_idx = batch["heavy_res_idx"].long().clamp(0, n_res - 1)
        h_rmean, h_rmax = scatter_mean_max(h_a, r_idx, n_res)

        anm_lrt = batch["res_anm_lrt"].to(device=device, dtype=dtype)
        res_land = batch["res_land"].to(device=device, dtype=dtype)
        esm650 = batch["esm650_pca128"].to(device=device, dtype=dtype)
        esm_cs = batch["esm650_cstats"].to(device=device, dtype=dtype)

        s0 = self.s0_geom(torch.cat([h_rmean, h_rmax], dim=-1))
        s1 = self.s1_phys(torch.cat([batch["res_anm"].to(dtype), batch["rigid_void_res"].to(dtype), batch["vina_res"].to(dtype), batch["elec_feat"].to(dtype), anm_lrt, res_land], dim=-1))
        s2 = self.s2_evol(torch.cat([esm650, esm_cs, self.engram(h_rmean, batch)], dim=-1))
        s3 = self.s3_dyn_init.to(dtype).expand(n_res, -1)
        b0_l0 = self.mhc_mix1(torch.stack([s0, s1, s2, s3], dim=1)).reshape(n_res, self.d)

        ca_pos, ca_ei, ca_em = batch["ca_pos"].to(dtype), batch["ca_edge_index"].long(), batch["ca_edge_meta"].to(dtype)
        h_ca = b0_l0
        for gl in self.l1_gnn_layers:
            h_ca = gl(h_ca, ca_pos, ca_ei, ca_em)
        b1_gnn = h_ca
        for attn in self.l1_stat_attn:
            h_ca = attn(h_ca, ca_pos)
        b2_allo = h_ca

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

        # 4-dim 2D ESM-2 650M Evolutionary Co-Evolution vs. Crystal Distance Discrepancy!
        cmap = batch["esm650_contact"].to(device=device, dtype=dtype).clamp(0.0, 1.0)
        c_logit = torch.logit(cmap.float().clamp(1e-4, 1.0 - 1e-4)).clamp(-6.0, 6.0).to(dtype) * 0.2
        in_c8 = (dmat <= 8.5).to(dtype)
        # Evolutionary form-drive (high co-evolution but currently apart) & diss-drive (in contact but low co-evolution!)
        evo_form = cmap * (1.0 - in_c8)
        evo_diss = (1.0 - cmap) * in_c8
        esm2d_f = torch.stack([cmap, c_logit, evo_form, evo_diss], dim=-1)

        z = self.h_to_z_l(h_ca).unsqueeze(1) + self.h_to_z_r(h_ca).unsqueeze(0) + self.pair_geom_proj(torch.cat([rbf, seq_f, hess_f, esm2d_f], dim=-1))
        for tb in self.stat_tri_blocks:
            z = tb(z)

        return {
            "h_atom": h_a, "v_atom": v_a, "h_ca": h_ca, "z_pair": z,
            "b0_l0": b0_l0, "b1_gnn": b1_gnn, "b2_allo": b2_allo, "cmap": cmap, "c_logit": c_logit,
        }

    def forward_from_trunk(
        self, batch: dict, trunk: dict, traj3d: dict | None = None, probe_dict: dict | None = None,
        ctx_dict: dict | None = None, gear_meta: torch.Tensor | None = None, lr_pairs: torch.Tensor | None = None, trm_steps: int = 2,
    ) -> dict:
        device = batch["heavy_pos"].device
        dtype = trunk["h_atom"].dtype
        N, n_res = batch["heavy_pos"].size(0), int(batch["n_res"])
        r_idx = batch["heavy_res_idx"].long().clamp(0, n_res - 1)
        pos, ca_pos = batch["heavy_pos"].to(dtype), batch["ca_pos"].to(dtype)

        if gear_meta is None:
            gear_meta = torch.tensor([0.0, 0.0, 1.0 if traj3d is not None else 0.0, 1.0 if probe_dict is not None else 0.0], device=device, dtype=dtype)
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
            v_a = v_a + gear_meta[2] * torch.stack([traj3d["disp_a"], traj3d["disp_b"], traj3d["disp_em"], traj3d["f0"] * 0.25], dim=1)
        h_a, v_a = self.l0_dyn_layer(h_a, v_a, pos, batch["edge_index"].long(), batch["edge_meta"].to(dtype))
        h_res_dyn, _ = scatter_mean_max(h_a, r_idx, n_res)

        streams = trunk["h_ca"].view(n_res, 4, self.d_s).clone()
        s3_delta = eff_t_conf * self.res_traj_proj(res_inv)
        p32_full = None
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

        z_pair = trunk["z_pair"]
        if traj3d is not None and "ca_disp6" in traj3d and gear_meta[2].item() > 0.0:
            cd6 = traj3d["ca_disp6"]
            d0 = torch.linalg.norm(ca_pos[:, None, :] - ca_pos[None, :, :], dim=-1)
            ca_a, ca_b = ca_pos.unsqueeze(0) + cd6[:3], ca_pos.unsqueeze(0) + cd6[3:]
            da = torch.linalg.norm(ca_a[:, :, None, :] - ca_a[:, None, :, :], dim=-1) - d0.unsqueeze(0)
            db = torch.linalg.norm(ca_b[:, :, None, :] - ca_b[:, None, :, :], dim=-1) - d0.unsqueeze(0)
            z_pair = z_pair + gear_meta[2] * self.dyn_pair_proj(torch.stack([da.mean(0), db.mean(0), da.std(0), db.std(0)], dim=-1).clamp(-6.0, 6.0))

        if probe_dict is not None and p_conf.item() > 0.0:
            z_p_sum = torch.zeros((n_res * n_res, self.d_z), device=device, dtype=dtype)
            z_p_cnt = torch.zeros((n_res * n_res, 1), device=device, dtype=dtype)
            for mi, m in enumerate(PAIR_MODES):
                p40 = probe_dict.get(f"{m}_probe40")
                if p40 is None or p40.size(0) == 0: continue
                if m in HEAVY_PAIR_MODES and f"{m}_pair_heavy" in batch:
                    pidx = batch[f"{m}_pair_heavy"].long(); ra, rb = r_idx[pidx[:, 0]], r_idx[pidx[:, 1]]
                elif f"{m}_pair" in batch:
                    pidx = batch[f"{m}_pair"].long(); ra, rb = pidx[:, 0], pidx[:, 1]
                else:
                    continue
                if p40.size(0) != ra.size(0): continue
                pv = p40.to(device=device, dtype=dtype).clamp(-10.0, 10.0)
                me = self.pair_mode_emb(torch.tensor(mi, device=device)).to(dtype).unsqueeze(0).expand(pv.size(0), -1)
                zp = self.p40_to_z(torch.cat([pv, me], dim=-1)).to(dtype)
                flat_ab, flat_ba = ra * n_res + rb, rb * n_res + ra
                ones = torch.ones((pv.size(0), 1), device=device, dtype=dtype)
                z_p_sum.index_add_(0, flat_ab, zp); z_p_sum.index_add_(0, flat_ba, zp)
                z_p_cnt.index_add_(0, flat_ab, ones); z_p_cnt.index_add_(0, flat_ba, ones)
            z_inj = (z_p_sum / z_p_cnt.clamp(min=1.0)).view(n_res, n_res, self.d_z)
            if p32_full is not None:
                z_inj = z_inj + self.p32_to_z_l(p32_full).unsqueeze(1) + self.p32_to_z_r(p32_full).unsqueeze(0)
            z_pair = z_pair + p_conf * z_inj

        z_pair = self.dyn_tri_block(z_pair)
        z_res = z_pair.mean(dim=1)
        h_ca = h_ca + self.z_to_h(torch.cat([z_res, z_pair.max(dim=1).values], dim=-1))
        b3_dyn = self.l1_dyn_attn(h_ca, ca_pos)

        modes_u = batch.get("modes_u", None)
        modes_inv_l = batch.get("modes_inv_l", None)
        if modes_u is not None:
            modes_u = modes_u.to(device=device, dtype=dtype); modes_inv_l = modes_inv_l.to(device=device, dtype=dtype)
        b4_sb, sb_out = self.shrimpback(b3_dyn, ca_pos, res_inv, traj3d, lr_pairs, modes_u, modes_inv_l)
        h_ca = self.block_attn_res([trunk["b0_l0"], trunk["b1_gnn"], trunk["b2_allo"], b3_dyn, b4_sb])

        cmap, c_logit = trunk["cmap"], trunk["c_logit"]
        cur_kn, pass1_h, pass1_rids = {}, {}, {}
        for m in PAIR_MODES:
            xk = f"{m}_X"
            if xk not in batch or batch[xk].size(0) == 0: continue
            if m in HEAVY_PAIR_MODES and f"{m}_pair_heavy" in batch:
                is_h = True; pidx = batch[f"{m}_pair_heavy"].long(); ra, rb = r_idx[pidx[:, 0]], r_idx[pidx[:, 1]]
            elif f"{m}_pair" in batch:
                is_h = False; pidx = batch[f"{m}_pair"].long(); ra, rb = pidx[:, 0], pidx[:, 1]
            else:
                continue
            ha = h_a[pidx[:, 0]] if is_h else h_ca[pidx[:, 0]]
            hb = h_a[pidx[:, 1]] if is_h else h_ca[pidx[:, 1]]
            z_ij = 0.5 * (z_pair[ra, rb] + z_pair[rb, ra])
            esm_c = torch.stack([cmap[ra, rb], c_logit[ra, rb]], dim=-1)
            p_traj = compute_pair_traj_invariants(pidx, is_h, pos, ca_pos, r_idx, traj3d, device, dtype)
            p40 = probe_dict.get(f"{m}_probe40") if probe_dict is not None else None
            c9 = ctx_dict.get(f"{m}_ctx") if ctx_dict is not None else None
            if p40 is not None and p40.size(0) != pidx.size(0): p40 = None
            if c9 is not None and c9.size(0) != pidx.size(0): c9 = None
            kn0, hp0 = self.pair_heads[m].forward_pass1(batch[xk].to(dtype), ha, hb, z_ij, p_traj, esm_c, p40, c9, gear_meta)
            cur_kn[m] = kn0; pass1_h[m] = hp0; pass1_rids[m] = (ra, rb)

        ca_disp10 = sb_out["ca_disp10"]
        for m in RES_MODES:
            xk = f"{m}_X"
            if xk not in batch or batch[xk].size(0) == 0: continue
            rid = batch[f"{m}_res"].long()
            p32 = probe_dict.get(f"{m}_probe32") if probe_dict is not None else None
            c9 = ctx_dict.get(f"{m}_ctx") if ctx_dict is not None else None
            if p32 is not None and p32.size(0) != rid.size(0): p32 = None
            if c9 is not None and c9.size(0) != rid.size(0): c9 = None
            kn0, hr0 = self.res_heads[m].forward_pass1(batch[xk].to(dtype), h_res_dyn[rid], h_ca[rid], z_res[rid], res_inv[rid], ca_disp10[rid], p32, c9, gear_meta)
            cur_kn[m] = kn0; pass1_h[m] = hr0; pass1_rids[m] = rid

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
                cm_sum[:, mi * 2].index_add_(0, rid, probs.mean(-1))
                cm_sum[:, mi * 2 + 1].index_add_(0, rid, probs[:, -4:].mean(-1))
                cm_cnt[:, mi].index_add_(0, rid, torch.ones_like(probs[:, 0]))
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

        t_cop = self.temporal_copula.build_temporal_tensor(cur_kn, pass1_rids, n_res, ca_pos, dtype)
        for m in RES_MODES:
            if m in cur_kn:
                rid = pass1_rids[m]
                cur_kn[m] = cur_kn[m] + self.temporal_copula.refine_res(m, t_cop, rid, z_state[rid])

        pi = torch.softmax(self.multimodal.pi_head(torch.cat([z_state.mean(0), z_state.max(0).values], dim=-1)), dim=-1)
        preds = {m: {"knots": self.multimodal.marginalize(cur_kn[m], pass1_h[m], pi)} for m in ALL_19_MODES if m in cur_kn}
        return {"modes": preds, "shrimpback": sb_out, "future_pi": pi, "pred_atom_inv": pred_atom_inv, "pred_res_inv": pred_res_inv}

    def forward(
        self, batch: dict, traj3d: dict | None = None, probe_dict: dict | None = None,
        ctx_dict: dict | None = None, gear_meta: torch.Tensor | None = None, lr_pairs: torch.Tensor | None = None, trm_steps: int = 2,
    ) -> dict:
        trunk = self.encode_static_trunk(batch)
        return self.forward_from_trunk(batch, trunk, traj3d=traj3d, probe_dict=probe_dict, ctx_dict=ctx_dict, gear_meta=gear_meta, lr_pairs=lr_pairs, trm_steps=trm_steps)
