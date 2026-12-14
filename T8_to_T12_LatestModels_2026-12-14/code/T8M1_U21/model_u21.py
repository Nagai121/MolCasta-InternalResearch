"""T8M1: U21TriangleUnifiedCore — 2D Pairwise Triangle Representation + Energy-Landscape Hessian
+ Internal Zero-MD Hallucinator + Dual-Channel Core Separation v2 + Shrimpback + Cross-Mode Feedback!

Major accuracy breakthroughs over U20UnifiedCoreV2 (T7):
  1. Local Energy-Landscape Hessian (`res_land 32d`, `res_hess3x3`, `res_soft_vecs`) injected into L1
     AND exact directional pair stiffness u_ij^T H_i u_ij along bond axes!
  2. True 2D Pairwise Representation Z (R, R, d_z=48) with 2 AlphaFold2-style Triangle Multiplicative
     Update blocks (3-body allosteric & geometric reasoning i <-> k <-> j, ~25 ms CPU FP32!).
     Z[ra, rb] feeds ALL 12 Pair Mode heads AND Shrimpback long-range pairs; Z.mean(1) feeds ALL 7 Res heads!
  3. Built-in Zero-MD 3D Dynamics Hallucinator so Gear 0 Zero-MD uses the full dynamic trunk (no idle layers!).
  4. Unified `is_ligand` L0 trunk preserved for seamless protein-ligand compatibility.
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
if str(T7M2_DIR) not in sys.path:
    sys.path.insert(0, str(T7M2_DIR))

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


class FastTriangleBlock(nn.Module):
    """Lightweight AlphaFold2-style Outgoing + Incoming Triangle Multiplicative Update (d_z=48, CPU-friendly!)."""

    def __init__(self, d_z: int = 48, dropout: float = 0.12):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_z)
        self.a_out = nn.Linear(d_z, d_z)
        self.b_out = nn.Linear(d_z, d_z)
        self.ga_out = nn.Linear(d_z, d_z)
        self.gb_out = nn.Linear(d_z, d_z)
        self.go_out = nn.Linear(d_z, d_z)
        self.out_proj = nn.Sequential(nn.LayerNorm(d_z), nn.Linear(d_z, d_z))

        self.norm2 = nn.LayerNorm(d_z)
        self.a_in = nn.Linear(d_z, d_z)
        self.b_in = nn.Linear(d_z, d_z)
        self.ga_in = nn.Linear(d_z, d_z)
        self.gb_in = nn.Linear(d_z, d_z)
        self.go_in = nn.Linear(d_z, d_z)
        self.in_proj = nn.Sequential(nn.LayerNorm(d_z), nn.Linear(d_z, d_z))

        self.ffn = nn.Sequential(
            nn.LayerNorm(d_z), nn.Linear(d_z, d_z * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d_z * 2, d_z),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: (R, R, d_z)
        R = z.size(0)
        scale = 1.0 / math.sqrt(max(R, 1))

        # Outgoing triangle: sum_k a_ik * b_jk
        zn = self.norm1(z)
        a = self.a_out(zn) * torch.sigmoid(self.ga_out(zn))
        b = self.b_out(zn) * torch.sigmoid(self.gb_out(zn))
        tri_out = torch.einsum("ikc,jkc->ijc", a, b) * scale
        z = z + self.drop(torch.sigmoid(self.go_out(zn)) * self.out_proj(tri_out))

        # Incoming triangle: sum_k a_ki * b_kj
        zn2 = self.norm2(z)
        a2 = self.a_in(zn2) * torch.sigmoid(self.ga_in(zn2))
        b2 = self.b_in(zn2) * torch.sigmoid(self.gb_in(zn2))
        tri_in = torch.einsum("kic,kjc->ijc", a2, b2) * scale
        z = z + self.drop(torch.sigmoid(self.go_in(zn2)) * self.in_proj(tri_in))

        return z + self.drop(self.ffn(z))


class U21PairHead(nn.Module):
    """Pair head taking static_x + trunk + 2D Triangle Z[ra,rb] + raw 3D pair traj + optional probe40."""

    def __init__(self, static_dim: int, d: int = 160, d_z: int = 48, dropout: float = 0.14):
        super().__init__()
        self.base_net = nn.Sequential(
            nn.Linear(static_dim + d * 2 + d_z + 16 + 4, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(d, d), nn.LayerNorm(d), nn.SiLU(),
        )
        self.probe_net = nn.Sequential(
            nn.Linear(d + 40 + 4, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(d, d),
        )
        nn.init.zeros_(self.probe_net[-1].weight); nn.init.zeros_(self.probe_net[-1].bias)
        self.knots = nn.Linear(d, N_KNOTS)
        self.refine = nn.Sequential(nn.Linear(d * 2, d // 2), nn.SiLU(), nn.Linear(d // 2, N_KNOTS))
        nn.init.zeros_(self.refine[-1].weight); nn.init.zeros_(self.refine[-1].bias)

    def forward_pass1(
        self, static_x: torch.Tensor, ha: torch.Tensor, hb: torch.Tensor, z_ij: torch.Tensor,
        p_traj: torch.Tensor, probe40: torch.Tensor | None, g_meta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        P = static_x.size(0)
        gm = g_meta.unsqueeze(0).expand(P, -1)
        h = self.base_net(torch.cat([static_x, ha + hb, (ha - hb).abs(), z_ij, p_traj, gm], dim=-1))
        if probe40 is not None and g_meta[3].item() > 0.0:
            p40 = probe40.to(device=h.device, dtype=h.dtype).clamp(-10.0, 10.0)
            h = h + g_meta[3] * self.probe_net(torch.cat([h, p40, gm], dim=-1))
        return self.knots(h), h

    def forward_refine(self, h_pair: torch.Tensor, dh_a: torch.Tensor, dh_b: torch.Tensor) -> torch.Tensor:
        return self.refine(torch.cat([h_pair, dh_a + dh_b], dim=-1))


class U21ResHead(nn.Module):
    """Residue head taking static_x + trunk + pooled 2D Triangle Z_i + raw 3D res traj + ca_disp10 + optional probe32."""

    def __init__(self, static_dim: int, d: int = 160, d_z: int = 48, dropout: float = 0.14):
        super().__init__()
        self.base_net = nn.Sequential(
            nn.Linear(static_dim + d * 2 + d_z + 26 + 10 + 4, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(d, d), nn.LayerNorm(d), nn.SiLU(),
        )
        self.probe_net = nn.Sequential(
            nn.Linear(d + 32 + 4, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(d, d),
        )
        nn.init.zeros_(self.probe_net[-1].weight); nn.init.zeros_(self.probe_net[-1].bias)
        self.knots = nn.Linear(d, N_KNOTS)
        self.refine = nn.Sequential(nn.Linear(d * 2, d // 2), nn.SiLU(), nn.Linear(d // 2, N_KNOTS))
        nn.init.zeros_(self.refine[-1].weight); nn.init.zeros_(self.refine[-1].bias)

    def forward_pass1(
        self, static_x: torch.Tensor, h_res: torch.Tensor, h_ca: torch.Tensor, z_i: torch.Tensor,
        r_traj: torch.Tensor, ca_disp10: torch.Tensor, probe32: torch.Tensor | None, g_meta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        M = static_x.size(0)
        gm = g_meta.unsqueeze(0).expand(M, -1)
        h = self.base_net(torch.cat([static_x, h_res, h_ca, z_i, r_traj, ca_disp10, gm], dim=-1))
        if probe32 is not None and g_meta[3].item() > 0.0:
            p32 = probe32.to(device=h.device, dtype=h.dtype).clamp(-10.0, 10.0)
            h = h + g_meta[3] * self.probe_net(torch.cat([h, p32, gm], dim=-1))
        return self.knots(h), h

    def forward_refine(self, h_node: torch.Tensor, dh_r: torch.Tensor) -> torch.Tensor:
        return self.refine(torch.cat([h_node, dh_r], dim=-1))


class U21TriangleUnifiedCore(nn.Module):
    """T8M1 U21: 2D Pairwise Triangle + Energy-Landscape Hessian + Built-in Zero-MD Hallucinator + Core Separation v2."""

    def __init__(self, d: int = 160, d_z: int = 48, dropout: float = 0.15):
        super().__init__()
        self.d = d
        self.d_z = d_z

        # L0 Heavy-Atom Equivariant Trunk (with is_ligand flag!)
        self.elem_emb = nn.Embedding(16, 16)
        self.atom_emb = nn.Embedding(64, 24)
        self.res_emb = nn.Embedding(32, 24)
        self.lig_emb = nn.Embedding(2, 8)
        self.atom_in_proj = nn.Sequential(nn.Linear(16 + 24 + 24 + 8 + 8 + 6, d), nn.LayerNorm(d), nn.SiLU())
        self.l0_stat_layers = nn.ModuleList([MultiVectorEquivLayer(d_s=d, n_vec=4, dropout=dropout) for _ in range(3)])

        # L1 Residue Static Encoder: d*2 + res_anm(7) + rv(34) + vina(11) + elec(4) + anm_lrt(24) + esm150(64) + res_land(32) = d*2 + 176
        self.res_stat_proj = nn.Sequential(nn.Linear(d * 2 + 176, d), nn.LayerNorm(d), nn.SiLU())
        self.l1_gnn_layers = nn.ModuleList([ResidueGNNLayer(d=d, dropout=dropout) for _ in range(2)])
        self.l1_stat_attn = nn.ModuleList([DistanceBiasedAllostericAttention(d=d, n_heads=4, dropout=dropout) for _ in range(2)])

        # 2D Pairwise Triangle Trunk (Z: R x R x d_z)
        self.h_to_z_l = nn.Linear(d, d_z)
        self.h_to_z_r = nn.Linear(d, d_z)
        self.register_buffer("rbf_centers", torch.linspace(2.0, 26.0, 16))
        # Pair geometric + directional Hessian/soft-mode stiffness (16 RBF + 2 seq + 3 Hessian/soft = 21 dims)
        self.pair_geom_proj = nn.Sequential(nn.Linear(21, d_z), nn.LayerNorm(d_z), nn.SiLU(), nn.Linear(d_z, d_z))
        self.tri_blocks = nn.ModuleList([FastTriangleBlock(d_z=d_z, dropout=dropout) for _ in range(2)])
        self.z_to_h = nn.Sequential(nn.Linear(d_z * 2, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))
        nn.init.zeros_(self.z_to_h[-1].weight); nn.init.zeros_(self.z_to_h[-1].bias)

        # Built-in Zero-MD 3D Dynamics Hallucinator (activates automatically when traj3d is None!)
        self.hall_atom = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d, 14))
        self.hall_res = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d, 26))

        # Core Separation v2: Dual-Channel 3D Trajectory & Force Socket + Probe32 Shell
        self.gear_mlp = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, d * 2))
        self.atom_traj_proj = nn.Sequential(nn.Linear(14, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.res_traj_proj = nn.Sequential(nn.Linear(26, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.probe_shell_proj = nn.Sequential(nn.Linear(64, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))
        for m_proj in (self.atom_traj_proj, self.res_traj_proj, self.probe_shell_proj):
            nn.init.zeros_(m_proj[-1].weight); nn.init.zeros_(m_proj[-1].bias)

        # Post-socket Dynamic Equivariant & Allosteric Refinement
        self.l0_dyn_layer = MultiVectorEquivLayer(d_s=d, n_vec=4, dropout=dropout)
        self.l1_dyn_attn = DistanceBiasedAllostericAttention(d=d, n_heads=4, dropout=dropout)

        # Shrimpback Latent Long-Range Reasoning (bidirectional feedback into h_ca!)
        self.shrimpback = ShrimpbackLatentReasoner(d=d, n_h=10, dropout=dropout)

        # 19-Mode Triangle + Dual-Socket ROD Heads
        self.pair_heads = nn.ModuleDict({m: U21PairHead(PAIR_STATIC_DIMS[m], d=d, d_z=d_z, dropout=dropout) for m in PAIR_MODES})
        self.res_heads = nn.ModuleDict({m: U21ResHead(18, d=d, d_z=d_z, dropout=dropout) for m in RES_MODES})

        # Cross-Phenomenon Bidirectional Feedback
        self.cross_proj = nn.Sequential(nn.Linear(len(ALL_19_MODES) * 2, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d, d))
        self.cross_attn = DistanceBiasedAllostericAttention(d=d, n_heads=4, dropout=dropout)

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

        h_ca = self.res_stat_proj(torch.cat([
            h_rmean, h_rmax, batch["res_anm"].to(dtype), batch["rigid_void_res"].to(dtype),
            batch["vina_res"].to(dtype), batch["elec_feat"].to(dtype), anm_lrt, esm150, res_land,
        ], dim=-1))
        ca_pos = batch["ca_pos"].to(dtype)
        ca_ei, ca_em = batch["ca_edge_index"].long(), batch["ca_edge_meta"].to(dtype)
        for gl in self.l1_gnn_layers:
            h_ca = gl(h_ca, ca_pos, ca_ei, ca_em)
        for attn in self.l1_stat_attn:
            h_ca = attn(h_ca, ca_pos)

        # Build 2D Pairwise Triangle Representation Z (R, R, d_z) with directional Hessian stiffness!
        diff = ca_pos[:, None, :] - ca_pos[None, :, :]                                      # (R, R, 3)
        dmat = torch.linalg.norm(diff, dim=-1).clamp(min=0.1)                               # (R, R)
        u_hat = diff / dmat.unsqueeze(-1)                                                   # (R, R, 3)
        rbf = torch.exp(-0.5 * ((dmat.unsqueeze(-1) - self.rbf_centers.to(dtype)) / 2.0) ** 2)  # (R, R, 16)
        idx = torch.arange(n_res, device=device, dtype=dtype)
        sdiff = (idx[:, None] - idx[None, :]).abs()
        seq_f = torch.stack([torch.log1p(sdiff) * 0.25, (sdiff <= 2).to(dtype)], dim=-1)    # (R, R, 2)

        if "res_hess3x3" in batch and "res_soft_vecs" in batch:
            H3 = batch["res_hess3x3"].to(device=device, dtype=dtype)                         # (R, 3, 3)
            # Directional stiffness along pair axis: u^T H_i u
            hu = torch.einsum("ijb,iab->ija", u_hat, H3)
            stiff_i = (hu * u_hat).sum(-1).clamp(-10.0, 10.0) * 0.1
            stiff_sum = (stiff_i + stiff_i.T) * 0.5
            stiff_diff = (stiff_i - stiff_i.T).abs()
            sv = batch["res_soft_vecs"].to(device=device, dtype=dtype)                      # (R, 4, 3)
            # Soft-mode alignment along pair axis
            sp = ((sv[:, None, :, :] - sv[None, :, :, :]) * u_hat.unsqueeze(2)).sum(-1).pow(2).mean(-1).clamp(0.0, 5.0)
            hess_f = torch.stack([stiff_sum, stiff_diff, sp], dim=-1)                       # (R, R, 3)
        else:
            hess_f = torch.zeros((n_res, n_res, 3), device=device, dtype=dtype)

        z = self.h_to_z_l(h_ca).unsqueeze(1) + self.h_to_z_r(h_ca).unsqueeze(0) + self.pair_geom_proj(torch.cat([rbf, seq_f, hess_f], dim=-1))
        for tb in self.tri_blocks:
            z = tb(z)

        # Feed global 2D triangle context back into h_ca
        z_mean = z.mean(dim=1)                                                              # (R, d_z)
        z_max = z.max(dim=1).values                                                         # (R, d_z)
        h_ca = h_ca + self.z_to_h(torch.cat([z_mean, z_max], dim=-1))

        return {"h_atom": h_a, "v_atom": v_a, "h_ca": h_ca, "z_pair": z, "z_res": z_mean}

    def forward_from_trunk(
        self,
        batch: dict,
        trunk: dict,
        traj3d: dict | None = None,
        probe_dict: dict | None = None,
        gear_meta: torch.Tensor | None = None,
        lr_pairs: torch.Tensor | None = None,
    ) -> dict:
        device = batch["heavy_pos"].device
        dtype = trunk["h_atom"].dtype
        N = batch["heavy_pos"].size(0)
        n_res = int(batch["n_res"])
        r_idx = batch["heavy_res_idx"].long().clamp(0, n_res - 1)
        pos = batch["heavy_pos"].to(dtype)
        ca_pos = batch["ca_pos"].to(dtype)
        z_pair, z_res = trunk["z_pair"], trunk["z_res"]

        if gear_meta is None:
            ht = 1.0 if traj3d is not None else 0.0
            hp = 1.0 if probe_dict is not None else 0.0
            gear_meta = torch.tensor([0.0, 0.0, ht, hp], device=device, dtype=dtype)
        else:
            gear_meta = gear_meta.to(device=device, dtype=dtype)

        if traj3d is not None:
            traj3d = {k: (v.to(device=device, dtype=dtype) if torch.is_tensor(v) else v) for k, v in traj3d.items()}

        # Built-in Zero-MD Hallucinator when traj3d is absent!
        pred_atom_inv = self.hall_atom(trunk["h_atom"]).clamp(-6.0, 6.0)
        pred_res_inv = self.hall_res(trunk["h_ca"]).clamp(-6.0, 6.0)

        if traj3d is not None and gear_meta[2].item() > 0.0:
            atom_inv = compute_atom_traj_invariants(traj3d, N, device, dtype)
            res_inv = compute_res_traj_invariants(atom_inv, r_idx, batch["heavy_atom_id"].long(), ca_pos, traj3d, n_res)
            eff_t_conf = gear_meta[2].clamp(0.0, 1.0)
        else:
            atom_inv = pred_atom_inv
            res_inv = pred_res_inv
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
        h_ca = trunk["h_ca"] + eff_t_conf * (gamma * self.res_traj_proj(res_inv) + beta) + 0.25 * (h_res_dyn - trunk["h_ca"])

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
            h_ca = h_ca + p_conf * self.probe_shell_proj(torch.cat([p32_full, w14 @ p32_full], dim=-1))

        h_ca = self.l1_dyn_attn(h_ca, ca_pos)

        modes_u = batch.get("modes_u", None)
        modes_inv_l = batch.get("modes_inv_l", None)
        if modes_u is not None:
            modes_u = modes_u.to(device=device, dtype=dtype)
            modes_inv_l = modes_inv_l.to(device=device, dtype=dtype)
        h_ca, sb_out = self.shrimpback(h_ca, ca_pos, res_inv, traj3d, lr_pairs, modes_u, modes_inv_l)

        # Stage D Pass 1 + Pass 2 Cross-Mode Feedback with 2D Triangle Z[ra, rb]!
        pass1_kn, pass1_h, pass1_rids = {}, {}, {}
        cm_sum = torch.zeros((n_res, len(ALL_19_MODES) * 2), device=device, dtype=dtype)
        cm_cnt = torch.zeros((n_res, len(ALL_19_MODES)), device=device, dtype=dtype)

        for mi, m in enumerate(PAIR_MODES):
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
            pass1_kn[m] = kn0; pass1_h[m] = hp0; pass1_rids[m] = (ra, rb)
            probs = torch.sigmoid(kn0.detach()).to(dtype)
            p_mean, p_late = probs.mean(-1), probs[:, -4:].mean(-1)
            cm_sum[:, mi * 2].index_add_(0, ra, p_mean); cm_sum[:, mi * 2].index_add_(0, rb, p_mean)
            cm_sum[:, mi * 2 + 1].index_add_(0, ra, p_late); cm_sum[:, mi * 2 + 1].index_add_(0, rb, p_late)
            ones = torch.ones_like(p_mean)
            cm_cnt[:, mi].index_add_(0, ra, ones); cm_cnt[:, mi].index_add_(0, rb, ones)

        ca_disp10 = sb_out["ca_disp10"]
        for rj, m in enumerate(RES_MODES):
            mi = len(PAIR_MODES) + rj
            xk = f"{m}_X"
            if xk not in batch or batch[xk].size(0) == 0:
                continue
            rid = batch[f"{m}_res"].long()
            p32 = probe_dict.get(f"{m}_probe32") if probe_dict is not None else None
            if p32 is not None and p32.size(0) != rid.size(0):
                p32 = None
            kn0, hr0 = self.res_heads[m].forward_pass1(batch[xk].to(dtype), h_res_dyn[rid], h_ca[rid], z_res[rid], res_inv[rid], ca_disp10[rid], p32, gear_meta)
            pass1_kn[m] = kn0; pass1_h[m] = hr0; pass1_rids[m] = rid
            probs = torch.sigmoid(kn0.detach()).to(dtype)
            p_mean, p_late = probs.mean(-1), probs[:, -4:].mean(-1)
            cm_sum[:, mi * 2].index_add_(0, rid, p_mean)
            cm_sum[:, mi * 2 + 1].index_add_(0, rid, p_late)
            cm_cnt[:, mi].index_add_(0, rid, torch.ones_like(p_mean))

        denom = cm_cnt.clamp(min=1.0).repeat_interleave(2, dim=-1)
        dh_ca = self.cross_attn(h_ca + self.cross_proj(cm_sum / denom), ca_pos) - h_ca
        preds = {}
        for m in PAIR_MODES:
            if m in pass1_kn:
                ra, rb = pass1_rids[m]
                preds[m] = {"knots": pass1_kn[m] + self.pair_heads[m].forward_refine(pass1_h[m], dh_ca[ra], dh_ca[rb])}
        for m in RES_MODES:
            if m in pass1_kn:
                rid = pass1_rids[m]
                preds[m] = {"knots": pass1_kn[m] + self.res_heads[m].forward_refine(pass1_h[m], dh_ca[rid])}

        return {"modes": preds, "shrimpback": sb_out, "pred_atom_inv": pred_atom_inv, "pred_res_inv": pred_res_inv}

    def forward(
        self, batch: dict, traj3d: dict | None = None, probe_dict: dict | None = None,
        gear_meta: torch.Tensor | None = None, lr_pairs: torch.Tensor | None = None,
    ) -> dict:
        trunk = self.encode_static_trunk(batch)
        return self.forward_from_trunk(batch, trunk, traj3d=traj3d, probe_dict=probe_dict, gear_meta=gear_meta, lr_pairs=lr_pairs)
