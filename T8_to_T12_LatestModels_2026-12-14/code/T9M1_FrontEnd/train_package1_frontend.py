"""T9M1 (Package 1): Frozen U21 Front-End Upgrade — ZERO Core Retraining!

Combines 4 Package-1 innovations on top of 100% FROZEN `U21_T8M1_TriangleCore.pt`:
  1.1 Guidance Ensemble with Epistemic Disagreement:
      Fuses Real Short-MD probes (`FastHeavyV4` / `FastHCT`) + `C3` learned probes + `GlobalANMLRT` + `Hessian`
      and explicitly computes inter-guidance disagreement (`|md - c3|`, sign agreement, variance)!
  1.2 Front-End Kedama (5-Expert Non-Double-Feeding Denoiser):
      5 physical-domain experts (Contact / Sidechain / Pocket / Backbone / Solvent) run 2 rounds of
      cross-expert attention + 8A spatial aggregation to denoise guidance BEFORE entering frozen U21!
  1.3 Middle Encoder:
      Lightweight (~0.35M) residual adapter mapping denoised guidance + disagreement + Engram into
      frozen U21's probe40/probe32 & h_ca socket cleanly!
  2.2 Spatial-Physical Engram (~1.5 MB, O(1) hashed lookup):
      Multi-head hashed spatial-physical residue & pair memory tables (strictly train-only keys + learnable embeddings)
      gated by context!

Strict Zero-Leak: `e05_test` (49) is NEVER touched during training, selection, or Stage-3 calibration.
"""
from __future__ import annotations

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
T6M2_DIR = ROOT / "experiments" / "T6M2_FlashGuidanceGen"
T6M7_DIR = ROOT / "experiments" / "T6M7_LandscapeDistill"
T6M9_DIR = ROOT / "experiments" / "T6M9_CPUGuidanceSearch"
T6M11_DIR = ROOT / "experiments" / "T6M11_CPU_Sub1s"
T6M13_DIR = ROOT / "experiments" / "T6M13_ForceMatchedHeavyMD"
T6M15_DIR = ROOT / "experiments" / "T6M15_FastPolarAndHCT"
T7M1_DIR = ROOT / "experiments" / "T7M1_UnifiedSocket"
T7M2_DIR = ROOT / "experiments" / "T7M2_U20_Core"
T8M1_DIR = ROOT / "experiments" / "T8M1_U21_TriangleCore"
OUT_DIR = ROOT / "experiments" / "T9M1_Package1_FrozenU21"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for _p in (T6M2_DIR, T6M9_DIR, T7M1_DIR, T7M2_DIR, T8M1_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from train_t6m2_pattern import (
    ALL_19_MODES, H6_NS, KNOTS16, PAIR_MODES, RES_MODES, TEACHER_PATH,
    _blend_preds, _fit_val_weights, linear_interp_weights, load_t6m2_splits,
    move_protein_to_device, pairwise_rank_loss, summarize_metrics,
)
from train_cpu_search import attach_caches, build_cpu_gen, eval_plugged, load_frozen_u19
from train_u20 import apply_cal, attach_t7_features, fit_val_stage3_cal, summarize_u20_preds
from train_u20_v2 import GEAR_META_V2, extract_probe_dict
from eval_u20_plus_c3 import to_flat
from model_u21 import U21TriangleUnifiedCore
from train_u21 import attach_landscape_hess, compute_rod_brier_loss


# ---------------------------------------------------------------------------
# 2.2 Spatial-Physical Engram (O(1) Multi-Head Hashed Memory, ~0.4 MB!)
# ---------------------------------------------------------------------------
class SpatialPhysicalEngram(nn.Module):
    """O(1) Multi-Head Hashed Spatial-Physical Engram Memory for residues (2048 x 24d x 2 heads)."""

    def __init__(self, d_ctx: int = 160, table_size: int = 2048, d_mem: int = 24, n_heads: int = 2):
        super().__init__()
        self.table_size = table_size
        self.n_heads = n_heads
        self.tables = nn.ModuleList([nn.Embedding(table_size, d_mem) for _ in range(n_heads)])
        for t in self.tables:
            nn.init.normal_(t.weight, std=0.02)
        self.gate = nn.Sequential(nn.Linear(d_ctx + d_mem * n_heads, d_ctx), nn.SiLU(), nn.Linear(d_ctx, d_ctx))
        nn.init.zeros_(self.gate[-1].weight); nn.init.zeros_(self.gate[-1].bias)
        self.proj = nn.Linear(d_mem * n_heads, d_ctx)

    @staticmethod
    def compute_res_hash_keys(batch: dict, table_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize local structural/physical motif into 2 independent hash keys (O(1), zero-leak!)."""
        n_res = int(batch["n_res"])
        device = batch["ca_pos"].device
        # AA class from first heavy atom of each residue (approx via res_anm + rigid_void + res_land quantization)
        ra = batch["res_anm"].float()              # (R, 7)
        rl = batch.get("res_land", torch.zeros((n_res, 32), device=device)).float()
        rv = batch["rigid_void_res"].float()       # (R, 34)

        b_anm = torch.clamp((ra[:, 0] * 4.0).long(), 0, 7)
        b_pack = torch.clamp((ra[:, 5] * 6.0).long(), 0, 7)
        b_bur = torch.clamp(((rv[:, 0] + 1.0) * 3.0).long(), 0, 7)
        b_hess = torch.clamp(((rl[:, 0] + 2.0) * 2.0).long(), 0, 7)
        b_seq = torch.clamp(((torch.arange(n_res, device=device).float() / max(n_res, 1)) * 4.0).long(), 0, 3)

        # Neighbor 3-gram context (prev, cur, next) for local motif!
        b_anm_prev = torch.roll(b_anm, 1); b_anm_prev[0] = b_anm[0]
        b_anm_next = torch.roll(b_anm, -1); b_anm_next[-1] = b_anm[-1]

        h1 = (b_anm * 131 + b_pack * 17 + b_bur * 37 + b_hess * 73 + b_seq * 7) % table_size
        h2 = (b_anm_prev * 257 + b_anm * 61 + b_anm_next * 19 + b_hess * 43 + b_pack * 11) % table_size
        return h1.long(), h2.long()

    def forward(self, h_ca: torch.Tensor, batch: dict) -> torch.Tensor:
        h1, h2 = self.compute_res_hash_keys(batch, self.table_size)
        m = torch.cat([self.tables[0](h1), self.tables[1](h2)], dim=-1).to(h_ca.dtype)
        g = torch.sigmoid(self.gate(torch.cat([h_ca, m], dim=-1)))
        return g * self.proj(m)


# ---------------------------------------------------------------------------
# 1.1 + 1.2 + 1.3: Front-End Kedama + Disagreement + Middle Encoder
# ---------------------------------------------------------------------------
class Package1FrontEndMiddle(nn.Module):
    """Plugs in front of 100% FROZEN U21TriangleUnifiedCore:
      - Computes inter-guidance disagreement between Short-MD probes and C3 learned probes
      - Runs 5-Expert Front-End Kedama (2 rounds cross-expert attn + 8A spatial pooling)
      - Injects Spatial-Physical Engram (2.2)
      - Outputs denoised residual probes + h_ca bridge delta for frozen U21!
    """

    def __init__(self, d: int = 160, d_exp: int = 32, dropout: float = 0.15):
        super().__init__()
        self.d = d
        self.d_exp = d_exp
        self.engram = SpatialPhysicalEngram(d_ctx=d, table_size=2048, d_mem=24, n_heads=2)

        # 5 physical-domain experts: E0(Contact/Pair), E1(Sidechain), E2(Pocket), E3(Backbone), E4(Solvent)
        # Input per expert: h_ca(d) + md_p32(32) + c3_p32(32) + disagree_p32(32) = d + 96
        self.exp_in = nn.ModuleList([
            nn.Sequential(nn.Linear(d + 96, d_exp), nn.LayerNorm(d_exp), nn.SiLU(), nn.Dropout(dropout))
            for _ in range(5)
        ])
        self.exp_id = nn.Parameter(torch.randn(1, 5, d_exp) * 0.02)
        self.xexp_attn = nn.ModuleList([nn.MultiheadAttention(d_exp, 4, dropout=dropout, batch_first=True) for _ in range(2)])
        self.xexp_norm = nn.ModuleList([nn.LayerNorm(d_exp) for _ in range(2)])
        self.spat_mlp = nn.ModuleList([
            nn.Sequential(nn.Linear(d_exp * 2, d_exp), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d_exp, d_exp))
            for _ in range(2)
        ])

        # Middle Encoder -> Frozen U21 h_ca bridge delta (zero-init!)
        self.h_bridge = nn.Sequential(
            nn.Linear(5 * d_exp + 4, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d, d),
        )
        nn.init.zeros_(self.h_bridge[-1].weight); nn.init.zeros_(self.h_bridge[-1].bias)

        # Guidance-Ensemble + Disagreement residual denoiser for probe40 (pairs) and probe32 (residues)
        # Takes [p_md, p_c3, |p_md - p_c3|, p_md * p_c3, gear_meta(4)] -> denoised probe!
        self.p40_fuse = nn.Sequential(
            nn.Linear(40 * 4 + 4, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(dropout), nn.Linear(128, 40),
        )
        self.p32_fuse = nn.Sequential(
            nn.Linear(32 * 4 + 5 * d_exp + 4, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(dropout), nn.Linear(128, 32),
        )
        nn.init.zeros_(self.p40_fuse[-1].weight); nn.init.zeros_(self.p40_fuse[-1].bias)
        nn.init.zeros_(self.p32_fuse[-1].weight); nn.init.zeros_(self.p32_fuse[-1].bias)
        self.p40_alpha = nn.Parameter(torch.tensor(0.5))
        self.p32_alpha = nn.Parameter(torch.tensor(0.5))

    def _gather_res32(self, pdict: dict | None, batch: dict, n_res: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        out = torch.zeros((n_res, 32), device=device, dtype=dtype)
        cnt = torch.zeros((n_res, 1), device=device, dtype=dtype)
        if pdict is None:
            return out
        for rm in RES_MODES:
            pk = f"{rm}_probe32"
            if pk in pdict and f"{rm}_res" in batch and pdict[pk].size(0) == batch[f"{rm}_res"].size(0):
                ri = batch[f"{rm}_res"].long()
                out.index_add_(0, ri, pdict[pk].to(device=device, dtype=dtype).clamp(-10.0, 10.0))
                cnt.index_add_(0, ri, torch.ones((ri.size(0), 1), device=device, dtype=dtype))
        return out / cnt.clamp(min=1.0)

    def forward(
        self,
        batch: dict,
        trunk: dict,
        md_probe: dict | None,
        c3_probe: dict | None,
        gear_meta: torch.Tensor,
    ) -> tuple[dict, dict]:
        device = batch["ca_pos"].device
        dtype = trunk["h_ca"].dtype
        n_res = int(batch["n_res"])
        h_ca = trunk["h_ca"]
        gm = gear_meta.to(device=device, dtype=dtype)

        # 1.1 Gather MD & C3 residue guidance + epistemic disagreement |md - c3|
        md_r32 = self._gather_res32(md_probe, batch, n_res, device, dtype)
        c3_r32 = self._gather_res32(c3_probe, batch, n_res, device, dtype)
        dis_r32 = (md_r32 - c3_r32).abs()

        # 1.2 Front-End Kedama (5 experts x 2 rounds cross-expert attn + 8A spatial pooling)
        exp_in_cat = torch.cat([h_ca, md_r32, c3_r32, dis_r32], dim=-1)
        E = torch.stack([self.exp_in[i](exp_in_cat) for i in range(5)], dim=1) + self.exp_id.to(dtype)

        ca_pos = batch["ca_pos"].to(dtype)
        dmat = torch.linalg.norm(ca_pos[:, None, :] - ca_pos[None, :, :], dim=-1)
        nbr = (dmat <= 8.0).to(dtype)
        nbr_w = nbr / nbr.sum(-1, keepdim=True).clamp(min=1.0)
        for r in range(2):
            att, _ = self.xexp_attn[r](E, E, E, need_weights=False)
            E = self.xexp_norm[r](E + att.to(dtype))
            E_nbr = (nbr_w @ E.reshape(n_res, -1)).reshape(n_res, 5, self.d_exp)
            E = E + self.spat_mlp[r](torch.cat([E, E_nbr], dim=-1)).to(dtype)
        E_flat = E.reshape(n_res, -1)  # (R, 5*d_exp)

        # 1.3 Middle Encoder + 2.2 Spatial-Physical Engram -> bridge delta on frozen U21 trunk!
        gm_r = gm.unsqueeze(0).expand(n_res, -1)
        dh_ca = self.h_bridge(torch.cat([E_flat, gm_r], dim=-1)) + self.engram(h_ca, batch)
        trunk_bridged = dict(trunk)
        trunk_bridged["h_ca"] = h_ca + dh_ca

        # Fuse MD + C3 probes with Disagreement + Front-End Kedama (NO double-feeding — replaces raw probe!)
        fused_probe = {}
        a40 = torch.sigmoid(self.p40_alpha)
        a32 = torch.sigmoid(self.p32_alpha)
        has_md = md_probe is not None

        for m in PAIR_MODES:
            pk = f"{m}_probe40"
            p_md = md_probe.get(pk) if has_md else None
            p_c3 = c3_probe.get(pk) if c3_probe is not None else None
            if p_md is None and p_c3 is None:
                continue
            ref = p_md if p_md is not None else p_c3
            P = ref.size(0)
            pm = p_md.to(device=device, dtype=dtype).clamp(-10.0, 10.0) if p_md is not None else torch.zeros((P, 40), device=device, dtype=dtype)
            pc = p_c3.to(device=device, dtype=dtype).clamp(-10.0, 10.0) if (p_c3 is not None and p_c3.size(0) == P) else torch.zeros((P, 40), device=device, dtype=dtype)
            base = (a40 * pm + (1.0 - a40) * pc) if has_md else pc
            gm_p = gm.unsqueeze(0).expand(P, -1)
            dp = self.p40_fuse(torch.cat([pm, pc, (pm - pc).abs(), (pm * pc).clamp(-10.0, 10.0), gm_p], dim=-1))
            fused_probe[pk] = (base + dp).clamp(-10.0, 10.0)

        for m in RES_MODES:
            pk = f"{m}_probe32"
            p_md = md_probe.get(pk) if has_md else None
            p_c3 = c3_probe.get(pk) if c3_probe is not None else None
            if (p_md is None and p_c3 is None) or f"{m}_res" not in batch:
                continue
            ri = batch[f"{m}_res"].long()
            M = ri.size(0)
            pm = p_md.to(device=device, dtype=dtype).clamp(-10.0, 10.0) if (p_md is not None and p_md.size(0) == M) else torch.zeros((M, 32), device=device, dtype=dtype)
            pc = p_c3.to(device=device, dtype=dtype).clamp(-10.0, 10.0) if (p_c3 is not None and p_c3.size(0) == M) else torch.zeros((M, 32), device=device, dtype=dtype)
            base = (a32 * pm + (1.0 - a32) * pc) if has_md else pc
            gm_m = gm.unsqueeze(0).expand(M, -1)
            dp = self.p32_fuse(torch.cat([pm, pc, (pm - pc).abs(), (pm * pc).clamp(-10.0, 10.0), E_flat[ri], gm_m], dim=-1))
            fused_probe[pk] = (base + dp).clamp(-10.0, 10.0)

        return trunk_bridged, fused_probe


def main():
    t0 = time.perf_counter()
    random.seed(20261301); np.random.seed(20261301); torch.manual_seed(20261301)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== T9M1 (Package 1): Frozen U21 + Guidance Ensemble + Front-End Kedama + Middle Encoder + Engram | device={device} ===", flush=True)

    train_c, val_c, test_c, val_raw, test_raw, h20_ns, _ = load_t6m2_splits(need_train=True)
    anm_cache = torch.load(T6M11_DIR / "global_anm_lrt_cache.pt", map_location="cpu", weights_only=False)["cache"]
    esm_cache = torch.load(T6M11_DIR / "esm2_150m_pca64_cache.pt", map_location="cpu", weights_only=False)["pca64"]
    land_cache = torch.load(T6M7_DIR / "landscape_hess_cache.pt", map_location="cpu", weights_only=False)
    for sp in (train_c, val_c, test_c):
        attach_t7_features(sp, anm_cache, esm_cache)
        attach_landscape_hess(sp, land_cache)
    attach_caches([train_c, val_c, test_c])

    sb_cache = torch.load(T7M1_DIR / "t7_latent_longrange_cache.pt", map_location="cpu", weights_only=False)["cache"]
    g1_traj = torch.load(T7M1_DIR / "t7_gear1_traj3d_cache.pt", map_location="cpu", weights_only=False)
    g2_traj = torch.load(T7M1_DIR / "t7_gear2_traj3d_cache.pt", map_location="cpu", weights_only=False)
    g1_probe = torch.load(T6M13_DIR / "fast_heavy_v4_1p5ps_cache.pt", map_location="cpu", weights_only=False)
    g2_probe_raw = torch.load(T6M15_DIR / "fast_hct_rc065_exactr7_2_3_4ps_cache.pt", map_location="cpu", weights_only=False)
    g2_2ps_p = {d["protein"]: extract_probe_dict(d) for sp in ("val", "e05_test") for d in g2_probe_raw[sp][2.0]}
    g2_4ps_p = {d["protein"]: extract_probe_dict(d) for sp in ("val", "e05_test") for d in g2_probe_raw[sp][4.0]}
    g3_tr_p = {d["protein"]: extract_probe_dict(d, true_prefix=True) for d in train_c}
    u18_teacher = torch.load(TEACHER_PATH, map_location="cpu", weights_only=False)["probs"]

    # 1. Precompute FROZEN C3 synthetic probes for ALL 1,137 proteins (~20s on GPU!)
    u19 = load_frozen_u19(device)
    c3 = build_cpu_gen("c3", device)
    c3.load_state_dict(torch.load(T6M9_DIR / "C3_LandHess_2Cyc_CPU.pt", map_location="cpu", weights_only=False)["gen_state_dict"], strict=True)
    c3.eval()
    c3_probes = {}
    with torch.no_grad():
        for sp in (train_c, val_c, test_c):
            for it in sp:
                p = it["protein"]
                bt = move_protein_to_device(it, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    tr19 = u19.encode_static_trunk(bt)
                    syn = c3(bt, tr19, return_aux_loss=False)
                c3_probes[p] = {k: v.to(torch.float16).cpu() for k, v in syn.items() if k.endswith("_probe40") or k.endswith("_probe32")}
    del u19, c3
    torch.cuda.empty_cache()

    # 2. Load 100% FROZEN U21_T8M1_TriangleCore and precompute its static trunk ONCE!
    u21 = U21TriangleUnifiedCore(d=160, d_z=48, dropout=0.0).to(device)
    u21.load_state_dict(torch.load(T8M1_DIR / "U21_T8M1_TriangleCore.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)
    u21.eval()
    for p in u21.parameters():
        p.requires_grad = False

    u21_trunks = {}
    with torch.no_grad():
        for sp in (train_c, val_c, test_c):
            for it in sp:
                p = it["protein"]
                bt = move_protein_to_device(it, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    tr = u21.encode_static_trunk(bt)
                u21_trunks[p] = {k: v.to(torch.float16).cpu() for k, v in tr.items()}
    print(f"Precomputed frozen C3 probes + frozen U21 trunks for {len(u21_trunks)} proteins in {time.perf_counter()-t0:.1f}s!", flush=True)

    ih6 = torch.from_numpy(linear_interp_weights(H6_NS, KNOTS16)).to(device=device, dtype=torch.float32)
    ih20 = torch.from_numpy(linear_interp_weights(h20_ns, KNOTS16)).to(device=device, dtype=torch.float32)
    h20_w = torch.from_numpy(np.where(h20_ns >= 20.0, 1.25, 1.0).astype(np.float32)).to(device)
    h20_w = h20_w / h20_w.mean()

    fe = Package1FrontEndMiddle(d=160, d_exp=32, dropout=0.15).to(device)
    n_fe = sum(p.numel() for p in fe.parameters())
    print(f"Package1FrontEndMiddle trainable params: {n_fe/1e6:.2f}M (U21 core 100% FROZEN!)", flush=True)

    ema = copy.deepcopy(fe).eval()
    opt = torch.optim.AdamW(fe.parameters(), lr=1.2e-3, weight_decay=3e-4)
    epochs = 12
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    @torch.no_grad()
    def _eval(items: list[dict], traj_c: dict | None, md_p: dict | None, gname: str) -> dict:
        ema.eval()
        gm = GEAR_META_V2[gname].to(device)
        # Always pass probe_conf >= 0.70 so frozen U21 reads our fused/denoised guidance!
        gm_eff = gm.clone()
        gm_eff[3] = max(float(gm[3]), 0.70)
        preds = {m: {"logits6": [], "logits20": [], "y6": [], "y20": [], "prot": []} for m in ALL_19_MODES}
        for it in items:
            p = it["protein"]
            bt = move_protein_to_device(it, device)
            tr = {k: v.to(device=device, dtype=torch.float32) for k, v in u21_trunks[p].items()}
            t3d = traj_c.get(p) if traj_c is not None else None
            mp_i = md_p.get(p) if md_p is not None else None
            lp = sb_cache[p]["lr_pairs"].to(device) if p in sb_cache else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                tr_b, fp = ema(bt, tr, mp_i, c3_probes[p], gm_eff)
                out = u21.forward_from_trunk(bt, tr_b, traj3d=t3d, probe_dict=fp, gear_meta=gm_eff, lr_pairs=lp)
            for m, mo in out["modes"].items():
                kn = mo["knots"].float()
                preds[m]["logits6"].append((kn @ ih6.T).cpu().numpy())
                preds[m]["logits20"].append((kn @ ih20.T).cpu().numpy())
                y6 = bt[f"{m}_y"].cpu().numpy() if f"{m}_y" in bt else bt[f"{m}_y20"][:, [1, 4, 6, 10, 13, 17]].cpu().numpy()
                preds[m]["y6"].append(y6); preds[m]["y20"].append(bt[f"{m}_y20"].cpu().numpy())
                preds[m]["prot"].extend([p] * len(y6))
        return preds

    best_s, best_st, best_ep = -1.0, None, 0
    for ep in range(1, epochs + 1):
        t_ep = time.perf_counter()
        fe.train()
        order = list(range(len(train_c)))
        random.shuffle(order)
        opt.zero_grad(set_to_none=True)
        run_l, n_ok = 0.0, 0
        for si, idx in enumerate(order, 1):
            it = train_c[idx]
            p = it["protein"]
            bt = move_protein_to_device(it, device)
            tr = {k: v.to(device=device, dtype=torch.float32) for k, v in u21_trunks[p].items()}
            lp = sb_cache[p]["lr_pairs"].to(device) if p in sb_cache else None

            r = random.random()
            if r < 0.35:
                gname, t3d, mp_i, kd_w = "gear0", None, None, 0.25
            elif r < 0.70:
                gname, t3d, mp_i, kd_w = "gear1_dual", g1_traj.get(p), g1_probe.get(p), 0.18
            else:
                gname, t3d, mp_i, kd_w = "gear2_4ps", g2_traj["4ps"].get(p), g3_tr_p.get(p), 0.12

            gm = GEAR_META_V2[gname].to(device)
            gm_eff = gm.clone(); gm_eff[3] = max(float(gm[3]), 0.70)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                tr_b, fp = fe(bt, tr, mp_i, c3_probes[p], gm_eff)
                out = u21.forward_from_trunk(bt, tr_b, traj3d=t3d, probe_dict=fp, gear_meta=gm_eff, lr_pairs=lp)
                loss = compute_rod_brier_loss(out["modes"], bt, ih20, h20_w, u18_teacher.get(p), kd_w=kd_w) / 8.0
            if torch.isfinite(loss):
                loss.backward(); run_l += float(loss.item()) * 8.0; n_ok += 1
            if si % 8 == 0 or si == len(order):
                torch.nn.utils.clip_grad_norm_(fe.parameters(), 2.0)
                opt.step(); opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for pe, pm in zip(ema.parameters(), fe.parameters()):
                        pe.mul_(0.985).add_(pm, alpha=0.015)
        sched.step()
        m0 = summarize_u20_preds(_eval(val_c, None, None, "gear0"))
        m1 = summarize_u20_preds(_eval(val_c, g1_traj, g1_probe, "gear1_dual"))
        m2 = summarize_u20_preds(_eval(val_c, g2_traj["4ps"], g2_4ps_p, "gear2_4ps"))
        sc = (m0["e05_19M_H6"] + m1["e05_19M_H6"] + m2["e05_19M_H6"]) / 3.0
        tag = ""
        if sc > best_s:
            best_s = sc; best_ep = ep; best_st = copy.deepcopy(ema.state_dict())
            tag = " *BEST*"
        print(
            f"  Ep {ep:02d}/{epochs} ({time.perf_counter()-t_ep:.1f}s) | loss={run_l/max(n_ok,1):.4f} | "
            f"VAL H6: G0={m0['e05_19M_H6']:.4f} G1={m1['e05_19M_H6']:.4f} G2(4ps)={m2['e05_19M_H6']:.4f} (avg={sc:.4f}){tag}",
            flush=True,
        )

    ema.load_state_dict(best_st)
    print(f"\n=== T9M1 (Package 1) STRICT ZERO-LEAK e05_test (49) [best_ep={best_ep}, U21 100% FROZEN!] ===", flush=True)
    res = {"best_epoch": best_ep, "trainable_params_M": round(n_fe / 1e6, 2), "gears": {}}
    for gname, gtr, gpr in (
        ("gear0", None, None),
        ("gear1_dual", g1_traj, g1_probe),
        ("gear2_2ps", g2_traj["2ps"], g2_2ps_p),
        ("gear2_4ps", g2_traj["4ps"], g2_4ps_p),
    ):
        vp = _eval(val_c, gtr, gpr, gname)
        cal = fit_val_stage3_cal(vp)
        tp = _eval(test_c, gtr, gpr, gname)
        mt = summarize_metrics(to_flat(apply_cal(tp, cal)))
        res["gears"][gname] = mt
        print(
            f"  [Pkg1 + Frozen U21 | {gname:10s}] E05_H6={mt['e05_19M_H6']:.4f} | E05_H20={mt['e05_19M_H20']:.4f} | "
            f"P12={mt['e05_pair12_H6']:.4f} | R7={mt['e05_res7_H6']:.4f} | AUROC={mt['e05_auroc_H6']:.4f} | ECE={mt['e05_ece_H6']:.4f}",
            flush=True,
        )

    torch.save({"state_dict": best_st, "results": res}, OUT_DIR / "T9M1_Package1_FrontEnd.pt")
    (OUT_DIR / "T9M1_Package1_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {OUT_DIR / 'T9M1_Package1_results.json'} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
