"""T11M2: Res-7 Causal Phenomenon-Graph Meta-Refiner (3.4 Phenomenon Graph + 3.5 Pocket-Supernode + 1D Temporal Conv)!

Why T11M2?
  - T11M1 proved that multi-shell collective features + Pocket-Supernodes crush `sasa_expose` (0.5536 solo, +1.2pt over
    the entire 4-core ensemble!) and pushed 19M H6 to 0.5953 (Res-7 = 0.5334).
  - However, T11M1 lacked the 16-knot causal Pair-12(t) breaking/forming trajectories that drive `pocket_open` / `pocket_close`.
  - T11M2 (~0.35M params, heavily regularized) combines:
      1. 16-knot predicted Pair-12(t) trajectories (hb/ct/hp/ca/sb/ar diss & form) pooled over incident + 8.5A rim + 14A lid!
      2. Multi-core Res-7(t) logits + inter-core epistemic disagreement (mean, std, max-min) across 5 diverse cores (U27, U25, U21_1, U18, T11M1)!
      3. 3D cavity/physics context (rigid_void_res, res_land, esm650_cstats, ctx) + Hierarchical Pocket-Supernode Attention!
      4. Zero-init residual 1D Temporal Conv refining the 5-core Res-7 ensemble logits!

Strict Zero-Leak:
  - Trains ONLY on `train` (1,060) with heavy logit noise (std=0.28) + 20% core dropout to prevent memorizing train logits.
  - Selects best epoch & Stage-3 calibration STRICTLY on `val` (28).
  - Evaluated strictly once on `e05_test` (49)!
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
T5M4_DIR = ROOT / "experiments" / "T5M4_ScaleATLAS"
T6M1_DIR = ROOT / "experiments" / "T6M1_WorldModel"
T6M2_DIR = ROOT / "experiments" / "T6M2_FlashGuidanceGen"
T6M7_DIR = ROOT / "experiments" / "T6M7_LandscapeDistill"
T6M11_DIR = ROOT / "experiments" / "T6M11_CPU_Sub1s"
T7M1_DIR = ROOT / "experiments" / "T7M1_UnifiedSocket"
T7M2_DIR = ROOT / "experiments" / "T7M2_U20_Core"
T8M1_DIR = ROOT / "experiments" / "T8M1_U21_TriangleCore"
T10M2_DIR = ROOT / "experiments" / "T10M2_SuperEnsemble"
T10M3_DIR = ROOT / "experiments" / "T10M3_U24_EvoTriKedama"
T10M4_DIR = ROOT / "experiments" / "T10M4_ESM650M_U25"
T10M6_DIR = ROOT / "experiments" / "T10M6_U26_FullScratch_Evo650M"
T10M7_DIR = ROOT / "experiments" / "T10M7_GBDTv2_SuperEns"
T10M8_DIR = ROOT / "experiments" / "T10M8_U27_Wide192_FullWM"
T11M1_DIR = ROOT / "experiments" / "T11M1_Res7_Specialist"
OUT_DIR = ROOT / "experiments" / "T11M2_Res7_CausalGraph"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for _p in (T5M4_DIR, T6M1_DIR, T6M2_DIR, T7M1_DIR, T7M2_DIR, T8M1_DIR, T10M2_DIR, T10M3_DIR, T10M4_DIR, T10M6_DIR, T10M8_DIR, T11M1_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from train_t6m2_pattern import (
    ALL_19_MODES, H6_NS, KNOTS16, PAIR_MODES, RES_MODES, U18_CKPT,
    linear_interp_weights, load_t6m2_splits, move_protein_to_device, pairwise_rank_loss, summarize_metrics,
)
from run_t6_evolution import MolCastaT6Evo, N_KNOTS
from train_u20 import apply_cal, attach_t7_features, fit_val_stage3_cal
from train_u20_v2 import GEAR_META_V2, extract_probe_dict
from model_u21 import U21TriangleUnifiedCore
from train_u21 import attach_landscape_hess
from eval_t10m2_super import _blend_probs
from train_u24 import restore_train_probes
from model_u25 import U25CtxEvo650MCore
from train_u25 import attach_esm650m, extract_ctx_dict
from train_u26 import attach_all_to_raw
from train_u27 import U27Wide192FullWM
from train_t11m1_res7 import (
    HierarchicalPocketSupernodeBlock, RES7_LOSS_W, Res7PocketSupernodeNet,
    summarize_res7_only, to_flat_res7,
)

CORE_PAIR_CAUSAL = ("hb_diss", "ct_diss", "hp_diss", "ca_diss", "hb_form", "ct_form", "hp_form", "ca_form")


@torch.no_grad()
def extract_16knot_cache(
    items_raw: list[dict], items_clean: list[dict], sb_cache: dict, device: torch.device, is_train: bool, cache_path: Path
) -> dict:
    """Extract 16-knot logits for Pair-8 (from U27) and Res-7 (from U27, U25, U21_1, U18, T11M1) per protein."""
    if cache_path.exists():
        print(f"Loaded cached 16-knot features from {cache_path}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    print(f"Extracting 16-knot causal features ({len(items_raw)} prots, is_train={is_train})...", flush=True)
    t0 = time.perf_counter()
    ck18 = torch.load(U18_CKPT, map_location="cpu", weights_only=False)
    sd18 = ck18["state_dict"]
    u18 = MolCastaT6Evo(hidden_dim=int(ck18.get("hidden_dim", 160)), d_pvec=int(ck18.get("d_pvec", 16)), dropout=0.0,
                        bidir_latent=any(k.startswith("latent_to_pair.") for k in sd18),
                        multiscale_allosteric=any(k.startswith("allosteric_attn.") for k in sd18)).to(device).eval()
    u18.load_state_dict(sd18, strict=True)

    u21 = U21TriangleUnifiedCore(d=160, d_z=48, dropout=0.0).to(device).eval()
    u21.load_state_dict(torch.load(T8M1_DIR / "U21_T8M1_TriangleCore.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)
    u25 = U25CtxEvo650MCore(d=160, d_z=48, dropout=0.0).to(device).eval()
    u25.load_state_dict(torch.load(T10M4_DIR / "U25_T10M4_CtxEvo650M.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)
    u27 = U27Wide192FullWM(hidden_dim=192, d_pvec=16, d_z=48, dropout=0.0).to(device).eval()
    u27.load_state_dict(torch.load(T10M8_DIR / "U27_T10M8_Wide192_FullWM.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)
    t11 = Res7PocketSupernodeNet(d=192, d_z=48, dropout=0.0).to(device).eval()
    t11.load_state_dict(torch.load(T11M1_DIR / "T11M1_Res7_PocketSupernode.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)

    cmap_clean = {d["protein"]: d for d in items_clean}
    gm3 = GEAR_META_V2["gear3_gbn2"].to(device)
    out_cache = {}

    for it_r in items_raw:
        p = it_r["protein"]
        it_c = cmap_clean[p]
        bt_r = move_protein_to_device(it_r, device)
        bt_c = move_protein_to_device(it_c, device)
        lp = sb_cache[p]["lr_pairs"].to(device) if p in sb_cache else None
        pd = extract_probe_dict(it_r, true_prefix=False)
        cd = extract_ctx_dict(it_r, true_prefix=False)
        n_res = int(it_r["n_res"])
        r_idx = bt_r["heavy_res_idx"].long().clamp(0, n_res - 1)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            o18 = u18.forward_protein(bt_r, apply_stage3=True)
            o21 = u21(bt_c, None, pd, gm3, lp)["modes"]
            o25 = u25(bt_c, None, pd, cd, gm3, lp, trm_steps=2)["modes"]
            o27 = u27.forward_protein(bt_r, apply_stage3=True)
            o11 = t11(bt_r, trm_steps=2)["modes"]

        # Pool 8 core Pair-12 16-knot curves (from 0.5*U27 + 0.5*U25!) per residue (mean + max -> 16 channels x 16 knots)
        pair_res_ch = []
        for pm in CORE_PAIR_CAUSAL:
            s_sum = torch.zeros((n_res, N_KNOTS), device=device, dtype=torch.float32)
            s_cnt = torch.zeros((n_res, 1), device=device, dtype=torch.float32)
            s_max = torch.zeros((n_res, N_KNOTS), device=device, dtype=torch.float32)
            if pm in o27 and o27[pm]["knots"].size(0) > 0:
                pr = 0.5 * torch.sigmoid(o27[pm]["knots"].float()) + 0.5 * torch.sigmoid(o25[pm]["knots"].float())
                if pm.startswith("hb"):
                    ph = bt_r[f"{pm}_pair_heavy"].long(); ra, rb = r_idx[ph[:, 0]], r_idx[ph[:, 1]]
                else:
                    pp = bt_r[f"{pm}_pair"].long(); ra, rb = pp[:, 0], pp[:, 1]
                ones = torch.ones((pr.size(0), 1), device=device, dtype=torch.float32)
                s_sum.index_add_(0, ra, pr); s_sum.index_add_(0, rb, pr)
                s_cnt.index_add_(0, ra, ones); s_cnt.index_add_(0, rb, ones)
                s_max.scatter_reduce_(0, ra.unsqueeze(-1).expand(-1, N_KNOTS), pr, reduce="amax", include_self=True)
                s_max.scatter_reduce_(0, rb.unsqueeze(-1).expand(-1, N_KNOTS), pr, reduce="amax", include_self=True)
            pair_res_ch.append(s_sum / s_cnt.clamp(min=1.0))
            pair_res_ch.append(s_max)
        pair_t = torch.stack(pair_res_ch, dim=1)  # (R, 16, 16)

        # Collect 5-core Res-7 16-knot logits -> (R, 7, 5, 16)
        r7_logits = torch.zeros((n_res, len(RES_MODES), 5, N_KNOTS), device=device, dtype=torch.float32)
        for rj, rm in enumerate(RES_MODES):
            if rm not in o27 or o27[rm]["knots"].size(0) == 0: continue
            rid = bt_r[f"{rm}_res"].long()
            r7_logits[rid, rj, 0] = o27[rm]["knots"].float()
            r7_logits[rid, rj, 1] = o25[rm]["knots"].float()
            r7_logits[rid, rj, 2] = o21[rm]["knots"].float()
            r7_logits[rid, rj, 3] = o18[rm]["knots"].float()
            r7_logits[rid, rj, 4] = o11[rm]["knots"].float()

        out_cache[p] = {
            "pair_t": pair_t.cpu().to(torch.float16),        # (R, 16, 16)
            "r7_logits": r7_logits.cpu().to(torch.float16),  # (R, 7, 5, 16)
        }

    del u18, u21, u25, u27, t11
    torch.cuda.empty_cache()
    torch.save(out_cache, cache_path)
    print(f"Saved {cache_path} ({len(out_cache)} prots) in {time.perf_counter()-t0:.1f}s!", flush=True)
    return out_cache


class Res7CausalGraphRefiner(nn.Module):
    """Lightweight (~0.38M) 3.4 Phenomenon-Graph + 3.5 Pocket-Supernode + 1D Temporal Conv Meta-Refiner for Res-7!"""

    BASE_W = [0.30, 0.21, 0.21, 0.13, 0.15]  # U27, U25, U21_1, U18, T11M1

    def __init__(self, d: int = 96, dropout: float = 0.25):
        super().__init__()
        self.register_buffer("base_w", torch.tensor(self.BASE_W, dtype=torch.float32))
        # Temporal input per residue: 16 pair_t + 16 nbr8(pair_t) + 7 r7_mean_p + 7 r7_std_p + 7 nbr8(r7_mean_p) = 53 ch x 16 knots!
        self.t_conv = nn.Sequential(
            nn.Conv1d(53, d, kernel_size=3, padding=1),
            nn.GroupNorm(8, d), nn.SiLU(), nn.Dropout(dropout),
            nn.Conv1d(d, d, kernel_size=3, padding=1),
            nn.GroupNorm(8, d), nn.SiLU(),
        )
        # Static cavity/physics context: rigid_void(34) + res_land(32) + esm_cstats(6) + res_anm(7) = 79 -> d
        self.stat_proj = nn.Sequential(nn.Linear(79, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dropout))
        # 3.5 Pocket-Supernode Block (M=12 supernodes) over temporal-pooled residue states!
        self.pocket_sup = HierarchicalPocketSupernodeBlock(d=d, n_super=12, n_heads=4, dropout=dropout)

        # Per-mode zero-init residual temporal conv decoder!
        self.mode_dec = nn.ModuleDict()
        for rm in RES_MODES:
            dec = nn.Sequential(
                nn.Conv1d(d * 2 + 5 + 9, 64, kernel_size=3, padding=1),
                nn.SiLU(), nn.Dropout(dropout),
                nn.Conv1d(64, 1, kernel_size=1),
            )
            nn.init.zeros_(dec[-1].weight); nn.init.zeros_(dec[-1].bias)
            self.mode_dec[rm] = dec

    def forward(self, bt: dict, pair_t: torch.Tensor, r7_logits: torch.Tensor, training: bool = False) -> dict:
        device = pair_t.device
        n_res = int(bt["n_res"])
        ca_pos = bt["ca_pos"].float()
        pt = pair_t.float()      # (R, 16, 16)
        rl = r7_logits.float()   # (R, 7, 5, 16)

        if training:
            # Heavy noise + random core dropout prevents memorizing train-set base logits!
            rl = rl + torch.randn_like(rl) * 0.28
            pt = (pt + torch.randn_like(pt) * 0.04).clamp(0.0, 1.0)
            drop_m = (torch.rand((1, 1, 5, 1), device=device) > 0.15).float()
            if drop_m.sum() == 0: drop_m[0, 0, 0, 0] = 1.0
            w_eff = (self.base_w.view(1, 1, 5, 1) * drop_m)
            w_eff = w_eff / w_eff.sum(dim=2, keepdim=True).clamp(min=1e-4)
        else:
            w_eff = self.base_w.view(1, 1, 5, 1)

        probs_5 = torch.sigmoid(rl)                                  # (R, 7, 5, 16)
        p_base = (probs_5 * w_eff).sum(dim=2).clamp(1e-5, 1.0 - 1e-5)  # (R, 7, 16)
        l_base = torch.logit(p_base)                                 # (R, 7, 16)
        p_std = probs_5.std(dim=2)                                   # (R, 7, 16) epistemic disagreement!

        # 8.5A spatial neighborhood pooling of causal pair_t & r7_mean_p!
        dmat = torch.linalg.norm(ca_pos[:, None, :] - ca_pos[None, :, :], dim=-1)
        m8 = ((dmat > 0.1) & (dmat <= 8.5)).float()
        w8 = m8 / m8.sum(-1, keepdim=True).clamp(min=1.0)
        nbr_pt = torch.einsum("ij,jck->ick", w8, pt)                 # (R, 16, 16)
        nbr_r7 = torch.einsum("ij,jck->ick", w8, p_base)             # (R, 7, 16)

        t_in = torch.cat([pt, nbr_pt, p_base, p_std, nbr_r7], dim=1)  # (R, 53, 16)
        h_t = self.t_conv(t_in)                                       # (R, d, 16)

        s_feat = torch.cat([
            bt["rigid_void_res"].float(), bt["res_land"].float(),
            bt["esm650_cstats"].float(), bt["res_anm"].float(),
        ], dim=-1)
        h_s = self.pocket_sup(self.stat_proj(s_feat) + h_t.mean(dim=-1), ca_pos)  # (R, d)
        h_s_exp = h_s.unsqueeze(-1).expand(-1, -1, N_KNOTS)                       # (R, d, 16)

        out = {}
        for rj, rm in enumerate(RES_MODES):
            xk = f"{rm}_X"
            if xk not in bt or bt[xk].size(0) == 0: continue
            rid = bt[f"{rm}_res"].long()
            ctx = bt[f"{rm}_ctx"].float().clamp(-10.0, 10.0).unsqueeze(-1).expand(-1, -1, N_KNOTS)  # (M, 9, 16)
            dec_in = torch.cat([h_t[rid], h_s_exp[rid], probs_5[rid, rj], ctx], dim=1)              # (M, 2d+5+9, 16)
            delta = self.mode_dec[rm](dec_in).squeeze(1).clamp(-1.5, 1.5)                           # (M, 16)
            out[rm] = {"knots": l_base[rid, rj] + delta}
        return out


@torch.no_grad()
def eval_meta(model: Res7CausalGraphRefiner, items: list[dict], kcache: dict, ih6: torch.Tensor, ih20: torch.Tensor, device: torch.device) -> dict:
    model.eval()
    preds = {m: {"logits6": [], "logits20": [], "y6": [], "y20": [], "prot": []} for m in ALL_19_MODES}
    for it in items:
        p = it["protein"]
        bt = move_protein_to_device(it, device)
        kc = kcache[p]
        out = model(bt, kc["pair_t"].to(device), kc["r7_logits"].to(device), training=False)
        for rm, mp in out.items():
            kn = mp["knots"].float()
            preds[rm]["logits6"].append((kn @ ih6.T).cpu().numpy())
            preds[rm]["logits20"].append((kn @ ih20.T).cpu().numpy())
            y6 = bt[f"{rm}_y"].cpu().numpy() if f"{rm}_y" in bt else bt[f"{rm}_y20"][:, [1, 4, 6, 10, 13, 17]].cpu().numpy()
            preds[rm]["y6"].append(y6); preds[rm]["y20"].append(bt[f"{rm}_y20"].cpu().numpy())
            preds[rm]["prot"].extend([p] * len(y6))
    return preds


def main():
    t0 = time.perf_counter()
    random.seed(20261502); np.random.seed(20261502); torch.manual_seed(20261502)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== T11M2 Res-7 Causal Phenomenon-Graph Meta-Refiner | device={device} ===", flush=True)

    train_c, val_c, test_c, val_raw, test_raw, h20_ns, _ = load_t6m2_splits(need_train=True)
    anm_cache = torch.load(T6M11_DIR / "global_anm_lrt_cache.pt", map_location="cpu", weights_only=False)["cache"]
    esm150_cache = torch.load(T6M11_DIR / "esm2_150m_pca64_cache.pt", map_location="cpu", weights_only=False)["pca64"]
    land_cache = torch.load(T6M7_DIR / "landscape_hess_cache.pt", map_location="cpu", weights_only=False)
    esm650_d = torch.load(T10M4_DIR / "esm2_650m_1d2d_cache.pt", map_location="cpu", weights_only=False)
    for sp in (train_c, val_c, test_c):
        attach_t7_features(sp, anm_cache, esm150_cache)
        attach_landscape_hess(sp, land_cache)
        attach_esm650m(sp, esm650_d)
    restore_train_probes(train_c)
    attach_all_to_raw(val_raw, val_c)
    attach_all_to_raw(test_raw, test_c)
    sb_cache = torch.load(T7M1_DIR / "t7_latent_longrange_cache.pt", map_location="cpu", weights_only=False)["cache"]

    k_tr = extract_16knot_cache(train_c, train_c, sb_cache, device, True, OUT_DIR / "k16_causal_train.pt")
    k_va = extract_16knot_cache(val_raw, val_c, sb_cache, device, False, OUT_DIR / "k16_causal_val.pt")
    k_te = extract_16knot_cache(test_raw, test_c, sb_cache, device, False, OUT_DIR / "k16_causal_test.pt")

    ih6 = torch.from_numpy(linear_interp_weights(H6_NS, KNOTS16)).to(device=device, dtype=torch.float32)
    ih20 = torch.from_numpy(linear_interp_weights(h20_ns, KNOTS16)).to(device=device, dtype=torch.float32)
    h20_w = torch.from_numpy(np.where(h20_ns >= 20.0, 1.25, 1.0).astype(np.float32)).to(device)
    h20_w = h20_w / h20_w.mean()

    model = Res7CausalGraphRefiner(d=96, dropout=0.25).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Res7CausalGraphRefiner params: {n_params/1e6:.2f}M", flush=True)

    # Check Ep 0 (pure 5-core Res-7 baseline before any meta refinement!)
    vp0 = eval_meta(model, val_raw, k_va, ih6, ih20, device)
    m0 = summarize_res7_only(to_flat_res7(vp0))
    best_score = 0.70 * m0["res7_H6"] + 0.30 * m0["res7_H20"]
    best_state, best_ep = copy.deepcopy(model.state_dict()), 0
    print(f"Ep 00 (5-Core init) | VAL Res-7: H6={m0['res7_H6']:.4f} H20={m0['res7_H20']:.4f}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=2e-3)
    epochs = 12
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    ema = copy.deepcopy(model).eval()

    for ep in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        order = list(range(len(train_c)))
        random.shuffle(order)
        opt.zero_grad(set_to_none=True)
        run_l, n_s = 0.0, 0
        for si, idx in enumerate(order, 1):
            it = train_c[idx]; p = it["protein"]
            bt = move_protein_to_device(it, device)
            kc = k_tr[p]
            out = model(bt, kc["pair_t"].to(device), kc["r7_logits"].to(device), training=True)
            loss_m = torch.zeros((), device=device); ws = 0.0
            for rm, mp in out.items():
                y20 = bt[f"{rm}_y20"].float()
                if y20.size(0) == 0: continue
                l20 = mp["knots"].float() @ ih20.T
                p20sk = f"{rm}_p20s"
                tgt = 0.5 * y20 + 0.5 * bt[p20sk].float().clamp(0.0, 1.0) if (p20sk in bt and bt[p20sk].shape == y20.shape) else y20
                lm = (F.binary_cross_entropy_with_logits(l20, tgt, reduction="none") * h20_w.unsqueeze(0)).mean()
                lm = lm + 0.15 * (((torch.sigmoid(l20) - tgt) ** 2) * h20_w.unsqueeze(0)).mean()
                if y20.size(0) >= 8:
                    lm = lm + 0.25 * pairwise_rank_loss(l20, y20)
                w = RES7_LOSS_W.get(rm, 1.0)
                loss_m = loss_m + w * lm; ws += w
            loss = (loss_m / max(ws, 1.0)) / 8.0
            if torch.isfinite(loss):
                loss.backward(); run_l += float(loss.item() * 8.0); n_s += 1
            if si % 8 == 0 or si == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step(); opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for pe, pm_ in zip(ema.parameters(), model.parameters()):
                        pe.mul_(0.985).add_(pm_, alpha=0.015)
        sched.step()
        vp = eval_meta(ema, val_raw, k_va, ih6, ih20, device)
        mv = summarize_res7_only(to_flat_res7(vp))
        sc = 0.70 * mv["res7_H6"] + 0.30 * mv["res7_H20"]
        tag = ""
        if sc > best_score:
            best_score = sc; best_ep = ep; best_state = copy.deepcopy(ema.state_dict())
            tag = " *BEST*"
        print(
            f"Ep {ep:02d}/{epochs} ({time.perf_counter()-t_ep:.1f}s) | loss={run_l/max(n_s,1):.4f} | "
            f"VAL Res-7: H6={mv['res7_H6']:.4f} H20={mv['res7_H20']:.4f} "
            f"(p_open={mv['modes_H6']['pocket_open']:.4f} s_bury={mv['modes_H6']['sasa_bury']:.4f} p_close={mv['modes_H6']['pocket_close']:.4f}){tag}",
            flush=True,
        )

    ema.load_state_dict(best_state)
    vp_f = eval_meta(ema, val_raw, k_va, ih6, ih20, device)
    cal = fit_val_stage3_cal(vp_f)
    tp_f = eval_meta(ema, test_raw, k_te, ih6, ih20, device)
    t_r7 = to_flat_res7(apply_cal(tp_f, cal))
    mr7 = summarize_res7_only(t_r7)
    print(f"\n=== FINAL STRICT ZERO-LEAK e05_test (49) [best_ep={best_ep}] ===", flush=True)
    print(f"  [T11M2 CausalGraph Res-7] H6={mr7['res7_H6']:.4f} H20={mr7['res7_H20']:.4f} | { {k: round(v, 4) for k, v in mr7['modes_H6'].items()} }", flush=True)

    # Combine T11M2 Res-7 with our 0.6315 Pair-12 Flagship!
    vt = torch.load(T10M7_DIR / "all_flagship_vt_preds.pt", map_location="cpu", weights_only=False)
    te = vt["test"]
    base_te = _blend_probs([te["u27"], te["u25"], te["u21_1"], te["u18"]], [0.35, 0.25, 0.25, 0.15])
    t11m1_te = torch.load(T11M1_DIR / "t11m1_res7_vt_preds.pt", map_location="cpu", weights_only=False)["test_k2"]

    ens = {}
    for label, w_m2 in [("T11M2_only_R7", 1.0), ("Blend_0.5_Base5_0.5_T11M2", 0.50), ("Blend_0.7_Base5_0.3_T11M2", 0.30)]:
        full = {}
        for m in ALL_19_MODES:
            if m in RES_MODES:
                p_b = 0.85 * (1.0 / (1.0 + np.exp(-np.clip(base_te[m]["logits6"], -25, 25)))) + 0.15 * (1.0 / (1.0 + np.exp(-np.clip(t11m1_te[m]["logits6"], -25, 25))))
                p_m = 1.0 / (1.0 + np.exp(-np.clip(t_r7[m]["logits6"], -25, 25)))
                p6 = np.clip((1.0 - w_m2) * p_b + w_m2 * p_m, 1e-6, 1.0 - 1e-6)
                p20_b = 0.85 * (1.0 / (1.0 + np.exp(-np.clip(base_te[m]["logits20"], -25, 25)))) + 0.15 * (1.0 / (1.0 + np.exp(-np.clip(t11m1_te[m]["logits20"], -25, 25))))
                p20_m = 1.0 / (1.0 + np.exp(-np.clip(t_r7[m]["logits20"], -25, 25)))
                p20 = np.clip((1.0 - w_m2) * p20_b + w_m2 * p20_m, 1e-6, 1.0 - 1e-6)
                full[m] = {
                    "logits6": np.log(p6 / (1.0 - p6)).astype(np.float32),
                    "logits20": np.log(p20 / (1.0 - p20)).astype(np.float32),
                    "y6": base_te[m]["y6"], "y20": base_te[m]["y20"], "prot": base_te[m]["prot"],
                }
            else:
                full[m] = base_te[m]
        mf = summarize_metrics(full)
        ens[label] = mf
        print(
            f"  [{label:26s}] 19M H6={mf['e05_19M_H6']:.4f} H20={mf['e05_19M_H20']:.4f} "
            f"P12={mf['e05_pair12_H6']:.4f} R7={mf['e05_res7_H6']:.4f} AUC={mf['e05_auroc_H6']:.4f} ECE={mf['e05_ece_H6']:.4f}",
            flush=True,
        )

    res = {"best_epoch": best_ep, "n_params_M": round(n_params / 1e6, 2), "t11m2_res7": mr7, "ensembles": ens}
    torch.save({"state_dict": best_state, "cal": cal, "results": res}, OUT_DIR / "T11M2_Res7_CausalGraph.pt")
    (OUT_DIR / "T11M2_Res7_CausalGraph_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Done in {time.perf_counter()-t0:.1f}s -> {OUT_DIR / 'T11M2_Res7_CausalGraph_results.json'}", flush=True)


if __name__ == "__main__":
    main()
