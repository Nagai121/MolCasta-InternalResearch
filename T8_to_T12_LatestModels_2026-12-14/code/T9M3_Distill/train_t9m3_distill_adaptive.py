"""T9M3 (Package 3): Super-Ensemble Distillation + 2.7 TaH2 Active-Subgraph Adaptive Compute!

1. Builds a 5-Core Super-Ensemble Teacher on `train` (1,060) strictly zero-leak:
     0.25 U22_T9M2 + 0.25 U21_T8M1 + 0.20 U21_T8M3_Seed2 + 0.15 U20_T7M2_v2 + 0.15 U18_Flagship
2. Implements `U22AdaptiveCore(U22NextGenCore)` (100% weight-compatible) with 2.7 TaH2 Active-Subgraph
   TRM Refinement: Step 0 updates all residues/pairs; Steps 1..K-1 compute per-residue predictive entropy
   and run `trm_attn` + head refinement ONLY on the top `adaptive_ratio` (e.g. 35%) highest-uncertainty
   active subgraph!
3. Distills the 5-core super-ensemble into a single `U22_T9M3_Distill` core (initialized from `U22_T9M2`)
   for 8 epochs with mixed full (1.0) & adaptive (0.35) TRM training.
4. Benchmarks strict zero-leak `e05_test` (49) accuracy AND exact CPU FP32 latency for:
     - Full TRM (K=2, ratio=1.0)
     - Adaptive TRM (K=2, ratio=0.35)
     - Adaptive TRM (K=3, ratio=0.35)
     - + C3 blend & Shrimpback lr_r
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
T9M2_DIR = ROOT / "experiments" / "T9M2_U22_NextGenCore"
OUT_DIR = ROOT / "experiments" / "T9M3_Package3_Distill_Adaptive"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for _p in (T6M2_DIR, T6M9_DIR, T7M1_DIR, T7M2_DIR, T8M1_DIR, T9M2_DIR, OUT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from train_t6m2_pattern import (
    ALL_19_MODES, H6_NS, KNOTS16, TEACHER_PATH,
    _blend_preds, _fit_val_weights, linear_interp_weights, load_t6m2_splits,
    move_protein_to_device, summarize_metrics,
)
from train_cpu_search import attach_caches, build_cpu_gen, eval_plugged, load_frozen_u19
from train_u20 import apply_cal, attach_t7_features, augment_traj3d, compute_shrimpback_loss, fit_val_stage3_cal, summarize_u20_preds
from train_u20_v2 import GEAR_META_V2, augment_probe, extract_probe_dict
from model_u20 import (
    HEAVY_PAIR_MODES, PAIR_MODES, RES_MODES,
    compute_atom_traj_invariants, compute_pair_traj_invariants, compute_res_traj_invariants, scatter_mean_max,
)
from model_u20_v2 import U20UnifiedCoreV2
from eval_u20_plus_c3 import to_flat
from model_u21 import U21TriangleUnifiedCore
from train_u21 import attach_landscape_hess, compute_rod_brier_loss
from model_u22 import U22NextGenCore


class U22AdaptiveCore(U22NextGenCore):
    """U22NextGenCore with 2.7 TaH2 Active-Subgraph Adaptive TRM Refinement (100% weight-compatible!)."""

    def forward_from_trunk(
        self,
        batch: dict,
        trunk: dict,
        traj3d: dict | None = None,
        probe_dict: dict | None = None,
        gear_meta: torch.Tensor | None = None,
        lr_pairs: torch.Tensor | None = None,
        trm_steps: int = 2,
        adaptive_ratio: float = 1.0,
    ) -> dict:
        if adaptive_ratio >= 0.999 or trm_steps <= 1:
            return super().forward_from_trunk(
                batch, trunk, traj3d=traj3d, probe_dict=probe_dict,
                gear_meta=gear_meta, lr_pairs=lr_pairs, trm_steps=trm_steps,
            )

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

        z_pair = trunk["z_pair"]
        if traj3d is not None and "ca_disp6" in traj3d and gear_meta[2].item() > 0.0:
            cd6 = traj3d["ca_disp6"]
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

        modes_u = batch.get("modes_u", None)
        modes_inv_l = batch.get("modes_inv_l", None)
        if modes_u is not None:
            modes_u = modes_u.to(device=device, dtype=dtype)
            modes_inv_l = modes_inv_l.to(device=device, dtype=dtype)
        h_ca, sb_out = self.shrimpback(h_ca, ca_pos, res_inv, traj3d, lr_pairs, modes_u, modes_inv_l)
        b4_sb = h_ca

        h_ca = self.block_attn_res([trunk["b0_l0"], trunk["b1_gnn"], trunk["b2_allo"], b3_dyn, b4_sb])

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

        # 2.3 TRM + 2.7 TaH2 Active-Subgraph Adaptive Refinement!
        z_state = h_ca
        k_act = max(16, min(n_res, int(math.ceil(n_res * adaptive_ratio))))
        for k_step in range(max(1, trm_steps)):
            cm_sum = torch.zeros((n_res, len(ALL_19_MODES) * 2), device=device, dtype=dtype)
            cm_cnt = torch.zeros((n_res, len(ALL_19_MODES)), device=device, dtype=dtype)
            ent_sum = torch.zeros((n_res,), device=device, dtype=torch.float32)
            ent_cnt = torch.zeros((n_res,), device=device, dtype=torch.float32)

            for mi, m in enumerate(PAIR_MODES):
                if m not in cur_kn: continue
                ra, rb = pass1_rids[m]
                probs = torch.sigmoid(cur_kn[m].detach().float())
                pm, pl = probs.mean(-1).to(dtype), probs[:, -4:].mean(-1).to(dtype)
                cm_sum[:, mi * 2].index_add_(0, ra, pm); cm_sum[:, mi * 2].index_add_(0, rb, pm)
                cm_sum[:, mi * 2 + 1].index_add_(0, ra, pl); cm_sum[:, mi * 2 + 1].index_add_(0, rb, pl)
                ones = torch.ones_like(pm)
                cm_cnt[:, mi].index_add_(0, ra, ones); cm_cnt[:, mi].index_add_(0, rb, ones)
                if k_step >= 1:
                    pc = probs.clamp(1e-5, 1.0 - 1e-5)
                    ent = (-(pc * torch.log(pc) + (1.0 - pc) * torch.log(1.0 - pc))).mean(-1)
                    ent_sum.index_add_(0, ra, ent); ent_sum.index_add_(0, rb, ent)
                    ent_cnt.index_add_(0, ra, torch.ones_like(ent)); ent_cnt.index_add_(0, rb, torch.ones_like(ent))
            for rj, m in enumerate(RES_MODES):
                if m not in cur_kn: continue
                mi = len(PAIR_MODES) + rj
                rid = pass1_rids[m]
                probs = torch.sigmoid(cur_kn[m].detach().float())
                pm, pl = probs.mean(-1).to(dtype), probs[:, -4:].mean(-1).to(dtype)
                cm_sum[:, mi * 2].index_add_(0, rid, pm)
                cm_sum[:, mi * 2 + 1].index_add_(0, rid, pl)
                cm_cnt[:, mi].index_add_(0, rid, torch.ones_like(pm))
                if k_step >= 1:
                    pc = probs.clamp(1e-5, 1.0 - 1e-5)
                    ent = (-(pc * torch.log(pc) + (1.0 - pc) * torch.log(1.0 - pc))).mean(-1)
                    ent_sum.index_add_(0, rid, ent)
                    ent_cnt.index_add_(0, rid, torch.ones_like(ent))

            cm_feat = cm_sum / cm_cnt.clamp(min=1.0).repeat_interleave(2, dim=-1)
            s_emb = self.trm_step_emb(torch.tensor(min(k_step, 3), device=device)).to(dtype)

            if k_step == 0 or k_act >= n_res:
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
            else:
                # 2.7 TaH2 Active-Subgraph Refinement: ONLY top-k_act uncertain residues & incident pairs!
                res_ent = ent_sum / ent_cnt.clamp(min=1.0)
                act_idx = torch.topk(res_ent, k=k_act, sorted=False).indices
                is_act = torch.zeros((n_res,), device=device, dtype=torch.bool)
                is_act[act_idx] = True

                z_sub = z_state[act_idx]
                dz_sub = self.trm_attn(z_sub + self.trm_y_proj(cm_feat[act_idx]) + s_emb, ca_pos[act_idx]) - z_sub
                dz_full = torch.zeros_like(z_state)
                dz_full[act_idx] = dz_sub
                z_state = z_state + 0.5 * dz_full

                for m in PAIR_MODES:
                    if m in cur_kn:
                        ra, rb = pass1_rids[m]
                        pmask = is_act[ra] | is_act[rb]
                        if pmask.any():
                            kn_upd = cur_kn[m].clone()
                            kn_upd[pmask] = kn_upd[pmask] + (1.0 / trm_steps) * self.pair_heads[m].forward_refine(
                                pass1_h[m][pmask], dz_full[ra[pmask]], dz_full[rb[pmask]]
                            )
                            cur_kn[m] = kn_upd
                for m in RES_MODES:
                    if m in cur_kn:
                        rid = pass1_rids[m]
                        rmask = is_act[rid]
                        if rmask.any():
                            kn_upd = cur_kn[m].clone()
                            kn_upd[rmask] = kn_upd[rmask] + (1.0 / trm_steps) * self.res_heads[m].forward_refine(
                                pass1_h[m][rmask], dz_full[rid[rmask]]
                            )
                            cur_kn[m] = kn_upd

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
        gear_meta: torch.Tensor | None = None, lr_pairs: torch.Tensor | None = None,
        trm_steps: int = 2, adaptive_ratio: float = 1.0,
    ) -> dict:
        trunk = self.encode_static_trunk(batch)
        return self.forward_from_trunk(
            batch, trunk, traj3d=traj3d, probe_dict=probe_dict, gear_meta=gear_meta,
            lr_pairs=lr_pairs, trm_steps=trm_steps, adaptive_ratio=adaptive_ratio,
        )


@torch.no_grad()
def evaluate_u22_adaptive(
    model: U22AdaptiveCore, items: list[dict], traj_c: dict | None, probe_c: dict | None,
    gear_name: str, sb_cache: dict, ih6: torch.Tensor, ih20: torch.Tensor, device: torch.device,
    trm_steps: int = 2, adaptive_ratio: float = 1.0,
) -> tuple[dict, dict]:
    model.eval()
    gm = GEAR_META_V2[gear_name].to(device)
    preds = {m: {"logits6": [], "logits20": [], "y6": [], "y20": [], "prot": []} for m in ALL_19_MODES}
    lr_p, lr_y = [], []
    for it in items:
        p = it["protein"]
        bt = move_protein_to_device(it, device)
        t3d = traj_c.get(p) if traj_c is not None else None
        pd = probe_c.get(p) if probe_c is not None else None
        sbl = sb_cache.get(p)
        lp = sbl["lr_pairs"].to(device) if sbl is not None else None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(bt, traj3d=t3d, probe_dict=pd, gear_meta=gm, lr_pairs=lp, trm_steps=trm_steps, adaptive_ratio=adaptive_ratio)
        for m, mp in out["modes"].items():
            kn = mp["knots"].float()
            preds[m]["logits6"].append((kn @ ih6.T).cpu().numpy())
            preds[m]["logits20"].append((kn @ ih20.T).cpu().numpy())
            y6 = bt[f"{m}_y"].cpu().numpy() if f"{m}_y" in bt else bt[f"{m}_y20"][:, [1, 4, 6, 10, 13, 17]].cpu().numpy()
            preds[m]["y6"].append(y6); preds[m]["y20"].append(bt[f"{m}_y20"].cpu().numpy())
            preds[m]["prot"].extend([p] * len(y6))
        if sbl is not None and "lr_dd10" in out["shrimpback"]:
            lr_p.append(out["shrimpback"]["lr_dd10"].float().cpu().numpy())
            lr_y.append(sbl["lr_dd10"].float().numpy())
    sb_m = {}
    if lr_p:
        pa, ya = np.concatenate(lr_p, 0), np.concatenate(lr_y, 0)
        sb_m["lr_dd_r_all"] = round(float(np.corrcoef(pa.reshape(-1), ya.reshape(-1))[0, 1]), 4)
        sb_m["lr_dd_r_50ns"] = round(float(np.corrcoef(pa[:, 6], ya[:, 6])[0, 1]), 4)
    return preds, sb_m


def build_super_teacher(train_c: list[dict], g3_tr_p: dict, sb_cache: dict, device: torch.device) -> dict:
    """5-Core Super-Ensemble Teacher on train (1,060) strictly zero-leak!"""
    print("Building 5-Core Super-Ensemble Teacher (U22 + U21_S1 + U21_S2 + U20 + U18) on train (1,060)...", flush=True)
    t0 = time.perf_counter()
    u18_t = torch.load(TEACHER_PATH, map_location="cpu", weights_only=False)["probs"]

    u22 = U22NextGenCore(d=160, d_z=48, dropout=0.0).to(device).eval()
    u22.load_state_dict(torch.load(T9M2_DIR / "U22_T9M2_NextGenCore.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)

    u21_1 = U21TriangleUnifiedCore(d=160, d_z=48, dropout=0.0).to(device).eval()
    u21_1.load_state_dict(torch.load(T8M1_DIR / "U21_T8M1_TriangleCore.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)

    u21_2 = U21TriangleUnifiedCore(d=160, d_z=48, dropout=0.0).to(device).eval()
    u21_2.load_state_dict(torch.load(T8M1_DIR / "U21_T8M3_Seed2.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)

    u20 = U20UnifiedCoreV2(d=160, dropout=0.0).to(device).eval()
    u20.load_state_dict(torch.load(T7M2_DIR / "U20_T7M2_v2_FullCore.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)

    gm3 = GEAR_META_V2["gear3_gbn2"].to(device)
    super_t = {}
    with torch.no_grad():
        for it in train_c:
            p = it["protein"]
            bt = move_protein_to_device(it, device)
            lp = sb_cache[p]["lr_pairs"].to(device) if p in sb_cache else None
            pd = g3_tr_p[p]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                o22 = u22(bt, None, pd, gm3, lp, trm_steps=2)["modes"]
                o21_1 = u21_1(bt, None, pd, gm3, lp)["modes"]
                o21_2 = u21_2(bt, None, pd, gm3, lp)["modes"]
                o20 = u20(bt, None, pd, gm3, lp)["modes"]
            t18 = u18_t.get(p, {})
            dp = {}
            for m in o22:
                p22 = torch.sigmoid(o22[m]["knots"].float()).cpu()
                p21_1 = torch.sigmoid(o21_1[m]["knots"].float()).cpu()
                p21_2 = torch.sigmoid(o21_2[m]["knots"].float()).cpu()
                p20 = torch.sigmoid(o20[m]["knots"].float()).cpu()
                if m in t18 and t18[m].shape == p22.shape:
                    pmix = 0.25 * p22 + 0.25 * p21_1 + 0.20 * p21_2 + 0.15 * p20 + 0.15 * t18[m].float()
                else:
                    pmix = (0.25 * p22 + 0.25 * p21_1 + 0.20 * p21_2 + 0.15 * p20) / 0.85
                dp[m] = pmix.to(torch.float16)
            super_t[p] = dp
    del u22, u21_1, u21_2, u20, u18_t
    torch.cuda.empty_cache()
    print(f"Built 5-Core Super-Teacher in {time.perf_counter()-t0:.1f}s!", flush=True)
    return super_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--seed", type=int, default=20261303)
    ap.add_argument("--adaptive-ratio", type=float, default=0.35)
    ap.add_argument("--name", type=str, default="U22_T9M3_Distill")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== T9M3 (Package 3) Super-Ensemble Distillation + TaH2 Adaptive Compute ({args.name}) | device={device} ===", flush=True)

    train_c, val_c, test_c, val_raw, test_raw, h20_ns, _ = load_t6m2_splits(need_train=True)
    anm_cache = torch.load(T6M11_DIR / "global_anm_lrt_cache.pt", map_location="cpu", weights_only=False)["cache"]
    esm_cache = torch.load(T6M11_DIR / "esm2_150m_pca64_cache.pt", map_location="cpu", weights_only=False)["pca64"]
    land_cache = torch.load(T6M7_DIR / "landscape_hess_cache.pt", map_location="cpu", weights_only=False)
    for sp in (train_c, val_c, test_c):
        attach_t7_features(sp, anm_cache, esm_cache)
        attach_landscape_hess(sp, land_cache)

    sb_cache = torch.load(T7M1_DIR / "t7_latent_longrange_cache.pt", map_location="cpu", weights_only=False)["cache"]
    g1_traj = torch.load(T7M1_DIR / "t7_gear1_traj3d_cache.pt", map_location="cpu", weights_only=False)
    g2_traj_all = torch.load(T7M1_DIR / "t7_gear2_traj3d_cache.pt", map_location="cpu", weights_only=False)
    g2_2ps_traj, g2_4ps_traj = g2_traj_all["2ps"], g2_traj_all["4ps"]

    g1_probe = torch.load(T6M13_DIR / "fast_heavy_v4_1p5ps_cache.pt", map_location="cpu", weights_only=False)
    g2_probe_raw = torch.load(T6M15_DIR / "fast_hct_rc065_exactr7_2_3_4ps_cache.pt", map_location="cpu", weights_only=False)
    g2_2ps_p = {d["protein"]: extract_probe_dict(d) for sp in ("val", "e05_test") for d in g2_probe_raw[sp][2.0]}
    g2_4ps_p = {d["protein"]: extract_probe_dict(d) for sp in ("val", "e05_test") for d in g2_probe_raw[sp][4.0]}
    g3_vp = {d["protein"]: extract_probe_dict(d) for d in val_raw}
    g3_tp = {d["protein"]: extract_probe_dict(d) for d in test_raw}
    g3_tr_p = {d["protein"]: extract_probe_dict(d, true_prefix=True) for d in train_c}

    super_teacher = build_super_teacher(train_c, g3_tr_p, sb_cache, device)

    ih6 = torch.from_numpy(linear_interp_weights(H6_NS, KNOTS16)).to(device=device, dtype=torch.float32)
    ih20 = torch.from_numpy(linear_interp_weights(h20_ns, KNOTS16)).to(device=device, dtype=torch.float32)
    h20_w = torch.from_numpy(np.where(h20_ns >= 20.0, 1.25, 1.0).astype(np.float32)).to(device)
    h20_w = h20_w / h20_w.mean()

    model = U22AdaptiveCore(d=160, d_z=48, dropout=0.12).to(device)
    model.load_state_dict(torch.load(T9M2_DIR / "U22_T9M2_NextGenCore.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    best_score, best_state, best_ep = -1.0, copy.deepcopy(ema.state_dict()), 0
    grad_accum = 8

    for ep in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        order = list(range(len(train_c)))
        random.shuffle(order)
        opt.zero_grad(set_to_none=True)
        run_rod, n_step = 0.0, 0

        for step_i, idx in enumerate(order, 1):
            it = train_c[idx]
            prot = it["protein"]
            bt = move_protein_to_device(it, device)
            sb_lbl = sb_cache.get(prot)
            lr_pairs = sb_lbl["lr_pairs"].to(device) if sb_lbl is not None else None
            t_prot = super_teacher.get(prot)

            r = random.random()
            if r < 0.30:
                g_name, t3d, pdict, kd_w = "gear0", None, None, 0.50
            elif r < 0.42:
                g_name, t3d, pdict, kd_w = "gear1_3d", augment_traj3d(g1_traj.get(prot), True), None, 0.42
            elif r < 0.64:
                g_name, t3d, pdict, kd_w = "gear1_dual", augment_traj3d(g1_traj.get(prot), True), augment_probe(g1_probe.get(prot), True), 0.38
            elif r < 0.78 and prot in g2_4ps_traj:
                g_name, t3d, pdict, kd_w = "gear2_4ps", augment_traj3d(g2_4ps_traj[prot], True), augment_probe(g3_tr_p.get(prot), True), 0.35
            else:
                g_name, t3d, pdict, kd_w = "gear3_gbn2", None, augment_probe(g3_tr_p.get(prot), True), 0.30

            k_trm = 2 if random.random() < 0.65 else 3
            a_ratio = 1.0 if random.random() < 0.50 else args.adaptive_ratio
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(bt, traj3d=t3d, probe_dict=pdict, gear_meta=GEAR_META_V2[g_name].to(device), lr_pairs=lr_pairs, trm_steps=k_trm, adaptive_ratio=a_ratio)
                l_rod = compute_rod_brier_loss(out["modes"], bt, ih20, h20_w, t_prot, kd_w=kd_w)
                l_sb = compute_shrimpback_loss(out["shrimpback"], sb_lbl, device)
                pi = out["future_pi"].float().clamp(min=1e-5)
                l_ent = -0.01 * (-(pi * torch.log(pi)).sum())
                loss = (l_rod + 0.15 * l_sb + l_ent) / grad_accum

            if torch.isfinite(loss):
                loss.backward(); run_rod += float(l_rod.item()); n_step += 1
            if step_i % grad_accum == 0 or step_i == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step(); opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for pe, p in zip(ema.parameters(), model.parameters()):
                        pe.mul_(0.985).add_(p, alpha=0.015)

        sched.step()
        vp0, _ = evaluate_u22_adaptive(ema, val_c, None, None, "gear0", sb_cache, ih6, ih20, device, trm_steps=2, adaptive_ratio=args.adaptive_ratio)
        vp1, vsb1 = evaluate_u22_adaptive(ema, val_c, g1_traj, g1_probe, "gear1_dual", sb_cache, ih6, ih20, device, trm_steps=2, adaptive_ratio=args.adaptive_ratio)
        vp2, _ = evaluate_u22_adaptive(ema, val_c, g2_4ps_traj, g2_4ps_p, "gear2_4ps", sb_cache, ih6, ih20, device, trm_steps=2, adaptive_ratio=args.adaptive_ratio)
        vp3, _ = evaluate_u22_adaptive(ema, val_c, None, g3_vp, "gear3_gbn2", sb_cache, ih6, ih20, device, trm_steps=2, adaptive_ratio=args.adaptive_ratio)
        m0, m1, m2, m3 = summarize_u20_preds(vp0), summarize_u20_preds(vp1), summarize_u20_preds(vp2), summarize_u20_preds(vp3)
        score = (m0["e05_19M_H6"] + m1["e05_19M_H6"] + m2["e05_19M_H6"] + m3["e05_19M_H6"]) / 4.0
        tag = ""
        if score > best_score:
            best_score = score; best_ep = ep; best_state = copy.deepcopy(ema.state_dict())
            torch.save({"state_dict": best_state, "args": vars(args), "val_score": best_score, "epoch": ep}, OUT_DIR / f"{args.name}_best.pt")
            tag = " *BEST*"
        print(
            f"Ep {ep:02d}/{args.epochs} ({time.perf_counter()-t_ep:.1f}s) | loss={run_rod/max(n_step,1):.4f} | "
            f"VAL(Adapt35%) H6: G0={m0['e05_19M_H6']:.4f} G1={m1['e05_19M_H6']:.4f} G2(4ps)={m2['e05_19M_H6']:.4f} G3(GBn2)={m3['e05_19M_H6']:.4f} "
            f"| H20(G3)={m3['e05_19M_H20']:.4f} SB_r={vsb1.get('lr_dd_r_all', 0):.3f}{tag}",
            flush=True,
        )

    ema.load_state_dict(best_state)
    # Load C3 for +C3 comparison
    u19 = load_frozen_u19(device)
    attach_caches([val_c, test_c])
    val_gpu = [move_protein_to_device(d, device) for d in val_c]
    test_gpu = [move_protein_to_device(d, device) for d in test_c]
    c3 = build_cpu_gen("c3", device)
    c3.load_state_dict(torch.load(T6M9_DIR / "C3_LandHess_2Cyc_CPU.pt", map_location="cpu", weights_only=False)["gen_state_dict"], strict=True)
    with torch.no_grad():
        val_tr = {d["protein"]: u19.encode_static_trunk(d) for d in val_gpu}
        test_tr = {d["protein"]: u19.encode_static_trunk(d) for d in test_gpu}
    c3_vp = eval_plugged(u19, c3, val_gpu, val_tr, ih6, ih20, device, True, apply_s3=True)
    c3_tp = eval_plugged(u19, c3, test_gpu, test_tr, ih6, ih20, device, True, apply_s3=True)

    results = {
        "name": args.name, "best_epoch": best_ep, "adaptive_ratio": args.adaptive_ratio,
        "full_k2": {}, "adapt_k2": {}, "adapt_k3": {}, "adapt_k2_plus_c3": {}, "cpu_latency_ms": {},
    }
    print(f"\n=== FINAL STRICT ZERO-LEAK e05_test (49) [best_ep={best_ep}] ===", flush=True)
    gear_specs = [
        ("gear0", None, None, None),
        ("gear1_dual", g1_traj, g1_probe, g1_probe),
        ("gear2_2ps", g2_2ps_traj, g2_2ps_p, g2_2ps_p),
        ("gear2_4ps", g2_4ps_traj, g2_4ps_p, g2_4ps_p),
        ("gear3_gbn2", None, g3_vp, g3_tp),
    ]
    cals = {}
    for gname, gtraj, vpc, tpc in gear_specs:
        vp, _ = evaluate_u22_adaptive(ema, val_c, gtraj, vpc, gname, sb_cache, ih6, ih20, device, trm_steps=2, adaptive_ratio=args.adaptive_ratio)
        cal = fit_val_stage3_cal(vp)
        cals[gname] = cal
        tp_full, tsb = evaluate_u22_adaptive(ema, test_c, gtraj, tpc, gname, sb_cache, ih6, ih20, device, trm_steps=2, adaptive_ratio=1.0)
        tp_ak2, _ = evaluate_u22_adaptive(ema, test_c, gtraj, tpc, gname, sb_cache, ih6, ih20, device, trm_steps=2, adaptive_ratio=args.adaptive_ratio)
        tp_ak3, _ = evaluate_u22_adaptive(ema, test_c, gtraj, tpc, gname, sb_cache, ih6, ih20, device, trm_steps=3, adaptive_ratio=args.adaptive_ratio)

        vp_f = to_flat(apply_cal(vp, cal))
        tf_f = to_flat(apply_cal(tp_full, cal))
        ta2_f = to_flat(apply_cal(tp_ak2, cal))
        ta3_f = to_flat(apply_cal(tp_ak3, cal))

        mf, ma2, ma3 = summarize_metrics(tf_f), summarize_metrics(ta2_f), summarize_metrics(ta3_f)
        w = _fit_val_weights([vp_f, c3_vp])
        mc = summarize_metrics(_blend_preds([ta2_f, c3_tp], w))

        results["full_k2"][gname] = {"e05_test": mf, "shrimpback_test": tsb}
        results["adapt_k2"][gname] = ma2
        results["adapt_k3"][gname] = ma3
        results["adapt_k2_plus_c3"][gname] = mc
        print(
            f"  [{gname:10s}] Full(K=2): H6={mf['e05_19M_H6']:.4f} H20={mf['e05_19M_H20']:.4f} AUC={mf['e05_auroc_H6']:.4f} | "
            f"Adapt35%(K=2): H6={ma2['e05_19M_H6']:.4f} H20={ma2['e05_19M_H20']:.4f} R7={ma2['e05_res7_H6']:.4f} ECE={ma2['e05_ece_H6']:.4f} | "
            f"Adapt35%(K=3): H6={ma3['e05_19M_H6']:.4f} | +C3: H6={mc['e05_19M_H6']:.4f} H20={mc['e05_19M_H20']:.4f}",
            flush=True,
        )

    # Exact CPU FP32 Latency Benchmark across Full vs Adaptive!
    m_cpu = copy.deepcopy(ema).cpu().float().eval()
    _ = m_cpu(test_c[0], None, None, GEAR_META_V2["gear0"], sb_cache[test_c[0]["protein"]]["lr_pairs"], trm_steps=2, adaptive_ratio=1.0)
    for label, ks, ar in [("full_k2", 2, 1.0), ("adapt35_k2", 2, args.adaptive_ratio), ("adapt35_k3", 3, args.adaptive_ratio), ("full_k3", 3, 1.0)]:
        times = []
        for it in test_c[:15]:
            ts = time.perf_counter()
            _ = m_cpu(it, None, None, GEAR_META_V2["gear0"], sb_cache[it["protein"]]["lr_pairs"], trm_steps=ks, adaptive_ratio=ar)
            times.append((time.perf_counter() - ts) * 1000.0)
        results["cpu_latency_ms"][label] = round(float(np.mean(times)), 1)
    print(f"  [CPU FP32 Latency] {results['cpu_latency_ms']}", flush=True)

    torch.save({"state_dict": best_state, "cals": cals, "args": vars(args), "results": results}, OUT_DIR / f"{args.name}.pt")
    (OUT_DIR / f"{args.name}_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {OUT_DIR / f'{args.name}_results.json'}", flush=True)


if __name__ == "__main__":
    main()
