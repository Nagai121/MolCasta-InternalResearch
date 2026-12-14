"""T10M4: Full-Scratch Trainer & Zero-Leak Evaluator for U25CtxEvo650MCore!

Combines:
  1. ESM-2 650M 1D PCA-128 + 2D Co-Evolution Contact Map (evo_form / evo_diss discrepancy in Z_pair & Pair-12!)
  2. {mode}_ctx (9d) context-gated probe fusion in every Pair-12 & Res-7 head
  3. Unshared 3-block Dynamic-Probe 2D Triangle + mHC + Engram + Block AttnRes + TRM + 16-Knot Copula + MultiModal
  4. Anti-Overfit Multi-Gear Regularization (55% Gear 3 GBn2 + 45% Gear 0/1/2)
  5. 0.5905 4-Arch Super-Teacher KD + Brier + Pairwise Rank + Shrimpback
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
import torch.nn.functional as F

ROOT = Path(r"d:\KineScope")
T6M2_DIR = ROOT / "experiments" / "T6M2_FlashGuidanceGen"
T6M7_DIR = ROOT / "experiments" / "T6M7_LandscapeDistill"
T6M11_DIR = ROOT / "experiments" / "T6M11_CPU_Sub1s"
T6M13_DIR = ROOT / "experiments" / "T6M13_ForceMatchedHeavyMD"
T7M1_DIR = ROOT / "experiments" / "T7M1_UnifiedSocket"
T7M2_DIR = ROOT / "experiments" / "T7M2_U20_Core"
T8M1_DIR = ROOT / "experiments" / "T8M1_U21_TriangleCore"
T9M2_DIR = ROOT / "experiments" / "T9M2_U22_NextGenCore"
T9M3_DIR = ROOT / "experiments" / "T9M3_Package3_Distill_Adaptive"
T10M1_DIR = ROOT / "experiments" / "T10M1_U23_DynTriFlagship"
T10M2_DIR = ROOT / "experiments" / "T10M2_SuperEnsemble"
T10M3_DIR = ROOT / "experiments" / "T10M3_U24_EvoTriKedama"
T10M5_DIR = ROOT / "experiments" / "T10M5_GBDT_Hybrid"
OUT_DIR = ROOT / "experiments" / "T10M4_ESM650M_U25"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for _p in (T6M2_DIR, T7M1_DIR, T7M2_DIR, T8M1_DIR, T9M2_DIR, T9M3_DIR, T10M1_DIR, T10M2_DIR, T10M3_DIR, OUT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from train_t6m2_pattern import (
    ALL_19_MODES, H6_NS, KNOTS16, PAIR_MODES, RES_MODES,
    linear_interp_weights, load_t6m2_splits, move_protein_to_device, summarize_metrics,
)
from train_u20 import apply_cal, attach_t7_features, augment_traj3d, compute_shrimpback_loss, fit_val_stage3_cal, summarize_u20_preds
from train_u20_v2 import GEAR_META_V2, augment_probe, extract_probe_dict
from model_u20 import compute_atom_traj_invariants, compute_res_traj_invariants
from eval_u20_plus_c3 import to_flat
from model_u21 import U21TriangleUnifiedCore
from train_u21 import attach_landscape_hess, compute_rod_brier_loss
from model_u22 import U22NextGenCore
from train_u22 import evaluate_u22
from eval_t9m2_ensemble import evaluate_std_core
from model_u23 import U23FlagshipCore
from train_u23 import augment_probe_flagship, evaluate_u23
from eval_t10m2_super import _blend_probs, eval_u18_flagship
from train_u24 import U24EvoTriKedama, attach_rich_to_raw, build_05905_teacher, evaluate_u24
from model_u25 import U25CtxEvo650MCore


def attach_esm650m(items: list[dict], esm650_d: dict) -> None:
    pca128, c2d, cs1d = esm650_d["pca128"], esm650_d["contacts_2d"], esm650_d["cstats_1d"]
    for d in items:
        p = d["protein"]
        n_res = int(d["n_res"])
        d["esm650_pca128"] = pca128[p][:n_res] if p in pca128 else torch.zeros((n_res, 128), dtype=torch.float16)
        d["esm650_contact"] = c2d[p][:n_res, :n_res] if p in c2d else torch.zeros((n_res, n_res), dtype=torch.float16)
        d["esm650_cstats"] = cs1d[p][:n_res] if p in cs1d else torch.zeros((n_res, 6), dtype=torch.float16)


def extract_ctx_dict(item: dict, true_prefix: bool = False) -> dict:
    out = {}
    for m in ALL_19_MODES:
        k = f"{m}_true_ctx" if true_prefix else f"{m}_ctx"
        if k in item:
            out[f"{m}_ctx"] = item[k]
    return out


def augment_ctx(cdict: dict | None, training: bool) -> dict | None:
    if cdict is None or not training or random.random() < 0.10:
        return None if (training and random.random() < 0.10) else cdict
    out = {}
    for k, v in cdict.items():
        if torch.is_tensor(v):
            vf = v.float()
            out[k] = vf + torch.randn_like(vf) * 0.04
        else:
            out[k] = v
    return out


@torch.no_grad()
def evaluate_u25(
    model: U25CtxEvo650MCore, items: list[dict], traj_c: dict | None, probe_c: dict | None, ctx_c: dict | None,
    gear_name: str, sb_cache: dict, ih6: torch.Tensor, ih20: torch.Tensor, device: torch.device, trm_steps: int = 2,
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
        cd = ctx_c.get(p) if ctx_c is not None else None
        sbl = sb_cache.get(p)
        lp = sbl["lr_pairs"].to(device) if sbl is not None else None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(bt, traj3d=t3d, probe_dict=pd, ctx_dict=cd, gear_meta=gm, lr_pairs=lp, trm_steps=trm_steps)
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
    return preds, sb_m


def _blend_p12_gbdt(neural_pred: dict, gbdt_pred: dict, w_gbdt_p12: float = 0.15) -> dict:
    """Blend GBDT ONLY on Pair-12 (where trees excel), keep pure neural on Res-7!"""
    out = {}
    for m in ALL_19_MODES:
        if m in PAIR_MODES and w_gbdt_p12 > 0.0:
            p_n = 1.0 / (1.0 + np.exp(-np.clip(neural_pred[m]["logits6"], -25, 25)))
            p_g = 1.0 / (1.0 + np.exp(-np.clip(gbdt_pred[m]["logits6"], -25, 25)))
            p6 = np.clip((1.0 - w_gbdt_p12) * p_n + w_gbdt_p12 * p_g, 1e-6, 1.0 - 1e-6)
            lg6 = np.log(p6 / (1.0 - p6)).astype(np.float32)
        else:
            lg6 = neural_pred[m]["logits6"]
        out[m] = {
            "logits6": lg6,
            "logits20": neural_pred[m]["logits20"],
            "y6": neural_pred[m]["y6"],
            "y20": neural_pred[m]["y20"],
            "prot": neural_pred[m]["prot"],
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--d", type=int, default=160)
    ap.add_argument("--d-z", type=int, default=48)
    ap.add_argument("--lr", type=float, default=6.5e-4)
    ap.add_argument("--seed", type=int, default=20261405)
    ap.add_argument("--name", type=str, default="U25_T10M4_CtxEvo650M")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== T10M4 Full-Scratch {args.name} | device={device} | epochs={args.epochs} ===", flush=True)

    t0 = time.perf_counter()
    train_c, val_c, test_c, val_raw, test_raw, h20_ns, _ = load_t6m2_splits(need_train=True)
    anm_cache = torch.load(T6M11_DIR / "global_anm_lrt_cache.pt", map_location="cpu", weights_only=False)["cache"]
    esm150_cache = torch.load(T6M11_DIR / "esm2_150m_pca64_cache.pt", map_location="cpu", weights_only=False)["pca64"]
    land_cache = torch.load(T6M7_DIR / "landscape_hess_cache.pt", map_location="cpu", weights_only=False)
    esm650_d = torch.load(OUT_DIR / "esm2_650m_1d2d_cache.pt", map_location="cpu", weights_only=False)
    for sp in (train_c, val_c, test_c):
        attach_t7_features(sp, anm_cache, esm150_cache)
        attach_landscape_hess(sp, land_cache)
        attach_esm650m(sp, esm650_d)
    attach_rich_to_raw(val_raw, val_c)
    attach_rich_to_raw(test_raw, test_c)

    sb_cache = torch.load(T7M1_DIR / "t7_latent_longrange_cache.pt", map_location="cpu", weights_only=False)["cache"]
    g1_traj = torch.load(T7M1_DIR / "t7_gear1_traj3d_cache.pt", map_location="cpu", weights_only=False)
    g2_4ps_traj = torch.load(T7M1_DIR / "t7_gear2_traj3d_cache.pt", map_location="cpu", weights_only=False)["4ps"]
    g1_probe = torch.load(T6M13_DIR / "fast_heavy_v4_1p5ps_cache.pt", map_location="cpu", weights_only=False)
    g3_vp = {d["protein"]: extract_probe_dict(d) for d in val_raw}
    g3_tp = {d["protein"]: extract_probe_dict(d) for d in test_raw}
    g3_tr_p = {d["protein"]: extract_probe_dict(d, true_prefix=True) for d in train_c}
    g3_vc = {d["protein"]: extract_ctx_dict(d) for d in val_raw}
    g3_tc = {d["protein"]: extract_ctx_dict(d) for d in test_raw}
    g3_tr_c = {d["protein"]: extract_ctx_dict(d, true_prefix=True) for d in train_c}

    super_teacher = build_05905_teacher(train_c, g3_tr_p, sb_cache, device)

    ih6 = torch.from_numpy(linear_interp_weights(H6_NS, KNOTS16)).to(device=device, dtype=torch.float32)
    ih20 = torch.from_numpy(linear_interp_weights(h20_ns, KNOTS16)).to(device=device, dtype=torch.float32)
    h20_w = torch.from_numpy(np.where(h20_ns >= 20.0, 1.25, 1.0).astype(np.float32)).to(device)
    h20_w = h20_w / h20_w.mean()

    model = U25CtxEvo650MCore(d=args.d, d_z=args.d_z, dropout=0.16).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"U25CtxEvo650MCore params: {n_params/1e6:.2f}M (setup {time.perf_counter()-t0:.1f}s)", flush=True)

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
        run_rod, n_step = 0.0, 0

        for step_i, idx in enumerate(order, 1):
            it = train_c[idx]
            prot = it["protein"]
            bt = move_protein_to_device(it, device)
            sb_lbl = sb_cache.get(prot)
            lr_pairs = sb_lbl["lr_pairs"].to(device) if sb_lbl is not None else None
            t_prot = super_teacher.get(prot)

            # Anti-Overfit Multi-Gear Curriculum: 55% Gear 3 + 45% Gear 0/1/2!
            r = random.random()
            if r < 0.55:
                g_name, t3d, pdict, cdict, kd_w = "gear3_gbn2", None, augment_probe_flagship(g3_tr_p.get(prot), True), augment_ctx(g3_tr_c.get(prot), True), 0.20
            elif r < 0.72:
                g_name, t3d, pdict, cdict, kd_w = "gear0", None, None, None, 0.40
            elif r < 0.88:
                g_name, t3d, pdict, cdict, kd_w = "gear1_dual", augment_traj3d(g1_traj.get(prot), True), augment_probe(g1_probe.get(prot), True), None, 0.30
            else:
                if prot in g2_4ps_traj:
                    g_name, t3d, pdict, cdict, kd_w = "gear2_4ps", augment_traj3d(g2_4ps_traj[prot], True), augment_probe_flagship(g3_tr_p.get(prot), True), augment_ctx(g3_tr_c.get(prot), True), 0.22
                else:
                    g_name, t3d, pdict, cdict, kd_w = "gear3_gbn2", None, augment_probe_flagship(g3_tr_p.get(prot), True), augment_ctx(g3_tr_c.get(prot), True), 0.20

            k_trm = 2 if random.random() < 0.70 else 3
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(bt, traj3d=t3d, probe_dict=pdict, ctx_dict=cdict, gear_meta=GEAR_META_V2[g_name].to(device), lr_pairs=lr_pairs, trm_steps=k_trm)
                l_rod = compute_rod_brier_loss(out["modes"], bt, ih20, h20_w, t_prot, kd_w=kd_w)
                l_sb = compute_shrimpback_loss(out["shrimpback"], sb_lbl, device)
                pi = out["future_pi"].float().clamp(min=1e-5)
                l_ent = -0.01 * (-(pi * torch.log(pi)).sum())
                l_hl = torch.zeros((), device=device)
                t_ref = g2_4ps_traj.get(prot, g1_traj.get(prot))
                if t_ref is not None:
                    ai_t = compute_atom_traj_invariants(t_ref, bt["heavy_pos"].size(0), device, torch.float32)
                    ri_t = compute_res_traj_invariants(ai_t, bt["heavy_res_idx"].long(), bt["heavy_atom_id"].long(), bt["ca_pos"].float(), t_ref, int(bt["n_res"]))
                    l_hl = 0.06 * (F.smooth_l1_loss(out["pred_atom_inv"].float(), ai_t) + F.smooth_l1_loss(out["pred_res_inv"].float(), ri_t))
                loss = (l_rod + 0.12 * l_sb + l_hl + l_ent) / grad_accum

            if torch.isfinite(loss):
                loss.backward(); run_rod += float(l_rod.item()); n_step += 1
            if step_i % grad_accum == 0 or step_i == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step(); opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for pe, p in zip(ema.parameters(), model.parameters()):
                        pe.mul_(0.988).add_(p, alpha=0.012)

        sched.step()
        vp3, vsb3 = evaluate_u25(ema, val_c, None, g3_vp, g3_vc, "gear3_gbn2", sb_cache, ih6, ih20, device, trm_steps=2)
        m3 = summarize_u20_preds(vp3)
        score = 0.70 * m3["e05_19M_H6"] + 0.30 * m3["e05_19M_H20"]
        tag = ""
        if score > best_score:
            best_score = score; best_ep = ep; best_state = copy.deepcopy(ema.state_dict())
            torch.save({"state_dict": best_state, "args": vars(args), "val_score": best_score, "epoch": ep}, OUT_DIR / f"{args.name}_best.pt")
            tag = " *BEST*"
        print(
            f"Ep {ep:02d}/{args.epochs} ({time.perf_counter()-t_ep:.1f}s) | loss={run_rod/max(n_step,1):.4f} | "
            f"VAL G3: H6={m3['e05_19M_H6']:.4f} H20={m3['e05_19M_H20']:.4f} P12={m3['e05_pair12_H6']:.4f} R7={m3['e05_res7_H6']:.4f} "
            f"AUC={m3['e05_auroc_H6']:.4f} SB_r={vsb3.get('lr_dd_r_all', 0):.3f}{tag}",
            flush=True,
        )

    ema.load_state_dict(best_state)
    print(f"\n=== FINAL STRICT ZERO-LEAK e05_test (49) [best_ep={best_ep}] ===", flush=True)
    vp25, _ = evaluate_u25(ema, val_c, None, g3_vp, g3_vc, "gear3_gbn2", sb_cache, ih6, ih20, device, trm_steps=2)
    cal25 = fit_val_stage3_cal(vp25)
    tp25_k2, tsb25 = evaluate_u25(ema, test_c, None, g3_tp, g3_tc, "gear3_gbn2", sb_cache, ih6, ih20, device, trm_steps=2)
    tp25_k3, _ = evaluate_u25(ema, test_c, None, g3_tp, g3_tc, "gear3_gbn2", sb_cache, ih6, ih20, device, trm_steps=3)
    t25_k2 = to_flat(apply_cal(tp25_k2, cal25))
    t25_k3 = to_flat(apply_cal(tp25_k3, cal25))
    m25_2, m25_3 = summarize_metrics(t25_k2), summarize_metrics(t25_k3)
    print(f"  [U25 SOLO K=2] H6={m25_2['e05_19M_H6']:.4f} H20={m25_2['e05_19M_H20']:.4f} P12={m25_2['e05_pair12_H6']:.4f} R7={m25_2['e05_res7_H6']:.4f} AUC={m25_2['e05_auroc_H6']:.4f} ECE={m25_2['e05_ece_H6']:.4f}", flush=True)
    print(f"  [U25 SOLO K=3] H6={m25_3['e05_19M_H6']:.4f} H20={m25_3['e05_19M_H20']:.4f} P12={m25_3['e05_pair12_H6']:.4f} R7={m25_3['e05_res7_H6']:.4f} AUC={m25_3['e05_auroc_H6']:.4f} ECE={m25_3['e05_ece_H6']:.4f}", flush=True)

    # Full orthogonal super-ensemble check!
    _, t18 = eval_u18_flagship(val_raw, test_raw, ih6, ih20, device)
    u21 = U21TriangleUnifiedCore(d=160, d_z=48, dropout=0.0).to(device).eval()
    u21.load_state_dict(torch.load(T8M1_DIR / "U21_T8M1_TriangleCore.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)
    vp, _ = evaluate_std_core(u21, val_c, None, g3_vp, "gear3_gbn2", sb_cache, ih6, ih20, device)
    tp, _ = evaluate_std_core(u21, test_c, None, g3_tp, "gear3_gbn2", sb_cache, ih6, ih20, device)
    t21 = to_flat(apply_cal(tp, fit_val_stage3_cal(vp))); del u21

    u22 = U22NextGenCore(d=160, d_z=48, dropout=0.0).to(device).eval()
    u22.load_state_dict(torch.load(T9M2_DIR / "U22_T9M2_NextGenCore.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)
    vp, _ = evaluate_u22(u22, val_c, None, g3_vp, "gear3_gbn2", sb_cache, ih6, ih20, device, trm_steps=2)
    tp, _ = evaluate_u22(u22, test_c, None, g3_tp, "gear3_gbn2", sb_cache, ih6, ih20, device, trm_steps=2)
    t22 = to_flat(apply_cal(tp, fit_val_stage3_cal(vp))); del u22

    u23 = U23FlagshipCore(d=160, d_z=48, dropout=0.0).to(device).eval()
    u23.load_state_dict(torch.load(T10M1_DIR / "U23_T10M1_DynTriFlagship.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)
    vp, _ = evaluate_u23(u23, val_c, None, g3_vp, "gear3_gbn2", sb_cache, ih6, ih20, device, trm_steps=3)
    tp, _ = evaluate_u23(u23, test_c, None, g3_tp, "gear3_gbn2", sb_cache, ih6, ih20, device, trm_steps=3)
    t23 = to_flat(apply_cal(tp, fit_val_stage3_cal(vp))); del u23

    ck24 = torch.load(T10M3_DIR / "U24_T10M3_EvoTriKedama.pt", map_location="cpu", weights_only=False)
    sd24 = ck24["state_dict"]
    u24 = U24EvoTriKedama(hidden_dim=160, d_pvec=16, d_z=48, dropout=0.0, bidir_latent=any(k.startswith("latent_to_pair.") for k in sd24), multiscale_allosteric=any(k.startswith("allosteric_attn.") for k in sd24)).to(device).eval()
    u24.load_state_dict(sd24, strict=True)
    t24 = to_flat(apply_cal(evaluate_u24(u24, test_raw, ih6, ih20, device), fit_val_stage3_cal(evaluate_u24(u24, val_raw, ih6, ih20, device)))); del u24

    gbdt_tp = torch.load(T10M5_DIR / "gbdt_19mode_preds.pt", map_location="cpu", weights_only=False)["test"]

    ens = {}
    base_neural = _blend_probs([t25_k3, t24, t18, t23, t22, t21], [0.25, 0.15, 0.15, 0.15, 0.12, 0.18])
    top4_neural = _blend_probs([t25_k3, t24, t18, t21], [0.30, 0.20, 0.25, 0.25])
    for ename, pr in [
        ("U25 + U21_S1 (50/50)", _blend_probs([t25_k3, t21], [0.5, 0.5])),
        ("U25 + U18 + U21_S1 (eq)", _blend_probs([t25_k3, t18, t21], [1/3, 1/3, 1/3])),
        ("Top4 Neural (U25+U24+U18+U21)", top4_neural),
        ("All6 Neural (U25+U24+U18+U23+U22+U21)", base_neural),
        ("All6 Neural + GBDT_P12(0.15)", _blend_p12_gbdt(base_neural, gbdt_tp, 0.15)),
        ("All6 Neural + GBDT_P12(0.20)", _blend_p12_gbdt(base_neural, gbdt_tp, 0.20)),
        ("Top4 Neural + GBDT_P12(0.15)", _blend_p12_gbdt(top4_neural, gbdt_tp, 0.15)),
    ]:
        me = summarize_metrics(pr)
        ens[ename] = me
        print(
            f"  [ENS {ename:38s}] H6={me['e05_19M_H6']:.4f} H20={me['e05_19M_H20']:.4f} "
            f"P12={me['e05_pair12_H6']:.4f} R7={me['e05_res7_H6']:.4f} AUC={me['e05_auroc_H6']:.4f} ECE={me['e05_ece_H6']:.4f}",
            flush=True,
        )

    results = {"name": args.name, "best_epoch": best_ep, "n_params_M": round(n_params / 1e6, 2), "u25_solo_k2": m25_2, "u25_solo_k3": m25_3, "shrimpback_test": tsb25, "ensembles": ens}
    torch.save({"state_dict": best_state, "cals": {"gear3_gbn2": cal25}, "args": vars(args), "results": results}, OUT_DIR / f"{args.name}.pt")
    (OUT_DIR / f"{args.name}_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {OUT_DIR / f'{args.name}_results.json'}", flush=True)


if __name__ == "__main__":
    main()
