"""T9M2 (Package 2): Full-Scratch Trainer & Evaluator for U22NextGenCore!

Trains U22 (mHC 4-stream + Engram + Block AttnRes + Looped Dynamic 2D Triangle + TRM(K) + Multi-Modal Futures K=4)
across ALL 4 gears with Dual-Teacher KD (`U18_Flagship + U21-G3`) + Brier Calibration + Shrimpback!
Also benchmarks TRM Test-Time Compute Scaling (`K=2` vs `K=3` recursive steps at inference!) and CPU FP32 latency!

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
OUT_DIR = ROOT / "experiments" / "T9M2_U22_NextGenCore"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for _p in (T6M2_DIR, T6M9_DIR, T7M1_DIR, T7M2_DIR, T8M1_DIR, OUT_DIR):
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
from model_u20 import compute_atom_traj_invariants, compute_res_traj_invariants
from eval_u20_plus_c3 import to_flat
from model_u21 import U21TriangleUnifiedCore
from train_u21 import attach_landscape_hess, compute_rod_brier_loss
from model_u22 import U22NextGenCore


@torch.no_grad()
def evaluate_u22(
    model: U22NextGenCore, items: list[dict], traj_c: dict | None, probe_c: dict | None,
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
        sbl = sb_cache.get(p)
        lp = sbl["lr_pairs"].to(device) if sbl is not None else None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(bt, traj3d=t3d, probe_dict=pd, gear_meta=gm, lr_pairs=lp, trm_steps=trm_steps)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--d", type=int, default=160)
    ap.add_argument("--d-z", type=int, default=48)
    ap.add_argument("--lr", type=float, default=7e-4)
    ap.add_argument("--seed", type=int, default=20261302)
    ap.add_argument("--name", type=str, default="U22_T9M2_NextGenCore")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== T9M2 (Package 2) Full-Scratch U22NextGenCore ({args.name}) | device={device} | epochs={args.epochs} ===", flush=True)

    t0 = time.perf_counter()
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

    # Build Dual 400ps GBn2 Teacher (0.5 U18_Flagship + 0.5 U21_T8M1 Gear 3!) on train 1,060
    u18_t = torch.load(TEACHER_PATH, map_location="cpu", weights_only=False)["probs"]
    u21_t = U21TriangleUnifiedCore(d=160, d_z=48, dropout=0.0).to(device)
    u21_t.load_state_dict(torch.load(T8M1_DIR / "U21_T8M1_TriangleCore.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)
    u21_t.eval()
    dual_teacher = {}
    with torch.no_grad():
        for it in train_c:
            p = it["protein"]
            bt = move_protein_to_device(it, device)
            lp = sb_cache[p]["lr_pairs"].to(device) if p in sb_cache else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                o3 = u21_t(bt, None, g3_tr_p[p], GEAR_META_V2["gear3_gbn2"].to(device), lp)
            dt_p = {}
            t18 = u18_t.get(p, {})
            for m, mp in o3["modes"].items():
                p21 = torch.sigmoid(mp["knots"].float()).cpu()
                dt_p[m] = (0.5 * p21 + 0.5 * t18[m].float()).to(torch.float16) if (m in t18 and t18[m].shape == p21.shape) else p21.to(torch.float16)
            dual_teacher[p] = dt_p
    del u21_t, u18_t
    torch.cuda.empty_cache()

    ih6 = torch.from_numpy(linear_interp_weights(H6_NS, KNOTS16)).to(device=device, dtype=torch.float32)
    ih20 = torch.from_numpy(linear_interp_weights(h20_ns, KNOTS16)).to(device=device, dtype=torch.float32)
    h20_w = torch.from_numpy(np.where(h20_ns >= 20.0, 1.25, 1.0).astype(np.float32)).to(device)
    h20_w = h20_w / h20_w.mean()

    model = U22NextGenCore(d=args.d, d_z=args.d_z, dropout=0.15).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"U22NextGenCore params: {n_params/1e6:.2f}M (setup {time.perf_counter()-t0:.1f}s)", flush=True)

    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=3e-4)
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
            t_prot = dual_teacher.get(prot)

            r = random.random()
            if r < 0.30:
                g_name, t3d, pdict, kd_w = "gear0", None, None, 0.35
            elif r < 0.42:
                g_name, t3d, pdict, kd_w = "gear1_3d", augment_traj3d(g1_traj.get(prot), True), None, 0.22
            elif r < 0.64:
                g_name, t3d, pdict, kd_w = "gear1_dual", augment_traj3d(g1_traj.get(prot), True), augment_probe(g1_probe.get(prot), True), 0.18
            elif r < 0.78 and prot in g2_4ps_traj:
                g_name, t3d, pdict, kd_w = "gear2_4ps", augment_traj3d(g2_4ps_traj[prot], True), augment_probe(g3_tr_p.get(prot), True), 0.12
            else:
                g_name, t3d, pdict, kd_w = "gear3_gbn2", None, augment_probe(g3_tr_p.get(prot), True), 0.10

            # Random TRM steps (2 or 3) during training so test-time K scaling works smoothly!
            k_trm = 2 if random.random() < 0.65 else 3
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(bt, traj3d=t3d, probe_dict=pdict, gear_meta=GEAR_META_V2[g_name].to(device), lr_pairs=lr_pairs, trm_steps=k_trm)
                l_rod = compute_rod_brier_loss(out["modes"], bt, ih20, h20_w, t_prot, kd_w=kd_w)
                l_sb = compute_shrimpback_loss(out["shrimpback"], sb_lbl, device)
                # Gentle entropy regularization on Multi-Modal Future weights pi (prevents mode collapse!)
                pi = out["future_pi"].float().clamp(min=1e-5)
                l_ent = -0.01 * (-(pi * torch.log(pi)).sum())
                l_hl = torch.zeros((), device=device)
                t_ref = g2_4ps_traj.get(prot, g1_traj.get(prot))
                if t_ref is not None:
                    ai_t = compute_atom_traj_invariants(t_ref, bt["heavy_pos"].size(0), device, torch.float32)
                    ri_t = compute_res_traj_invariants(ai_t, bt["heavy_res_idx"].long(), bt["heavy_atom_id"].long(), bt["ca_pos"].float(), t_ref, int(bt["n_res"]))
                    l_hl = 0.08 * (F.smooth_l1_loss(out["pred_atom_inv"].float(), ai_t) + F.smooth_l1_loss(out["pred_res_inv"].float(), ri_t))
                loss = (l_rod + 0.15 * l_sb + l_hl + l_ent) / grad_accum

            if torch.isfinite(loss):
                loss.backward(); run_rod += float(l_rod.item()); n_step += 1
            if step_i % grad_accum == 0 or step_i == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step(); opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for pe, p in zip(ema.parameters(), model.parameters()):
                        pe.mul_(0.988).add_(p, alpha=0.012)

        sched.step()
        vp0, _ = evaluate_u22(ema, val_c, None, None, "gear0", sb_cache, ih6, ih20, device, trm_steps=2)
        vp1, vsb1 = evaluate_u22(ema, val_c, g1_traj, g1_probe, "gear1_dual", sb_cache, ih6, ih20, device, trm_steps=2)
        vp2, _ = evaluate_u22(ema, val_c, g2_4ps_traj, g2_4ps_p, "gear2_4ps", sb_cache, ih6, ih20, device, trm_steps=2)
        vp3, _ = evaluate_u22(ema, val_c, None, g3_vp, "gear3_gbn2", sb_cache, ih6, ih20, device, trm_steps=2)
        m0, m1, m2, m3 = summarize_u20_preds(vp0), summarize_u20_preds(vp1), summarize_u20_preds(vp2), summarize_u20_preds(vp3)
        score = (m0["e05_19M_H6"] + m1["e05_19M_H6"] + m2["e05_19M_H6"] + m3["e05_19M_H6"]) / 4.0
        tag = ""
        if score > best_score:
            best_score = score; best_ep = ep; best_state = copy.deepcopy(ema.state_dict())
            torch.save({"state_dict": best_state, "args": vars(args), "val_score": best_score, "epoch": ep}, OUT_DIR / f"{args.name}_best.pt")
            tag = " *BEST*"
        print(
            f"Ep {ep:02d}/{args.epochs} ({time.perf_counter()-t_ep:.1f}s) | loss={run_rod/max(n_step,1):.4f} | "
            f"VAL H6: G0={m0['e05_19M_H6']:.4f} G1={m1['e05_19M_H6']:.4f} G2(4ps)={m2['e05_19M_H6']:.4f} G3(GBn2)={m3['e05_19M_H6']:.4f} "
            f"| H20(G3)={m3['e05_19M_H20']:.4f} SB_r={vsb1.get('lr_dd_r_all', 0):.3f}{tag}",
            flush=True,
        )

    ema.load_state_dict(best_state)
    # Also load C3 for zero-leak U22 + C3 comparison!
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

    results = {"name": args.name, "best_epoch": best_ep, "n_params_M": round(n_params / 1e6, 2), "gears_solo_k2": {}, "gears_solo_k3": {}, "gears_plus_c3": {}}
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
        vp, _ = evaluate_u22(ema, val_c, gtraj, vpc, gname, sb_cache, ih6, ih20, device, trm_steps=2)
        cal = fit_val_stage3_cal(vp)
        cals[gname] = cal
        tp2, tsb2 = evaluate_u22(ema, test_c, gtraj, tpc, gname, sb_cache, ih6, ih20, device, trm_steps=2)
        tp3, _ = evaluate_u22(ema, test_c, gtraj, tpc, gname, sb_cache, ih6, ih20, device, trm_steps=3)
        vp_f, tp2_f, tp3_f = to_flat(apply_cal(vp, cal)), to_flat(apply_cal(tp2, cal)), to_flat(apply_cal(tp3, cal))
        ms2 = summarize_metrics(tp2_f)
        ms3 = summarize_metrics(tp3_f)
        w = _fit_val_weights([vp_f, c3_vp])
        mc = summarize_metrics(_blend_preds([tp2_f, c3_tp], w))
        results["gears_solo_k2"][gname] = {"e05_test": ms2, "shrimpback_test": tsb2}
        results["gears_solo_k3"][gname] = ms3
        results["gears_plus_c3"][gname] = mc
        print(
            f"  [{gname:10s}] SOLO(K=2): H6={ms2['e05_19M_H6']:.4f} H20={ms2['e05_19M_H20']:.4f} P12={ms2['e05_pair12_H6']:.4f} R7={ms2['e05_res7_H6']:.4f} AUC={ms2['e05_auroc_H6']:.4f} ECE={ms2['e05_ece_H6']:.4f} | "
            f"K=3: H6={ms3['e05_19M_H6']:.4f} | +C3: H6={mc['e05_19M_H6']:.4f} H20={mc['e05_19M_H20']:.4f} AUC={mc['e05_auroc_H6']:.4f}",
            flush=True,
        )

    m_cpu = copy.deepcopy(ema).cpu().float().eval()
    _ = m_cpu(test_c[0], None, None, GEAR_META_V2["gear0"], sb_cache[test_c[0]["protein"]]["lr_pairs"], trm_steps=2)
    t_g0 = []
    for it in test_c[:15]:
        ts = time.perf_counter()
        _ = m_cpu(it, None, None, GEAR_META_V2["gear0"], sb_cache[it["protein"]]["lr_pairs"], trm_steps=2)
        t_g0.append((time.perf_counter() - ts) * 1000.0)
    results["cpu_g0_ms"] = round(float(np.mean(t_g0)), 1)
    print(f"  [CPU FP32 Latency] U22 Gear0 (K=2) = {results['cpu_g0_ms']:.1f} ms!", flush=True)

    torch.save({"state_dict": best_state, "cals": cals, "args": vars(args), "results": results}, OUT_DIR / f"{args.name}.pt")
    (OUT_DIR / f"{args.name}_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {OUT_DIR / f'{args.name}_results.json'}", flush=True)


if __name__ == "__main__":
    main()
