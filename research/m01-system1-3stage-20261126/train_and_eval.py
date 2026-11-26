"""MolCasta M01 — Unified Trainer & Strict E05 49-Protein Head-to-Head Evaluator.

Trains any of the 3 arms on ATLAS train (up to ~1,200 proteins):
  - Arm 1 (`system1_0ps`) : Pure System 1 (0 ps MD, full-atom SE(3) EGNN, ~10 ms/prot)
  - Arm 2 (`raw_100ps`)   : Stage 1 100 ps GBn2 + static MLP only (no 3D GNN)
  - Arm 3 (`full_3stage`) : Full 3-Stage (Stage 1 100 ps GBn2 -> Stage 2 3D EGNN + Symmetric ROD -> Stage 3 Uncertainty Calibration)

Fits Stage 3 Uncertainty-Aware Calibration strictly on held-out `val` proteins, then evaluates on
the strictly unseen `E05` 49-protein test pack across all 6 phenomena x 6 horizons (1, 5, 10, 30, 50, 90 ns),
comparing directly against E05's exact reference table (Static, Explicit 1ns MD, 4x100ps GBn2, MDGen, Hybrid)
and reporting exact GPU inference latency (ms/protein) and calibration quality (AUC, AUPRC, Brier, LogLoss, ECE).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F

from common_rod import HORIZON_NS, MODES
from model_3stage import MolCasta3StageModel, build_sparse_radius_graph


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return float("nan")
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if m.any():
            ece += (m.sum() / n) * abs(float(y_true[m].mean()) - float(y_prob[m].mean()))
    return float(ece)


def load_protein_tensors(prot: str, base_npz: Path, s1_npz: Path | None,
                         require_stage1: bool, r_cut: float = 5.5, max_deg: int = 24) -> dict | None:
    if not base_npz.exists():
        return None
    if require_stage1 and (s1_npz is None or not s1_npz.exists()):
        return None

    with np.load(base_npz, allow_pickle=True) as z:
        pos = z["heavy_pos"].astype(np.float32)
        pos = pos - pos.mean(axis=0, keepdims=True)
        res_idx = z["heavy_res_idx"].astype(np.int64)
        edge_index, edge_meta = build_sparse_radius_graph(pos, res_idx, r_cut=r_cut, max_deg=max_deg)

        item = {
            "protein": str(z["protein"]),
            "n_res": int(z["n_res"]),
            "heavy_pos": torch.from_numpy(pos),
            "heavy_atom_id": torch.from_numpy(z["heavy_atom_id"].astype(np.int64)),
            "heavy_res_id": torch.from_numpy(z["heavy_res_id"].astype(np.int64)),
            "heavy_elem_id": torch.from_numpy(z["heavy_elem_id"].astype(np.int64)),
            "heavy_res_idx": torch.from_numpy(res_idx),
            "node_scalar": torch.from_numpy(z["node_scalar"].astype(np.float32)),
            "edge_index": torch.from_numpy(edge_index),
            "edge_meta": torch.from_numpy(edge_meta),
        }
        s1_z = np.load(s1_npz, allow_pickle=True) if (s1_npz is not None and s1_npz.exists()) else None
        try:
            for m in MODES:
                X = z[f"{m}_X"].astype(np.float32)
                y = z[f"{m}_y"].astype(np.float32)
                eq = z[f"{m}_eq_cont"].astype(np.float32)  # (N, 5)
                if len(y) == 0:
                    continue
                if s1_z is not None:
                    vm = s1_z[f"{m}_s1_valid"].astype(bool)
                    s1 = s1_z[f"{m}_s1"].astype(np.float32)
                else:
                    vm = np.ones(len(y), dtype=bool)
                    s1 = None
                if not vm.any():
                    continue
                # Sanitize any rare NaN/inf
                X = np.nan_to_num(X[vm], nan=0.0, posinf=0.0, neginf=0.0)
                eq_v = np.nan_to_num(eq[vm, :3], nan=0.0, posinf=0.0, neginf=0.0)  # [d_mean_all-d0, d_mean_long-d0, occ_all]
                item[f"{m}_X"] = torch.from_numpy(X)
                item[f"{m}_y"] = torch.from_numpy(y[vm])
                item[f"{m}_eq"] = torch.from_numpy(eq_v)
                item[f"{m}_valid_mask"] = vm
                if m.startswith("hb"):
                    item[f"{m}_pair_heavy"] = torch.from_numpy(z[f"{m}_pair_heavy"][vm].astype(np.int64))
                else:
                    item[f"{m}_pair"] = torch.from_numpy(z[f"{m}_pair"][vm].astype(np.int64))
                    if f"{m}_pair_heavy" in z:
                        item[f"{m}_pair_heavy"] = torch.from_numpy(z[f"{m}_pair_heavy"][vm].astype(np.int64))
                if s1 is not None:
                    s1_v = np.nan_to_num(s1[vm], nan=0.0, posinf=0.0, neginf=0.0)
                    item[f"{m}_s1"] = torch.from_numpy(s1_v)
        finally:
            if s1_z is not None:
                s1_z.close()
    return item


def to_device(item: dict, device: torch.device) -> dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in item.items()}


def compute_loss(out: dict, batch: dict, cont_weight: float = 0.4) -> tuple[torch.Tensor, int]:
    total = None
    n_modes = 0
    # Weight rare salt-bridge modes slightly higher so gradients stay balanced across all 6 phenomena
    mode_w = {
        "hb_form": 1.0, "hb_diss": 1.0,
        "ct_form": 1.0, "ct_diss": 1.0,
        "sb_form": 1.5, "sb_diss": 1.5,
    }
    for m, pred in out.items():
        y = batch[f"{m}_y"]
        eq = batch[f"{m}_eq"]
        bce = F.binary_cross_entropy_with_logits(pred["logits"], y)
        # Continuous 0-100 ns equilibrium targets: [d_mean_all-d0, d_mean_long-d0, occ_all]
        cont = pred["cont"]
        loss_d = F.huber_loss(cont[:, :2], eq[:, :2].clamp(-6.0, 6.0), delta=1.0)
        loss_occ = F.binary_cross_entropy_with_logits(cont[:, 2], eq[:, 2].clamp(0.0, 1.0))
        loss_m = mode_w[m] * (bce + cont_weight * (loss_d + 0.5 * loss_occ))
        total = loss_m if total is None else (total + loss_m)
        n_modes += 1
    if total is None:
        return torch.zeros((), device=batch["heavy_pos"].device, requires_grad=True), 0
    return total / max(n_modes, 1), n_modes


@torch.no_grad()
def predict_dataset(model: MolCasta3StageModel, items: list[dict],
                    device: torch.device, apply_stage3: bool = False,
                    use_amp: bool = True) -> tuple[dict, float]:
    model.eval()
    buf = {m: {"logits": [], "y": [], "unc": [], "prot": []} for m in MODES}
    times_ms = []
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    for it in items:
        b = to_device(it, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(use_amp and device.type == "cuda")):
            out = model.forward_protein(b, apply_stage3=apply_stage3)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

        prot = it["protein"]
        for m, pred in out.items():
            buf[m]["logits"].append(pred["logits"].float().cpu().numpy())
            buf[m]["unc"].append(pred["unc"].float().cpu().numpy())
            buf[m]["y"].append(it[f"{m}_y"].numpy())
            buf[m]["prot"].append(np.full(len(it[f"{m}_y"]), prot, dtype=object))

    packed = {}
    for m in MODES:
        if not buf[m]["y"]:
            continue
        packed[m] = {
            "logits": np.concatenate(buf[m]["logits"], axis=0),
            "unc": np.concatenate(buf[m]["unc"], axis=0),
            "y": np.concatenate(buf[m]["y"], axis=0).astype(np.uint8),
            "prot": np.concatenate(buf[m]["prot"], axis=0),
        }
    mean_ms = float(np.mean(times_ms)) if times_ms else 0.0
    return packed, mean_ms


def fit_stage3_calibrators(model: MolCasta3StageModel, val_items: list[dict],
                           device: torch.device, epochs: int = 80, lr: float = 0.03) -> dict:
    """Fit Stage 3 uncertainty-aware calibrators strictly on held-out val proteins."""
    raw_val, _ = predict_dataset(model, val_items, device, apply_stage3=False)
    report = {}
    for m in MODES:
        if m not in raw_val or len(raw_val[m]["y"]) < 20:
            continue
        logits_t = torch.from_numpy(raw_val[m]["logits"]).to(device)
        unc_t = torch.from_numpy(raw_val[m]["unc"]).to(device)
        y_t = torch.from_numpy(raw_val[m]["y"].astype(np.float32)).to(device)

        cal = model.calibrators[m].to(device)
        cal.train()
        # Stronger weight decay when a phenomenon (like sb_diss) has few val rows
        wd = 0.5 if len(raw_val[m]["y"]) < 300 else 0.05
        opt = torch.optim.AdamW(cal.parameters(), lr=lr, weight_decay=wd)
        with torch.no_grad():
            nll_before = float(F.binary_cross_entropy_with_logits(logits_t, y_t).item())
        for _ in range(epochs):
            opt.zero_grad()
            cal_logits = cal(logits_t, unc_t)
            p = torch.sigmoid(cal_logits)
            loss = F.binary_cross_entropy_with_logits(cal_logits, y_t) + 0.5 * F.mse_loss(p, y_t)
            loss.backward()
            opt.step()
        cal.eval()
        with torch.no_grad():
            nll_after = float(F.binary_cross_entropy_with_logits(cal(logits_t, unc_t), y_t).item())
        report[m] = {"val_nll_before": nll_before, "val_nll_after": nll_after}
    return report


def evaluate_packed(packed: dict, e05_ref: dict | None = None) -> tuple[dict, float]:
    """Compute exact per-mode x per-horizon metrics + E05 recovery % against Explicit 1ns MD."""
    res = {}
    macro_auprcs = []
    for m in MODES:
        if m not in packed:
            continue
        logits = packed[m]["logits"]
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        Y = packed[m]["y"]
        res[m] = {"n_candidates": int(len(Y)), "horizons": {}}
        for hi, h_ns in enumerate(HORIZON_NS):
            y = Y[:, hi]
            p = probs[:, hi]
            if y.sum() == 0 or y.sum() == len(y):
                continue
            ap = float(average_precision_score(y, p))
            auc = float(roc_auc_score(y, p))
            brier = float(brier_score_loss(y, p))
            ll = float(log_loss(y, np.clip(p, 1e-6, 1.0 - 1e-6)))
            ece = compute_ece(y, p)
            macro_auprcs.append(ap)
            entry = {"auc": auc, "auprc": ap, "brier": brier, "logloss": ll, "ece": ece, "pos_rate": float(y.mean())}

            # Compare directly against E05 exact paired benchmark if provided
            if e05_ref and m in e05_ref.get("phenomena", {}):
                ds = e05_ref["phenomena"][m]["downstream"].get(str(h_ns))
                if ds:
                    ap_s = ds["ap"]["static"]
                    ap_r = ds["ap"]["real_1ns"]
                    g_r = ap_r - ap_s
                    entry["e05_static_ap"] = ap_s
                    entry["e05_real1ns_ap"] = ap_r
                    entry["e05_gbn2_ap"] = ds["ap"]["gbn2_all7"]
                    entry["e05_mdgen_ap"] = ds["ap"]["mdgen_full"]
                    entry["e05_hybrid_ap"] = ds["ap"]["hybrid_all"]
                    entry["delta_vs_gbn2"] = ap - ds["ap"]["gbn2_all7"]
                    entry["delta_vs_mdgen"] = ap - ds["ap"]["mdgen_full"]
                    entry["recovery_vs_real1ns"] = float((ap - ap_s) / g_r) if g_r > 1e-6 else float("nan")
            res[m]["horizons"][str(h_ns)] = entry
    macro = float(np.mean(macro_auprcs)) if macro_auprcs else 0.0
    return res, macro


def print_headline_table(arm: str, metrics: dict, infer_ms: float):
    print(f"\n================ {arm.upper()} | E05 Test Summary (Stage2+3 latency: {infer_ms:.2f} ms/protein) ================", flush=True)
    print(f"{'Mode':<8} {'H_ns':>4} | {'AUPRC':>7} {'AUC':>7} {'LogL':>7} {'ECE':>6} | {'E05_St':>7} {'E05_1ns':>7} {'GBn2':>7} {'MDGen':>7} | {'dGBn2':>7} {'Rec%':>6}", flush=True)
    print("-" * 102, flush=True)
    for m in MODES:
        if m not in metrics:
            continue
        for h_ns in (1, 10, 30, 90):
            e = metrics[m]["horizons"].get(str(h_ns))
            if not e:
                continue
            st = e.get("e05_static_ap", float("nan"))
            r1 = e.get("e05_real1ns_ap", float("nan"))
            gb = e.get("e05_gbn2_ap", float("nan"))
            mg = e.get("e05_mdgen_ap", float("nan"))
            dg = e.get("delta_vs_gbn2", float("nan"))
            rc = e.get("recovery_vs_real1ns", float("nan")) * 100.0
            print(
                f"{m:<8} {h_ns:>4} | {e['auprc']:>7.4f} {e['auc']:>7.4f} {e['logloss']:>7.4f} {e['ece']:>6.4f} | "
                f"{st:>7.4f} {r1:>7.4f} {gb:>7.4f} {mg:>7.4f} | {dg:>+7.4f} {rc:>5.1f}%",
                flush=True,
            )


def load_split_items(cache_dir: Path, split: str, require_stage1: bool, limit: int = 0) -> list[dict]:
    base_dir = cache_dir / "base" / split
    s1_dir = cache_dir / "stage1" / split
    files = sorted(base_dir.glob("*.npz"))
    items = []
    for f in files:
        p = f.stem
        s1_f = s1_dir / f"{p}.npz"
        it = load_protein_tensors(p, f, s1_f, require_stage1=require_stage1)
        if it is not None:
            items.append(it)
        if limit > 0 and len(items) >= limit:
            break
    return items


def fit_and_apply_feature_scaler(train_items: list[dict], other_splits: list[list[dict]],
                                 use_stage1: bool) -> dict:
    """Standardize static X and Stage 1 features using train-split statistics only (zero leak)."""
    stats = {}
    keys = ["X", "s1"] if use_stage1 else ["X"]
    for m in MODES:
        stats[m] = {}
        for k in keys:
            arrs = [it[f"{m}_{k}"].numpy() for it in train_items if f"{m}_{k}" in it and len(it[f"{m}_{k}"]) > 0]
            if not arrs:
                continue
            cat = np.concatenate(arrs, axis=0)
            mu = cat.mean(axis=0).astype(np.float32)
            sd = np.maximum(cat.std(axis=0), 1e-4).astype(np.float32)
            stats[m][k] = (mu, sd)
            mu_t, sd_t = torch.from_numpy(mu), torch.from_numpy(sd)
            for split_items in [train_items] + other_splits:
                for it in split_items:
                    fk = f"{m}_{k}"
                    if fk in it and len(it[fk]) > 0:
                        it[fk] = ((it[fk] - mu_t) / sd_t).clamp(-10.0, 10.0)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--arm", choices=("static_1d", "system1_0ps", "raw_100ps", "full_3stage"), required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--e05-ref-json", default=None)
    ap.add_argument("--max-train-proteins", type=int, default=0, help="0 = use all cached train proteins")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--hidden-dim", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261126)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    require_s1 = args.arm in ("raw_100ps", "full_3stage")

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir) / f"{args.arm}_n{args.max_train_proteins or 'all'}"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    train_items = load_split_items(cache_dir, "train", require_stage1=require_s1, limit=args.max_train_proteins)
    val_items = load_split_items(cache_dir, "val", require_stage1=require_s1)
    test_items = load_split_items(cache_dir, "e05_test", require_stage1=require_s1)

    assert len(train_items) >= 1, f"No train items found in {cache_dir}"
    if not val_items:
        # Fallback for tiny smoke tests: carve 1 protein from train for val
        val_items = [train_items[-1]]
        if len(train_items) > 1:
            train_items = train_items[:-1]

    print(
        f"[M01 {args.arm}] device={device} | train={len(train_items)} | val={len(val_items)} | "
        f"e05_test={len(test_items)} | loaded in {time.time()-t0:.1f}s",
        flush=True,
    )
    feat_scaler = fit_and_apply_feature_scaler(train_items, [val_items, test_items], use_stage1=require_s1)

    model = MolCasta3StageModel(
        arm=args.arm,
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
        pair_dim=args.hidden_dim,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params:,}", flush=True)

    # Optimize Stage 2 backbone + heads (Stage 3 calibrators stay frozen until val fitting!)
    stage2_params = [p for n, p in model.named_parameters() if not n.startswith("calibrators.")]
    opt = torch.optim.AdamW(stage2_params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1), eta_min=args.lr * 0.05)

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    best_val_ap = -1.0
    best_state = None
    rng = np.random.default_rng(args.seed)

    for ep in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.time()
        order = rng.permutation(len(train_items))
        opt.zero_grad(set_to_none=True)
        ep_loss = 0.0
        n_steps = 0

        for step_i, idx in enumerate(order, 1):
            b = to_device(train_items[int(idx)], device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model.forward_protein(b, apply_stage3=False)
                loss, n_m = compute_loss(out, b)
            if n_m == 0:
                continue
            ep_loss += float(loss.item())
            n_steps += 1
            scaled_loss = loss / args.grad_accum
            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            if step_i % args.grad_accum == 0 or step_i == len(order):
                if scaler.is_enabled():
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(stage2_params, 2.0)
                if scaler.is_enabled():
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True)
        sched.step()

        val_packed, _ = predict_dataset(model, val_items, device, apply_stage3=False, use_amp=use_amp)
        _, val_macro_ap = evaluate_packed(val_packed)
        if val_macro_ap > best_val_ap:
            best_val_ap = val_macro_ap
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            print(
                f"  Epoch {ep:3d}/{args.epochs} | train_loss={ep_loss/max(n_steps,1):.4f} | "
                f"val_macro_AUPRC={val_macro_ap:.4f} (best={best_val_ap:.4f}) | {time.time()-ep_t0:.1f}s",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    # Fit Stage 3 uncertainty-aware calibrators strictly on held-out val proteins
    s3_report = fit_stage3_calibrators(model, val_items, device)
    print(f"  Stage 3 val calibration: {json.dumps({k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in s3_report.items()})}", flush=True)

    torch.save({
        "arm": args.arm, "args": vars(args), "state_dict": model.state_dict(),
        "feat_scaler": {m: {k: (v[0].tolist(), v[1].tolist()) for k, v in d.items()} for m, d in feat_scaler.items()},
    }, out_dir / "checkpoint.pt")

    e05_ref = json.loads(Path(args.e05_ref_json).read_text(encoding="utf-8")) if (args.e05_ref_json and Path(args.e05_ref_json).exists()) else None
    summary = {
        "arm": args.arm,
        "n_train": len(train_items),
        "n_val": len(val_items),
        "n_test": len(test_items),
        "n_params": n_params,
        "best_val_macro_auprc": best_val_ap,
        "stage3_val_report": s3_report,
    }
    if test_items:
        test_raw, ms_raw = predict_dataset(model, test_items, device, apply_stage3=False, use_amp=use_amp)
        test_cal, ms_cal = predict_dataset(model, test_items, device, apply_stage3=True, use_amp=use_amp)
        m_raw, macro_raw = evaluate_packed(test_raw, e05_ref=e05_ref)
        m_cal, macro_cal = evaluate_packed(test_cal, e05_ref=e05_ref)
        summary["test_infer_ms_per_protein"] = ms_cal
        summary["test_macro_auprc_raw"] = macro_raw
        summary["test_macro_auprc_cal"] = macro_cal
        summary["test_metrics_raw"] = m_raw
        summary["test_metrics_cal"] = m_cal
        print_headline_table(f"{args.arm} (calibrated)", m_cal, ms_cal)
        # Save exact calibrated test predictions for paired bootstrap CIs vs E05 / Raw MD
        pred_dump = {}
        for m, d in test_cal.items():
            pred_dump[f"{m}_logits"] = d["logits"].astype(np.float32)
            pred_dump[f"{m}_y"] = d["y"].astype(np.uint8)
            pred_dump[f"{m}_prot"] = d["prot"].astype(str)
        np.savez_compressed(out_dir / "test_preds.npz", **pred_dump)

    (out_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved results -> {out_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
