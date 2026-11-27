"""MolCasta T3M-v1 — 6-Phenomena Probe-40 Extractor, Trainer, Copula Fitter & E05 Evaluator.

Modes:
  1. `--mode extract-probe`: Runs Dedicated Dual-Probe MD (`molcasta_probe_md_6phen.py`)
     on existing M01 base caches (`e05_test`, `val`, `train`) -> saves `cache/probe40_6phen/`.
     Reuses the existing 300-protein Drive base cache with ZERO re-downloads!
  2. `--mode train`: Trains unified 6-phenomena `MolCastaT3Mv1`, fits Stage-3 linear calibrators
     and phenomenon-specific 2-component time-decay copulas strictly on `val`, evaluates on
     strictly unseen E05 49 proteins, and exports self-contained `molcasta_t3m_v1.pt`.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
import torch
import torch.nn.functional as F

from common_rod import HORIZON_NS, MODES
from model_t3m_v1 import (
    H6_NS,
    KNOTS8,
    MolCastaT3Mv1,
    build_ctx_features,
    build_sparse_radius_graph,
    copula_pair_states,
    copula_sequence_probability,
)
from molcasta_probe_md_6phen import pick_openmm_platform, run_dual_probe_6phen_for_record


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


def extract_probe_split(cache_dir: Path, split: str, limit: int = 0):
    base_dir = cache_dir / "base" / split
    out_dir = cache_dir / "probe40_6phen" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(base_dir.glob("*.npz"))
    if limit > 0:
        files = files[:limit]
    platform = pick_openmm_platform()
    print(f"=== Extracting Probe-40 (6 phen) for {split}: {len(files)} proteins on {platform.getName()} ===", flush=True)
    times = []
    ok, fail = 0, 0
    for idx, f in enumerate(files, 1):
        prot = f.stem
        out_f = out_dir / f"{prot}.npz"
        if out_f.exists():
            ok += 1
            continue
        try:
            with np.load(f, allow_pickle=True) as rec:
                res = run_dual_probe_6phen_for_record(rec, platform=platform)
            np.savez_compressed(out_f, **res)
            sec = float(res["probe_elapsed_s"])
            err = float(res["probe_max_d0_err"])
            times.append(sec)
            ok += 1
            if idx % 10 == 0 or idx <= 3 or idx == len(files):
                eta = (len(files) - idx) * float(np.mean(times)) / 60.0
                print(f"  [{idx:03d}/{len(files)}] {prot:7s} | {sec:5.1f}s | d0_err={err:.4f}A | ETA={eta:.1f}m", flush=True)
        except Exception as e:
            fail += 1
            print(f"  [{idx:03d}/{len(files)}] {prot:7s} FAILED: {e}", flush=True)
    print(f"Split {split} done: ok={ok}, fail={fail}", flush=True)


def load_protein_item(base_npz: Path, probe_npz: Path, r_cut: float = 5.5, max_deg: int = 24) -> dict | None:
    if not base_npz.exists() or not probe_npz.exists():
        return None
    with np.load(base_npz, allow_pickle=True) as z, np.load(probe_npz, allow_pickle=True) as pz:
        pos = z["heavy_pos"].astype(np.float32)
        pos = pos - pos.mean(axis=0, keepdims=True)
        res_idx = z["heavy_res_idx"].astype(np.int64)
        edge_index, edge_meta = build_sparse_radius_graph(pos, res_idx, r_cut=r_cut, max_deg=max_deg)
        n_res = int(z["n_res"])
        item = {
            "protein": str(z["protein"]),
            "n_res": n_res,
            "heavy_pos": torch.from_numpy(pos),
            "heavy_atom_id": torch.from_numpy(z["heavy_atom_id"].astype(np.int64)),
            "heavy_res_id": torch.from_numpy(z["heavy_res_id"].astype(np.int64)),
            "heavy_elem_id": torch.from_numpy(z["heavy_elem_id"].astype(np.int64)),
            "heavy_res_idx": torch.from_numpy(res_idx),
            "node_scalar": torch.from_numpy(z["node_scalar"].astype(np.float32)),
            "edge_index": torch.from_numpy(edge_index),
            "edge_meta": torch.from_numpy(edge_meta),
        }
        for m in MODES:
            y = z[f"{m}_y"].astype(np.float32)
            if len(y) == 0:
                continue
            vm = pz[f"{m}_s1_valid"].astype(bool)
            if not vm.any():
                continue
            X = np.nan_to_num(z[f"{m}_X"].astype(np.float32)[vm], nan=0.0, posinf=0.0, neginf=0.0)
            orig_hc = np.nan_to_num(pz[f"{m}_origin_h_cos"].astype(np.float32)[vm], nan=0.0, posinf=0.0, neginf=0.0)
            X_aug = np.column_stack([X, orig_hc]).astype(np.float32)
            p40 = np.nan_to_num(pz[f"{m}_probe40"].astype(np.float32)[vm], nan=0.0, posinf=0.0, neginf=0.0)
            d0 = z[f"{m}_series"][vm, -1].astype(np.float32)
            ctx = np.nan_to_num(build_ctx_features(p40, orig_hc, d0, n_res), nan=0.0, posinf=0.0, neginf=0.0)
            eq = np.nan_to_num(z[f"{m}_eq_cont"].astype(np.float32)[vm, :3], nan=0.0, posinf=0.0, neginf=0.0)

            item[f"{m}_X"] = torch.from_numpy(X_aug)
            item[f"{m}_probe40"] = torch.from_numpy(p40)
            item[f"{m}_ctx"] = torch.from_numpy(ctx)
            item[f"{m}_y"] = torch.from_numpy(y[vm])
            item[f"{m}_eq"] = torch.from_numpy(eq)
            if m.startswith("hb"):
                item[f"{m}_pair_heavy"] = torch.from_numpy(z[f"{m}_pair_heavy"][vm].astype(np.int64))
            else:
                item[f"{m}_pair"] = torch.from_numpy(z[f"{m}_pair"][vm].astype(np.int64))
                if f"{m}_pair_heavy" in z:
                    item[f"{m}_pair_heavy"] = torch.from_numpy(z[f"{m}_pair_heavy"][vm].astype(np.int64))
    return item


def load_split(cache_dir: Path, split: str, limit: int = 0) -> list[dict]:
    base_dir = cache_dir / "base" / split
    probe_dir = cache_dir / "probe40_6phen" / split
    items = []
    for f in sorted(base_dir.glob("*.npz")):
        it = load_protein_item(f, probe_dir / f"{f.stem}.npz")
        if it is not None:
            items.append(it)
        if limit > 0 and len(items) >= limit:
            break
    return items


def fit_apply_scalers(train_items: list[dict], other_splits: list[list[dict]]) -> dict:
    stats = {}
    for m in MODES:
        stats[m] = {}
        for k in ("X", "probe40", "ctx"):
            arrs = [it[f"{m}_{k}"].numpy() for it in train_items if f"{m}_{k}" in it and len(it[f"{m}_{k}"]) > 0]
            if not arrs:
                continue
            cat = np.concatenate(arrs, axis=0)
            mu = cat.mean(axis=0).astype(np.float32)
            sd = np.maximum(cat.std(axis=0), 1e-4).astype(np.float32)
            stats[m][k] = (mu, sd)
            mu_t, sd_t = torch.from_numpy(mu), torch.from_numpy(sd)
            for sp in [train_items] + other_splits:
                for it in sp:
                    fk = f"{m}_{k}"
                    if fk in it and len(it[fk]) > 0:
                        it[fk] = ((it[fk] - mu_t) / sd_t).clamp(-10.0, 10.0)
    return stats


def to_device(it: dict, device: torch.device) -> dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in it.items()}


def compute_loss(out: dict, batch: dict, cont_weight: float = 0.4) -> tuple[torch.Tensor, int]:
    mode_w = {"hb_form": 1.0, "hb_diss": 1.0, "ct_form": 1.0, "ct_diss": 1.0, "sb_form": 1.5, "sb_diss": 1.5}
    total = None
    n_m = 0
    for m, pred in out.items():
        y = batch[f"{m}_y"]
        eq = batch[f"{m}_eq"]
        bce = F.binary_cross_entropy_with_logits(pred["logits"], y)
        cont = pred["cont"]
        loss_d = F.huber_loss(cont[:, :2], eq[:, :2].clamp(-6.0, 6.0), delta=1.0)
        loss_occ = F.binary_cross_entropy_with_logits(cont[:, 2], eq[:, 2].clamp(0.0, 1.0))
        lm = mode_w[m] * (bce + cont_weight * (loss_d + 0.5 * loss_occ))
        total = lm if total is None else (total + lm)
        n_m += 1
    if total is None:
        return torch.zeros((), device=batch["heavy_pos"].device, requires_grad=True), 0
    return total / max(n_m, 1), n_m


@torch.no_grad()
def predict_dataset(model: MolCastaT3Mv1, items: list[dict], device: torch.device, apply_stage3: bool = False) -> tuple[dict, float]:
    model.eval()
    buf = {m: {"knots": [], "logits": [], "y": [], "ctx": [], "prot": []} for m in MODES}
    times_ms = []
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    for it in items:
        b = to_device(it, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            out = model.forward_protein(b, apply_stage3=apply_stage3)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        prot = it["protein"]
        for m, pred in out.items():
            buf[m]["knots"].append(pred["knots"].float().cpu().numpy())
            buf[m]["logits"].append(pred["logits"].float().cpu().numpy())
            buf[m]["ctx"].append(pred["ctx"].float().cpu().numpy())
            buf[m]["y"].append(it[f"{m}_y"].numpy())
            buf[m]["prot"].append(np.full(len(it[f"{m}_y"]), prot, dtype=object))
    packed = {}
    for m in MODES:
        if not buf[m]["y"]:
            continue
        packed[m] = {
            "knots": np.concatenate(buf[m]["knots"], axis=0),
            "logits": np.concatenate(buf[m]["logits"], axis=0),
            "ctx": np.concatenate(buf[m]["ctx"], axis=0),
            "y": np.concatenate(buf[m]["y"], axis=0).astype(np.uint8),
            "prot": np.concatenate(buf[m]["prot"], axis=0),
        }
    return packed, (float(np.mean(times_ms)) if times_ms else 0.0)


def fit_stage3_calibrators(model: MolCastaT3Mv1, val_items: list[dict], device: torch.device, epochs: int = 80, lr: float = 0.03):
    raw_val, _ = predict_dataset(model, val_items, device, apply_stage3=False)
    interp = model.interp_h6.to(device)
    for m, d in raw_val.items():
        cal = model.calibrators[m].to(device)
        knots = torch.from_numpy(d["knots"]).to(device)
        ctx = torch.from_numpy(d["ctx"]).to(device)
        y = torch.from_numpy(d["y"].astype(np.float32)).to(device)
        wd = 5e-2 if m.startswith("sb") else 1e-2
        opt = torch.optim.AdamW(cal.parameters(), lr=lr, weight_decay=wd)
        cal.train()
        for _ in range(epochs):
            opt.zero_grad(set_to_none=True)
            k_cal = cal(knots, ctx)
            loss = F.binary_cross_entropy_with_logits(k_cal @ interp.T, y)
            loss.backward()
            opt.step()
        cal.eval()


def fit_2comp_copula_on_val(val_packed: dict) -> dict[str, list[float]]:
    """Fit phenomenon-specific 2-component time-decay copula (w0, w1, tau) strictly on val."""
    copulas = {}
    for m, d in val_packed.items():
        p = np.clip(expit(d["logits"].astype(np.float64)), 1e-6, 1.0 - 1e-6)
        y = d["y"].astype(np.uint8)

        def obj(z):
            wt = 0.98 * float(expit(z[0]))
            fr = float(expit(z[1]))
            tau = float(np.exp(np.clip(z[2], -1.0, 5.0)))
            seq_p = copula_sequence_probability(p, y, H6_NS, (wt * fr, wt * (1.0 - fr), tau))
            return float(-np.mean(np.log(np.clip(seq_p, 1e-12, 1.0))))

        res = minimize(obj, x0=[-0.5, -0.5, 2.5], method="Nelder-Mead", options={"maxiter": 160})
        wt = 0.98 * float(expit(res.x[0]))
        fr = float(expit(res.x[1]))
        tau = float(np.exp(np.clip(res.x[2], -1.0, 5.0)))
        copulas[m] = [float(wt * fr), float(wt * (1.0 - fr)), float(tau)]
        print(f"  Copula [{m:7s}] val fit: w0={wt*fr:.4f}, w1={wt*(1-fr):.4f}, tau={tau:.1f} ns", flush=True)
    return copulas


def eval_e05(packed: dict, copulas: dict[str, list[float]], e05_ref: dict | None = None) -> tuple[dict, float]:
    res = {}
    all_aps = []
    for m, d in packed.items():
        p = np.clip(expit(d["logits"].astype(np.float64)), 1e-6, 1.0 - 1e-6)
        y = d["y"].astype(np.uint8)
        per_h = {}
        for hi, h_ns in enumerate(HORIZON_NS):
            yh, ph = y[:, hi], p[:, hi]
            ap = float(average_precision_score(yh, ph))
            all_aps.append(ap)
            entry = {
                "auprc": ap,
                "auc": float(roc_auc_score(yh, ph)),
                "logloss": float(log_loss(yh, ph, labels=[0, 1])),
                "brier": float(brier_score_loss(yh, ph)),
                "ece": compute_ece(yh, ph),
            }
            if e05_ref and m in e05_ref and str(h_ns) in e05_ref[m]:
                ref = e05_ref[m][str(h_ns)]
                entry["e05_gbn2_ap"] = ref.get("gbn2_ap")
                entry["e05_real1ns_ap"] = ref.get("real1ns_ap")
                entry["e05_mdgen_ap"] = ref.get("mdgen_ap")
            per_h[str(h_ns)] = entry
        ll_indep = float(-np.mean(np.log(np.clip(copula_sequence_probability(p, y, H6_NS, (0.0, 0.0, 1.0)), 1e-12, 1.0))))
        ll_cop = float(-np.mean(np.log(np.clip(copula_sequence_probability(p, y, H6_NS, tuple(copulas[m])), 1e-12, 1.0))))
        res[m] = {
            "n_pairs": int(len(y)),
            "horizons": per_h,
            "copula_params": copulas[m],
            "seq6_logloss_indep": ll_indep,
            "seq6_logloss_copula": ll_cop,
        }
    return res, (float(np.mean(all_aps)) if all_aps else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("extract-probe", "train"), required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--split", default="train", help="For extract-probe: e05_test, val, or train")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", default="runs_t3m_v1")
    ap.add_argument("--e05-ref-json", default=None)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--hidden-dim", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261127)
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    if args.mode == "extract-probe":
        extract_probe_split(cache_dir, args.split, limit=args.limit)
        return

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_items = load_split(cache_dir, "train", limit=args.limit)
    val_items = load_split(cache_dir, "val")
    test_items = load_split(cache_dir, "e05_test")
    print(f"Loaded T3M-v1 splits: train={len(train_items)}, val={len(val_items)}, e05_test={len(test_items)}", flush=True)
    assert len(train_items) > 0 and len(val_items) > 0 and len(test_items) > 0

    scalers = fit_apply_scalers(train_items, [val_items, test_items])
    model = MolCastaT3Mv1(hidden_dim=args.hidden_dim, n_layers=args.n_layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    best_val = -1.0
    best_state = None
    t0 = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model.train()
        order = np.random.permutation(len(train_items))
        opt.zero_grad(set_to_none=True)
        losses = []
        for step, idx in enumerate(order, 1):
            b = to_device(train_items[int(idx)], device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model.forward_protein(b, apply_stage3=False)
                loss, nm = compute_loss(out, b)
            if nm == 0:
                continue
            (loss / args.grad_accum).backward()
            losses.append(float(loss.item()))
            if step % args.grad_accum == 0 or step == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        sched.step()

        if ep % 5 == 0 or ep == 1 or ep == args.epochs:
            val_packed, _ = predict_dataset(model, val_items, device, apply_stage3=False)
            val_aps = [
                float(average_precision_score(d["y"][:, hi], expit(d["logits"][:, hi])))
                for d in val_packed.values()
                for hi in range(6)
            ]
            val_macro = float(np.mean(val_aps))
            print(f"Epoch {ep:02d}/{args.epochs} | train_loss={np.mean(losses):.4f} | val_macro_AUPRC={val_macro:.4f}", flush=True)
            if val_macro > best_val:
                best_val = val_macro
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    fit_stage3_calibrators(model, val_items, device)
    val_cal, _ = predict_dataset(model, val_items, device, apply_stage3=True)
    copulas = fit_2comp_copula_on_val(val_cal)

    test_packed, infer_ms = predict_dataset(model, test_items, device, apply_stage3=True)
    e05_ref = json.loads(Path(args.e05_ref_json).read_text()) if args.e05_ref_json and Path(args.e05_ref_json).exists() else None
    metrics, macro_ap = eval_e05(test_packed, copulas, e05_ref)

    print(f"\n=== MolCasta T3M-v1 (All 6 Phenomena) E05 49-Protein Macro AUPRC: {macro_ap:.4f} ({infer_ms:.2f} ms/prot) ===", flush=True)
    for m in MODES:
        if m not in metrics:
            continue
        hs = metrics[m]["horizons"]
        print(
            f"  {m:8s} | 1ns={hs['1']['auprc']:.4f} 10ns={hs['10']['auprc']:.4f} "
            f"30ns={hs['30']['auprc']:.4f} 90ns={hs['90']['auprc']:.4f} | "
            f"6-step SeqLL: {metrics[m]['seq6_logloss_indep']:.4f} -> {metrics[m]['seq6_logloss_copula']:.4f}",
            flush=True,
        )

    # Export single self-contained public release checkpoint
    torch.save(
        {
            "version": "MolCasta-T3M-v1.0",
            "hidden_dim": args.hidden_dim,
            "n_layers": args.n_layers,
            "knots_ns": KNOTS8.tolist(),
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "scalers": scalers,
            "copulas": copulas,
        },
        out_dir / "molcasta_t3m_v1.pt",
    )
    preds_dump = {}
    for m, d in test_packed.items():
        preds_dump[f"{m}_logits"] = d["logits"].astype(np.float32)
        preds_dump[f"{m}_y"] = d["y"]
        preds_dump[f"{m}_prot"] = d["prot"].astype(str)
    np.savez_compressed(out_dir / "e05_test_preds.npz", **preds_dump)
    (out_dir / "results.json").write_text(
        json.dumps(
            {
                "version": "MolCasta-T3M-v1.0",
                "train_proteins": len(train_items),
                "val_proteins": len(val_items),
                "test_proteins": len(test_items),
                "macro_auprc_36cells": macro_ap,
                "infer_ms_per_protein": infer_ms,
                "elapsed_sec": float(time.perf_counter() - t0),
                "metrics": metrics,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"Saved release checkpoint & results to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
