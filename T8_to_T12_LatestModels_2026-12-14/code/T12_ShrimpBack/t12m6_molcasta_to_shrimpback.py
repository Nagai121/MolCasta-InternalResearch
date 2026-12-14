"""T12M6: Forward Coupling (MolCasta 19-Mode Phenomena + ESM-2 650M + SASA42 -> ShrimpBack Collective-Domain ProperES Net)!

Key Architectural Innovation (Mode-Spatial Activity Projection):
  - Instead of global mean pooling (which loses WHERE on the protein contacts break), T12M6 projects per-residue
    MolCasta phenomenon activity (16-knot Pair-8 breaking/forming + Res-7 pocket/SASA/rot/SS + ESM-2 650M + SASA42)
    DIRECTLY onto each of the M=24 exact ANM collective modes using each mode's spatial displacement profile ||U_m(i)||!
  - If MolCasta predicts loop L has high `hb_diss` / `pocket_open`, the generator excites the EXACT collective modes
    that move loop L, followed by local SE(3)-equivariant refinement!

Strict Zero-Leak Head-to-Head on `e05_test` (all 49 proteins with 3-replica 100 ns explicit MD):
  - Model 1 (`Base_ANM24`):       Pure static X0 + M=24 ANM modes (no MolCasta, no ESM, no SASA42)
  - Model 2 (`MolCastaCoupled`):  Full MolCasta 16-knot phenomena + ESM-2 650M + SASA42 + Mode-Spatial Projection!
"""
from __future__ import annotations

import copy
import glob
import json
import math
import os
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")

ROOT = Path(r"d:\KineScope")
T12_DIR = ROOT / "experiments" / "T12_ShrimpBack_Iterative"
T6M2_DIR = ROOT / "experiments" / "T6M2_FlashGuidanceGen"
T10M4_DIR = ROOT / "experiments" / "T10M4_ESM650M_U25"
T11M2_DIR = ROOT / "experiments" / "T11M2_Res7_CausalGraph"
T11M3_DIR = ROOT / "experiments" / "T11M3_MultiRadiusSASA"
SB_COORD = T12_DIR / "shrimpback_ref" / "coordinate" / "impl"
SB_EXT = T12_DIR / "shrimpback_ref" / "coordinate" / "extension" / "impl"
for _p in (T12_DIR, T6M2_DIR, SB_COORD, SB_EXT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import landmark_lib
from train_t6m2_pattern import KNOTS16, linear_interp_weights, load_t6m2_splits
from t12m1_extract_and_audit import HORIZONS_NS, audit_predictions_shrimpback, extract_protein_ca
from t12m2_train_landmark_gen import (
    EquivariantGeoLayer, LandmarkEnergyNet,
    physical_manifold_loss, proper_energy_score_loss,
)
from t12m4_collective_domain_gen import compute_anm_modes_np

N_MODES = 24


def build_e05_coupled_dataset() -> dict:
    ds_path = T12_DIR / "t12m6_e05_coupled_dataset.pt"
    if ds_path.exists():
        print(f"Loaded {ds_path}", flush=True)
        return torch.load(ds_path, map_location="cpu", weights_only=False)

    t0 = time.perf_counter()
    print("=== Building T12M6 Zero-Leak MolCasta-Coupled Dataset (train + val + e05_test) ===", flush=True)
    _, val_c, test_c, _, _, _, _ = load_t6m2_splits(need_train=False)
    e05_ids = [d["protein"] for d in test_c]
    val_ids = [d["protein"] for d in val_c]

    xtc_dirs = {}
    for p in glob.glob(r"d:\KineScope\experiments\shared_data\**\*.xtc", recursive=True):
        d = Path(p).parent
        xtc_dirs[d.name] = d

    k16_tr = torch.load(T11M2_DIR / "k16_causal_train.pt", map_location="cpu", weights_only=False)
    k16_va = torch.load(T11M2_DIR / "k16_causal_val.pt", map_location="cpu", weights_only=False)
    k16_te = torch.load(T11M2_DIR / "k16_causal_test.pt", map_location="cpu", weights_only=False)

    # Reuse already-extracted 260 train proteins from t12_ca_dataset.pt (all 260 are in k16_tr & esm650!)
    t12_old = torch.load(T12_DIR / "t12_ca_dataset.pt", map_location="cpu", weights_only=False)
    train_items = [it for it in t12_old["train"] if it["protein"] in k16_tr]
    train_set = {it["protein"] for it in train_items}

    # Val: all val_c proteins with XTC + extra held-out atlas_scale proteins in k16_tr not in train_set (up to 28)
    val_items = []
    for pid in val_ids:
        if pid in xtc_dirs and pid in k16_va:
            it = extract_protein_ca(xtc_dirs[pid], pid, max_res=420)
            if it is not None:
                val_items.append(it)
    for pid in sorted(k16_tr.keys()):
        if len(val_items) >= 28:
            break
        if pid not in train_set and pid not in e05_ids and pid not in val_ids and pid in xtc_dirs:
            it = extract_protein_ca(xtc_dirs[pid], pid, max_res=350)
            if it is not None:
                val_items.append(it)

    # Test: ALL e05_test proteins (49 total!)
    test_items = []
    for pid in e05_ids:
        if pid in xtc_dirs and pid in k16_te:
            it = extract_protein_ca(xtc_dirs[pid], pid, max_res=550)
            if it is not None:
                test_items.append(it)

    print(f"Extracted train={len(train_items)}, val={len(val_items)}, e05_test={len(test_items)} in {time.perf_counter()-t0:.1f}s!", flush=True)
    ds = {"horizons_ns": HORIZONS_NS, "train": train_items, "val": val_items, "test": test_items}
    torch.save(ds, ds_path)
    return ds


def extract_molcasta_cond_all_horizons(
    pid: str, n_res: int, k16_entry: dict, esm_d: dict, sasa42_d: dict, ih_mat: np.ndarray,
) -> torch.Tensor:
    """Build (T, N, 108) tensor of [MolCasta Pair-16 + Res-7 prob + Res-7 mean-integral (30d) + ESM650(38d) + SASA42(42d)]."""
    # pair_t: (R, 16_knots, 16_ch), r7_logits: (R, 7_modes, 5_cores, 16_knots)
    pt = k16_entry["pair_t"].float().numpy()  # (R, 16, 16)
    r7_lg = k16_entry["r7_logits"].float().numpy().mean(axis=2)  # (R, 7, 16) mean across 5 cores
    r7_p = 1.0 / (1.0 + np.exp(-np.clip(r7_lg, -15.0, 15.0)))    # (R, 7, 16)

    # Handle minor length mismatch if any
    R_k = pt.shape[0]
    if R_k != n_res:
        m = min(R_k, n_res)
        pt_pad = np.zeros((n_res, 16, 16), dtype=np.float32); pt_pad[:m] = pt[:m]
        r7_pad = np.zeros((n_res, 7, 16), dtype=np.float32); r7_pad[:m] = r7_p[:m]
        pt, r7_p = pt_pad, r7_pad

    # Static ESM650 (PCA-32 + 6 cstats = 38d) + SASA42 (42d) = 80d
    pca32 = esm_d["pca128"][pid].float().numpy()[:, :32]
    cstats = esm_d["cstats_1d"][pid].float().numpy()
    sg42 = sasa42_d[pid].float().numpy()
    stat80 = np.zeros((n_res, 80), dtype=np.float32)
    m_s = min(n_res, len(pca32), len(sg42))
    stat80[:m_s] = np.concatenate([pca32[:m_s], cstats[:m_s], sg42[:m_s]], axis=-1)
    stat80 = np.nan_to_num(stat80, nan=0.0, posinf=5.0, neginf=-5.0)

    # Interpolate 16 knots -> T=7 horizons: ih_mat is (T, 16)
    T = len(ih_mat)
    out = np.zeros((T, n_res, 110), dtype=np.float32)
    for ti in range(T):
        w_k = ih_mat[ti]  # (16,)
        pair_ti = np.einsum("rkc,k->rc", pt, w_k)      # (R, 16)
        r7_ti = np.einsum("rmk,k->rm", r7_p, w_k)      # (R, 7)
        # Cumulative mean of r7_p up to horizon ti (captures sustained transition pressure!)
        r7_cum = r7_p[:, :, :max(1, int(np.argmax(w_k)) + 1)].mean(axis=-1)  # (R, 7)
        out[ti] = np.concatenate([pair_ti, r7_ti, r7_cum, stat80], axis=-1)
    return torch.from_numpy(np.clip(out, -8.0, 8.0))


class MolCastaCoupledDomainNet(nn.Module):
    """Collective ANM Domain-Mode Generator with Mode-Spatial MolCasta Phenomenon Projection + Equivariant Refinement."""

    def __init__(self, d: int = 128, n_modes: int = N_MODES, d_z: int = 32, cond_dim: int = 110, use_molcasta: bool = True, dropout: float = 0.08):
        super().__init__()
        self.n_modes = n_modes
        self.d_z = d_z
        self.use_molcasta = use_molcasta
        self.aa_emb = nn.Embedding(20, 24)
        in_d = 24 + 6 + 4 + (cond_dim if use_molcasta else 0)
        self.enc_in = nn.Sequential(nn.Linear(in_d, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d, d))
        self.enc_attn = nn.MultiheadAttention(d, num_heads=4, dropout=dropout, batch_first=True)
        self.enc_norm = nn.LayerNorm(d)
        self.enc_ffn = nn.Sequential(nn.Linear(d, d * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d * 2, d))

        # Mode-Spatial Activity Projection: for each ANM mode m, pool residue features weighted by ||U_m(i)||!
        self.mode_feat_proj = nn.Sequential(nn.Linear(d + 5, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 32))
        self.mode_amp_head = nn.Sequential(
            nn.Linear(32 + n_modes, 96), nn.LayerNorm(96), nn.SiLU(),
            nn.Linear(96, 2),  # per-mode (mu_m, raw_sig_m) conditioned on THAT mode's spatial MolCasta activity!
        )
        self.mode_mix = nn.Linear(n_modes, n_modes, bias=False)
        nn.init.eye_(self.mode_mix.weight)

        # Local nonlinear anharmonic refinement (2 equivariant layers)
        self.ref_in = nn.Sequential(nn.Linear(d + d_z, d), nn.LayerNorm(d), nn.SiLU())
        self.ref_layers = nn.ModuleList([EquivariantGeoLayer(d=d, dropout=dropout) for _ in range(2)])

    def forward(
        self,
        x_in: torch.Tensor,          # (N, 3)
        aa_ids: torch.Tensor,        # (N,)
        anm_modes: torch.Tensor,     # (N, 3, M)
        anm_inv_sq: torch.Tensor,    # (M,)
        dt_ns: float,
        mc_cond: torch.Tensor | None = None,  # (N, cond_dim) at target horizon
        n_samples: int = 6,
        stochastic: bool = True,
    ) -> torch.Tensor:
        N = x_in.shape[0]
        device = x_in.device
        edge_index, seq_f, stat = LandmarkEnergyNet._build_graph_and_static(x_in)

        ldt = math.log1p(dt_ns) / 5.0
        t_vec = torch.tensor([ldt, dt_ns / 100.0, math.sqrt(dt_ns) / 10.0, 1.0 if dt_ns <= 10.0 else 0.0], device=device)
        t_node = t_vec.view(1, 4).expand(N, 4)

        feats = [self.aa_emb(aa_ids), stat, t_node]
        if self.use_molcasta and mc_cond is not None:
            feats.append(mc_cond)
        h0 = self.enc_in(torch.cat(feats, dim=-1)).unsqueeze(0)  # (1, N, d)
        h0 = h0 + self.enc_attn(self.enc_norm(h0), self.enc_norm(h0), self.enc_norm(h0), need_weights=False)[0]
        h0 = h0 + self.enc_ffn(h0)  # (1, N, d)
        h_node = h0[0]              # (N, d)

        # Mode-Spatial Activity Projection: w_im = ||U_m(i)|| / sum_j ||U_m(j)|| -> (M, N) @ (N, d) = (M, d)!!
        mode_mag = anm_modes.norm(dim=1)  # (N, M)
        mode_w = mode_mag / mode_mag.sum(dim=0, keepdim=True).clamp(min=1e-6)  # (N, M)
        h_mode = torch.matmul(mode_w.T, h_node)  # (M, d) — EXACT MolCasta activity on the residues moved by mode m!
        m_ctx = torch.cat([h_mode, anm_inv_sq.unsqueeze(-1), t_vec.unsqueeze(0).expand(self.n_modes, -1)], dim=-1)  # (M, d+5)
        m_emb = self.mode_feat_proj(m_ctx)  # (M, 32)

        if stochastic:
            eps_m = torch.randn((n_samples, self.n_modes), device=device)
            z_loc = torch.randn((n_samples, N, self.d_z), device=device)
        else:
            eps_m = torch.zeros((n_samples, self.n_modes), device=device)
            z_loc = torch.zeros((n_samples, N, self.d_z), device=device)

        # Predict (mu_m, sig_m) per mode per sample
        m_in = torch.cat([m_emb.unsqueeze(0).expand(n_samples, -1, -1), eps_m.unsqueeze(1).expand(-1, self.n_modes, -1)], dim=-1)
        amp_raw = self.mode_amp_head(m_in)  # (K, M, 2)
        mu_m, raw_sig_m = amp_raw[:, :, 0], amp_raw[:, :, 1]
        sig_m = F.softplus(raw_sig_m) * anm_inv_sq.unsqueeze(0) * (1.25 * math.sqrt(dt_ns / 20.0) + 0.35)
        c_m = (mu_m * 0.25 + self.mode_mix(eps_m) * sig_m).clamp(-12.0, 12.0)

        dx_coll = torch.einsum("ncm,km->knc", anm_modes, c_m)
        x = x_in.unsqueeze(0) + dx_coll

        h_ref = self.ref_in(torch.cat([h0.expand(n_samples, -1, -1), z_loc], dim=-1))
        for layer in self.ref_layers:
            h_ref, x = layer(h_ref, x, edge_index, seq_f)
        return x


def train_and_eval(tag: str, use_molcasta: bool, ds: dict, anm_cache: dict, lm_map: dict, mc_cache: dict, device: torch.device, epochs: int = 24, seed: int = 20261801) -> dict:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    train_items, val_items, test_items = ds["train"], ds["val"], ds["test"]
    model = MolCastaCoupledDomainNet(d=128, n_modes=N_MODES, d_z=32, cond_dim=110, use_molcasta=use_molcasta, dropout=0.08).to(device)
    print(f"\n=== Training T12M6 [{tag}] (use_molcasta={use_molcasta}, M={N_MODES}, params={sum(p.numel() for p in model.parameters())/1e6:.2f}M) ===", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2.5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-5)

    @torch.no_grad()
    def eval_split(items, k_samples=6, t_eval_idx=5):
        model.eval()
        res = []
        for it in items:
            pid = it["protein"]
            x0 = it["x0"].to(device); aa = it["aa_ids"].to(device)
            m_t, isq_t = anm_cache[pid][0].to(device), anm_cache[pid][1].to(device)
            mc_all = mc_cache[pid].to(device) if use_molcasta else None
            traj = np.empty((k_samples, len(HORIZONS_NS), len(x0), 3), dtype=np.float32)
            traj[:, 0] = it["x0"].numpy()[None, :, :]
            for ti in range(1, len(HORIZONS_NS)):
                mc_ti = mc_all[ti] if mc_all is not None else None
                px = model(x0, aa, m_t, isq_t, dt_ns=HORIZONS_NS[ti], mc_cond=mc_ti, n_samples=k_samples, stochastic=True)
                traj[:, ti] = px.cpu().numpy()
            res.append(audit_predictions_shrimpback(it["x0"].numpy(), it["reps"].numpy(), traj, t_eval_idx=t_eval_idx))
        return {k: float(np.mean([r[k] for r in res])) for k in res[0]}

    best_es, best_state, best_ep = 1e9, None, 0
    grad_accum = 8
    for ep in range(1, epochs + 1):
        te = time.perf_counter()
        model.train()
        order = list(range(len(train_items)))
        random.shuffle(order)
        opt.zero_grad(set_to_none=True)
        run_l, n_st = 0.0, 0
        for si, idx in enumerate(order, 1):
            it = train_items[idx]; pid = it["protein"]; lm = lm_map[pid]
            x0 = it["x0"].to(device); aa = it["aa_ids"].to(device); reps = it["reps"].to(device)
            m_t, isq_t = anm_cache[pid][0].to(device), anm_cache[pid][1].to(device)
            mc_all = mc_cache[pid].to(device) if use_molcasta else None
            for ti in random.sample([1, 2, 3, 4, 5, 6], 2):
                mc_ti = mc_all[ti] if mc_all is not None else None
                pred_X = model(x0, aa, m_t, isq_t, dt_ns=HORIZONS_NS[ti], mc_cond=mc_ti, n_samples=6, stochastic=True)
                l_es, _, _ = proper_energy_score_loss(pred_X, reps[:, ti], lm, diversity_weight=0.5)
                l_phys = physical_manifold_loss(pred_X, x0)
                loss = (l_es + 0.35 * l_phys) / (grad_accum * 2)
                if torch.isfinite(loss):
                    loss.backward(); run_l += float(l_es.item()); n_st += 1
            if si % grad_accum == 0 or si == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step(); opt.zero_grad(set_to_none=True)
        sched.step()
        if ep % 4 == 0 or ep == 1 or ep == epochs:
            mv = eval_split(val_items, k_samples=6, t_eval_idx=5)
            mk = ""
            if mv["es_landmark"] < best_es:
                best_es = mv["es_landmark"]; best_ep = ep; best_state = copy.deepcopy(model.state_dict()); mk = " *BEST*"
            print(
                f"  Ep {ep:02d}/{epochs} ({time.perf_counter()-te:.1f}s) | loss={run_l/max(n_st,1):.3f} | "
                f"VAL 50ns: ProperES={mv['es_landmark']:.3f} RMSD={mv['rmsd_mean']:.3f}A (min={mv['rmsd_min']:.3f}A) "
                f"Spread={mv['spread_P']:.2f}/{mv['spread_Y']:.2f} Bond={mv['bond_mae_A']:.3f}A Clash={mv['clashes_lt35']:.1f}{mk}",
                flush=True,
            )

    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "best_ep": best_ep, "val_es": best_es, "use_molcasta": use_molcasta}, T12_DIR / f"T12M6_{tag}.pt")

    out_te = {}
    for ti, h_ns in [(3, 10.0), (5, 50.0), (6, 100.0)]:
        mt = eval_split(test_items, k_samples=8, t_eval_idx=ti)
        out_te[f"{int(h_ns)}ns"] = mt
        print(
            f"  [e05_TEST {tag:16s} @ {h_ns:5.1f}ns] ProperES={mt['es_landmark']:.3f} | RMSD={mt['rmsd_mean']:.3f}A (min={mt['rmsd_min']:.3f}A) "
            f"| Spread(P/Y)={mt['spread_P']:.2f}/{mt['spread_Y']:.2f} | FLUDEC(int/rig)={mt['fludec_internal_frac']:.2f}/{mt['fludec_rigid_frac']:.2f} "
            f"| BondMAE={mt['bond_mae_A']:.3f}A Clash={mt['clashes_lt35']:.1f}",
            flush=True,
        )
    return out_te


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = build_e05_coupled_dataset()

    print("Loading MolCasta 16-knot caches + ESM-2 650M + SASA42 + ANM24...", flush=True)
    k16_all = {}
    for p in ("k16_causal_train.pt", "k16_causal_val.pt", "k16_causal_test.pt"):
        k16_all.update(torch.load(T11M2_DIR / p, map_location="cpu", weights_only=False))
    esm_d = torch.load(T10M4_DIR / "esm2_650m_1d2d_cache.pt", map_location="cpu", weights_only=False)
    sasa42_d = torch.load(T11M3_DIR / "sasa_geom42_cache.pt", map_location="cpu", weights_only=False)
    ih_mat = linear_interp_weights(np.asarray(HORIZONS_NS, dtype=np.float64), KNOTS16)

    anm_cache, lm_map, mc_cache = {}, {}, {}
    for it in ds["train"] + ds["val"] + ds["test"]:
        pid = it["protein"]
        x0_np = it["x0"].numpy().astype(np.float64)
        modes, inv_sq = compute_anm_modes_np(x0_np, n_modes=N_MODES)
        anm_cache[pid] = (torch.from_numpy(modes), torch.from_numpy(inv_sq))
        lm_map[pid] = landmark_lib.select_landmarks(x0_np, strategy="balanced", pool_size=24)["landmarks"]
        mc_cache[pid] = extract_molcasta_cond_all_horizons(pid, int(it["n_res"]), k16_all[pid], esm_d, sasa42_d, ih_mat)

    # First print Static X0 & Real MD Replica baselines on e05_test!
    print(f"\n=== e05_test ({len(ds['test'])} unseen proteins) Baselines ===", flush=True)
    base_res = {"static": {}, "real_md": {}}
    for ti, h_ns in [(3, 10.0), (5, 50.0), (6, 100.0)]:
        st_l, md_l = [], []
        for it in ds["test"]:
            x0 = it["x0"].numpy(); reps = it["reps"].numpy()
            x0_t = np.broadcast_to(x0[None, None, :, :], (1, len(HORIZONS_NS), len(x0), 3)).copy()
            st_l.append(audit_predictions_shrimpback(x0, reps, x0_t, ti))
            md_l.append(audit_predictions_shrimpback(x0, reps[0:1], reps[1:3], ti))
        for nm, lst, key in [("Static X0", st_l, "static"), ("Real MD Replica", md_l, "real_md")]:
            avg = {k: float(np.mean([r[k] for r in lst])) for k in lst[0]}
            base_res[key][f"{int(h_ns)}ns"] = avg
            print(f"  [{nm:25s} @ {h_ns:5.1f}ns] ProperES={avg['es_landmark']:.3f} | RMSD={avg['rmsd_mean']:.3f}A (min={avg['rmsd_min']:.3f}A) | Spread={avg['spread_P']:.2f}/{avg['spread_Y']:.2f}", flush=True)

    r_base = train_and_eval("Base_ANM24", False, ds, anm_cache, lm_map, mc_cache, device, epochs=24, seed=20261801)
    r_mc = train_and_eval("MolCastaCoupled", True, ds, anm_cache, lm_map, mc_cache, device, epochs=24, seed=20261802)

    all_res = {"baselines": base_res, "Base_ANM24": r_base, "MolCastaCoupled": r_mc}
    (T12_DIR / "t12m6_molcasta_coupled_results.json").write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"\nT12M6 complete in {time.perf_counter()-t0:.1f}s -> t12m6_molcasta_coupled_results.json", flush=True)


if __name__ == "__main__":
    main()
