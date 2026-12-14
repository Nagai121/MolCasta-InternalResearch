"""T12M1: Extract Strict Zero-Leak Multi-Replica ATLAS C-alpha Dataset & Run ShrimpBack-InternalResarch Audit.

- Train: 250 proteins from shared_data/atlas_scale (3 replicas R1/R2/R3, 100 ns)
- Val:   30 proteins from shared_data/atlas (3 replicas R1/R2/R3, 100 ns)
- Test:  33 unseen proteins from MolCasta_Shrimpback_Benchmark/references (3 replicas R1/R2/R3, 100 ns)
- Zero overlap guaranteed between train, val, and test!
- Evaluates Static X0 vs Real MD Replica (R2/R3 vs R1) using ShrimpBack-InternalResarch:
    * 3N+3 Landmark Frame Proper Energy Score (landmark_lib + time_lib)
    * Contact-Tree Haar & FLUDEC Domain Projection (decomp_lib)
    * Chirality certificate margin mu_Q (coordlib)
    * Space x Time Order Gain with Shuffle Control (time_lib)
    * Stereochemical validity (CA-CA bond length error & steric clashes < 3.5 A)
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import torch

warnings.filterwarnings("ignore")

ROOT = Path(r"d:\KineScope")
T12_DIR = ROOT / "experiments" / "T12_ShrimpBack_Iterative"
SB_COORD = T12_DIR / "shrimpback_ref" / "coordinate" / "impl"
SB_EXT = T12_DIR / "shrimpback_ref" / "coordinate" / "extension" / "impl"
for _p in (SB_COORD, SB_EXT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import coordlib
import decomp_lib
import landmark_lib
import time_lib

SCALE_DIR = ROOT / "experiments" / "shared_data" / "atlas_scale"
ATLAS_DIR = ROOT / "experiments" / "shared_data" / "atlas"
BENCH_DIR = ROOT / "experiments" / "MolCasta_Shrimpback_Benchmark" / "references"

AA20 = {
    "ALA": 0, "ARG": 1, "ASN": 2, "ASP": 3, "CYS": 4,
    "GLN": 5, "GLU": 6, "GLY": 7, "HIS": 8, "HID": 8, "HIE": 8, "HIP": 8,
    "ILE": 9, "LEU": 10, "LYS": 11, "MET": 12, "PHE": 13, "PRO": 14,
    "SER": 15, "THR": 16, "TRP": 17, "TYR": 18, "VAL": 19,
}
# Macro-step horizons (ns) out of 100 ns trajectory
HORIZONS_NS = [0.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]


def extract_protein_ca(pdir: Path, pid: str, max_res: int = 380) -> dict | None:
    pdb = pdir / f"{pid}.pdb"
    xtcs = [pdir / f"{pid}_R{r}.xtc" for r in (1, 2, 3)]
    if not pdb.exists() or not all(x.exists() for x in xtcs):
        return None
    try:
        u0 = mda.Universe(str(pdb))
        ca0 = u0.select_atoms("name CA")
        n_res = len(ca0)
        if n_res < 40 or n_res > max_res:
            return None
        aa_ids = np.array([AA20.get(r.resname.upper(), 0) for r in ca0.residues], dtype=np.int64)
        x0 = ca0.positions.astype(np.float32).copy()  # (R, 3) in Angstrom

        reps = []
        for xtc in xtcs:
            u = mda.Universe(str(pdb), str(xtc))
            ca = u.select_atoms("name CA")
            n_f = len(u.trajectory)
            if n_f < 10:
                return None
            # Map HORIZONS_NS (0..100 ns) linearly to frame indices 0..(n_f-1)
            f_idx = [min(n_f - 1, int(round((h / 100.0) * (n_f - 1)))) for h in HORIZONS_NS]
            coords = np.empty((len(HORIZONS_NS), n_res, 3), dtype=np.float32)
            for ti, fi in enumerate(f_idx):
                u.trajectory[fi]
                coords[ti] = ca.positions.astype(np.float32)
            reps.append(coords)
        reps_arr = np.stack(reps, axis=0)  # (3, T, R, 3)
        return {
            "protein": pid,
            "n_res": int(n_res),
            "aa_ids": torch.from_numpy(aa_ids),
            "x0": torch.from_numpy(x0),
            "reps": torch.from_numpy(reps_arr),
            "pdb_path": str(pdb),
        }
    except Exception:
        return None


def geom_validity(X: np.ndarray) -> dict:
    """Measure stereochemical CA-CA bond error (target ~3.80 A) and steric clashes (< 3.5 A for |i-j|>=2)."""
    diffs = np.linalg.norm(X[1:] - X[:-1], axis=-1)
    bond_mae = float(np.mean(np.abs(diffs - 3.80)))
    bond_max = float(np.max(np.abs(diffs - 3.80)))
    dmat = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
    n = len(X)
    idx = np.arange(n)
    mask = np.abs(idx[:, None] - idx[None, :]) >= 2
    clashes = int(((dmat < 3.5) & mask).sum() // 2)
    return {"bond_mae_A": bond_mae, "bond_max_A": bond_max, "clashes_lt35": clashes}


def audit_predictions_shrimpback(
    x0: np.ndarray,
    y_true_reps: np.ndarray,  # (3, T, R, 3)
    pred_samples: np.ndarray,  # (K, T, R, 3)
    t_eval_idx: int = 5,  # 50 ns by default
) -> dict:
    """Full ShrimpBack-InternalResarch evaluation on one protein at horizon t_eval_idx + full trajectory."""
    X0 = x0.astype(np.float64)
    n_res = len(X0)
    w = np.ones(n_res, dtype=np.float64) / n_res

    # 1. Select balanced 3N+3 Landmark Frame on X0 (strictly from initial structure!)
    lm_info = landmark_lib.select_landmarks(X0, strategy="balanced", pool_size=24)
    lm_idx = lm_info["landmarks"]
    # Embed true replicas (3 samples at t_eval_idx) and predicted samples (K samples)
    Y_t = y_true_reps[:, t_eval_idx].astype(np.float64)  # (3, R, 3)
    P_t = pred_samples[:, t_eval_idx].astype(np.float64)  # (K, R, 3)

    phi_Y = np.stack([np.asarray(landmark_lib.landmark_embed_frame(Y_t[i], lm_idx)["xi"]).ravel() for i in range(len(Y_t))], axis=0)
    phi_P = np.stack([np.asarray(landmark_lib.landmark_embed_frame(P_t[i], lm_idx)["xi"]).ravel() for i in range(len(P_t))], axis=0)

    # Proper Energy Score in 3N+3 Landmark Frame space!
    # Normalize by sqrt(n_res) so scale is comparable to Angstrom RMSD
    D_py = np.linalg.norm(phi_P[:, None, :] - phi_Y[None, :, :], axis=-1) / np.sqrt(n_res)
    D_pp = np.linalg.norm(phi_P[:, None, :] - phi_P[None, :, :], axis=-1) / np.sqrt(n_res)
    es_landmark = float(time_lib.energy_score_from_distances(D_py, D_pp, u_statistic=(len(P_t) > 1)))
    spread_P = float(D_pp[np.triu_indices(len(P_t), 1)].mean()) if len(P_t) > 1 else 0.0
    D_yy = np.linalg.norm(phi_Y[:, None, :] - phi_Y[None, :, :], axis=-1) / np.sqrt(n_res)
    spread_Y = float(D_yy[np.triu_indices(len(Y_t), 1)].mean()) if len(Y_t) > 1 else 0.0

    # 2. Kabsch RMSD + Contact-Tree FLUDEC Domain Projection (df=domain rigid motion, lf=local internal deformation)
    tree = decomp_lib.build_contact_tree(X0, w=w, cutoff=8.0)
    part = decomp_lib.partition_by_size(tree, max_size=max(20, n_res // 4))
    rmsds, fl_rigid, fl_intern = [], [], []
    for k in range(len(P_t)):
        for r in range(len(Y_t)):
            rmsd_val = float(np.sqrt(coordlib.kabsch(P_t[k], Y_t[r], w)[2]))
            rmsds.append(rmsd_val)
            fl = decomp_lib.fludec_accounting(P_t[k], Y_t[r], w, part)
            tot = max(float(fl["total"]), 1e-9)
            fl_intern.append(float(fl["lf_energy"]) / tot)
            fl_rigid.append(float(fl["df_energy"]) / tot)

    # 3. Space x Time Order Gain (Shuffle Control) on first predicted trajectory vs R1
    og = time_lib.order_gain_pair(pred_samples[0].astype(np.float64), y_true_reps[0].astype(np.float64), w=w, n_perm=15, seed=0)
    order_gain = float(og["gain_pair_mc"])

    # 4. Stereochemical validity (mean across predicted samples at t_eval_idx)
    valids = [geom_validity(P_t[k]) for k in range(len(P_t))]
    return {
        "es_landmark": es_landmark,
        "rmsd_mean": float(np.mean(rmsds)),
        "rmsd_min": float(np.min(rmsds)),
        "spread_P": spread_P,
        "spread_Y": spread_Y,
        "fludec_internal_frac": float(np.mean(fl_intern)),
        "fludec_rigid_frac": float(np.mean(fl_rigid)),
        "order_gain": order_gain,
        "bond_mae_A": float(np.mean([v["bond_mae_A"] for v in valids])),
        "clashes_lt35": float(np.mean([v["clashes_lt35"] for v in valids])),
    }


def main() -> None:
    t0 = time.perf_counter()
    ds_path = T12_DIR / "t12_ca_dataset.pt"

    if ds_path.exists():
        print(f"Loading existing dataset {ds_path}...", flush=True)
        ds = torch.load(ds_path, map_location="cpu", weights_only=False)
    else:
        print("=== T12M1: Extracting Multi-Replica ATLAS CA Dataset (Zero-Leak) ===", flush=True)
        bench_ids = sorted([p.name for p in BENCH_DIR.iterdir() if p.is_dir()])
        atlas_ids = sorted([p.name for p in ATLAS_DIR.iterdir() if p.is_dir() and p.name not in bench_ids])
        scale_ids = sorted([p.name for p in SCALE_DIR.iterdir() if p.is_dir() and p.name not in bench_ids and p.name not in atlas_ids])

        test_items = []
        for pid in bench_ids:
            it = extract_protein_ca(BENCH_DIR / pid, pid, max_res=450)
            if it is not None:
                test_items.append(it)
        print(f"  Test (unseen bench): {len(test_items)}/{len(bench_ids)} proteins extracted ({time.perf_counter()-t0:.1f}s)", flush=True)

        val_items = []
        for pid in atlas_ids:
            if len(val_items) >= 30:
                break
            it = extract_protein_ca(ATLAS_DIR / pid, pid, max_res=350)
            if it is not None:
                val_items.append(it)
        print(f"  Val (atlas): {len(val_items)} proteins extracted ({time.perf_counter()-t0:.1f}s)", flush=True)

        train_items = []
        for pid in scale_ids:
            if len(train_items) >= 260:
                break
            it = extract_protein_ca(SCALE_DIR / pid, pid, max_res=320)
            if it is not None:
                train_items.append(it)
        print(f"  Train (atlas_scale): {len(train_items)} proteins extracted ({time.perf_counter()-t0:.1f}s)", flush=True)

        ds = {"horizons_ns": HORIZONS_NS, "train": train_items, "val": val_items, "test": test_items}
        torch.save(ds, ds_path)
        print(f"Saved {ds_path} ({ds_path.stat().st_size/1e6:.1f} MB)", flush=True)

    # Run ShrimpBack-InternalResarch Baseline Audit on unseen test proteins!
    print("\n=== T12M1: ShrimpBack-InternalResarch Microscope Audit on Unseen Test Proteins ===", flush=True)
    test_items = ds["test"]
    for t_idx, h_ns in [(3, 10.0), (5, 50.0), (6, 100.0)]:
        static_res, rep_res = [], []
        for it in test_items:
            x0 = it["x0"].numpy()
            reps = it["reps"].numpy()  # (3, T, R, 3)
            # Static X0 repeated across T
            x0_traj = np.broadcast_to(x0[None, None, :, :], (1, len(HORIZONS_NS), len(x0), 3)).copy()
            static_res.append(audit_predictions_shrimpback(x0, reps, x0_traj, t_eval_idx=t_idx))
            # Real MD Replica reference: predict using R2+R3 (K=2) against R1 (1 replica)
            rep_res.append(audit_predictions_shrimpback(x0, reps[0:1], reps[1:3], t_eval_idx=t_idx))

        def _avg(lst, k):
            return float(np.mean([d[k] for d in lst]))

        print(f"\n--- Horizon t = {h_ns:5.1f} ns ({len(test_items)} unseen proteins) ---", flush=True)
        for name, lst in [("Static X0 Baseline", static_res), ("Real MD Replica (R2,R3 vs R1)", rep_res)]:
            print(
                f"  [{name:30s}] ProperES={_avg(lst,'es_landmark'):.3f} | RMSD={_avg(lst,'rmsd_mean'):.3f}A (min={_avg(lst,'rmsd_min'):.3f}A) "
                f"| Spread(P/Y)={_avg(lst,'spread_P'):.2f}/{_avg(lst,'spread_Y'):.2f} "
                f"| FLUDEC(int/rig)={_avg(lst,'fludec_internal_frac'):.2f}/{_avg(lst,'fludec_rigid_frac'):.2f} "
                f"| BondMAE={_avg(lst,'bond_mae_A'):.3f}A Clashes={_avg(lst,'clashes_lt35'):.1f}",
                flush=True,
            )

    summary = {"n_train": len(ds["train"]), "n_val": len(ds["val"]), "n_test": len(ds["test"]), "horizons_ns": HORIZONS_NS}
    (T12_DIR / "t12m1_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nT12M1 complete in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
