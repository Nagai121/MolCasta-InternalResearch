"""Local end-to-end smoke test for MolCasta T3M-v1 (all 6 phenomena)."""
from __future__ import annotations

import tempfile
from pathlib import Path
import numpy as np
import torch

from common_rod import MODES
from model_t3m_v1 import KNOTS8, MolCastaT3Mv1
from molcasta_probe_md_6phen import run_dual_probe_6phen_for_record
from predict_pdb import predict_pdb
from train_t3m_v1 import compute_loss, fit_apply_scalers, load_protein_item, to_device

ROOT = Path(r"d:\KineScope")
SAMPLE_NPZ = ROOT / "experiments" / "M01_system1_3stage" / "e05_test_pack" / "base" / "e05_test" / "6d7y_A.npz"
SAMPLE_PDB = ROOT / "experiments" / "shared_data" / "atlas" / "6d7y_A" / "6d7y_A.pdb"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== MolCasta T3M-v1 All-6-Phenomena Smoke Test ({device}) ===", flush=True)

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # 1. Dual-Probe MD for all 6 phenomena (fast 10 ps x 1 seed for smoke test)
        with np.load(SAMPLE_NPZ, allow_pickle=True) as rec:
            probe = run_dual_probe_6phen_for_record(rec, n_seeds_a=1, n_seeds_b=1, sim_ps=10.0, snap_ps=5.0)
        assert float(probe["probe_max_d0_err"]) < 1e-3, f"Bad d0_err: {probe['probe_max_d0_err']}"
        print(f"[OK] Dual-Probe 6-phen MD: {probe['probe_elapsed_s']:.1f}s, max_d0_err={probe['probe_max_d0_err']:.6f}A", flush=True)
        for m in MODES:
            p40 = probe[f"{m}_probe40"]
            assert p40.ndim == 2 and p40.shape[1] == 40 and np.isfinite(p40).all()
            print(f"  {m:8s}: probe40={p40.shape}", flush=True)

        probe_f = td / "6d7y_A_probe.npz"
        np.savez_compressed(probe_f, **probe)

        # 2. Model forward + backward + loss on all 6 phenomena
        item = load_protein_item(SAMPLE_NPZ, probe_f)
        scalers = fit_apply_scalers([item], [])
        model = MolCastaT3Mv1(hidden_dim=128, n_layers=5).to(device)
        b = to_device(item, device)
        out = model.forward_protein(b, apply_stage3=False)
        loss, nm = compute_loss(out, b)
        loss.backward()
        assert nm == 6 and torch.isfinite(loss), f"Expected 6 modes, got {nm}, loss={loss}"
        print(f"[OK] Model forward+backward across all {nm}/6 modes: loss={loss.item():.4f}", flush=True)

        # 3. Save dummy release checkpoint & test standalone predict_pdb.py CLI!
        ckpt_f = td / "molcasta_t3m_v1_smoke.pt"
        torch.save(
            {
                "version": "MolCasta-T3M-v1.0-smoke",
                "hidden_dim": 128,
                "n_layers": 5,
                "knots_ns": KNOTS8.tolist(),
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "scalers": scalers,
                "copulas": {m: [0.08, 0.22, 35.0] for m in MODES},
            },
            ckpt_f,
        )
        out_npz = td / "pred_6d7y_A.npz"
        predict_pdb(SAMPLE_PDB, ckpt_f, [1, 10, 30, 90, 500], out_npz)
        with np.load(out_npz) as pz:
            for m in MODES:
                assert f"{m}_probs" in pz.files and f"{m}_transitions" in pz.files
                assert pz[f"{m}_probs"].shape[1] == 5
                assert pz[f"{m}_transitions"].shape[1:] == (4, 4)
        print("[OK] Standalone predict_pdb.py CLI verified on all 6 phenomena (probs + 4-state transitions)!", flush=True)


if __name__ == "__main__":
    main()
