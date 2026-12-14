"""Export self-contained FP16 ModelBank checkpoints & model.json manifests for:
  1. Models/T9M2       (Flagship: U22_T9M2_NextGenCore + U21_T8M1_TriangleCore 50/50, 400ps GBn2)
  2. Models/T9M2_Flash (Zero-MD Adaptive: U22_T9M3_Distill Adapt35% K=2, ~295ms CPU)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

ROOT = Path(r"d:\KineScope")
MB_ROOT = ROOT / "workdir" / "MolCasta-ModelBank"
T4M1_BUNDLE = ROOT / "experiments" / "T4M1" / "t4m1_302_bundle.pt"
FF_TABLE_PATH = ROOT / "experiments" / "T5M4_ScaleATLAS" / "charmm36m_heavy_ff_table.pt"
ESM_CACHE_PATH = ROOT / "experiments" / "T6M11_CPU_Sub1s" / "esm2_150m_pca64_cache.pt"
RAMAC_CKPT = MB_ROOT / "Models" / "Ramac" / "Weights" / "molcasta_ramac.pt"

U21_CKPT = ROOT / "experiments" / "T8M1_U21_TriangleCore" / "U21_T8M1_TriangleCore.pt"
U22_CKPT = ROOT / "experiments" / "T9M2_U22_NextGenCore" / "U22_T9M2_NextGenCore.pt"
U22D_CKPT = ROOT / "experiments" / "T9M3_Package3_Distill_Adaptive" / "U22_T9M3_Distill.pt"


def to_fp16_state(sd: dict) -> dict:
    return {k: (v.detach().cpu().half() if (torch.is_tensor(v) and v.is_floating_point()) else v.detach().cpu() if torch.is_tensor(v) else v) for k, v in sd.items()}


def git_blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    h = hashlib.sha1()
    h.update(f"blob {len(data)}\0".encode())
    h.update(data)
    return h.hexdigest()


def main():
    print("Loading shared metadata (scalers, ff_table, esm_pca, copulas)...", flush=True)
    bundle = torch.load(T4M1_BUNDLE, map_location="cpu", weights_only=False)
    scalers = bundle["scalers"]
    del bundle

    ff_table = torch.load(FF_TABLE_PATH, map_location="cpu", weights_only=False)
    esm_d = torch.load(ESM_CACHE_PATH, map_location="cpu", weights_only=False)
    esm_pca = {
        "model_name": str(esm_d["model_name"]),
        "mean": esm_d["mean"].float().cpu(),
        "W_pca": esm_d["W_pca"].float().cpu(),
        "std_pca": esm_d["std_pca"].float().cpu(),
    }
    del esm_d

    ramac_ck = torch.load(RAMAC_CKPT, map_location="cpu", weights_only=False)
    copulas = ramac_ck.get("copulas", {})
    del ramac_ck

    # 1. T9M2 Flagship (U22 + U21_S1 50/50)
    ck_u21 = torch.load(U21_CKPT, map_location="cpu", weights_only=False)
    ck_u22 = torch.load(U22_CKPT, map_location="cpu", weights_only=False)

    t9m2_dir = MB_ROOT / "Models" / "T9M2"
    (t9m2_dir / "Weights").mkdir(parents=True, exist_ok=True)
    t9m2_pt = t9m2_dir / "Weights" / "molcasta_t9m2.pt"
    torch.save({
        "format": "molcasta_t9m2_flagship_v1",
        "members": [
            {
                "arch": "U22NextGenCore",
                "d": 160, "d_z": 48, "trm_steps": 2, "weight": 0.5,
                "state_dict_fp16": to_fp16_state(ck_u22["state_dict"]),
                "cal": ck_u22["cals"]["gear3_gbn2"],
            },
            {
                "arch": "U21TriangleUnifiedCore",
                "d": 160, "d_z": 48, "weight": 0.5,
                "state_dict_fp16": to_fp16_state(ck_u21["state_dict"]),
                "cal": ck_u21["cals"]["gear3_gbn2"],
            },
        ],
        "scalers": scalers,
        "ff_table": ff_table,
        "esm_pca": esm_pca,
        "copulas": copulas,
    }, t9m2_pt)
    sha_t9m2 = git_blob_sha1(t9m2_pt)
    (t9m2_dir / "model.json").write_text(json.dumps({
        "checkpoint": "Weights/molcasta_t9m2.pt",
        "checkpoint_sha": sha_t9m2,
        "assets": [{"file": "Weights/molcasta_t9m2.pt", "sha": sha_t9m2}],
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {t9m2_pt} ({t9m2_pt.stat().st_size/1e6:.2f} MB) sha={sha_t9m2}", flush=True)

    # 2. T9M2_Flash (U22_T9M3_Distill, Adapt35% K=2, Zero-MD)
    ck_u22d = torch.load(U22D_CKPT, map_location="cpu", weights_only=False)
    flash_dir = MB_ROOT / "Models" / "T9M2_Flash"
    (flash_dir / "Weights").mkdir(parents=True, exist_ok=True)
    flash_pt = flash_dir / "Weights" / "molcasta_t9m2_flash.pt"
    torch.save({
        "format": "molcasta_t9m2_flash_v1",
        "arch": "U22AdaptiveCore",
        "d": 160, "d_z": 48, "trm_steps": 2, "adaptive_ratio": 0.35,
        "state_dict_fp16": to_fp16_state(ck_u22d["state_dict"]),
        "cals": ck_u22d["cals"],
        "scalers": scalers,
        "ff_table": ff_table,
        "esm_pca": esm_pca,
        "copulas": copulas,
    }, flash_pt)
    sha_flash = git_blob_sha1(flash_pt)
    (flash_dir / "model.json").write_text(json.dumps({
        "checkpoint": "Weights/molcasta_t9m2_flash.pt",
        "checkpoint_sha": sha_flash,
        "assets": [{"file": "Weights/molcasta_t9m2_flash.pt", "sha": sha_flash}],
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {flash_pt} ({flash_pt.stat().st_size/1e6:.2f} MB) sha={sha_flash}", flush=True)


if __name__ == "__main__":
    main()
