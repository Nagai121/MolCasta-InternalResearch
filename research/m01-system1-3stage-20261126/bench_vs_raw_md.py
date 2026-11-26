"""Direct head-to-head benchmark: MolCasta (0 ps & 100 ps) vs RAW EXPLICIT-SOLVENT MD ITSELF (NO ML)!

Compares on the exact same 42 strictly unseen proteins (N = 29,134 hb_form pairs):
  - Raw static distance -d0 (0 ps, no ML)
  - Raw OpenMM GBn2 4x100 ps (-mean_d, occupancy; 70 s GPU, no ML)
  - Raw Explicit-solvent MD (SAME trajectory R1 0-1 ns: -mean_d, occupancy; no ML)
  - Raw Explicit-solvent MD (INDEPENDENT replica R2: 1 ns, 10 ns, AND FULL 100 ns! no ML)
    -> What a researcher literally gets by running hours of explicit-solvent MD and reading H-bond occupancy!
  - MolCasta T1I2007 (0 ps, 0.79 s CPU)
  - MolCasta T1I2007 + 3D EGNN (0 ps, ~0.81 s)
  - MolCasta T1I2007 + GBn2 + 3D EGNN (100 ps implicit MD + 3D EGNN)
"""
from __future__ import annotations

import concurrent.futures
import json
import sys
from pathlib import Path
import MDAnalysis as mda
from MDAnalysis.lib.mdamath import triclinic_vectors
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import torch

M01_DIR = Path(__file__).resolve().parent
E05_DIR = Path(r"d:\KineScope\experiments\E05_paired_6phenomena_replication")
ATLAS_DIR = Path(r"d:\KineScope\experiments\shared_data\atlas")
sys.path.insert(0, str(M01_DIR))
sys.path.insert(0, r"d:\KineScope\experiments\E01_true_short_md_guidance")

import extract_e01_e02 as ext_mod
from model_3stage import MolCasta3StageModel
from train_and_eval import load_protein_tensors, to_device


def extract_r2_raw_md(prot: str):
    zr = np.load(E05_DIR / "cache_real" / f"{prot}.npz", allow_pickle=True)
    zg = np.load(E05_DIR / "cache_gbn2" / f"{prot}.npz", allow_pickle=True)
    zm = np.load(E05_DIR / "cache_mdgen" / f"{prot}.npz", allow_pickle=True)
    vm = zg["hb_form_valid"].astype(bool) & zm["hb_form_valid"].astype(bool)
    pairs = zr["hb_form_pair"][vm]
    a, b = pairs[:, 0], pairs[:, 1]

    pdir = ATLAS_DIR / prot
    meta = json.loads((pdir / "done.json").read_text(encoding="utf-8"))
    pdb_path = pdir / meta["pdb"]
    r2_xtc = pdir / sorted(meta["xtc_files"])[1]  # Independent 100 ns explicit-solvent replica R2!

    u = mda.Universe(str(pdb_path), str(r2_xtc))
    f_1ns = list(range(0, 11))
    f_10ns = list(range(0, 101, 2))
    f_100ns = list(range(0, min(len(u.trajectory), 1001), 10))
    needed = sorted(set(f_1ns) | set(f_10ns) | set(f_100ns))
    dmap = {}
    for f in needed:
        ts = u.trajectory[f]
        pos = ts.positions.astype(np.float64)
        box = triclinic_vectors(ts.dimensions).astype(np.float64) if (ts.dimensions is not None and ts.dimensions[0] > 1.0) else None
        dmap[f] = ext_mod.mic_dist(pos[a], pos[b], box).astype(np.float32)

    def agg(flist):
        mat = np.column_stack([dmap[f] for f in flist])
        return -mat.mean(axis=1), (mat <= 3.5).mean(axis=1)

    m1, o1 = agg(f_1ns)
    m10, o10 = agg(f_10ns)
    m100, o100 = agg(f_100ns)
    return prot, m1, o1, m10, o10, m100, o100


def main():
    t1_p = np.load(M01_DIR / "runs_t1i2007_e05" / "t1i2007_e05_preds.npz")
    t1_out = Path(r"D:\MIniTopol prior reserch\runs\hb_single_structure")
    t1_train = set()
    for fn in ("diverse_training_panel.json", "volume_training_panel.json",
               "volume_96_training_panel.json", "volume_128_training_panel.json",
               "ap10_volume_144_training_panel.json"):
        p = t1_out / fn
        if p.exists():
            t1_train |= set(json.loads(p.read_text(encoding="utf-8"))["proteins"])

    prots = sorted(
        f.stem for f in (E05_DIR / "cache_real").glob("*.npz")
        if (E05_DIR / "cache_gbn2" / f.name).exists()
        and (E05_DIR / "cache_mdgen" / f.name).exists()
        and f.stem not in t1_train
    )

    r2_map = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        for res in ex.map(extract_r2_raw_md, prots):
            r2_map[res[0]] = res[1:]

    ckpt = torch.load(M01_DIR / "runs_local_260" / "system1_0ps_nall" / "checkpoint.pt", map_location="cpu", weights_only=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MolCasta3StageModel(arm="system1_0ps", hidden_dim=128, n_layers=5, pair_dim=128).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    mu_x, sd_x = [torch.tensor(v, dtype=torch.float32) for v in ckpt["feat_scaler"]["hb_form"]["X"]]

    Ys, S1s, G7s, P7s, ELs, ECs, Ps = [], [], [], [], [], [], []
    R2_m1, R2_o1, R2_m10, R2_o10, R2_m100, R2_o100 = [], [], [], [], [], []
    with torch.no_grad():
        for p in prots:
            zr = np.load(E05_DIR / "cache_real" / f"{p}.npz", allow_pickle=True)
            zg = np.load(E05_DIR / "cache_gbn2" / f"{p}.npz", allow_pickle=True)
            zm = np.load(E05_DIR / "cache_mdgen" / f"{p}.npz", allow_pickle=True)
            vm = zg["hb_form_valid"].astype(bool) & zm["hb_form_valid"].astype(bool)
            Ys.append(zr["hb_form_y"][vm])
            S1s.append(zr["hb_form_series"][vm])
            G7s.append(zg["hb_form_stats7"][vm])
            P7s.append(t1_p[f"{p}_p2007"][vm])
            Ps.append(np.full(int(vm.sum()), p, dtype=object))
            m1, o1, m10, o10, m100, o100 = r2_map[p]
            R2_m1.append(m1); R2_o1.append(o1); R2_m10.append(m10); R2_o10.append(o10); R2_m100.append(m100); R2_o100.append(o100)

            it = load_protein_tensors(p, M01_DIR / "e05_test_pack" / "base" / "e05_test" / f"{p}.npz", None, require_stage1=False)
            it["hb_form_X"] = ((it["hb_form_X"] - mu_x) / sd_x).clamp(-10.0, 10.0)
            out = model.forward_protein(to_device(it, device), apply_stage3=True)["hb_form"]
            ELs.append(out["logits"].float().cpu().numpy()[vm])
            ECs.append(out["cont"].float().cpu().numpy()[vm])

    Y = np.concatenate(Ys); S1 = np.concatenate(S1s); G7 = np.concatenate(G7s)
    P7 = np.concatenate(P7s); P = np.concatenate(Ps)
    EL = np.concatenate(ELs); EC = np.concatenate(ECs)
    L7 = np.log(np.clip(P7, 1e-6, 1 - 1e-6) / (1.0 - np.clip(P7, 1e-6, 1 - 1e-6)))[:, None]
    E_feat = np.hstack([EL, EC])

    raw_d0 = -S1[:, 10]
    raw_gbn2_d = -G7[:, 0]
    raw_gbn2_occ = G7[:, 5]
    raw_r1_1ns_d = -S1.mean(axis=1)
    raw_r1_1ns_occ = (S1 <= 3.5).mean(axis=1)
    raw_r2_1ns_d = np.concatenate(R2_m1)
    raw_r2_10ns_d = np.concatenate(R2_m10)
    raw_r2_10ns_occ = np.concatenate(R2_o10)
    raw_r2_100ns_d = np.concatenate(R2_m100)
    raw_r2_100ns_occ = np.concatenate(R2_o100)

    splits = list(GroupKFold(n_splits=5).split(L7, Y[:, 0], P))
    def oof_lr(F, y):
        o = np.empty(len(y))
        for tr, te in splits:
            sc = StandardScaler().fit(F[tr])
            m = LogisticRegression(C=0.5, max_iter=500).fit(sc.transform(F[tr]), y[tr])
            o[te] = m.predict_proba(sc.transform(F[te]))[:, 1]
        return o

    print(f"=== MolCasta vs RAW EXPLICIT MD ITSELF (NO ML!) on {len(prots)} strictly unseen proteins (N={len(Y):,}) ===", flush=True)
    print("H_ns | -d0   GBn2_d GBn2_o | R1_1ns_d R1_1ns_o | R2_1ns_d R2_10ns_d R2_10ns_o | R2_100ns_d R2_100ns_o | T1I2007 2007+EGNN(0ps) 2007+GBn2+EGNN", flush=True)
    print("-" * 140, flush=True)
    for hi, h in enumerate((1, 5, 10, 30, 50, 90)):
        y = Y[:, hi]
        ap = lambda s: average_precision_score(y, s)
        p_7e = oof_lr(np.hstack([L7, E_feat]), y)
        p_7ge = oof_lr(np.hstack([L7, G7, E_feat]), y)
        print(
            f"{h:4d} | {ap(raw_d0):.4f} {ap(raw_gbn2_d):.4f} {ap(raw_gbn2_occ):.4f} |  "
            f"{ap(raw_r1_1ns_d):.4f}   {ap(raw_r1_1ns_occ):.4f}  |  "
            f"{ap(raw_r2_1ns_d):.4f}    {ap(raw_r2_10ns_d):.4f}    {ap(raw_r2_10ns_occ):.4f}   |   "
            f"{ap(raw_r2_100ns_d):.4f}     {ap(raw_r2_100ns_occ):.4f}   |  "
            f"{ap(P7):.4f}      {ap(p_7e):.4f}         {ap(p_7ge):.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
