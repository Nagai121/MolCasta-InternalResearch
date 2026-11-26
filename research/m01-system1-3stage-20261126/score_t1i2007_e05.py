"""Evaluate IR's frozen T1I2006 & T1I2007 (single-structure HB formation models) directly on
all 49 E05 atlas_test proteins at exact origin frame 10 (R1), without writing outside d:/KineScope!

Uses the REAL ATLAS frame-10 heavy atoms + explicit hydrogens from d:/KineScope/experiments/shared_data/atlas/.
Reports BOTH all 49 E05 proteins AND the strictly leak-free 42 E05 proteins NOT in T1I2007's training panels!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
import MDAnalysis as mda
from MDAnalysis.lib.mdamath import triclinic_vectors
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

PRIOR_DIR = Path(r"D:\MIniTopol prior reserch")
MINITOPOL_SRC = Path(r"D:\MiniTopol readerテスト\release-integration\MiniTopol\src")
M01_DIR = Path(__file__).resolve().parent
ATLAS_ROOT = Path(r"d:\KineScope\experiments\shared_data\atlas")
E05_PACK = M01_DIR / "e05_test_pack" / "base" / "e05_test"
T1_WS = M01_DIR / "_t1_ws"

sys.path.insert(0, str(MINITOPOL_SRC))
sys.path.insert(0, str(PRIOR_DIR))
os.environ["MINITOPOL_SASA_DEVICE"] = "cpu"


def load_frame10_for_tseries(prot: str):
    """Load exact frame-10 heavy atoms + box + timestamp from local ATLAS R1 trajectory."""
    pdir = ATLAS_ROOT / prot
    meta = json.loads((pdir / "done.json").read_text(encoding="utf-8"))
    pdb_path = pdir / meta["pdb"]
    r1_xtc = pdir / sorted(meta["xtc_files"])[0]
    u = mda.Universe(str(pdb_path), str(r1_xtc))
    ts = u.trajectory[10]
    pos_all = ts.positions.astype(np.float32)
    box = (
        triclinic_vectors(ts.dimensions).astype(np.float32)
        if (ts.dimensions is not None and ts.dimensions[0] > 1.0)
        else np.diag([200.0, 200.0, 200.0]).astype(np.float32)
    )
    ts_time = float(ts.time)

    # Heavy atoms matching MiniTopol convention
    names, resnames, res_indices, elements, source_atoms = [], [], [], [], []
    for u_ri, res in enumerate(u.residues):
        for a in res.atoms:
            an = a.name.strip()
            if an.startswith("H") or (an and an[0].isdigit()):
                continue
            names.append(an)
            resnames.append(res.resname.strip().upper())
            res_indices.append(u_ri)
            el = (getattr(a, "element", "") or an[0]).strip().upper()
            elements.append(el if el else an[0].upper())
            source_atoms.append(int(a.index))

    source_atoms_arr = np.asarray(source_atoms, dtype=np.int64)
    pos_heavy = pos_all[source_atoms_arr]
    atoms_dict = {
        "name": names,
        "residue_name": resnames,
        "residue_index": res_indices,
        "element": elements,
        "source_atom": source_atoms_arr,
    }
    return {
        "pdb_path": pdb_path,
        "xtc_path": r1_xtc,
        "atoms_dict": atoms_dict,
        "pos": pos_heavy,
        "box": box,
        "time": ts_time,
    }


class InMemoryAtoms:
    def __init__(self, d):
        self._d = d
    def to_pydict(self):
        return self._d


class InMemoryRegistry:
    def __init__(self, info: dict):
        self._atoms = InMemoryAtoms(info["atoms_dict"])
        self._pos = info["pos"]
        self._box = info["box"]
        self._time = info["time"]
    def atoms(self, tid):
        return self._atoms
    def blocks(self, tid, start=0, stop=1, chunk_frames=1):
        yield SimpleNamespace(
            positions=self._pos[None, :, :],
            box=self._box[None, :, :],
            time=np.array([self._time], dtype=np.float64),
        )


def patch_tseries(reg_map: dict, info_map: dict, ws_root: Path):
    import tseries.data as td
    import tseries.hb_single_structure as hs
    import tseries.hb_cloud as hc
    import tseries.hb_directional as hd
    import tseries.hb_occupied as ho
    import tseries.hb_explicit_hydrogen as he
    import tseries.hb_preprocessing_search as hps
    import tseries.hb_preprocessing_mechanics as hpm
    import tseries.hb_heavy_dynamics as hhd
    import tseries.hb_local_geometry as hlg
    import tseries.hb_ap_replay as har
    import tseries.hb_ap_search as has_mod
    import tseries.hb_ensemble_calibration as hec
    import tseries.hb_two_step as hts

    def fake_registry(root, protein):
        return reg_map[protein]

    def fake_source_plans(protein):
        inf = info_map[protein]
        return {"R1": {"topology": str(inf["pdb_path"]), "xtc": str(inf["xtc_path"]), "bond_error": "no_tpr"}}

    runs_p = PRIOR_DIR / "runs"
    out_p = runs_p / "hb_single_structure"
    for mod in (td, hs, hc, hd, ho, he, hps, hpm, hhd, hlg, har, has_mod, hec, hts):
        if hasattr(mod, "ROOT"):
            mod.ROOT = ws_root
        if hasattr(mod, "registry"):
            mod.registry = fake_registry
        if hasattr(mod, "RUNS"):
            mod.RUNS = runs_p
        if hasattr(mod, "OUT"):
            mod.OUT = out_p
    he.source_plans = fake_source_plans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    T1_WS.mkdir(parents=True, exist_ok=True)
    files = sorted(E05_PACK.glob("*.npz"))
    if args.limit > 0:
        files = files[:args.limit]

    out_hb = PRIOR_DIR / "runs" / "hb_single_structure"
    t1_train_prots = set()
    for fn in ("diverse_training_panel.json", "volume_training_panel.json",
               "volume_96_training_panel.json", "volume_128_training_panel.json",
               "ap10_volume_144_training_panel.json"):
        p = out_hb / fn
        if p.exists():
            t1_train_prots |= set(json.loads(p.read_text(encoding="utf-8"))["proteins"])

    reg_map, info_map, e05_meta = {}, {}, {}
    for f in files:
        prot = f.stem
        info = load_frame10_for_tseries(prot)
        info_map[prot] = info
        reg_map[prot] = InMemoryRegistry(info)
        with np.load(f, allow_pickle=True) as z:
            e05_meta[prot] = {
                "hb_y": z["hb_form_y"].astype(np.uint8),
                "hb_u_res": z["hb_form_pair_u_res"].astype(np.int32),
                "hb_aname": z["hb_form_pair_aname"],
                "hb_d0": z["hb_form_series"][:, -1].astype(np.float32) if len(z["hb_form_series"]) else np.zeros(0, np.float32),
            }
        (T1_WS / prot / "trajectories" / f"atlas-{prot}-analysis-R1").mkdir(parents=True, exist_ok=True)

    patch_tseries(reg_map, info_map, T1_WS)

    from tseries.data import cell, frame, inputs, topology
    from tseries.models import load_cpu
    from tseries.hb_local_geometry import add_geometry
    from tseries.hb_preprocessing_mechanics import prepare
    from tseries.hb_ap_replay import replay

    t0 = time.time()
    baseline = load_cpu("T1I14", PRIOR_DIR / "runs" / "confirmation")
    meta_b, model_b = baseline
    recipe = json.loads((PRIOR_DIR / "runs/hb_single_structure/selections/T1I2007/ap_recipe.json").read_bytes())

    parts = []
    aligned = []
    for i, f in enumerate(files, 1):
        prot = f.stem
        inf = info_map[prot]
        topo = topology(inf["atoms_dict"])
        pair, feats, _, _ = frame(inf["pos"], cell(inf["box"]), topo, 6.0)
        old = model_b(inputs(pair, feats, meta_b["width"], meta_b["representation"]))
        part = dict(
            pair=pair,
            base=feats,
            y=np.zeros(len(pair), dtype=np.uint8),
            old=old,
            origin=np.full(len(pair), 10, dtype=np.int32),
            ends=np.array([len(pair)], dtype=np.int64),
            protein=prot,
            replica=1,
        )
        add_geometry(part, 100)
        prepare(part, 100)
        parts.append(part)
        aligned.append((prot, inf, e05_meta[prot], pair))
        if i % 10 == 0 or i == len(files):
            print(f"  prepared [{i}/{len(files)}] {prot} ({time.time()-t0:.1f}s)", flush=True)

    t_rep = time.time()
    p2006_list, p2007_list = replay(parts, recipe)
    dt_rep = time.time() - t_rep
    print(f"Replay done in {dt_rep:.2f}s ({dt_rep/len(parts)*1000:.1f} ms/protein, total_prep+replay={(time.time()-t0)/len(parts):.2f}s/prot)", flush=True)

    per_prot_out = {}
    all_y, all_p6, all_p7, all_unseen = [], [], [], []
    max_d0_diff = 0.0
    matched_total = total_e05 = 0

    for (prot, inf, m, pair), p6, p7 in zip(aligned, p2006_list, p2007_list):
        ad = inf["atoms_dict"]
        key_to_idx = {}
        for i in range(len(pair)):
            a, b = int(pair[i, 0]), int(pair[i, 1])
            ka = (int(ad["residue_index"][a]), ad["name"][a])
            kb = (int(ad["residue_index"][b]), ad["name"][b])
            key_to_idx[(ka, kb)] = (i, float(pair[i, 2]))

        n_e05 = len(m["hb_y"])
        total_e05 += n_e05
        out6 = np.full(n_e05, np.nan, dtype=np.float32)
        out7 = np.full(n_e05, np.nan, dtype=np.float32)
        for j in range(n_e05):
            ka = (int(m["hb_u_res"][j, 0]), str(m["hb_aname"][j, 0]).strip())
            kb = (int(m["hb_u_res"][j, 1]), str(m["hb_aname"][j, 1]).strip())
            hit = key_to_idx.get((ka, kb))
            if hit is not None:
                idx_p, d_p = hit
                out6[j] = p6[idx_p]
                out7[j] = p7[idx_p]
                max_d0_diff = max(max_d0_diff, abs(d_p - float(m["hb_d0"][j])))
                matched_total += 1
        vm = np.isfinite(out7)
        per_prot_out[prot] = {"p2006": out6, "p2007": out7, "unseen_by_t1": prot not in t1_train_prots}
        all_y.append(m["hb_y"][vm])
        all_p6.append(out6[vm])
        all_p7.append(out7[vm])
        all_unseen.append(np.full(int(vm.sum()), prot not in t1_train_prots, dtype=bool))

    Y = np.concatenate(all_y, axis=0)
    P6 = np.concatenate(all_p6, axis=0)
    P7 = np.concatenate(all_p7, axis=0)
    U = np.concatenate(all_unseen, axis=0)
    print(f"Matched {matched_total}/{total_e05} ({100*matched_total/max(total_e05,1):.2f}%) E05 hb_form pairs | max_d0_diff={max_d0_diff:.6f}A", flush=True)

    e05_ref = json.loads((M01_DIR / "e05_paired_results.json").read_text(encoding="utf-8"))
    ds_hb = e05_ref["phenomena"]["hb_form"]["downstream"]

    summary = {"n_proteins": len(files), "matched": matched_total, "total": total_e05, "max_d0_diff": max_d0_diff, "results": {}}
    for tag, mask in (("all_49", np.ones(len(Y), dtype=bool)), ("strict_unseen_42", U)):
        if not mask.any():
            continue
        print(f"\n=== T1I2006 & T1I2007 on E05 hb_form [{tag}] (N={int(mask.sum()):,}) ===", flush=True)
        print(f"{'H_ns':>4} | {'T1I2006':>8} {'T1I2007':>8} {'AUC_2007':>8} {'LL_2007':>8} | {'E05_St':>7} {'E05_1ns':>7} {'GBn2':>7} {'MDGen':>7} | {'2007_Rec%':>9}", flush=True)
        print("-" * 92, flush=True)
        summary["results"][tag] = {}
        for hi, h_ns in enumerate((1, 5, 10, 30, 50, 90)):
            y = Y[mask, hi]
            p6, p7 = P6[mask], P7[mask]
            ap6 = float(average_precision_score(y, p6))
            ap7 = float(average_precision_score(y, p7))
            auc7 = float(roc_auc_score(y, p7))
            ll7 = float(log_loss(y, np.clip(p7, 1e-6, 1.0 - 1e-6)))
            ref = ds_hb[str(h_ns)]["ap"]
            g_r = ref["real_1ns"] - ref["static"]
            rec7 = (ap7 - ref["static"]) / g_r if g_r > 1e-6 else float("nan")
            summary["results"][tag][str(h_ns)] = {
                "auprc_2006": ap6, "auprc_2007": ap7, "auc_2007": auc7, "logloss_2007": ll7,
                "e05_static": ref["static"], "e05_real1ns": ref["real_1ns"],
                "e05_gbn2": ref["gbn2_all7"], "e05_mdgen": ref["mdgen_full"],
                "recovery_2007": rec7,
            }
            print(
                f"{h_ns:>4} | {ap6:>8.4f} {ap7:>8.4f} {auc7:>8.4f} {ll7:>8.4f} | "
                f"{ref['static']:>7.4f} {ref['real_1ns']:>7.4f} {ref['gbn2_all7']:>7.4f} {ref['mdgen_full']:>7.4f} | {rec7*100:>+8.1f}%",
                flush=True,
            )

    out_dir = M01_DIR / "runs_t1i2007_e05"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "t1i2007_e05_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez_compressed(
        out_dir / "t1i2007_e05_preds.npz",
        **{f"{p}_p2006": d["p2006"] for p, d in per_prot_out.items()},
        **{f"{p}_p2007": d["p2007"] for p, d in per_prot_out.items()},
    )
    print(f"\nSaved -> {out_dir / 't1i2007_e05_results.json'}", flush=True)


if __name__ == "__main__":
    main()
