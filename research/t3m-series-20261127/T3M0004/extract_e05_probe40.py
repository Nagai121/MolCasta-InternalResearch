"""Extract MolCasta T3M0004 Dedicated Dual-Probe MD features (probe40 + origin_h_cos)
for all 49 E05 proteins, caching each protein cleanly in experiments/T3M0004/e05_probe40_cache/.
"""
from __future__ import annotations

import time
from pathlib import Path
import numpy as np

from molcasta_probe_md import pick_openmm_platform, run_dual_probe_md

ROOT = Path(r"d:\KineScope")
E05_PACK = ROOT / "experiments" / "M01_system1_3stage" / "e05_test_pack" / "base" / "e05_test"
CACHE_DIR = ROOT / "experiments" / "T3M0004" / "e05_probe40_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def main():
    files = sorted(E05_PACK.glob("*.npz"))
    platform = pick_openmm_platform()
    print(f"=== Extracting T3M0004 Probe-40 on {len(files)} E05 proteins (Platform: {platform.getName()}) ===", flush=True)
    t0 = time.perf_counter()
    times = []
    max_err = 0.0

    for idx, f in enumerate(files, 1):
        prot = f.stem
        out_f = CACHE_DIR / f"{prot}.npz"
        if out_f.exists():
            z_old = np.load(out_f)
            max_err = max(max_err, float(z_old["max_d0_err"]))
            print(f"[{idx:02d}/{len(files)}] {prot} CACHED (N={len(z_old['probe40'])})", flush=True)
            continue

        with np.load(f, allow_pickle=True) as z:
            pdb_text = str(z["pdb_f10_text"])
            pair_u_res = z["hb_form_pair_u_res"]
            pair_aname = z["hb_form_pair_aname"]
            d0_ref = z["hb_form_series"][:, -1].astype(np.float32)

        res = run_dual_probe_md(
            pdb_text=pdb_text,
            pair_u_res=pair_u_res,
            pair_aname=pair_aname,
            d0_ref=d0_ref,
            prot=prot,
            platform=platform,
        )
        np.savez_compressed(
            out_f,
            protein=np.array(prot),
            probe40=res["probe40"],
            origin_h_cos=res["origin_h_cos"],
            valid=res["valid"],
            max_d0_err=np.float32(res["max_d0_err"]),
            elapsed_s=np.float32(res["elapsed_s"]),
        )
        times.append(res["elapsed_s"])
        max_err = max(max_err, res["max_d0_err"])
        eta = (len(files) - idx) * float(np.mean(times)) / 60.0
        print(
            f"[{idx:02d}/{len(files)}] {prot:7s} | N={len(d0_ref):4d} | "
            f"{res['elapsed_s']:5.1f}s | d0_err={res['max_d0_err']:.4f}A | ETA={eta:.1f}m",
            flush=True,
        )

    print(
        f"\nDone! {len(files)}/49 proteins cached in {(time.perf_counter()-t0)/60.0:.1f} min | "
        f"max_d0_err={max_err:.4f}A",
        flush=True,
    )


if __name__ == "__main__":
    main()
