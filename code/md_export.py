"""Export per-replica inputs for the Colab short-MD trial (t3).

For each replica: origin-frame heavy-atom positions (Angstrom),
atom registry (names / residue index / residue name), CA atom index
per residue, and the stride-100 subset rows (win_idx, donor/acceptor
atom and residue indices) from the win cache.
Output: md_inputs/md_{tid}.npz
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
sys.path.insert(0, ".")

from features_real import WS, load_replica
from minitopol import Workspace
from minitopol.registry import Registry
from cg_build import ORIGINS

PROTEINS = ["1bgf_A", "1ifg_A", "1j8r_A", "1mix_A", "1msc_A", "1qw2_A",
            "2b0a_A", "2cg7_A", "2j6b_A", "2qev_A", "2qt4_A", "2w0g_A",
            "3hvv_A", "5ydn_A"]


def main():
    outdir = Path("md_inputs")
    outdir.mkdir(exist_ok=True)
    reg = Registry(Workspace(WS))
    for p in PROTEINS:
        for r in (1, 2, 3):
            tid = f"atlas-{p}-analysis-R{r}"
            cache = outdir / f"md_{tid}.npz"
            if cache.exists():
                print(tid, "skip", flush=True)
                continue
            pos, idx, is_pro, box, n = load_replica(tid)
            top = reg.atoms(tid).to_pydict()
            z = np.load(f"win_hb_{tid}.npz")
            sel = np.isin(z["origin"], ORIGINS)
            np.savez_compressed(
                cache,
                pos=np.stack([pos[t] for t in ORIGINS]).astype(np.float32),
                origins=np.array(ORIGINS),
                names=np.array(top["name"]),
                res_idx=np.asarray(top["residue_index"]),
                res_names=np.array(top["residue_name"]),
                ca_idx=np.asarray(idx["CA"]),
                win_idx=np.where(sel)[0],
                d_atom=z["d_atom"][sel], a_atom=z["a_atom"][sel],
                d_res=z["d_res"][sel], a_res=z["a_res"][sel],
            )
            print(tid, "done", flush=True)


if __name__ == "__main__":
    main()
