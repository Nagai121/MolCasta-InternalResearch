"""Battery batch 2, trial: ESM2 residue embeddings as GBM features.

Approved by Echizen (2026-11-16): sequence-derived embeddings are in
scope for the "single structure input" spec. Motivation (literature
check, idea_supply/findings.md F2-F5): cryptic-pocket controls give
geometry-only AUC 0.498 vs ESM2-only 0.817; CryptoBench ESM2-3B 0.88
vs structure models 0.76.

Model: ESM2 t30_150M_UR50D (embedding dim 640), one forward pass per
protein on CPU. ESMDance was not chosen: weights/code ship via a
research repo rather than a package index (worse availability and
reproducibility), and ESM2 is the model behind the cited numbers.
150M rather than 650M/3B because this VM is CPU-only and throttled;
14 proteins x ~100-400 residues is minutes at 150M.

Features (68 per pair): the win caches carry d_res / a_res per row,
indexing the kept-residue sequence (phenomena._res_maps; verified
1mix_A 205 residues with max index 204, 2qt4_A 94/93).
- PCA to 32 dims per residue, fitted on the pooled residue embeddings
  of the 13 TRAINING proteins only (test protein residues never enter
  the PCA fit): donor 32 + acceptor 32.
- 4 scalars from the raw 640-dim embeddings: cosine(e_d, e_a),
  mean|e_d - e_a|, mean(e_d * e_a), ||e_d - e_a||_2 / sqrt(640).

Arms: base14, rich, base+win (reference), base+esm ([X|E]),
rich+esm ([X|R|E]). Recovery vs base14/base+win on the identical
capped samples (train_test mirrors battery2_common, carrying d_res /
a_res through the same cap; a y-parity assert guards the mirror).

Checkpointing: per-test ckpt json after each arm group, embedding
cache esm_emb_<protein>.npz, pair-feature cache esm_pair_<test>.npz.
Requires fair-esm (pip install fair-esm) or transformers; embeddings
are extracted with whichever imports.
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
sys.path.insert(0, ".")
from sklearn.decomposition import PCA

from battery2_common import (PROTEINS, load as common_load, cap,
                             base_arms, add_recovery, save_partial,
                             load_partial, fit_eval, LI)

AA3TO1 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
          "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "HSD": "H",
          "HSE": "H", "HSP": "H", "ILE": "I", "LEU": "L", "LYS": "K",
          "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T",
          "TRP": "W", "TYR": "Y", "VAL": "V"}
N_PCA = 32


def load_full(protein):
    """Mirror of battery2_common.load, plus d_res/a_res per row."""
    Xs, Rs, Ws, ys, DRs, ARs = [], [], [], [], [], []
    for r in (1, 2, 3):
        z = np.load(f"win_hb_atlas-{protein}-analysis-R{r}.npz")
        q = np.load(f"rich_hb_atlas-{protein}-analysis-R{r}.npz")
        m = (~z["state"]) & z["valid"][:, LI]
        Xs.append(z["X"][m])
        Rs.append(q["R"][m])
        Ws.append(z["W"][m])
        ys.append(z["Y"][:, LI][m])
        DRs.append(z["d_res"][m])
        ARs.append(z["a_res"][m])
    return (np.concatenate(Xs), np.concatenate(Rs), np.concatenate(Ws),
            np.concatenate(ys), np.concatenate(DRs), np.concatenate(ARs))


def train_test_esm(test):
    Xtr, Rtr, Wtr, ytr, DRtr, ARtr = [], [], [], [], [], []
    train_prots = []
    for p in PROTEINS:
        if p == test:
            continue
        X, R, W, y, DR, AR = load_full(p)
        (Xc, Rc, Wc, DRc, ARc), yc = cap([X, R, W, DR, AR], y)
        train_prots.append(p)
        Xtr.append(Xc); Rtr.append(Rc); Wtr.append(Wc); ytr.append(yc)
        DRtr.append(DRc); ARtr.append(ARc)
        del X, R, W, y, DR, AR
        gc.collect()
    Xte, Rte, Wte, yte, DRte, ARte = load_full(test)
    # parity guard: the mirror must reproduce common.load's test rows
    _, _, _, y_ref = common_load(test)
    assert len(yte) == len(y_ref) and float(yte.sum()) == float(y_ref.sum()), \
        "load mirror diverged from battery2_common.load"
    del y_ref
    return (np.concatenate(Xtr), np.concatenate(Rtr), np.concatenate(Wtr),
            np.concatenate(ytr), np.concatenate(DRtr), np.concatenate(ARtr),
            Xte, Rte, Wte, yte, DRte, ARte, train_prots)


def sequence_of(protein):
    from phenomena import _res_maps
    tid = f"atlas-{protein}-analysis-R1"
    _, rnames, _, _ = _res_maps(tid)
    return "".join(AA3TO1.get(r, "X") for r in rnames), len(rnames)


def protein_embedding(protein):
    """Per-residue ESM2 embeddings (n_res, 640) float32, cached."""
    cache = Path(f"esm_emb_{protein}.npz")
    if cache.exists():
        return np.load(cache)["E"]
    seq, n_res = sequence_of(protein)
    import torch
    try:
        import esm
        model, alphabet = esm.pretrained.esm2_t30_150M_UR50D()
        batch_converter = alphabet.get_batch_converter()
        layer = model.num_layers
        model.eval()
        _, _, toks = batch_converter([(protein, seq)])
        with torch.no_grad():
            out = model(toks, repr_layers=[layer])
        E = out["representations"][layer][0, 1:len(seq) + 1].numpy()
    except ImportError:
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained("facebook/esm2_t30_150M_UR50D")
        model = AutoModel.from_pretrained("facebook/esm2_t30_150M_UR50D")
        model.eval()
        toks = tok(seq, return_tensors="pt")
        with torch.no_grad():
            out = model(**toks)
        E = out.last_hidden_state[0, 1:len(seq) + 1].numpy()
    E = np.asarray(E, dtype=np.float32)
    assert E.shape[0] == n_res, f"{protein}: {E.shape[0]} != {n_res} residues"
    np.savez(cache, E=E)
    print(f"{protein} embeddings cached {E.shape}", flush=True)
    return E


def pair_features(E_by_prot, prot_of_row, DR, AR, pca):
    """68-dim pair features for rows grouped by protein (dict order)."""
    blocks = []
    for prot, sl in prot_of_row:
        E = E_by_prot[prot]
        ed = E[DR[sl]].astype(np.float64)
        ea = E[AR[sl]].astype(np.float64)
        pd_ = pca.transform(ed.astype(np.float32))
        pa_ = pca.transform(ea.astype(np.float32))
        num = (ed * ea).sum(axis=1)
        den = np.linalg.norm(ed, axis=1) * np.linalg.norm(ea, axis=1) + 1e-12
        scal = np.stack([num / den,
                         np.abs(ed - ea).mean(axis=1),
                         (ed * ea).mean(axis=1),
                         np.linalg.norm(ed - ea, axis=1) / np.sqrt(ed.shape[1])],
                        axis=1)
        blocks.append(np.concatenate([pd_, pa_, scal], axis=1).astype(np.float32))
        del ed, ea
        gc.collect()
    return np.concatenate(blocks, axis=0)


def main():
    out = load_partial("results_battery3_esm.json")
    for test in ["1mix_A", "2qt4_A"]:
        if test in out:
            print(f"{test} already done, skipping", flush=True)
            continue
        ck = Path(f"ckpt_b3esm_{test}.json")
        res = json.loads(ck.read_text()) if ck.exists() else {}

        def save_ck():
            ck.write_text(json.dumps(res, indent=1))

        (Xtr, Rtr, Wtr, ytr, DRtr, ARtr,
         Xte, Rte, Wte, yte, DRte, ARte, train_prots) = train_test_esm(test)

        if not all(k in res for k in ("base14", "rich", "base+win")):
            res.update(base_arms(Xtr, Rtr, Wtr, ytr, Xte, Rte, Wte, yte))
            save_ck()

        epath = Path(f"esm_pair_{test}.npz")
        if epath.exists():
            z = np.load(epath)
            Etr, Ete = z["Etr"], z["Ete"]
            print(f"{test} pair features loaded from cache", flush=True)
        else:
            E_by_prot = {p: protein_embedding(p)
                         for p in train_prots + [test]}
            pool = np.concatenate([E_by_prot[p] for p in train_prots], axis=0)
            pca = PCA(n_components=N_PCA, random_state=0).fit(pool)
            del pool
            # row -> protein blocks for the capped training concatenation
            counts, off = [], 0
            # recompute per-protein capped counts in concatenation order
            tmp_counts = []
            for p in train_prots:
                _, _, _, y_p, _, _ = load_full(p)
                tmp_counts.append(min(len(y_p), 30000))
                del y_p
            blocks_tr, off = [], 0
            for p, c in zip(train_prots, tmp_counts):
                blocks_tr.append((p, slice(off, off + c)))
                off += c
            Etr = pair_features(E_by_prot, blocks_tr, DRtr, ARtr, pca)
            Ete = pair_features(E_by_prot, [(test, slice(0, len(yte)))],
                                DRte, ARte, pca)
            del E_by_prot, pca
            gc.collect()
            np.savez(epath, Etr=Etr, Ete=Ete)
            print(f"{test} pair features cached", flush=True)

        for tag, Atr, Ate in (
                ("base+esm", np.concatenate([Xtr, Etr], 1),
                 np.concatenate([Xte, Ete], 1)),
                ("rich+esm", np.concatenate([Xtr, Rtr, Etr], 1),
                 np.concatenate([Xte, Rte, Ete], 1))):
            if tag not in res:
                res[tag] = fit_eval(Atr, Ate, ytr, yte)
                print(f"{test} {tag} AUC {res[tag]['auc']:.4f}", flush=True)
                save_ck()
            del Atr, Ate
            gc.collect()
        out[test] = add_recovery(res)
        save_partial("results_battery3_esm.json", out)
        ck.unlink(missing_ok=True)
        del Xtr, Rtr, Wtr, ytr, Xte, Rte, Wte, yte, Etr, Ete, res
        gc.collect()


if __name__ == "__main__":
    main()
