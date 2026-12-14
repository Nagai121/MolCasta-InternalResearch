"""T10M4 Step 1: Extract ESM-2 650M (esm2_t33_650M_UR50D) 1D PCA-128 + 2D Co-Evolution Contact Map (R, R)!

Strict Zero-Leak:
  - PCA-128 projection (mean, W_pca, std_pca) is fit STRICTLY on `train` (1,060 proteins) only!
  - Extracts for all 1,137 proteins in bf16 on GPU (~3-4 minutes, ~180 MB fp16 cache).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import esm

ROOT = Path(r"d:\KineScope")
T6M2_DIR = ROOT / "experiments" / "T6M2_FlashGuidanceGen"
T6M11_DIR = ROOT / "experiments" / "T6M11_CPU_Sub1s"
OUT_DIR = ROOT / "experiments" / "T10M4_ESM650M_U25"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for _p in (T6M2_DIR, T6M11_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from train_t6m2_pattern import load_t6m2_splits
from prep_fast_plm_and_anmlrt import get_seq_from_item


@torch.no_grad()
def main():
    t0 = time.perf_counter()
    torch.serialization.add_safe_globals([argparse.Namespace])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== T10M4 Extracting ESM-2 650M 1D PCA-128 + 2D Co-Evolution Contacts | device={device} ===", flush=True)

    train_c, val_c, test_c, _, _, _, _ = load_t6m2_splits(need_train=True)
    train_prots = {d["protein"] for d in train_c}
    all_items = list(train_c) + list(val_c) + list(test_c)

    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    batch_converter = alphabet.get_batch_converter()
    model = model.to(device).eval()
    n_layers = 33

    raw_rep: dict[str, torch.Tensor] = {}
    contacts_2d: dict[str, torch.Tensor] = {}
    cstats_1d: dict[str, torch.Tensor] = {}

    for i, it in enumerate(all_items, 1):
        prot = it["protein"]
        if prot in raw_rep:
            continue
        seq = get_seq_from_item(it)
        L = len(seq)
        if L <= 1022:
            _, _, toks = batch_converter([(prot, seq)])
            toks = toks.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(toks, repr_layers=[n_layers], return_contacts=True)
                rep = out["representations"][n_layers][0, 1:L + 1].float().cpu()
                cmap = out["contacts"][0, :L, :L].float().cpu()
        else:
            # Chunk long sequences (>1022) cleanly
            chunks = []
            cmap = torch.zeros((L, L), dtype=torch.float32)
            for s0 in range(0, L, 900):
                e0 = min(L, s0 + 1000)
                sub = seq[s0:e0]
                _, _, toks = batch_converter([(prot, sub)])
                toks = toks.to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = model(toks, repr_layers=[n_layers], return_contacts=True)
                    r_sub = out["representations"][n_layers][0, 1:len(sub) + 1].float().cpu()
                    c_sub = out["contacts"][0, :len(sub), :len(sub)].float().cpu()
                if s0 == 0:
                    chunks.append(r_sub)
                else:
                    chunks.append(r_sub[100:])
                cmap[s0:e0, s0:e0] = torch.maximum(cmap[s0:e0, s0:e0], c_sub)
            rep = torch.cat(chunks, dim=0)[:L]

        # Symmetrize & compute per-residue 6-dim evolutionary contact stats
        cmap = 0.5 * (cmap + cmap.T)
        idx = torch.arange(L)
        sdiff = (idx[:, None] - idx[None, :]).abs()
        m_long = (sdiff >= 6).float()
        m_loc = ((sdiff >= 1) & (sdiff < 6)).float()
        cl = cmap * m_long
        sum_long = cl.sum(-1)
        mean_long = sum_long / m_long.sum(-1).clamp(min=1.0)
        max_long = cl.max(-1).values
        n_gt05 = (cl > 0.5).float().sum(-1) / 10.0
        sum_loc = (cmap * m_loc).sum(-1) / 5.0
        p_norm = cl / sum_long.unsqueeze(-1).clamp(min=1e-4)
        ent = -(p_norm * torch.log(p_norm.clamp(min=1e-6))).sum(-1) / np.log(max(L, 2))
        cs = torch.stack([torch.log1p(sum_long), mean_long * 10.0, max_long, n_gt05, sum_loc, ent], dim=-1)

        raw_rep[prot] = rep.to(torch.float16)
        contacts_2d[prot] = cmap.to(torch.float16)
        cstats_1d[prot] = cs.to(torch.float16)

        if i % 200 == 0 or i == len(all_items):
            print(f"  ESM-2 650M {i}/{len(all_items)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    del model
    torch.cuda.empty_cache()

    # Fit PCA-128 STRICTLY on train_prots (ZERO LEAK!)
    print("Fitting train-only PCA-128 on ESM-2 650M 1280-dim representations...", flush=True)
    tr_vecs = torch.cat([raw_rep[p].float() for p in raw_rep if p in train_prots], dim=0)
    # Subsample up to 120,000 residues for fast exact SVD
    if tr_vecs.size(0) > 120000:
        g = torch.Generator().manual_seed(42)
        tr_vecs = tr_vecs[torch.randperm(tr_vecs.size(0), generator=g)[:120000]]
    mean = tr_vecs.mean(dim=0)
    centered = tr_vecs - mean
    _, _, Vh = torch.linalg.svd(centered, full_matrices=False)
    W_pca = Vh[:128].T.contiguous()  # (1280, 128)
    proj_tr = centered @ W_pca
    std_pca = proj_tr.std(dim=0).clamp(min=1e-4)

    pca128 = {}
    for p, r in raw_rep.items():
        z = (((r.float() - mean) @ W_pca) / std_pca).clamp(-6.0, 6.0)
        pca128[p] = z.to(torch.float16)

    out_p = OUT_DIR / "esm2_650m_1d2d_cache.pt"
    torch.save({
        "model_name": "esm2_t33_650M_UR50D",
        "mean": mean.cpu(), "W_pca": W_pca.cpu(), "std_pca": std_pca.cpu(),
        "pca128": pca128,
        "contacts_2d": contacts_2d,
        "cstats_1d": cstats_1d,
    }, out_p)
    print(f"Saved {out_p} ({len(pca128)} proteins, {out_p.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
