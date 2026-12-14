"""Download esm2_t33_650M_UR50D weights into local cache (for T10M4 1D+2D co-evolution extraction)."""
import argparse
import ssl
import certifi
import torch
import esm

ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())
torch.serialization.add_safe_globals([argparse.Namespace])
m, alph = esm.pretrained.esm2_t33_650M_UR50D()
print("Downloaded/cached esm2_t33_650M_UR50D successfully! params:", sum(p.numel() for p in m.parameters()) / 1e6, "M")
