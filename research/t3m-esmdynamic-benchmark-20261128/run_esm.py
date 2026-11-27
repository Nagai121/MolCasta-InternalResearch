"""Run the pinned official inference CLI using verified local checkpoints."""
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import torch

ROOT = Path(__file__).resolve().parent
SIZES = {
    "esmdynamic.pt": 383731643,
    "esmfold_3B_v1.pt": 2771653574,
    "esm2_t36_3B_UR50D.pt": 5678116398,
    "esm2_t36_3B_UR50D-contact-regression.pt": 6759,
}
for name, size in SIZES.items():
    if (ROOT/"weights"/name).stat().st_size != size:
        raise ValueError(f"Wrong checkpoint size: {name}")


def load_verified_local(url, *, file_name=None, map_location=None, **kwargs):
    name = file_name or Path(urlsplit(url).path).name
    if name not in SIZES:
        raise ValueError(f"Unexpected model URL {url}")
    path = ROOT/"weights"/name
    try:
        return torch.load(path, map_location=map_location, weights_only=False, mmap=True)
    except RuntimeError as exc:
        if "mmap can only be used" not in str(exc):
            raise
        return torch.load(path, map_location=map_location, weights_only=False)


def main():
    for folder in ("deps", "openfold", "upstream"):
        sys.path.insert(0,str(ROOT/folder))
    torch.hub.load_state_dict_from_url = load_verified_local
    from esm.esmdynamic.esmdynamic import ESMDynamic
    from esm.esmdynamic.predict import main as predict

    original = ESMDynamic.predict_from_seqs

    def measured(model, sequences, **kwargs):
        device = next(model.parameters()).device
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        result = original(model, sequences, **kwargs)
        peak, reserved = None, None
        if device.type == "cuda":
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated()
            reserved = torch.cuda.max_memory_reserved()
        print(json.dumps({"sequence_lengths": [len(s) for s in sequences],
                          "forward_s": time.perf_counter()-start,
                          "peak_cuda_allocated_bytes": peak, "peak_cuda_reserved_bytes": reserved,
                          "device": str(device)}), flush=True)
        return result

    ESMDynamic.predict_from_seqs = measured
    started = time.perf_counter()
    predict()
    wall = {"whole_cli_s":time.perf_counter()-started}
    try:
        import psutil
    except ImportError:
        pass
    else:
        mem=psutil.Process().memory_info()
        wall["peak_process_rss_bytes"]=getattr(mem,"peak_wset",None)
        wall["process_rss_at_end_bytes"]=mem.rss
    print(json.dumps(wall), flush=True)


if __name__ == "__main__":
    main()
