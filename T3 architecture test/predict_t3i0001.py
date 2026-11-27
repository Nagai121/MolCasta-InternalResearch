"""Score aligned ROD candidates from a static-feature NPZ file."""
import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from train_t3i0001 import OUTPUT, new_model, predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("candidates", type=Path, help="NPZ containing x and pairs")
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=OUTPUT / "T3I0001.pt")
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if "config" in checkpoint:
        _, arm, width, _ = checkpoint["config"]
    else:
        arm, width = "smooth_edge_rod", checkpoint["width"]
    scaler = StandardScaler()
    scaler.mean_ = np.asarray(checkpoint["feature_mean"])
    scaler.scale_ = np.asarray(checkpoint["feature_scale"])
    scaler.n_features_in_ = len(scaler.mean_)
    with np.load(args.candidates) as arrays:
        x, pairs = arrays["x"], arrays["pairs"]
    if x.ndim != 2 or x.shape[1] != scaler.n_features_in_ or pairs.shape != (len(x), 2):
        raise ValueError(f"Expected {scaler.n_features_in_} features and aligned two-column atom pairs")
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected nonempty finite features")
    outputs = []
    for state in checkpoint["weights"]:
        model = new_model(arm, width, scaler.n_features_in_)
        model.load_state_dict(state)
        outputs.append(predict(model, x, scaler, device))
    probabilities, relations = (np.mean(parts, axis=0) for parts in zip(*outputs))
    if checkpoint.get("arm") == "rich_direct":
        left, right = probabilities[:, :-1], probabilities[:, 1:]
        relations = np.stack(((1-left)*(1-right), (1-left)*right,
                              left*(1-right), left*right), axis=-1)
    # Each column indexes the common candidate table, best candidate first.
    ranking = np.argsort(-probabilities, axis=0, kind="stable")
    np.savez_compressed(
        args.output, pairs=pairs, horizons=checkpoint["horizons"],
        p_formed=probabilities, p_00_01_10_11=relations, ranking=ranking,
    )


if __name__ == "__main__":
    main()
