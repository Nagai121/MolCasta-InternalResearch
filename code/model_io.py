"""Text (JSON) checkpoints for the experiment models.

The GitHub snapshot route accepts UTF-8 files only, so checkpoints are
stored as JSON tree/weight dumps instead of pickles. Floats round-trip
exactly through Python's json (repr-based), and load_* functions
rebuild predictors whose outputs were verified to match the original
models exactly (see export_models.py).
"""
import json
import numpy as np

def dump_gbm(model, path, manifest):
    trees = []
    for stage in model._predictors:
        for t in (stage if isinstance(stage, (list, tuple)) else [stage]):
            nd = t.nodes
            trees.append({
                "feature": nd["feature_idx"].astype(int).tolist(),
                "threshold": nd["num_threshold"].astype(float).tolist(),
                "left": nd["left"].astype(int).tolist(),
                "right": nd["right"].astype(int).tolist(),
                "value": nd["value"].astype(float).tolist(),
                "missing_go_to_left": nd["missing_go_to_left"].astype(int).tolist(),
                "is_leaf": nd["is_leaf"].astype(int).tolist(),
            })
    doc = {"kind": "hist_gbm_trees", "baseline": float(model._baseline_prediction.ravel()[0]),
           "manifest": manifest, "trees": trees}
    with open(path, "w") as f:
        json.dump(doc, f)

class JsonGBM:
    def __init__(self, path):
        with open(path) as f:
            doc = json.load(f)
        self.baseline = doc["baseline"]
        self.manifest = doc["manifest"]
        self.trees = [{k: np.asarray(v) for k, v in t.items()} for t in doc["trees"]]

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        raw = np.full(len(X), self.baseline)
        for t in self.trees:
            node = np.zeros(len(X), dtype=int)
            for _ in range(64):
                leaf = t["is_leaf"][node] == 1
                if leaf.all():
                    break
                f = t["feature"][node]
                go_left = np.where(np.isnan(X[np.arange(len(X)), f]),
                                   t["missing_go_to_left"][node] == 1,
                                   X[np.arange(len(X)), f] <= t["threshold"][node])
                nxt = np.where(go_left, t["left"][node], t["right"][node])
                node = np.where(leaf, node, nxt)
            raw += t["value"][node]
        p = 1.0 / (1.0 + np.exp(-raw))
        return np.stack([1 - p, p], axis=1)

def dump_mlp(pipeline, path, manifest):
    scaler = pipeline.named_steps["standardscaler"]
    mlp = pipeline.named_steps["mlpclassifier"]
    doc = {"kind": "mlp_weights",
           "scaler_mean": scaler.mean_.astype(float).tolist(),
           "scaler_scale": scaler.scale_.astype(float).tolist(),
           "coefs": [c.astype(float).tolist() for c in mlp.coefs_],
           "intercepts": [b.astype(float).tolist() for b in mlp.intercepts_],
           "manifest": manifest}
    with open(path, "w") as f:
        json.dump(doc, f)

class JsonMLP:
    def __init__(self, path):
        with open(path) as f:
            doc = json.load(f)
        self.mean = np.asarray(doc["scaler_mean"]); self.scale = np.asarray(doc["scaler_scale"])
        self.coefs = [np.asarray(c) for c in doc["coefs"]]
        self.intercepts = [np.asarray(b) for b in doc["intercepts"]]
        self.manifest = doc["manifest"]

    def predict_proba(self, X):
        h = (np.asarray(X, dtype=np.float64) - self.mean) / self.scale
        for W, b in zip(self.coefs[:-1], self.intercepts[:-1]):
            h = np.maximum(0.0, h @ W + b)
        z = (h @ self.coefs[-1] + self.intercepts[-1]).ravel()
        p = 1.0 / (1.0 + np.exp(-z))
        return np.stack([1 - p, p], axis=1)
