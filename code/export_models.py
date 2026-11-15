"""Train the reference models, export JSON checkpoints, and verify
that the reloaded checkpoints reproduce the original predictions."""
import sys, json
import numpy as np
sys.path.insert(0, ".")
from features_real2_fast import build_v2_fast
from features_real3_fast import build_v3_fast
from rod_eval import evaluate
from model_io import dump_gbm, dump_mlp, JsonGBM, JsonMLP
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def load(build, p, cap=None):
    Xs, ys = [], []
    for r in ("R1", "R2", "R3"):
        X, y, _ = build(f"atlas-{p}-analysis-{r}", 10)
        Xs.append(X); ys.append(y)
    X, y = np.concatenate(Xs), np.concatenate(ys)
    if cap and len(y) > cap:
        idx = np.random.default_rng(0).choice(len(y), cap, replace=False)
        X, y = X[idx], y[idx]
    return X, y

P7 = ["2qt4_A", "2w0g_A", "3hvv_A", "5ydn_A", "2qev_A", "2b0a_A", "1j8r_A"]
BASE = dict(max_iter=400, learning_rate=0.06, max_leaf_nodes=63, random_state=0)

for tag, build, feats in (("gbm_v2", build_v2_fast, 37), ("gbm_v3", build_v3_fast, 59)):
    Xtr = np.concatenate([load(build, p, 60_000)[0] for p in P7])
    ytr = np.concatenate([load(build, p, 60_000)[1] for p in P7])
    Xte, yte = load(build, "1mix_A")
    m = HistGradientBoostingClassifier(**BASE)
    m.fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]
    met = evaluate(yte, p)
    names = list(build("atlas-2qt4_A-analysis-R1", 10)[2])
    manifest = {"model": "HistGradientBoostingClassifier", "hyperparams": BASE,
                "features": names, "n_features": feats,
                "train_proteins": P7, "train_samples": int(len(ytr)), "train_cap_per_protein": 60000,
                "task": "backbone H-bond formation (N...O <= 3.5 A) at lag 10 frames (1 ns), "
                        "candidates: ROD filter survivors (type rule, d_NO <= 6 A, not bonded at t, PRO donors excluded)",
                "test_protein": "1mix_A", "metrics_test": met}
    path = f"checkpoint_{tag}.json"
    dump_gbm(m, path, manifest)
    p2 = JsonGBM(path).predict_proba(Xte)[:, 1]
    print(f"{tag}: metrics {met} | reload max|dp| = {np.abs(p - p2).max():.2e}", flush=True)

# MLP on v3 (same config as loop iter3)
Xtr = np.concatenate([load(build_v3_fast, p, 60_000)[0] for p in P7])
ytr = np.concatenate([load(build_v3_fast, p, 60_000)[1] for p in P7])
Xte, yte = load(build_v3_fast, "1mix_A")
sub = np.random.default_rng(0).choice(len(ytr), 300_000, replace=False)
mlp = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.1,
                                                    max_iter=60, random_state=0))
mlp.fit(Xtr[sub], ytr[sub])
p = mlp.predict_proba(Xte)[:, 1]
met = evaluate(yte, p)
manifest = {"model": "MLPClassifier(64,32) + StandardScaler", "features": list(build_v3_fast("atlas-2qt4_A-analysis-R1", 10)[2]),
            "train_proteins": P7, "train_samples": 300000, "test_protein": "1mix_A", "metrics_test": met}
dump_mlp(mlp, "checkpoint_mlp_v3.json", manifest)
p2 = JsonMLP("checkpoint_mlp_v3.json").predict_proba(Xte)[:, 1]
print(f"mlp_v3: metrics {met} | reload max|dp| = {np.abs(p - p2).max():.2e}", flush=True)
print("EXPORT_DONE")
