"""Train/evaluate H-bond formation predictors, split by trajectory."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from features import build, FEATURE_NAMES
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss, brier_score_loss

TEST = {"traj_go128_s6", "traj_go256_s2", "traj_go384_s3"}
LAG = int(sys.argv[1]) if len(sys.argv) > 1 else 25

def load_all(lag):
    data = {}
    for conv in sorted(Path(".").glob("traj_go*_conv")):
        name = conv.name[:-5]
        X, y = build(conv, lag)
        data[name] = (X, y)
        print(f"{name}: {len(y)} samples, positive rate {y.mean():.4f}")
    return data

def evaluate(model, X, y, label):
    p = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model(X)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    print(f"  {label}: AUC {roc_auc_score(y, p):.4f}  AUPRC {average_precision_score(y, p):.4f} "
          f"(base {y.mean():.4f})  logloss {log_loss(y, p):.4f}  brier {brier_score_loss(y, p):.4f}")
    return p

def main():
    data = load_all(LAG)
    Xtr = np.concatenate([v[0] for k, v in data.items() if k not in TEST])
    ytr = np.concatenate([v[1] for k, v in data.items() if k not in TEST])
    Xte = np.concatenate([v[0] for k, v in data.items() if k in TEST])
    yte = np.concatenate([v[1] for k, v in data.items() if k in TEST])
    print(f"lag {LAG}: train {len(ytr)} (pos {ytr.mean():.4f}), test {len(yte)} (pos {yte.mean():.4f})")
    rng = np.random.default_rng(0)
    if len(ytr) > 300_000:
        idx = rng.choice(len(ytr), 300_000, replace=False)
        Xtr_s, ytr_s = Xtr[idx], ytr[idx]
    else:
        Xtr_s, ytr_s = Xtr, ytr
    models = {
        "logreg distance-only": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "logreg all features": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "MLP all features": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=60, early_stopping=True, random_state=0)),
    }
    base = np.full(len(yte), ytr.mean())
    print(f"  base rate: logloss {log_loss(yte, np.clip(base, 1e-6, 1-1e-6)):.4f}  brier {brier_score_loss(yte, base):.4f}")
    for name, m in models.items():
        Xs = Xtr_s[:, [0]] if "distance-only" in name else Xtr_s
        Xt = Xte[:, [0]] if "distance-only" in name else Xte
        m.fit(Xs, ytr_s)
        print(name)
        evaluate(m, Xt, yte, "test (held-out trajectories)")
        evaluate(m, Xs[: len(ytr_s)], ytr_s, "train (subsample)")
        if "logreg all" in name:
            coef = m[-1].coef_[0]
            print("  coefficients:", {f: round(float(c), 3) for f, c in zip(FEATURE_NAMES, coef)})
    Path(f"train_result_lag{LAG}.json").write_text(json.dumps({"lag": LAG, "train_n": int(len(ytr)), "test_n": int(len(yte))}))

if __name__ == "__main__":
    main()
