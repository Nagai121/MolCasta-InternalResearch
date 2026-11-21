"""Publish reproducible initial-trajectory-effect datasets and plots from Actions artifacts.

Expected input directories: atlas35/, atlas100/, fs/, fluc/.
No performance values are typed by hand: every figure and CSV derives from saved JSON.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUNS = {
    "atlas35": 44887394482,
    "atlas100": 44889323318,
    "fs": 44894286629,
    "fluc": 44894286629,
}
HORIZONS = (1, 5, 10, 30, 50, 90)
FIELDS = ("auc", "auprc")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    Path(path).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def save_csv(path, fields, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def mean_ci(deltas, seed):
    value = np.asarray([v for v in deltas if v is not None and np.isfinite(v)], dtype=float)
    if not len(value):
        return None, None, None
    rng = np.random.default_rng(seed)
    bootstrap = np.mean(value[rng.integers(len(value), size=(3000, len(value)))], axis=1)
    return float(np.mean(value)), *[float(x) for x in np.quantile(bootstrap, [0.025, 0.975])]


def copied_data(src, out):
    names = {
        "atlas35": ["results.json", "summary.md", "screened_pool.json", "status.json", "execution.log"],
        "atlas100": ["results_100.json", "summary.csv", "summary.md"]
                    + [f"predictions_{h}ns.npz" for h in HORIZONS],
        "fs": ["results.json", "predictions.npz", "execution.log"],
        "fluc": ["results.json", "predictions.npz", "execution.log"],
    }
    for dataset, files in names.items():
        directory = out / "raw" / dataset
        directory.mkdir(parents=True, exist_ok=True)
        for filename in files:
            source = src / dataset / filename
            if not source.is_file():
                raise FileNotFoundError(f"Expected {dataset} artifact: {source}")
            shutil.copy2(source, directory / filename)


def effect_rows(out):
    raw = out / "raw"
    data35 = read(raw / "atlas35" / "results.json")
    data100 = read(raw / "atlas100" / "results_100.json")
    long = {name: read(raw / name / "results.json") for name in ("fs", "fluc")}
    assert data35["selection"] == data100["selection"] == "T1I2006"
    assert data35["test_protein_count"] == 35
    assert data100["test_protein_count"] == 100
    assert data100["test_replicas"] == 300
    assert set(data35["test_proteins"]).issubset(set(data100["test_proteins"]))
    assert data35["history_ns"] == data100["history_ns"] == [0, 1]
    assert len(data35["calibration_proteins"]) == len(data100["calibration_proteins"]) == 8
    assert data35["calibration_proteins"] == data100["calibration_proteins"]
    assert tuple(map(int, data35["by_horizon"])) == HORIZONS
    assert tuple(map(int, data100["by_horizon"])) == HORIZONS

    metrics = []
    per_protein = []
    per_trajectory = []
    for name, result in (("atlas35", data35), ("atlas100", data100)):
        protein_count = result["test_protein_count"]
        for h in HORIZONS:
            block = result["by_horizon"][str(h)]
            individual = block["by_protein"]
            assert len(individual) == protein_count
            for protein, observation in individual.items():
                original = observation["frozen"]
                static = observation["static_sidecar"]
                history = observation["history_sidecar"]
                per_protein.append({
                    "dataset": name, "protein": protein, "horizon_ns": h,
                    "n_candidates": static["n"], "positives": static["positives"],
                    **{f"{m}_frozen": original[m] for m in FIELDS},
                    **{f"{m}_static": static[m] for m in FIELDS},
                    **{f"{m}_history": history[m] for m in FIELDS},
                    **{f"delta_{m}_history_vs_static":
                       history[m] - static[m] if history[m] is not None and static[m] is not None else None
                       for m in FIELDS},
                })
            for index, metric in enumerate(FIELDS):
                differences = [
                    per_protein_row[f"delta_{metric}_history_vs_static"]
                    for per_protein_row in per_protein
                    if per_protein_row["dataset"] == name
                    and per_protein_row["horizon_ns"] == h
                ]
                valid = [v for v in differences if v is not None and np.isfinite(v)]
                mean, low, high = mean_ci(valid, 20261121 + 100 * h + 10 * index + protein_count)
                assert mean is not None
                metrics.append({
                    "dataset": name, "horizon_ns": h, "metric": metric,
                    "aggregation": "protein_macro",
                    "delta_history_vs_static": mean,
                    "ci95_lower": low, "ci95_upper": high,
                    "n_improved_proteins": sum(v > 0 for v in valid),
                    "n_evaluable_proteins": len(valid),
                    "n_candidates": block["test_n"],
                    "n_trajectories": result["test_replicas"],
                    "source_run_id": RUNS[name],
                })
                if name == "atlas100":
                    recorded = block["improvement_vs_static"][metric]
                    assert recorded["better_proteins"] == sum(v > 0 for v in valid)
                    assert abs(recorded["mean_gain"] - mean) < 1e-10
                source = block["micro"] if name == "atlas100" else block
                micro_diff = source["history_sidecar"][metric] - source["static_sidecar"][metric]
                metrics.append({
                    "dataset": name, "horizon_ns": h, "metric": metric,
                    "aggregation": "candidate_micro",
                    "delta_history_vs_static": micro_diff,
                    "ci95_lower": None, "ci95_upper": None,
                    "n_improved_proteins": None, "n_evaluable_proteins": protein_count,
                    "n_candidates": block["test_n"], "n_trajectories": result["test_replicas"],
                    "source_run_id": RUNS[name],
                })
    for name, result in long.items():
        assert result["model"] == "T1I2006"
        assert result["frozen_calibration_horizon_ns"] == 90
        assert result["input_history_ns"] == [0, 1]
        assert result["trajectory_count"] >= 1
        for horizon, block in result["by_horizon"].items():
            h = int(horizon)
            for metric in FIELDS:
                old = block["pooled"]["static90"][metric]
                new = block["pooled"]["history90"][metric]
                diff = None if old is None or new is None else new - old
                metrics.append({
                    "dataset": name, "horizon_ns": h, "metric": metric,
                    "aggregation": "candidate_micro",
                    "delta_history_vs_static": diff,
                    "ci95_lower": None, "ci95_upper": None,
                    "n_improved_proteins": None, "n_evaluable_proteins": 1,
                    "n_candidates": block["pooled"]["history90"]["n"],
                    "n_trajectories": block["trajectory_count"],
                    "source_run_id": RUNS[name],
                })
            for trajectory, observations in block["by_trajectory"].items():
                a = observations["static90"]
                b = observations["history90"]
                per_trajectory.append({
                    "dataset": name, "trajectory": trajectory, "horizon_ns": h,
                    "n_candidates": a["n"], "positives": a["positive"],
                    **{f"{m}_static": a[m] for m in FIELDS},
                    **{f"{m}_history": b[m] for m in FIELDS},
                    **{f"delta_{m}_history_vs_static":
                       b[m] - a[m] if b[m] is not None and a[m] is not None else None
                       for m in FIELDS},
                })
    save_csv(out / "effect_curve.csv",
        ("dataset", "horizon_ns", "metric", "aggregation", "delta_history_vs_static",
         "ci95_lower", "ci95_upper", "n_improved_proteins", "n_evaluable_proteins",
         "n_candidates", "n_trajectories", "source_run_id"), metrics)
    save_csv(out / "per_protein_effect.csv",
        ("dataset", "protein", "horizon_ns", "n_candidates", "positives",
         "auc_frozen", "auprc_frozen", "auc_static", "auprc_static",
         "auc_history", "auprc_history",
         "delta_auc_history_vs_static", "delta_auprc_history_vs_static"), per_protein)
    save_csv(out / "per_trajectory_external_effect.csv",
        ("dataset", "trajectory", "horizon_ns", "n_candidates", "positives",
         "auc_static", "auprc_static", "auc_history", "auprc_history",
         "delta_auc_history_vs_static", "delta_auprc_history_vs_static"), per_trajectory)
    return metrics, data35, data100, long


def chart_macro_and_fraction(rows, metric, out):
    subset = sorted([r for r in rows if
                      r["dataset"] == "atlas100" and r["metric"] == metric
                      and r["aggregation"] == "protein_macro"], key=lambda a: a["horizon_ns"])
    x = np.asarray([r["horizon_ns"] for r in subset])
    y = np.asarray([r["delta_history_vs_static"] for r in subset])
    low = np.asarray([r["ci95_lower"] for r in subset])
    high = np.asarray([r["ci95_upper"] for r in subset])
    frac = np.asarray([r["n_improved_proteins"] / r["n_evaluable_proteins"] for r in subset])
    fig, ax = plt.subplots(figsize=(9, 5.5))
    a = ax.plot(x, y, "-o", linewidth=2, label=f"Mean per-protein Δ{metric.upper()}")
    ax.fill_between(x, low, high, alpha=0.20, label="95% bootstrap interval")
    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set(xlabel="Forecast horizon after 1 ns (ns)",
           ylabel=f"Δ{metric.upper()} (initial history − structure-only)",
           title=f"Initial trajectory benefit, 100 held-out proteins — {metric.upper()}")
    ax.set_xticks(x)
    ax.grid(alpha=.18)
    right = ax.twinx()
    b = right.plot(x, frac * 100, "--s", label="Proteins improved (%)")
    right.set(ylabel="Proteins improved (%)", ylim=(0, 105))
    right.set_yticks((0, 20, 40, 60, 80, 100))
    labels = a + b
    ax.legend(labels, [p.get_label() for p in labels], loc="best", frameon=False)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out / "figures" / f"atlas100_{metric}_with_improved_fraction.{ext}",
                    dpi=200, bbox_inches="tight")
    plt.close(fig)


def chart_cross_dataset(rows, metric, out):
    fig, ax = plt.subplots(figsize=(10, 5.8))
    for dataset, title in (("atlas35", "ATLAS 35 proteins"),
                           ("atlas100", "ATLAS 100 proteins"),
                           ("fs", "Fs peptide (8 MD replicas)"),
                           ("fluc", "FLuc fragment (2 MD replicas)")):
        subset = sorted([r for r in rows if
                         r["dataset"] == dataset and r["metric"] == metric
                         and r["aggregation"] == "candidate_micro"
                         and r["delta_history_vs_static"] is not None],
                        key=lambda a: a["horizon_ns"])
        x = [r["horizon_ns"] for r in subset]
        y = [r["delta_history_vs_static"] for r in subset]
        ax.plot(x, y, "-o", label=title, linewidth=2, markersize=4.5)
    ax.axhline(0, linewidth=1, linestyle="--")
    ax.axvline(90, linewidth=0.8, linestyle=":")
    ax.set_xscale("log")
    ax.set_xticks((1, 5, 10, 30, 50, 90, 100, 200, 300, 500, 750, 990))
    ax.set_xticklabels(("1", "5", "10", "30", "50", "90", "100", "200",
                        "300", "500", "750", "990"), rotation=35)
    ax.set(xlabel="Forecast horizon after 1 ns (ns, logarithmic)",
           ylabel=f"Candidate-pooled Δ{metric.upper()} (history − structure-only)",
           title=f"Initial trajectory benefit by dataset, 1–990 ns — {metric.upper()}")
    ax.grid(alpha=.18)
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out / "figures" / f"extended_{metric}_comparison.{ext}",
                    dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_readme(out, metrics, data35, data100, long):
    atlas = {}
    for n in ("atlas35", "atlas100"):
        rows = {metric: {r["horizon_ns"]: r for r in metrics if
                       r["dataset"] == n and r["metric"] == metric and
                       r["aggregation"] == "protein_macro"} for metric in FIELDS}
        atlas[n] = rows
    def f(x):
        return "NA" if x is None else f"{x:+.5f}"
    summary = []
    for horizon in HORIZONS:
        a = atlas["atlas100"]["auc"][horizon]
        p = atlas["atlas100"]["auprc"][horizon]
        summary.append(
          f"| {horizon} | {f(a['delta_history_vs_static'])} "
          f"| {a['n_improved_proteins']}/100 "
          f"| {f(p['delta_history_vs_static'])} "
          f"| {p['n_improved_proteins']}/100 |"
        )
    text = f"""# 初期軌道0〜1nsの投入による水素結合予測精度への影響

T1I2006の実験結果を、元のGitHub Actions成果物から復元した記録です。
このディレクトリの数値と図は、過去の実験成果物から自動生成しており、恣意的な数値の転記はしていません。

## データの範囲

- **ATLAS 35配列**：35配列×3軌道、予測幅1/5/10/30/50/90ns
- **ATLAS 100配列**：100配列×3軌道、予測幅1/5/10/30/50/90ns。35配列は100配列に含まれ、独立した追試集団ではありません。
- **Fsペプチド**：同一ペプチドの8軌道、最長約490ns先
- **FLuc断片**：同一タンパク質断片の2軌道、最長990ns先

すべて入力履歴は絶対時刻0〜1ns、予測起点は絶対時刻1nsです。
モデル本体T1I2006は凍結し、構造のみの補正モデルと、初期履歴を加えた補正モデルを比較しています。
差分は **初期軌道あり − 構造のみ** です。

ATLASの補正モデルは時間幅ごとに学習されています。外部Fs/FLucではATLASの90ns先用に学習した補正モデルをそのまま長時間外挿しています。
したがって、ATLASと外部データの点を1本の連続した学習曲線と見なすことはできません。

## ATLAS 100配列：配列ごとの平均精度改善（マクロ平均）

| 予測時間幅(ns) | 平均ΔAUC | AUC改善配列 | 平均ΔAUPRC | AUPRC改善配列 |
|---:|---:|---:|---:|---:|
{chr(10).join(summary)}

95%区間は「配列」を再標本化する3000回のブートストラップによって推定しています。
Fs/FLucはそれぞれ同じ配列の少数軌道なので、配列間の信頼区間は付けていません。

## ファイル

- \`effect_curve.csv\`：全データセットの影響曲線用データ。ATLASは配列マクロと候補プール集計を区別。
- \`per_protein_effect.csv\`：35配列・100配列の各配列×各時間幅の評価値、改善幅。
- \`per_trajectory_external_effect.csv\`：Fs/FLuc各軌道×各時間幅の評価値。
- \`figures/atlas100_auc_with_improved_fraction.png\` と \`...auprc...\`：改善幅、配列単位95%区間、改善配列割合。
- \`figures/extended_auc_comparison.png\` と \`...auprc...\`：35/100配列と外部100〜990nsの比較。横軸は対数。
- \`raw/atlas35/results.json\`：35配列の記録。
- \`raw/atlas100/results_100.json\`：100配列の記録。
- \`raw/atlas100/predictions_*ns.npz\`：100配列での実際の候補ごとの予測確率とラベル。
- \`raw/fs/\` と \`raw/fluc/\`：外部長時間実験の結果と生予測データ。
- \`manifest.json\`：収録ファイルのSHA-256と出典run ID。

## 元の実験

- [35配列 (Actions run 44887394482)](https://github.com/Nagai121/MolCasta-InternalResearch/actions/runs/44887394482)
- [100配列 (Actions run 44889323318)](https://github.com/Nagai121/MolCasta-InternalResearch/actions/runs/44889323318)
- [長時間外挿 (Actions run 44894286629)](https://github.com/Nagai121/MolCasta-InternalResearch/actions/runs/44894286629)

**解釈上の注意：** イベント定義は3.5Åのドナー・アクセプター間距離による水素結合形成代理ラベルであり、
出発時点での候補スクリーニングを通過した原子対の中での識別性能です。
外部2系とATLASのMD条件は異なり、予測時間幅の効果だけを切り分けた実験ではありません。
"""
    (out / "README.md").write_text(text, encoding="utf-8")


def manifest(out):
    paths = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "manifest.json")
    entries = [{"path": p.relative_to(out).as_posix(),
                "size_bytes": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths]
    write_json(out / "manifest.json", {"model": "T1I2006",
               "history_absolute_ns": [0,1],
               "source_actions_run_ids": RUNS,
               "file_count": len(entries), "files": entries})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    opts = parser.parse_args()
    opts.output.mkdir(parents=True, exist_ok=True)
    (opts.output / "figures").mkdir(parents=True, exist_ok=True)
    copied_data(opts.input, opts.output)
    metrics, r35, r100, long = effect_rows(opts.output)
    for metric in FIELDS:
        chart_macro_and_fraction(metrics, metric, opts.output)
        chart_cross_dataset(metrics, metric, opts.output)
    write_readme(opts.output, metrics, r35, r100, long)
    manifest(opts.output)
    print("PUBLISHED", opts.output, "files", len(list(opts.output.rglob("*"))))
    for row in metrics:
        if (row["dataset"] == "atlas100" and row["horizon_ns"] == 90
            and row["aggregation"] == "protein_macro"):
            print("ATLAS100_90ns", row["metric"], row["delta_history_vs_static"],
                  row["n_improved_proteins"], flush=True)


if __name__ == "__main__":
    main()
