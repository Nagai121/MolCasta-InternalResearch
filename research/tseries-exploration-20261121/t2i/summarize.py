"""Produce a human-readable index from measured T2I results."""
import json
from pathlib import Path
from statistics import median

from .explore import DEST, FAMILIES, OBJECTIVES, STRUCTURES

FAMILY = (
    "局所幾何の対照", "競合関係", "高次の相互作用", "明示水素の配向と周辺",
    "方向場と占有空間", "ペア間の遮蔽", "端点で再正規化した競合",
    "距離帯の基底関数", "距離・配向で重みづけした閉鎖傾向", "全表現の結合",
)
ARCHITECTURE = (
    "残差MLP", "ゲート付き確率エキスパート", "並列線形・非線形加算",
    "特徴依存の隠れ層ゲート", "低ランク二次交互作用",
)
OBJECTIVE = (
    "事象の二値尤度のみ", "平均距離の起点差を補助学習",
    "平均距離の静的回帰残差を補助学習", "滞在率とその残差を補助学習",
    "平均差、平均残差、滞在率残差の同時学習", "候補のペア順位を追加",
    "履歴のばらつき・下側分位・前後差を補助学習",
    "複数の履歴統計と一度でも成立したかを同時学習",
    "平均・滞在率残差の同時学習と順位損失", "Brier項を追加",
)


def values(name, score):
    return (f"| {name} | {score['auc']:.6f} | {score['auprc']:.6f} | "
            f"{score['brier']:.6f} | {score['logloss']:.6f} | {score['r80']:,} |")


def main():
    rows = json.loads((DEST / "results.json").read_text())
    if len(rows) != 100 or len({(r["family"], r["objective"]) for r in rows}) != 100:
        raise RuntimeError("Expected 100 distinct completed trials")
    best = max(rows, key=lambda r: (r["validation"]["auprc"], -r["validation"]["logloss"]))
    table = ["| モデル | AUC | AUPRC | Brier | Log Loss | R80 |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    lines = ["# T2I 100試行の実測結果", "", "## 同一候補上の比較"]
    for split in ("validation", "test"):
        audit = json.loads((DEST / f"audit_{split}.json").read_text())
        lines += ["", f"### {split}", "", *table]
        lines += [values(name, v) for name, v in audit["archived"].items()]
        final = audit["finalists"][best["name"]]
        lines.append(values(best["name"], final["pooled"]))
        rod = audit["rod"]
        lines += ["", f"ROD展開 {rod['expanded']:,} ペア。化学条件と起点条件を満たす正例 "
                  f"{rod['eligible_positives']:,} 件のうち 6 Å以内で "
                  f"{rod['retained_positives_at_6']:,} 件を保持 "
                  f"（{rod['positive_recall_at_6']:.2%}）。評価候補 "
                  f"{rod['retained_at_6']:,} 件。",
                  f"タンパク質単位の対応付きAUPRC差の95%再標本化区間 "
                  f"{final['paired_delta_ap_protein_bootstrap_95_percent']}。"]
    lines += ["", "検証の区間は100試行からの選定を補正していない。テストは4配列で、"
              "区間は参考値。T1はアーカイブ済み重みを再推論しており学習条件は異なる。",
              "", "## 探索の推移", ""]
    for n in range(10, 101, 10):
        top = max(rows[:n], key=lambda r: r["validation"]["auprc"])
        lines.append(f"- {n}試行目までの最良 {top['name']}、AUPRC {top['validation']['auprc']:.6f}。")
    lines += ["", "## 目的別の結果", "", "| 目的 | 最良モデル | AUPRC最高 | AUPRC中央値 |",
              "| --- | --- | ---: | ---: |"]
    for name, meaning in zip(OBJECTIVES, OBJECTIVE):
        group = [r for r in rows if r["objective"] == name]
        top = max(group, key=lambda r: r["validation"]["auprc"])
        lines.append(f"| {name} {meaning} | {top['name']} | {top['validation']['auprc']:.6f} | "
                     f"{median(r['validation']['auprc'] for r in group):.6f} |")
    lines += ["", "## 全試行", "",
              "| モデル | 仮説・変更内容 | AUC | AUPRC | Brier | Log Loss | R80 | CUDA学習秒 | CPU推論秒 | GPU MiB | CPU累積ピーク MiB |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        v = r["validation"]
        meaning = "、".join((FAMILY[FAMILIES.index(r["family"])],
                            ARCHITECTURE[STRUCTURES.index(r["architecture"])],
                            OBJECTIVE[OBJECTIVES.index(r["objective"])]))
        rss = r["process_peak_rss_bytes"]
        rss = f"{rss/2**20:.1f}" if rss is not None else "未測定"
        lines.append(f"| [{r['name']}]({r['checkpoint']}) | {meaning} | {v['auc']:.6f} | "
                     f"{v['auprc']:.6f} | {v['brier']:.6f} | {v['logloss']:.6f} | {v['r80']:,} | "
                     f"{r['fit_seconds']:.3f} | {r['cpu_seconds']:.3f} | {r['cuda_peak_bytes']/2**20:.1f} | {rss} |")
    lines += ["", "各試行の条件とハッシュは results.json、共通条件は run.json。"
              "最良モデルは検証AUPRCで定義した。全指標の優劣は比較表から判断する。"]
    (DEST / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
