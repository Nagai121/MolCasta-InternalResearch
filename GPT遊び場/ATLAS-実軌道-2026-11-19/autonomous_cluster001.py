"""Three sequential ROD exploration loops, adaptive to actual measured results.
Modification -> observation -> measurement -> analysis; not a final ROD spec.
"""
from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import mean

TASKS = ("contact", "hb", "salt")
TIMES = (0.1, 1.0, 10.0, 50.0, 90.0)


def measures(path):
    result = json.loads((path / "ROD_full_experiment_report.json").read_text())
    assert set(result["test_results"]) == {"1mix_A", "2qt4_A"}
    assert result["training_postscreen_options"] > 0
    assert all(c["reload_verified"] for c in result["checkpoints"].values())
    all_rows = []
    for protein, cells in result["test_results"].items():
        assert len(cells) == 15
        for name, item in cells.items():
            ph, horizon = name.split("_")
            assert ph in TASKS and float(horizon[:-2]) in TIMES
            assert 0 <= item["retained_events"] <= item["full_events"]
            all_rows.append({
                "protein": protein, "phenomenon": ph,
                "horizon_ns": float(horizon[:-2]),
                "total_events": item["full_events"],
                "retained_events": item["retained_events"],
                "screen_recall": item["screen_recall"],
                "retained_options": item["retained_options"],
                "ROD": item["ROD_T3"], "CatBoost": item["CatBoost"],
                "independent_NN": item["NN_T0"]
            })
    summaries = {}
    for ph in TASKS:
        part = [x for x in all_rows if x["phenomenon"] == ph]
        n = sum(x["total_events"] for x in part)
        kept = sum(x["retained_events"] for x in part)
        summaries[ph] = {
            "event_count": n,
            "retained_events": kept,
            "weighted_recall": kept / n if n else None,
            "mean_selected_auc": mean(
                x["ROD"]["auc"] for x in part if x["ROD"]["auc"] is not None),
            "mean_selected_brier": mean(x["ROD"]["brier"] for x in part),
            "mean_selected_logloss": mean(x["ROD"]["logloss"] for x in part),
            "rod_beats_catboost": sum(
                x["ROD"]["auc"] > x["CatBoost"]["auc"] for x in part
                if x["ROD"]["auc"] is not None
                and x["CatBoost"]["auc"] is not None)
        }
    contact90 = [x for x in all_rows
                 if x["phenomenon"] == "contact" and x["horizon_ns"] == 90]
    n90 = sum(x["total_events"] for x in contact90)
    return {
        "trial": result["trial"],
        "training_options": result["training_postscreen_options"],
        "training_graphs": result["training_graphs"],
        "inner_validation": result["gate_train"],
        "run_seconds": result["seconds"],
        "task_metrics": summaries,
        "contact_90ns_recall": (
            sum(x["retained_events"] for x in contact90) / n90 if n90 else None),
        "conditions": all_rows
    }


def choose(loop, completed):
    cfg = {
        "objective": "bce", "per_class": 1800, "gate_epochs": 12,
        "model_epochs": 24, "top_contact": 9000,
        "top_hb": 2400, "top_salt": 512, "fraction": 0.20,
        "relation_mode": "baseline", "relation_steps": 3, "hidden": 96
    }
    if loop == 1:
        return cfg, "R8-scale reference: weighted BCE, full model retraining."
    if loop == 2:
        recall = completed[0]["measured"]["contact_90ns_recall"]
        cfg["objective"] = "rank" if recall is not None and recall < 0.90 else "focal"
        return cfg, ("Observed 90ns contact recall " + str(recall) +
                     "; adapt screening loss to " + cfg["objective"] + ".")
    if loop == 3:
        first, second = (x["measured"]["task_metrics"]["contact"]
                         for x in completed)
        delta = second["weighted_recall"] - first["weighted_recall"]
        brier = second["mean_selected_brier"] - first["mean_selected_brier"]
        if delta >= 0.01 and brier <= 0.005:
            cfg["objective"] = completed[1]["config"]["objective"]
            cfg["top_contact"] = 12000
            cfg["per_class"] = 2400
            cfg["gate_epochs"] = 16
            cfg["model_epochs"] = 28
            reason = "L2 gained contact recall without major Brier cost; expand candidate capacity and training."
        else:
            cfg["objective"] = (
                "focal" if completed[1]["config"]["objective"] == "rank" else "rank")
            reason = "L2 did not earn expansion; test alternative learned ranking objective at matched capacity."
        return cfg, reason
    raise AssertionError("One cluster must contain exactly three loops.")


def analyze(index, config, observation, previous, reason):
    lines = ["# Cluster 001 — loop " + str(index),
             "", "## 改変",
             "", reason,
             "", "変更設定: " + json.dumps(config, ensure_ascii=False),
             "", "## 観測",
             "", "ATLAS実軌道からの学習後候補数: " +
             str(observation["training_options"]),
             "内部タンパク質検証: " +
             json.dumps(observation["inner_validation"], ensure_ascii=False),
             "", "## 測定",
             "",
             "| 現象 | 回収率（イベント数重み） | AUC（選別後） | Brier | Log Loss | ROD勝利/CatBoost |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, m in observation["task_metrics"].items():
        lines.append("| " + name + " | " +
                     format(m["weighted_recall"], ".2%") + " | " +
                     format(m["mean_selected_auc"], ".4f") + " | " +
                     format(m["mean_selected_brier"], ".5f") + " | " +
                     format(m["mean_selected_logloss"], ".5f") + " | " +
                     str(m["rod_beats_catboost"]) + "/10 |")
    lines.extend(["", "## 論考", "",
                  "90ns原子接触回収率: " + str(observation["contact_90ns_recall"]) +
                  "。落としたイベントは後段のRODで復元できません。"])
    if previous is not None:
        for ph in TASKS:
            now = observation["task_metrics"][ph]
            old = previous["measured"]["task_metrics"][ph]
            change = 100 * (now["weighted_recall"] - old["weighted_recall"])
            lines.append(ph + "のイベント回収率の前周比: " +
                         format(change, "+.2f") + "ポイント。")
        lines.append("候補集合は学習により変わり得ます。AUCの周回差は同一候補の対応比較ではありません。")
    else:
        lines.append("本周は比較のためのクラスタ内部基準です。")
    lines += [
        "評価2タンパク質は既に何度も開発に使用しており独立最終テストではありません。",
        "水素結合・塩橋は距離条件による代理現象です。",
        "モデルが選別した候補内のAUCと、物理候補全体のイベント回収率は別指標です。",
        "この実験結果はRODの正式数式・MolCasta仕様を確定しません。",
        "", "## 次の判断", "", "次周は上記の実測に基づき自動選択します。" if index < 3 else
        "3ループ完了。結果は一括して作業ブランチに保存します。", ""]
    return "\n".join(lines)


def run_loop(index, config, output):
    program = Path(__file__).with_name("explore_gate_objectives.py")
    args = [
        sys.executable, "-u", str(program),
        "--gate-objective", config["objective"],
        "--gate-sample-per-class", str(config["per_class"]),
        "--inner-validation-protein", "2b0a_A",
        "--trial", "cluster001-l" + str(index) + "-" + config["objective"],
        "--context", "--hidden", str(config["hidden"]),
        "--relation-mode", config["relation_mode"],
        "--relation-steps", str(config["relation_steps"]),
        "--model-epochs", str(config["model_epochs"]),
        "--gate-epochs", str(config["gate_epochs"]),
        "--gate-pos-weight", "12",
        "--hybrid-fraction", str(config["fraction"]),
        "--top-contact", str(config["top_contact"]),
        "--top-hb", str(config["top_hb"]),
        "--top-salt", str(config["top_salt"]),
        "--out", str(output)
    ]
    (output / "command.json").write_text(json.dumps(args, ensure_ascii=False, indent=2))
    with (output / "execution.log").open("w") as log:
        p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1)
        for line in p.stdout:
            log.write(line)
            log.flush()
            if line.startswith(("RESULT", "FULL_DONE", "GATE_EPOCH",
                                "EXPLORE_GATE_EPOCH", "OPTION_EPOCH", "OPTIONS")):
                print("LOOP", index, line.rstrip(), flush=True)
        if p.wait() != 0:
            raise RuntimeError("Loop " + str(index) + " failed; inspect execution.log")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    folder = p.parse_args().out.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    record = []
    for index in (1, 2, 3):
        cfg, reason = choose(index, record)
        destination = folder / ("loop_" + str(index).zfill(2))
        destination.mkdir(exist_ok=True)
        print("START LOOP", index, reason, flush=True)
        (destination / "intervention.json").write_text(
            json.dumps({"configuration": cfg, "reason": reason},
                       ensure_ascii=False, indent=2))
        run_loop(index, cfg, destination)
        observed = measures(destination)
        report = analyze(index, cfg, observed, record[-1] if record else None, reason)
        (destination / "analysis.md").write_text(report)
        (destination / "measured.json").write_text(
            json.dumps(observed, ensure_ascii=False, indent=2))
        record.append({"loop": index, "config": cfg, "reason": reason, "measured": observed})
        (folder / "status.json").write_text(
            json.dumps({"cluster": 1, "completed": index, "total": 3,
                        "status": "running" if index < 3 else "complete"},
                       ensure_ascii=False, indent=2))
        print("FINISHED LOOP", index, observed["task_metrics"]["contact"], flush=True)
    rows = ["# Cluster 001: 自律3ループ実測完了", "",
            "改変→観測→測定→論考を3回継続して実行した結果です。", "",
            "| ループ | 選別学習 | 接触候補上限 | 接触形成イベント回収率 | 接触AUC（選別後） |",
            "|---|---|---:|---:|---:|"]
    for x in record:
        m = x["measured"]["task_metrics"]["contact"]
        rows.append("| " + str(x["loop"]) + " | " + x["config"]["objective"] +
                    " | " + str(x["config"]["top_contact"]) + " | " +
                    format(m["weighted_recall"], ".2%") + " | " +
                    format(m["mean_selected_auc"], ".4f") + " |")
    rows.extend(["", "各ループの詳細はloop_01〜loop_03/analysis.mdとmeasured.jsonを参照。",
                 "AUCは選別後候補に条件付けられ、回収率は全物理候補の形成イベントに対する値です。",
                 "既存の評価タンパク質を反復使用しているため最終独立検証ではありません。",
                 "正式なROD構造を確定するものではありません。"])
    (folder / "cluster_report.md").write_text("\n".join(rows) + "\n")
    print("CLUSTER_COMPLETE 3/3", flush=True)


if __name__ == "__main__":
    main()
