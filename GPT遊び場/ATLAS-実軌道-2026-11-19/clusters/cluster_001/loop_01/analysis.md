# Cluster 001 — loop 1

## 改変

R8-scale reference: weighted BCE, full model retraining.

変更設定: {"objective": "bce", "per_class": 1800, "gate_epochs": 12, "model_epochs": 24, "top_contact": 9000, "top_hb": 2400, "top_salt": 512, "fraction": 0.2, "relation_mode": "baseline", "relation_steps": 3, "hidden": 96}

## 観測

ATLAS実軌道からの学習後候補数: 2572992
内部タンパク質検証: {"objective": "bce", "inner_validation_protein": "2b0a_A", "inner_validation_samples": 662707, "inner_validation_positive_rate": 0.003242760431021452, "inner_validation_auc": 0.984441514610944, "inner_validation_auprc": 0.21456964564162453, "inner_validation_scope": "sampled gate training population, not all physical candidates", "full_training_examples": 2540515, "positive_rate": 0.003872443223372102, "positive_class_weight": 12.0, "gamma": 1.5, "rank_fraction": 0.35, "sample_per_class": 1800, "seed": 20261119}

## 測定

| 現象 | 回収率（イベント数重み） | AUC（選別後） | Brier | Log Loss | ROD勝利/CatBoost |
|---|---:|---:|---:|---:|---:|
| contact | 84.07% | 0.8195 | 0.05944 | 0.21070 | 0/10 |
| hb | 98.55% | 0.9422 | 0.01750 | 0.06482 | 4/10 |
| salt | 98.17% | 0.9574 | 0.00867 | 0.03552 | 5/10 |

## 論考

90ns原子接触回収率: 0.7546147488290936。落としたイベントは後段のRODで復元できません。
本周は比較のためのクラスタ内部基準です。
評価2タンパク質は既に何度も開発に使用しており独立最終テストではありません。
水素結合・塩橋は距離条件による代理現象です。
モデルが選別した候補内のAUCと、物理候補全体のイベント回収率は別指標です。
この実験結果はRODの正式数式・MolCasta仕様を確定しません。

## 次の判断

次周は上記の実測に基づき自動選択します。
