# Cluster 001 — loop 2

## 改変

Observed 90ns contact recall 0.7546147488290936; adapt screening loss to rank.

変更設定: {"objective": "rank", "per_class": 1800, "gate_epochs": 12, "model_epochs": 24, "top_contact": 9000, "top_hb": 2400, "top_salt": 512, "fraction": 0.2, "relation_mode": "baseline", "relation_steps": 3, "hidden": 96}

## 観測

ATLAS実軌道からの学習後候補数: 2572992
内部タンパク質検証: {"objective": "rank", "inner_validation_protein": "2b0a_A", "inner_validation_samples": 662707, "inner_validation_positive_rate": 0.003242760431021452, "inner_validation_auc": 0.9834467579619584, "inner_validation_auprc": 0.21474664430749246, "inner_validation_scope": "sampled gate training population, not all physical candidates", "full_training_examples": 2540515, "positive_rate": 0.003872443223372102, "positive_class_weight": 12.0, "gamma": 1.5, "rank_fraction": 0.35, "sample_per_class": 1800, "seed": 20261119}

## 測定

| 現象 | 回収率（イベント数重み） | AUC（選別後） | Brier | Log Loss | ROD勝利/CatBoost |
|---|---:|---:|---:|---:|---:|
| contact | 84.13% | 0.8194 | 0.05948 | 0.21078 | 3/10 |
| hb | 98.64% | 0.9421 | 0.01747 | 0.06485 | 7/10 |
| salt | 98.39% | 0.9591 | 0.00827 | 0.03416 | 3/10 |

## 論考

90ns原子接触回収率: 0.7561759573881899。落としたイベントは後段のRODで復元できません。
contactのイベント回収率の前周比: +0.07ポイント。
hbのイベント回収率の前周比: +0.09ポイント。
saltのイベント回収率の前周比: +0.23ポイント。
候補集合は学習により変わり得ます。AUCの周回差は同一候補の対応比較ではありません。
評価2タンパク質は既に何度も開発に使用しており独立最終テストではありません。
水素結合・塩橋は距離条件による代理現象です。
モデルが選別した候補内のAUCと、物理候補全体のイベント回収率は別指標です。
この実験結果はRODの正式数式・MolCasta仕様を確定しません。

## 次の判断

次周は上記の実測に基づき自動選択します。
