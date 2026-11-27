# MolCasta T3 前段の独立試作と μs 級の評価

実行時間は 2026-11-27 13:16–13:46 JST（30 分）。T3 の ROD 候補と静的スコアを共通にして、観測済みの最初の 1 ns が将来の候補選抜を改善するかを評価した。起点は 1 ns、予測時間はその起点からの相対値。新規の MD 計算は行わず、T3 本体への採用も行っていない。

## 単時点の成立確率

ATLAS の学習 25、検証 9 の PDB を使い、距離履歴の長さ、特徴量、モデル族を変えた 32 構成を検証 Log Loss で比較した。静的対照と履歴ありの最良構成はともに L2 正則化ロジスティック回帰だった。履歴ありには、100 ps 間隔の起点前 1 ns の距離の平均、分散、近接フレーム割合、変化量などが入る。学習・選択から外した ATLAS 10 PDB の AP は 0.49014 → 0.51399、Log Loss は 0.17326 → 0.16808。外部軌道の結果を見て係数を変えていない。ATLAS では 1、5、10、30、50、90 ns の全評価時点で AP と Log Loss が改善した。30 ns の AP は 0.4937 → 0.5181。

| 外部データ | 起点から | 軌道数 | 候補行 | AP 静的 → 履歴 | Log Loss 静的 → 履歴 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FLuc d4-80 | 990 ns | 2 | 1,984 | 0.38360 → 0.41482 | 0.27019 → 0.25428 |
| FLuc d4-110 | 990 ns | 2 | 1,691 | 0.37557 → 0.38891 | 0.24876 → 0.24282 |
| FLuc d4-150 | 990 ns | 2 | 1,245 | 0.24669 → 0.26932 | 0.26295 → 0.25858 |
| BPTI | 490 ns | 5 | 1,365 | 0.36935 → 0.46471 | 0.16080 → 0.14735 |
| Fs | 490 ns | 28 | 1,463 | 0.41082 → 0.40472 | 0.35222 → 0.36451 |

FLuc は同一タンパク質の切断長違い。990 ns の評価では、時刻が単調増加しないか該当フレームが見つからない軌道を各構成 1 本除いた。候補行や同一軌道の複数起点は独立タンパク質数を増やさない。起点を最大 4 通りに変えたときも FLuc では 900 ns のプール AP が三構成とも上がった。候補枠を軌道ごとに上位 10 件に固定すると、FLuc d4-110 は 11 → 8 件、Fs は 120 → 114 件、BPTI は 24 → 29 件の成立候補が残った。AP と固定予算での選抜成績は [candidate_budget.json](candidate_budget.json) で照合できる。

起点を増やした学習、ROD 候補間の競合特徴、静的特徴への蒸留、分布外の履歴抑制も比較した。外部採点前に固定した 1 ns モデルを今回の主結果とした。履歴の並びを捨てた集約特徴でも改善の大半が残り、方向成分単独の寄与は小さかった。Fs の悪化を防ぐ抑制規則は ATLAS 検証から選べなかった。軌道と起点距離・静的スコアが近い候補間で履歴を入れ替える対照では、FLuc 3 構成と BPTI の実履歴 Log Loss が入れ替え 200 回の 5–95 パーセンタイルより低かった。Fs の実履歴は入れ替えと同程度だった。

## 時点間の関係

各時点の成立確率を p(t) とする。ATLAS 検証で選ばれたモデルは、14.73% の重みで全時点に一つの一様乱数を共有し、残りでは時点ごとに独立な一様乱数を使う。各時点で乱数が p(t) 未満なら成立とする。任意の有限時点集合に一つの同時分布を与え、各 p(t) を維持する。二時点の同時成立確率は (1−w)p(a)p(b)+w min(p(a),p(b))。任意の二値状態列の尤度も厳密に計算できる。

| 外部データ | 5 時点の状態列の Log Loss 独立 → 同時 |
| --- | ---: |
| FLuc d4-80 | 1.13927 → 1.08671 |
| FLuc d4-110 | 1.10785 → 1.07512 |
| FLuc d4-150 | 1.17110 → 1.14521 |
| BPTI | 0.77206 → 0.73691 |
| Fs | 1.96977 → 1.95084 |

独立対照と同時分布モデルの p(t) は同一。観測履歴を与えず静的起点だけを使ったときも、ATLAS の二時点同時 Log Loss は 0.34652 → 0.34172、外部 5 構成でも同じ方向だった。Fs の単時点での悪化と状態列に対する改善はそれぞれ別の比較に由来する。FLuc の状態列評価は 100、300、500、750、900 ns がすべて揃う軌道・起点を使用。BPTI・Fs は起点 1 ns の 100、200、300、400、490 ns が対象。関係性を時間差で指数減衰させた対照も同じ分割で試したが、外部 5 構成すべての同時 Log Loss は重み固定の方が低かった。この混合モデルは任意の有限時点をスコアできるが、時間差を 0 に近づけても遷移確率が必ず 0 になる連続時間の軌道モデルではない。

学習範囲は 1–90 ns で、それ以降の p(t) は 90 ns の値を使う。990 ns の結果はその順位と確率が外部の 990 ns ラベルに対してどこまで有効かの評価。別の探索で、FLuc、BPTI、Fs のうち二群を学習、残る一群を評価とし、時間に応じた候補順位も学習した。各構成の最長時点では、この順位は凍結した 90 ns の順位より AP が 5 構成すべてで低かった。90 ns 超での時間別の選抜と 1 ms 先への指導力は未確認。

## 実行

推論は NumPy と [component_model.json](component_model.json) で動く。別途得た ROD 候補ごとのスコア確率 score と起点距離 d0 を入力し、履歴がある場合は history に 100 ps 間隔の 11 個の距離（Å、末尾は d0）を入れる。状態列尤度を得るには、候補順と指定時点順に揃えた二値の states を入れる。出力は p_formed、隣接時点の p_states（00、01、10、11）、指定時点を入れた horizons、および states を入力した場合の p_sequence。

リポジトリルートからの実行例。

```powershell
python 'T3 architecture test/dynamic_frontend/predict_history_component.py' 'T3 architecture test/dynamic_frontend/autonomous_30m/component_example_input.npz' 'T3 architecture test/dynamic_frontend/autonomous_30m/component_example_output.npz' --times 1 15 30 90 100 990 1000000
```

7,283 候補 × 30 時点のローカル CPU 推論の中央値は 23.0 ms。静的 T3 スコア・距離履歴の生成とファイル入出力は計測範囲外。

- [凍結したモデル選択](frozen_selection.json)
- [複数起点](multi_origin_summary.json)
- [状態列の尤度](sequence_likelihood.json)
- [確率校正と軌道単位の再標本化](uncertainty_and_calibration.json)
- [履歴特徴の比較](history_ablation/external.json)
- [距離履歴の入れ替え対照](matched_history_shuffle.json)
- [タンパク質群を留保した長時間校正](heldout_long_time_calibration.json)
- [時点別の精度と静的入力のみの時点間評価](static_relation_audit.json)
- [関係性と時間差の比較](coherent_relations.json)
- [適用範囲の抑制実験](applicability_guard.json)
- [公開 FLuc 軌道](https://zenodo.org/records/20836784)、[Fs 軌道](https://figshare.com/articles/1030363)、[BPTI 500 ns 軌道](https://zenodo.org/records/4640761)
- [リモートでの先行実験](https://github.com/Nagai121/MolCasta-InternalResearch/actions/runs/44894286629)、[ConfDiff の BPTI データ案内](https://github.com/bytedance/ConfDiff/blob/main/datasets/bpti/README.md)
