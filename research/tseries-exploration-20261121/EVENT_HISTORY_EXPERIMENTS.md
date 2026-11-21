# 軌道履歴を使った塩橋・残基間接触形成の追加探索

## 結果

**検証での最良値は塩橋2.52倍、残基間接触1.76倍。** 両方で精度4指標が改善したが、確認候補数を旧モデルの3分の1以下にする条件には届かなかった。検証の合格に達したモデルがなかったため、最終テストは開封していない。

| 現象・モデル | 80%再現率までの確認候補数 | 3倍の合格上限 | AUC ↑ | AUPRC ↑ | Brier ↓ | Log Loss ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 塩橋・R8 T3 | 469 | 156 | 0.98008 | 0.18278 | 0.004559 | 0.017952 |
| 塩橋・T1I311 | **186** | 156 | **0.99215** | **0.45207** | **0.003621** | **0.012905** |
| 接触・T1_NN | 7,022 | 2,340 | 0.89536 | 0.38148 | 0.053269 | 0.181219 |
| 接触・T1I325 | **3,988** | 2,340 | **0.95728** | **0.65061** | **0.037680** | **0.125066** |

T1I311とT1I325は学習8配列、短期履歴、過去の成立頻度と遷移、連続距離の補助教師を用いたCUDA XGBoost。学習行は塩橋186,181行、接触5,709,538行。学習処理はそれぞれ0.99秒、15.05秒。112回の学習処理の実測合計は約984秒で、特徴量準備や評価時間を含まない。

| 方式 | 塩橋の追加学習回数 | 接触の追加学習回数 |
| --- | ---: | ---: |
| 直近4.9 nsの履歴 | 12 | 12 |
| 過去の形成・遷移頻度 | 10 | 10 |
| 学習配列を4件追加 | 6 | 6 |
| 連続距離の補助教師 | 6 | 6 |
| 再現率付近を意識した順位損失 | 4 | 4 |
| 補助教師の幅・混合率・木の深さ・更新回数を調整 | 27 | 9 |

さらに確率ブレンド81通り、別モデルで候補絞り込みと順位付けをする144通り、距離と過去頻度の対照36通りを検証した。塩橋の二段方式は、検証の70正例のうち66件を含む600候補まで絞り込んでも、確認186件を維持した。接触では二段方式の最良確認数は3,994件だった。順位損失と補助教師の細かい調整でも、表の2モデルの確認数は更新されなかった。

検証4配列を単位に再標本化した参考95%区間は塩橋1.62–2.98倍、接触1.51–2.12倍。モデル選択に使った検証配列からの区間であり、未見配列での性能の推定には使わない。[検証配列の再標本化](runs/events_soft/validation_protein_bootstrap.json)

[塩橋の全補助教師試行](runs/events_soft/salt/validation.json) · [接触の全補助教師試行](runs/events_soft/contact/validation.json) · [塩橋の追加調整](runs/events_refined/salt/validation.json) · [接触の追加調整](runs/events_refined/contact/validation.json) · [塩橋の二段方式](runs/events_two_stage/salt/validation.json) · [接触の二段方式](runs/events_two_stage/contact/validation.json)

## 評価条件

1 ns先の形成を、同じ検証4配列・同じ起点・同じ残基ペアで比較した。合格には、全適格正例の80%を拾う確認候補数が旧モデルの3分の1以下で、旧モデルと共通の候補上でAUPRCが改善し、AUC・Brier・Log Lossも悪化しないことを求めた。旧比較モデルと候補条件は [単一構造の実験記録](EVENTS_EXPERIMENTS.md) と同じ。今回のモデルには過去の軌道が必要になるため、単一構造を入力とした場合の改善量とは区別する。

元の学習4配列に、後半の試行で `1ifg_A`、`2b0a_A`、`2qev_A`、`2w0g_A` を追加した。いずれも過去研究の学習元で、検証・テスト配列と重複しない。この4配列と検証・テスト・履歴比較配列間のグローバルアラインメントでは、短い方の配列長を分母にした一致率は最大26.9%。追加学習配列は50フレーム刻み、元の学習4配列は25フレーム刻み。検証は従来どおり100フレーム刻み。

## 試した方法

- 直近4.9 nsの13時点で、残基間の最小距離、接近傾向、変動、近傍の出現率を特徴にした。現時点から15 Å超の行には既定の履歴値を入れ、候補として残した。
- 同じレプリカで予測起点より前だけを0.5 ns間隔で集計し、成立頻度、近い始点距離での1 ns遷移頻度、その観測回数を加えた。履歴特徴の考え方は、MD軌道で接触頻度や時差のある構造特徴を扱う先行研究を参考にした。[MDContactCom](https://pmc.ncbi.nlm.nih.gov/articles/PMC8696114/) · [VAMPnets](https://doi.org/10.1038/s41467-017-02388-1)
- 学習専用の補助教師には、1 ns先の連続距離から作った滑らかなラベルを混ぜた。評価は従来の二値ラベルを使用。補助距離の閾値を適用した二値と既存正例ラベルは全行で一致を検査した。
- 再現率80%付近の順位を意識し、低スコア正例と高スコア負例の差にペナルティを加えるCUDA MLPも試した。固定再現率での精度を直接目標にする先行研究から着想を得た独自の近似損失。[Kumar・Narasimhan・Cotter, ICML 2021](https://proceedings.mlr.press/v139/kumar21b.html)
- 保存した選別器からスコア混合を作り、学習済みモデルをスクリーナーと順位付けに別々に使う2段方式も比較した。各方式を選ぶために使ったのは検証配列だけ。
- GPUを隠した別プロセスで、CPUによる過去フレーム時刻の照合と近接原子ペア計算を確認した。1qw2_Aの49フレーム目で総数301,476組の全展開から得た7 Å以内の19,910組が、空間探索の結果と完全一致した。[CPU確認ログ](runs/events_history/cpu_history_check.json)

## 再実行

従来のPython・MiniTopol環境と `runs/legacy` を利用する。読み込み時の特徴キャッシュはMiniTopolの変換済み軌道配下に作成される。追加4配列が未取得なら、先に `tseries.data.acquire` で取得・変換する。

```powershell
foreach ($task in @('salt','contact')) {
    python -m tseries.search_events explore --task $task --history --out runs/history-replay
    python -m tseries.search_events explore --task $task --kinetics --out runs/kinetics-replay
    python -m tseries.search_events explore --task $task --extended-training --out runs/extended-replay
    python -m tseries.search_events explore --task $task --soft-targets --out runs/soft-replay
    python -m tseries.search_events explore --task $task --tail-ranking --out runs/tail-replay
    python -m tseries.search_events explore --task $task --refine-soft --out runs/refined-replay
}
```
