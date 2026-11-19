# 全原子ROD：改善4周＋基準実験の比較（2026-11-19）

ATLAS実軌道、学習4タンパク質、未知評価2タンパク質、各3レプリカで測定。水素結合・塩橋・原子接触の形成予測、予測時間0.1／1／10／50／90ns。詳細は[実測JSON](./ROD_improvement_loops_20261119.json)。

## 各周回で変更したもの

- **R0**：ベースライン：ゲート通常BCE、候補数HB1200／塩橋512／接触3500、48幅10エポック。 [実行ログ・モデル・生のJSON](https://github.com/Nagai121/MolCasta-InternalResearch/releases/tag/gpt-playground-rod-full-20261119-v1)
- **R1**：ゲート正例重み12、ゲート8エポック、候補数は基準と同じ、48幅12エポック。 [実行ログ・モデル・生のJSON](https://github.com/Nagai121/MolCasta-InternalResearch/releases/tag/gpt-playground-rod-loops-20261119-r1-weighted-gate)
- **R2**：R1ゲート＋距離順位30%確保、候補数HB1800／塩橋512／接触6000、48幅12エポック。 [実行ログ・モデル・生のJSON](https://github.com/Nagai121/MolCasta-InternalResearch/releases/tag/gpt-playground-rod-loops-20261119-r2-hybrid-expanded)
- **R3**：R2条件＋原子が属する残基周辺の8Å／12Å密度等8特徴を追加、48幅12エポック。 [実行ログ・モデル・生のJSON](https://github.com/Nagai121/MolCasta-InternalResearch/releases/tag/gpt-playground-rod-loops-20261119-r3-physical-context)
- **R4**：R3と同じ選別条件・特徴、幅96・18エポック。 [実行ログ・モデル・生のJSON](https://github.com/Nagai121/MolCasta-InternalResearch/releases/tag/gpt-playground-rod-loops-20261119-r4-context-wider-model)

## 結果の集計

ROD型NNと独立NN・CatBoostの優劣は同じ周回の候補集合・同じ教師ラベルで比較したAUC。回収率は物理適合の未形成候補から実際に形成した事象のうち、NN選別で保持した割合。平均AUCは**2タンパク質×5時間の10条件の単純平均**。

| 試験 | ROD>独立NN | ROD>CatBoost | 接触平均回収率 | 接触90ns 1mix | 接触90ns 2qt4 | 接触平均ROD AUC | HB平均ROD AUC | 塩橋平均ROD AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R0 | 21/30 | 7/30 | 69.4% | 45.2% | 78.5% | 0.7386 | 0.9009 | 0.9637 |
| R1 | 25/30 | 9/30 | 72.3% | 47.3% | 82.0% | 0.7297 | 0.9000 | 0.9666 |
| R2 | 29/30 | 15/30 | 81.6% | 60.5% | 88.4% | 0.7887 | 0.9274 | 0.9678 |
| R3 | 24/30 | 8/30 | 82.3% | 61.0% | 89.2% | 0.7824 | 0.9282 | 0.9659 |
| R4 | 26/30 | 17/30 | 82.3% | 61.0% | 89.2% | 0.7843 | 0.9325 | 0.9681 |

## 読み取り

- **候補の回収率を改善したのはR2からの候補拡大＋距離を考慮する混合選別**。特に接触90nsの1mixでは基準45.2%→R2 60.5%、2qt4では78.5%→88.4%。
- **R2**は関係更新NNが独立NNを上回る件数が最多（29/30）、接触の平均条件付きAUCも高い。
- **R3**の原子周辺の局所密度特徴は候補回収率の小幅改善につながった一方、同条件の関係NN精度を大きく上げなかった。
- **R4**ではR3と候補集合・ゲートを揃えてモデルの幅とエポックを増やし、RODがCatBoostを上回る件数は17/30に増加。平均水素結合AUC・塩橋AUCもR3を上回った。
- **R2とR4のどちらか一つを正式仕様に決めていない**。回収率、現象別AUC、モデル容量・速度が異なり、ユーザーが確定したROD仕様は変更していない。

## 評価条件と留意点

各周回の候補選別と教師データの母集団は一部異なるため、**周回間のAUCの増減は完全な同一サンプルでの性能改善を意味しない**。R3→R4の比較は、モデル側の学習構成を除き同じ候補集合に基づく。

予測対象は距離閾値による代理ラベル、入力は初期単一フレームのタンパク質重原子で、水素原子・溶媒を含む全分子系ではない。以前から評価に使っている2つのテストタンパク質を再使用しており、独立した追加テストや複数seedによる頑健性の検証は未実施。

## 実験実装

- [最初の全原子ROD試作](./rod_full_options.py)
- [R1／R2の変更](./rod_full_options_loop.py)
- [R3／R4の変更](./rod_full_options_context.py)
- [R1・R2のGitHub Actions](https://github.com/Nagai121/MolCasta-InternalResearch/actions/runs/44504213823)
- [R3・R4のGitHub Actions](https://github.com/Nagai121/MolCasta-InternalResearch/actions/runs/44504622996)
