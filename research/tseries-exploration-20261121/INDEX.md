# Tシリーズ探索の保存モデルと実験結果

このディレクトリを作業ディレクトリとして、既存の再実行手順を参照してください。

- [探索基盤と再実行手順](README.md)
- [単一構造の水素結合形成](HB_SINGLE_STRUCTURE_EXPERIMENTS.md)
- [距離分布の対照実験](runs/hb_single_structure/distance_bins/comparison.json)
- [中間状態のモデルと結果](runs/hb_single_structure/two_step/comparison.json)
- [距離帯別の確率混合](runs/hb_single_structure/hybrid_two_step_comparison.json)
- [選択的なCPU採点の実測](runs/hb_single_structure/hybrid_selective_cpu.json)
- [保存済みの選定結果 T1I2006](runs/hb_single_structure/selection.json)
- [成果物のSHA-256一覧](ARTIFACTS.json)

`runs/`には保存済みチェックポイント、モデル設定、比較結果を元の配置で収録しました。比較用の旧pickleも収録しています。読み込みは信頼できるリポジトリの版で行ってください。MiniTopol本体、ATLASの軌道と派生キャッシュ、Python仮想環境は別途用意してください。単一構造の水素結合探索では、採用の合格ラインに達しておらず、最終テスト4配列の結果はありません。

## 追加した単一構造・前処理の成果

- [軌道前処理の比較](HB_TRAJECTORY_MECHANISTIC_EXPERIMENTS.md)
- [前処理探索の実験レポート](HB_PREPROCESSING_AP15_EXPERIMENTS.md)
- [T1I2007の再生設定](runs/hb_single_structure/selections/T1I2007/ap_recipe.json)
- [固定10配列での補正の比較](runs/hb_single_structure/ap15_preprocessing/blends.json)
- [逐次探索の評価台帳](runs/hb_single_structure/ap15_preprocessing/adaptive/progress.json)

ATLASの入力軌道と再生成できるMiniTopolキャッシュは、既存の再現手順と各実験の配列分割を参照してください。

- [ATLAS入力データの取得・検証台帳](ATLAS_INPUTS.md)

## GC・G2I・GAおよびT2I0001

- [T2I初期100モデルの実測](runs/t2i/RESULTS.md)
- [GC01〜GC23の補佐実験](runs/gc/README.md)
- [G2Iの静的前段](runs/g2i/README.md) · [共有前段50モデル](runs/g2i/shared50/README.md)
- [GAの静的生成300条件](runs/ga300/README.md) · [暗黙溶媒・距離版ROD](runs/ga_hybrid300/README.md) · [OpenMMの300条件](runs/ga_native240/README.md)
- [T2I0001の登録台帳](runs/ga_evidence300/T2I0001.json) · [凍結T1I2007との対応比較](runs/ga_evidence300/frozen_comparison.json)
- [T2I0001の短縮探索](runs/t2i0001_speed300/README.md) · [同一積分予算の比較](runs/t2i_budget300/README.md)
- [最新の精度優先探索](runs/t2i_accuracy300/README.md) · [全300条件](runs/t2i_accuracy300/development.json) · [42組のアンサンブル](runs/t2i_accuracy300/ensembles.json)
- [追加成果物のSHA-256](T2I_ARTIFACTS.json)

最新の精度優先探索では、100 ps・2シードの標準暗黙溶媒MDを共有し、終端距離、距離変化、ばらつき、閾値通過頻度を加えた kinetics/linear/logloss が最良候補になった。確認3群でT2I0001よりAUC・AUPRC・Brier・Log Lossが改善した。識別子の追加は行っていない。水素結合形成の1 ns先予測で、確認には過去のGAでも使用した配列を使っている。各実験のREADMEに再現手順を収録した。

## ROD共通候補と短時間MD補正の追加探索

- [RODでの50構成比較](runs/rod-scratch50-10protein/README.md) · [追加300構成と配列単位の比較](runs/rod-scratch240/README.md)
- [短時間MDの予算比較](runs/rod-md-budget/README.md) · [20 ps版M09の追加探索](runs/rod-md-budget-extension/README.md) · [1 nsまでの試行](runs/rod-md-nanosecond/README.md)
- [M09の精度改善探索105件](runs/rod-md-accuracy/README.md) · [3段試作実装](T2I_COMPONENTS.md) · [試作の実測精度](runs/t2i-components/accuracy.json)
- [追加ファイルのSHA-256とサイズ](T2I_FOLLOWUP_ARTIFACTS.json)

比較24配列の3パネル平均で20 ps版M09はAUC 0.94178、AUPRC 0.57302、Brier 0.04348、Log Loss 0.14214。後続105件から同条件での総合改善は得られなかった。3段構成は保守性を目的とした試作で、精度比較は1配列・1起点。M09はこの実験内の識別子。収録したキャッシュは実験で使用した派生データで、再実行にはMiniTopolと元のATLAS入力も必要。
