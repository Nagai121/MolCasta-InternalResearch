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
