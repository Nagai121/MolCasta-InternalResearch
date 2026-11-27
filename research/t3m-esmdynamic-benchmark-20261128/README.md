# MolCasta T3M-v1 × ESMDynamic v2.0 事前評価

[総合比較レポート](BENCHMARK_REPORT.md) に拡張パネル、リーク除外、推論資源、統計比較を収録。

**更新** Globus経由で重みを取得し、BPTIとFsで両方の実推論と対比較が完了した。[対比較結果](PAIRED_SMOKE.md)を参照。以下は取得前に固定した条件と片側予備試験の記録。

## モデルとブロッカー

- T3M-v1はKineScopeの experiments/T3M_v1_6phen/runs_local_225/molcasta_t3m_v1.pt。5,093,980バイト。SHA-256 は 0a9c50cc3d435ea13dfdc08024cb6de6c65c752756cc681e4676ecf93b114d88。MolCasta-InternalResearch の研究ブランチ research/t3m-series-20261127、コミット 7a9831942f51c418b339a2523e611a15fdd8544d の同梱版と同一。学習225配列、検証28配列。既存のStage 3係数は固定。
- ESMDynamicは公式v2.0タグ b3c7f04f97c754f26e744d726df627e9e1e7ffdd を取得済み。公式の推論経路は run_esmdynamic と ESMFold/ESM-2 の依存重み。公式重みの直接GETとHEAD、および DOI が示すデータバンクの両バージョンの案内に HTTP 403。GitHub公式リリースに添付重みは0件。DataCiteメタデータには独立した配布ファイルURLがなかった。OpenFoldを含む公式環境でのロード確認には至っていない。
- [原著論文](https://doi.org/10.1038/s41467-026-76361-2)、[公式コードとセットアップ](https://github.com/ShuklaGroup/esmdynamic/tree/v2.0)、[重みと教師データ](https://doi.org/10.13012/B2IDB-3773897_V2)、[公式の重み直接URL](https://databank.illinois.edu/datafiles/7odsk/download)。原著の監督データは実験構造クラスタとmdCATH、外部評価にATLASを含む。実ファイルによる分割数と候補の重複監査、基盤モデルの学習重複監査は未完了。

## 固定した試験条件

起点は各軌道の先頭から1 ns。同一起点から1、5、10、30、50、90、100、200、300、400、490 nsのスナップショットを採点する。90 ns超でのT3Mは90 nsの出力を固定使用。起点PDBから標準の短いデュアルプローブ処理を実行した。将来の参照軌道はラベル生成にのみ使用した。

T3Mの残基ペアを採用し、最小重原子距離4.5 ÅとCα距離8 Åの両定義で起点状態が一致するペアに絞った層を、対比較の対象として事前定義した。両ラベル体系を別々に採点する。この設計はT3M候補上の性能を測るため、全残基ペアへの一般化や候補発見の網羅率は別途評価が必要。ESMDynamicは公式推奨の320 K条件を使用する予定で、MDの実温度と一致する保証はない。

ESMDynamicの時点確率には、占有率をそのまま使う定常対照、オン・オフのカテゴリ分布から近似ハザードを得る二状態連続時間マルコフモデル、同じ緩和速度に占有率を併用する変換を用意した。1–10、10–100、100–300 nsの代表時間は幾何平均。300 ns超の代表値は300・600・1200 nsで感度分析する。常に当該状態のカテゴリを出口ハザード0、常に非該当を1/nsと仮定し、クラス確率で各出口ハザードを平均する。これは評価データに合わせない近似であり、ESMDynamicのネイティブ出力と変換後を別の指標として保存する。

論文側の動的接触ラベルは観測窓にCα間距離が7.5 Å未満と8.5 Å超になるフレームがともに存在するペア。T3M側の対照は1–90 nsの6スナップショットで起点の状態から変化する確率の独立和であり、密な軌道における動的接触確率の近似。論文全体の再現には同じ候補マスク、軌道窓、占有率・空間分解能の集計を揃える必要がある。

## 実行結果と保存物

- [BPTI試行](smoke/bpti1) と [Fs試行](smoke/fs1) に起点構造、配列、生のT3M出力、共通指標用のラベル・距離、採点行を収録。
- [片側の指標集計](molcasta_only_metrics.json) に、各軌道・定義・現象・時間のAUPRC、AUROC、Brier、Log Loss、等幅10ビンECE。単一クラスのAUPRC/AUROCは欠測。
- [配列監査](leak_audit.json) はT3Mの225+28配列とグローバルアラインメントを実施。BPTIとFsに完全一致・完全包含はなかった。短い配列を分母にした一致率の最大値はそれぞれ約38%、71%なので、低相同性と断定しない。
- フロント処理込みT3Mの壁時計時間はBPTI 24.27秒、Fs 21.62秒。Windows、RTX 4060 Ti 8 GiB、Python 3.12.14、PyTorch 2.11.0+cu128、OpenMM 8.6.1、MDAnalysis 2.11.0、NumPy 2.3.5、scikit-learn 1.9.1。各工程の分離計時とピークメモリは未計測。
- 外部参照軌道は [BPTI 500 ns](https://zenodo.org/records/4640761) の run1.xtc（SHA-256 E508A0BFF78FD3D207F2E69511AF050D468484244119C4D5CBCCFF2FDAAB0755）と [Fs](https://figshare.com/articles/1030363) の trajectory-1.xtc（SHA-256 FA05CB08E0785D23EDC877E037CAA0DE0F028F1190E173CA9AC826B7419E398B）。元の軌道は配布元から取得できる。

## 再実行

- prepare.py は topology、trajectory、出力フォルダを受け取り、origin.pdb・sequence.fasta・truth.npzを生成する。
- KineScopeの predict_pdb.py を origin.pdb と上記チェックポイントで実行し、各ケースの molcasta.npz を生成する。
- 上流の公式環境で各 sequence.fasta を run_esmdynamic --fasta SEQUENCE_FASTA --save_raw_pt --output_dir ESM_OUTPUT に渡す。
- python score.py smoke metrics.json --esm ESM_OUTPUT で完全一致する出力を要求して比較する。--esm なしではT3M片側のみ集計し、優劣は出力しない。統計比較は配列を再標本化単位とし、同一配列の別軌道を同じブロックにまとめる。5配列未満の指標は信頼区間を出さない。完全版では相同配列や切断体をファミリー単位にまとめた追加解析が必要。
