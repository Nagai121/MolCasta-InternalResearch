# ESMDynamic v2.0 実推論による対比較

Globusで公式重みとmdCATH・RCSBアーカイブを取得した。下記はBPTIとFsの外部軌道に対し、両方の凍結モデルを動かしたスモーク比較。以前のREADME冒頭の取得失敗は解消した。論文と同じv2.0タグを使用した。

## BPTI 接触形成のAUPRC

同じ96残基ペアを使い、起点状態は両接触定義で一致。ESMDynamicは320 Kの占有率とカテゴリ由来の緩和速度を使ったCTMC、最長クラス代表600 ns。時点のラベル定義だけを変えると順位が逆転した。

| 接触定義 | 時間 | T3M-v1 | ESMDynamic |
| --- | ---: | ---: | ---: |
| 最小重原子距離 ≤4.5 Å | 1 ns | 0.432 | 0.116 |
| 最小重原子距離 ≤4.5 Å | 90 ns | 0.704 | 0.092 |
| 最小重原子距離 ≤4.5 Å | 490 ns | 0.093 | 0.019 |
| Cα距離 <8 Å | 1 ns | 0.138 | 0.522 |
| Cα距離 <8 Å | 90 ns | 0.080 | 0.530 |
| Cα距離 <8 Å | 490 ns | 0.133 | 0.756 |

BPTIの接触形成では、11時点すべてで同じ逆転が出た。FsのCα接触形成は評価可能8時点のうちT3Mが2勝、ESMDynamicが6勝。490 nsのAUPRCはT3M 0.666、ESMDynamic 0.532。Fsの候補は少なく、時点を独立な試行として扱えない。

[paired_smoke_metrics.json](paired_smoke_metrics.json) に両モデルのAUPRC、AUROC、Brier、Log Loss、ECE、変換方法の感度、および原著の動的接触ラベルと占有率で計算できた指標を保存した。490 nsのT3Mは90 ns固定。ESMDynamicの時間変換はネイティブの予測対象と異なる近似。

## 重み・実行環境

- ESMDynamic v2.0 タグ b3c7f04f97c754f26e744d726df627e9e1e7ffdd。ダウンロード名 esmdynamic_model_weights_V2.pt、383,731,643バイト、SHA-256 b41a1a22e9afd6641ca2fa39a4c183230605ff6b92de3cbb31e2f6928e007475。公式ローダー用に esmdynamic.pt として保管。
- 依存重み ESMFold 2,771,653,574、ESM-2 5,678,116,398、contact-regression 6,759バイト。合計8,833,508,374バイト。ESMDynamicヘッド単体との区別が必要。T3M-v1は5,093,980バイト。
- Windows、Python 3.12、PyTorch 2.11.0+cu128、RTX 4060 Ti。OpenFoldは 5b3e9b800441a6e0543935e31bcf52937aabd189。付属パッチは未使用CUDA拡張のインポートを任意にする。公式の既定演算と重みを使用。ESMDynamicはバッチ1、チャンク32、low-memory有効、リサイクル数は公式既定。
- [run_esm.py](run_esm.py) はローカルのweights、deps、openfold、upstreamを参照し、公式推論CLIを呼ぶ。モデル本体の出力は [esm_smoke](esm_smoke)、ラベルと採点行は [smoke](smoke)。
- 公式分割リスト上の件数はmdCATHのtrain 4,858・val 270、RCSBのtrain 78,326・val 4,352。mdCATHはドメインID、RCSBは構造クラスタIDで、T3Mの配列数と単位が異なる。両モデルで教師なしと確認した性能比較や統計的な優位性は、この2配列からは確定できない。

[原著](https://doi.org/10.1038/s41467-026-76361-2) · [公式実装](https://github.com/ShuklaGroup/esmdynamic/tree/v2.0) · [配布データ](https://doi.org/10.13012/B2IDB-3773897_V2)
