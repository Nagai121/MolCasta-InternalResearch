# 塩橋・残基間接触の自律探索

## 判定

**両現象とも合格ライン未達。** CUDAで各40試行を学習し、保存済みモデルから塩橋30・接触3の確率ブレンドも比較した。検証で精度4指標をすべて改善した構成は両現象で得られた。再現率80%までの確認候補数を3分の1以下にできた構成は0件。学習起点の増加と確率ブレンドまで実施し、追加探索でも目標との差が大きいため今回の探索を終了した。最終テスト4配列のデータは読み込んでいない。

| 現象 | リリース版比較モデル | 旧確認候補数 | 合格上限 | 精度4条件を満たした最少確認数 | 削減倍率 |
| --- | --- | ---: | ---: | ---: | ---: |
| 塩橋 | R8 T3 | 469 | 156 | 441（T1I129） | 1.063倍 |
| 残基間接触 | T1_NN T1_B_symmetric | 7,022 | 2,340 | 6,142（T1I92） | 1.143倍 |

塩橋の確認数だけの最小値は396件（T1I42、1.184倍）。この構成はAUCが0.9418、Log Lossが0.01990で、旧モデルの0.9801、0.01795から悪化したため精度条件未達。接触の確認数最小構成T1I92は精度4条件も満たし、7 Åスクリーンが評価対象の正例2,437件中2,353件（96.55%）を保持した。塩橋T1I129はT1I89と旧モデルの確率を等重みでブレンドし、旧モデルにスコアがない残基ペアにはT1I89の確率を使う。

### 同一候補集合での検証指標

| 現象・モデル | AUC ↑ | AUPRC ↑ | Brier ↓ | Log Loss ↓ |
| --- | ---: | ---: | ---: | ---: |
| 塩橋・R8 T3 | 0.98008 | 0.18278 | 0.004559 | 0.017952 |
| 塩橋・T1I129 | 0.98128 | 0.20757 | 0.004435 | 0.017281 |
| 接触・T1_NN | 0.89536 | 0.38148 | 0.053269 | 0.181219 |
| 接触・T1I92 | 0.91455 | 0.45876 | 0.048288 | 0.163118 |

塩橋は検証70正例中56件、接触は2,437正例中1,950件を80%到達に必要とした。旧モデルが確認対象として出力した残基ペアのうち、塩橋13,540行と接触33,215行で4指標を揃えて測定。確認数は全適格候補の正例を分母にし、スクリーン漏れを含む。スコアの同点が再現率の境界に来る場合は同点候補すべてを数える。

## データ・実装

- 1 nsの正例は、始点で成立しておらず、1 ns後に最小距離が塩橋4.0 Å以下、接触4.5 Å以下になった残基ペア。塩橋はLys・ArgとAsp・Gluの対象側鎖原子。連続残基を除外した。
- MiniTopol Aの全重原子ペアを先に展開し、化学条件で判定して残基ペアに集約。始点の最短原子ペアをfloat32の基本8列で表現し、幾何・競合・パッキングの各8列を推論時に結合した。旧モデルの上限512／9,000は原子ペア数であり、評価時は残基ペアに対して最大スコアを採用した。
- 学習・検証は水素結合実験と同じ配列分割。100フレーム間隔で各レプリカ10起点を使用し、追加探索では学習側だけ25フレーム間隔・38起点に増やした。検証4配列と最終テスト4配列は完全分離。MiniTopol内の36シャード、合計686,493,820バイトを再利用した。
- XGBoostとMLPをCUDAで学習。80回の学習処理の合計は約367秒。選別器は保存後にCPUで読み込んだ。T1I92の学習は10.31秒。別プロセスでGPUを非表示にし、始点777原子の301,476通りの展開および未来フレーム変更に対して入力特徴と旧モデルの予測が一致することを確認した。
- 初回前処理は旧モデルに渡すスナップショット名と起点が欠けて停止した。メタデータを補い、元のMiniTopol軌道を再取得せず再実行した。

## 旧モデルの来歴

R8ゲートとR8 T3はR8リリース、T1_B_symmetricはT1_NNリリースから取得。各資産を同梱SHA-256と照合し、検証配列上でCPU推論した。T1_NNの過去報告に記載されたR8ゲート・T3のハッシュは、取得したR8リリースと異なった。今回の接触比較ではリリースのT1_B_symmetricを取得済みのR8ゲートと組み合わせた。過去報告の候補や数値の再現とは区別する。

[R8リリース](https://github.com/Nagai121/MolCasta-InternalResearch/releases/tag/gpt-playground-rod-loops-20261119-r8-larger-candidate-pool) · [T1_NNリリース](https://github.com/Nagai121/MolCasta-InternalResearch/releases/tag/t1-nn-full-rod-44667657658)

## 再実行

従来のREADMEに記載したPythonとMiniTopolを利用する。旧モデル3ファイルとチェックサムは `runs/legacy` に置く。R8とT1_NNの `SHA256SUMS.txt` はそれぞれ `R8_SHA256SUMS.txt` と `T1_SHA256SUMS.txt` のファイル名で置く。検証に合格した場合のみ `selection.json` が作成され、`final` が固定済みの分割とチェックポイントを検査する。ブレンドでも同じ合格条件を適用する。

```powershell
foreach ($task in @('salt','contact')) {
    python -m tseries.search_events explore --task $task --out runs/events-replay
    python -m tseries.search_events explore --task $task --dense --out runs/events-dense-replay
    python -m tseries.blend_events --task $task --runs runs/events-replay runs/events-dense-replay --out runs/events-blends-replay
}
```

[塩橋の初回](runs/events/salt/validation.json) · [塩橋の追加学習](runs/events_dense/salt/validation.json) · [塩橋のブレンド](runs/events_blends/salt/validation.json) · [接触の初回](runs/events/contact/validation.json) · [接触の追加学習](runs/events_dense/contact/validation.json) · [接触のブレンド](runs/events_blends/contact/validation.json) · [CPU確認](runs/events/cpu_check.json)
