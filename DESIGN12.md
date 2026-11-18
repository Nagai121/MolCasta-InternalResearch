# 探索範囲を完全に変える実験組：候補と事前固定した判定基準

担当範囲：現キャンペーン（単一構造＋base14/rich104特徴量＋HistGBM、試行190件超で
最良 AUC 0.9293＝試行38から不動）の外側。入力表現とモデルの仕組みの両方が
現行と重ならない試行だけを扱う。

## 共通の決まり（全試行で固定）
- 課題：水素結合の形成、予測時刻は1ナノ秒後（lag 10）。候補の定義は
キャンペーンと同一（winキャッシュの (~state) & valid[:, lag10]）。
- 学習はテスト以外の13タンパク質、まず 1mix_A で測り、当たりは 2qt4_A で
確認する（2qt4_A を除いて再学習）。
- 推論時の入力は単一構造のみ。学習時にだけ軌道由来の量を教師として使う
ことは可（DESIGN8 の決まりどおり）。
- 評価は rod_eval.py の AUC・Brier・Log Loss（ECE は参考として併記）。
- 基準値（試行38、1mix_A）：AUC 0.9293 / Brier 0.0441 / Log Loss 0.1454。
- ふるい分け：1mix_A で AUC 0.9343 以上（最良＋0.005）なら当たりとして
2qt4_A で自動確認する。達成は両方で 0.950 以上。
- 確率の質の信号：Log Loss が 0.1354 以下（最良－0.01）なら、AUC が横ばい
でもその方向は続ける価値ありとして扱う（Log Loss の目標 0.07 は入力だけの
問題ではない可能性があるため）。

## 既存の結果との切り分け（重複を避けるための確認）
- ESM2-650M は PCA 32次元に潰して GBM に足す形では信号なしが確定している
（埋め込みのみ AUC 0.5531、ベスト設定＋埋め込みは基準未達）。ただし
埋め込みを主表現にしてニューラルモデルで読む形は未検証。
- 旧 GNN は主鎖のみの候補・約2.4万パラメータ・等変性なしで AUC 0.883〜0.888。
一般の水素結合候補に対する構造グラフモデルとは別物として扱う。
- LPD の場そのもの（field alone AUC 0.9282／0.9455）は、予測時点の直前の
実際の軌道50フレームから測った広がりと速度を入れた値で、推論条件
（単一構造のみ）には合わない。場を単一構造から学習する形は未検証。
- GBM の確率への反復補正（recycling／ROD diffusion）は形成側でも
AUC が下がる結果だった（0.9212→0.9197）。学習された形の候補間の
同時スコアリングとは分けて扱う。

## 候補一覧

### X1. 学習した確率場による解析的な確率モデル
- 表現：ペアごとのガウス場。未来のドナー・アクセプター間距離の分布を
正規分布で置き、p = 非心カイ二乗分布の累積分布（閾値3.5Å）で解析的に出す。
確率は自由な形では出さず、場の重なりという形に縛る。
- 学習する量：場の広がり（ドナー側とアクセプター側の共分散のトレース和）を
単一構造の特徴量（base+rich）から回帰で予測する。回帰の教師は、予測時点の
直前の実際の軌道50フレームから測った広がり（学習時にのみ使用）。
拡散の大きさ D と広がりの全体の倍率は、学習側だけで Log Loss が最小に
なるように決める。ドリフトは LPD の選択結果に合わせて 0 に固定する。
- 対照：(a) 広がりを定数にした形（距離だけの場）、(b) 本命の学習した広がり、
(c) 診断用に、測った広がりをそのまま入れた形（推論条件には合わない。
「広がりが構造から予測できない」のか「場の形自体が合わない」のかを
切り分けるためだけに使う）。
- 成功条件：(b) が 1mix_A で AUC 0.9343 以上 → 2qt4_A で確認。
- 失敗条件：(b) が AUC 0.9200 未満かつ Log Loss 0.1454 以上 →
この形（等方ガウス、ドリフトなし）は閉じる。
- 中間の場合の読み分け：(c) と (b) の差が大きければ詰まりは広がりの
予測可能性、(c) 自体が低ければ詰まりは場の形そのもの。広がり回帰の
決定係数も診断として記録する。

### X2. 配列埋め込みを主表現にするニューラルモデル
- 表現：ESM2-650M の残基埋め込み（1280次元、全14タンパク質分が計算済み）を
主入力にする。ペア表現は埋め込みの学習した射影と要素ごとの積で作り、
幾何の情報はドナー・アクセプター間距離だけを足す。base/rich 特徴量は使わない。
- モデル：PyTorch の多層パーセプトロン。損失は二値交差エントロピー
（Log Loss そのもの）。早期終了の判定は学習側のタンパク質を丸ごと
2つ除いた検証で行う（レプリカ単位の検証は使わない）。
- 成功条件：AUC 0.9343 以上 → 2qt4_A で確認。
- 続ける価値の条件：埋め込み主体で AUC 0.9000 以上なら、GBM では読めなかった
信号があるとして、幾何との融合の形を次に試す。
- 失敗条件：AUC 0.9000 未満、かつ融合の形でも 0.9293 未満 →
ESM2-650M を主表現にする方向は閉じる（ESMDance と 3B は別の候補として残す）。

### X3. フレーム内の候補集合をまとめて採点するモデル
- 表現：1フレーム分の候補の集合そのもの。ドナー残基・アクセプター残基を
共有する候補同士、空間的に近い候補同士の間で情報をやり取りしてから採点する。
rich の競合ブロックは個数と最近傍距離の要約だけなので、学習した形の
競合の扱いは別の仕組みになる。
- モデル：PyTorch の集合モデル（共有残基ごとの集約＋注意機構）、損失は
二値交差エントロピー、検証はタンパク質単位。
- 成功条件：AUC 0.9343 以上 → 確認。失敗条件：AUC 0.9293 未満かつ
Log Loss の改善が 0.005 未満 → この形の同時採点は閉じる。

### X4. 一般の水素結合候補に対する等変な構造グラフモデル
- 表現：単一構造の原子・残基グラフそのもの（座標入力）。候補はキャンペーンと
同一の一般の水素結合候補。
- モデル：SE(3) 不変・等変なメッセージパッシング。旧 GNN との違いは
候補の定義、等変性、規模、タンパク質単位の検証の4点。
- 成功条件：AUC 0.9343 以上 → 確認。失敗条件：タンパク質単位の検証を
正しく行っても AUC 0.9293 未満 → このデータ規模での座標グラフ学習は
旧 GNN の結果と合わせて閉じる。

### X5. 全ての予測時刻をまとめた生存・分布モデル
- 表現と仕組み：1ナノ秒後だけの二値分類ではなく、10個の予測時刻
（0.1〜90ナノ秒）に対するハザード／未来距離の分布を1つのモデルで予測し、
1ナノ秒後の確率をその分布から読み取る。教師信号はサンプルあたり10倍になる。
損失は生存時間解析の負の対数尤度（Log Loss の系統）。
- 成功条件：1ナノ秒後で AUC 0.9343 以上、または Log Loss 0.1354 以下 → 確認。
- 失敗条件：AUC 0.9293 未満かつ Log Loss 0.1454 以上 → 閉じる。
（解離側で時刻をまとめた学習は水素結合では中立だったが、形成側は未検証。）

## 実行の順番
X1（計算が軽く、詰まりの切り分けが一番きれい）→ X2（埋め込みは用意済み）→
X5（追加の部品なし）→ X3 → X4（最も重い）。

## Shared observations (not criteria changes)

- 2026-11-18, from the interrogation thread (trial G, interim, dissociation /
  salt-bridge side; G still running): calibration and discrimination are
  separable; a single temperature shared across horizons is almost harmful;
  per-horizon temperature transfers only when the test protein behaves like
  the training population (matches the ceiling on 1mix_A, breaks on
  2qt4_A); AUC does not move under calibration. Implication recorded for
  X5: do not bolt per-horizon recalibration onto the distributional model
  fitted on train; probability precision has to come from the model form.

- 2026-11-18, trial G final verdict (dissociation side, DESIGN11): HB
  dissociation has essentially NO calibration deficit (train-fitted
  temperature ~1, improvement only in the third decimal, ~zero even at
  the test-fitted ceiling). Salt-bridge dissociation: calibration and
  discrimination separate; per-horizon temperature transfers for
  1mix_A-type proteins but not 2qt4_A-type; long-horizon calibration
  drift is protein-dependent; a shared temperature is almost harmful;
  AUC does not move under calibration. Reading for X5 (unchanged):
  probability precision must come from the distributional form, not
  from fitted recalibration.

- 2026-11-18, trajectory-substitute battery batch 1 (final, via
  interrogation thread): all structure-only paths recover 0-23% of the
  real short-trajectory gain. t1 teacher-probability distillation
  22.4%/17.8% (met proposal E success criteria on both tests x 3
  metrics, but capped in the same band as first-stage distillation);
  t2 borrowing from similar pairs 2.7%/1.8% (negative); t4 quantile
  distillation 23.1%/10.5% (no extra information in prediction width);
  t5 field-form distillation 16.0%/14.9% (consistent with the X1
  separation: the analytic field form itself caps out). Implication:
  X3/X4/X5 are all structure-only information sources, so the 0-23%
  band is a design caveat for them; X2 (sequence embeddings) is the
  only candidate drawing on a non-structural information source.

- 2026-11-18, trial F3 verdict (dissociation side, DESIGN11): LABEL
  FLICKER. A hidden 2-state model beats the null by +4876 held-out
  log-likelihood (improvement in 91.7% of pairs); estimated observation
  error 0.024/0.057; hidden bound-state dwells are near-geometric (CV
  median 0.943); simulated observed sequences reproduce most of the
  1-frame dwell excess (0.346 vs measured 0.398). So most of the F/F2
  anomaly is a nearly memoryless true process read through a noisy
  distance rule, not a fast true substate. Implication for X5: do not
  over-model dwell structure that is actually observation noise; the
  distributional form should absorb the label-noise component.
