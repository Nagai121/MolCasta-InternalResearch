# 水素結合形成1 nsの単一構造探索

## 現時点の到達点

再開後は1 nsの距離を補助教師とするモデル、0.5 nsの中間距離3状態を推定して1 nsの形成確率を統合するモデル、現行モデルへの距離帯別混合を比較した。二値対照T1I1501の7,948件に対し、中間状態方式T1I1525単独は7,990件。T1I2006にT1I1525を起点4.0–4.75 Åで25%、4.75 Å以上で6.25%混ぜた検証候補は7,562件、AUC 0.92766、AUPRC 0.45681、Brier 0.03992、Log Loss 0.13480。同じ4配列で混合比を選んだ探索値で、合格ラインには達していない。[中間状態方式](runs/hb_single_structure/two_step/comparison.json) · [距離帯別混合](runs/hb_single_structure/hybrid_two_step_comparison.json)

T1I2006は検証4配列の共通49,400候補上で、正例80%までの確認を8,418件から7,564件に減らした。AUC 0.92758、AUPRC 0.45651、Brier 0.03996、Log Loss 0.13496。1mix_Aの共通119,085候補では、試行38再学習版の19,955件から19,132件に減った。検証の合格上限2,806件は未達。最終テスト4配列は温存した。[最新の検証結果](runs/hb_single_structure/selection.json) · [試行38との比較](runs/hb_single_structure/historical.json) · [起点1フレームの照合](runs/hb_single_structure/selections/T1I2006/snapshot_verification.json)

## 初期試行の結果

CUDA学習60試行とCPU上の確率ブレンド45通りを比較。検証首位はT1I601で、T1I542を87.5%、T1I589を12.5%混ぜたモデル。実行した方式は基本特徴14、局所幾何12、構成調整12、ペアワイズ順位6、柔軟性8、グラフ3、学習起点を増やした比較5。学習起点を増やして候補行を449,817から1,040,806にしても、検証で最良だったブレンドを更新しなかった。

| 共通候補上の比較 | 正例80%までの確認数 | AUC ↑ | AUPRC ↑ | Brier ↓ | Log Loss ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 検証4配列 T1I14 | 8,418 | 0.91826 | 0.42141 | 0.04129 | 0.14104 |
| 検証4配列 T1I601 | 8,097 | 0.92234 | 0.43592 | 0.04075 | 0.13862 |
| 1mix_A 試行38再学習版 | 19,955 | 0.92304 | 0.42638 | 0.04614 | 0.15162 |
| 1mix_A T1I601 | 19,370 | 0.92716 | 0.45497 | 0.04482 | 0.14803 |

検証で確認数は3.81%減、1mix_Aで試行38比2.93%減。1mix_AのT1I14（19,752件）からは1.93%減。1mix_Aの3倍削減ラインは6,651件で、今回の構成は未達。最終テスト4配列は温存した。

GPUを非表示にしたCPUプロセスで1mix_Aの49フレーム目だけを読み込み、固定した2モデルで共通1,047候補を採点した。キャッシュを使った評価と予測確率が一致した。[CPU単一フレーム検証](runs/hb_single_structure/verification.json) · [T1I601の検証固定結果](runs/hb_single_structure/selections/T1I601/selection.json) · [T1I601の1mix_A比較](runs/hb_single_structure/selections/T1I601/historical.json)

## 継続探索

方向別の弾性ネットワーク、学習時だけの複数時間幅の補助教師、距離・化学型別の選別器、主鎖モチーフと荷電環境、溶媒露出の近似、難例の重点学習、学習タンパク質を入れ替えた交差学習、距離分布の予測、候補の軸に沿った局所原子分布、学習専用トポロジーから作った電荷表、局所構造のプロトタイプを追加した。これらの推論入力は起点フレームと固定済みモデルに限る。

学習を8配列から16配列に広げると、T1I603が検証で8,418件から7,857件、1mix_Aで試行38の19,955件から18,865件に削減した。1mix_AのAUC 0.92959、AUPRC 0.47425、Brier 0.04424、Log Loss 0.14591。合格上限は6,651件。次に32配列への拡張と、学習例を同じ40万候補に揃えた8・16・32配列の比較を実施する。[16配列の分割監査](runs/hb_single_structure/expanded_training_audit.json) · [T1I603の固定結果](runs/hb_single_structure/selections/T1I603/selection.json) · [T1I603の1mix_A比較](runs/hb_single_structure/selections/T1I603/historical.json) · [32配列向けの追加パネル](runs/hb_single_structure/diverse_training_panel.json)

検証の誤確認5,803件のうち4,042件が起点で3.5〜4 Åの候補だった。別の初期フレーム限定の診断では、3レプリカ間で座標とボックスが同一でも1 ns後のラベルは分かれた。同じ入力に同じスコアを返すモデルの理想順位は450確認、T1I14は966確認で、この部分集合の理想削減倍率は2.15倍。これは通常の評価起点全体の上限を意味しない。[誤りの内訳](runs/hb_single_structure/review_error_analysis.json) · [同一初期フレームの診断](runs/hb_single_structure/exact_replica_disagreement.json)

32配列の学習を含む混合モデルT1I604は検証で7,827件、AUC 0.92518、AUPRC 0.45034、Brier 0.04021、Log Loss 0.13650。1mix_Aでは18,895件（試行38より5.31%減）。64配列の試行では、追加32配列から513,217候補を得た。64配列で最良のT1I982は検証AUPRC 0.45284、確認7,953件で、確認件数でT1I604を上回らなかった。[T1I604](runs/hb_single_structure/selections/T1I604/selection.json) · [64配列の追加パネル](runs/hb_single_structure/volume_training_panel.json) · [64配列の検証](runs/hb_single_structure/volume/validation.json)

固定40万例・同一形式のCUDA XGBoostでは、8・16・32・64配列の検証AUPRCがそれぞれ0.43268、0.43900、0.44139、0.44390、確認件数が8,102、8,128、8,115、7,961だった。32から64配列に増やすと、検証AUPRCは0.00251上がり、同じ再現率80%までに必要な確認は154件減った。[固定例数の記録](runs/hb_single_structure/fixed_budget_scaling.json) · [64配列の固定例数評価](runs/hb_single_structure/scaling_64/validation.json)

候補数を固定したスクリーニングでは検証7,820件を得た一方、1mix_Aの7,905正例中5,337件しか保持できず、再現率80%に到達できなかった。起点ごとの予測確率の総量で選別した構成では、1mix_Aの正例7,194件を保持し、80%までの確認は18,894件だった。再現率制約付きニューラルネットの最良モデルT1I1026は検証8,324件で、AUPRCとBrierが基準を下回った。[確率総量による選別](runs/hb_single_structure/mass_screen/historical.json) · [再現率制約付き学習](runs/hb_single_structure/constraint/selection.json)

同じ64配列で学習例を40万、60万、80万、100万に変えたところ、AUPRCは0.44390、0.44536、0.44598、0.44634、確認件数は7,961、8,004、8,027、7,969だった。40万から100万への増量でAUPRCは上がり、確認件数は8件増えた。40万例の抽出を4通りにすると、32から64配列へ広げたときの確認件数の差は154件減、65件減、33件増、32件増で、平均38.5件減だった。[60万例](runs/hb_single_structure/scaling_64_600000/selection.json) · [80万例](runs/hb_single_structure/scaling_64_800000/selection.json) · [100万例](runs/hb_single_structure/scaling_64_1000000/selection.json)

学習時だけ1 ns前後の正例頻度を補助教師として加えた。初回にラベルの凸結合が浮動小数点丸めで範囲を超えたため、微小な誤差を許容し区間内に丸めて再実行した。最良のT1I1006は検証で7,881件、AUPRC 0.45048だった。[補助教師の比較](runs/hb_single_structure/teacher_window_comparison.json)

64配列・40万例のT1I924を50%混ぜたT1I606が、検証で7,779件、AUC 0.92518、AUPRC 0.45130、Brier 0.04019、Log Loss 0.13650。1mix_Aは18,987件で、試行38の19,955件から4.85%減った。T1I604との比較では検証で48件減り、1mix_Aで92件増えた。CPUのみで1mix_Aの起点1フレームから1,047候補を採点し、全4構成モデルでキャッシュ評価時と確率が一致した。[T1I606の検証](runs/hb_single_structure/selections/T1I606/selection.json) · [1mix_Aの比較](runs/hb_single_structure/selections/T1I606/historical.json) · [起点1フレームのCPU検証](runs/hb_single_structure/selections/T1I606/snapshot_verification.json)

96配列の追加32配列はMiniTopolへ登録済み。既存の学習・検証・最終テスト・既存比較用配列との照合を含め、選定時の配列同一性の最大値は29.41%。初回は取得後に学習用補助教師の許可リストで停止した。96配列の学習パネルを許可リストへ追加し、登録済みデータを再利用して再実行した。[96配列向けの追加パネル](runs/hb_single_structure/volume_96_training_panel.json)

96配列・40万例のT1I1141は検証AUPRC 0.43986、確認8,101件だった。全187万4,263例のT1I1132は検証AUC 0.92617、AUPRC 0.45470、Brier 0.04005、Log Loss 0.13576、確認7,917件。64配列で同じ特徴量・設定のT1I982より36件少ない。CUDA学習は18.1秒、学習プロセスのピーク常駐メモリは4.47 GiB。96配列の全量実験中に採ったGPUデバイス全体の使用量は1,742〜2,334 MiBだった。[96配列の固定例数](runs/hb_single_structure/scaling_96/selection.json) · [96配列の全量実験](runs/hb_single_structure/volume_96/selection.json) · [GPU計測](runs/hb_single_structure/volume_96_gpu_device_samples.csv)

T1I606に候補軸周辺の原子密度を使うモデルを混ぜたT1I607は、検証で7,747件。1mix_Aは18,985件。検証の4指標はT1I14から改善し、T1I606比では確認32件減と引き換えに4指標ともわずかに低下した。CPUの起点1フレームから1,047候補を再計算し、全5構成モデルで確率が一致した。[T1I607の検証](runs/hb_single_structure/selections/T1I607/selection.json) · [1mix_Aの比較](runs/hb_single_structure/selections/T1I607/historical.json) · [起点1フレームのCPU検証](runs/hb_single_structure/selections/T1I607/snapshot_verification.json)

96配列の学習例を配列・距離帯で重み付けした6試行では、確認件数最良のT1I1171が7,947件、AUPRCが0.44722。均一重みのT1I1132の7,917件、AUPRC 0.45470を上回らなかった。[重み付け6試行](runs/hb_single_structure/balanced_volume_96/validation.json)

64配列に拡張した距離・化学型別選別の最良モデルはT1I1183で、検証7,905件、AUPRC 0.44999。続く検証再選定で、補助教師を使ったT1I1003を12.5%混ぜたT1I608が検証7,740件、1mix_Aで18,942件となった。単一フレームのCPU照合は1,047候補、全6構成モデルで一致した。[選別器の比較](runs/hb_single_structure/experts_volume/validation.json) · [T1I608の検証](runs/hb_single_structure/selections/T1I608/selection.json) · [起点1フレームのCPU検証](runs/hb_single_structure/selections/T1I608/snapshot_verification.json)

64配列・72万例で学習した距離分布モデルT1I1192を12.5%混ぜたT1I609は、検証で7,723件（T1I14は8,418件）、AUC 0.92612、AUPRC 0.45357、Brier 0.04011、Log Loss 0.13600。1mix_Aで試行38の19,955件から18,738件に減り、AUC 0.93085、AUPRC 0.47849、Brier 0.04404、Log Loss 0.14510。CPUの起点1フレームによる1,047候補の照合は全7構成モデルで一致。検証の確認件数の合格上限は2,806件で、最終テストは温存した。[距離分布モデルの比較](runs/hb_single_structure/distribution_volume/validation.json) · [T1I609の検証](runs/hb_single_structure/selections/T1I609/selection.json) · [1mix_Aの比較](runs/hb_single_structure/selections/T1I609/historical.json) · [単一構造のCPU検証](runs/hb_single_structure/selections/T1I609/snapshot_verification.json)

起点ごとの候補を順位学習した64配列の3試行では、最良のT1I1202がAUPRC 0.43922、確認8,218件だった。続く混合比の検証探索でT1I2001が7,699件まで削減した。1mix_Aは18,685件で、18,644件だったT1I610より41件多い。T1I2001の全7構成モデルでCPU単一フレームの確率が一致した。混合モデルの採番が既存の順位モデルT1I611と重複したため、既存モデルの番号を保持して混合モデルをT1I2001に訂正した。混合用の採番は以後、学習済みモデルのIDと照合する。[64配列の順位学習](runs/hb_single_structure/ranking_volume/validation.json) · [T1I2001の検証](runs/hb_single_structure/selections/T1I2001/selection.json) · [単一構造のCPU検証](runs/hb_single_structure/selections/T1I2001/snapshot_verification.json)

64配列で再現率80%付近の難例に重みを付け、別の学習用配列で較正した4試行では、T1I1211が検証7,910件、AUPRC 0.45323だった。混合モデルの再選定ではT1I2001の7,699件が最少だった。[難例重点学習](runs/hb_single_structure/focus_volume/validation.json)

64配列で候補間の競合を伝播するグラフモデルは、最良のT1I1221が検証7,922件、AUPRC 0.42376だった。CPU推論のグラフ組み立てから正例ラベルを取り除き、既存のチェックポイントで入力から正例ラベルを省いても3,106候補の予測値が一致することを確認した。[グラフモデルの比較](runs/hb_single_structure/graph_volume/validation.json)

40万例の抽出4通りで64配列から96配列に広げたときの確認件数差は140件増、29件増、72件減、75件減で、平均5.5件増だった。固定例数では追加配列の平均的な削減効果が見られなかった。[96配列の固定例数](runs/hb_single_structure/scaling_96/selection.json)

80万例でそろえた構造分類別の追加では、基準64配列8,027件に対し、分類未付与の8配列追加は8,057件、α/β混合8配列追加は8,000件、主にαの8配列追加は8,043件、主にβの8配列追加は8,010件。32配列すべての追加は7,981件だった。[追加配列の内訳](runs/hb_single_structure/class_expansion_comparison.json) · [全32追加の80万例](runs/hb_single_structure/scaling_96_800000/selection.json)

起点で3.5 Å以内にある結合相手を対象に、各端点の相手数、近似した結合の強さの最大と総和、候補の向きに対する競合相手の配置を追加8次元として実装した。最良のT1I1261は検証7,919件、AUPRC 0.45248。新しい8列はCPUの単一フレームで浮動小数点32ビットとして得られ、平行移動後も許容誤差内で一致した。[競合8次元の3試行](runs/hb_single_structure/occupied/validation.json)

局所密度、方向別変位、近接済みの相手との競合を1つの判別器に入力したT1I1271は検証AUPRC 0.45577。これと96配列で学習したT1I1132を含む混合モデルT1I2002は、検証7,679件、1mix_Aは18,669件だった。[複合特徴量の3試行](runs/hb_single_structure/stacked/validation.json) · [T1I2002の検証](runs/hb_single_structure/selections/T1I2002/selection.json) · [1mix_Aの比較](runs/hb_single_structure/selections/T1I2002/historical.json)

同じ複合特徴量の選別器で32から64配列に広げたところ、最良構成でAUPRCが0.45577から0.45773、確認件数が7,913件から7,815件に改善した。64配列の別構成を混ぜたT1I2003は検証7,662件、1mix_Aは18,745件だった。T1I2002とは検証で17件減、1mix_Aで76件増だった。[64配列の複合特徴量比較](runs/hb_single_structure/stacked_volume/validation.json) · [T1I2003の検証](runs/hb_single_structure/selections/T1I2003/selection.json)

同じ構成で96配列を学習したT1I1301は、AUPRC 0.45813、確認7,836件。64配列のT1I1281よりAUPRCが0.00041上がり、確認は21件増えた。GPU学習は27.8秒、プロセスのピーク常駐メモリは6.46 GiB。[96配列の複合特徴量比較](runs/hb_single_structure/stacked_volume_96/validation.json)

重原子周辺のばねを近似し、候補軸方向と軸に直交する方向の変形しやすさを起点の単一構造から計算した。T1I1292は検証7,960件、AUPRC 0.44752。T1I2003は起点1フレームのCPU照合を10構成モデルすべてで通過した。[変形特徴量の比較](runs/hb_single_structure/stiffness/validation.json) · [T1I2003のCPU検証](runs/hb_single_structure/selections/T1I2003/snapshot_verification.json)

起点内の候補順位や同じ原子を共有する候補の確率を8次元にした3試行では、T1I1311が検証8,103件、AUPRC 0.44171だった。別途、各構成モデルの学習から除外した8配列の126,122例でT1I2003をCUDA較正した。T1I1321は検証7,662件を維持し、Log Lossが0.13541から0.13522、Brierが0.039985から0.039983に低下した。重みまで変えた構成と距離帯別補正は確認件数が増えた。[起点内8次元の比較](runs/hb_single_structure/origin_context/validation.json) · [較正専用8配列](runs/hb_single_structure/ensemble_calibration_panel.json) · [較正3試行](runs/hb_single_structure/ensemble_calibration/validation.json)

初期座標・ボックス・原子順が一致する3レプリカの診断を学習用96配列に広げた。同じ構造に同じ順位を返す条件で、与えられた将来ラベルを使う理想順位でも、正例80%の回収に14,058件を要した。T1I14の28,488件からの最大改善は2.03倍で、96配列中82配列で配列別の最大改善も3倍を下回った。これは初期フレームだけの結果で、通常の評価起点全体への上限は得られていない。[学習96配列の初期レプリカ診断](runs/hb_single_structure/exact_replica_disagreement_training.json)

側鎖の許容局所回転を使うT1I1331は検証7,985件、AUPRC 0.45028で、現行の確認件数を上回らなかった。較正済みT1I1321を保存モデルから再読込し、起点1フレームからCPUで計算した1,047候補の確率がキャッシュでの評価と一致した。1mix_Aは18,745件、AUC 0.93142、AUPRC 0.48048、Brier 0.04392、Log Loss 0.14439。[側鎖回転の試行](runs/hb_single_structure/torsional/validation.json) · [T1I1321の全指標](runs/hb_single_structure/selections/T1I1321/historical.json) · [単一フレームCPU照合](runs/hb_single_structure/selections/T1I1321/snapshot_verification.json)

学習時だけ複数時間幅を教師にする方式を64配列と複合特徴量へ拡張した。T1I1343を含むT1I2004は検証7,586件、1mix_Aは19,100件。T1I1321に比べ検証で76件減り、1mix_Aでは355件増えた。起点1フレームのCPU採点は1,047候補で一致した。[64配列の複数時間幅教師](runs/hb_single_structure/transition_volume/validation.json) · [T1I2004の検証](runs/hb_single_structure/selections/T1I2004/selection.json) · [単一フレームCPU照合](runs/hb_single_structure/selections/T1I2004/snapshot_verification.json)

明示水素モデルは3試行で、T1I1351が検証7,927件、AUPRC 0.45380。単一フレームで試した1qw2_Aでは1,336候補中1,332候補のドナー側に水素座標を対応付けられた。混合比の再探索でT1I2005は検証7,570件、1mix_Aは19,129件。新しい混合比に明示水素モデルは入っていない。CPUの起点1フレームで、T1I2005全4構成の1,047候補が一致した。[明示水素の比較](runs/hb_single_structure/explicit_hydrogen/validation.json) · [T1I2005の検証](runs/hb_single_structure/selections/T1I2005/selection.json) · [CPU照合](runs/hb_single_structure/selections/T1I2005/snapshot_verification.json)

T1I2005は検証4配列のそれぞれでT1I14より確認件数を削減した。1yu5_Xは1,838→1,610、3mx7_Aは2,107→1,925、4ftf_Aは2,947→2,831、1knt_Aは1,625→1,434。いずれか1配列を除いた集計でも削減倍率は1.07〜1.14倍だった。[検証配列ごとの感度分析](runs/hb_single_structure/validation_protein_sensitivity.json)

学習時だけ1 ns後の相対変位を候補軸方向と直交方向に分けて教師にする3試行では、T1I1371が検証8,279件、AUPRC 0.42766。BrierはT1I14の0.04129から0.04154へ悪化し、3試行とも全精度条件は未達だった。[相対変位教師の比較](runs/hb_single_structure/relative_motion/validation.json)

同じ64配列では、追加32配列の起点間隔を100から50フレームに縮めると、学習例が1,362,674件から1,823,508件に増えた。同じ構成のT1I1361とT1I1281の比較でAUPRCは0.45773→0.45813、確認件数は7,815→7,825。T1I1361のCUDA学習は26.8秒、プロセスのピーク常駐メモリは6.31 GiBだった。64配列パネルで再現率付近の誤確認を直接抑えたT1I1383は7,898件、AUPRC 0.43710だった。[起点を増やした比較](runs/hb_single_structure/stacked_dense_origins/validation.json) · [再現率制約の比較](runs/hb_single_structure/constraint_volume/validation.json)

128配列では較正専用8配列も含めた全予約配列との配列同一性を照合し、追加32配列の最大値は30.0%。全2,449,695例で最良のT1I1392は検証7,906件、AUC 0.92647、AUPRC 0.45586、Brier 0.04000、Log Loss 0.13553。同じ構成の96配列T1I1132と比べて確認11件減、AUPRC 0.00116増。CUDA学習22.9秒、プロセスのピーク常駐メモリ5.61 GiBだった。[128配列の追加パネル](runs/hb_single_structure/volume_128_training_panel.json) · [128配列の全量比較](runs/hb_single_structure/volume_128/validation.json)

128配列の固定例数は40万例で7,938件、AUPRC 0.44049、80万例で8,028件、AUPRC 0.44619。同じ64配列の複合特徴量モデルに、3レプリカが共有する初期構造の33,702候補を1回ずつ加え、1 ns後の正例率を教師にしたT1I1422は確認7,891件、AUPRC 0.45588。追加前のT1I1281は7,815件、AUPRC 0.45773だった。ペプチド面の局所回転を使うT1I1411は7,937件、AUPRC 0.45053。[128配列の40万例](runs/hb_single_structure/scaling_128_400000/selection.json) · [128配列の80万例](runs/hb_single_structure/scaling_128_800000/selection.json) · [レプリカ教師の候補数と設定](runs/hb_single_structure/replicated_teacher.json) · [ペプチド面回転の比較](runs/hb_single_structure/peptide_motion/validation.json)

複合特徴量の同じ構成で64・96・128配列を比較すると、検証確認件数は7,815・7,836・7,922件、AUPRCは0.45773・0.45813・0.45579だった。複合特徴量に明示水素を加えた32配列のT1I1431は7,885件、AUPRC 0.45665。明示水素を使える起点の比較では、同じ32配列のT1I1271より確認28件減、AUPRC 0.00088増だった。[128配列の複合特徴量](runs/hb_single_structure/stacked_volume_128/validation.json) · [複合特徴量と明示水素](runs/hb_single_structure/stacked_explicit/validation.json)

T1I2005の誤確認5,276件のうち3,642件は起点距離3.5〜4 Åに集中した。独立した追加8配列で、距離と原子の役割ごとに確率の混ぜ方を学習した2構成は、検証確認7,604件と7,622件。全候補に共通の較正では7,570件を維持した。[誤確認の距離・原子別内訳](runs/hb_single_structure/review_error_updated.json) · [条件付き較正](runs/hb_single_structure/ensemble_gate/validation.json)

32配列の学習中に時系列を参照する教師を2分割で別タンパク質へ適用し、得られた確率を起点構造だけで動作するモデルの教師へ加えた。T1I1463は検証7,840件、AUPRC 0.45578。教師を加える前の同じ構成T1I1271は7,913件、AUPRC 0.45577だった。[教師の学習分割](runs/hb_single_structure/teacher_distillation/teacher_folds.json) · [起点構造だけのT1I1463](runs/hb_single_structure/distilled_trajectory_1463/selection.json)

64配列の蒸留は最良のT1I1473で検証7,855件、AUPRC 0.45478。蒸留前の同じ構成T1I1281は7,815件、AUPRC 0.45773だった。条件付き較正と全候補共通の較正を混ぜたT1I2006は検証7,564件。起点1フレームからCPUで1,047候補を採点し、保存済みモデルと一致した。[64配列の教師分割](runs/hb_single_structure/teacher_distillation_volume/teacher_folds.json) · [T1I1473](runs/hb_single_structure/distilled_trajectory_1473/selection.json) · [T1I2006](runs/hb_single_structure/selections/T1I2006/selection.json)

## 入力と比較の条件

推論入力は予測起点の1フレーム。過去の座標、過去の結合状態、予測時刻の座標は説明変数に入れない。1 ns先の距離は正例ラベルと一部の学習専用補助教師にだけ使用した。

RODで全重原子組み合わせを展開し、以前の3.5–6 Å候補に評価を揃えた。検証は既定の4配列、比較基準は固定済みT1I14。学習は当初の8配列から16・32・64・96配列に拡張した。各モデルの比較は検証結果で選び、その後、既存開発ベンチマークの1mix_Aで試行38再学習版と比較した。検証指標と確認数が両条件を満たした場合だけ、別に分けた最終テスト4配列を使用する。

## 探索の内容

- 既存の幾何・競合・局所構造の特徴量と追加8列を変更し、CUDA XGBoost、MLP、再現率付近を意識した順位損失を比較した。
- 起点の重原子配置から仮想水素の向きを近似し、アクセプターとの向き・距離、間の原子密度を加えた。近似特徴は水素結合の向きに関する研究を参考にした。[Morozov et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC406446/)
- 連続距離による補助教師は学習配列に限って生成し、距離から再計算した二値ラベルが既存の教師と一致することを検査した。
- 起点内の候補順位をCUDAで直接学ぶペアワイズランキングも比較した。確率化の係数は別の学習用タンパク質（2w0g_A）でCUDA学習した。
- Cαの近接ネットワークから相対変位の粗い近似量を作った。入力は起点の座標のみ。距離で重み付けした正則化ネットワークはここで採用した近似で、原論文と同じ実装ではない。[Bahar et al.](https://pubmed.ncbi.nlm.nih.gov/9218955/)
- 学習型の候補グラフでは同一起点内でドナーまたはアクセプターを共有するエッジにメッセージを渡した。GPUで学習し、保存後はCPUで再読込した。

- 起点側鎖の局所回転では、回転軸を残基内の重原子結合の幾何から見つけ、他の重原子と新たに衝突する回転を除いた。候補距離の縮み幅・伸び幅・許容回転数・接近する回転の割合を両端で計算した。幾何から局所的に許される運動を推定する発想を参考にした。[Buddayら](https://arxiv.org/abs/1802.08683)

- MiniTopolの変換済みAは重原子を保持し、ATLASの解析用元軌道はタンパク質の水素原子も保持している。明示水素の試行では元軌道の同じ時刻の座標を使い、時刻・原子順・重原子の座標一致を検査した。一部の元PDBとTPRでは原子の並びが対応しなかったため、その場合は同じ残基内で最も近い重原子との幾何から水素の付着先を判定した。水素座標を入力に持つ起点で使う構成。[ATLAS原著](https://academic.oup.com/nar/article/52/D1/D384/7438909)

## 再実行

既存のMiniTopol・Python環境、軌道キャッシュ、T1I14、試行38再学習チェックポイントを利用する。

```powershell
python -m tseries.hb_single_structure --stage basic
python -m tseries.hb_single_structure --stage geometry
python -m tseries.hb_single_structure --stage refine
python -m tseries.hb_single_structure --stage finalize
python -m tseries.hb_graph
python -m tseries.hb_dense
python -m tseries.hb_volume --size 64 --prepare
python -m tseries.hb_scaling
python -m tseries.hb_scaling --volume-doses
python -m tseries.hb_scaling --replicate 32
python -m tseries.hb_scaling --replicate 64
python -m tseries.hb_volume --size 96 --prepare
python -m tseries.hb_scaling --compare-96
python -m tseries.hb_single_structure --stage finalize
$env:CUDA_VISIBLE_DEVICES = '-1'
python -m tseries.hb_verify_snapshot T1I606
```
