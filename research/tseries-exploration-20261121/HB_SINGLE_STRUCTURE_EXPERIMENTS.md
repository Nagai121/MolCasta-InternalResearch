# 水素結合形成1 nsの単一構造探索

## 現時点の到達点

固定10配列でAUPRC 0.500以上、Log LossがT1I2006以下という両条件を満たした構成を **T1I2007** として固定した。153,212候補（正例10,314）でAUPRC 0.500030011、AUC 0.932855、Brier 0.043723、Log Loss 0.144245。基準は順に0.480382、0.928210、0.044680、0.147969。正例80%までの確認数は25,035件から24,114件に減り、個別AUPRCも10配列すべてで上がった。混合比と起点の候補群ごとの確率補正は固定検証10配列で選んだ。[固定したモデル](runs/hb_single_structure/selections/T1I2007/selection.json)

固定後の独立テストは2oxl_B、4h4n_A、1vbw_A、1j2l_Aの38,193候補、正例2,311件。T1I2006からT1I2007に変更すると、AUPRC 0.443260→0.470244、AUC 0.922819→0.928058、Brier 0.042169→0.041071、Log Loss 0.141860→0.138314、正例80%までの確認6,577件→6,166件。最終テスト前にファイルのSHA-256を固定し、検証のリプレイと最終テストが同じ構成であることを確認した。推論に必要なのは起点の単一構造と、その時点の明示水素座標。[固定10配列のCPU再現](runs/hb_single_structure/selections/T1I2007/validation_replay.json) · [独立テスト](runs/hb_single_structure/selections/T1I2007/test.json)

今後のAUPRC探索では10配列を検証に使用する。既存4配列に3txs_C、3t92_A、3msw_A、3wx4_A、2cyj_A、4wrp_Aを追加した。追加分は学習・較正・最終テスト・履歴比較と分離し、選定時の配列同一性の最大は28.75%。10配列・153,212候補（正例10,314）でT1I2006のAUPRCは0.48038、224通りの混合探索後は0.48440。Log Lossは0.14797から0.14728、確認件数は25,035から24,919へ改善した。暫定目標0.480は基準時点ですでに達し、候補も両条件を満たした。旧4配列との絶対値の差には評価母集団の変更が含まれる。最終テストは未使用。[固定した検証10配列](runs/hb_single_structure/validation10.json) · [探索結果](runs/hb_single_structure/ap_search_validation10.json)

AUPRCを主指標とし、T1I2006の検証Log Lossを上限に224通りの混合比をCPUで比較した。最良構成は起点4 Å未満でT1I1545を50%、4.0 Å以上4.75 Å未満でT1I1535を12.5%、4.75 Å以上でT1I1535を50%混合。検証AUPRC 0.46334、AUC 0.92817、Brier 0.03978、Log Loss 0.13436、確認7,654件。AUPRCは4配列中3配列で上がり、1knt_Aで0.37948から0.37926に低下した。混合比選定と計測は同じ検証セットで、最終テストは未使用。[AUPRC優先の全試行](runs/hb_single_structure/ap_search.json)

32配列・849,457例の複合特徴量で中間状態モデルT1I1535をCUDA学習した。単独は検証7,861件、AUPRC 0.45654。T1I2006に起点4 Å未満で6.25%、4.75 Å以上で25%を混ぜると、検証7,554件、AUC 0.92790、AUPRC 0.45801、Brier 0.03991、Log Loss 0.13468。同じ検証4配列で混合比を選んだ探索結果で、3分の1の合格ラインには未達。[複合特徴量の中間状態モデル](runs/hb_single_structure/two_step_stacked/comparison.json) · [混合比較](runs/hb_single_structure/hybrid_two_step_comparison.json)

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

## 固定10配列でのAUPRC探索

固定10配列での順位最適化では、同一の153,212候補と10,314正例で T1I2006 の AUPRC 0.480382、AUC 0.928210、Brier 0.044680、Log Loss 0.147969 を基準にした。候補グラフの残差と起点の明示水素を使うモデルを混ぜた検証値は AUPRC 0.486746、AUC 0.929337、Brier 0.044396、Log Loss 0.146847。再現率80%の確認候補は25,035件から24,756件になった。明示水素を含む構成には起点の水素座標が必要。AUPRC 0.500を探索目安とし、モデル選定には固定10配列のみを使う。実測と混合係数は `runs/hb_single_structure/ap_search_validation10_extended_sweep.json` に保存する。

64配列で、同一候補の0.8–1.2 nsにおける接触割合または連続距離の近さを、1 nsの二値ラベルと混ぜてCUDAで学習した。CPU推論での検証AUPRCは T1I1651 が0.478142、T1I1652 が0.479062、T1I1653 が0.476332。いずれも単体でT1I2006を下回った。この比較の学習ラベルと条件は `runs/hb_single_structure/ap10_window_comparison.json` を参照。再実行は `python -m tseries.hb_ap_window --size 64` を使い、配列数を含む比較ファイルに結果を保存する。

128配列に拡張した同条件の比較では T1I1661、T1I1662、T1I1663 の AUPRC がそれぞれ0.482058、0.481623、0.480429、Log Loss が0.148214、0.148297、0.149711。3モデルとも対応する64配列版よりAUPRCが上がったが、単体ではLog Loss条件を満たさなかった。学習は各37.9〜45.9秒、学習プロセスのピークワーキングセットは約8.9〜9.9 GB。条件と指標は `runs/hb_single_structure/ap10_window_comparison_128.json` を参照。

64配列の時間窓モデルとCatBoost PairLogitを含めて混合を再探索したところ、AUPRCは0.487172、AUCは0.929415、Brierは0.044371、Log Lossは0.146781となった。PairLogitのT1I1642は混合に採用された。再現率80%の確認数は24,755件で、T1I2006に対して個別AUPRCが10配列すべてで向上した。固定検証パネルを混合係数の選定にも使っているため、値は検証での改善を示す。

起点の明示水素を128配列に拡張した T1I1671 はAUPRC 0.483041、AUC 0.928114、Brier 0.044603、Log Loss 0.147794。T1I1672 は順に0.482756、0.927765、0.044610、0.148027。64配列の対応モデルよりAUPRCが高く、T1I1671は単体でもLog Loss条件を満たした。CUDA学習は36.6秒と45.5秒、学習プロセスのピークワーキングセットは9.19 GBと10.17 GB。ログは `runs/hb_single_structure/ap10_train_1671/selection.json` と `runs/hb_single_structure/ap10_train_1672/selection.json`。

候補が共有するドナー・アクセプターごとに、同じ起点の明示水素から計算した競合候補の最高値、合計、自己の比率、最高値との差を追加8列に入れた。128配列で学習した T1I1681 と T1I1682 の単体 AUPRC は0.482229と0.482732。175件の保存済みモデルも評価して混合を更新すると、グラフモデル T1I1221、距離分布モデル T1I1192・T1I1193、明示水素モデル T1I1671・T1I1682 などを含む構成でAUPRC 0.489019、AUC 0.930020、Brier 0.044251、Log Loss 0.146321を得た。再現率80%で24,449件。実測は `runs/hb_single_structure/ap_search_validation10_extended_sweep.json`。

ATLASから16配列を学習に追加した。固定検証10、最終テスト、既存学習・校正とUniProtを分離し、選定時の整列一致率上限を0.30とした。追加の内訳は主にα 4、α/β 7、その他5。配列と選定情報は `runs/hb_single_structure/ap10_volume_144_training_panel.json`。起点の明示水素を使う T1I1691 と T1I1692 の AUPRC は0.483534、0.482674、Log Lossは0.147811、0.147977。学習はCUDAで41.0秒、50.3秒、学習プロセスのピークワーキングセットは10.02 GB、11.12 GB。再実行は `python -m tseries.hb_ap_train10 --explicit --size 144 --prepare-extra`。

144配列の距離分布モデルの初回は、拡張パネルが補助教師の許可リストに未登録だったため学習前に停止した。許可リストに新しい学習用マニフェストを追加し、固定検証10、最終テスト、既存開発2配列の除外を学習用補助教師の共通経路で検査するようにした。

128配列のグラフ CUDA 学習は T1I1711 が62.1秒／ピークCUDA割り当て42.4 MB、T1I1712 が81.6秒／53.9 MB。固定10配列での単体AUPRCは0.465581と0.461285。これらを明示水素モデル等と混ぜるとAUPRC 0.491473、AUC 0.930771、Brier 0.044137、Log Loss 0.145761、再現率80%で24,400件に改善した。再開後の144配列距離分布モデル T1I1721・T1I1722 は1,400,000候補でCUDA学習し、単体AUPRCは0.473833・0.474379だった。記録は `runs/hb_single_structure/ap10_graph_expanded/validation.json`、`runs/hb_single_structure/ap10_distribution_expanded/validation.json`、`runs/hb_single_structure/ap_search_validation10_extended_sweep_focused.json`。

144配列の明示水素モデルを420ラウンドに伸ばした T1I1731（深さ7）と T1I1732（深さ8）の AUPRC は0.488650と0.490161、Log Loss は0.146043と0.145769。CUDA学習は68.1秒と74.7秒、ホストのピークワーキングセットは10.92 GBと10.95 GB。深さ・ラウンド数と一部重みを同時に変更したため、この比較から寄与を個別には推定できない。独立した校正用8配列で混合係数を学んだ T1I1751〜T1I1753 も、固定10配列でAUPRC 0.490069〜0.490163、Log Loss 0.145984〜0.146040を得た。結果は `runs/hb_single_structure/ap10_train_1731/selection.json`、`runs/hb_single_structure/ap10_train_1732/selection.json`、`runs/hb_single_structure/ap10_portfolio_expanded/validation.json`。

T1I1732とT1I1731を含む混合に更新すると、固定10配列のAUPRCは0.494283、AUCは0.931672、Brierは0.043964、Log Lossは0.145046、再現率80%で24,327件。個別AUPRCは10配列すべてでT1I2006を上回った。近傍への寄与を学習したグラフ T1I1741・T1I1742 の単体AUPRCは0.468374・0.465945。比較は `runs/hb_single_structure/ap10_graph_weighted/validation.json` と `runs/hb_single_structure/ap_search_validation10_extended_sweep_focused.json`。

600ラウンドで学習した深さ9と10の T1I1761・T1I1762 の単体AUPRCは0.490067と0.490129。CPUで同じチェックポイントの先頭の木だけを評価すると、深さ9は420ラウンドで0.490406、深さ10は320ラウンドで0.490561が最良だった。深さ8は240〜420ラウンドの範囲では伸びており、対照としてラウンド数をさらに伸ばす。数値は `runs/hb_single_structure/ap10_depth_curve.json`。

深さ9・10と重み付きグラフ T1I1741・T1I1742 を含む混合で、固定10配列のAUPRCは0.497648、AUCは0.932318、Brierは0.043805、Log Lossは0.144471。再現率80%では24,071件で、T1I2006から964件減った。別の校正用8配列で確率を学んだ144配列の順位モデル T1I1771・T1I1772 は単体AUPRCがそれぞれ0.471591と0.487784。詳細は `runs/hb_single_structure/ap10_rank_expanded/validation.json`。

CUDAを無効にした独立プロセスで保存済み混合を読み戻し、AUPRC 0.497648と他3指標の一致を確認した。153,212候補のスコア計算は31.78秒。順位学習と重なりのある距離区間を使った混合比を比較すると、AUPRC 0.498063、AUC 0.932387、Brier 0.043787、Log Loss 0.144424となった。再現率80%は24,082件。CPU再現は `python -m tseries.hb_ap_replay`、比較結果は `runs/hb_single_structure/ap_search_validation10_extended_sweep_focused_bands.json`。

32学習配列で起点間隔を10 nsから5 nsにした T1I1781 は、学習候補が2,703,258件から3,220,416件に増えた。CUDA学習は586.3秒、ピークワーキングセットは12.04 GB、単体AUPRCは0.489982、Log Lossは0.145789。深さとラウンド数をそろえた T1I1732 はそれぞれ0.490161、0.145769だった。結果は `runs/hb_single_structure/ap10_train_1781/selection.json`。

主鎖・側鎖の組み合わせ別の混合を加えるとAUPRC 0.498440、AUC 0.932495、Brier 0.043766、Log Loss 0.144353。個別AUPRCは10配列すべてで基準より高かった。再現率80%の確認は24,136件で、AUPRC 0.497648の構成より65件多く、基準T1I2006より899件少なかった。混合比を別の8配列で学んだ T1I1811〜T1I1813 は、固定10配列でAUPRC 0.496045〜0.496109、Log Loss 0.144511〜0.144529だった。結果は `runs/hb_single_structure/ap10_portfolio_deep/validation.json`。

深さ8でラウンド数だけを800に延ばした T1I1782 はCUDA学習375.9秒、単体AUPRC 0.491162。先頭420ラウンドはT1I1732と同じAUPRC 0.490161を再現し、700ラウンドではAUPRC 0.491372、Log Loss 0.145464。700ラウンドまでを T1I1783 として切り出した。結果は `runs/hb_single_structure/ap10_depth_curve.json` と `runs/hb_single_structure/ap10_train_1783/selection.json`。

ATLASから学習専用の32配列をさらに追加した。176配列版 T1I1791 はタンパク質ごとに候補数を調整し、144配列版と同じ2,703,258件で学習した。深さ8、420ラウンドの比較で、単体AUPRCは0.489151、Log Lossは0.145902。CUDA学習は273.5秒、ピークワーキングセットは13.91 GB。配列と分割監査は `runs/hb_single_structure/ap10_volume_176_training_panel.json`、成績は `runs/hb_single_structure/ap10_train_1791/selection.json`。

既存の電荷・柔軟性・露出・モチーフ・局所変形・ねじれを含む244保存モデルを固定10配列で採点した。従来の探索範囲より広げたが、この再探索のAUPRCは0.498546だった。主鎖・側鎖の組み合わせと距離帯ごとの定義済みオッズ補正を比べた構成で、AUPRC 0.498735、AUC 0.932509、Brier 0.043757、Log Loss 0.144336、正例80%まで24,059件。最終テストは別に管理している。コードは `python -m tseries.hb_ap_replay --calibrate`、実測は `runs/hb_single_structure/ap_search_validation10_extended_sweep_geometry.json` と `runs/hb_single_structure/ap_search_validation10_extended_sweep_calibration.json`。

144配列で主鎖・側鎖の4分類ごとに独立した深さ7、420ラウンドのCUDA分類器を学習した T1I1831 は、固定10配列の単体AUPRC 0.492820。T1I1831を起点距離が4 Å未満、4〜4.75 Å、4.75 Å以上でそれぞれ25%、6.25%、12.5%混ぜると、AUPRC 0.499202、AUC 0.932672、Brier 0.043740、Log Loss 0.144200、再現率80%で24,062件。混合の試行は `runs/hb_single_structure/ap_search_validation10_extended_sweep_incremental.json`。

種類別 T1I1831 と距離帯別 T1I1832 のCUDA学習時間は308秒、834秒。距離帯別版の単体AUPRCは0.489680、Log Lossは0.145981。T1I1813の構成要素が使っていない32配列（528,026候補）で学習した残差補正 T1I1841・T1I1842 は、単体AUPRC 0.496092・0.496189、CUDA学習3.33秒・6.42秒。各構成の固定10配列の評価は `runs/hb_single_structure/ap10_experts_expanded/validation.json` と `runs/hb_single_structure/ap10_residual_deep/validation.json`。

距離帯と化学分類を掛け合わせた混合を使うとAUPRC 0.499707。続いて同じ候補群に対して確率オッズのずれと傾きを比較し、AUPRC 0.500030、Log Loss 0.144245を得た。目標を満たした別構成（AUPRC 0.500000333、Log Loss 0.144089）も保存した。最終テスト開始前に、主指標AUPRCが高かった構成をT1I2007として固定した。構成とチェックサムは `runs/hb_single_structure/selections/T1I2007/`。

別試行の144配列重み付きグラフでは、1 ns先の距離変化を補助教師に加えると、対照T1I1861からT1I1862へAUPRCが0.476593→0.481875、Log Lossが0.148582→0.147899。CUDA学習は552.8秒、578.3秒、ピークCUDA割り当ては両方とも約48.7 MB。結果の確定はT1I2007の固定後で、固定済み構成の比較とは独立した試行として記録した。[グラフの対照実験](runs/hb_single_structure/ap10_graph_motion/validation.json)

## 単一構造から生成する前段の試行

T1I2007を固定し、起点の重原子座標だけから候補周りの変形を試行した。候補集合と1 ns先の教師は共通。T1I1882は6本・8ステップの減衰調和モデルで残基を並進させ、T1I1883は同じ試行に残基内の微小回転を加えた。ステップの時間単位は物理時刻に換算していない。T1I1884・T1I1885は既存の実装による、立体衝突を検査したペプチド面・側鎖の変形サンプル。各方式の8特徴を既存の起点特徴量に加えた。学習用32配列・849,457候補、固定検証10配列・153,212候補。T1I2007の既存スコアの再現にのみ同じ起点の明示水素座標を使った。

| モデル | 前段 | AUPRC | Log Loss | CUDA学習秒 |
|---|---|---:|---:|---:|
| T1I1881 | 静的対照 | 0.477008 | 0.149117 | 13.54 |
| T1I1882 | Cα接触グラフによる残基並進 | 0.476486 | 0.149244 | 13.74 |
| T1I1883 | 残基並進と微小回転 | 0.476154 | 0.149266 | 13.74 |
| T1I1884 | ペプチド面回転 | 0.475260 | 0.149225 | 14.33 |
| T1I1885 | 側鎖回転 | 0.476951 | 0.149146 | 13.66 |

各モデルのCPU推論値を使用。学習プロセスのピークワーキングセットは約3.85〜3.96 GB。全候補一律の混合は全ての非ゼロ比率でAUPRCとLog Lossの両方が悪化した。実測の全指標とチェックポイントは `runs/hb_single_structure/ap10_pseudotrajectory/` および `runs/hb_single_structure/ap10_pseudotrajectory_local/`。距離帯別の比較は `runs/hb_single_structure/ap10_pseudotrajectory_bands.json`。今回の構成は調和運動または局所変形の近似で、溶媒力場を使うMDは別条件になる。

距離帯別は1モデルあたり64通りを測定した。各モデルともT1I2007のAUPRC 0.500030を上回る非ゼロ混合はなかった。前段ありの最良は、側鎖回転を4.75 Å以上に6.25%混ぜたAUPRC 0.499979、Log Loss 0.144271。最終テストはこの探索に使用していない。

```powershell
python -m tseries.hb_pseudotrajectory
python -m tseries.hb_pseudotrajectory --local
$env:CUDA_VISIBLE_DEVICES = '-1'
python -m tseries.hb_pseudotrajectory --compare
```

## 再実行

既存のMiniTopol・Python環境、軌道キャッシュ、T1I14、試行38再学習チェックポイントを利用する。

`T1I2007` のCPUスコア計算は固定10配列で54.48秒、独立テスト4配列で16.25秒。配列読込と特徴量準備は別に4.75秒、26.13秒。実測は固定モデルのJSONに保存した。

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
python -m tseries.hb_ap_replay --recipe runs/hb_single_structure/selections/T1I2007/ap_recipe.json
python -m tseries.hb_ap_replay --recipe runs/hb_single_structure/selections/T1I2007/ap_recipe.json --test
```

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
