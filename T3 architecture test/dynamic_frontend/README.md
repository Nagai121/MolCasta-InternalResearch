# 2状態の動的コンポーネント

T3から受け取った各候補の1 ns間隔の4状態の同時確率を、未成立と成立を行き来する2状態の遷移確率に変換する。15 ns起点の実験では、1→2〜14→15 nsを使って遷移確率を固定し、15 nsの成立確率を初期値として指定時点へ伝播する。16〜30 nsの予測や正解は遷移確率の推定に使用しない。座標の軌道を生成する処理はなく、既存T3の予測ファイルから独立したコマンドで実行する。

```powershell
.\.venv\Scripts\python.exe -B 'T3 architecture test/dynamic_frontend/propagate.py' 'T3 architecture test/target_30pct/static_catboost_augmented/gating/predictions.npz' 'T3 architecture test/dynamic_frontend/forecast.npz' --targets 16 20 30 1000000
```

探索用10 PDBの7,283候補で評価した。AUPRCは16 nsで伝播0.49315・T3直接0.49293、20 nsで0.49861・0.49859、30 nsで0.49085・0.49111。比較差は小さく、30 nsでは15 nsのスコア固定にも僅かに劣った。1 msの全出力が有限で0〜1に収まることを確認済み。1 msの正解ラベルは手元の評価に含まれず、ミリ秒級の指導力は未検証。出力は一定と仮定した遷移確率の下での外挿値。

## FLucの約1 µs実測

GitHubの既存ワークフロー run 44894286629 とFLuc成果物のメタデータを確認し、公開元のFLuc d4-110 ZIPを取得した。Zenodo公表MD5と一致。eval_fluc.py で起点1 nsの構造から凍結T3の静的708列と29区間の関係を推論し、T3の15 ns時点をアンカーに100〜990 ns先へ伝播した。FLucのラベルはモデル・伝播係数の学習に使っていない。時刻が単調でないR2を除外し、有効2軌道の計1691候補を評価。300 nsだけは正確な時刻がある1軌道844候補。

990 ns先のAUPRCは起点距離0.29262、T3の静的共通スコア0.37572、時点別補正の15 nsスコア固定0.37551、時点別補正＋伝播0.35343。共通スコアの伝播は全時点で元のスコアと一致し、共通周辺確率が定常分布であることと整合する。時点別補正の伝播は今回の全時点で15 nsスコア固定を下回った。FLucの一構成のみの試験で、ミリ秒級の指導力や採用条件は未確認。

```powershell
& 'D:/MIniTopol prior reserch/.venv/Scripts/python.exe' -B 'T3 architecture test/dynamic_frontend/eval_fluc.py' 'T3 architecture test/dynamic_frontend/FLuc_d4-110.zip'
```

全時点の指標は fluc_results.json、ラベルと予測は fluc_predictions.npz。

## 実測の短い履歴を使う独立補正

train_history_correction.py は凍結T3のスコアを土台に、起点距離・指定時点の静的対照と、起点以前0〜1 nsの距離統計を加える補正を比較した。教師はATLASの1、5、10、30、50、90 ns後の実測。T3の学習・検証PDBおよび今回のテストPDBを除いたATLASで補正を学習・選定し、ロジスティック補正の強さは検証Log Lossで選んだ。90 nsを越える時点入力は90 nsに固定する。

探索ATLAS 10 PDBでは、静的較正対照と履歴補正の、全候補と6時点をプールしたAUPRCが0.49020から0.51429、Log Lossが0.17312から0.16824。FLucのラベルは学習と選定に使っていない。990 nsでは凍結T3からAUPRC 0.37572→0.38489、Brier 0.07241→0.07118、Log Loss 0.25458→0.24492。静的較正対照のAUPRCは0.37514、Log Lossは0.24987。補正には既存軌道の最初の1 nsの距離履歴が必要。推論コマンド内に追加MDはない。ミリ秒級の評価やFLuc以外の独立系での追試は未実施。係数と全時点の結果は history_correction_results.json。
