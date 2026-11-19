# ATLAS実軌道：MiniTopol A変換と水素結合予測モデル比較

実行日：2026-11-19（日本時間）。実行環境：GitHub Actions（Ubuntu、Python 3.12）。入力：ATLASの**analysis** 軌道ZIP 6タンパク質×3レプリカ＝18軌道（各1,001フレーム、100 ps間隔）。元ZIP合計約225 MB。MiniTopol v0.2.0 の `AtlasClient.download` と `import_atlas` でA表現に変換。18軌道ともA座標変換・読み出しに成功。

**注意：** ATLAS `analysis` の各1001フレームを使用しています（通常の10001フレーム系列ではありません）。4系統（1bgf_A、1ifg_A、1j8r_A、2b0a_A）のTPRからの結合グラフ復元は原子対応を一意に検証できず失敗しています。A表現は全18軌道で成功。1mix_A、2qt4_A は結合情報復元も成功。

## 保存内容

- `atlas_minitopol_models.py`：取得→変換→サンプリング→5モデル学習→未知タンパク質評価の実験コード
- `report_first_run.json` / `report.json`：第1回／第2回の実測結果と元ZIP SHA-256。モデル比較のサンプル差も保存
- `execution.log`：第2回のモデル実行ログ
- `evaluate_saved_A.py`：保存済みのA表現だけを読み出し、ATLASの再取得・MiniTopol再変換をせずに5モデルを再学習・再評価
- `evaluation_saved_A_replay_20261119.json`：保存済みAのみを使った実際の再評価結果（GitHub Actions成功実行に基づく）
- [GitHub Release: gpt-playground-atlas-20261119-v1](https://github.com/Nagai121/MolCasta-InternalResearch/releases/tag/gpt-playground-atlas-20261119-v1)：ATLAS原本ZIP集合とMiniTopol A変換済みデータZIP、検証用チェックサム（公開範囲はリポジトリに準じる）

Releaseの変換済みZIPには `trajectories/` と `integrated.duckdb` が含まれます。通常のMiniTopol `Workspace` の直下へ展開して使う構成です。ATLAS生ZIP集合は、再取得やTPR対応問題の検証に利用できます。

## 予測課題

水素結合候補（現時点でドナー・アクセプター間距離が3.5Å超・6.0Å以下）について、**1ns後に距離が3.5Å以下か**を予測。角度条件は付けていません。MiniTopolの正式な水素結合判定とは異なる、Muse研究実験に準じた距離ラベルです。

入力は現在の構造に基づく14種の特徴量のみ。実際の過去運動履歴は渡していません。学習は4タンパク質×最大9万候補＝36万件、未知テストは1mix_Aと2qt4_A各9万件。これはMuseの全13タンパク質学習条件とは異なるため、絶対値を直接比較しません。

**第1回実行（report_first_run.json）**

| 方式 | 1mix_A AUC | 2qt4_A AUC |
|---|---:|---:|
| 従来の二値決定木 | 0.918962 | **0.915394** |
| 未来距離の直接回帰＋ガウス分布 | 0.870980 | 0.875703 |
| 滑らかな距離教師ラベル | 0.918164 | 0.915050 |
| 二段階潜在距離モデル | **0.919191** | 0.914549 |
| 距離の分位点分布モデル | 0.911189 | 0.909856 |

**第2回実行（report.json）**では二値決定木が1mix_AでAUC 0.919937、2qt4_Aで0.916506、二段階モデルがそれぞれ0.919732、0.915246でした。第1回とは選択サンプルと正例数が異なります。元コードのドナー／アクセプター原子種を列挙するPythonのset反復順が実行ごとに変動することが、サンプル差の原因候補です。今後の再実行では `PYTHONHASHSEED=0` を設定してください。

二段階モデルは第1回の一方の未知タンパク質のみ僅かにAUC改善し、両回とも総合的な優位性は確認できていません。

## 再実行

MiniTopolのPython環境（numbaを含む）と `scikit-learn` が必要です。元の実験を最初から再実行する場合は `atlas_minitopol_models.py` を使用します。

**A表現からの反復評価（原本ダウンロード・再変換不要）**

1. Releaseの `MiniTopol-A-converted-18-trajectories.zip` を取得します。
2. 環境変数 `ATLAS_EXPERIMENT_DIR` の下に `workspace` フォルダーを作り、その直下へZIPを展開します（`workspace/trajectories/`、`workspace/integrated.duckdb` となる配置）。
3. `PYTHONHASHSEED=0` を設定して `python evaluate_saved_A.py` を実行します。成果物は `ATLAS_EXPERIMENT_DIR/evaluation_saved_A.json` です。

保存されたデータを使ったモデル再学習のたびに、ATLASのHTTP取得や座標変換を繰り返す必要はありません。GitHub Actionsの [再評価ワークフロー](https://github.com/Nagai121/MolCasta-InternalResearch/actions/workflows/gpt_playground_atlas_replay.yml) からも実行できます。

**実際の再評価を確認済み：** [GitHub Actions #44383695588](https://github.com/Nagai121/MolCasta-InternalResearch/actions/runs/44383695588) が成功し、保存済み18軌道の再読込・学習・評価が完了しました。再評価（`PYTHONHASHSEED=0`）では、1mix_AのAUCが決定木0.919481／二段階0.919939、2qt4_Aが決定木0.917334／二段階0.916691でした。数値は別ファイルのJSONにも保存しています。

初回成功実行：[GitHub Actions #44379071995](https://github.com/Nagai121/MolCasta-InternalResearch/actions/runs/44379071995)。変換済みAのアーカイブ保存実行：[GitHub Actions #44380158214](https://github.com/Nagai121/MolCasta-InternalResearch/actions/runs/44380158214)。

帰属：ATLAS — *Atlas of proTein moLecular dynAmicS* (https://www.dsimb.inserm.fr/ATLAS/)、CC BY-NC 4.0。MiniTopol: Nagai121/MiniTopol。

**再現性上の注意：** 初回成功実行ではMiniTopolの `main` をその時点でcloneしており、コミットSHAを結果JSONに固定していません。実行コード、入力SHA、特徴量定義は保存していますが、完全な実行環境固定ではありません。


## AUC 0.93探索（追加試験、2026-11-19）

- [第1ラウンドの実験コード](./sweep_093_round1.py)・[実測スコアJSON](./sweep_093_round1_metrics.json)・[Actions実行記録](https://github.com/Nagai121/MolCasta-InternalResearch/actions/runs/44440553855)
- 同じ18本のMiniTopol A実軌道から、学習3タンパク質、内部検証1タンパク質、完全別のテスト2タンパク質でモデル選択・評価。
- 11モデル設定を比較。検証最良はCatBoost（深さ8、700反復）AUC 0.920908。最良3モデルの平均を用いた最終テストでは、1mix_A AUC **0.922527**、2qt4_A **0.923844**。両系統とも0.93未達。
- [第2ラウンドの化学・構造特徴量追加実装](./sweep_093_round2_rich.py) は、候補原子の種類・残基、周囲の競合する結合候補、荷電環境、方向・密度などを追加して比較する別実験。

この探索は水素結合の距離代理ラベルを用いています。テストタンパク質はモデル選択に用いず、最終比較時のみ評価しています。今後同じテストで改良を続ける場合は、テスト対象への適応が進むことに注意が必要です。


### 第2ラウンドの確定結果（92特徴量）

- [測定結果JSON](./sweep_093_round2_rich_metrics.json)・[実行記録](https://github.com/Nagai121/MolCasta-InternalResearch/actions/runs/44441349837)。
- 未知テスト1mix_Aは4モデルの平均でAUC **0.925225**、2qt4_Aは単体CatBoost深さ8で **0.925507**。学習タンパク質3種、選択用1種、最終テスト2種を分離。
- 内部検証の最高値はCatBoost深さ8でAUC 0.925116。92特徴量の生成および9モデル比較に成功。
- 目標の0.93には届いていないため、別ラウンドで連続教師信号・重み付け・追加ATLASタンパク質などを検証する。後続の同じ2タンパク質への繰り返し評価は、独立した最終検証としては扱わない。

## 変換前のAF監査（11タンパク質、33実軌道）

[ATLAS原本XTCヘッダーの直接読み取りによるAF集計](./AF_exact_xtc_headers_analysis.json)：学習9タンパク質・27軌道の入力XTCを基準とした **165,552,387 AF**、評価2タンパク質を含めた11種類・33軌道の入力合計 **179,480,301 AF**。MiniTopol A表現に変換後のAFとは区別。6sup_Aだけで100,231,131 AFを占めます。元のATLAS `analysis` XTCに含まれる原子数の集計であり、完全な溶媒込み `total` 軌道のAFではありません。監査の[Actions実行](https://github.com/Nagai121/MolCasta-InternalResearch/actions/runs/44485210559)は成功済みです。

## 全原子ROD試作と改善4周（2026-11-19）

初期ROD試作から、全重原子ペア列挙 → 物理化学的な候補選別 → 学習型の候補スコアリング → 関係更新（3回）へ拡張し、ATLAS実軌道で **R0（基準）＋R1〜R4（4周の改善）** を実行しました。対象は水素結合・塩橋・原子接触の形成、予測時間は0.1／1／10／50／90nsです。

**まず読む資料**
- [改善4周の比較レポート](./ROD_improvement_loops_20261119.md)
- [150件の実測値と実験条件（JSON）](./ROD_improvement_loops_20261119.json)
- [全原子候補展開の初回実験結果](./ROD_full_experiment_results_20261119.md)・[設計上の留意点](./ROD_full_options_experiment_README.md)

**実装**
- [R0のコード](./rod_full_options.py)
- [R1・R2のコード（正例重み付け、混合候補選別）](./rod_full_options_loop.py)
- [R3・R4のコード（局所構造特徴、NN大型化）](./rod_full_options_context.py)
- [R1／R2実行ログ](https://github.com/Nagai121/MolCasta-InternalResearch/actions/runs/44504213823)・[R3／R4実行ログ](https://github.com/Nagai121/MolCasta-InternalResearch/actions/runs/44504622996)

**実測の概要**
- 原子接触の平均候補回収率は **R0 69.4% → R3・R4 82.3%**、条件付き平均AUCは **R0 0.7386 → R2 0.7887**。
- 水素結合の条件付き平均AUCは **R0 0.9009 → R4 0.9325**。
- ROD型が同一周回のCatBoostをAUCで上回る条件は **R0で7/30 → R4で17/30**、独立NNを上回る条件は **R2で29/30**。

**各周回の再利用可能な成果物：** [R0](https://github.com/Nagai121/MolCasta-InternalResearch/releases/tag/gpt-playground-rod-full-20261119-v1) / [R1](https://github.com/Nagai121/MolCasta-InternalResearch/releases/tag/gpt-playground-rod-loops-20261119-r1-weighted-gate) / [R2](https://github.com/Nagai121/MolCasta-InternalResearch/releases/tag/gpt-playground-rod-loops-20261119-r2-hybrid-expanded) / [R3](https://github.com/Nagai121/MolCasta-InternalResearch/releases/tag/gpt-playground-rod-loops-20261119-r3-physical-context) / [R4](https://github.com/Nagai121/MolCasta-InternalResearch/releases/tag/gpt-playground-rod-loops-20261119-r4-context-wider-model)。各Releaseに学習済みモデル、実行ログ、評価JSON、SHA-256検証情報を保存済みです。

評価AUCは**学習型選別後の候補集合についての値**です。周回によって保持候補数と選別方法が異なるため、AUCを同一母集団上の直接比較として解釈しません。候補回収率を併記し、使用済みのテストタンパク質2種類に対する反復評価であることも留意してください。実験はタンパク質重原子の距離代理ラベルを用いており、正式なROD数理仕様・MolCasta本体の設計を確定するものではありません。
