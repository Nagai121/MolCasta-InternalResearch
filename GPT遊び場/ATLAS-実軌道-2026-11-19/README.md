# ATLAS実軌道：MiniTopol A変換と水素結合予測モデル比較

実行日：2026-11-19（日本時間）。実行環境：GitHub Actions（Ubuntu、Python 3.12）。入力：ATLASの**analysis** 軌道ZIP 6タンパク質×3レプリカ＝18軌道（各1,001フレーム、100 ps間隔）。元ZIP合計約225 MB。MiniTopol v0.2.0 の `AtlasClient.download` と `import_atlas` でA表現に変換。18軌道ともA座標変換・読み出しに成功。

**注意：** ATLAS `analysis` の各1001フレームを使用しています（通常の10001フレーム系列ではありません）。4系統（1bgf_A、1ifg_A、1j8r_A、2b0a_A）のTPRからの結合グラフ復元は原子対応を一意に検証できず失敗しています。A表現は全18軌道で成功。1mix_A、2qt4_A は結合情報復元も成功。

## 保存内容

- `atlas_minitopol_models.py`：取得→変換→サンプリング→5モデル学習→未知タンパク質評価の実験コード
- `report.json`：元ZIPのSHA-256、各軌道の原子数・フレーム数、モデル別の実測値
- `execution.log`：GitHub Actions内での実行ログ
- [GitHub Release: gpt-playground-atlas-20261119-v1](https://github.com/Nagai121/MolCasta-InternalResearch/releases/tag/gpt-playground-atlas-20261119-v1)：ATLAS原本ZIP集合とMiniTopol A変換済みデータZIP、検証用チェックサム（公開範囲はリポジトリに準じる）

Releaseの変換済みZIPには `trajectories/` と `integrated.duckdb` が含まれます。通常のMiniTopol `Workspace` の直下へ展開して使う構成です。ATLAS生ZIP集合は、再取得やTPR対応問題の検証に利用できます。

## 予測課題

水素結合候補（現時点でドナー・アクセプター間距離が3.5Å超・6.0Å以下）について、**1ns後に距離が3.5Å以下か**を予測。角度条件は付けていません。MiniTopolの正式な水素結合判定とは異なる、Muse研究実験に準じた距離ラベルです。

入力は現在の構造に基づく14種の特徴量のみ。実際の過去運動履歴は渡していません。学習は4タンパク質×最大9万候補＝36万件、未知テストは1mix_Aと2qt4_A各9万件。これはMuseの全13タンパク質学習条件とは異なるため、絶対値を直接比較しません。

| 方式 | 1mix_A AUC | 2qt4_A AUC |
|---|---:|---:|
| 従来の二値決定木 | 0.918962 | **0.915394** |
| 未来距離の直接回帰＋ガウス分布 | 0.870980 | 0.875703 |
| 滑らかな距離教師ラベル | 0.918164 | 0.915050 |
| 二段階潜在距離モデル | **0.919191** | 0.914549 |
| 距離の分位点分布モデル | 0.911189 | 0.909856 |

二段階モデルは一方の未知タンパク質のみ僅かにAUC改善し、BrierとLog Lossでは両テストとも従来決定木を下回りました。従って実軌道での優位性は未確認です。

## 再実行

MiniTopolのPython環境（numbaが必要）と `scikit-learn` を用意し、同梱スクリプトを実行します。取得処理のHTTP接続にはATLAS公開APIを使用。データを一度取得した後は、Release内の生ZIPまたはA表現ZIPを再利用できます。

初回成功実行：[GitHub Actions #44379071995](https://github.com/Nagai121/MolCasta-InternalResearch/actions/runs/44379071995)。変換済みAのアーカイブ保存実行：[GitHub Actions #44380158214](https://github.com/Nagai121/MolCasta-InternalResearch/actions/runs/44380158214)。

帰属：ATLAS — *Atlas of proTein moLecular dynAmicS* (https://www.dsimb.inserm.fr/ATLAS/)、CC BY-NC 4.0。MiniTopol: Nagai121/MiniTopol。

**再現性上の注意：** 初回成功実行ではMiniTopolの `main` をその時点でcloneしており、コミットSHAを結果JSONに固定していません。実行コード、入力SHA、特徴量定義は保存していますが、完全な実行環境固定ではありません。
