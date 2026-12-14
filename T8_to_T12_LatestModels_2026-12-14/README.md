# MolCasta T8–T12 Latest Models, Weights & Benchmarks (2026-12-14)

前回リモート更新（`2026-12-06`）以降に開発・厳密ゼロリーク検証（`train` 1,060 / `val` 28 / `e05_test` 49）を完了した最新モデル群（`U18`〜`U28`、`T11` Res-7 特化群、`T12` ShrimpBack 反復座標生成・Åベンチマーク）の重み・コード・評価結果一式です。

## 1. 19モード動態予測（Strict Zero-Leak `e05_test` 49蛋白）

| モデル / 構成 | 19M H6 AUPRC | 19M H20 AUPRC | Pair-12 H6 | Res-7 H6 | AUROC | ECE | 重みファイル |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `U18` Flagship (`T6` WorldModel) | `0.5802` | — | — | — | — | — | `weights/U18_Flagship_T6_WorldModel.pt` |
| `U21` Triangle Unified Core (`T8M1`) | `0.5815` | — | — | — | — | — | `weights/U21_T8M1_TriangleCore.pt` |
| `U22` NextGenCore (`T9M2`, mHC+Engram+LoopedTri+TRM) | `0.5820` | — | — | — | — | — | `weights/U22_T9M2_NextGenCore.pt` |
| `U22` Flash Distill (`T9M3`, Zero-MD `295.7ms` CPU) | `0.5118` (G0) | — | — | — | — | — | `weights/U22_T9M3_Distill.pt` |
| `U23` DynTriFlagship (`T10M1`) | `0.5822` | — | — | — | — | `0.0097` | `weights/U23_T10M1_DynTriFlagship.pt` |
| `U25` CtxEvo650M (`T10M4`, ESM-2 650M 1D+2D) | `0.5847` | `0.5864` | — | — | — | — | `weights/U25_T10M4_CtxEvo650M.pt` |
| `U26` FullScratch Evo650M (`T10M6`) | `0.5850` | `0.5881` | — | — | `0.8719` | `0.0100` | `weights/U26_T10M6_FullScratch_Evo650M.pt` |
| **`U27` Wide192 FullWM (`T10M8`, 単体19M歴代最高)** | **`0.5882`** | **`0.5900`** | **`0.6261`** | `0.5233` | `0.8721` | — | `weights/U27_T10M8_Wide192_FullWM.pt` |
| `T11M1` Res-7 PocketSupernode (`sasa_expose=0.5536`) | — | — | — | `0.5211` | — | — | `weights/T11M1_Res7_PocketSupernode.pt` |
| **`U28` Res7-SASA42 Joint19M (`T11M4`, 単体Res-7歴代最高)** | `0.5870` | `0.5864` | `0.6229` | **`0.5254`** | `0.8695` | `0.0100` | `weights/U28_T11M4_Res7_SASA42_best.pt` |
| **T11 最終 Split-Head Flagship Ensemble** | **`0.5956`** | **`0.5967`** | **`0.6315`** | **`0.5342`** | **`0.8754`** | **`0.0113`** | `results/T11M4_U28__t11_final_summary.json` |
| *参考：100 ns 露水MD×2本 (`r23_sm`)* | *`0.6204`* | — | *`0.6501`* | *`0.5696`* | *`0.8806`* | — | `results/ceiling_analysis_e05_49.json` |

## 2. 3D 座標生成・反復推論 (`T12`, `e05_test` 48蛋白 / `T7M5` 全重原子8蛋白)

- **`T12M6` (`MolCastaCoupled`, `0.69M`)**: MolCasta 16-knot 現象予測を 24 本の ANM 集団モード空間変位へ射影し、`3N+3` ランドマーク Proper Energy Score でフルスクラッチ学習。
  - `e05_test` 48蛋白（`2, 5, 10, 20, 50, 100 ns` 平均）：Global RMSF 相関 `r = 0.791`（MDレプリカ限界 `0.863` の 91.7%）、アンサンブル Spread `1.601 Å`（限界 `1.772 Å` の 90.3%）、`50 ns ProperES = 5.388`（静止 `7.058`）。
- **`T12M7` (`ClosedLoop_DynANM`)**: 動的 ANM24 再計算付き閉ループ反復ロールアウトで `100 ns ProperES = 5.426`（静止→実MDギャップの 63% 解消）、時間因果 `OrderGain = 0.4075`。
- **`T12M8` / `T12M9` 全重原子 Å ベンチマーク（`T7M5` 8蛋白・OpenMM AMBER14+GBn2 最小化ブリッジ）**：
  - Global 全重原子 RMSD：`2.253 Å`（MDレプリカ限界 `2.239 Å` の `+0.014 Å`、`Min K=3 = 2.151 Å`）
  - 局所10Åパッチ全重原子 RMSD：`1.373 Å`（MDレプリカ限界 `1.352 Å` の `+0.021 Å`、`Min K=3 = 1.351 Å`）

## 3. 収録ファイル一覧

- `weights/`: 計 15 ファイル（合計 266.6 MB、すべて単体 < 37 MB）
- `code/`: 計 35 個の学習・モデル・評価スクリプト（`T8`〜`T12`）
- `results/`: 計 26 個の厳密ゼロリーク評価結果 JSON（`T10`〜`T12` + ceiling analysis）
