# MolCasta T1 Internal 探索基盤

ATLASのMiniTopol A表現を使用し、1 ns後の残基間水素結合形成を重原子距離の代理ラベルで予測する。始点が3.5 Å超で、1 ns後に3.5 Å以下になった適格なドナー・アクセプター方向を正例とする。ドナー・アクセプターの規則はInternal Researchの `phenomena.py` を継承した。水素原子や角度を用いる物理的な水素結合の同定とは定義が異なる。

## 実装

| 段階 | 実装 |
| --- | --- |
| 取得・保持 | MiniTopol `AtlasClient`、`import_atlas`、`Registry`。全42レプリカの座標をAストアに保持し、Tシリーズの派生配列を各レプリカ配下の `molcasta-tseries/` に保存 |
| 候補生成 | `tseries/rod.py`。A表現内の全重原子について順序なしの組み合わせをCPUで64原子行ずつ展開し、各方向を判定。原子の役割・同一残基・始点の結合状態を判定した後、実験では8 Åを候補スクリーンとして適用。無制限モードも利用可能 |
| 候補表現 | float32の基本8列は原子A・Bの行番号、Å距離、最小像の相対位置XYZ、A・Bの元素番号。未知の元素は0。照合に用いる原子番号のfloat32整数精度を検査。追加8列を計算して推論時にfloat32の16列を構成 |
| CPU特徴量 | `tseries/features.py`。118構造特徴、24関係特徴、24相互作用特徴を利用。原子の識別番号や座標系への向きはモデルの説明変数から外し、候補照合に使う |
| CUDA選別器 | `tseries/models.py`。ロジスティック回帰、2隠れ層MLP、XGBoostを比較。PyTorchの学習テンソルと更新をCUDAに配置し、XGBoostは初回更新後に `cuda:0` と `grow_gpu_hist` を確認 |
| CPU推論 | CPU用にチェックポイントを再読込し、軌道キャッシュで評価。単一スナップショットは `load_snapshot_predictor` でモデルを一度読み込み、原子ペア・確率・候補数を返す |

候補空間の展開数を始点ごとに `n(n-1)/2` と照合し、化学条件を満たした方向数、形成予測の適格候補数、スクリーン前後の正例数を記録する。8 Åは物理的な上限の仮定を伴わない実験設定。6 Å以内の正例数も同じ母集団で集計できる。16列の候補本体は64バイト、基本8列は32バイト。特徴量行列、補助索引、モデル、CPU一時配列は別途メモリを使う。

構造特徴は `rich_build.py` の幾何、局所環境、残基型などと、`win_build.py` で使われた始点時刻の基本14列を継承した。`features_real.py`、`features_real2_fast.py`、`features_real3_fast.py` の前例は、MiniTopolを介した座標読込と始点の構造からの計算の確認に使った。旧キャッシュの候補列挙を除き、RODが渡した原子対で構造特徴を計算する。候補自身の近接数への寄与と、競合距離における自身の除外を明示した。T1_02 GraphBoostの24列は保持されたROD候補グラフ全体で集計し、研究ブランチの第2段24列もそのグラフに適用した。T1_01からは全原子組み合わせを先に展開する候補生成の考え方を継承した。[main](https://github.com/Nagai121/MolCasta-InternalResearch/tree/main) · [研究ブランチ](https://github.com/Nagai121/MolCasta-InternalResearch/tree/research/t1-02-three-refinement-loops-20261120)

追加8列は、幾何・局所環境、競合、二次相互作用の3案を比較した。例えば幾何・局所環境案は両端の角度積、距離比、埋没度の合計・差を使い、競合案は端点間の候補数差、競合質量差、最良候補との距離差、伝播量比を使う。二次相互作用案は競合特徴と角度・伝播量の積や相対量を使う。118・142・166は追加8列を連結する前の判別器の列数。142列構成でも二次相互作用案の追加8列に166列由来の集約値を使う。モデル定義や学習条件を変更しても、同一設定の軌道・派生データを再取得する必要はない。

## 分割と配列

全レプリカと全時刻をタンパク質単位で同じ区画に置く。学習には既存の学習元から選んだ `1qw2_A`、`2cg7_A`、`1bgf_A`、`3hvv_A` の4配列を使用した。新規8配列のうち4配列を検証、残り4配列を最終テストに固定した。`1mix_A`、`2qt4_A` は既存開発で利用済みのため、今回の学習と選択から外し、履歴比較に使った。検証4配列のマクロAUPRCを最大化し、同点時はマクロLog Lossを優先する。テストにはチェックポイントをハッシュで固定した1モデルを適用する。

| 配列 | 区画 | 残基数 | 選定理由 |
| --- | --- | ---: | --- |
| 1yu5_X | 検証 | 67 | Villin-1。α優勢の直交束 |
| 3mx7_A | 検証 | 90 | FAIM1。β 66%のβバレル |
| 4ftf_A | 検証 | 112 | α 39%・β 29%の2層混合サンドイッチ |
| 1knt_A | 検証 | 58 | コラーゲンVI由来の小型不規則構造 |
| 2oxl_B | テスト | 64 | AriR。α 77%の上下ヘリックス束 |
| 4h4n_A | テスト | 67 | β 52%のβサンドイッチ |
| 1vbw_A | テスト | 68 | トリプシン阻害タンパク質。α 21%・β 25%の小型混合構造 |
| 1j2l_A | テスト | 70 | Triflavin。α 0%の不規則構造 |
| 1mix_A | 履歴比較 | 206 | Talin-1。旧モデルの開発ベンチマーク |
| 2qt4_A | 履歴比較 | 95 | Scytovirin。旧モデルの選択にも利用 |

分割した14配列のUniProt IDはすべて異なる。ATLAS公式表の配列から区画間のグローバルアラインメントを記録した。短い方の配列長に対する一致率の最大は26.9%。この集計は選択した配列間の確認であり、遠縁ホモログや構造相同性の除外までは行っていない。[ATLAS公式配列・構造メタデータ](https://www.dsimb.inserm.fr/ATLAS/data/download/distributions/2024_11_18_ATLAS_info.tsv) · [ATLAS論文](https://academic.oup.com/nar/article/52/D1/D384/7438909)

## 再実行

Python 3.12、MiniTopolの `minitopol.atlas` と `Registry.blocks` を利用できる環境、NVIDIA CUDAドライバーを用意する。確認環境はWindowsのRTX 4060 Ti。今回のローカルMiniTopolソースは `D:\MiniTopol readerテスト\release-integration\MiniTopol\src`。MiniTopolをインストール済みのPython環境で次を実行する。

```powershell
python -m pip install -r tseries/requirements.txt
$env:MINITOPOL_SASA_DEVICE = 'cpu'
python -m tseries.prepare_atlas atlas-workspace --stride 100
python -m tseries.experiment select atlas-workspace runs/replay-pilot --stride 100 --trial-set pilot
python -m tseries.experiment final atlas-workspace runs/replay-pilot

python -m tseries.prepare_atlas atlas-workspace --stride 25
python -m tseries.experiment select atlas-workspace runs/replay-confirmation --stride 25 --trial-set confirmation
python -m tseries.experiment final atlas-workspace runs/replay-confirmation
```

既存モデル名はT1I01〜T1I10を初回実験、T1I11〜T1I20を起点密度4倍の確認実験に使用した。確認実験は初回テスト結果の参照前に同じモデル構成・分割・選択基準を固定した。2実験のテスト配列は同じであり、独立した再現研究の件数には数えない。配列監査は公式TSVをダウンロードして `python -m tseries.audit_split atlas-info.tsv split_audit.json` で再作成できる。

実測値と失敗履歴は [実験記録](EXPERIMENTS.md) を参照。
