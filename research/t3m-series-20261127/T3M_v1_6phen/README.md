# T3M-v1（全 6 現象統一・公開 v1.0 候補コード＆Colab 300 配列パイプライン）

本ディレクトリは、`T3M0004` で実証した **専用改造デュアル・プローブ MD エンジン**・**適応ゲート**・**対数 8 制御点平滑 ROD**・**現象別 2 成分時間減衰コピュラ** を、全 6 現象（`hb_form / hb_diss / ct_form / ct_diss / sb_form / sb_diss`）へ統一拡張したスタンドアロン一式である。

## 収録ファイル
- [molcasta_probe_md_6phen.py](molcasta_probe_md_6phen.py)：全 6 現象対応の専用デュアル・プローブ MD エンジン（150 mM 遮蔽・Channel A 300K Cα 弱拘束・Channel B 340K 低摩擦＋側鎖二面角 0.75×、1 回の軌道から全 6 現象の `probe40` を一括抽出）
- [model_t3m_v1.py](model_t3m_v1.py)：全重原子 3D EGNN＋適応ゲート＋対数 8 制御点平滑 ROD＋Stage 3 線形校正＋2 成分時間減衰コピュラ
- [train_t3m_v1.py](train_t3m_v1.py)：Probe-40 抽出・300 配列学習・`val` コピュラ適合・E05 評価・単一公開チェックポイント（`molcasta_t3m_v1.pt`）書き出し
- [predict_pdb.py](predict_pdb.py)：単一 PDB 構造から全 6 現象の確率＋4 状態遷移分布を出力するスタンドアロン CLI
- [smoke_test_t3m_v1.py](smoke_test_t3m_v1.py)：ローカル実機（`6d7y_A`、`max_d0_err = 0.000008 Å`、全 6 現象 forward/backward＋CLI 30.3 秒）検証済みスモークテスト
- [MolCasta_T3M_v1_Colab_300.ipynb](MolCasta_T3M_v1_Colab_300.ipynb) / [T3M_v1_6phen.zip](T3M_v1_6phen.zip)：既存 Drive 300 配列ベースキャッシュを再利用する Colab 本番学習ノートブック＆配布パッケージ
- [SHA256SUMS.txt](SHA256SUMS.txt)：SHA-256 ハッシュ一覧
