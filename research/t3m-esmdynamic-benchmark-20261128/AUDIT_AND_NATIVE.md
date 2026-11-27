# 学習重複と原著指標の追跡結果

## 教師データの突き合わせ

Globusから取得した公式分割の train/val 全件を照合した。mdCATH は5,128/5,128のドメイン配列、RCSBは82,678/82,678のクラスタ代表配列。T3M側は225+28のcacheを使用。完全同一または一方に含まれる配列を検出する保守的な除外基準を、成績と独立に適用した。

| 候補 | mdCATH train/val | RCSB train/val | 判定 |
| --- | --- | --- | --- |
| BPTI | 完全一致・包含なし | 00000521と完全一致、00032685に包含 | 除外 |
| 1MIX | 1mixA01と同PDB・一致区間 | 00018706と一致区間 | 除外 |
| 6CRK | 完全一致・包含なし | 00010520と一致区間 | 除外 |
| Fs、5WFY、6BK4、6FC0、FLuc d4-80 | 完全一致・包含なし | 完全一致・包含なし | 継続評価候補 |

この検査で除外を確定できる。RCSBクラスタの全構成員とESM-2/ESMFoldの事前学習を照合していないため、継続候補の完全な未学習性は保証されない。BPTIの接触定義による順位逆転は同一ペアでの感度結果として再現するが、ESMDynamicの未知配列性能の裏付けには使用しない。

## 原著のラベルと評価窓

[paper_metrics_external.json](paper_metrics_external.json) は密な軌道のCα距離に対して、動的接触ラベル、占有率RMSE、閾値0.5のbalanced accuracy・precision・recall・F1、陽性の最近傍L1分布を算出した。ESMDynamicは全ペアとT3M候補交差集合の両方、T3Mは候補交差集合で6時点から構成した代替スコア。0–90 ns窓と0–490 ns窓を記録した。T3Mの代替スコアは6点間独立の仮定を持ち、密な軌跡の動的接触や連続時間占有率にネイティブ対応しない。

90 ns窓・共通候補で動的接触AUPRCは BPTI T3M 0.469 / ESMDynamic 0.536、Fs T3M 0.904 / ESMDynamic 0.863。占有率RMSEは BPTI T3M 0.191 / ESMDynamic 0.157、Fs T3M 0.203 / ESMDynamic 0.530。BPTIは学習配列重複、Fsは18候補という制約がある。

[mdCATH照合](mdcath_audit_all.json) · [RCSB代表配列照合](rcsb_exact_all.json) · [採点と原著指標のコード](paper_metrics.py)
