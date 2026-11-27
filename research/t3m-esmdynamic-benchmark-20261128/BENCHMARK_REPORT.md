# MolCasta T3M-v1 と ESMDynamic v2.0 の実モデル比較

## 結論

T3M-v1は、自身の対象である最小重原子距離4.5 Åの接触形成で、ESMDynamicの占有率を使った時点別変換に対し、評価可能な全6配列でAUPRCが高かった。Cα距離8 Åの接触解離ではESMDynamicが7配列中6配列で高かった。両モデルのどちらか一方が接触予測全般で優位という結果にはならなかった。

学習済みの両モデル本体で推論を実施した。共通の観測起点、候補ペアおよびラベルで照合し、評価先の追加学習・較正は実施しなかった。各配列内で1、5、10、30、50、90 nsの評価可能時点を平均し、その後配列を等重みで平均した。主結果のESMDynamicは320 Kの占有率と速度クラスを併用する二状態CTMC、最長速度クラスの代表持続600 ns。

| ラベル | 事象 | 配列数 | T3M AUPRC | ESM AUPRC | T3M−ESM | 配列ブートストラップ95%区間 | 符号検定 p / Holm p |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| 最小重原子距離 ≤4.5 Å | 形成 | 6 | 0.541 | 0.244 | +0.297 | [0.179, 0.441] | 0.031 / 0.125 |
| 最小重原子距離 ≤4.5 Å | 解離 | 7 | 0.624 | 0.486 | +0.138 | [0.043, 0.217] | 0.453 / 0.906 |
| Cα距離 <8 Å | 形成 | 7 | 0.270 | 0.307 | −0.037 | [−0.191, 0.100] | 1.000 / 1.000 |
| Cα距離 <8 Å | 解離 | 7 | 0.488 | 0.600 | −0.112 | [−0.183, −0.031] | 0.125 / 0.375 |

全4比較の多重性を調整すると5%水準に達した項目はない。再標本化は配列単位で、残基ペアや同じ軌道内の時点を独立検体とはしない。区間は少数配列での記述的な推定。[主比較の全指標](panel_summary_near_duplicate_excluded.json) にAUPRC、AUROC、Brier、Log Loss、ECE、比較の全符号と変換別の結果を収録。速度クラスのみの変換は主比較よりESMDynamicに不利になるため、結論の根拠には使わなかった。占有率のみと、速度クラスの不確実性を積分するCTMCも併記した。

## 選抜とリークの監査

教師データに完全一致・包含または80%以上のグローバル一致が見つかったBPTI、1MIX、6CRK、3BRIを主比較から外した。BPTIはRCSB教師代表と完全一致、1MIXはmdCATH同一PDBのドメインが一致、6CRKはRCSB代表と98.6%一致、3BRIはRCSB代表と98.9%、mdCATHと94.4%、T3M教師と84.3%一致。3BRIは完全一致だけの検査では見逃される。基盤モデルの事前学習とRCSB各クラスタの全構成員は監査範囲外。

主比較の残り7配列は、3x38_B、4jqu_B、5wfy_A、6bk4_A、6fc0_B、FLuc d4-80、Fs。グローバル整列列ベースでどちらかの監督データと30%以上のものも除外した厳格な感度分析は4配列。AUPRC差は重原子形成 +0.308、重原子解離 +0.162、Cα形成 −0.002、Cα解離 −0.097で、方向は主比較と一致した。FLucにはRCSBに47%のグローバル一致をもつ短い部分配列があるので、990 nsの結果をこの厳格パネルに混ぜていない。

- [完全一致・包含](official_exact_audit_full.json)
- [RCSBグローバル整列](rcsb_alignment_audit.json) と [追加3配列の両コーパス整列](official_alignment_audit_new.json)
- [mdCATHグローバル整列](mdcath_audit_all.json)
- T3M教師との整列 [ATLAS](molcasta_split_audit_atlas.json)、[Fs・BPTI](molcasta_split_audit_smoke.json)、[FLuc](molcasta_split_audit_long.json)
- [30%未満の感度分析](panel_summary_global30_subset.json)、[完全一致のみ除外した8配列の感度分析](panel_summary_eight.json)

## 外部長時間と原著指標

FLuc d4-80の990 ns先では、形成・解離のAUPRCは重原子でT3M 0.352 / 0.612、ESMDynamic 0.112 / 0.517、CαでT3M 0.244 / 0.448、ESMDynamic 0.142 / 0.561。T3Mは90 ns出力を固定。ESMDynamicの占有率付きCTMCは990 nsで事実上占有率に緩和していた。どちらも990 ns固有の候補順位を学習したのでない。Fsの490 nsと、重複が判明したBPTIの結果も全て公開する。

原著の7.5/8.5 Å動的接触ラベルを90 nsまでの密なフレームから再作成した。主比較7配列の共通候補で、T3M六時点独立近似対ESMDynamic動的接触ヘッドのマクロAUPRCは0.678対0.645。balanced accuracyは0.685対0.591。占有率RMSEはT3M六時点の平均近似0.212対ESMDynamicのネイティブ占有率0.268。T3Mの代理出力には独立仮定・時点間の抜け・重原子とCαの閾値差がある。ESMDynamicの全ペアと共通候補の双方について、L1距離による空間分解能、適合率、再現率、F1も記録した。

- 対比較 [ATLAS](paired_atlas.json)、[FLuc](paired_fluc.json)、[Fs・BPTI](paired_smoke_metrics.json)
- 原著指標 [ATLAS](paper_metrics_atlas.json)、[FLuc](paper_metrics_fluc.json)、[Fs・BPTI](paper_metrics_external.json)
- 生の推論とラベル [esm_expanded](esm_expanded)、[atlas](atlas)、[long](long)、[esm_smoke](esm_smoke)、[smoke](smoke)

## 実行資源

同じ21残基のFsをRTX 4060 Tiで計時。T3Mは22.85秒（構造0.06、標準OpenCLデュアルプローブ22.32、PyTorch forward 0.28）、ESMDynamicは冷起動CLI 34.94秒、ロード済み推論7.20秒。T3MのPyTorchピークは20.9 MBでOpenMMを含まない。ESMDynamicのPyTorchアロケーターピークは8.86 GB（WDDMで報告された割当、物理VRAMと別）、CPU RSSピークは17.72 GB。206残基のGPU試行は飽和が続いたうえ学習重複を確認したため中断した。追加パネルは同じ重み・演算をCPUで実行し、54～205残基のforwardは14.2～144.1秒。T3MのFLucはプローブ69.61秒、forward 0.30秒、合計70.64秒。CPUとGPUの異なる条件の時間を同列の速度差には用いない。

重みはT3M 5.09 MB、ESMDynamicヘッド383.73 MB、ESM-2とESMFoldを含むチェックポイント合計8.83 GB。教師分割はT3M 225学習/28検証、ESMDynamic mdCATH 4,858/270ドメイン、RCSB 78,326/4,352クラスタ。単位の違いがある。[小規模実行の環境明細](PAIRED_SMOKE.md) · [資源計測](esm_gpu_timing.jsonl) · [CPUバッチ計測](esm_expanded_timing.jsonl)

[原著](https://doi.org/10.1038/s41467-026-76361-2) · [ESMDynamic v2.0公式実装](https://github.com/ShuklaGroup/esmdynamic/tree/v2.0) · [公式重みと分割](https://doi.org/10.13012/B2IDB-3773897_V2)
