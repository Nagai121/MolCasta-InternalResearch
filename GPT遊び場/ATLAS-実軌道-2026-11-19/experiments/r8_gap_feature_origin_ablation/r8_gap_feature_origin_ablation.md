# R8 vs campaign accuracy: 4-protein controlled feature and origin audit

All models below use the same 1mix_A HB formation 1ns evaluation rows (591,546).
Training proteins: same four as R8. HGB parameters fixed across arms.

| Features | Training origins per replica | Cap/protein | AUC | Brier | Log Loss |
|---|---|---:|---:|---:|---:|
| base14 | original_4 | 40,000 | 0.90976 | 0.04884 | 0.17112 |
| base_plus_rich | original_4 | 40,000 | 0.91497 | 0.04925 | 0.17561 |
| base14 | uniform_plus_original | 40,000 | 0.91615 | 0.04648 | 0.15562 |
| base_plus_rich | uniform_plus_original | 40,000 | 0.92092 | 0.04622 | 0.15365 |
| rich104 | uniform_plus_original | 40,000 | 0.92043 | 0.04627 | 0.15380 |
| base_plus_rich | uniform_plus_original | 80,000 | 0.92348 | 0.04554 | 0.15069 |

## Controlled AUC differences

- features_at_original_4_origins_rich_minus_base: +0.005207
- features_at_broader_origins_rich_minus_base: +0.004778
- more_origins_with_base14: +0.006389
- more_origins_with_rich118: +0.005959
- cap_80k_minus_40k_with_rich118: +0.002559
- old_R8_T3_auc: +0.902879
- old_R8_CatBoost_auc: +0.906122
- reported_campaign_GBM_13protein_auc: +0.929300
- remaining_gap_from_4_protein_rich118_40k_to_13_protein_reported: +0.008376

## Limits

- The old R8 CatBoost and ROD checkpoints used shared training over three phenomena and five horizons; the new GBMs are HB-formation 1ns specialists, so comparisons to R8 involve more than features alone.
- The new training-origin ablation uses selected time origins for the same four proteins; it is not the 13-protein test.
- The old campaign iteration 38 used a separately tuned classifier; the new fixed HGB configuration is not necessarily its exact hyperparameters.
- Some original campaign train labels had scalar-box distortions, but the evaluation 1mix_A is unaffected under the earlier audit; a separate corrected-data training test is still needed.
- All evaluation rows are correlated by protein, replica and time.
- This is an ablation study and does not choose MolCasta's design.
