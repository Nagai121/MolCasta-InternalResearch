# R8 accuracy gap: 4-vs-13-protein diversity and sample-size experiment

All evaluation uses the exact original 591546 Muse 1mix_A HB-formation 1ns rows.
Fixed HGB hyperparameters. Input representation base14+rich104 except one base-only arm.

| Arm | Source proteins | Features | N training | AUC | Brier | Log Loss |
|---|---:|---|---:|---:|---:|---:|
| 4_proteins_40k | 4 | base_plus_rich | 160,000 | 0.92092 | 0.04622 | 0.15365 |
| 13_proteins_equal_volume | 13 | base_plus_rich | 159,991 | 0.92382 | 0.04515 | 0.15016 |
| 13_proteins_40k | 13 | base_plus_rich | 520,000 | 0.92717 | 0.04452 | 0.14714 |
| 13_proteins_base14 | 13 | base14 | 520,000 | 0.92133 | 0.04551 | 0.15130 |

## Measured differences

- data_diversity_13_equal_volume_minus_4_proteins: +0.002892
- sample_count_13_40k_minus_13_equal_volume: +0.003351
- rich_features_13_proteins_minus_base14: +0.005840
- old_R8_T3: +0.902879
- old_R8_CatBoost: +0.906122
- old_Muse_GBM_iter38: +0.929300

## Limits

- The R8 T3 is a neural relational model; a separate R8 CatBoost baseline controls much, but not all, model differences.
- The original Muse trial 38 used independently tuned HGB hyperparameters; compare our four new arms internally.
- The campaign's scalar x-box distance label bug may affect some of the 13 training proteins; the test 1mix_A remains unchanged.
- Equal total row cap distributes data evenly across all 13 proteins but is not identical to four-protein sampling geometry.
- Training-origin subsampling is uniform along each full ATLAS trajectory and documented; the original campaign had more origin frames.
- No independent pristine test protein is introduced.
