# Horizon-specific retraining: L127 vs recorded trial38 hyperparameters

ATLAS 1mix_A water-free HB formation, current-frame 118 features, 13 source proteins.

| Horizon (ns) | Test rows | Positive | L127 AUC | Trial38-config AUC | L127 Brier | Trial38-config Brier |
|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 597,868 | 35,539 | 0.942383 | 0.941932 | 0.038824 | 0.038868 |
| 0.2 | 594,692 | 36,554 | 0.938422 | 0.938153 | 0.040424 | 0.040468 |
| 0.5 | 594,692 | 38,011 | 0.932082 | 0.931583 | 0.042650 | 0.042794 |
| 1 | 591,546 | 38,993 | 0.929698 | 0.929178 | 0.043979 | 0.044086 |
| 2 | 585,302 | 39,990 | 0.924916 | 0.924926 | 0.046036 | 0.046065 |
| 5 | 566,615 | 40,430 | 0.921508 | 0.920999 | 0.048086 | 0.048158 |
| 10 | 535,795 | 39,006 | 0.917763 | 0.918193 | 0.049187 | 0.049182 |
| 20 | 473,461 | 34,795 | 0.916701 | 0.915961 | 0.049752 | 0.049984 |
| 50 | 285,088 | 21,338 | 0.907643 | 0.909299 | 0.051501 | 0.051542 |
| 90 | 34,254 | 2,724 | 0.892968 | 0.890964 | 0.056271 | 0.056607 |

Each horizon retrains its own models, unlike the fixed-1ns-checkpoint transfer experiment.
Trial38-config is retrained here using the same horizon-specific training population as L127; it is not the historic original unsaved estimator.
Future coordinates are used only to construct labels; no coordinate rollout is performed.
