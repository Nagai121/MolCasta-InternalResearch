# Same-row trial38 retrained checkpoint vs frozen R8 T3

Test: 1mix_A, hydrogen-bond formation, 1 ns, 591546 candidates.
All replica, time, atom-pair identities and labels: **exactly matched**.
Trial38 is the archived **retrained** checkpoint (original campaign model was not saved).

| Model | AUC | Brier | Log Loss | AUPRC |
|---|---:|---:|---:|---:|
| Trial38_recorded_config_RETRAINED_checkpoint | 0.92920659 | 0.04408719 | 0.14548360 | 0.47256987 |
| Original_R8_T3_frozen_prior_run | 0.90287919 | 0.04794403 | 0.16350867 | 0.37952278 |
| Muse_iteration9_RETRAINED_prior_run | 0.92859404 | 0.04422035 | 0.14592780 | 0.46976300 |

Trial38 historical AUC: 0.9293429188 (reference only).

Checkpoint SHA-256: `bff480dc45fc376067fc9ff8a377542780f3bd891b5bc671febf55700accc1db`.

Full row-level verification: trial38_vs_r8.json.

Prior R8 T3 and Muse iteration9 probabilities are the frozen outputs of GitHub Actions run 44568425238.
