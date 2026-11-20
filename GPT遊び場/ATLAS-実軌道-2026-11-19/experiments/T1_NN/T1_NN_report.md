# T1_NN: full-option next-generation ROD experiment

Original frozen R8 gate and R8 T3/CatBoost compare on the *same* candidate graphs.
Model selection uses only the 2qt4_A validation protein. 1mix_A is development test.

| Variant | Validation macro AUC | Test macro AUC | Parameters |
|---|---:|---:|---:|
| T1_A_shared | 0.945069 | 0.890096 | 155,719 |
| T1_B_symmetric | 0.946454 | 0.889489 | 212,167 |
| T1_C_deep | 0.945002 | 0.888620 | 343,691 |

Selected model: **T1_B_symmetric**.

| Phenomenon and time | T1_NN test AUC | Original R8 T3 AUC | CatBoost AUC |
|---|---:|---:|---:|
| contact_0.1ns | 0.823775 | 0.812050 | 0.813574 |
| contact_10ns | 0.784312 | 0.765968 | 0.765880 |
| contact_1ns | 0.802407 | 0.787621 | 0.788085 |
| contact_50ns | 0.769968 | 0.748371 | 0.745065 |
| contact_90ns | 0.760796 | 0.741311 | 0.736465 |
| hb_0.1ns | 0.968153 | 0.965171 | 0.966408 |
| hb_10ns | 0.927695 | 0.915201 | 0.913154 |
| hb_1ns | 0.952059 | 0.942366 | 0.935497 |
| hb_50ns | 0.920359 | 0.908774 | 0.912355 |
| hb_90ns | 0.914177 | 0.902472 | 0.903543 |
| salt_0.1ns | 0.987985 | 0.987564 | 0.987015 |
| salt_10ns | 0.949695 | 0.940002 | 0.924263 |
| salt_1ns | 0.957507 | 0.957295 | 0.929168 |
| salt_50ns | 0.923821 | 0.923364 | 0.909536 |
| salt_90ns | 0.899627 | 0.895884 | 0.876878 |

**Important:** metrics above are conditional on retained candidates; candidate recovery is included in JSON.

This experimental T1_NN does not decide the final ROD mathematics or production architecture.
