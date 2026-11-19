# Direct model executions: Muse iteration9 vs original R8

The exact Muse trial38 model was unavailable. Do not mistake this for a trial38 execution.
All individual evaluation rows and labels matched by atom pair, replica and time.

| Model | AUC | Brier | Log Loss | ECE |
|---|---:|---:|---:|---:|
| Muse_iteration9_RETRAINED | 0.928594 | 0.044220 | 0.145928 | 0.002578 |
| Original_R8_T3 | 0.902879 | 0.047944 | 0.163257 | 0.008169 |
| Original_R8_T0 | 0.901242 | 0.049134 | 0.165884 | 0.014133 |

Historical trial38: AUC .9293, Brier .0441, Log Loss .1454 (NOT executed).

The fully specified Muse iteration9 hyperparameters were obtained from code/colab_campaign/supervisor3.py.
