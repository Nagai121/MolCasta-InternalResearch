# Three real T1_02 improvement rounds compared on exact 591546 test candidates

Selected family/ensemble and weights in every round using only held-out 2qt4_A.
The target 1mix_A is an established developmental benchmark, not a clean blind test.

| Candidate | Holdout-validation AUC | 1mix_A AUC | AUPRC | Brier | Log Loss |
|---|---:|---:|---:|---:|---:|
| Muse trial38 |  | 0.929207 | 0.472570 | 0.044087 | 0.145484 |
| Original L127 |  | 0.929698 | 0.474832 | 0.043979 | 0.145105 |
| Starting T1_02 |  | 0.929899 | 0.475572 | 0.043933 | 0.144967 |
| Loop 1 | 0.925479 | 0.929872 | 0.475083 | 0.043934 | 0.145037 |
| Loop 2 | 0.925491 | 0.929860 | 0.475210 | 0.043934 | 0.145045 |
| Loop 3 | 0.925485 | 0.929922 | 0.475413 | 0.043918 | 0.145010 |

Best refinement according to heldout 2qt4_A: loop_2.
Each loop has full 1mix_A probabilities, trained checkpoint(s), and identity checks.
These three rounds retain the full 3.5–6A initially-unformed candidate set and report every loop, including failed improvements.
This is a T1_02 GraphBoost ROD experimental refinement, not a complete formal ROD mathematics decision.
