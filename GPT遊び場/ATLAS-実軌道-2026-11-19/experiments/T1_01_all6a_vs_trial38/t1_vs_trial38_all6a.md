# T1_01 vs Muse trial38 — identical full 6 Angstrom candidate population

ATLAS 1mix_A, all three replicas, hydrogen-bond formation at 1 ns.
Candidate pairs are the **complete trial38 historical 3.5–6A unformed set**.
Exact identity checked: 591,546 rows, 38,993 positive labels.

| Model | AUC | AUPRC | Brier | Log Loss |
|---|---:|---:|---:|---:|
| Muse trial38 retrained | 0.929207 | 0.472570 | 0.044087 | 0.145484 |
| T1_01 / T1_A_shared | 0.906984 | 0.401708 | 0.047335 | 0.160590 |
| T1_01 / T1_B_symmetric | 0.906656 | 0.387590 | 0.047933 | 0.161462 |
| T1_01 / T1_C_deep | 0.906485 | 0.389698 | 0.047344 | 0.160784 |

T1 predictions are calculated on **all** candidate rows, without imputing zero to gate-discarded examples.
The candidate neighborhood itself is the full trial38 six-Angstrom graph rather than the previous R8 top-K-selected graph.
T1 checkpoints have NOT been retrained for this new evaluation distribution.
The original Muse trial38 campaign's model was not saved; this comparison uses the verified retrained checkpoint.
Cross-model difference in current-frame PBC handling is measured in the JSON audit.
