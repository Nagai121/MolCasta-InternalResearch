# Frozen T1I2006: real-MD 100–990 ns extrapolation

Successful action: https://github.com/Nagai121/MolCasta-InternalResearch/actions/runs/44894286629

## Protocol
The input history is the actual first 0–1ns; the reference structure is at 1ns, unchanged across all targets. T1I2006 is the original frozen 1ns-hydrogen-bond proxy classifier. The two matched sidecars (structure-only / structure plus 0–1ns history) were fitted **only** to eight ATLAS calibration proteins using **90ns** labels and were then held fixed during external evaluation.

The event is the pre-screened (>3.5Å and <=6Å at origin) donor–acceptor heavy-atom pair being within 3.5Å at the future target. The AUC/AUPRC scores are conditional on that candidate pool.

## Fs peptide — 8 × 500 ns trajectories, 421 candidate rows
| Horizon after 1 ns | AUC original | AUC static sidecar | AUC history sidecar | AUPRC original | AUPRC static | AUPRC history |
|---:|---:|---:|---:|---:|---:|---:|
| 100ns | 0.81573 | 0.80716 | 0.81450 | 0.43226 | 0.41598 | 0.46594 |
| 200ns | 0.83867 | 0.82551 | 0.82319 | 0.51338 | 0.47301 | 0.45843 |
| 300ns | 0.81550 | 0.81755 | 0.81639 | 0.45828 | 0.45147 | 0.44164 |
| 400ns | 0.80138 | 0.79408 | 0.79377 | 0.43386 | 0.40280 | 0.39052 |
| 490ns | 0.81893 | 0.82193 | 0.79877 | 0.38899 | 0.40202 | 0.39132 |

Source: https://figshare.com/articles/1030363
Eight replicas belong to **one peptide sequence**.

## FLuc fragment — 2 valid × 1 microsecond trajectories, 1,691 candidate rows
| Horizon after 1 ns | AUC original | AUC static sidecar | AUC history sidecar | AUPRC original | AUPRC static | AUPRC history |
|---:|---:|---:|---:|---:|---:|---:|
| 100ns | 0.85542 | 0.85029 | 0.86734 | 0.40116 | 0.39663 | 0.42639 |
| 200ns | 0.85930 | 0.85257 | 0.86506 | 0.42220 | 0.42574 | 0.43489 |
| 500ns | 0.83950 | 0.83459 | 0.84590 | 0.39301 | 0.38244 | 0.38734 |
| 750ns | 0.86202 | 0.86186 | 0.87112 | 0.44689 | 0.43636 | 0.46127 |
| 990ns | 0.84192 | 0.84272 | 0.84698 | 0.36505 | 0.37311 | 0.35661 |

Source: https://zenodo.org/records/20836784
The third replica was excluded because its time stamps were **not strictly increasing**; no ordering repair or relabeling was applied. The 300ns label was available for only one of the valid replicas, so that row is omitted here. Two replicas belong to **one protein sequence**.

## Interpretation
The frozen model's discrimination remains above random at 490ns in Fs and at 990ns in FLuc. This does not establish accurate prediction of individual realized trajectories; stable structural propensities can remain predictive. Direct extrapolation of the 90ns-trained history sidecar is mixed: it does **not** improve every long horizon and can reduce AUPRC. The source MD simulations have different conditions from ATLAS, so horizon extrapolation and domain shift are not experimentally separable here. Only two molecular systems were tested.

Actions artifacts include all per-candidate probabilities, full results by trajectory, and execution logs.
