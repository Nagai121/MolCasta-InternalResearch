# T1I2006 initial trajectory: 100-protein independent test

Data: 100 distinct held-out proteins, 300 ATLAS real-MD replicas; eight separate calibration proteins.
Origin: absolute 1ns. Observed history fixed to 0..1ns for every horizon.
Targets: absolute 2/6/11/31/51/91ns. Frozen original T1I2006 plus paired sidecars.
Phenomenon: donor-acceptor heavy atom contact proxy for H-bond formation (distance <=3.5 A).

| Horizon (ns) | N candidates | AUC T1I2006 | AUC static | AUC initial trajectory | AUPRC T1I2006 | AUPRC static | AUPRC initial trajectory | Proteins with AUC gain | Proteins with AUPRC gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 163074 | 0.92750 | 0.92340 | 0.93487 | 0.49292 | 0.45908 | 0.52930 | 94/100 | 95/100 |
| 5 | 163074 | 0.91524 | 0.91162 | 0.92317 | 0.47385 | 0.45746 | 0.50890 | 93/100 | 93/100 |
| 10 | 163074 | 0.91061 | 0.90698 | 0.91750 | 0.46910 | 0.45050 | 0.48814 | 93/100 | 94/100 |
| 30 | 163074 | 0.90532 | 0.90297 | 0.91297 | 0.46744 | 0.44922 | 0.48552 | 90/100 | 85/100 |
| 50 | 163074 | 0.90330 | 0.90172 | 0.91012 | 0.45892 | 0.44701 | 0.48246 | 88/100 | 90/100 |
| 90 | 163074 | 0.90050 | 0.89875 | 0.90603 | 0.45449 | 0.44181 | 0.46827 | 83/100 | 78/100 |

Confidence intervals are paired, protein-level 3000-replicate bootstrap estimates on macro gains.
Detailed per-protein results and all raw candidate predictions are provided in JSON/NPZ.
