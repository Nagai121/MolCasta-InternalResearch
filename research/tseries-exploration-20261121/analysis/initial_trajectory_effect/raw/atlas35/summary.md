# T1I2006 / initial trajectory 35-protein evaluation

Model: frozen original T1I2006 plus paired sidecars; 35 held-out proteins × 3 replicas.
All history windows are fixed to absolute 0-1ns; prediction reference t=1ns.
Targets are absolute times 2, 6, 11, 31, 51, and 91ns.
HB proxy only, because T1I2006 is a hydrogen-bond model.

| Horizon (ns) | AUC T1I2006 | AUC static sidecar | AUC history sidecar | AUPRC T1I2006 | AUPRC static sidecar | AUPRC history sidecar |
|---|---:|---:|---:|---:|---:|---:|
|1 | 0.92757 | 0.92289 | 0.93426 | 0.48616 | 0.45462 | 0.52657 |
|5 | 0.92018 | 0.91628 | 0.92685 | 0.48503 | 0.46499 | 0.51662 |
|10 | 0.91474 | 0.91026 | 0.92025 | 0.48018 | 0.45796 | 0.49841 |
|30 | 0.90795 | 0.90592 | 0.91463 | 0.47797 | 0.45882 | 0.48798 |
|50 | 0.90443 | 0.90364 | 0.91050 | 0.45953 | 0.45057 | 0.48331 |
|90 | 0.90011 | 0.89757 | 0.90402 | 0.45704 | 0.44208 | 0.46230 |
