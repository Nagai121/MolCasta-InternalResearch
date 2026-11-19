# Muse iteration 9 + original frozen R8 T3: three measured refinement rounds

Validation is 2qt4_A. All 591,546 1mix_A evaluation candidates match by atom pair, frame, replica and label.
The original Muse iteration9 output and original R8 T3 output are from the verified previous Actions run.

| Variant | Validation AUC | Test AUC | Test Brier | Test Log Loss | Test AUPRC |
|---|---:|---:|---:|---:|---:|
| original_iteration9 | 0.923667 | 0.928594 | 0.044220 | 0.145928 | 0.469763 |
| fixed_R8_blend | 0.926107 | 0.928667 | 0.044208 | 0.146029 | 0.468490 |
| calibration_control | 0.923467 | 0.928594 | 0.044235 | 0.145996 | 0.469763 |
| R8_crossfit_correction | 0.926879 | 0.927137 | 0.044696 | 0.147587 | 0.462938 |

Selected by validation: **R8_crossfit_correction**.

This is a combination/refinement experiment. It does not change the original R8 checkpoint.
The 1mix_A protein is not a blind independent test.
