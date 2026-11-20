# T1_02 all-six-Angstrom relational learning vs Muse trial38

Strict 1mix_A 1 ns full set: **591,546 rows; 38,993 positives**.
Selected strictly from 2qt4_A validation: L31_relation, weight 0.3.

| Model | AUC | AUPRC | Brier | Log Loss |
|---|---:|---:|---:|---:|
| Muse trial38 retrained | 0.929207 | 0.472570 | 0.044087 | 0.145484 |
| L127 reference | 0.929698 | 0.474832 | 0.043979 | 0.145105 |
| T1_02_L31_relation_blend_0.3 | 0.929899 | 0.475572 | 0.043933 | 0.144967 |

T1_02's relational option graph includes all 6A current unformed candidates, not R8 top-K.
The model uses 118 origin-frame features + 24 graph relation descriptors.
The selected ensemble includes the saved L127 baseline plus a separately trained 13-protein relational LightGBM head.
T1_02 is an experimental GraphBoost ROD head, not a final mathematical ROD implementation.
The historical test protein 1mix_A was previously used during model development.
