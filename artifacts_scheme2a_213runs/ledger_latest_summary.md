# Exact Factual Ledger of 213 / 213 Completed Scheme-2A Runs (Finalized 2026-12-26 CST)

## 1. All-7-Dataset Label-Prior & Sample-Size Skew Statistics (From Exact Train `class_counts_by_client`)

| Dataset | Role | Completed Runs | Mean Silo-vs-Global Label JS Divergence (bits) | Zero-Count (Missing) Silo-Class Cells (%) | Max/Min Silo Sample Ratio |
|---|---|---:|---:|---:|---:|
| `officecaltech10` | Development (`VAL`, 100% COMPLETE) | `33 / 33` | `0.0074` | `0.0%` | `7.27x` |
| `pacs` | Development (`VAL`, 100% COMPLETE) | `33 / 33` | `0.0267` | `0.0%` | `2.36x` |
| `camelyon17` | Development (`VAL`, 100% COMPLETE) | `33 / 33` | `0.0000` | `0.0%` | `1.00x` |
| `fedisic2019` | Development (`VAL`, 100% COMPLETE) | `33 / 33` | `0.0994` | `18.8%` | `28.42x` |
| `domainnet10` | Development (`VAL`, 100% COMPLETE) | `33 / 33` | `0.0084` | `0.0%` | `2.29x` |
| `nicopp` | Blind Confirmation (`val_rnd` only) | `24 / 24` | `0.0222` | `0.0%` | `2.24x` |
| `terraincognita` | Blind Confirmation (`val_rnd` only) | `24 / 24` | `0.1540` | `0.0%` | `2.43x` |

## Dataset: `officecaltech10` (`33 / 33` completed runs) (`VAL` ONLY; `TEST` permanently sealed)

| Arm | Seeds | Per-Seed Best VAL (%) | Mean ± Std Best (%) | Mean Last-20 (%) | Mean R100 (%) | Mean BalAcc (%) | Mean F1 (%) | Worst-Silo W1 (%) | Worst-Mean-Silo W2 (%) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `A_shared_bn` | 3 | s45:87.78, s46:89.17, s47:86.49 | **87.81 ± 1.34** | 85.12 | 85.64 | 87.76 | 87.05 | 80.13 | 80.83 |
| `B_private_bn` | 3 | s45:92.37, s46:92.99, s47:93.43 | **92.93 ± 0.53** | 91.87 | 92.36 | 92.77 | 92.90 | 82.30 | 82.30 |
| `C_private_bn_mpcr` | 3 | s45:89.93, s46:91.45, s47:89.93 | **90.44 ± 0.87** | 89.27 | 89.31 | 90.56 | 90.68 | 82.60 | 82.60 |
| `D_fedper` | 3 | s45:92.29, s46:89.75, s47:91.38 | **91.14 ± 1.28** | 89.82 | 89.49 | 91.27 | 91.22 | 83.19 | 83.19 |
| `E_fedper_mpcr` | 3 | s45:93.04, s46:92.82, s47:89.93 | **91.93 ± 1.73** | 90.52 | 90.70 | 91.86 | 91.79 | 84.37 | 84.37 |
| `F_ccs_uniform` | 3 | s45:91.76, s46:91.06, s47:89.93 | **90.92 ± 0.92** | 89.63 | 89.07 | 90.94 | 90.95 | 82.89 | 82.89 |
| `G_ccs_classwise` | 3 | s45:92.37, s46:91.29, s47:91.54 | **91.74 ± 0.57** | 90.45 | 90.39 | 91.70 | 91.74 | 82.89 | 82.89 |
| `H_fedbn_fedprox` | 3 | s45:91.06, s46:91.93, s47:91.20 | **91.40 ± 0.47** | 90.61 | 90.62 | 91.33 | 91.53 | 81.12 | 81.12 |
| `I_feds3a_core` | 3 | s45:92.15, s46:91.54, s47:91.89 | **91.86 ± 0.31** | 90.14 | 90.55 | 91.63 | 91.84 | 81.71 | 81.71 |
| `J_feds3a_dv` | 3 | s45:92.77, s46:92.77, s47:90.50 | **92.02 ± 1.31** | 90.45 | 89.84 | 92.14 | 92.20 | 84.66 | 84.66 |
| `K_feds3a_dv_h` | 3 | s45:91.93, s46:92.82, s47:89.84 | **91.53 ± 1.53** | 89.84 | 89.88 | 91.53 | 91.63 | 82.01 | 82.01 |

### `officecaltech10` Per-Silo Best VAL Breakdown (Mean across completed seeds)

| Arm | Seeds | `amazon` | `caltech` | `dslr` | `webcam` |
|---|---:|---:|---:|---:|---:|
| `A_shared_bn` | 3 | 89.47 | 80.83 | 97.62 | 83.33 |
| `B_private_bn` | 3 | 90.53 | 82.30 | 100.00 | 98.89 |
| `C_private_bn_mpcr` | 3 | 89.47 | 82.60 | 95.24 | 94.44 |
| `D_fedper` | 3 | 89.47 | 83.19 | 95.24 | 96.67 |
| `E_fedper_mpcr` | 3 | 90.18 | 84.37 | 97.62 | 95.56 |
| `F_ccs_uniform` | 3 | 89.82 | 82.89 | 97.62 | 93.33 |
| `G_ccs_classwise` | 3 | 90.88 | 82.89 | 97.62 | 95.56 |
| `H_fedbn_fedprox` | 3 | 90.18 | 81.12 | 97.62 | 96.67 |
| `I_feds3a_core` | 3 | 90.18 | 81.71 | 100.00 | 95.56 |
| `J_feds3a_dv` | 3 | 89.12 | 84.66 | 97.62 | 96.67 |
| `K_feds3a_dv_h` | 3 | 89.82 | 82.01 | 97.62 | 96.67 |

### `officecaltech10` Exact In-Sample `1.0x` Candidate Regret & `Algorithm 1` Diagnostic Summary (3-Seed Mean)

- Feasible set wrt `D_fedper` (`|F_D| = 5`): `['B_private_bn', 'D_fedper', 'E_fedper_mpcr', 'G_ccs_classwise', 'H_fedbn_fedprox']` -> **Pre-locked `Algorithm 1` choice**: `B_private_bn` (`Macro=92.93%`, `MaxRegret=2.06 pp`, `W2=82.30%`)
- Sensitivity wrt `B_private_bn` anchor (`|F_B| = 1`): `B_private_bn` (`Macro=92.93%`, `MaxRegret=2.06 pp`, `W2=82.30%`); Unconstrained minimax-regret winner: `B_private_bn` (`Macro=92.93%`, `MaxRegret=2.06 pp`, `W2=82.30%`).

### `officecaltech10` RQ3 Single-Checkpoint Head-Removal vs Retraining (`J` vs `K`) — Per-Seed Exact Values

- Seed 45: `cos(r_spatial, r_head) = -0.4188`, `single_ckpt(head_on - head_off) = +0.00 pp` (`on=91.93%, off=91.93%`), retrained `K - J`: `Best=-0.84 pp`, `Last20=-0.30 pp`, `BalAcc=-1.05 pp`, `F1=-1.07 pp`, `Worst=-4.42 pp`.
- Seed 46: `cos(r_spatial, r_head) = -0.4827`, `single_ckpt(head_on - head_off) = +0.83 pp` (`on=92.82%, off=91.98%`), retrained `K - J`: `Best=+0.04 pp`, `Last20=-0.76 pp`, `BalAcc=-0.03 pp`, `F1=+0.04 pp`, `Worst=-0.88 pp`.
- Seed 47: `cos(r_spatial, r_head) = -0.5209`, `single_ckpt(head_on - head_off) = +1.05 pp` (`on=89.84%, off=88.79%`), retrained `K - J`: `Best=-0.66 pp`, `Last20=-0.76 pp`, `BalAcc=-0.74 pp`, `F1=-0.68 pp`, `Worst=-2.65 pp`.

## Dataset: `pacs` (`33 / 33` completed runs) (`VAL` ONLY; `TEST` permanently sealed)

| Arm | Seeds | Per-Seed Best VAL (%) | Mean ± Std Best (%) | Mean Last-20 (%) | Mean R100 (%) | Mean BalAcc (%) | Mean F1 (%) | Worst-Silo W1 (%) | Worst-Mean-Silo W2 (%) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `A_shared_bn` | 3 | s45:79.07, s46:79.10, s47:77.35 | **78.51 ± 1.00** | 77.70 | 77.48 | 78.09 | 78.18 | 62.07 | 62.07 |
| `B_private_bn` | 3 | s45:88.03, s46:88.00, s47:87.51 | **87.85 ± 0.29** | 87.17 | 87.42 | 87.61 | 87.76 | 76.19 | 76.19 |
| `C_private_bn_mpcr` | 3 | s45:88.59, s46:87.85, s47:87.86 | **88.10 ± 0.42** | 87.31 | 87.40 | 87.85 | 88.07 | 75.70 | 75.70 |
| `D_fedper` | 3 | s45:87.55, s46:87.90, s47:87.67 | **87.71 ± 0.18** | 87.14 | 87.18 | 87.39 | 87.64 | 75.21 | 75.21 |
| `E_fedper_mpcr` | 3 | s45:87.73, s46:87.77, s47:88.00 | **87.83 ± 0.14** | 87.05 | 87.45 | 87.77 | 87.97 | 75.70 | 75.70 |
| `F_ccs_uniform` | 3 | s45:87.99, s46:87.96, s47:88.79 | **88.25 ± 0.47** | 87.46 | 87.78 | 87.91 | 87.90 | 77.34 | 77.34 |
| `G_ccs_classwise` | 3 | s45:88.28, s46:88.21, s47:88.27 | **88.26 ± 0.04** | 87.65 | 87.68 | 88.24 | 88.49 | 74.71 | 74.71 |
| `H_fedbn_fedprox` | 3 | s45:88.07, s46:87.01, s47:87.84 | **87.64 ± 0.56** | 86.94 | 87.42 | 87.17 | 87.33 | 76.85 | 76.85 |
| `I_feds3a_core` | 3 | s45:89.00, s46:89.70, s47:88.72 | **89.14 ± 0.50** | 88.40 | 88.52 | 89.20 | 89.22 | 78.98 | 78.98 |
| `J_feds3a_dv` | 3 | s45:89.45, s46:88.19, s47:88.34 | **88.66 ± 0.69** | 87.91 | 88.26 | 88.50 | 88.62 | 78.33 | 78.33 |
| `K_feds3a_dv_h` | 3 | s45:88.77, s46:88.22, s47:87.52 | **88.17 ± 0.63** | 87.41 | 87.63 | 87.92 | 88.13 | 77.50 | 77.50 |

### `pacs` Per-Silo Best VAL Breakdown (Mean across completed seeds)

| Arm | Seeds | `art_painting` | `cartoon` | `photo` | `sketch` |
|---|---:|---:|---:|---:|---:|
| `A_shared_bn` | 3 | 62.07 | 82.48 | 80.84 | 88.63 |
| `B_private_bn` | 3 | 76.19 | 91.74 | 90.42 | 93.04 |
| `C_private_bn_mpcr` | 3 | 75.70 | 90.17 | 92.81 | 93.72 |
| `D_fedper` | 3 | 75.21 | 90.74 | 91.42 | 93.47 |
| `E_fedper_mpcr` | 3 | 75.70 | 89.32 | 93.01 | 93.30 |
| `F_ccs_uniform` | 3 | 77.34 | 90.31 | 91.02 | 94.32 |
| `G_ccs_classwise` | 3 | 74.71 | 91.31 | 93.61 | 93.38 |
| `H_fedbn_fedprox` | 3 | 76.85 | 89.89 | 90.02 | 93.81 |
| `I_feds3a_core` | 3 | 78.98 | 91.03 | 92.81 | 93.72 |
| `J_feds3a_dv` | 3 | 78.33 | 90.74 | 92.02 | 93.55 |
| `K_feds3a_dv_h` | 3 | 77.50 | 90.60 | 91.02 | 93.55 |

### `pacs` Exact In-Sample `1.0x` Candidate Regret & `Algorithm 1` Diagnostic Summary (3-Seed Mean)

- Feasible set wrt `D_fedper` (`|F_D| = 6`): `['B_private_bn', 'C_private_bn_mpcr', 'D_fedper', 'E_fedper_mpcr', 'F_ccs_uniform', 'G_ccs_classwise']` -> **Pre-locked `Algorithm 1` choice**: `C_private_bn_mpcr` (`Macro=88.10%`, `MaxRegret=1.64 pp`, `W2=75.70%`)
- Sensitivity wrt `B_private_bn` anchor (`|F_B| = 4`): `C_private_bn_mpcr` (`Macro=88.10%`, `MaxRegret=1.64 pp`, `W2=75.70%`); Unconstrained minimax-regret winner: `C_private_bn_mpcr` (`Macro=88.10%`, `MaxRegret=1.64 pp`, `W2=75.70%`).

### `pacs` RQ3 Single-Checkpoint Head-Removal vs Retraining (`J` vs `K`) — Per-Seed Exact Values

- Seed 45: `cos(r_spatial, r_head) = -0.6262`, `single_ckpt(head_on - head_off) = +0.54 pp` (`on=88.77%, off=88.23%`), retrained `K - J`: `Best=-0.68 pp`, `Last20=-0.49 pp`, `BalAcc=-0.61 pp`, `F1=-0.67 pp`, `Worst=-2.46 pp`.
- Seed 46: `cos(r_spatial, r_head) = -0.6449`, `single_ckpt(head_on - head_off) = +0.24 pp` (`on=88.22%, off=87.98%`), retrained `K - J`: `Best=+0.03 pp`, `Last20=+0.13 pp`, `BalAcc=+0.01 pp`, `F1=+0.09 pp`, `Worst=-0.99 pp`.
- Seed 47: `cos(r_spatial, r_head) = -0.6104`, `single_ckpt(head_on - head_off) = +0.14 pp` (`on=87.52%, off=87.38%`), retrained `K - J`: `Best=-0.82 pp`, `Last20=-1.14 pp`, `BalAcc=-1.13 pp`, `F1=-0.88 pp`, `Worst=+0.99 pp`.

## Dataset: `camelyon17` (`33 / 33` completed runs) (`VAL` ONLY; `TEST` permanently sealed)

| Arm | Seeds | Per-Seed Best VAL (%) | Mean ± Std Best (%) | Mean Last-20 (%) | Mean R100 (%) | Mean BalAcc (%) | Mean F1 (%) | Worst-Silo W1 (%) | Worst-Mean-Silo W2 (%) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `A_shared_bn` | 3 | s45:82.67, s46:84.40, s47:83.90 | **83.66 ± 0.89** | 82.10 | 83.52 | 82.50 | 82.14 | 71.00 | 71.72 |
| `B_private_bn` | 3 | s45:93.07, s46:93.47, s47:93.40 | **93.31 ± 0.21** | 92.45 | 93.13 | 92.78 | 92.92 | 87.72 | 87.72 |
| `C_private_bn_mpcr` | 3 | s45:93.60, s46:93.83, s47:93.70 | **93.71 ± 0.12** | 92.79 | 93.31 | 93.42 | 93.41 | 87.56 | 87.56 |
| `D_fedper` | 3 | s45:92.93, s46:93.13, s47:93.63 | **93.23 ± 0.36** | 92.16 | 92.93 | 92.72 | 92.84 | 86.50 | 86.50 |
| `E_fedper_mpcr` | 3 | s45:92.93, s46:93.60, s47:93.60 | **93.38 ± 0.38** | 92.48 | 93.13 | 92.92 | 93.00 | 87.00 | 87.00 |
| `F_ccs_uniform` | 3 | s45:93.27, s46:93.30, s47:93.67 | **93.41 ± 0.22** | 92.75 | 93.22 | 92.97 | 93.06 | 87.67 | 87.67 |
| `G_ccs_classwise` | 3 | s45:93.27, s46:93.30, s47:93.67 | **93.41 ± 0.22** | 92.75 | 93.22 | 92.97 | 93.06 | 87.67 | 87.67 |
| `H_fedbn_fedprox` | 3 | s45:92.70, s46:92.97, s47:91.63 | **92.43 ± 0.71** | 90.57 | 92.32 | 92.14 | 92.07 | 83.33 | 83.33 |
| `I_feds3a_core` | 3 | s45:92.70, s46:93.47, s47:93.57 | **93.24 ± 0.47** | 92.15 | 92.99 | 92.76 | 92.86 | 87.78 | 87.78 |
| `J_feds3a_dv` | 3 | s45:93.17, s46:93.07, s47:93.57 | **93.27 ± 0.26** | 92.00 | 92.80 | 92.85 | 92.90 | 86.78 | 86.78 |
| `K_feds3a_dv_h` | 3 | s45:93.03, s46:93.13, s47:93.03 | **93.07 ± 0.06** | 91.96 | 92.68 | 92.70 | 92.69 | 86.11 | 86.11 |

### `camelyon17` Per-Silo Best VAL Breakdown (Mean across completed seeds)

| Arm | Seeds | `hospital_0` | `hospital_1` | `hospital_2` | `hospital_3` | `hospital_4` |
|---|---:|---:|---:|---:|---:|---:|
| `A_shared_bn` | 3 | 71.72 | 84.44 | 76.28 | 89.22 | 96.61 |
| `B_private_bn` | 3 | 87.72 | 89.22 | 94.72 | 97.50 | 97.39 |
| `C_private_bn_mpcr` | 3 | 87.56 | 90.61 | 94.61 | 98.17 | 97.61 |
| `D_fedper` | 3 | 86.50 | 89.61 | 95.06 | 97.94 | 97.06 |
| `E_fedper_mpcr` | 3 | 87.00 | 89.83 | 95.06 | 97.72 | 97.28 |
| `F_ccs_uniform` | 3 | 87.67 | 89.72 | 94.83 | 97.17 | 97.67 |
| `G_ccs_classwise` | 3 | 87.67 | 89.72 | 94.83 | 97.17 | 97.67 |
| `H_fedbn_fedprox` | 3 | 83.33 | 90.06 | 94.61 | 97.44 | 96.72 |
| `I_feds3a_core` | 3 | 87.78 | 89.28 | 94.78 | 97.17 | 97.22 |
| `J_feds3a_dv` | 3 | 86.78 | 89.61 | 94.67 | 98.00 | 97.28 |
| `K_feds3a_dv_h` | 3 | 86.11 | 89.28 | 95.17 | 97.72 | 97.06 |

### `camelyon17` Exact In-Sample `1.0x` Candidate Regret & `Algorithm 1` Diagnostic Summary (3-Seed Mean)

- Deduplicated pool after Step 1 (`C=2` prunes `G_ccs_classwise`, `|M| = 6`): Feasible set wrt `D_fedper` (`|F_D| = 5`, `6` pre-dedup): `['B_private_bn', 'C_private_bn_mpcr', 'D_fedper', 'E_fedper_mpcr', 'F_ccs_uniform']` -> **Pre-locked `Algorithm 1` choice**: `C_private_bn_mpcr` (`Macro=93.71%`, `MaxRegret=0.44 pp`, `W2=87.56%`)
- Sensitivity wrt `B_private_bn` anchor (`|F_B| = 4` post-dedup, `5` pre-dedup): `C_private_bn_mpcr` (`Macro=93.71%`, `MaxRegret=0.44 pp`, `W2=87.56%`); Unconstrained minimax-regret winner: `C_private_bn_mpcr` (`Macro=93.71%`, `MaxRegret=0.44 pp`, `W2=87.56%`).

### `camelyon17` RQ3 Single-Checkpoint Head-Removal vs Retraining (`J` vs `K`) — Per-Seed Exact Values

- Seed 45: `cos(r_spatial, r_head) = -0.8257`, `single_ckpt(head_on - head_off) = +0.00 pp` (`on=93.03%, off=93.03%`), retrained `K - J`: `Best=-0.13 pp`, `Last20=+0.24 pp`, `BalAcc=+0.15 pp`, `F1=-0.06 pp`, `Worst=-1.00 pp`.
- Seed 46: `cos(r_spatial, r_head) = -0.7658`, `single_ckpt(head_on - head_off) = +0.33 pp` (`on=93.13%, off=92.80%`), retrained `K - J`: `Best=+0.07 pp`, `Last20=+0.10 pp`, `BalAcc=-0.08 pp`, `F1=-0.01 pp`, `Worst=-0.17 pp`.
- Seed 47: `cos(r_spatial, r_head) = -0.8234`, `single_ckpt(head_on - head_off) = +0.17 pp` (`on=93.03%, off=92.87%`), retrained `K - J`: `Best=-0.53 pp`, `Last20=-0.47 pp`, `BalAcc=-0.54 pp`, `F1=-0.56 pp`, `Worst=-0.83 pp`.

## Dataset: `fedisic2019` (`33 / 33` completed runs) (`VAL` ONLY; `TEST` permanently sealed)

| Arm | Seeds | Per-Seed Best VAL (%) | Mean ± Std Best (%) | Mean Last-20 (%) | Mean R100 (%) | Mean BalAcc (%) | Mean F1 (%) | Worst-Silo W1 (%) | Worst-Mean-Silo W2 (%) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `A_shared_bn` | 3 | s45:66.44, s46:66.95, s47:66.24 | **66.55 ± 0.36** | 64.41 | 63.66 | 44.48 | 41.44 | 47.97 | 48.22 |
| `B_private_bn` | 3 | s45:74.66, s46:75.28, s47:74.08 | **74.67 ± 0.60** | 73.77 | 73.95 | 50.80 | 52.50 | 56.70 | 56.70 |
| `C_private_bn_mpcr` | 3 | s45:75.09, s46:73.95, s47:75.18 | **74.74 ± 0.69** | 73.94 | 73.92 | 52.69 | 53.68 | 54.37 | 54.37 |
| `D_fedper` | 3 | s45:74.55, s46:77.63, s47:75.94 | **76.04 ± 1.54** | 75.23 | 75.11 | 54.11 | 55.46 | 55.00 | 55.60 |
| `E_fedper_mpcr` | 3 | s45:76.07, s46:75.01, s47:74.79 | **75.29 ± 0.68** | 74.44 | 74.62 | 54.78 | 55.77 | 57.98 | 58.55 |
| `F_ccs_uniform` | 3 | s45:75.37, s46:75.48, s47:74.90 | **75.25 ± 0.31** | 74.02 | 73.51 | 51.11 | 52.68 | 57.32 | 57.32 |
| `G_ccs_classwise` | 3 | s45:74.53, s46:74.55, s47:75.30 | **74.79 ± 0.44** | 73.96 | 73.92 | 52.80 | 53.80 | 58.18 | 58.18 |
| `H_fedbn_fedprox` | 3 | s45:74.85, s46:75.30, s47:76.52 | **75.56 ± 0.86** | 74.37 | 74.08 | 51.30 | 53.15 | 59.53 | 59.53 |
| `I_feds3a_core` | 3 | s45:75.65, s46:74.52, s47:75.37 | **75.18 ± 0.59** | 74.14 | 74.03 | 54.87 | 56.50 | 54.98 | 54.98 |
| `J_feds3a_dv` | 3 | s45:76.59, s46:75.32, s47:75.18 | **75.69 ± 0.78** | 74.71 | 74.64 | 53.23 | 54.34 | 55.84 | 55.84 |
| `K_feds3a_dv_h` | 3 | s45:77.44, s46:76.32, s47:75.58 | **76.45 ± 0.93** | 75.70 | 75.68 | 54.13 | 55.90 | 59.53 | 59.53 |

### `fedisic2019` Per-Silo Best VAL Breakdown (Mean across completed seeds)

| Arm | Seeds | `center_0` | `center_1` | `center_2` | `center_3` | `center_4` | `center_5` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A_shared_bn` | 3 | 72.08 | 88.70 | 68.73 | 48.22 | 49.32 | 72.22 |
| `B_private_bn` | 3 | 75.70 | 96.35 | 73.51 | 56.70 | 64.29 | 81.48 |
| `C_private_bn_mpcr` | 3 | 75.79 | 96.56 | 75.74 | 54.37 | 63.27 | 82.72 |
| `D_fedper` | 3 | 77.00 | 96.70 | 75.66 | 55.60 | 63.61 | 87.65 |
| `E_fedper_mpcr` | 3 | 75.88 | 96.84 | 74.26 | 58.55 | 62.24 | 83.95 |
| `F_ccs_uniform` | 3 | 75.39 | 96.49 | 74.01 | 57.32 | 64.97 | 83.33 |
| `G_ccs_classwise` | 3 | 76.89 | 96.28 | 71.70 | 58.18 | 63.61 | 82.10 |
| `H_fedbn_fedprox` | 3 | 74.00 | 96.77 | 74.01 | 59.53 | 66.33 | 82.72 |
| `I_feds3a_core` | 3 | 76.40 | 96.49 | 75.58 | 54.98 | 61.22 | 86.42 |
| `J_feds3a_dv` | 3 | 75.88 | 96.28 | 75.66 | 55.84 | 65.31 | 85.19 |
| `K_feds3a_dv_h` | 3 | 76.98 | 96.98 | 74.42 | 59.53 | 64.97 | 85.80 |

### `fedisic2019` Exact In-Sample `1.0x` Candidate Regret & `Algorithm 1` Diagnostic Summary (3-Seed Mean)

- Feasible set wrt `D_fedper` (`|F_D| = 1`): `['D_fedper']` -> **Pre-locked `Algorithm 1` choice**: `D_fedper` (`Macro=76.04%`, `MaxRegret=3.94 pp`, `W2=55.60%`)
- Sensitivity wrt `B_private_bn` anchor (`|F_B| = 7`): `D_fedper` (`Macro=76.04%`, `MaxRegret=3.94 pp`, `W2=55.60%`); Unconstrained minimax-regret winner: `D_fedper` (`Macro=76.04%`, `MaxRegret=3.94 pp`, `W2=55.60%`).

### `fedisic2019` RQ3 Single-Checkpoint Head-Removal vs Retraining (`J` vs `K`) — Per-Seed Exact Values

- Seed 45: `cos(r_spatial, r_head) = -0.3375`, `single_ckpt(head_on - head_off) = +0.66 pp` (`on=77.44%, off=76.78%`), retrained `K - J`: `Best=+0.85 pp`, `Last20=+1.06 pp`, `BalAcc=-0.95 pp`, `F1=-0.33 pp`, `Worst=+5.54 pp`.
- Seed 46: `cos(r_spatial, r_head) = -0.3264`, `single_ckpt(head_on - head_off) = +0.60 pp` (`on=76.32%, off=75.72%`), retrained `K - J`: `Best=+1.00 pp`, `Last20=+1.18 pp`, `BalAcc=+5.84 pp`, `F1=+6.66 pp`, `Worst=+4.06 pp`.
- Seed 47: `cos(r_spatial, r_head) = -0.2948`, `single_ckpt(head_on - head_off) = +0.31 pp` (`on=75.58%, off=75.28%`), retrained `K - J`: `Best=+0.41 pp`, `Last20=+0.71 pp`, `BalAcc=-2.21 pp`, `F1=-1.64 pp`, `Worst=+1.48 pp`.

## Dataset: `domainnet10` (`33 / 33` completed runs) (`VAL` ONLY; `TEST` permanently sealed)

| Arm | Seeds | Per-Seed Best VAL (%) | Mean ± Std Best (%) | Mean Last-20 (%) | Mean R100 (%) | Mean BalAcc (%) | Mean F1 (%) | Worst-Silo W1 (%) | Worst-Mean-Silo W2 (%) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `A_shared_bn` | 3 | s45:74.17, s46:75.44, s47:75.23 | **74.95 ± 0.68** | 74.58 | 74.70 | 74.41 | 74.08 | 46.13 | 46.13 |
| `B_private_bn` | 3 | s45:79.72, s46:82.13, s47:80.57 | **80.80 ± 1.22** | 80.23 | 80.32 | 80.15 | 80.30 | 49.43 | 49.43 |
| `C_private_bn_mpcr` | 3 | s45:80.42, s46:80.57, s47:80.98 | **80.65 ± 0.29** | 80.07 | 80.19 | 80.01 | 80.08 | 50.26 | 50.26 |
| `D_fedper` | 3 | s45:81.40, s46:81.97, s47:81.59 | **81.65 ± 0.29** | 81.19 | 81.47 | 80.95 | 81.08 | 51.60 | 51.60 |
| `E_fedper_mpcr` | 3 | s45:80.58, s46:81.83, s47:80.23 | **80.88 ± 0.84** | 80.43 | 80.54 | 80.18 | 80.35 | 49.74 | 49.74 |
| `F_ccs_uniform` | 3 | s45:80.37, s46:81.61, s47:81.07 | **81.02 ± 0.63** | 80.45 | 80.48 | 80.47 | 80.51 | 50.88 | 50.88 |
| `G_ccs_classwise` | 3 | s45:80.93, s46:80.93, s47:80.72 | **80.86 ± 0.12** | 80.48 | 80.65 | 80.20 | 80.29 | 50.57 | 50.57 |
| `H_fedbn_fedprox` | 3 | s45:80.32, s46:80.29, s47:80.34 | **80.32 ± 0.03** | 79.59 | 80.12 | 79.59 | 79.79 | 49.54 | 49.54 |
| `I_feds3a_core` | 3 | s45:80.69, s46:80.52, s47:81.91 | **81.04 ± 0.76** | 80.51 | 80.62 | 80.31 | 80.41 | 48.61 | 48.61 |
| `J_feds3a_dv` | 3 | s45:80.39, s46:81.07, s47:80.94 | **80.80 ± 0.36** | 80.36 | 80.47 | 80.01 | 80.13 | 49.54 | 49.54 |
| `K_feds3a_dv_h` | 3 | s45:81.34, s46:80.42, s47:80.85 | **80.87 ± 0.46** | 80.40 | 80.59 | 80.33 | 80.39 | 49.33 | 49.33 |

### `domainnet10` Per-Silo Best VAL Breakdown (Mean across completed seeds)

| Arm | Seeds | `clipart` | `infograph` | `painting` | `quickdraw` | `real` | `sketch` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A_shared_bn` | 3 | 84.36 | 46.13 | 75.67 | 76.79 | 85.81 | 80.90 |
| `B_private_bn` | 3 | 87.52 | 49.43 | 81.99 | 90.64 | 90.08 | 85.17 |
| `C_private_bn_mpcr` | 3 | 86.79 | 50.26 | 81.88 | 90.77 | 90.24 | 83.99 |
| `D_fedper` | 3 | 88.85 | 51.60 | 83.44 | 90.26 | 90.61 | 85.17 |
| `E_fedper_mpcr` | 3 | 88.48 | 49.74 | 81.68 | 90.26 | 90.19 | 84.93 |
| `F_ccs_uniform` | 3 | 87.39 | 50.88 | 83.33 | 90.06 | 90.45 | 83.99 |
| `G_ccs_classwise` | 3 | 88.00 | 50.57 | 81.99 | 90.00 | 90.03 | 84.58 |
| `H_fedbn_fedprox` | 3 | 87.39 | 49.54 | 82.30 | 90.58 | 89.17 | 82.92 |
| `I_feds3a_core` | 3 | 89.94 | 48.61 | 81.88 | 90.00 | 90.03 | 85.77 |
| `J_feds3a_dv` | 3 | 88.48 | 49.54 | 81.16 | 90.83 | 90.45 | 84.34 |
| `K_feds3a_dv_h` | 3 | 88.12 | 49.33 | 81.99 | 90.58 | 90.51 | 84.70 |

### `domainnet10` Exact In-Sample `1.0x` Candidate Regret & `Algorithm 1` Diagnostic Summary (3-Seed Mean)

- Feasible set wrt `D_fedper` (`|F_D| = 1`): `['D_fedper']` -> **Pre-locked `Algorithm 1` choice**: `D_fedper` (`Macro=81.65%`, `MaxRegret=0.51 pp`, `W2=51.60%`)
- Sensitivity wrt `B_private_bn` anchor (`|F_B| = 5`): `D_fedper` (`Macro=81.65%`, `MaxRegret=0.51 pp`, `W2=51.60%`); Unconstrained minimax-regret winner: `D_fedper` (`Macro=81.65%`, `MaxRegret=0.51 pp`, `W2=51.60%`).

### `domainnet10` RQ3 Single-Checkpoint Head-Removal vs Retraining (`J` vs `K`) — Per-Seed Exact Values

- Seed 45: `cos(r_spatial, r_head) = -0.5159`, `single_ckpt(head_on - head_off) = +0.07 pp` (`on=81.34%, off=81.27%`), retrained `K - J`: `Best=+0.94 pp`, `Last20=+0.93 pp`, `BalAcc=+1.17 pp`, `F1=+1.19 pp`, `Worst=-0.62 pp`.
- Seed 46: `cos(r_spatial, r_head) = -0.5208`, `single_ckpt(head_on - head_off) = +0.13 pp` (`on=80.42%, off=80.29%`), retrained `K - J`: `Best=-0.65 pp`, `Last20=-0.55 pp`, `BalAcc=-0.21 pp`, `F1=-0.42 pp`, `Worst=-1.86 pp`.
- Seed 47: `cos(r_spatial, r_head) = -0.5110`, `single_ckpt(head_on - head_off) = +0.38 pp` (`on=80.85%, off=80.47%`), retrained `K - J`: `Best=-0.09 pp`, `Last20=-0.25 pp`, `BalAcc=-0.01 pp`, `F1=-0.01 pp`, `Worst=+1.86 pp`.

## Dataset: `nicopp` (`24 / 24` completed runs) (`val_rnd` ONLY; `val_sel` & `TEST` strictly untouched/sealed)

| Arm | Seeds | Per-Seed Best VAL (%) | Mean ± Std Best (%) | Mean Last-20 (%) | Mean R100 (%) | Mean BalAcc (%) | Mean F1 (%) | Worst-Silo W1 (%) | Worst-Mean-Silo W2 (%) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `A_shared_bn` | 3 | s45:61.82, s46:61.95, s47:61.24 | **61.67 ± 0.38** | 61.39 | 61.48 | 59.67 | 58.81 | 56.60 | 56.60 |
| `B_private_bn` | 3 | s45:64.66, s46:65.08, s47:65.38 | **65.04 ± 0.36** | 64.15 | 64.69 | 62.22 | 62.09 | 61.22 | 61.22 |
| `C_private_bn_mpcr` | 3 | s45:65.88, s46:64.89, s47:65.96 | **65.58 ± 0.60** | 64.38 | 65.41 | 62.87 | 62.59 | 62.66 | 62.86 |
| `D_fedper` | 3 | s45:64.13, s46:64.22, s47:64.72 | **64.35 ± 0.32** | 63.65 | 64.23 | 60.95 | 60.96 | 60.93 | 61.34 |
| `E_fedper_mpcr` | 3 | s45:62.94, s46:64.07, s47:64.14 | **63.72 ± 0.68** | 62.74 | 63.72 | 60.23 | 60.18 | 60.94 | 60.98 |
| `F_ccs_uniform` | 3 | s45:65.91, s46:64.14, s47:65.03 | **65.03 ± 0.89** | 63.84 | 64.90 | 61.84 | 61.62 | 61.83 | 62.19 |
| `G_ccs_classwise` | 3 | s45:64.62, s46:63.91, s47:64.66 | **64.40 ± 0.42** | 63.48 | 64.27 | 61.15 | 61.34 | 61.12 | 61.87 |
| `H_fedbn_fedprox` | 3 | s45:61.75, s46:62.81, s47:61.83 | **62.13 ± 0.59** | 60.46 | 62.13 | 58.93 | 58.83 | 59.21 | 59.77 |

### `nicopp` Per-Silo Best VAL Breakdown (Mean across completed seeds)

| Arm | Seeds | `autumn` | `dim` | `grass` | `outdoor` | `rock` | `water` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A_shared_bn` | 3 | 58.04 | 56.60 | 67.85 | 63.83 | 60.38 | 63.31 |
| `B_private_bn` | 3 | 63.38 | 64.75 | 70.89 | 65.63 | 61.22 | 64.35 |
| `C_private_bn_mpcr` | 3 | 65.86 | 64.06 | 70.80 | 64.95 | 62.86 | 64.94 |
| `D_fedper` | 3 | 66.67 | 61.40 | 69.03 | 64.11 | 61.34 | 63.59 |
| `E_fedper_mpcr` | 3 | 64.47 | 61.82 | 69.19 | 62.91 | 60.98 | 62.93 |
| `F_ccs_uniform` | 3 | 67.18 | 62.19 | 70.21 | 63.83 | 63.16 | 63.59 |
| `G_ccs_classwise` | 3 | 66.37 | 61.87 | 69.12 | 62.75 | 62.01 | 64.25 |
| `H_fedbn_fedprox` | 3 | 62.06 | 59.90 | 67.62 | 61.35 | 59.77 | 62.07 |

## Dataset: `terraincognita` (`24 / 24` completed runs) (`val_rnd` ONLY; `val_sel` & `TEST` strictly untouched/sealed)

| Arm | Seeds | Per-Seed Best VAL (%) | Mean ± Std Best (%) | Mean Last-20 (%) | Mean R100 (%) | Mean BalAcc (%) | Mean F1 (%) | Worst-Silo W1 (%) | Worst-Mean-Silo W2 (%) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `A_shared_bn` | 3 | s45:71.40, s46:70.39, s47:71.40 | **71.06 ± 0.58** | 70.36 | 70.34 | 60.14 | 56.33 | 57.86 | 58.01 |
| `B_private_bn` | 3 | s45:78.11, s46:77.07, s47:76.10 | **77.09 ± 1.01** | 76.22 | 76.69 | 57.01 | 56.65 | 68.07 | 68.07 |
| `C_private_bn_mpcr` | 3 | s45:77.68, s46:77.62, s47:76.65 | **77.32 ± 0.58** | 76.17 | 76.41 | 57.69 | 55.93 | 69.37 | 69.37 |
| `D_fedper` | 3 | s45:77.03, s46:77.25, s47:77.51 | **77.26 ± 0.24** | 76.40 | 76.61 | 55.26 | 54.74 | 68.18 | 68.18 |
| `E_fedper_mpcr` | 3 | s45:78.41, s46:77.31, s47:77.79 | **77.84 ± 0.55** | 76.87 | 76.97 | 54.37 | 54.30 | 69.05 | 69.05 |
| `F_ccs_uniform` | 3 | s45:77.55, s46:78.06, s47:76.67 | **77.43 ± 0.70** | 76.55 | 76.81 | 53.97 | 53.99 | 68.29 | 68.29 |
| `G_ccs_classwise` | 3 | s45:77.56, s46:77.56, s47:77.26 | **77.46 ± 0.18** | 76.53 | 76.56 | 55.34 | 55.13 | 67.64 | 67.64 |
| `H_fedbn_fedprox` | 3 | s45:74.27, s46:75.43, s47:75.36 | **75.02 ± 0.65** | 73.84 | 74.72 | 52.46 | 51.92 | 63.39 | 65.04 |

### `terraincognita` Per-Silo Best VAL Breakdown (Mean across completed seeds)

| Arm | Seeds | `location_100` | `location_38` | `location_43` | `location_46` |
|---|---:|---:|---:|---:|---:|
| `A_shared_bn` | 3 | 83.27 | 79.75 | 63.22 | 58.01 |
| `B_private_bn` | 3 | 85.99 | 80.91 | 73.40 | 68.07 |
| `C_private_bn_mpcr` | 3 | 87.21 | 82.07 | 70.61 | 69.37 |
| `D_fedper` | 3 | 87.07 | 80.23 | 73.56 | 68.18 |
| `E_fedper_mpcr` | 3 | 87.48 | 82.07 | 72.74 | 69.05 |
| `F_ccs_uniform` | 3 | 86.53 | 79.69 | 75.21 | 68.29 |
| `G_ccs_classwise` | 3 | 86.67 | 80.98 | 74.55 | 67.64 |
| `H_fedbn_fedprox` | 3 | 85.71 | 81.19 | 68.14 | 65.04 |