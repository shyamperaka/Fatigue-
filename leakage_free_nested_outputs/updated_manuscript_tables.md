# Updated Manuscript Tables (Leakage-Free Nested 19-Driver LOSO Protocol)

Generated from `leakage_free_nested_outputs/performance_summary.json`, `leakage_free_nested_outputs/outer_loso_predictions.csv`, and `leakage_free_nested_outputs/updated_tables_results.json`.

> Note: FPGA-related tables (Tables 12–15) are excluded as requested.

## Table 1. Feature summary by modality (Verified against 45-feature cache)
| Modality | Base Features | Delta Features | Total |
| :--- | :---: | :---: | :---: |
| EDA | 12 | 6 | 18 |
| HR | 6 | 2 | 8 |
| TEMP | 4 | 4 | 8 |
| BVP | 5 | 2 | 7 |
| ACC | 4 | 0 | 4 |
| **Total** | **31** | **14** | **45** |

## Table 2. Nested LOSO Hyperparameter Search Space and Selected Configurations
| Stage / Parameter | Search Space / Value | Selected Frequency Across 19 Outer Folds |
| :--- | :--- | :--- |
| Stage-1 ANN Solver | `adam` (max_iter=500, early_stopping=False) | 19/19 folds |
| Stage-1 ANN Hidden Layers | `(16,)`, `(16, 8)` | `(16,)`: 17/19; `(16, 8)`: 2/19 |
| Stage-1 ANN Activation | `relu`, `tanh` | `relu`: 18/19; `tanh`: 1/19 |
| Stage-1 ANN L2 (`alpha`) | `1e-4`, `1e-2`, `1e-1`, `1.0` | `0.1`: 7/19; `1.0`: 5/19; `0.01`: 4/19; `1e-4`: 3/19 |
| Stage-2 Hybrid XGBoost | XGB-A (`n_est=200, depth=2, lr=0.03, mcw=10, sub=0.7, col=0.8, L1=0.5, L2=5.0`) vs XGB-B (`n_est=300, depth=2, lr=0.03, mcw=15, sub=0.7, col=0.8, L1=1.0, L2=10.0`) | XGB-A: 15/19; XGB-B: 4/19 |
| Standalone XGBoost | Same candidate set (XGB-A vs XGB-B) | XGB-B: 10/19; XGB-A: 9/19 |
| Decision threshold | Hybrid: `0.45`; Standalone ANN & XGBoost: `0.50` | Fixed per protocol |

## Table 3. Dataset summary (Verified against `frozen_features_4min.pkl`)
| Property | Value |
| :--- | :--- |
| Total drivers | 19 (A–S) |
| Drivers with both recording sessions | 16 |
| Drivers with alert recording session only | 3 (C, F, L) |
| Typical session duration | 40 min |
| Driver A's drowsy-session duration | 35 min 44 s |
| Driver N's drowsy-session duration | 39 min 20 s |
| Window length | 60 s |
| Window overlap | 50% |
| Window advancement | 30 s |
| Windows per complete two-session driver | 158 |
| Windows for Driver A | 149 |
| Windows for Driver N | 156 |
| Windows per single-session driver | 79 |
| Windows from alert recording sessions | 1,501 |
| Windows from drowsy recording sessions | 1,253 |
| Alert-class windows | 1,332 |
| Drowsy-class windows | 1,422 |
| Total windows | 2,754 |
| Sleepiness assessment | KSS [24], every 4 min |
| Binary classification threshold | Alert: KSS ≤ 5; Drowsy: KSS > 5 |

## Table 4. Selected features, mean gain importance and selection frequency across 19 LOSO folds
| Feature | Modality | Physiological domain | Importance (%) | Folds in top 15 |
| :--- | :---: | :--- | :---: | :---: |
| `temp_mean` | TEMP | Thermoregulatory | 15.73 | 19/19 |
| `eda_mean` | EDA | Sympathetic | 8.13 | 19/19 |
| `eda_rms` | EDA | Sympathetic | 7.96 | 19/19 |
| `hr_max` | HR | Cardiac | 6.04 | 17/19 |
| `eda_std` | EDA | Sympathetic | 5.86 | 18/19 |
| `eda_peak_amp` | EDA | Sympathetic | 4.10 | 19/19 |
| `eda_scr_ratio` | EDA | Sympathetic | 3.79 | 19/19 |
| `acc_energy` | ACC | Motion | 2.84 | 19/19 |
| `temp_range` | TEMP | Thermoregulatory | 2.62 | 17/19 |
| `hr_rms` | HR | Cardiac | 2.53 | 15/19 |
| `acc_mean` | ACC | Motion | 2.41 | 9/19 |
| `hr_min` | HR | Cardiac | 2.14 | 4/19 |
| `eda_peak_count` | EDA | Sympathetic | 1.36 | 1/19 |
| `hr_range` | HR | Cardiac | 0.95 | 0/19 |
| `eda_skew` | EDA | Sympathetic | 0.35 | 0/19 |

## Table 5. Pooled LOSO classification performance of different classifier configurations across 19 drivers (N = 2,754 windows)
| Model | Thr. | Accuracy (%) [95% CI] | Bal. Acc. (%) | Prec. (%) | Recall (%) | Spec. (%) | F1 | MCC | AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Proposed ANN–XGBoost | 0.45 | 80.32 [73.35, 86.78] | 80.71 | 91.04 | 68.64 | 92.79 | 0.7827 | 0.6296 | 0.8465 |
| Standalone ANN | 0.50 | 76.65 [69.00, 84.10] | 77.11 | 88.22 | 63.22 | 90.99 | 0.7366 | 0.5611 | 0.8217 |
| Standalone XGBoost | 0.50 | 79.67 [72.15, 86.56] | 80.12 | 92.09 | 66.32 | 93.92 | 0.7711 | 0.6228 | 0.8473 |
| Majority-class baseline (always drowsy) | — | 51.63 | 50.00 | 51.63 | 100.00 | 0.00 | 0.6810 | 0.0000 | 0.5000 |
| Session-identity baseline | — | 92.27 | 92.46 | 98.24 | 86.57 | 98.35 | 0.9204 | 0.8522 | — |

*Confusion matrix for Proposed ANN–XGBoost:* TN = 1236, FP = 96, FN = 446, TP = 976.

## Table 6. Per-driver LOSO classification performance (Proposed ANN–XGBoost)
| Driver | Windows | Correct predictions | Accuracy (%) | Balanced accuracy (%) | F1 | AUC |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| A | 149 | 126 | 84.56 | 87.39 | 0.8623 | 0.8129 |
| B | 158 | 149 | 94.30 | 94.70 | 0.9461 | 0.9859 |
| C | 79 | 71 | 89.87 | 50.00 | 0.0000 | 0.7799 |
| D | 158 | 131 | 82.91 | 85.62 | 0.8541 | 0.8983 |
| E | 158 | 104 | 65.82 | 65.82 | 0.4906 | 0.9226 |
| F | 79 | 79 | 100.00 | N/A | N/A | N/A |
| G | 158 | 130 | 82.28 | 84.71 | 0.8495 | 0.8524 |
| H | 158 | 151 | 95.57 | 95.57 | 0.9576 | 1.0000 |
| I | 158 | 156 | 98.73 | 98.73 | 0.9875 | 1.0000 |
| J | 158 | 117 | 74.05 | 81.91 | 0.7940 | 0.8968 |
| K | 158 | 70 | 44.30 | 49.30 | 0.0000 | 0.3725 |
| L | 79 | 48 | 60.76 | 45.42 | 0.1143 | 0.5210 |
| M | 158 | 152 | 96.20 | 96.20 | 0.9634 | 0.9994 |
| N | 156 | 109 | 69.87 | 68.76 | 0.7685 | 0.8210 |
| O | 158 | 104 | 65.82 | 65.82 | 0.5091 | 0.6767 |
| P | 158 | 105 | 66.46 | 66.46 | 0.5827 | 0.8704 |
| Q | 158 | 151 | 95.57 | 95.93 | 0.9536 | 0.9265 |
| R | 158 | 130 | 82.28 | 82.28 | 0.8250 | 0.8866 |
| S | 158 | 129 | 81.65 | 79.09 | 0.7434 | 0.8546 |
| **Pooled** | **2,754** | **2,212** | **80.32** | **80.71** | **0.7827** | **0.8465** |

*Mean per-driver accuracy:* 80.58% (SD = 15.28 percentage points; 95% CI: 73.61–87.11%).

## Table 7. Effect of feature dimensionality on LOSO classification performance across 19 drivers (N = 2,754 windows)
| Condition | Accuracy (%) [95% CI] | Bal. Acc. (%) | Prec. (%) | Rec. (%) | F1 | MCC | AUC | p McNemar (Holm) | p Wilcoxon (Holm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| nested_k5 | 80.39 [73.41, 87.16] | 80.87 | 93.92 | 66.32 | 0.7774 | 0.6410 | 0.8117 | 0.3824 (1.0000) | 0.9793 (1.0000) |
| nested_k8 | 80.72 [73.87, 87.23] | 81.17 | 93.46 | 67.37 | 0.7830 | 0.6445 | 0.8186 | 0.9248 (1.0000) | 0.5512 (1.0000) |
| nested_k10 | 80.97 [74.59, 86.97] | 81.38 | 92.20 | 68.99 | 0.7892 | 0.6441 | 0.8242 | 0.6879 (1.0000) | 0.7755 (1.0000) |
| nested_k11 | 81.01 [74.34, 87.17] | 81.42 | 92.37 | 68.92 | 0.7894 | 0.6452 | 0.8267 | 0.6063 (1.0000) | 0.7322 (1.0000) |
| nested_k12 | 79.96 [72.95, 86.47] | 80.37 | 91.27 | 67.65 | 0.7771 | 0.6245 | 0.8231 | 0.0192 (0.2111) | 0.4746 (1.0000) |
| nested_k15 (Ref.) | 80.79 [74.18, 86.94] | 81.17 | 91.23 | 69.48 | 0.7888 | 0.6378 | 0.8391 | — | — |
| nested_k18 | 81.19 [74.70, 87.22] | 81.55 | 91.02 | 70.53 | 0.7948 | 0.6436 | 0.8442 | 0.2000 (1.0000) | 0.4380 (1.0000) |
| nested_k20 | 80.97 [74.48, 87.11] | 81.33 | 90.67 | 70.39 | 0.7926 | 0.6390 | 0.8411 | 0.5966 (1.0000) | 0.3477 (1.0000) |
| nested_k25 | 80.76 [74.15, 86.87] | 81.12 | 90.55 | 70.04 | 0.7898 | 0.6350 | 0.8450 | 1.0000 (1.0000) | 0.9498 (1.0000) |
| nested_k30 | 80.39 [73.68, 86.62] | 80.77 | 90.46 | 69.34 | 0.7850 | 0.6288 | 0.8432 | 0.2945 (1.0000) | 1.0000 (1.0000) |
| nested_k45 (all) | 80.57 [73.66, 86.88] | 80.97 | 91.49 | 68.78 | 0.7852 | 0.6352 | 0.8430 | 0.5984 (1.0000) | 0.5748 (1.0000) |
| fixed_15 (Table 5) | 80.32 [73.35, 86.78] | 80.71 | 91.04 | 68.64 | 0.7827 | 0.6296 | 0.8465 | 0.2753 (1.0000) | 0.5505 (1.0000) |

## Table 8. Comparison with related work (Updated Proposed Rows)
| Ref | Signals | N | Type | Acc. (%) |
| :--- | :--- | :---: | :--- | :---: |
| Sikander & Anwar [2] | EEG+EOG | 12 | Within-subj. | 89.7% |
| Lu et al. [9] | HRV | Meta | Within-subj. | 44 - 100% |
| Jiao et al. [11] | HRV/EDA | 12 | Within-subj. | 88.7% |
| Saleem et al. [5] | Multi | Review | Mixed | Not available |
| Proposed (fixed 15 features) | EDA+TEMP+HR+ACC | 19 | LOSO with fixed feature selection | 80.32 |
| Proposed (fold-specific 15 features) | EDA+TEMP+HR+ACC | 19 | LOSO with fold-specific feature selection | 80.79 |

## Table 9. Classification performance with and without session-related information under LOSO (N = 2,754 windows)
| Configuration | Features | Accuracy (%) | Bal. Acc. (%) | MCC | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ANN–XGBoost (primary; session differences retained) | 15 | 80.32 | 80.71 | 0.6296 | 0.8465 |
| ANN–XGBoost without absolute-level features | 11 | 71.02 | 71.31 | 0.4314 | 0.7738 |
| XGBoost without absolute-level features | 11 | 70.01 | 70.44 | 0.4224 | 0.7733 |
| ANN–XGBoost with per-session normalisation | 15 | 61.80 | 61.44 | 0.2349 | 0.6974 |
| Session-identity baseline (no physiological features) | — | 92.27 | 92.46 | 0.8522 | — |

## Table 10. Within-session classification performance
| Configuration | Windows | Accuracy (%) | Bal. Acc. (%) | MCC | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Drowsy session only (KSS ≥ 7 vs. KSS < 7) | 1,253 | 77.97 | 53.11 | 0.1007 | 0.4563 |
| Primary model evaluated on alert sessions only | 1,501 | 81.68 | 47.91 | -0.0574 | 0.4520 |

## Table 11. Effect of KSS classification threshold on LOSO performance
| KSS configuration | Majority baseline (%) | Acc. (%) | Bal. Acc. (%) | F1 | MCC | AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| KSS > 5 (primary, N = 2,754) | 51.63 | 80.32 | 80.71 | 0.7827 | 0.6296 | 0.8465 |
| KSS ≥ 7 (N = 2,754) | 62.49 | 81.55 | 78.80 | 0.7338 | 0.5989 | 0.8336 |
| KSS < 5 vs. KSS ≥ 7 (N = 2,080) | 50.34 | 85.24 | 85.18 | 0.8361 | 0.7169 | 0.9015 |

## Table 16. Effect of hidden-layer activation functions on classification performance (thr = 0.50)
| Activation | Accuracy (%) | Bal. accuracy (%) | F1 | MCC | AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ReLU | 79.92 | 80.38 | 0.7729 | 0.6298 | 0.8465 |
| Leaky ReLU | 79.77 | 80.24 | 0.7711 | 0.6271 | 0.8471 |
| PReLU | 79.41 | 79.89 | 0.7660 | 0.6211 | 0.8462 |
| tanh | 80.14 | 80.60 | 0.7755 | 0.6340 | 0.8534 |
| Sigmoid | 79.59 | 80.06 | 0.7687 | 0.6238 | 0.8499 |