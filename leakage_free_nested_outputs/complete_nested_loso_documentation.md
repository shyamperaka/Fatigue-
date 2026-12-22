# Complete Documentation: Strictly Nested 19-Driver Real-Only LOSO Evaluation & Hyperparameter Selection

## 1. Overview & Data Integrity
- **Script:** `run_leakage_free_nested_loso.py`
- **Dataset:** 19 real drivers (`A`–`S`), `N = 2,754` 60-second windows (1,332 Alert, 1,422 Drowsy; zero synthetic rows).
- **Features:** 15 predefined physiological features (`temp_mean`, `eda_mean`, `hr_rms`, `eda_rms`, `acc_mean`, `temp_range`, `acc_energy`, `hr_max`, `eda_scr_ratio`, `eda_peak_count`, `hr_range`, `hr_min`, `eda_skew`, `eda_peak_amp`, `eda_std`).
- **Runtime:** 11.34 hours (`40,753.5 s` across all 19 outer folds).

---

## 2. How the Finest Hyperparameter Set Was Obtained (Nested Protocol + Mean ± SD)
1. **Outer 19-Fold LOSO Loop:** Each driver (`A`–`S`) is held out once as the unseen test set; the remaining 18 drivers form the outer training set.
2. **Inner Preprocessing Isolation:** Every classifier is wrapped in an sklearn `Pipeline` (`SimpleImputer(strategy='median')` → `StandardScaler()` → Classifier), so imputation and scaling are fit strictly on the training partition of every inner and outer split.
3. **Nested Stage-1 ANN Tuning & Cross-Fitted OOF Meta-Features:**
   - Inside each outer training fold, `cross_fitted_ann_probabilities` holds out each of the 18 training subjects one by one, runs a 5-fold `GroupKFold` `GridSearchCV` over `hidden_layer_sizes ∈ {(16, 8), (16,)}`, `activation ∈ {relu, tanh}`, and `alpha ∈ {0.0001, 0.01, 0.1, 1.0}` (`solver='adam'`, `max_iter=500`) using only the other 17 training subjects, and predicts that subject's OOF probability.
4. **Nested Stage-2 XGBoost Selection:**
   - `choose_xgb_params_nested` evaluates 3 regularized XGBoost candidates across 5-fold `GroupKFold` splits inside the 18 outer-training drivers, building Stage-1 OOF meta-features strictly from each split's inner-training subjects (`X_a`) and predicting inner-validation (`X_b`) with an ANN tuned only on `X_a`.
   - The candidate maximizing mean inner-CV accuracy is selected independently for each outer fold, refitted on `[Xtr, ptr_oof]` (all 18 outer-training drivers), and evaluated once on the held-out test driver.
5. **Deriving the Finest Hyperparameter Set via Mean ± SD Across 19 Folds:**
   - Summarizing the 19 independently selected outer-fold configurations by **Mean ± SD** and **Modal (most frequent) value** yields the consensus ("finest") parameter set:
     - **ANN:** `solver=adam`, `max_iter=500`, `activation=relu` (18/19), `hidden_layer_sizes=(16,)` (17/19; total units `16.84 ± 2.52`, layers `1.11 ± 0.32`), `alpha = 0.3021 ± 0.4305` (mode `0.1`, 7/19).
     - **Standalone XGBoost:** `max_depth = 2.00 ± 0.00`, `learning_rate = 0.0300 ± 0.0000`, `subsample = 0.70 ± 0.00`, `colsample_bytree = 0.80 ± 0.00`, `n_estimators = 252.63 ± 51.30` (mode `300`, 10/19), `min_child_weight = 12.63 ± 2.56` (mode `15`, 10/19), `reg_alpha = 0.7632 ± 0.2565` (mode `1.0`, 10/19), `reg_lambda = 7.63 ± 2.56` (mode `10.0`, 10/19).
     - **Hybrid Stage-2 XGBoost:** `max_depth = 2.00 ± 0.00`, `learning_rate = 0.0300 ± 0.0000`, `subsample = 0.70 ± 0.00`, `colsample_bytree = 0.80 ± 0.00`, `n_estimators = 221.05 ± 41.89` (mode `200`, 15/19), `min_child_weight = 11.05 ± 2.09` (mode `10`, 15/19), `reg_alpha = 0.6053 ± 0.2094` (mode `0.5`, 15/19), `reg_lambda = 6.05 ± 2.09` (mode `5.0`, 15/19).

---

## 3. Classification Performance Summary

### 3.1 Pooled Outer-LOSO Results (`N = 2,754` Windows)

| Model | Thr | TN / FP / FN / TP | Acc (%) [95% CI] | Bal. Acc (%) | Prec (%) | Rec (%) | Spec (%) | F1 | MCC | AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ANN_XGBoost_Hybrid`** | 0.45 | 1236 / 96 / 446 / 976 | **80.32** [73.35, 86.78] | **80.71** | 91.04 | **68.64** | 92.79 | **0.7827** | **0.6296** | 0.8465 |
| **`XGBoost`** | 0.50 | 1251 / 81 / 479 / 943 | 79.67 [72.15, 86.56] | 80.12 | **92.09** | 66.32 | **93.92** | 0.7711 | 0.6228 | **0.8473** |
| **`ANN`** | 0.50 | 1212 / 120 / 523 / 899 | 76.65 [69.00, 84.10] | 77.11 | 88.22 | 63.22 | 90.99 | 0.7366 | 0.5611 | 0.8217 |

### 3.2 Per-Driver Accuracy (Mean ± SD Across 19 Drivers) & Significance Tests
- **`ANN_XGBoost_Hybrid`:** **80.58% ± 15.28 pp** (min `44.30%`, max `100.00%`)
- **`XGBoost`:** **80.14% ± 16.05 pp** (min `44.94%`, max `100.00%`)
- **`ANN`:** **77.21% ± 17.19 pp** (min `42.41%`, max `100.00%`)
- **Hybrid vs. ANN:** `p_McNemar = 1.58e-8` (`b=207, c=106`), `p_Wilcoxon = 0.0302`
- **Hybrid vs. XGBoost:** `p_McNemar = 0.0668` (`b=52, c=34`), `p_Wilcoxon = 1.0`

---

## 4. Individual Hyperparameter Summary (Search Space, Mode, and Mean ± SD)

| Model | Hyperparameter | Search Space | Modal Value (Count) | Mean ± SD (19 Folds) |
| :--- | :--- | :--- | :--- | :---: |
| **ANN** | `solver` / `max_iter` | `adam` / `500` | `adam` (19/19) / `500` (19/19) | Fixed |
| | `hidden_layer_sizes` | `{(16, 8), (16,)}` | `(16,)` (17/19) | `16.84 ± 2.52` units; `1.11 ± 0.32` layers |
| | `activation` | `{relu, tanh}` | `relu` (18/19) | Categorical |
| | `alpha` | `{0.0001, 0.01, 0.1, 1.0}` | `0.1` (7/19) | `0.3021 ± 0.4305` |
| **XGBoost (Solo)** | `n_estimators` | `{200, 300}` | `300` (10/19) | `252.63 ± 51.30` |
| | `max_depth` | `{2, 3}` | `2` (19/19) | `2.00 ± 0.00` |
| | `learning_rate` | `{0.03, 0.05}` | `0.03` (19/19) | `0.0300 ± 0.0000` |
| | `min_child_weight` | `{10, 15}` | `15` (10/19) | `12.63 ± 2.56` |
| | `subsample` | `{0.6, 0.7}` | `0.7` (19/19) | `0.7000 ± 0.0000` |
| | `colsample_bytree` | `{0.8, 1.0}` | `0.8` (19/19) | `0.8000 ± 0.0000` |
| | `reg_alpha` | `{0.5, 1.0}` | `1.0` (10/19) | `0.7632 ± 0.2565` |
| | `reg_lambda` | `{5.0, 10.0}` | `10.0` (10/19) | `7.63 ± 2.56` |
| **XGBoost (Hybrid)** | `n_estimators` | `{200, 300}` | `200` (15/19) | `221.05 ± 41.89` |
| | `max_depth` | `{2, 3}` | `2` (19/19) | `2.00 ± 0.00` |
| | `learning_rate` | `{0.03, 0.05}` | `0.03` (19/19) | `0.0300 ± 0.0000` |
| | `min_child_weight` | `{10, 15}` | `10` (15/19) | `11.05 ± 2.09` |
| | `subsample` | `{0.6, 0.7}` | `0.7` (19/19) | `0.7000 ± 0.0000` |
| | `colsample_bytree` | `{0.8, 1.0}` | `0.8` (19/19) | `0.8000 ± 0.0000` |
| | `reg_alpha` | `{0.5, 1.0}` | `0.5` (15/19) | `0.6053 ± 0.2094` |
| | `reg_lambda` | `{5.0, 10.0}` | `5.0` (15/19) | `6.05 ± 2.09` |

---

## 5. All 19 Outer-Fold Hyperparameter Sets

### 5.1 Standalone ANN (`solver = adam`, `max_iter = 500`, `thr = 0.50`)

| Fold | Driver | `hidden_layer_sizes` | `activation` | `alpha` |
| :---: | :---: | :---: | :---: | :---: |
| 01 | A | `(16,)` | `relu` | `1.0` |
| 02 | B | `(16, 8)` | `relu` | `1.0` |
| 03 | C | `(16,)` | `relu` | `0.01` |
| 04 | D | `(16, 8)` | `relu` | `1.0` |
| 05 | E | `(16,)` | `relu` | `0.1` |
| 06 | F | `(16,)` | `relu` | `0.1` |
| 07 | G | `(16,)` | `tanh` | `0.01` |
| 08 | H | `(16,)` | `relu` | `0.1` |
| 09 | I | `(16,)` | `relu` | `0.1` |
| 10 | J | `(16,)` | `relu` | `0.0001` |
| 11 | K | `(16,)` | `relu` | `0.1` |
| 12 | L | `(16,)` | `relu` | `0.1` |
| 13 | M | `(16,)` | `relu` | `0.01` |
| 14 | N | `(16,)` | `relu` | `0.01` |
| 15 | O | `(16,)` | `relu` | `1.0` |
| 16 | P | `(16,)` | `relu` | `1.0` |
| 17 | Q | `(16,)` | `relu` | `0.0001` |
| 18 | R | `(16,)` | `relu` | `0.1` |
| 19 | S | `(16,)` | `relu` | `0.0001` |

### 5.2 Standalone XGBoost (`thr = 0.50`)

| Fold | Driver | `n_estimators` | `max_depth` | `learning_rate` | `min_child_weight` | `subsample` | `colsample_bytree` | `reg_alpha` | `reg_lambda` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 01 | A | 300 | 2 | 0.03 | 15 | 0.7 | 0.8 | 1.0 | 10.0 |
| 02 | B | 300 | 2 | 0.03 | 15 | 0.7 | 0.8 | 1.0 | 10.0 |
| 03 | C | 200 | 2 | 0.03 | 10 | 0.7 | 0.8 | 0.5 | 5.0 |
| 04 | D | 300 | 2 | 0.03 | 15 | 0.7 | 0.8 | 1.0 | 10.0 |
| 05 | E | 200 | 2 | 0.03 | 10 | 0.7 | 0.8 | 0.5 | 5.0 |
| 06 | F | 300 | 2 | 0.03 | 15 | 0.7 | 0.8 | 1.0 | 10.0 |
| 07 | G | 200 | 2 | 0.03 | 10 | 0.7 | 0.8 | 0.5 | 5.0 |
| 08 | H | 200 | 2 | 0.03 | 10 | 0.7 | 0.8 | 0.5 | 5.0 |
| 09 | I | 200 | 2 | 0.03 | 10 | 0.7 | 0.8 | 0.5 | 5.0 |
| 10 | J | 200 | 2 | 0.03 | 10 | 0.7 | 0.8 | 0.5 | 5.0 |
| 11 | K | 200 | 2 | 0.03 | 10 | 0.7 | 0.8 | 0.5 | 5.0 |
| 12 | L | 300 | 2 | 0.03 | 15 | 0.7 | 0.8 | 1.0 | 10.0 |
| 13 | M | 200 | 2 | 0.03 | 10 | 0.7 | 0.8 | 0.5 | 5.0 |
| 14 | N | 300 | 2 | 0.03 | 15 | 0.7 | 0.8 | 1.0 | 10.0 |
| 15 | O | 300 | 2 | 0.03 | 15 | 0.7 | 0.8 | 1.0 | 10.0 |
| 16 | P | 300 | 2 | 0.03 | 15 | 0.7 | 0.8 | 1.0 | 10.0 |
| 17 | Q | 200 | 2 | 0.03 | 10 | 0.7 | 0.8 | 0.5 | 5.0 |
| 18 | R | 300 | 2 | 0.03 | 15 | 0.7 | 0.8 | 1.0 | 10.0 |
| 19 | S | 300 | 2 | 0.03 | 15 | 0.7 | 0.8 | 1.0 | 10.0 |

### 5.3 Hybrid ANN–XGBoost Stage-2 XGBoost (`thr = 0.45`, Stage-1 OOF ANN)

| Fold | Driver | `n_estimators` | `max_depth` | `learning_rate` | `min_child_weight` | `subsample` | `colsample_bytree` | `reg_alpha` | `reg_lambda` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 01 | A | 200 | 2 | 0.03 | 10 | 0.7 | 0.8 | 0.5 | 5.0 |
| 02 | B | 300 | 2 | 0.03 | 15 | 0.7 | 0.8 | 1.0 | 10.0 |
| 03 | C | 200 | 2 | 0.03 | 10 | 0.7 | 0.8 | 0.5 | 5.0 |
| 04 | D | 200 | 2 | 0.03 | 10 | 0.7 | 0.8 | 0.5 | 5.0 |
| 05 | E | 200 | 2 | 0.03 | 10 | 0.7 | 0.8 | 0.5 | 5.0 |
| 06 | F | 200 | 2 | 0.03 | 10 | 0.7 | 0.8 | 0.5 | 5.0 |
| 07 | G | 200 | 2 | 0.03 | 10 | 0.7 | 0.8 | 0.5 | 5.0 |
| 08 | H | 200 | 2 | 0.03 | 10 | 0.7 | 0.8 | 0.5 | 5.0 |
| 09 | I | 200 | 2 | 0.03 | 10 | 0.7 | 0.8 | 0.5 | 5.0 |
| 10 | J | 200 | 2 | 0.03 | 10 | 0.7 | 0.8 | 0.5 | 5.0 |
| 11 | K | 200 | 2 | 0.03 | 10 | 0.7 | 0.8 | 0.5 | 5.0 |
| 12 | L | 300 | 2 | 0.03 | 15 | 0.7 | 0.8 | 1.0 | 10.0 |
| 13 | M | 300 | 2 | 0.03 | 15 | 0.7 | 0.8 | 1.0 | 10.0 |
| 14 | N | 300 | 2 | 0.03 | 15 | 0.7 | 0.8 | 1.0 | 10.0 |
| 15 | O | 200 | 2 | 0.03 | 10 | 0.7 | 0.8 | 0.5 | 5.0 |
| 16 | P | 200 | 2 | 0.03 | 10 | 0.7 | 0.8 | 0.5 | 5.0 |
| 17 | Q | 200 | 2 | 0.03 | 10 | 0.7 | 0.8 | 0.5 | 5.0 |
| 18 | R | 200 | 2 | 0.03 | 10 | 0.7 | 0.8 | 0.5 | 5.0 |
| 19 | S | 200 | 2 | 0.03 | 10 | 0.7 | 0.8 | 0.5 | 5.0 |

---

## 6. File Inventory
- **Main Script:** `run_leakage_free_nested_loso.py`
- **Pooled Metrics JSON:** `leakage_free_nested_outputs/performance_summary.json`
- **Outer Test Predictions CSV:** `leakage_free_nested_outputs/outer_loso_predictions.csv`
- **Per-Fold & Inner-CV Hyperparameters JSON:** `leakage_free_nested_outputs/fold_hyperparameters_and_features.json`
- **Summary Report:** `leakage_free_nested_outputs/nested_loso_results_report.md`
- **Complete Documentation:** `leakage_free_nested_outputs/complete_nested_loso_documentation.md`
