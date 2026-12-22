# Strictly Nested 19-Driver Real-Only LOSO Results (`run_leakage_free_nested_loso.py`)

- **Dataset:** 19 real drivers (`A`–`S`, `N = 2,754` windows, 15 predefined features, zero synthetic data)
- **Protocol:** Strictly nested subject-wise LOSO (`SimpleImputer(median)` + `StandardScaler()` fit inside each CV split; Stage-1 OOF ANN probabilities tuned without held-out subjects; Stage-2 XGBoost tuned via `GroupKFold(5)` inside each outer 18-driver training fold)
- **Runtime:** 11.34 hours

---

## 1. Pooled Outer-LOSO Classification Performance

| Model | Thr | TN / FP / FN / TP | Acc (%) [95% CI] | Bal. Acc (%) | Prec (%) | Rec (%) | Spec (%) | F1 | MCC | AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ANN_XGBoost_Hybrid`** | 0.45 | 1236 / 96 / 446 / 976 | **80.32** [73.35, 86.78] | **80.71** | 91.04 | **68.64** | 92.79 | **0.7827** | **0.6296** | 0.8465 |
| **`XGBoost`** | 0.50 | 1251 / 81 / 479 / 943 | 79.67 [72.15, 86.56] | 80.12 | **92.09** | 66.32 | **93.92** | 0.7711 | 0.6228 | **0.8473** |
| **`ANN`** | 0.50 | 1212 / 120 / 523 / 899 | 76.65 [69.00, 84.10] | 77.11 | 88.22 | 63.22 | 90.99 | 0.7366 | 0.5611 | 0.8217 |

---

## 2. Selected Hyperparameters Across All 19 Outer LOSO Folds

- **XGB-A (`Cand 0`):** `n_estimators=200, max_depth=2, learning_rate=0.03, min_child_weight=10, subsample=0.7, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=5.0`
- **XGB-B (`Cand 2`):** `n_estimators=300, max_depth=2, learning_rate=0.03, min_child_weight=15, subsample=0.7, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=10.0`

| Fold | Held-Out Driver | ANN (`activation`, `alpha`, `hidden_layer_sizes`) | Standalone XGBoost | Hybrid Stage-2 XGBoost |
| :---: | :---: | :--- | :---: | :---: |
| 01 | A | `relu`, `1.0`, `[16]` | XGB-B | XGB-A |
| 02 | B | `relu`, `1.0`, `[16, 8]` | XGB-B | XGB-B |
| 03 | C | `relu`, `0.01`, `[16]` | XGB-A | XGB-A |
| 04 | D | `relu`, `1.0`, `[16, 8]` | XGB-B | XGB-A |
| 05 | E | `relu`, `0.1`, `[16]` | XGB-A | XGB-A |
| 06 | F | `relu`, `0.1`, `[16]` | XGB-B | XGB-A |
| 07 | G | `tanh`, `0.01`, `[16]` | XGB-A | XGB-A |
| 08 | H | `relu`, `0.1`, `[16]` | XGB-A | XGB-A |
| 09 | I | `relu`, `0.1`, `[16]` | XGB-A | XGB-A |
| 10 | J | `relu`, `0.0001`, `[16]` | XGB-A | XGB-A |
| 11 | K | `relu`, `0.1`, `[16]` | XGB-A | XGB-A |
| 12 | L | `relu`, `0.1`, `[16]` | XGB-B | XGB-B |
| 13 | M | `relu`, `0.01`, `[16]` | XGB-A | XGB-B |
| 14 | N | `relu`, `0.01`, `[16]` | XGB-B | XGB-B |
| 15 | O | `relu`, `1.0`, `[16]` | XGB-B | XGB-A |
| 16 | P | `relu`, `1.0`, `[16]` | XGB-B | XGB-A |
| 17 | Q | `relu`, `0.0001`, `[16]` | XGB-A | XGB-A |
| 18 | R | `relu`, `0.1`, `[16]` | XGB-B | XGB-A |
| 19 | S | `relu`, `0.0001`, `[16]` | XGB-B | XGB-A |

---

## 3. Output Artifacts
- `leakage_free_nested_outputs/performance_summary.json`
- `leakage_free_nested_outputs/outer_loso_predictions.csv`
- `leakage_free_nested_outputs/fold_hyperparameters_and_features.json`
