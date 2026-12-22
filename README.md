# Revision 4 — Reproducible Strictly Nested 19-Driver Real-Only LOSO Package

This self-contained folder reproduces the exact **100% leak-free strictly nested 19-driver Real-Only LOSO** results (`N = 2,754` windows, 15 predefined features, zero synthetic data) on any PC without needing the raw 4.5 GB dataset.

## 1. Folder Contents
- `run_leakage_free_nested_loso.py`: Main script (uses relative paths, `RANDOM_STATE = 42`, `GroupKFold(5)` inner CV, subject-wise cross-fitted OOF Stage-1 ANN).
- `frozen_revision_outputs/frozen_features_4min.pkl`: Pre-extracted 19-real-driver feature cache (`2,754` windows, `0` synthetic rows).
- `leakage_free_nested_outputs/`:
  - `performance_summary.json`: Pooled outer-LOSO metrics and 95% CIs.
  - `outer_loso_predictions.csv`: Window-level predictions for all 19 folds.
  - `fold_hyperparameters_and_features.json`: All 19 outer-fold & inner-CV hyperparameter sets.
  - `complete_nested_loso_documentation.md`: Full hyperparameter tables (with Mean ± SD across 19 folds) and performance summary.
  - `supplementary_tables_updated.md`: Updated Supplementary Tables S1, S5, and S6.

## 2. How to Run on Another PC
```bash
pip install numpy pandas scipy scikit-learn==1.9.0 xgboost==3.4.1
cd revision4
python3 run_leakage_free_nested_loso.py
```
*(Note: Because of the double-nested subject-wise `GridSearchCV` inside each inner split, a full 19-fold run takes ~11 hours.)*

## 3. Expected Verified Output
- **`ANN_XGBoost_Hybrid` (`thr=0.45`):** **80.32%** Acc `[73.35, 86.78]`, `80.71%` Bal. Acc, `91.04%` Prec, `68.64%` Rec, `92.79%` Spec, `0.7827` F1, `0.6296` MCC, `0.8465` AUC (`TN=1236, FP=96, FN=446, TP=976`)
- **`XGBoost` (`thr=0.50`):** **79.67%** Acc `[72.15, 86.56]`, `80.12%` Bal. Acc, `92.09%` Prec, `66.32%` Rec, `93.92%` Spec, `0.7711` F1, `0.6228` MCC, `0.8473` AUC (`TN=1251, FP=81, FN=479, TP=943`)
- **`ANN` (`thr=0.50`):** **76.65%** Acc `[69.00, 84.10]`, `77.11%` Bal. Acc, `88.22%` Prec, `63.22%` Rec, `90.99%` Spec, `0.7366` F1, `0.5611` MCC, `0.8217` AUC (`TN=1212, FP=120, FN=523, TP=899`)
