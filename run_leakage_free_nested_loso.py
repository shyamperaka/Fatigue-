#!/usr/bin/env python3
"""Nested, subject-wise LOSO evaluation for an ANN -> XGBoost hybrid.

DATA ASSUMPTIONS
----------------
The 15 physiological features were defined a priori (before inspecting the
complete dataset) and extracted independently for each window. Therefore this
script uses those 15 columns directly and performs NO statistical feature
selection. The existing 15-feature cache can be used.

Expected columns: subject_id, label, optional is_real, plus the 15 feature
columns. No synthetic rows are used. All windows from a subject remain in one
group. Confirm FEATURE_COLS against the actual cache before running.
"""
import os, json, pickle, time, warnings
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score, matthews_corrcoef,
    roc_auc_score, confusion_matrix)
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')

# --------------------------- USER CONFIGURATION ---------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_PATH = os.path.join(BASE_DIR, 'frozen_revision_outputs', 'frozen_features_4min.pkl')
OUT_DIR = os.path.join(BASE_DIR, 'leakage_free_nested_outputs')
LABEL_COL = 'label'
GROUP_COL = 'subject_id'
REAL_COL = 'is_real'                 # Set to None if this column is absent
N_OUTER_EXPECTED = 19
N_INNER = 5                          # Group-wise inner folds; <= subjects in train
ANN_THRESHOLD = 0.50                 # Prespecified; do not optimise on outer test
XGB_THRESHOLD = 0.50
HYBRID_THRESHOLD = 0.45              # Retain only if 0.45 was fixed independently
RANDOM_STATE = 42
N_JOBS = -1

# Enter the EXACT 15 predefined physiological feature names in the cache.
# These are the feature names used in the earlier draft script. If your pickle
# uses different column names, edit this list to match the cache exactly.
FEATURE_COLS = [
    'temp_mean', 'eda_mean', 'hr_rms', 'eda_rms', 'acc_mean',
    'temp_range', 'acc_energy', 'hr_max', 'eda_scr_ratio',
    'eda_peak_count', 'hr_range', 'hr_min', 'eda_skew',
    'eda_peak_amp', 'eda_std'
]

# ANN hyperparameters tuned only within the relevant training subjects.
ANN_PARAM_GRID = {
    'clf__hidden_layer_sizes': [(16, 8), (16,)],
    'clf__activation': ['relu', 'tanh'],
    'clf__alpha': [1e-4, 1e-2, 1e-1, 1.0],
}

# Small, explicit XGBoost candidate set to keep nested runtime manageable.
XGB_CANDIDATES = [
    dict(n_estimators=200, max_depth=2, learning_rate=0.03,
         min_child_weight=10, subsample=0.7, colsample_bytree=0.8,
         reg_alpha=0.5, reg_lambda=5.0),
    dict(n_estimators=300, max_depth=3, learning_rate=0.05,
         min_child_weight=10, subsample=0.6, colsample_bytree=1.0,
         reg_alpha=0.5, reg_lambda=5.0),
    dict(n_estimators=300, max_depth=2, learning_rate=0.03,
         min_child_weight=15, subsample=0.7, colsample_bytree=0.8,
         reg_alpha=1.0, reg_lambda=10.0),
]
XGB_SELECT_K = [5, 8, 10, 15]
# -------------------------------------------------------------------------


def folds_for(groups, n_splits):
    n_groups = len(np.unique(groups))
    if n_groups < 3:
        raise ValueError(f'Need >=3 training subjects for grouped CV; got {n_groups}')
    return list(GroupKFold(n_splits=min(n_splits, n_groups)).split(
        np.zeros(len(groups)), np.zeros(len(groups)), groups))


def bounded_k(values, p):
    vals = sorted(set(int(k) for k in values if 1 <= int(k) <= p))
    return vals if vals else [p]


def ann_pipeline(seed=RANDOM_STATE):
    return Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('clf', MLPClassifier(solver='adam', max_iter=500,
                              early_stopping=False, random_state=seed)),
    ])


def tune_ann(X, y, groups):
    grid = dict(ANN_PARAM_GRID)
    cv = folds_for(groups, N_INNER)
    search = GridSearchCV(ann_pipeline(), grid, scoring='accuracy',
                          cv=cv, n_jobs=N_JOBS, refit=True, error_score='raise')
    search.fit(X, y, groups=groups)
    return search.best_estimator_, search.best_params_


def cross_fitted_ann_probabilities(X, y, groups):
    """Each subject's OOF ANN predictions come from a model tuned without it."""
    oof = np.full(len(y), np.nan, dtype=float)
    chosen = []
    unique_groups = np.unique(groups)
    for held_group in unique_groups:
        tr_idx = np.flatnonzero(groups != held_group)
        va_idx = np.flatnonzero(groups == held_group)
        model, params = tune_ann(X[tr_idx], y[tr_idx], groups[tr_idx])
        oof[va_idx] = model.predict_proba(X[va_idx])[:, 1]
        chosen.append({'held_out_subject': str(held_group),
                       'best_params': serialise(params)})
    if not np.isfinite(oof).all():
        raise RuntimeError('Some ANN OOF probabilities were not generated.')
    return oof.reshape(-1, 1), chosen


def xgb_pipeline(params, seed=RANDOM_STATE):
    clf = XGBClassifier(**params, objective='binary:logistic',
        eval_metric='logloss', random_state=seed, n_jobs=1,
        tree_method='hist', verbosity=0)
    return Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('clf', clf),
    ])


def serialise(obj):
    if isinstance(obj, dict): return {str(k): serialise(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [serialise(v) for v in obj]
    if isinstance(obj, (np.integer,)): return int(obj)
    if isinstance(obj, (np.floating,)): return float(obj)
    return obj


def hybrid_input(X, ann_prob):
    return np.column_stack([X, ann_prob.reshape(-1)])


def choose_xgb_params_nested(X, y, groups, hybrid=True):
    """Select Stage-2 XGBoost settings using grouped inner validation.

    All preprocessing is fitted on the relevant training partition. For the
    hybrid, ANN meta-features for inner-training rows are cross-fitted by
    subject; the inner-validation ANN is fitted/tuned without those subjects.
    """
    splits = folds_for(groups, N_INNER)
    records = []
    for ci, params in enumerate(XGB_CANDIDATES):
        scores = []
        for tr_idx, va_idx in splits:
            X_a, y_a, g_a = X[tr_idx], y[tr_idx], groups[tr_idx]
            X_b, y_b = X[va_idx], y[va_idx]
            if hybrid:
                p_a_oof, _ = cross_fitted_ann_probabilities(X_a, y_a, g_a)
                ann_a, _ = tune_ann(X_a, y_a, g_a)
                p_b = ann_a.predict_proba(X_b)[:, 1].reshape(-1, 1)
                Z_a, Z_b = hybrid_input(X_a, p_a_oof), hybrid_input(X_b, p_b)
            else:
                Z_a, Z_b = X_a, X_b
            model = xgb_pipeline(params)
            model.fit(Z_a, y_a)
            scores.append(accuracy_score(y_b, model.predict(Z_b)))
        records.append({'candidate_index': ci, 'params': serialise(params),
            'mean_inner_accuracy': float(np.mean(scores)),
            'fold_accuracies': [float(v) for v in scores]})
    best = max(records, key=lambda r: r['mean_inner_accuracy'])
    return XGB_CANDIDATES[best['candidate_index']], records


def metrics(y, prob, threshold):
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        'n_windows': int(len(y)), 'tn': int(tn), 'fp': int(fp),
        'fn': int(fn), 'tp': int(tp),
        'accuracy_pct': float(100 * accuracy_score(y, pred)),
        'balanced_accuracy_pct': float(100 * balanced_accuracy_score(y, pred)),
        'precision_pct': float(100 * precision_score(y, pred, zero_division=0)),
        'recall_pct': float(100 * recall_score(y, pred, zero_division=0)),
        'specificity_pct': float(100 * tn / (tn + fp)) if tn + fp else 0.0,
        'f1': float(f1_score(y, pred, zero_division=0)),
        'mcc': float(matthews_corrcoef(y, pred)),
        'auc': float(roc_auc_score(y, prob)) if len(np.unique(y)) == 2 else float('nan'),
    }, pred


def driver_bootstrap_ci(pred_df, n_boot=5000, seed=42):
    rng = np.random.default_rng(seed)
    subjects = pred_df[GROUP_COL].unique()
    vals = []
    for _ in range(n_boot):
        sampled = rng.choice(subjects, size=len(subjects), replace=True)
        chunks = [pred_df[pred_df[GROUP_COL] == s] for s in sampled]
        boot = pd.concat(chunks, ignore_index=True)
        vals.append(100 * accuracy_score(boot.y_true, boot.y_pred))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    if not os.path.exists(CACHE_PATH):
        raise FileNotFoundError(f'Feature cache not found: {CACHE_PATH}')
    with open(CACHE_PATH, 'rb') as f:
        df = pickle.load(f)
    if not isinstance(df, pd.DataFrame):
        raise TypeError('Pickle must contain a pandas DataFrame.')
    required = [GROUP_COL, LABEL_COL]
    missing = [c for c in required if c not in df.columns]
    if missing: raise ValueError(f'Missing required columns: {missing}')
    if REAL_COL and REAL_COL in df.columns:
        df = df[df[REAL_COL].astype(bool)].copy()
    df = df.dropna(subset=[GROUP_COL, LABEL_COL]).reset_index(drop=True)

    features = list(FEATURE_COLS)
    if not features: raise ValueError('No candidate numeric features found.')
    absent = [c for c in features if c not in df.columns]
    if absent: raise ValueError(f'Candidate features absent from cache: {absent}')

    subjects = sorted(df[GROUP_COL].unique().tolist(), key=str)
    if len(subjects) != N_OUTER_EXPECTED:
        raise ValueError(f'Expected {N_OUTER_EXPECTED} real subjects, found {len(subjects)}.')
    y_all = df[LABEL_COL].astype(int).to_numpy()
    if set(np.unique(y_all)) != {0, 1}:
        raise ValueError('Labels must be binary 0/1.')

    X_all = df[features].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    g_all = df[GROUP_COL].to_numpy()
    print(f'Rows={len(df)}, subjects={len(subjects)}, predefined_features={len(features)}')
    print('Candidate feature names:', features)
    print('Starting nested 19-fold LOSO with the fixed, predefined 15 features. This is computationally intensive.')

    out_rows, fold_details = [], []
    t0 = time.time()
    for fold, held_subject in enumerate(subjects, 1):
        test_mask = (g_all == held_subject)
        tr_idx, te_idx = np.flatnonzero(~test_mask), np.flatnonzero(test_mask)
        Xtr, ytr, gtr = X_all[tr_idx], y_all[tr_idx], g_all[tr_idx]
        Xte, yte = X_all[te_idx], y_all[te_idx]

        # Outer-training-only nested selection of Stage-2 hyperparameters.
        best_xgb_params, xgb_search_log = choose_xgb_params_nested(Xtr, ytr, gtr, hybrid=True)

        # Final Stage-1 OOF features for training the outer-fold meta-classifier.
        ptr_oof, oof_ann_log = cross_fitted_ann_probabilities(Xtr, ytr, gtr)
        # Final ANN fit/tuning on all outer-training subjects, then outer test.
        ann_final, ann_best_params = tune_ann(Xtr, ytr, gtr)
        pte_ann = ann_final.predict_proba(Xte)[:, 1].reshape(-1, 1)

        Ztr, Zte = hybrid_input(Xtr, ptr_oof), hybrid_input(Xte, pte_ann)
        # Stage-2 feature count was selected jointly with XGBoost settings
        # using the fully nested inner validation above.
        hybrid_final = xgb_pipeline(best_xgb_params)
        hybrid_final.fit(Ztr, ytr)
        pte_hybrid = hybrid_final.predict_proba(Zte)[:, 1]

        # ANN and standalone XGB comparators, also tuned only on outer train.
        pte_ann_single = pte_ann.ravel()
        xgb_best, xgb_log = choose_xgb_params_nested(Xtr, ytr, gtr, hybrid=False)
        xgb_final = xgb_pipeline(xgb_best)
        xgb_final.fit(Xtr, ytr)
        pte_xgb = xgb_final.predict_proba(Xte)[:, 1]

        for name, prob, threshold in [
            ('ANN', pte_ann_single, ANN_THRESHOLD),
            ('XGBoost', pte_xgb, XGB_THRESHOLD),
            ('ANN_XGBoost_Hybrid', pte_hybrid, HYBRID_THRESHOLD)]:
            pred = (prob >= threshold).astype(int)
            for j in range(len(te_idx)):
                out_rows.append({GROUP_COL: held_subject, 'model': name,
                    'y_true': int(yte[j]), 'y_prob': float(prob[j]),
                    'y_pred': int(pred[j]), 'threshold': threshold})

        fold_details.append({
            'outer_fold': fold, 'held_out_subject': str(held_subject),
            'n_train_windows': len(tr_idx), 'n_test_windows': len(te_idx),
            'candidate_features': features,
            'ann_best_params': serialise(ann_best_params),
            'ann_oof_fold_tuning': oof_ann_log,
            'hybrid_xgb_best_params': serialise(best_xgb_params),
            'hybrid_xgb_search': xgb_search_log,
            'standalone_xgb_best_params': serialise(xgb_best),
        })
        print(f'Fold {fold:02d}/{len(subjects)} | held subject={held_subject} | '
              f'hybrid test accuracy={100*accuracy_score(yte, (pte_hybrid>=HYBRID_THRESHOLD).astype(int)):.2f}% | '
              f'elapsed={time.time()-t0:.1f}s')

    pred_df = pd.DataFrame(out_rows)
    pred_df.to_csv(os.path.join(OUT_DIR, 'outer_loso_predictions.csv'), index=False)
    with open(os.path.join(OUT_DIR, 'fold_hyperparameters_and_features.json'), 'w') as f:
        json.dump(serialise(fold_details), f, indent=2)

    summary = {}
    for name, part in pred_df.groupby('model'):
        m, _ = metrics(part.y_true.to_numpy(), part.y_prob.to_numpy(),
                       float(part.threshold.iloc[0]))
        ci = driver_bootstrap_ci(part[[GROUP_COL, 'y_true', 'y_pred']].rename(
            columns={'y_true':'y_true','y_pred':'y_pred'}))
        m['accuracy_driver_bootstrap_95CI_pct'] = ci
        summary[name] = m
    with open(os.path.join(OUT_DIR, 'performance_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print('\nPOOLED OUTER-LOSO RESULTS')
    print(json.dumps(summary, indent=2))
    print(f'\nFinished in {(time.time()-t0)/3600:.2f} hours. Outputs: {OUT_DIR}')

if __name__ == '__main__':
    main()
