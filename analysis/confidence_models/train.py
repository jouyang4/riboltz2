import argparse
import json
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, mean_absolute_error, mean_squared_error, r2_score,
                             roc_auc_score)
from sklearn.model_selection import GroupKFold, cross_val_predict, learning_curve
from sklearn.pipeline import Pipeline

DATA = "data/confidence_models"
MODELS = "models/structural_classifier_v5"
CLASSIFIER_FEATURES = DATA + "/classifier_training_set_features.csv"
REGRESSOR_FEATURES = DATA + "/regressor_training_set_features.csv"
CLASSIFIER_OOF = DATA + "/classifier_out_of_fold_predictions.csv"
REGRESSOR_OOF = DATA + "/regressor_out_of_fold_predictions.csv"
CLASSIFIER_BUNDLE = MODELS + "/structural_classifier_v4_2.joblib"
REGRESSOR_BUNDLE = MODELS + "/structural_classifier_v5.joblib"

RANDOM_STATE = 42
TM_THRESHOLD = 0.4
CLUSTER_THRESH = 0.4
N_SEEDS = 20
N_JOBS = 2

GEO_FEATS = [
    'delta_sasa_total', 'delta_sasa_target', 'delta_sasa_receptor',
    'hydrophobic_fraction', 'n_hbonds', 'n_salt_bridges',
    'n_contacts_8A', 'n_contacts_12A', 'n_if_res_target', 'n_if_res_receptor',
    'clash_count', 'sc_approx', 'gap_distance_mean', 'gap_distance_std',
    'interface_planarity',
]
ROS_FEATS = [
    'rosetta_dG', 'rosetta_dSASA', 'rosetta_packstat',
    'rosetta_nres_total', 'rosetta_dG_per_res',
    'rosetta_delta_unsat', 'rosetta_total_hbond_E',
]
FEATURE_COLS = GEO_FEATS + ROS_FEATS


def make_classifier(n_estimators=500, random_state=RANDOM_STATE):
    return RandomForestClassifier(
        n_estimators=n_estimators, max_depth=None, min_samples_leaf=2,
        max_features='sqrt', class_weight='balanced',
        random_state=random_state, n_jobs=N_JOBS)


def make_regressor(n_estimators=500, random_state=RANDOM_STATE):
    return RandomForestRegressor(
        n_estimators=n_estimators, max_depth=None, min_samples_leaf=2,
        max_features='sqrt',
        random_state=random_state, n_jobs=N_JOBS)


def make_rf_pipeline(random_state=RANDOM_STATE):
    return Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('rf', make_classifier(random_state=random_state)),
    ])


def load_matrix(path, target):
    df = pd.read_csv(path)
    X = df[FEATURE_COLS].values.copy()
    y = df[target].values.copy()
    groups = df['cv_group'].values.copy()
    for j in range(X.shape[1]):
        m = np.isnan(X[:, j])
        if m.any():
            X[m, j] = np.nanmedian(X[:, j])
    return df, X, y, groups


def group_kfold(groups):
    n_splits = min(5, len(np.unique(groups)))
    return GroupKFold(n_splits=n_splits)


def precision_at_top_fraction(y_true, y_score, frac=0.02):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    k = max(1, int(np.ceil(len(y_true) * frac)))
    order = np.argsort(-y_score, kind='mergesort')[:k]
    precision = float(y_true[order].mean()) if k > 0 else np.nan
    return precision, k, order


def classifier_metrics(y, y_proba, threshold=0.5):
    y = np.asarray(y).astype(int)
    y_pred = (np.asarray(y_proba) >= threshold).astype(int)
    return {
        'auroc': float(roc_auc_score(y, y_proba)),
        'auprc': float(average_precision_score(y, y_proba)),
        'tn': int(((y == 0) & (y_pred == 0)).sum()),
        'fp': int(((y == 0) & (y_pred == 1)).sum()),
        'fn': int(((y == 1) & (y_pred == 0)).sum()),
        'tp': int(((y == 1) & (y_pred == 1)).sum()),
    }


def regression_metrics(y, y_pred):
    y = np.asarray(y, dtype=float)
    y_bin = (y >= TM_THRESHOLD).astype(int)
    return {
        'r2': float(r2_score(y, y_pred)),
        'mae': float(mean_absolute_error(y, y_pred)),
        'rmse': float(np.sqrt(mean_squared_error(y, y_pred))),
        'pearson': float(sp_stats.pearsonr(y, y_pred)[0]),
        'spearman': float(sp_stats.spearmanr(y, y_pred)[0]),
        'auroc_implied': float(roc_auc_score(y_bin, y_pred)),
        'auprc_implied': float(average_precision_score(y_bin, y_pred)),
    }


def permutation_rank(make, X, y, groups, gkf, scoring):
    perm_list = []
    for tr, te in gkf.split(X, y, groups):
        rf_f = make(n_estimators=200).fit(X[tr], y[tr])
        pi = permutation_importance(rf_f, X[te], y[te], n_repeats=10,
                                    random_state=RANDOM_STATE, scoring=scoring)
        perm_list.append(pi.importances_mean)
    perm = pd.Series(np.mean(perm_list, axis=0), index=FEATURE_COLS).sort_values(ascending=True)
    feat_rank = perm.sort_values(ascending=False).index.tolist()
    return perm, feat_rank


def learning_curve_all_features(make, X, y, groups, gkf, scoring, n_seeds=N_SEEDS):
    fracs = np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    all_val, all_train = [], []
    sizes_ref = None
    for seed in range(n_seeds):
        rf_seed = make(n_estimators=300, random_state=seed).set_params(n_jobs=1)
        sizes, tr_sc, va_sc = learning_curve(
            rf_seed, X, y, groups=groups,
            train_sizes=fracs, cv=gkf,
            scoring=scoring, shuffle=False, n_jobs=N_JOBS)
        all_val.append(va_sc.mean(axis=1))
        all_train.append(tr_sc.mean(axis=1))
        sizes_ref = sizes
        print("stage=learning_curve scoring=%s seed=%d n_seeds=%d" % (scoring, seed, n_seeds), flush=True)
    all_val = np.array(all_val)
    all_train = np.array(all_train)
    return {
        'sizes': sizes_ref, 'val_all': all_val,
        'val_mean': all_val.mean(axis=0), 'val_std': all_val.std(axis=0),
        'train_mean': all_train.mean(axis=0), 'train_std': all_train.std(axis=0),
    }


def train_classifier(path=CLASSIFIER_FEATURES):
    df, X, y, groups = load_matrix(path, 'label')
    gkf = group_kfold(groups)
    rf = make_classifier()
    y_proba = cross_val_predict(rf, X, y, groups=groups, cv=gkf, method='predict_proba')[:, 1]
    perm, feat_rank = permutation_rank(make_classifier, X, y, groups, gkf, 'roc_auc')
    TOP_K = feat_rank[:10]
    top_idx = [FEATURE_COLS.index(f) for f in TOP_K]
    rf_top = make_classifier()
    y_top_proba = cross_val_predict(rf_top, X[:, top_idx], y, groups=groups, cv=gkf, method='predict_proba')[:, 1]
    rf_final = make_classifier().fit(X, y)
    m = classifier_metrics(y, y_proba)
    model_bundle = {
        'version': 'v4_2',
        'model': rf_final,
        'feature_cols': FEATURE_COLS,
        'feat_rank': feat_rank,
        'cv_auroc': m['auroc'],
        'cv_auprc': m['auprc'],
        'n_pos': int((y == 1).sum()),
        'n_neg': int((y == 0).sum()),
        'n_clusters': int(len(np.unique(groups))),
        'tm_threshold': TM_THRESHOLD,
        'cluster_thresh': CLUSTER_THRESH,
        'label_source_counts': df['label_source'].value_counts().to_dict(),
    }
    return {'df': df, 'X': X, 'y': y, 'groups': groups, 'gkf': gkf, 'oof': y_proba, 'oof_top10': y_top_proba,
            'perm': perm, 'feat_rank': feat_rank, 'bundle': model_bundle}


def train_regressor(path=REGRESSOR_FEATURES):
    df, X, y, groups = load_matrix(path, 'tm_target')
    y = y.astype(float)
    gkf = group_kfold(groups)
    rf = make_regressor()
    y_pred = cross_val_predict(rf, X, y, groups=groups, cv=gkf)
    perm, feat_rank = permutation_rank(make_regressor, X, y, groups, gkf, 'r2')
    TOP_K = feat_rank[:10]
    top_idx = [FEATURE_COLS.index(f) for f in TOP_K]
    rf_top = make_regressor()
    y_pred_top = cross_val_predict(rf_top, X[:, top_idx], y, groups=groups, cv=gkf)
    rf_final = make_regressor().fit(X, y)
    m = regression_metrics(y, y_pred)
    model_bundle = {
        'version': 'v5',
        'task': 'regression',
        'target': 'tm_target',
        'model': rf_final,
        'feature_cols': FEATURE_COLS,
        'feat_rank': feat_rank,
        'cv_r2': m['r2'],
        'cv_mae': m['mae'],
        'cv_rmse': m['rmse'],
        'cv_pearson': m['pearson'],
        'cv_spearman': m['spearman'],
        'cv_auroc_implied': m['auroc_implied'],
        'cv_auprc_implied': m['auprc_implied'],
        'n_rows': int(len(y)),
        'n_zero_target': int((y == 0).sum()),
        'n_clusters': int(len(np.unique(groups))),
        'cluster_thresh': CLUSTER_THRESH,
        'label_source_counts': df['label_source'].value_counts().to_dict(),
    }
    return {'df': df, 'X': X, 'y': y, 'groups': groups, 'gkf': gkf, 'oof': y_pred, 'oof_top10': y_pred_top,
            'perm': perm, 'feat_rank': feat_rank, 'bundle': model_bundle}


def load_shipped_bundle(path):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        bundle = joblib.load(path)
    return bundle, len(w)


def compare_with_shipped(res, bundle_path, oof_path, oof_col, kind):
    shipped, n_warn = load_shipped_bundle(bundle_path)
    oof = pd.read_csv(oof_path)
    X = res['X']
    if kind == 'classifier':
        a = res['bundle']['model'].predict_proba(X)[:, 1]
        b = shipped['model'].predict_proba(X)[:, 1]
        cv_keys = ['cv_auroc', 'cv_auprc']
    else:
        a = res['bundle']['model'].predict(X)
        b = shipped['model'].predict(X)
        cv_keys = ['cv_r2', 'cv_mae', 'cv_rmse', 'cv_pearson', 'cv_spearman', 'cv_auroc_implied', 'cv_auprc_implied']
    d = np.abs(res['oof'] - oof[oof_col].values)
    return {
        'bundle_load_warnings': int(n_warn),
        'bundle_sklearn_version': shipped['model'].__getstate__().get('_sklearn_version'),
        'stems_equal_oof_table': bool((res['df']['stem'].values == oof['stem'].values).all()),
        'retrained_vs_shipped_bundle_max_abs_diff': float(np.abs(a - b).max()),
        'retrained_vs_shipped_bundle_cv_max_abs_diff': float(max(abs(float(res['bundle'][k]) - float(shipped[k])) for k in cv_keys)),
        'feat_rank_equal_shipped_bundle': bool(res['feat_rank'] == list(shipped['feat_rank'])),
        'retrained_oof_vs_shipped_oof_table_max_abs_diff': float(d.max()),
        'retrained_oof_vs_shipped_oof_table_median_abs_diff': float(np.median(d)),
        'retrained_oof_vs_shipped_oof_table_rms_diff': float(np.sqrt(np.mean(d ** 2))),
        'retrained_oof_vs_shipped_oof_table_n_rows_abs_diff_le_1e-9': int((d <= 1e-9).sum()),
    }


def main(argv=None):
    global N_JOBS
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reproduced/confidence_models")
    ap.add_argument("--n-jobs", type=int, default=N_JOBS)
    args = ap.parse_args(argv)
    N_JOBS = args.n_jobs
    os.makedirs(args.out, exist_ok=True)
    report = {}
    clf = train_classifier()
    pd.DataFrame({'stem': clf['df']['stem'], 'label': clf['y'], 'oof_proba': clf['oof'],
                  'oof_proba_top10': clf['oof_top10']}).to_csv(os.path.join(args.out, "classifier_oof_retrained.csv"), index=False)
    joblib.dump(clf['bundle'], os.path.join(args.out, "structural_classifier_v4_2.retrained.joblib"))
    report['classifier'] = dict(classifier_metrics(clf['y'], clf['oof']),
                                **compare_with_shipped(clf, CLASSIFIER_BUNDLE, CLASSIFIER_OOF, 'oof_proba', 'classifier'))
    reg = train_regressor()
    pd.DataFrame({'stem': reg['df']['stem'], 'tm_target': reg['y'], 'oof_pred': reg['oof'],
                  'oof_pred_top10': reg['oof_top10'],
                  'label_source': reg['df']['label_source']}).to_csv(os.path.join(args.out, "regressor_oof_retrained.csv"), index=False)
    joblib.dump(reg['bundle'], os.path.join(args.out, "structural_classifier_v5.retrained.joblib"))
    report['regressor'] = dict(regression_metrics(reg['y'], reg['oof']),
                               **compare_with_shipped(reg, REGRESSOR_BUNDLE, REGRESSOR_OOF, 'oof_pred', 'regressor'))
    json.dump(report, open(os.path.join(args.out, "train_report.json"), "w"), indent=1, sort_keys=True)
    for model, d in report.items():
        for k in sorted(d):
            print("model=%s %s=%s" % (model, k, d[k]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
