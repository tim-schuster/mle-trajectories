import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
import lightgbm as lgb
import xgboost as xgb
from sklearn.decomposition import TruncatedSVD
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from scipy.optimize import minimize
import warnings
warnings.filterwarnings('ignore')

# Load training data only
train_path = './input/train.csv'
train_df = pd.read_csv(train_path)

target_col = 'Activity'
feature_cols = [col for col in train_df.columns if col != target_col]

X_raw = train_df[feature_cols].copy()
y = train_df[target_col].copy()

# 1. Row Summary Statistics Feature Generation
def extract_row_stats(df, cols):
    mat = df[cols].to_numpy(dtype=np.float32)
    stats = pd.DataFrame(index=df.index)
    stats['row_mean'] = np.mean(mat, axis=1)
    stats['row_std'] = np.std(mat, axis=1)
    stats['row_min'] = np.min(mat, axis=1)
    stats['row_max'] = np.max(mat, axis=1)
    stats['row_sum'] = np.sum(mat, axis=1)
    stats['row_nonzero_count'] = np.count_nonzero(mat, axis=1)
    stats['row_skew'] = df[cols].skew(axis=1).values
    return stats

stats_df = extract_row_stats(X_raw, feature_cols)

# 2. TruncatedSVD Manifold Feature Generation
n_components = min(15, len(feature_cols))
svd = TruncatedSVD(n_components=n_components, random_state=42)
svd_df = pd.DataFrame(
    svd.fit_transform(X_raw[feature_cols]),
    index=X_raw.index,
    columns=[f'svd_{i}' for i in range(n_components)]
)

# Feature sets dictionary for ablation study
feature_sets = {
    'Full Pipeline (Raw + Row Stats + TruncatedSVD)': pd.concat([X_raw, stats_df, svd_df], axis=1),
    'Without TruncatedSVD (Raw + Row Stats)': pd.concat([X_raw, stats_df], axis=1),
    'Without Row Stats (Raw + TruncatedSVD)': pd.concat([X_raw, svd_df], axis=1),
    'Baseline Raw Features Only (No Feature Engineering)': X_raw.copy()
}

# Model parameters
lgb_params = {
    'objective': 'binary',
    'metric': 'binary_logloss',
    'boosting_type': 'gbdt',
    'learning_rate': 0.03,
    'num_leaves': 31,
    'max_depth': -1,
    'feature_fraction': 0.6,
    'bagging_fraction': 0.8,
    'bagging_freq': 1,
    'lambda_l1': 0.1,
    'lambda_l2': 1.0,
    'random_state': 42,
    'verbose': -1,
    'n_jobs': -1
}

cb_params = {
    'iterations': 1500,
    'learning_rate': 0.03,
    'depth': 6,
    'loss_function': 'Logloss',
    'eval_metric': 'Logloss',
    'rsm': 0.6,
    'l2_leaf_reg': 3.0,
    'random_seed': 42,
    'verbose': False
}

xgb_params = {
    'n_estimators': 1500,
    'learning_rate': 0.03,
    'max_depth': 6,
    'subsample': 0.8,
    'colsample_bytree': 0.6,
    'reg_alpha': 0.1,
    'reg_lambda': 1.0,
    'tree_method': 'hist',
    'eval_metric': 'logloss',
    'random_state': 42,
    'early_stopping_rounds': 50
}

n_splits = 5
folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

def evaluate_pipeline(X_data, y_data):
    oof_lgb = np.zeros(len(X_data))
    oof_cb = np.zeros(len(X_data))
    oof_xgb = np.zeros(len(X_data))

    for fold, (trn_idx, val_idx) in enumerate(folds.split(X_data, y_data)):
        X_train, y_train = X_data.iloc[trn_idx], y_data.iloc[trn_idx]
        X_val, y_val = X_data.iloc[val_idx], y_data.iloc[val_idx]

        # LightGBM
        model_lgb = lgb.LGBMClassifier(**lgb_params, n_estimators=1500)
        model_lgb.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
        )
        oof_lgb[val_idx] = model_lgb.predict_proba(X_val)[:, 1]

        # CatBoost
        model_cb = CatBoostClassifier(**cb_params)
        model_cb.fit(
            X_train, y_train,
            eval_set=(X_val, y_val),
            early_stopping_rounds=50,
            verbose=False
        )
        oof_cb[val_idx] = model_cb.predict_proba(X_val)[:, 1]

        # XGBoost
        model_xgb = xgb.XGBClassifier(**xgb_params)
        model_xgb.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        oof_xgb[val_idx] = model_xgb.predict_proba(X_val)[:, 1]

    # Isotonic Calibration
    calibrator_lgb = IsotonicRegression(out_of_bounds='clip')
    oof_lgb_cal = calibrator_lgb.fit_transform(oof_lgb, y_data)

    calibrator_cb = IsotonicRegression(out_of_bounds='clip')
    oof_cb_cal = calibrator_cb.fit_transform(oof_cb, y_data)

    calibrator_xgb = IsotonicRegression(out_of_bounds='clip')
    oof_xgb_cal = calibrator_xgb.fit_transform(oof_xgb, y_data)

    oof_matrix = np.column_stack([oof_lgb_cal, oof_cb_cal, oof_xgb_cal])

    # Optimize weights and clipping threshold
    def loss_func(params):
        w = params[:3]
        eps = params[3]
        pred = np.dot(oof_matrix, w)
        pred_clipped = np.clip(pred, eps, 1.0 - eps)
        return log_loss(y_data, pred_clipped)

    init_params = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1e-15]
    bounds = [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (1e-15, 1e-3)]
    constraints = ({'type': 'eq', 'fun': lambda p: np.sum(p[:3]) - 1.0})

    opt_res = minimize(
        loss_func,
        init_params,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'maxiter': 500, 'ftol': 1e-9}
    )

    best_w = opt_res.x[:3] / np.sum(opt_res.x[:3])
    best_eps = opt_res.x[3]
    final_oof = np.clip(np.dot(oof_matrix, best_w), best_eps, 1.0 - best_eps)
    score = log_loss(y_data, final_oof)
    return score

# Run ablation study across feature sets
print("=" * 80)
print("FEATURE ENGINEERING ABLATION STUDY (5-Fold Cross Validation)")
print("=" * 80)

ablation_scores = {}
for name, X_features in feature_sets.items():
    print(f"Evaluating: {name} (Total Features: {X_features.shape[1]})...")
    score = evaluate_pipeline(X_features, y)
    ablation_scores[name] = score
    print(f"--> CV Log Loss: {score:.6f}\n")

baseline_score = ablation_scores['Full Pipeline (Raw + Row Stats + TruncatedSVD)']

print("\n" + "=" * 80)
print("ABLATION STUDY SUMMARY RESULTS")
print("=" * 80)
print(f"{'Configuration':<55} | {'CV Log Loss':<12} | {'Difference vs Full':<18}")
print("-" * 90)

for name, score in ablation_scores.items():
    diff = score - baseline_score
    diff_str = f"{diff:+.6f}" if name != 'Full Pipeline (Raw + Row Stats + TruncatedSVD)' else "Baseline"
    print(f"{name:<55} | {score:<12.6f} | {diff_str:<18}")

print("=" * 80)

# Determine component contributions
drop_svd_diff = ablation_scores['Without TruncatedSVD (Raw + Row Stats)'] - baseline_score
drop_stats_diff = ablation_scores['Without Row Stats (Raw + TruncatedSVD)'] - baseline_score
raw_diff = ablation_scores['Baseline Raw Features Only (No Feature Engineering)'] - baseline_score

print("\nCOMPONENT IMPORTANCE ANALYSIS:")
print(f"1. TruncatedSVD Features Impact: Loss increases by {drop_svd_diff:+.6f} when removed.")
print(f"2. Row Summary Statistics Impact: Loss increases by {drop_stats_diff:+.6f} when removed.")
print(f"3. Combined Feature Engineering Impact: Loss increases by {raw_diff:+.6f} when both are removed.")

if drop_svd_diff > drop_stats_diff:
    most_important = "TruncatedSVD Manifold Features"
    most_impact = drop_svd_diff
else:
    most_important = "Row Summary Statistics"
    most_impact = drop_stats_diff

print(f"\nConclusion: '{most_important}' contributes the most to the overall feature engineering performance gain (degradation of {most_impact:+.6f} log loss upon removal).")