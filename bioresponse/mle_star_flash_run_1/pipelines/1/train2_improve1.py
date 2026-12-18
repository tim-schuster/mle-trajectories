import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
import lightgbm as lgb
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
import xgboost as xgb

# Load data
train_path = './input/train.csv'
test_path = './input/test.csv'

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

target_col = 'Activity'
feature_cols = [col for col in train_df.columns if col != target_col]

X = train_df[feature_cols].copy()
y = train_df[target_col].copy()
X_test = test_df[feature_cols].copy()

import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import MiniBatchKMeans

# Standardize descriptor columns to handle heterogeneous feature scales
scaler = RobustScaler()
X_scaled_train = scaler.fit_transform(X[feature_cols].to_numpy(dtype=np.float32))
X_scaled_test = scaler.transform(X_test[feature_cols].to_numpy(dtype=np.float32))

# Compute standardized profile-level summary statistics
def extract_standardized_row_stats(mat, index):
    num_cols = mat.shape[1]
    stats = pd.DataFrame(index=index)
    
    # Basic moments & norms on standardized space
    stats['row_std_mean'] = np.mean(mat, axis=1)
    stats['row_std_std'] = np.std(mat, axis=1)
    stats['row_l1_norm'] = np.linalg.norm(mat, ord=1, axis=1)
    stats['row_l2_norm'] = np.linalg.norm(mat, ord=2, axis=1)
    
    # Activation & suppression counts and proportions (>2 sigma, <-2 sigma)
    high_act = np.sum(mat > 2.0, axis=1)
    suppressed = np.sum(mat < -2.0, axis=1)
    stats['row_high_act_count'] = high_act
    stats['row_high_act_ratio'] = high_act / num_cols
    stats['row_suppressed_count'] = suppressed
    stats['row_suppressed_ratio'] = suppressed / num_cols
    
    # Robust percentiles and spread
    p10 = np.percentile(mat, 10, axis=1)
    p25 = np.percentile(mat, 25, axis=1)
    p50 = np.percentile(mat, 50, axis=1)
    p75 = np.percentile(mat, 75, axis=1)
    p90 = np.percentile(mat, 90, axis=1)
    
    stats['row_p10'] = p10
    stats['row_p25'] = p25
    stats['row_median'] = p50
    stats['row_p75'] = p75
    stats['row_p90'] = p90
    stats['row_iqr'] = p75 - p25
    stats['row_skew'] = skew(mat, axis=1)
    
    return stats

stats_train = extract_standardized_row_stats(X_scaled_train, X.index)
stats_test = extract_standardized_row_stats(X_scaled_test, X_test.index)

# Extract latent linear patterns using TruncatedSVD on standardized features
n_components = min(15, len(feature_cols))
svd = TruncatedSVD(n_components=n_components, random_state=42)
svd_train = pd.DataFrame(
    svd.fit_transform(X_scaled_train),
    index=X.index,
    columns=[f'svd_{i}' for i in range(n_components)]
)
svd_test = pd.DataFrame(
    svd.transform(X_scaled_test),
    index=X_test.index,
    columns=[f'svd_{i}' for i in range(n_components)]
)

# Extract non-linear topological neighborhood distances using MiniBatchKMeans
n_clusters = min(8, len(feature_cols))
kmeans = MiniBatchKMeans(n_clusters=n_clusters, batch_size=1024, random_state=42)
kmeans_dist_train = pd.DataFrame(
    kmeans.fit_transform(X_scaled_train),
    index=X.index,
    columns=[f'kmeans_dist_{i}' for i in range(n_clusters)]
)
kmeans_dist_test = pd.DataFrame(
    kmeans.transform(X_scaled_test),
    index=X_test.index,
    columns=[f'kmeans_dist_{i}' for i in range(n_clusters)]
)

# Append summary statistics, manifold features, and cluster distances to the feature sets
X = pd.concat([X, stats_train, svd_train, kmeans_dist_train], axis=1)
X_test = pd.concat([X_test, stats_test, svd_test, kmeans_dist_test], axis=1)

# Stratified K-Fold setup
n_splits = 5
folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

# OOF and Test prediction arrays
oof_lgb = np.zeros(len(train_df))
test_lgb = np.zeros(len(test_df))

oof_cb = np.zeros(len(train_df))
test_cb = np.zeros(len(test_df))

oof_xgb = np.zeros(len(train_df))
test_xgb = np.zeros(len(test_df))

# LightGBM Parameters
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

# CatBoost Parameters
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

# XGBoost Parameters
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

for fold, (trn_idx, val_idx) in enumerate(folds.split(X, y)):
    X_train, y_train = X.iloc[trn_idx], y.iloc[trn_idx]
    X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

    # Train LightGBM
    model_lgb = lgb.LGBMClassifier(**lgb_params, n_estimators=1500)
    model_lgb.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
    )
    oof_lgb[val_idx] = model_lgb.predict_proba(X_val)[:, 1]
    test_lgb += model_lgb.predict_proba(X_test)[:, 1] / n_splits

    # Train CatBoost
    model_cb = CatBoostClassifier(**cb_params)
    model_cb.fit(
        X_train, y_train,
        eval_set=(X_val, y_val),
        early_stopping_rounds=50,
        verbose=False
    )
    oof_cb[val_idx] = model_cb.predict_proba(X_val)[:, 1]
    test_cb += model_cb.predict_proba(X_test)[:, 1] / n_splits

    # Train XGBoost
    model_xgb = xgb.XGBClassifier(**xgb_params)
    model_xgb.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )
    oof_xgb[val_idx] = model_xgb.predict_proba(X_val)[:, 1]
    test_xgb += model_xgb.predict_proba(X_test)[:, 1] / n_splits

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from scipy.optimize import minimize

# Calibrate each model independently using Isotonic Regression
calibrator_lgb = IsotonicRegression(out_of_bounds='clip')
oof_lgb_cal = calibrator_lgb.fit_transform(oof_lgb, y)
test_lgb_cal = calibrator_lgb.transform(test_lgb)

calibrator_cb = IsotonicRegression(out_of_bounds='clip')
oof_cb_cal = calibrator_cb.fit_transform(oof_cb, y)
test_cb_cal = calibrator_cb.transform(test_cb)

calibrator_xgb = IsotonicRegression(out_of_bounds='clip')
oof_xgb_cal = calibrator_xgb.fit_transform(oof_xgb, y)
test_xgb_cal = calibrator_xgb.transform(test_xgb)

oof_matrix = np.column_stack([oof_lgb_cal, oof_cb_cal, oof_xgb_cal])
test_matrix = np.column_stack([test_lgb_cal, test_cb_cal, test_xgb_cal])

# Objective function for joint weight optimization and clipping threshold
def loss_func(params):
    w = params[:3]
    eps = params[3]
    pred = np.dot(oof_matrix, w)
    pred_clipped = np.clip(pred, eps, 1.0 - eps)
    return log_loss(y, pred_clipped)

# Initial parameters: equal weights and eps = 1e-15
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

best_weights = opt_res.x[:3]
best_weights = best_weights / np.sum(best_weights)
best_eps = opt_res.x[3]

# Compute optimal OOF and test predictions
oof_preds = np.clip(np.dot(oof_matrix, best_weights), best_eps, 1.0 - best_eps)
test_preds = np.clip(np.dot(test_matrix, best_weights), best_eps, 1.0 - best_eps)

final_validation_score = log_loss(y, oof_preds)

# Save submission
submission = pd.DataFrame({'Activity': test_preds})
submission.to_csv('submission.csv', index=False)

print(f'Final Validation Performance: {final_validation_score}')