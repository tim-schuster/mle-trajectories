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

from sklearn.preprocessing import QuantileTransformer
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
import numpy as np
import pandas as pd

# 1. Quantile transformation to remove heteroskedastic scale differences
qt = QuantileTransformer(output_distribution='uniform', random_state=42, n_quantiles=min(1000, len(X)))
q_train_mat = qt.fit_transform(X[feature_cols]).astype(np.float32)
q_test_mat = qt.transform(X_test[feature_cols]).astype(np.float32)

# 2. Extract profile-level informational metrics and row statistics on quantile representations
def extract_quantile_profile_stats(q_mat, raw_df, cols):
    stats = pd.DataFrame(index=raw_df.index)
    
    # Rank-normalized row statistics
    stats['q_row_mean'] = np.mean(q_mat, axis=1)
    stats['q_row_std'] = np.std(q_mat, axis=1)
    stats['q_row_min'] = np.min(q_mat, axis=1)
    stats['q_row_max'] = np.max(q_mat, axis=1)
    stats['q_row_skew'] = pd.DataFrame(q_mat).skew(axis=1).values
    
    # L2 energy
    stats['q_row_l2_norm'] = np.linalg.norm(q_mat, axis=1)
    
    # Multi-threshold extreme tail activations
    stats['q_tail_gt_90'] = np.mean(q_mat > 0.90, axis=1)
    stats['q_tail_gt_95'] = np.mean(q_mat > 0.95, axis=1)
    stats['q_tail_lt_10'] = np.mean(q_mat < 0.10, axis=1)
    stats['q_tail_lt_05'] = np.mean(q_mat < 0.05, axis=1)
    
    # Row-wise Shannon entropy over normalized descriptor activation profiles
    p = q_mat / (np.sum(q_mat, axis=1, keepdims=True) + 1e-12)
    stats['q_row_entropy'] = -np.sum(p * np.log(p + 1e-12), axis=1)
    
    return stats

q_stats_train = extract_quantile_profile_stats(q_train_mat, X, feature_cols)
q_stats_test = extract_quantile_profile_stats(q_test_mat, X_test, feature_cols)

# 3. Local manifold density features derived from fast NearestNeighbors in low-dimensional PCA space
n_pca_components = min(15, len(feature_cols))
pca = PCA(n_components=n_pca_components, random_state=42)
pca_train = pca.fit_transform(q_train_mat)
pca_test = pca.transform(q_test_mat)

k_list = [5, 15, 30]
max_k = max(k_list)

nn = NearestNeighbors(n_neighbors=max_k + 1, metric='euclidean', n_jobs=-1)
nn.fit(pca_train)

distances_train, _ = nn.kneighbors(pca_train)
distances_test, _ = nn.kneighbors(pca_test, n_neighbors=max_k)

# Exclude distance to self (index 0) for training set
distances_train = distances_train[:, 1:]

density_train = pd.DataFrame(index=X.index)
density_test = pd.DataFrame(index=X_test.index)

for k in k_list:
    train_k_dist = distances_train[:, :k]
    test_k_dist = distances_test[:, :k]
    
    # Distance mean and dispersion
    density_train[f'knn_{k}_dist_mean'] = np.mean(train_k_dist, axis=1)
    density_train[f'knn_{k}_dist_std'] = np.std(train_k_dist, axis=1)
    density_train[f'knn_{k}_dist_dispersion'] = density_train[f'knn_{k}_dist_std'] / (density_train[f'knn_{k}_dist_mean'] + 1e-8)
    
    density_test[f'knn_{k}_dist_mean'] = np.mean(test_k_dist, axis=1)
    density_test[f'knn_{k}_dist_std'] = np.std(test_k_dist, axis=1)
    density_test[f'knn_{k}_dist_dispersion'] = density_test[f'knn_{k}_dist_std'] / (density_test[f'knn_{k}_dist_mean'] + 1e-8)

# 4. Append entropy, neighborhood density, and rank-normalized row statistics to the feature sets
X = pd.concat([X, q_stats_train, density_train], axis=1)
X_test = pd.concat([X_test, q_stats_test, density_test], axis=1)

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