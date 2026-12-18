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
from scipy.stats import skew
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD, PCA, FastICA
from sklearn.feature_selection import VarianceThreshold

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

target_col = 'Activity'
feature_cols = [col for col in train_df.columns if col != target_col]

X_raw = train_df[feature_cols].copy()
y = train_df[target_col].copy()
X_test_raw = test_df[feature_cols].copy()

def compute_row_stats(df_features):
    vals = df_features.values
    stats_df = pd.DataFrame({
        'row_mean': np.mean(vals, axis=1),
        'row_std': np.std(vals, axis=1),
        'row_median': np.median(vals, axis=1),
        'row_l1_norm': np.linalg.norm(vals, ord=1, axis=1),
        'row_l2_norm': np.linalg.norm(vals, ord=2, axis=1),
        'row_nonzero_count': np.count_nonzero(vals, axis=1),
        'row_skew': skew(vals, axis=1, nan_policy='omit')
    }, index=df_features.index)
    stats_df['row_skew'] = stats_df['row_skew'].fillna(0.0)
    return stats_df

train_stats = compute_row_stats(X_raw)
test_stats = compute_row_stats(X_test_raw)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)
X_test_scaled = scaler.transform(X_test_raw)

n_comp = 6
svd = TruncatedSVD(n_components=n_comp, random_state=42)
pca = PCA(n_components=n_comp, random_state=42)
ica = FastICA(n_components=n_comp, random_state=42, max_iter=500)

svd_cols = [f'svd_comp_{i}' for i in range(n_comp)]
pca_cols = [f'pca_comp_{i}' for i in range(n_comp)]
ica_cols = [f'ica_comp_{i}' for i in range(n_comp)]

train_svd = pd.DataFrame(svd.fit_transform(X_scaled), columns=svd_cols, index=X_raw.index)
test_svd = pd.DataFrame(svd.transform(X_test_scaled), columns=svd_cols, index=X_test_raw.index)

train_pca = pd.DataFrame(pca.fit_transform(X_scaled), columns=pca_cols, index=X_raw.index)
test_pca = pd.DataFrame(pca.transform(X_test_scaled), columns=pca_cols, index=X_test_raw.index)

train_ica = pd.DataFrame(ica.fit_transform(X_scaled), columns=ica_cols, index=X_raw.index)
test_ica = pd.DataFrame(ica.transform(X_test_scaled), columns=ica_cols, index=X_test_raw.index)

X_combined = pd.concat([X_raw, train_stats, train_svd, train_pca, train_ica], axis=1)
X_test_combined = pd.concat([X_test_raw, test_stats, test_svd, test_pca, test_ica], axis=1)

var_thresh = VarianceThreshold(threshold=1e-4)
X_filtered_vals = var_thresh.fit_transform(X_combined)
X_test_filtered_vals = var_thresh.transform(X_test_combined)

selected_cols = X_combined.columns[var_thresh.get_support()]
X = pd.DataFrame(X_filtered_vals, columns=selected_cols, index=X_combined.index)
X_test = pd.DataFrame(X_test_filtered_vals, columns=selected_cols, index=X_test_combined.index)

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