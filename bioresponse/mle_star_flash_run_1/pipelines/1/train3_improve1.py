import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
import lightgbm as lgb
from scipy.optimize import minimize
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
import xgboost as xgb

# 1. Load data
train_path = './input/train.csv'
test_path = './input/test.csv'

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

target_col = 'Activity'
feature_cols = [col for col in train_df.columns if col != target_col]

X = train_df[feature_cols].copy()
y = train_df[target_col].values.astype(int)
X_test = test_df[feature_cols].copy()

# 2. Fast Vectorized Row-wise Summary Statistics
def extract_row_stats(df, cols):
    mat = df[cols].to_numpy(dtype=np.float32)
    stats = pd.DataFrame(index=df.index)
    stats['row_mean'] = np.mean(mat, axis=1)
    stats['row_std'] = np.std(mat, axis=1)
    stats['row_min'] = np.min(mat, axis=1)
    stats['row_max'] = np.max(mat, axis=1)
    stats['row_sum'] = np.sum(mat, axis=1)
    stats['row_nonzero_count'] = np.count_nonzero(mat, axis=1)
    return stats

stats_train = extract_row_stats(X, feature_cols)
stats_test = extract_row_stats(X_test, feature_cols)

# 3. TruncatedSVD Dimensionality Reduction
n_components = 20
svd = TruncatedSVD(n_components=n_components, random_state=42)
svd_train = pd.DataFrame(
    svd.fit_transform(X[feature_cols]),
    index=X.index,
    columns=[f'svd_{i}' for i in range(n_components)]
)
svd_test = pd.DataFrame(
    svd.transform(X_test[feature_cols]),
    index=X_test.index,
    columns=[f'svd_{i}' for i in range(n_components)]
)

# Combine features
X_full = pd.concat([X, stats_train, svd_train], axis=1)
X_test_full = pd.concat([X_test, stats_test, svd_test], axis=1)

# 4. Stratified K-Fold Cross-Validation Setup
n_splits = 5
folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

oof_lgb = np.zeros(len(train_df))
test_lgb = np.zeros(len(test_df))

oof_xgb = np.zeros(len(train_df))
test_xgb = np.zeros(len(test_df))

oof_cb = np.zeros(len(train_df))
test_cb = np.zeros(len(test_df))

# Optimized Model Hyperparameters
lgb_params = {
    'objective': 'binary',
    'metric': 'binary_logloss',
    'boosting_type': 'gbdt',
    'learning_rate': 0.03,
    'num_leaves': 31,
    'max_depth': 6,
    'feature_fraction': 0.6,
    'bagging_fraction': 0.8,
    'bagging_freq': 1,
    'lambda_l1': 0.1,
    'lambda_l2': 1.0,
    'random_state': 42,
    'verbose': -1,
    'n_jobs': -1
}

xgb_params = {
    'n_estimators': 1200,
    'learning_rate': 0.03,
    'max_depth': 5,
    'subsample': 0.8,
    'colsample_bytree': 0.6,
    'reg_alpha': 0.1,
    'reg_lambda': 1.0,
    'tree_method': 'hist',
    'eval_metric': 'logloss',
    'random_state': 42,
    'n_jobs': -1
}

cb_params = {
    'iterations': 1200,
    'learning_rate': 0.03,
    'depth': 5,
    'loss_function': 'Logloss',
    'eval_metric': 'Logloss',
    'rsm': 0.6,
    'subsample': 0.8,
    'l2_leaf_reg': 3.0,
    'random_seed': 42,
    'verbose': False,
    'thread_count': -1
}

for fold, (trn_idx, val_idx) in enumerate(folds.split(X_full, y)):
    X_train, y_train = X_full.iloc[trn_idx], y[trn_idx]
    X_val, y_val = X_full.iloc[val_idx], y[val_idx]
    
    # Train LightGBM
    model_lgb = lgb.LGBMClassifier(**lgb_params, n_estimators=1200)
    model_lgb.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
    )
    oof_lgb[val_idx] = model_lgb.predict_proba(X_val)[:, 1]
    test_lgb += model_lgb.predict_proba(X_test_full)[:, 1] / n_splits
    
    # Train XGBoost
    model_xgb = xgb.XGBClassifier(**xgb_params, early_stopping_rounds=50)
    model_xgb.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )
    oof_xgb[val_idx] = model_xgb.predict_proba(X_val)[:, 1]
    test_xgb += model_xgb.predict_proba(X_test_full)[:, 1] / n_splits
    
    # Train CatBoost
    model_cb = CatBoostClassifier(**cb_params, early_stopping_rounds=50)
    model_cb.fit(
        X_train, y_train,
        eval_set=(X_val, y_val),
        verbose=False
    )
    oof_cb[val_idx] = model_cb.predict_proba(X_val)[:, 1]
    test_cb += model_cb.predict_proba(X_test_full)[:, 1] / n_splits

# 5. Optimize Blending Weights and Probability Clipping Threshold
oof_matrix = np.column_stack([oof_lgb, oof_xgb, oof_cb])
test_matrix = np.column_stack([test_lgb, test_xgb, test_cb])

def loss_func(params):
    w = params[:3]
    eps = params[3]
    w_norm = w / (np.sum(w) + 1e-12)
    pred = np.dot(oof_matrix, w_norm)
    pred_clipped = np.clip(pred, eps, 1.0 - eps)
    return log_loss(y, pred_clipped)

init_params = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.005]
bounds = [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (1e-6, 0.05)]
constraints = ({'type': 'eq', 'fun': lambda p: np.sum(p[:3]) - 1.0})

opt_res = minimize(
    loss_func,
    init_params,
    method='SLSQP',
    bounds=bounds,
    constraints=constraints,
    options={'maxiter': 500, 'ftol': 1e-9}
)

best_weights = opt_res.x[:3] / np.sum(opt_res.x[:3])
best_eps = opt_res.x[3]

oof_preds = np.clip(np.dot(oof_matrix, best_weights), best_eps, 1.0 - best_eps)
test_preds = np.clip(np.dot(test_matrix, best_weights), best_eps, 1.0 - best_eps)

final_validation_score = log_loss(y, oof_preds)

# 6. Save submission
submission = pd.DataFrame({'Activity': test_preds})
submission.to_csv('submission.csv', index=False)

print(f'Final Validation Performance: {final_validation_score}')