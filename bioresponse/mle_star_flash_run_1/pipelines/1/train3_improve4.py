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

# Compute row-wise summary statistics across descriptor features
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

stats_train = extract_row_stats(X, feature_cols)
stats_test = extract_row_stats(X_test, feature_cols)

# Extract latent linear patterns using TruncatedSVD
n_components = min(15, len(feature_cols))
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

# Append summary statistics and manifold features to the feature sets
X = pd.concat([X, stats_train, svd_train], axis=1)
X_test = pd.concat([X_test, stats_test, svd_test], axis=1)

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb
from catboost import CatBoostClassifier
import xgboost as xgb

# 1. Feature Engineering: Top Numeric Interactions & Categorical Identification
numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = [c for c in X.columns if c not in numeric_cols]

# If all columns are numeric, identify discrete/binned columns with low unique values as categorical
if not categorical_cols:
    categorical_cols = [c for c in numeric_cols if X[c].nunique() <= 20]
    numeric_cols = [c for c in numeric_cols if c not in categorical_cols]

# Select top numeric features correlated with target for interaction engineering
if len(numeric_cols) >= 2:
    correlations = X[numeric_cols].apply(lambda s: s.corr(pd.Series(y, index=X.index))).abs()
    top_num_cols = correlations.nlargest(min(5, len(numeric_cols))).index.tolist()
    
    X_engineered = X.copy()
    X_test_engineered = X_test.copy()
    
    for i in range(len(top_num_cols)):
        for j in range(i + 1, len(top_num_cols)):
            f1, f2 = top_num_cols[i], top_num_cols[j]
            # Difference, Product, and Safe Ratio
            diff_name = f"{f1}_minus_{f2}"
            prod_name = f"{f1}_mul_{f2}"
            ratio_name = f"{f1}_div_{f2}"
            
            X_engineered[diff_name] = X_engineered[f1] - X_engineered[f2]
            X_test_engineered[diff_name] = X_test_engineered[f1] - X_test_engineered[f2]
            
            X_engineered[prod_name] = X_engineered[f1] * X_engineered[f2]
            X_test_engineered[prod_name] = X_test_engineered[f1] * X_test_engineered[f2]
            
            eps = 1e-6
            X_engineered[ratio_name] = X_engineered[f1] / (X_engineered[f2] + eps)
            X_test_engineered[ratio_name] = X_test_engineered[f1] / (X_test_engineered[f2] + eps)
else:
    X_engineered = X.copy()
    X_test_engineered = X_test.copy()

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

# LightGBM Parameters (retaining subsampling/bagging)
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

# CatBoost Parameters (Symmetric Trees, retaining subsampling via rsm/subsample)
cb_params = {
    'iterations': 1500,
    'learning_rate': 0.03,
    'depth': 6,
    'loss_function': 'Logloss',
    'eval_metric': 'Logloss',
    'rsm': 0.6,
    'subsample': 0.8,
    'l2_leaf_reg': 3.0,
    'random_seed': 42,
    'verbose': False
}

# XGBoost Parameters (Depthwise trees, retaining subsampling)
xgb_params = {
    'n_estimators': 1500,
    'learning_rate': 0.03,
    'max_depth': 6,
    'grow_policy': 'depthwise',
    'subsample': 0.8,
    'colsample_bytree': 0.6,
    'reg_alpha': 0.1,
    'reg_lambda': 1.0,
    'tree_method': 'hist',
    'eval_metric': 'logloss',
    'random_state': 42,
    'early_stopping_rounds': 50
}

# 2. Out-of-fold Training, Target Encoding & Platt Scaling Calibration
target_smooth_weight = 10.0
global_mean = y.mean()

for fold, (trn_idx, val_idx) in enumerate(folds.split(X_engineered, y)):
    X_train = X_engineered.iloc[trn_idx].copy()
    y_train = y.iloc[trn_idx]
    X_val = X_engineered.iloc[val_idx].copy()
    y_val = y.iloc[val_idx]
    X_test_fold = X_test_engineered.copy()

    # Smooth OOF & OOD-aware Target Encoding
    if categorical_cols:
        for cat in categorical_cols:
            grouped = y_train.groupby(X_train[cat])
            counts = grouped.count()
            means = grouped.mean()
            smooth_te = (counts * means + target_smooth_weight * global_mean) / (counts + target_smooth_weight)
            
            te_col_name = f"{cat}_te"
            X_train[te_col_name] = X_train[cat].map(smooth_te).fillna(global_mean)
            X_val[te_col_name] = X_val[cat].map(smooth_te).fillna(global_mean)
            X_test_fold[te_col_name] = X_test_fold[cat].map(smooth_te).fillna(global_mean)
            
            if X_train[cat].dtype == 'object' or pd.api.types.is_categorical_dtype(X_train[cat]):
                X_train.drop(columns=[cat], inplace=True)
                X_val.drop(columns=[cat], inplace=True)
                X_test_fold.drop(columns=[cat], inplace=True)

    # --- Train LightGBM ---
    model_lgb = lgb.LGBMClassifier(**lgb_params, n_estimators=1500)
    model_lgb.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
    )
    raw_val_lgb = model_lgb.predict_proba(X_val)[:, 1]
    raw_test_lgb = model_lgb.predict_proba(X_test_fold)[:, 1]

    # Platt Scaling (Logistic Calibration)
    calibrator_lgb = LogisticRegression(C=1.0, solver='lbfgs', random_state=42)
    calibrator_lgb.fit(raw_val_lgb.reshape(-1, 1), y_val)
    oof_lgb[val_idx] = calibrator_lgb.predict_proba(raw_val_lgb.reshape(-1, 1))[:, 1]
    test_lgb += calibrator_lgb.predict_proba(raw_test_lgb.reshape(-1, 1))[:, 1] / n_splits

    # --- Train CatBoost ---
    model_cb = CatBoostClassifier(**cb_params)
    model_cb.fit(
        X_train, y_train,
        eval_set=(X_val, y_val),
        early_stopping_rounds=50,
        verbose=False
    )
    raw_val_cb = model_cb.predict_proba(X_val)[:, 1]
    raw_test_cb = model_cb.predict_proba(X_test_fold)[:, 1]

    # Platt Scaling (Logistic Calibration)
    calibrator_cb = LogisticRegression(C=1.0, solver='lbfgs', random_state=42)
    calibrator_cb.fit(raw_val_cb.reshape(-1, 1), y_val)
    oof_cb[val_idx] = calibrator_cb.predict_proba(raw_val_cb.reshape(-1, 1))[:, 1]
    test_cb += calibrator_cb.predict_proba(raw_test_cb.reshape(-1, 1))[:, 1] / n_splits

    # --- Train XGBoost ---
    model_xgb = xgb.XGBClassifier(**xgb_params)
    model_xgb.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )
    raw_val_xgb = model_xgb.predict_proba(X_val)[:, 1]
    raw_test_xgb = model_xgb.predict_proba(X_test_fold)[:, 1]

    # Platt Scaling (Logistic Calibration)
    calibrator_xgb = LogisticRegression(C=1.0, solver='lbfgs', random_state=42)
    calibrator_xgb.fit(raw_val_xgb.reshape(-1, 1), y_val)
    oof_xgb[val_idx] = calibrator_xgb.predict_proba(raw_val_xgb.reshape(-1, 1))[:, 1]
    test_xgb += calibrator_xgb.predict_proba(raw_test_xgb.reshape(-1, 1))[:, 1] / n_splits

# 3. Constrained Nelder-Mead / Powell Simplex Optimization with Thresholding
eps = 1e-15
oof_matrix = np.column_stack([
    np.clip(oof_lgb, eps, 1 - eps),
    np.clip(oof_cb, eps, 1 - eps),
    np.clip(oof_xgb, eps, 1 - eps)
])

test_matrix = np.column_stack([
    np.clip(test_lgb, eps, 1 - eps),
    np.clip(test_cb, eps, 1 - eps),
    np.clip(test_xgb, eps, 1 - eps)
])

def loss_func(weights):
    w = np.array(weights)
    w = np.maximum(0, w)
    w_sum = w.sum()
    if w_sum == 0:
        w_norm = np.ones(len(w)) / len(w)
    else:
        w_norm = w / w_sum
    blend = np.dot(oof_matrix, w_norm)
    blend = np.clip(blend, eps, 1 - eps)
    return log_loss(y, blend)

initial_weights = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
bounds = [(0, 1), (0, 1), (0, 1)]

opt_res = minimize(
    loss_func,
    initial_weights,
    method='Powell',
    bounds=bounds,
    options={'maxiter': 500, 'ftol': 1e-7}
)

best_weights = np.maximum(0, opt_res.x)
best_weights /= best_weights.sum()

oof_blend = np.clip(np.dot(oof_matrix, best_weights), eps, 1 - eps)
test_blend = np.clip(np.dot(test_matrix, best_weights), eps, 1 - eps)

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