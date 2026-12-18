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
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from scipy.special import logit, expit
from scipy.optimize import minimize
import lightgbm as lgb
from catboost import CatBoostClassifier
import xgboost as xgb

# 1. Feature Screening: Variance Thresholding and Mutual Information
var_thresh = VarianceThreshold(threshold=1e-4)
X_var_filtered = var_thresh.fit_transform(X)
retained_cols_var = X.columns[var_thresh.get_support()]

# Compute mutual information scores on sample for computational efficiency
sample_size = min(len(X), 5000)
sample_idx = np.random.RandomState(42).choice(len(X), size=sample_size, replace=False)
mi_scores = mutual_info_classif(
    X_var_filtered[sample_idx],
    y.iloc[sample_idx],
    random_state=42
)

# Retain top informative features (e.g. top 85% or non-zero MI features)
mi_mask = mi_scores > np.percentile(mi_scores, 15)
if np.sum(mi_mask) < 5:
    mi_mask = np.ones_like(mi_scores, dtype=bool)

selected_features = retained_cols_var[mi_mask]
X_screened = X[selected_features].copy()
X_test_screened = X_test[selected_features].copy()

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

# Training Loop
for fold, (trn_idx, val_idx) in enumerate(folds.split(X_screened, y)):
    X_train, y_train = X_screened.iloc[trn_idx], y.iloc[trn_idx]
    X_val, y_val = X_screened.iloc[val_idx], y.iloc[val_idx]

    # Train LightGBM
    model_lgb = lgb.LGBMClassifier(**lgb_params, n_estimators=1500)
    model_lgb.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
    )
    oof_lgb[val_idx] = model_lgb.predict_proba(X_val)[:, 1]
    test_lgb += model_lgb.predict_proba(X_test_screened)[:, 1] / n_splits

    # Train CatBoost
    model_cb = CatBoostClassifier(**cb_params)
    model_cb.fit(
        X_train, y_train,
        eval_set=(X_val, y_val),
        early_stopping_rounds=50,
        verbose=False
    )
    oof_cb[val_idx] = model_cb.predict_proba(X_val)[:, 1]
    test_cb += model_cb.predict_proba(X_test_screened)[:, 1] / n_splits

    # Train XGBoost
    model_xgb = xgb.XGBClassifier(**xgb_params)
    model_xgb.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )
    oof_xgb[val_idx] = model_xgb.predict_proba(X_val)[:, 1]
    test_xgb += model_xgb.predict_proba(X_test_screened)[:, 1] / n_splits

# 2. Logit-Space Transformation
eps = 1e-6
oof_lgb_logit = logit(np.clip(oof_lgb, eps, 1 - eps))
oof_cb_logit = logit(np.clip(oof_cb, eps, 1 - eps))
oof_xgb_logit = logit(np.clip(oof_xgb, eps, 1 - eps))

test_lgb_logit = logit(np.clip(test_lgb, eps, 1 - eps))
test_cb_logit = logit(np.clip(test_cb, eps, 1 - eps))
test_xgb_logit = logit(np.clip(test_xgb, eps, 1 - eps))

oof_meta_features = np.column_stack([oof_lgb_logit, oof_cb_logit, oof_xgb_logit])
test_meta_features = np.column_stack([test_lgb_logit, test_cb_logit, test_xgb_logit])

# 3. Regularized Meta-Learner in Logit-Space
oof_meta_logits = np.zeros(len(train_df))
test_meta_logits = np.zeros(len(test_df))

for fold, (trn_idx, val_idx) in enumerate(folds.split(oof_meta_features, y)):
    X_m_train, y_m_train = oof_meta_features[trn_idx], y.iloc[trn_idx]
    X_m_val = oof_meta_features[val_idx]

    meta_clf = LogisticRegression(C=1.0, penalty='l2', solver='lbfgs', random_state=42)
    meta_clf.fit(X_m_train, y_m_train)

    oof_meta_logits[val_idx] = meta_clf.decision_function(X_m_val)
    test_meta_logits += meta_clf.decision_function(test_meta_features) / n_splits

# 4. Temperature Scaling and Symmetric Clipping Optimization
def loss_func(params):
    temperature, clip_eps = params
    scaled_logits = oof_meta_logits / temperature
    calibrated_probs = expit(scaled_logits)
    clipped_probs = np.clip(calibrated_probs, clip_eps, 1.0 - clip_eps)
    return log_loss(y, clipped_probs)

init_params = [1.0, 1e-4]
bounds = [(0.1, 5.0), (1e-6, 1e-2)]
opt_res = minimize(loss_func, init_params, method='L-BFGS-B', bounds=bounds)

opt_temperature, opt_clip = opt_res.x

# Final calibrated predictions
oof_preds = np.clip(expit(oof_meta_logits / opt_temperature), opt_clip, 1.0 - opt_clip)
final_test_preds = np.clip(expit(test_meta_logits / opt_temperature), opt_clip, 1.0 - opt_clip)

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