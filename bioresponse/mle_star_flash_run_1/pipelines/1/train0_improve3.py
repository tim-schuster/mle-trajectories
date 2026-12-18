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

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

target_col = 'Activity'
feature_cols = [col for col in train_df.columns if col != target_col]

X = train_df[feature_cols]
y = train_df[target_col]
X_test = test_df[feature_cols]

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
from scipy.special import logit, expit
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss

# Function to build enriched logit-space meta-features
def extract_meta_features(preds_list, eps=1e-6):
    # Ensure 1D numpy arrays and bounded probabilities
    clipped_preds = [np.clip(np.asarray(p).ravel(), eps, 1.0 - eps) for p in preds_list]
    logits = [logit(p) for p in clipped_preds]
    
    features = []
    
    # 1. Base logit features
    for l in logits:
        features.append(l)
        
    # 2. Pairwise logit differences
    n_models = len(logits)
    for i in range(n_models):
        for j in range(i + 1, n_models):
            features.append(logits[i] - logits[j])
            
    # 3. Geometric and Harmonic interactions (logit transformed)
    # Geometric mean
    geom_mean = np.prod(clipped_preds, axis=0) ** (1.0 / n_models)
    features.append(logit(np.clip(geom_mean, eps, 1.0 - eps)))
    
    # Harmonic mean
    harm_mean = n_models / np.sum([1.0 / p for p in clipped_preds], axis=0)
    features.append(logit(np.clip(harm_mean, eps, 1.0 - eps)))
    
    # Arithmetic mean
    arith_mean = np.mean(clipped_preds, axis=0)
    features.append(logit(np.clip(arith_mean, eps, 1.0 - eps)))
    
    return np.column_stack(features)

# Extract meta-features for OOF and Test
oof_base_list = [oof_lgb, oof_cb, oof_xgb]
test_base_list = [test_lgb, test_cb, test_xgb]

X_meta_oof = extract_meta_features(oof_base_list)
X_meta_test = extract_meta_features(test_base_list)
y_arr = np.asarray(y).ravel()

# Cross-validated Elastic-Net Logistic Regression Meta-Learner
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
meta_oof_raw = np.zeros(len(y_arr))
meta_test_raw = np.zeros(len(X_meta_test))

for train_idx, val_idx in skf.split(X_meta_oof, y_arr):
    X_tr, y_tr = X_meta_oof[train_idx], y_arr[train_idx]
    X_va = X_meta_oof[val_idx]
    
    meta_learner = LogisticRegressionCV(
        Cs=np.logspace(-3, 3, 10),
        penalty='elasticnet',
        solver='saga',
        l1_ratios=[0.1, 0.5, 0.9],
        cv=3,
        scoring='neg_log_loss',
        max_iter=1000,
        random_state=42
    )
    meta_learner.fit(X_tr, y_tr)
    
    meta_oof_raw[val_idx] = meta_learner.predict_proba(X_va)[:, 1]
    meta_test_raw += meta_learner.predict_proba(X_meta_test)[:, 1] / skf.n_splits

# Beta Calibration on stacked probabilities: logit(p_cal) = a * log(p) + b * log(1-p) + c
def beta_calibration_fit(p_raw, y_true, eps=1e-7):
    p_clp = np.clip(p_raw, eps, 1.0 - eps)
    X_cal = np.column_stack([np.log(p_clp), -np.log(1.0 - p_clp)])
    
    def loss_func(params):
        a, b, c = params
        cal_logit = a * X_cal[:, 0] + b * X_cal[:, 1] + c
        p_cal = expit(cal_logit)
        return log_loss(y_true, np.clip(p_cal, 1e-15, 1.0 - 1e-15))
    
    init_params = [1.0, 1.0, 0.0]
    res = minimize(loss_func, init_params, method='L-BFGS-B', bounds=[(1e-4, 10.0), (1e-4, 10.0), (-5.0, 5.0)])
    return res.x

def beta_calibration_predict(p_raw, params, eps=1e-7):
    p_clp = np.clip(p_raw, eps, 1.0 - eps)
    a, b, c = params
    cal_logit = a * np.log(p_clp) - b * np.log(1.0 - p_clp) + c
    return expit(cal_logit)

# Fit Beta Calibration parameters on out-of-fold stacked predictions
calib_params = beta_calibration_fit(meta_oof_raw, y_arr)

# Apply Beta calibration with high-precision boundary clipping
oof_preds = np.clip(beta_calibration_predict(meta_oof_raw, calib_params), 1e-15, 1.0 - 1e-15)
test_preds = np.clip(beta_calibration_predict(meta_test_raw, calib_params), 1e-15, 1.0 - 1e-15)

final_validation_score = log_loss(y_arr, oof_preds)

# Save submission
submission = pd.DataFrame({'Activity': test_preds})
submission.to_csv('submission.csv', index=False)

print(f'Final Validation Performance: {final_validation_score}')