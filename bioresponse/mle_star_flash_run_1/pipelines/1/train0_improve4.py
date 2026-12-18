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
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

# Ensure arrays are 1D numpy arrays
oof_list = [np.asarray(oof_lgb).ravel(), np.asarray(oof_cb).ravel(), np.asarray(oof_xgb).ravel()]
test_list = [np.asarray(test_lgb).ravel(), np.asarray(test_cb).ravel(), np.asarray(test_xgb).ravel()]
y_true = np.asarray(y).ravel()

# 1. Feature Engineering for Meta-Learners
def create_meta_features(pred_list):
    preds_stack = np.column_stack(pred_list)
    eps = 1e-6
    clipped_preds = np.clip(preds_stack, eps, 1.0 - eps)
    
    # Base logits
    logits = logit(clipped_preds)
    
    # Calibrated rank percentiles
    ranks = np.column_stack([rankdata(p) / len(p) for p in pred_list])
    
    # Disagreement & Uncertainty metrics
    pred_variance = np.var(preds_stack, axis=1, keepdims=True)
    pred_mean = np.mean(preds_stack, axis=1, keepdims=True)
    clipped_mean = np.clip(pred_mean, eps, 1.0 - eps)
    pred_entropy = -(clipped_mean * np.log(clipped_mean) + (1.0 - clipped_mean) * np.log(1.0 - clipped_mean))
    pred_range = (np.max(preds_stack, axis=1) - np.min(preds_stack, axis=1))[:, np.newaxis]
    
    # Pairwise differences
    diff_01 = np.abs(pred_list[0] - pred_list[1])[:, np.newaxis]
    diff_02 = np.abs(pred_list[0] - pred_list[2])[:, np.newaxis]
    diff_12 = np.abs(pred_list[1] - pred_list[2])[:, np.newaxis]
    
    meta_features = np.hstack([
        preds_stack,
        logits,
        ranks,
        pred_variance,
        pred_entropy,
        pred_range,
        diff_01,
        diff_02,
        diff_12
    ])
    return meta_features

X_meta_oof = create_meta_features(oof_list)
X_meta_test = create_meta_features(test_list)

# 2. Hierarchical Two-Stage Meta-Learning (CV-blended LR & ExtraTrees)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

oof_meta_lr = np.zeros(len(y_true))
oof_meta_et = np.zeros(len(y_true))
test_meta_lr = np.zeros(len(X_meta_test))
test_meta_et = np.zeros(len(X_meta_test))

for train_idx, val_idx in skf.split(X_meta_oof, y_true):
    X_tr, y_tr = X_meta_oof[train_idx], y_true[train_idx]
    X_va = X_meta_oof[val_idx]
    
    # Linear Meta-Learner for global calibration
    lr = LogisticRegression(C=0.1, penalty='l2', max_iter=1000, random_state=42)
    lr.fit(X_tr, y_tr)
    oof_meta_lr[val_idx] = lr.predict_proba(X_va)[:, 1]
    test_meta_lr += lr.predict_proba(X_meta_test)[:, 1] / skf.n_splits
    
    # Non-linear Meta-Learner for regime/dominance handling
    et = ExtraTreesClassifier(
        n_estimators=150,
        max_depth=5,
        min_samples_leaf=15,
        random_state=42,
        n_jobs=-1
    )
    et.fit(X_tr, y_tr)
    oof_meta_et[val_idx] = et.predict_proba(X_va)[:, 1]
    test_meta_et += et.predict_proba(X_meta_test)[:, 1] / skf.n_splits

# 3. Nelder-Mead Joint Calibration Optimization
def apply_calibration(lr_preds, et_preds, params):
    w, temp, clip_low, clip_high = params
    w = np.clip(w, 0.0, 1.0)
    temp = np.maximum(temp, 1e-4)
    clip_low = np.clip(clip_low, 1e-7, 0.2)
    clip_high = np.clip(clip_high, 0.8, 1.0 - 1e-7)
    
    blended = w * lr_preds + (1.0 - w) * et_preds
    blended_clipped = np.clip(blended, 1e-6, 1.0 - 1e-6)
    scaled_logits = logit(blended_clipped) / temp
    scaled_probs = expit(scaled_logits)
    return np.clip(scaled_probs, clip_low, clip_high)

def objective_fn(params):
    calibrated_oof = apply_calibration(oof_meta_lr, oof_meta_et, params)
    return log_loss(y_true, calibrated_oof)

initial_params = [0.65, 1.0, 1e-4, 1.0 - 1e-4]
opt_res = minimize(objective_fn, initial_params, method='Nelder-Mead', options={'maxiter': 600, 'xatol': 1e-4})
best_params = opt_res.x

oof_preds = apply_calibration(oof_meta_lr, oof_meta_et, best_params)
test_preds = apply_calibration(test_meta_lr, test_meta_et, best_params)

final_validation_score = log_loss(y, oof_preds)

# Save submission
submission = pd.DataFrame({'Activity': test_preds})
submission.to_csv('submission.csv', index=False)

print(f'Final Validation Performance: {final_validation_score}')