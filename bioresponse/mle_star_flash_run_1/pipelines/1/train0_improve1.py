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
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

# Clip predictions to prevent numerical instability and transform to logit space
eps = 1e-15
oof_models = [oof_lgb, oof_cb, oof_xgb]
test_models = [test_lgb, test_cb, test_xgb]

X_oof_logit = np.column_stack([logit(np.clip(p, eps, 1.0 - eps)) for p in oof_models])
X_test_logit = np.column_stack([logit(np.clip(p, eps, 1.0 - eps)) for p in test_models])

# Train L2-regularized Logistic Regression meta-learner on logit space
meta_learner = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
meta_learner.fit(X_oof_logit, y)

# Predict calibrated probabilities in probability space
oof_preds = meta_learner.predict_proba(X_oof_logit)[:, 1]
test_preds = meta_learner.predict_proba(X_test_logit)[:, 1]

final_validation_score = log_loss(y, oof_preds)

# Save submission
submission = pd.DataFrame({'Activity': test_preds})
submission.to_csv('submission.csv', index=False)

print(f'Final Validation Performance: {final_validation_score}')