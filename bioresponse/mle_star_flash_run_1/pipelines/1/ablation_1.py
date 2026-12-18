import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
import lightgbm as lgb
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
import xgboost as xgb

# 1. Load Training Data Only
train_path = './input/train.csv'
train_df = pd.read_csv(train_path)

target_col = 'Activity'
feature_cols = [col for col in train_df.columns if col != target_col]

X = train_df[feature_cols]
y = train_df[target_col].values

# Stratified K-Fold setup
n_splits = 5
folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

oof_lgb = np.zeros(len(train_df))
oof_cb = np.zeros(len(train_df))
oof_xgb = np.zeros(len(train_df))

# Base Model Hyperparameters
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

# 2. Train Base Models to Generate Out-of-Fold (OOF) Predictions
for fold, (trn_idx, val_idx) in enumerate(folds.split(X, y)):
    X_train, y_train = X.iloc[trn_idx], y[trn_idx]
    X_val, y_val = X.iloc[val_idx], y[val_idx]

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

# 3. Ablation Study on Post-Processing & Calibration Pipeline
# Define calibration using out-of-fold Isotonic Regression
calibrator_lgb = IsotonicRegression(out_of_bounds='clip')
oof_lgb_cal = calibrator_lgb.fit_transform(oof_lgb, y)

calibrator_cb = IsotonicRegression(out_of_bounds='clip')
oof_cb_cal = calibrator_cb.fit_transform(oof_cb, y)

calibrator_xgb = IsotonicRegression(out_of_bounds='clip')
oof_xgb_cal = calibrator_xgb.fit_transform(oof_xgb, y)

oof_matrix_cal = np.column_stack([oof_lgb_cal, oof_cb_cal, oof_xgb_cal])
oof_matrix_raw = np.column_stack([oof_lgb, oof_cb, oof_xgb])


def optimize_weights_and_clip(matrix, y_true, optimize_weights=True, optimize_eps=True):
    if optimize_weights and optimize_eps:
        def loss_func(params):
            w = params[:3]
            eps = params[3]
            pred = np.dot(matrix, w)
            pred_clipped = np.clip(pred, eps, 1.0 - eps)
            return log_loss(y_true, pred_clipped)

        init_params = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1e-15]
        bounds = [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (1e-15, 1e-2)]
        constraints = ({'type': 'eq', 'fun': lambda p: np.sum(p[:3]) - 1.0})
        res = minimize(loss_func, init_params, method='SLSQP', bounds=bounds, constraints=constraints)
        w = res.x[:3] / np.sum(res.x[:3])
        eps = res.x[3]
        preds = np.clip(np.dot(matrix, w), eps, 1.0 - eps)
    elif optimize_weights and not optimize_eps:
        def loss_func(w):
            pred = np.dot(matrix, w)
            pred_clipped = np.clip(pred, 1e-15, 1.0 - 1e-15)
            return log_loss(y_true, pred_clipped)

        init_w = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
        bounds = [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)]
        constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
        res = minimize(loss_func, init_w, method='SLSQP', bounds=bounds, constraints=constraints)
        w = res.x / np.sum(res.x)
        preds = np.clip(np.dot(matrix, w), 1e-15, 1.0 - 1e-15)
    elif not optimize_weights and optimize_eps:
        w = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
        pred_base = np.dot(matrix, w)

        def loss_func(eps):
            pred_clipped = np.clip(pred_base, eps[0], 1.0 - eps[0])
            return log_loss(y_true, pred_clipped)

        res = minimize(loss_func, [1e-15], method='Nelder-Mead', bounds=[(1e-15, 1e-2)])
        eps = res.x[0]
        preds = np.clip(pred_base, eps, 1.0 - eps)
    else:
        w = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
        preds = np.clip(np.dot(matrix, w), 1e-15, 1.0 - 1e-15)

    return log_loss(y_true, preds)


# Run Ablations
results = {}

# 1. Full Solution: Isotonic Calibration + SLSQP Weight Optimization + Probability Clipping Optimization
score_full = optimize_weights_and_clip(oof_matrix_cal, y, optimize_weights=True, optimize_eps=True)
results['Full Solution (Isotonic Calibration + SLSQP Weights + Clip Optimization)'] = score_full

# 2. Ablation 1: Without Isotonic Calibration (Raw OOF + SLSQP Weights + Clip Optimization)
score_no_iso = optimize_weights_and_clip(oof_matrix_raw, y, optimize_weights=True, optimize_eps=True)
results['Without Isotonic Calibration'] = score_no_iso

# 3. Ablation 2: Without Weight Optimization (Isotonic Calibration + Equal Weights + Clip Optimization)
score_no_weights = optimize_weights_and_clip(oof_matrix_cal, y, optimize_weights=False, optimize_eps=True)
results['Without SLSQP Weight Optimization (Equal Weights)'] = score_no_weights

# 4. Ablation 3: Without Probability Clipping Optimization (Isotonic Calibration + SLSQP Weights + Fixed 1e-15)
score_no_clip = optimize_weights_and_clip(oof_matrix_cal, y, optimize_weights=True, optimize_eps=False)
results['Without Probability Clipping Optimization'] = score_no_clip

# 5. Baseline: Simple Raw Equal Average (No Isotonic + Equal Weights + Fixed 1e-15)
score_naive = optimize_weights_and_clip(oof_matrix_raw, y, optimize_weights=False, optimize_eps=False)
results['Naive Baseline (Raw Probabilities + Equal Weights + Fixed 1e-15)'] = score_naive

# Print Ablation Performance Results
print('=' * 80)
print('ABLATION STUDY: POST-PROCESSING & CALIBRATION COMPONENTS')
print('=' * 80)
for name, score in results.items():
    diff = score - score_full
    diff_str = f'+{diff:.6f}' if diff > 0 else f'{diff:.6f}'
    print(f'{name:<70} | Log Loss: {score:.6f} | Delta: {diff_str}')
print('=' * 80)

# Determine the most influential component
degradations = {
    'Isotonic Regression Calibration': score_no_iso - score_full,
    'SLSQP Weight Optimization': score_no_weights - score_full,
    'Probability Clipping Optimization': score_no_clip - score_full
}

most_important_component = max(degradations, key=degradations.get)
print(f'\nMost critical component contributing to performance improvement: {most_important_component} '
      f'(Degradation when removed: +{degradations[most_important_component]:.6f} log loss)')