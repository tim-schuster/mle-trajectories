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

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
import numpy as np

# Stratified K-Fold setup
n_splits = 5
seeds = [42, 2024]
folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

# OOF and Test prediction arrays for each model family
oof_lgb = np.zeros(len(train_df))
test_lgb = np.zeros(len(test_df))

oof_cb = np.zeros(len(train_df))
test_cb = np.zeros(len(test_df))

oof_xgb = np.zeros(len(train_df))
test_xgb = np.zeros(len(test_df))

oof_et = np.zeros(len(train_df))
test_et = np.zeros(len(test_df))

oof_mlp = np.zeros(len(train_df))
test_mlp = np.zeros(len(test_df))

# Base Hyperparameters for Tree Models
lgb_base_params = {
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
    'verbose': -1,
    'n_jobs': -1
}

cb_base_params = {
    'iterations': 1500,
    'learning_rate': 0.03,
    'depth': 6,
    'loss_function': 'Logloss',
    'eval_metric': 'Logloss',
    'rsm': 0.6,
    'l2_leaf_reg': 3.0,
    'verbose': False
}

xgb_base_params = {
    'n_estimators': 1500,
    'learning_rate': 0.03,
    'max_depth': 6,
    'subsample': 0.8,
    'colsample_bytree': 0.6,
    'reg_alpha': 0.1,
    'reg_lambda': 1.0,
    'tree_method': 'hist',
    'eval_metric': 'logloss',
    'early_stopping_rounds': 50
}

for fold, (trn_idx, val_idx) in enumerate(folds.split(X, y)):
    X_train, y_train = X.iloc[trn_idx], y.iloc[trn_idx]
    X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

    fold_oof_lgb = np.zeros(len(val_idx))
    fold_test_lgb = np.zeros(len(test_df))

    fold_oof_cb = np.zeros(len(val_idx))
    fold_test_cb = np.zeros(len(test_df))

    fold_oof_xgb = np.zeros(len(val_idx))
    fold_test_xgb = np.zeros(len(test_df))

    fold_oof_et = np.zeros(len(val_idx))
    fold_test_et = np.zeros(len(test_df))

    fold_oof_mlp = np.zeros(len(val_idx))
    fold_test_mlp = np.zeros(len(test_df))

    for seed in seeds:
        # Train LightGBM with seed averaging
        lgb_params = {**lgb_base_params, 'random_state': seed}
        model_lgb = lgb.LGBMClassifier(**lgb_params, n_estimators=1500)
        model_lgb.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
        )
        fold_oof_lgb += model_lgb.predict_proba(X_val)[:, 1] / len(seeds)
        fold_test_lgb += model_lgb.predict_proba(X_test)[:, 1] / len(seeds)

        # Train CatBoost with seed averaging
        cb_params = {**cb_base_params, 'random_seed': seed}
        model_cb = CatBoostClassifier(**cb_params)
        model_cb.fit(
            X_train, y_train,
            eval_set=(X_val, y_val),
            early_stopping_rounds=50,
            verbose=False
        )
        fold_oof_cb += model_cb.predict_proba(X_val)[:, 1] / len(seeds)
        fold_test_cb += model_cb.predict_proba(X_test)[:, 1] / len(seeds)

        # Train XGBoost with seed averaging
        xgb_params = {**xgb_base_params, 'random_state': seed}
        model_xgb = xgb.XGBClassifier(**xgb_params)
        model_xgb.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        fold_oof_xgb += model_xgb.predict_proba(X_val)[:, 1] / len(seeds)
        fold_test_xgb += model_xgb.predict_proba(X_test)[:, 1] / len(seeds)

        # Train ExtraTreesClassifier with regularization
        model_et = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('clf', ExtraTreesClassifier(
                n_estimators=300,
                max_depth=12,
                min_samples_split=5,
                min_samples_leaf=2,
                max_features=0.6,
                random_state=seed,
                n_jobs=-1
            ))
        ])
        model_et.fit(X_train, y_train)
        fold_oof_et += model_et.predict_proba(X_val)[:, 1] / len(seeds)
        fold_test_et += model_et.predict_proba(X_test)[:, 1] / len(seeds)

        # Train Calibrated Regularized MLP
        base_mlp = MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation='relu',
            alpha=0.01,
            batch_size=128,
            learning_rate_init=0.003,
            max_iter=200,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=15,
            random_state=seed
        )
        model_mlp_pipe = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('mlp', base_mlp)
        ])
        model_mlp = CalibratedClassifierCV(estimator=model_mlp_pipe, method='isotonic', cv=3)
        model_mlp.fit(X_train, y_train)
        fold_oof_mlp += model_mlp.predict_proba(X_val)[:, 1] / len(seeds)
        fold_test_mlp += model_mlp.predict_proba(X_test)[:, 1] / len(seeds)

    # Accumulate OOF and Test predictions
    oof_lgb[val_idx] = fold_oof_lgb
    test_lgb += fold_test_lgb / n_splits

    oof_cb[val_idx] = fold_oof_cb
    test_cb += fold_test_cb / n_splits

    oof_xgb[val_idx] = fold_oof_xgb
    test_xgb += fold_test_xgb / n_splits

    oof_et[val_idx] = fold_oof_et
    test_et += fold_test_et / n_splits

    oof_mlp[val_idx] = fold_oof_mlp
    test_mlp += fold_test_mlp / n_splits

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