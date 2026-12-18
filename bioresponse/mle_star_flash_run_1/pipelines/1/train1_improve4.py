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
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import mutual_info_classif

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

target_col = 'Activity'
feature_cols = [col for col in train_df.columns if col != target_col]

X = train_df[feature_cols].copy()
y = train_df[target_col].copy()
X_test = test_df[feature_cols].copy()

# 1. Standardize features for manifold & probabilistic decomposition
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_test_scaled = scaler.transform(X_test)

# 2. Gaussian Mixture Model (GMM) soft posterior probabilities & cluster distances
n_components = min(6, len(X))
gmm = GaussianMixture(n_components=n_components, covariance_type='diag', random_state=42)
gmm.fit(X_scaled)

train_gmm_probs = gmm.predict_proba(X_scaled)
test_gmm_probs = gmm.predict_proba(X_test_scaled)

# Compute Mahalanobis-like distances to GMM component centers
train_gmm_dists = np.zeros((len(X), n_components))
test_gmm_dists = np.zeros((len(X_test), n_components))
covs = gmm.covariances_ + 1e-6

for k in range(n_components):
    diff_train = X_scaled - gmm.means_[k]
    diff_test = X_test_scaled - gmm.means_[k]
    train_gmm_dists[:, k] = np.sqrt(np.sum((diff_train ** 2) / covs[k], axis=1))
    test_gmm_dists[:, k] = np.sqrt(np.sum((diff_test ** 2) / covs[k], axis=1))

gmm_prob_cols = [f'gmm_prob_{k}' for k in range(n_components)]
gmm_dist_cols = [f'gmm_dist_{k}' for k in range(n_components)]

train_gmm_df = pd.DataFrame(np.hstack([train_gmm_probs, train_gmm_dists]), 
                            columns=gmm_prob_cols + gmm_dist_cols, index=X.index)
test_gmm_df = pd.DataFrame(np.hstack([test_gmm_probs, test_gmm_dists]), 
                           columns=gmm_prob_cols + gmm_dist_cols, index=X_test.index)

# 3. Out-Of-Fold Cross-Validated Meta-Features via Diverse Base Learners
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

meta_models = {
    'lr_meta': LogisticRegression(C=0.1, max_iter=1000, random_state=42),
    'et_meta': ExtraTreesClassifier(n_estimators=100, max_depth=8, min_samples_leaf=4, n_jobs=-1, random_state=42)
}

train_meta_df = pd.DataFrame(index=X.index)
test_meta_df = pd.DataFrame(index=X_test.index)

for model_name, model in meta_models.items():
    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))
    
    for train_idx, val_idx in skf.split(X_scaled, y):
        X_tr, y_tr = X_scaled[train_idx], y.iloc[train_idx]
        X_va = X_scaled[val_idx]
        
        clf = type(model)(**model.get_params())
        clf.fit(X_tr, y_tr)
        
        oof_preds[val_idx] = clf.predict_proba(X_va)[:, 1]
        test_preds += clf.predict_proba(X_test_scaled)[:, 1] / skf.n_splits
        
    train_meta_df[model_name] = oof_preds
    test_meta_df[model_name] = test_preds

# 4. Top Mutual Information Non-Linear Feature Interactions (Ratios and Differences)
mi_scores = mutual_info_classif(X, y, random_state=42)
top_k_indices = np.argsort(mi_scores)[::-1][:min(8, len(feature_cols))]
top_features = [feature_cols[i] for i in top_k_indices]

interaction_train = pd.DataFrame(index=X.index)
interaction_test = pd.DataFrame(index=X_test.index)

for i in range(len(top_features)):
    for j in range(i + 1, len(top_features)):
        f1, f2 = top_features[i], top_features[j]
        
        # Difference
        diff_name = f'diff_{f1}_{f2}'
        interaction_train[diff_name] = X[f1] - X[f2]
        interaction_test[diff_name] = X_test[f1] - X_test[f2]
        
        # Safe non-linear ratio
        ratio_name = f'ratio_{f1}_{f2}'
        eps = 1e-6
        interaction_train[ratio_name] = (X[f1] + eps) / (X[f2].abs() + eps)
        interaction_test[ratio_name] = (X_test[f1] + eps) / (X_test[f2].abs() + eps)

# 5. Correlation-Based Redundancy Pruning on Generated Interactions
corr_matrix = interaction_train.corr().abs()
upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
cols_to_drop = [col for col in upper_tri.columns if any(upper_tri[col] > 0.95)]
interaction_train = interaction_train.drop(columns=cols_to_drop)
interaction_test = interaction_test.drop(columns=cols_to_drop)

# Concatenate all generated features
X = pd.concat([X, train_gmm_df, train_meta_df, interaction_train], axis=1)
X_test = pd.concat([X_test, test_gmm_df, test_meta_df, interaction_test], axis=1)

# Ensure numeric stability by replacing potential infinities or NaNs
X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
X_test = X_test.replace([np.inf, -np.inf], np.nan).fillna(0)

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