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
from itertools import combinations
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold, f_classif
from sklearn.preprocessing import StandardScaler

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

target_col = 'Activity'
feature_cols = [col for col in train_df.columns if col != target_col]

X_raw = train_df[feature_cols].copy()
y = train_df[target_col].copy()
X_test_raw = test_df[feature_cols].copy()

# 1. Feature Standardization for Clustering and Dimensionality Reduction
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)
X_test_scaled = scaler.transform(X_test_raw)

# 2. Feature-wise Agglomerative Clustering for Descriptor Pooling
n_features = len(feature_cols)
n_clusters = min(30, max(5, n_features // 8))

feat_clustering = AgglomerativeClustering(
    n_clusters=n_clusters,
    metric='euclidean',
    linkage='ward'
)
feature_cluster_ids = feat_clustering.fit_predict(X_scaled.T)

cluster_mean_train = []
cluster_std_train = []
cluster_mean_test = []
cluster_std_test = []

for c in range(n_clusters):
    idx = np.where(feature_cluster_ids == c)[0]
    if len(idx) > 0:
        cluster_mean_train.append(np.mean(X_scaled[:, idx], axis=1, keepdims=True))
        cluster_std_train.append(np.std(X_scaled[:, idx], axis=1, keepdims=True))
        cluster_mean_test.append(np.mean(X_test_scaled[:, idx], axis=1, keepdims=True))
        cluster_std_test.append(np.std(X_test_scaled[:, idx], axis=1, keepdims=True))

cluster_feats_train = np.hstack(cluster_mean_train + cluster_std_train)
cluster_feats_test = np.hstack(cluster_mean_test + cluster_std_test)

cluster_feat_cols = (
    [f"clust_mean_{c}" for c in range(n_clusters)] +
    [f"clust_std_{c}" for c in range(n_clusters)]
)

# 3. Top-Descriptor Selection and Targeted Interaction Engineering
f_vals, _ = f_classif(np.nan_to_num(X_raw.values, nan=0.0), y)
f_vals = np.nan_to_num(f_vals, nan=0.0)

top_k = min(12, n_features)
top_feature_indices = np.argsort(f_vals)[-top_k:]

interaction_train = []
interaction_test = []
interaction_cols = []

eps = 1e-6
for i, j in combinations(top_feature_indices, 2):
    f1_train, f2_train = X_raw.iloc[:, i].values, X_raw.iloc[:, j].values
    f1_test, f2_test = X_test_raw.iloc[:, i].values, X_test_raw.iloc[:, j].values
    
    col_i_name, col_j_name = feature_cols[i], feature_cols[j]
    
    # Difference, Product, and Ratio
    diff_tr, diff_te = f1_train - f2_train, f1_test - f2_test
    prod_tr, prod_te = f1_train * f2_train, f1_test * f2_test
    ratio_tr, ratio_te = (f1_train / (f2_train + eps)), (f1_test / (f2_test + eps))
    
    interaction_train.extend([diff_tr[:, None], prod_tr[:, None], ratio_tr[:, None]])
    interaction_test.extend([diff_te[:, None], prod_te[:, None], ratio_te[:, None]])
    
    interaction_cols.extend([
        f"diff_{col_i_name}_{col_j_name}",
        f"prod_{col_i_name}_{col_j_name}",
        f"ratio_{col_i_name}_{col_j_name}"
    ])

interaction_feats_train = np.hstack(interaction_train)
interaction_feats_test = np.hstack(interaction_test)

# 4. Low-rank PCA Embeddings
n_pca = min(15, n_features, len(train_df))
pca = PCA(n_components=n_pca, random_state=42)
pca_train = pca.fit_transform(X_scaled)
pca_test = pca.transform(X_test_scaled)
pca_cols = [f"pca_{i}" for i in range(n_pca)]

# 5. Assemble Combined Feature Matrix
train_blocks = [
    X_raw,
    pd.DataFrame(cluster_feats_train, columns=cluster_feat_cols, index=train_df.index),
    pd.DataFrame(interaction_feats_train, columns=interaction_cols, index=train_df.index),
    pd.DataFrame(pca_train, columns=pca_cols, index=train_df.index)
]

test_blocks = [
    X_test_raw,
    pd.DataFrame(cluster_feats_test, columns=cluster_feat_cols, index=test_df.index),
    pd.DataFrame(interaction_feats_test, columns=interaction_cols, index=test_df.index),
    pd.DataFrame(pca_test, columns=pca_cols, index=test_df.index)
]

X_combined = pd.concat(train_blocks, axis=1)
X_test_combined = pd.concat(test_blocks, axis=1)

# Remove duplicate column names if any
X_combined = X_combined.loc[:, ~X_combined.columns.duplicated()]
X_test_combined = X_test_combined.loc[:, ~X_test_combined.columns.duplicated()]

# 6. Filtering Constant and Near-Zero Variance Features
var_selector = VarianceThreshold(threshold=1e-5)
var_selector.fit(X_combined)

selected_mask = var_selector.get_support()
selected_cols = X_combined.columns[selected_mask]

X = X_combined[selected_cols]
X_test = X_test_combined[selected_cols]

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