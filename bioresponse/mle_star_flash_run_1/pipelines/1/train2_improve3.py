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

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import TruncatedSVD, PCA

# 1. Global summary statistics across descriptor features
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

# 2. Correlation-based hierarchical feature clustering & group-level summary profiles
corr_mat = X[feature_cols].corr().fillna(0.0).to_numpy()
corr_dist = np.clip(1.0 - np.abs(corr_mat), 0.0, 2.0)
np.fill_diagonal(corr_dist, 0.0)
condensed_dist = squareform(corr_dist, checks=False)
link_mat = linkage(condensed_dist, method='average')

n_groups = min(8, max(2, len(feature_cols) // 4))
cluster_labels = fcluster(link_mat, t=n_groups, criterion='maxclust')

group_stats_train_list = []
group_stats_test_list = []
group_centroids_train = []
group_centroids_test = []

for grp_id in np.unique(cluster_labels):
    grp_cols = [feature_cols[i] for i, lbl in enumerate(cluster_labels) if lbl == grp_id]
    if len(grp_cols) == 0:
        continue
    
    mat_tr = X[grp_cols].to_numpy(dtype=np.float32)
    mat_te = X_test[grp_cols].to_numpy(dtype=np.float32)
    
    mean_tr = np.mean(mat_tr, axis=1)
    std_tr = np.std(mat_tr, axis=1)
    max_tr = np.max(mat_tr, axis=1)
    peak_avg_tr = max_tr / (np.abs(mean_tr) + 1e-6)
    
    mean_te = np.mean(mat_te, axis=1)
    std_te = np.std(mat_te, axis=1)
    max_te = np.max(mat_te, axis=1)
    peak_avg_te = max_te / (np.abs(mean_te) + 1e-6)
    
    grp_df_tr = pd.DataFrame({
        f'grp_{grp_id}_mean': mean_tr,
        f'grp_{grp_id}_std': std_tr,
        f'grp_{grp_id}_peak_to_avg': peak_avg_tr
    }, index=X.index)
    
    grp_df_te = pd.DataFrame({
        f'grp_{grp_id}_mean': mean_te,
        f'grp_{grp_id}_std': std_te,
        f'grp_{grp_id}_peak_to_avg': peak_avg_te
    }, index=X_test.index)
    
    group_stats_train_list.append(grp_df_tr)
    group_stats_test_list.append(grp_df_te)
    
    group_centroids_train.append(mean_tr)
    group_centroids_test.append(mean_te)

group_stats_train = pd.concat(group_stats_train_list, axis=1)
group_stats_test = pd.concat(group_stats_test_list, axis=1)

# 3. Non-linear interaction pairs and differences among top-variance group centroids
centroids_tr_mat = np.column_stack(group_centroids_train)
centroids_te_mat = np.column_stack(group_centroids_test)

centroid_vars = np.var(centroids_tr_mat, axis=0)
top_k_indices = np.argsort(-centroid_vars)[:min(4, centroids_tr_mat.shape[1])]

interactions_tr = {}
interactions_te = {}
for i in range(len(top_k_indices)):
    for j in range(i + 1, len(top_k_indices)):
        idx_a, idx_b = top_k_indices[i], top_k_indices[j]
        c_tr_a, c_tr_b = centroids_tr_mat[:, idx_a], centroids_tr_mat[:, idx_b]
        c_te_a, c_te_b = centroids_te_mat[:, idx_a], centroids_te_mat[:, idx_b]
        
        interactions_tr[f'centroid_diff_{idx_a}_{idx_b}'] = c_tr_a - c_tr_b
        interactions_te[f'centroid_diff_{idx_a}_{idx_b}'] = c_te_a - c_te_b
        
        interactions_tr[f'centroid_mult_{idx_a}_{idx_b}'] = c_tr_a * c_tr_b
        interactions_te[f'centroid_mult_{idx_a}_{idx_b}'] = c_te_a * c_te_b

interactions_train_df = pd.DataFrame(interactions_tr, index=X.index)
interactions_test_df = pd.DataFrame(interactions_te, index=X_test.index)

# 4. Lightweight low-rank linear autoencoder for scaffold anomaly features
scaler = RobustScaler()
X_scaled_tr = scaler.fit_transform(X[feature_cols].fillna(0.0))
X_scaled_te = scaler.transform(X_test[feature_cols].fillna(0.0))

ae_components = min(10, max(2, len(feature_cols) // 3))
pca_ae = PCA(n_components=ae_components, random_state=42)
latent_tr = pca_ae.fit_transform(X_scaled_tr)
latent_te = pca_ae.transform(X_scaled_te)

recon_tr = pca_ae.inverse_transform(latent_tr)
recon_te = pca_ae.inverse_transform(latent_te)

res_tr = X_scaled_tr - recon_tr
res_te = X_scaled_te - recon_te

l2_norm_tr = np.linalg.norm(res_tr, ord=2, axis=1)
l1_norm_tr = np.linalg.norm(res_tr, ord=1, axis=1)
res_var_tr = np.var(res_tr, axis=1)

l2_norm_te = np.linalg.norm(res_te, ord=2, axis=1)
l1_norm_te = np.linalg.norm(res_te, ord=1, axis=1)
res_var_te = np.var(res_te, axis=1)

p_tr = (res_tr ** 2) / (np.sum(res_tr ** 2, axis=1, keepdims=True) + 1e-8)
entropy_tr = -np.sum(p_tr * np.log(p_tr + 1e-12), axis=1)

p_te = (res_te ** 2) / (np.sum(res_te ** 2, axis=1, keepdims=True) + 1e-8)
entropy_te = -np.sum(p_te * np.log(p_te + 1e-12), axis=1)

recon_feats_train = pd.DataFrame({
    'recon_l2_norm': l2_norm_tr,
    'recon_l1_norm': l1_norm_tr,
    'recon_residual_var': res_var_tr,
    'recon_residual_entropy': entropy_tr
}, index=X.index)

recon_feats_test = pd.DataFrame({
    'recon_l2_norm': l2_norm_te,
    'recon_l1_norm': l1_norm_te,
    'recon_residual_var': res_var_te,
    'recon_residual_entropy': entropy_te
}, index=X_test.index)

# 5. Extract latent linear patterns using TruncatedSVD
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

# 6. Append all engineered features to the feature sets
X = pd.concat([
    X,
    stats_train,
    group_stats_train,
    interactions_train_df,
    recon_feats_train,
    svd_train
], axis=1)

X_test = pd.concat([
    X_test,
    stats_test,
    group_stats_test,
    interactions_test_df,
    recon_feats_test,
    svd_test
], axis=1)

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