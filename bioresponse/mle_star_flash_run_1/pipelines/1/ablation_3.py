import numpy as np
import pandas as pd
from scipy.stats import skew
from scipy.optimize import minimize
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import TruncatedSVD
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb
from catboost import CatBoostClassifier
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# 1. Load Data
train_path = './input/train.csv'
train_df = pd.read_csv(train_path)

target_col = 'Activity'
raw_feature_cols = [col for col in train_df.columns if col != target_col]
X_raw = train_df[raw_feature_cols].copy()
y = train_df[target_col].values

# 2. Build Candidate Feature Groups

# A. Quantile-based Row Summary Statistics
n_quantiles = min(1000, len(X_raw))
qt = QuantileTransformer(n_quantiles=n_quantiles, output_distribution='uniform', random_state=42)
X_rank = qt.fit_transform(X_raw.to_numpy(dtype=np.float32))

def extract_quantile_row_stats(rank_mat, orig_df, prefix='qrow_'):
    stats = pd.DataFrame(index=orig_df.index)
    stats[f'{prefix}mean'] = np.mean(rank_mat, axis=1)
    stats[f'{prefix}std'] = np.std(rank_mat, axis=1)
    stats[f'{prefix}skew'] = skew(rank_mat, axis=1)
    q25 = np.percentile(rank_mat, 25, axis=1)
    q50 = np.percentile(rank_mat, 50, axis=1)
    q75 = np.percentile(rank_mat, 75, axis=1)
    stats[f'{prefix}q25'] = q25
    stats[f'{prefix}median'] = q50
    stats[f'{prefix}q75'] = q75
    stats[f'{prefix}iqr'] = q75 - q25
    stats[f'{prefix}min'] = np.min(rank_mat, axis=1)
    stats[f'{prefix}max'] = np.max(rank_mat, axis=1)
    return stats

df_quantile_stats = extract_quantile_row_stats(X_rank, X_raw)

# B. Scaled Data Representation for Geometric/Manifold Features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw.to_numpy(dtype=np.float32))

# C. Nearest Neighbors Local Manifold Features
max_k = 15
nn = NearestNeighbors(n_neighbors=max_k + 1, metric='euclidean', n_jobs=-1)
nn.fit(X_scaled)
dists_raw, idxs_raw = nn.kneighbors(X_scaled, n_neighbors=max_k + 1)
dists, idxs = dists_raw[:, 1:], idxs_raw[:, 1:]

df_knn = pd.DataFrame(index=X_raw.index)
for k in [5, 15]:
    sub_dists = dists[:, :k]
    df_knn[f'knn_{k}_mean_dist'] = np.mean(sub_dists, axis=1)
    df_knn[f'knn_{k}_min_dist'] = np.min(sub_dists, axis=1)
    df_knn[f'knn_{k}_max_dist'] = np.max(sub_dists, axis=1)
    df_knn[f'knn_{k}_dist_ratio'] = sub_dists[:, -1] / (sub_dists[:, 0] + 1e-8)
    
    centroids = np.mean(X_scaled[idxs[:, :k]], axis=1)
    df_knn[f'knn_{k}_centroid_dist'] = np.linalg.norm(X_scaled - centroids, axis=1)
    
    sample_norm = np.linalg.norm(X_scaled, axis=1)
    centroid_norm = np.linalg.norm(centroids, axis=1)
    dot_product = np.sum(X_scaled * centroids, axis=1)
    df_knn[f'knn_{k}_centroid_cosine'] = dot_product / (sample_norm * centroid_norm + 1e-8)

# D. TruncatedSVD Components on Scaled Descriptors
n_components = min(15, len(raw_feature_cols))
svd = TruncatedSVD(n_components=n_components, random_state=42)
df_svd = pd.DataFrame(
    svd.fit_transform(X_scaled),
    index=X_raw.index,
    columns=[f'scaled_svd_{i}' for i in range(n_components)]
)

# 3. Model Training & Evaluation Routine
def evaluate_feature_set(X_data, y_data, n_splits=5, seed=42):
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    
    oof_lgb = np.zeros(len(y_data))
    oof_cb = np.zeros(len(y_data))
    oof_xgb = np.zeros(len(y_data))

    lgb_params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'boosting_type': 'gbdt',
        'learning_rate': 0.03,
        'num_leaves': 31,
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

    for fold, (trn_idx, val_idx) in enumerate(folds.split(X_data, y_data)):
        X_tr, y_tr = X_data.iloc[trn_idx], y_data[trn_idx]
        X_va, y_va = X_data.iloc[val_idx], y_data[val_idx]

        # LightGBM
        model_lgb = lgb.LGBMClassifier(**lgb_params, n_estimators=1500)
        model_lgb.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
        )
        oof_lgb[val_idx] = model_lgb.predict_proba(X_va)[:, 1]

        # CatBoost
        model_cb = CatBoostClassifier(**cb_params)
        model_cb.fit(
            X_tr, y_tr,
            eval_set=(X_va, y_va),
            early_stopping_rounds=50,
            verbose=False
        )
        oof_cb[val_idx] = model_cb.predict_proba(X_va)[:, 1]

        # XGBoost
        model_xgb = xgb.XGBClassifier(**xgb_params)
        model_xgb.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            verbose=False
        )
        oof_xgb[val_idx] = model_xgb.predict_proba(X_va)[:, 1]

    # Post-processing: Isotonic Calibration & SLSQP Optimization
    cal_lgb = IsotonicRegression(out_of_bounds='clip').fit_transform(oof_lgb, y_data)
    cal_cb = IsotonicRegression(out_of_bounds='clip').fit_transform(oof_cb, y_data)
    cal_xgb = IsotonicRegression(out_of_bounds='clip').fit_transform(oof_xgb, y_data)
    oof_mat = np.column_stack([cal_lgb, cal_cb, cal_xgb])

    def loss_func(params):
        w = params[:3]
        eps = params[3]
        pred = np.clip(np.dot(oof_mat, w), eps, 1.0 - eps)
        return log_loss(y_data, pred)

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

    best_w = opt_res.x[:3] / np.sum(opt_res.x[:3])
    best_eps = opt_res.x[3]
    final_oof = np.clip(np.dot(oof_mat, best_w), best_eps, 1.0 - best_eps)
    return log_loss(y_data, final_oof)

# 4. Define Ablation Configurations
configs = {
    "Full Proposed Feature Set (Raw + Quantile Stats + KNN Manifold + SVD)": pd.concat([X_raw, df_quantile_stats, df_knn, df_svd], axis=1),
    "Without KNN Manifold Features (Raw + Quantile Stats + SVD)": pd.concat([X_raw, df_quantile_stats, df_svd], axis=1),
    "Without SVD Components (Raw + Quantile Stats + KNN Manifold)": pd.concat([X_raw, df_quantile_stats, df_knn], axis=1),
    "Without Quantile Stats (Raw + KNN Manifold + SVD)": pd.concat([X_raw, df_knn, df_svd], axis=1),
    "Baseline Raw Features Only": X_raw
}

# 5. Run Ablation Experiments
results = {}
print("Starting Ablation Study on Newly Introduced Feature Sets...\n")

for name, feature_df in configs.items():
    score = evaluate_feature_set(feature_df, y)
    results[name] = score
    print(f"[{name}] -> Log Loss: {score:.6f} (Features: {feature_df.shape[1]})")

# 6. Summary and Analysis
full_score = results["Full Proposed Feature Set (Raw + Quantile Stats + KNN Manifold + SVD)"]
best_config = min(results, key=results.get)

# Calculate degradation when each part is removed from full set
impact_knn = results["Without KNN Manifold Features (Raw + Quantile Stats + SVD)"] - full_score
impact_svd = results["Without SVD Components (Raw + Quantile Stats + KNN Manifold)"] - full_score
impact_quantile = results["Without Quantile Stats (Raw + KNN Manifold + SVD)"] - full_score

impacts = {
    "Quantile Row Summary Stats": impact_quantile,
    "k-NN Local Manifold Geometry Features": impact_knn,
    "TruncatedSVD Linear Manifold Components": impact_svd
}

most_critical_component = max(impacts, key=impacts.get)

print("\n" + "="*80)
print("ABLATION STUDY RESULTS SUMMARY")
print("="*80)
for name, score in results.items():
    delta = score - full_score
    print(f"{name:<70} | Log Loss: {score:.6f} | Delta vs Full: {delta:+.6f}")
print("="*80)

print("\n--- Component Impact Analysis ---")
for comp, diff in sorted(impacts.items(), key=lambda x: x[1], reverse=True):
    print(f"Impact of removing {comp}: +{diff:.6f} log loss degradation")

print(f"\nBest Overall Configuration: {best_config} (Score: {results[best_config]:.6f})")
print(f"Most Critical Feature Component: {most_critical_component} (Causes highest loss degradation of +{impacts[most_critical_component]:.6f} when removed)")