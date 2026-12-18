import os
import random
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import log_loss
from scipy.optimize import minimize
from scipy.special import expit, logit
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

warnings.filterwarnings('ignore')


def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TabularResBlock(nn.Module):
    def __init__(self, dim, dropout=0.2):
        super().__init__()
        self.norm1 = nn.BatchNorm1d(dim)
        self.linear1 = nn.Linear(dim, dim)
        self.act = nn.SiLU()
        self.dropout1 = nn.Dropout(dropout)
        self.norm2 = nn.BatchNorm1d(dim)
        self.linear2 = nn.Linear(dim, dim)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        out = self.norm1(x)
        out = self.linear1(out)
        out = self.act(out)
        out = self.dropout1(out)
        out = self.norm2(out)
        out = self.linear2(out)
        out = self.dropout2(out)
        return self.act(residual + out)


class TabularResNet(nn.Module):
    def __init__(self, in_features, hidden_dim=256, num_blocks=2, dropout=0.2):
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.BatchNorm1d(in_features),
            nn.Linear(in_features, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout)
        )
        self.blocks = nn.ModuleList([
            TabularResBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)
        ])
        self.head = nn.Sequential(
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        x = self.input_layer(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x).squeeze(-1)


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


def compute_meta_features(logits_mat):
    probs = expit(logits_mat)
    probs_clamped = np.clip(probs, 1e-12, 1.0 - 1e-12)
    entropy_per_model = -(probs_clamped * np.log(probs_clamped) + (1.0 - probs_clamped) * np.log(1.0 - probs_clamped))

    mean_logit = np.mean(logits_mat, axis=1, keepdims=True)
    var_logit = np.var(logits_mat, axis=1, keepdims=True)
    spread_logit = (np.max(logits_mat, axis=1, keepdims=True) - np.min(logits_mat, axis=1, keepdims=True))
    mean_entropy = np.mean(entropy_per_model, axis=1, keepdims=True)

    return np.hstack([logits_mat, mean_logit, var_logit, spread_logit, mean_entropy])


def main():
    seed_everything(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_path = './input/train.csv'
    test_path = './input/test.csv'

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    target_col = 'Activity'
    feature_cols = [col for col in train_df.columns if col != target_col]

    X_raw = train_df[feature_cols].copy()
    y = train_df[target_col].values
    X_test_raw = test_df[feature_cols].copy()

    # Feature Engineering: Row statistics & TruncatedSVD components
    stats_train = extract_row_stats(X_raw, feature_cols)
    stats_test = extract_row_stats(X_test_raw, feature_cols)

    n_components = min(15, len(feature_cols))
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    svd_train = pd.DataFrame(
        svd.fit_transform(X_raw[feature_cols]),
        index=X_raw.index,
        columns=[f'svd_{i}' for i in range(n_components)]
    )
    svd_test = pd.DataFrame(
        svd.transform(X_test_raw[feature_cols]),
        index=X_test_raw.index,
        columns=[f'svd_{i}' for i in range(n_components)]
    )

    X_augmented = pd.concat([X_raw, stats_train, svd_train], axis=1).values
    X_test_augmented = pd.concat([X_test_raw, stats_test, svd_test], axis=1).values

    n_models = 8
    n_splits = 5
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    oof_calibrated = np.zeros((len(train_df), n_models))
    test_calibrated = np.zeros((len(test_df), n_models))

    # Model Hyperparameter Configurations
    # 1. Standard LightGBM
    lgb_std_params = {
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
        'n_estimators': 1500,
        'random_state': 42
    }

    # 2. Randomized-Split LightGBM
    lgb_rand_params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'boosting_type': 'gbdt',
        'learning_rate': 0.03,
        'num_leaves': 48,
        'extra_trees': True,
        'path_smooth': 0.1,
        'feature_fraction': 0.3,
        'bagging_fraction': 0.8,
        'bagging_freq': 1,
        'lambda_l1': 1.0,
        'lambda_l2': 5.0,
        'verbose': -1,
        'n_estimators': 2000,
        'random_state': 42
    }

    # 3. Standard Depthwise CatBoost
    cb_std_params = {
        'loss_function': 'Logloss',
        'eval_metric': 'Logloss',
        'iterations': 1500,
        'learning_rate': 0.03,
        'depth': 6,
        'rsm': 0.6,
        'l2_leaf_reg': 3.0,
        'random_seed': 42,
        'verbose': False
    }

    # 4. MVS-Subsampled CatBoost
    cb_mvs_params = {
        'loss_function': 'Logloss',
        'eval_metric': 'Logloss',
        'iterations': 2000,
        'learning_rate': 0.03,
        'depth': 5,
        'bootstrap_type': 'MVS',
        'border_count': 128,
        'rsm': 0.4,
        'l2_leaf_reg': 5.0,
        'random_seed': 42,
        'verbose': False
    }

    # 5. Standard XGBoost
    xgb_std_params = {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'n_estimators': 1500,
        'learning_rate': 0.03,
        'max_depth': 6,
        'subsample': 0.8,
        'colsample_bytree': 0.6,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'tree_method': 'hist',
        'random_state': 42
    }

    # 6. Lossguide XGBoost
    xgb_lossguide_params = {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'learning_rate': 0.03,
        'max_depth': 6,
        'grow_policy': 'lossguide',
        'subsample': 0.8,
        'colsample_bytree': 0.4,
        'colsample_bynode': 0.7,
        'n_estimators': 2000,
        'tree_method': 'hist',
        'random_state': 42
    }

    for fold, (trn_idx, val_idx) in enumerate(skf.split(X_augmented, y)):
        X_train, y_train = X_augmented[trn_idx], y[trn_idx]
        X_val, y_val = X_augmented[val_idx], y[val_idx]
        X_test = X_test_augmented

        fold_raw_val = np.zeros((len(val_idx), n_models))
        fold_raw_test = np.zeros((len(test_df), n_models))

        # Model 0: Standard LightGBM
        m0 = lgb.LGBMClassifier(**lgb_std_params)
        m0.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
        )
        fold_raw_val[:, 0] = m0.predict_proba(X_val)[:, 1]
        fold_raw_test[:, 0] = m0.predict_proba(X_test)[:, 1]

        # Model 1: Randomized LightGBM
        m1 = lgb.LGBMClassifier(**lgb_rand_params)
        m1.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
        )
        fold_raw_val[:, 1] = m1.predict_proba(X_val)[:, 1]
        fold_raw_test[:, 1] = m1.predict_proba(X_test)[:, 1]

        # Model 2: Standard CatBoost
        m2 = CatBoostClassifier(**cb_std_params)
        m2.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=50, verbose=False)
        fold_raw_val[:, 2] = m2.predict_proba(X_val)[:, 1]
        fold_raw_test[:, 2] = m2.predict_proba(X_test)[:, 1]

        # Model 3: MVS CatBoost
        m3 = CatBoostClassifier(**cb_mvs_params)
        m3.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=50, verbose=False)
        fold_raw_val[:, 3] = m3.predict_proba(X_val)[:, 1]
        fold_raw_test[:, 3] = m3.predict_proba(X_test)[:, 1]

        # Model 4: Standard XGBoost
        m4 = xgb.XGBClassifier(**xgb_std_params, early_stopping_rounds=50)
        m4.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        fold_raw_val[:, 4] = m4.predict_proba(X_val)[:, 1]
        fold_raw_test[:, 4] = m4.predict_proba(X_test)[:, 1]

        # Model 5: Lossguide XGBoost
        m5 = xgb.XGBClassifier(**xgb_lossguide_params, early_stopping_rounds=50)
        m5.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        fold_raw_val[:, 5] = m5.predict_proba(X_val)[:, 1]
        fold_raw_test[:, 5] = m5.predict_proba(X_test)[:, 1]

        # Model 6: Regularized ExtraTreesClassifier
        m6 = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('clf', ExtraTreesClassifier(
                n_estimators=300,
                max_depth=12,
                min_samples_split=5,
                min_samples_leaf=2,
                max_features=0.6,
                random_state=42,
                n_jobs=-1
            ))
        ])
        m6.fit(X_train, y_train)
        fold_raw_val[:, 6] = m6.predict_proba(X_val)[:, 1]
        fold_raw_test[:, 6] = m6.predict_proba(X_test)[:, 1]

        # Model 7: Deep TabularResNet
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_val_s = scaler.transform(X_val)
        X_test_s = scaler.transform(X_test)

        train_ds = TensorDataset(torch.FloatTensor(X_train_s), torch.FloatTensor(y_train))
        val_tensor = torch.FloatTensor(X_val_s).to(device)
        test_tensor = torch.FloatTensor(X_test_s).to(device)
        train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)

        m7 = TabularResNet(in_features=X_augmented.shape[1], hidden_dim=256, dropout=0.25).to(device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(m7.parameters(), lr=1e-3, weight_decay=1e-4)

        for epoch in range(35):
            m7.train()
            for bx, by in train_loader:
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad()
                out = m7(bx)
                loss = criterion(out, by)
                loss.backward()
                optimizer.step()

        m7.eval()
        with torch.no_grad():
            fold_raw_val[:, 7] = torch.sigmoid(m7(val_tensor)).cpu().numpy()
            fold_raw_test[:, 7] = torch.sigmoid(m7(test_tensor)).cpu().numpy()

        # Step 2: Smooth Parametric Fold-Wise Sigmoid Calibration (Platt Scaling)
        for m in range(n_models):
            v_probs = np.clip(fold_raw_val[:, m], 1e-6, 1.0 - 1e-6)
            t_probs = np.clip(fold_raw_test[:, m], 1e-6, 1.0 - 1e-6)
            v_logit = logit(v_probs).reshape(-1, 1)
            t_logit = logit(t_probs).reshape(-1, 1)

            calibrator = LogisticRegression(C=1.0, solver='lbfgs', max_iter=200)
            calibrator.fit(v_logit, y_val)

            oof_calibrated[val_idx, m] = calibrator.predict_proba(v_logit)[:, 1]
            test_calibrated[:, m] += calibrator.predict_proba(t_logit)[:, 1] / n_splits

    # Step 3: Log-Odds Meta-Feature Augmentation with Model Disagreement Metrics
    oof_logits = logit(np.clip(oof_calibrated, 1e-6, 1.0 - 1e-6))
    test_logits = logit(np.clip(test_calibrated, 1e-6, 1.0 - 1e-6))

    meta_oof = compute_meta_features(oof_logits)
    meta_test = compute_meta_features(test_logits)

    # Step 4: L2-Regularized Non-Negative Logit Stacking Meta-Learner
    n_meta_feats = meta_oof.shape[1]
    l2_reg = 0.05

    def meta_loss_func(params):
        w = params[:n_meta_feats]
        bias = params[n_meta_feats]
        z = np.dot(meta_oof, w) + bias
        probs = expit(z)
        probs_clipped = np.clip(probs, 1e-15, 1.0 - 1e-15)
        return log_loss(y, probs_clipped) + l2_reg * np.sum(w ** 2)

    init_w = np.zeros(n_meta_feats)
    init_w[:n_models] = 1.0 / n_models
    init_bias = 0.0
    init_params = np.concatenate([init_w, [init_bias]])

    bounds = [(0.0, None) if i < n_models else (None, None) for i in range(n_meta_feats)] + [(None, None)]

    opt_meta = minimize(
        meta_loss_func,
        init_params,
        method='L-BFGS-B',
        bounds=bounds,
        options={'maxiter': 1000, 'ftol': 1e-9}
    )

    best_w = opt_meta.x[:n_meta_feats]
    best_bias = opt_meta.x[n_meta_feats]

    oof_meta_logits = np.dot(meta_oof, best_w) + best_bias
    test_meta_logits = np.dot(meta_test, best_w) + best_bias

    # Step 5: Post-Stacking Temperature Scaling & Adaptive Extreme Margin Clipping
    def post_loss_func(params):
        log_tau = params[0]
        log_eps = params[1]
        tau = np.exp(log_tau)
        eps = expit(log_eps) * 0.001
        eps = np.clip(eps, 1e-15, 1e-3)
        probs = expit(oof_meta_logits / tau)
        probs_clipped = np.clip(probs, eps, 1.0 - eps)
        return log_loss(y, probs_clipped)

    best_post_loss = float('inf')
    best_post_params = None

    for seed in [42, 123, 2024]:
        np.random.seed(seed)
        p0 = [np.random.normal(0.0, 0.1), -6.0 + np.random.normal(0.0, 0.5)]
        res = minimize(
            post_loss_func,
            p0,
            method='Nelder-Mead',
            options={'maxiter': 500, 'xatol': 1e-5, 'fatol': 1e-5}
        )
        if res.fun < best_post_loss:
            best_post_loss = res.fun
            best_post_params = res.x

    best_tau = np.exp(best_post_params[0])
    best_eps = expit(best_post_params[1]) * 0.001
    best_eps = np.clip(best_eps, 1e-15, 1e-3)

    final_oof = np.clip(expit(oof_meta_logits / best_tau), best_eps, 1.0 - best_eps)
    final_test = np.clip(expit(test_meta_logits / best_tau), best_eps, 1.0 - best_eps)

    final_validation_score = log_loss(y, final_oof)

    submission = pd.DataFrame({target_col: final_test})
    submission.to_csv('submission.csv', index=False)

    print(f'Final Validation Performance: {final_validation_score}')


if __name__ == '__main__':
    main()