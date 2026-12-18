import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from scipy.optimize import minimize
from scipy.special import expit, logit
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier


def seed_everything(seed=42):
    random.seed(seed)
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


class TabularNN(nn.Module):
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


def ensemble_opt_weights(val_predictions, y_true, test_predictions):
    val_matrix = np.column_stack(val_predictions)
    test_matrix = np.column_stack(test_predictions)
    n_models = val_matrix.shape[1]

    # Stage 1: Individual calibration on validation predictions
    val_calibrated = np.zeros_like(val_matrix, dtype=float)
    test_calibrated = np.zeros_like(test_matrix, dtype=float)

    for i in range(n_models):
        iso = IsotonicRegression(out_of_bounds='clip', y_min=1e-6, y_max=1.0 - 1e-6)
        val_calibrated[:, i] = iso.fit_transform(val_matrix[:, i], y_true)
        test_calibrated[:, i] = iso.transform(test_matrix[:, i])

    val_calibrated = np.clip(val_calibrated, 1e-6, 1.0 - 1e-6)
    test_calibrated = np.clip(test_calibrated, 1e-6, 1.0 - 1e-6)

    val_logits = logit(val_calibrated)
    test_logits = logit(test_calibrated)

    # Stage 2: Temperature-regularized blending and clipping parameter optimization
    def predict_from_params(params, logits_mat):
        w_raw = params[:n_models]
        log_tau = params[n_models]
        log_eps = params[n_models + 1]

        weights = np.exp(w_raw - np.max(w_raw))
        weights /= np.sum(weights)
        tau = np.exp(log_tau)
        eps = expit(log_eps) * 0.01
        eps = np.clip(eps, 1e-15, 0.05)

        blended_logit = np.dot(logits_mat, weights) / tau
        probs = expit(blended_logit)
        return np.clip(probs, eps, 1.0 - eps), weights, tau, eps

    def objective(params):
        probs, _, _, _ = predict_from_params(params, val_logits)
        return log_loss(y_true, probs)

    best_loss = float('inf')
    best_params = None

    seeds = [42, 123, 999, 2024, 7]
    for seed in seeds:
        np.random.seed(seed)
        init_w = np.zeros(n_models) + np.random.normal(0, 0.2, size=n_models)
        init_log_tau = np.random.normal(0, 0.1)
        init_log_eps = -5.0 + np.random.normal(0, 0.5)
        init_params = np.concatenate([init_w, [init_log_tau, init_log_eps]])

        res = minimize(
            objective,
            init_params,
            method='Nelder-Mead',
            options={'maxiter': 1000, 'xatol': 1e-5, 'fatol': 1e-5}
        )
        if res.fun < best_loss:
            best_loss = res.fun
            best_params = res.x

    final_val, best_weights, best_tau, best_eps = predict_from_params(best_params, val_logits)
    final_test, _, _, _ = predict_from_params(best_params, test_logits)

    return final_val, final_test, best_weights


def main():
    seed_everything(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_path = './input/train.csv'
    test_path = './input/test.csv'

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    target_col = 'Activity'
    feature_cols = [col for col in train_df.columns if col != target_col]

    X = train_df[feature_cols].copy()
    y = train_df[target_col].copy()
    X_test = test_df[feature_cols].copy()

    # Step 1: Feature Engineering
    stats_train = extract_row_stats(X, feature_cols)
    stats_test = extract_row_stats(X_test, feature_cols)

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

    X_all = pd.concat([X, stats_train, svd_train], axis=1)
    X_test_all = pd.concat([X_test, stats_test, svd_test], axis=1)

    n_splits = 5
    seeds = [42, 2024]
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    # Initialize OOF and test arrays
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

    oof_nn = np.zeros(len(train_df))
    test_nn = np.zeros(len(test_df))

    # Base hyperparameters for tree models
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

    for fold, (trn_idx, val_idx) in enumerate(folds.split(X_all, y)):
        X_train, y_train = X_all.iloc[trn_idx], y.iloc[trn_idx]
        X_val, y_val = X_all.iloc[val_idx], y.iloc[val_idx]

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

        fold_oof_nn = np.zeros(len(val_idx))
        fold_test_nn = np.zeros(len(test_df))

        for seed in seeds:
            # 1. LightGBM
            lgb_params = {**lgb_base_params, 'random_state': seed}
            model_lgb = lgb.LGBMClassifier(**lgb_params, n_estimators=1500)
            model_lgb.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
            )
            fold_oof_lgb += model_lgb.predict_proba(X_val)[:, 1] / len(seeds)
            fold_test_lgb += model_lgb.predict_proba(X_test_all)[:, 1] / len(seeds)

            # 2. CatBoost
            cb_params = {**cb_base_params, 'random_seed': seed}
            model_cb = CatBoostClassifier(**cb_params)
            model_cb.fit(
                X_train, y_train,
                eval_set=(X_val, y_val),
                early_stopping_rounds=50,
                verbose=False
            )
            fold_oof_cb += model_cb.predict_proba(X_val)[:, 1] / len(seeds)
            fold_test_cb += model_cb.predict_proba(X_test_all)[:, 1] / len(seeds)

            # 3. XGBoost
            xgb_params = {**xgb_base_params, 'random_state': seed}
            model_xgb = xgb.XGBClassifier(**xgb_params)
            model_xgb.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
            fold_oof_xgb += model_xgb.predict_proba(X_val)[:, 1] / len(seeds)
            fold_test_xgb += model_xgb.predict_proba(X_test_all)[:, 1] / len(seeds)

            # 4. ExtraTrees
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
            fold_test_et += model_et.predict_proba(X_test_all)[:, 1] / len(seeds)

            # 5. Calibrated MLP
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
            fold_test_mlp += model_mlp.predict_proba(X_test_all)[:, 1] / len(seeds)

            # 6. TabularNN (PyTorch ResNet)
            seed_everything(seed)
            scaler_nn = StandardScaler()
            X_train_scaled = scaler_nn.fit_transform(X_train.fillna(0))
            X_val_scaled = scaler_nn.transform(X_val.fillna(0))
            X_test_scaled = scaler_nn.transform(X_test_all.fillna(0))

            train_dataset = TensorDataset(
                torch.FloatTensor(X_train_scaled),
                torch.FloatTensor(y_train.values)
            )
            val_tensor = torch.FloatTensor(X_val_scaled).to(device)
            test_tensor = torch.FloatTensor(X_test_scaled).to(device)

            train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
            nn_model = TabularNN(in_features=X_train_scaled.shape[1], hidden_dim=256, dropout=0.3).to(device)
            criterion = nn.BCEWithLogitsLoss()
            optimizer = torch.optim.AdamW(nn_model.parameters(), lr=1e-3, weight_decay=1e-4)

            for epoch in range(35):
                nn_model.train()
                for bx, by in train_loader:
                    bx, by = bx.to(device), by.to(device)
                    optimizer.zero_grad()
                    preds = nn_model(bx)
                    loss = criterion(preds, by)
                    loss.backward()
                    optimizer.step()

            nn_model.eval()
            with torch.no_grad():
                fold_oof_nn += torch.sigmoid(nn_model(val_tensor)).cpu().numpy() / len(seeds)
                fold_test_nn += torch.sigmoid(nn_model(test_tensor)).cpu().numpy() / len(seeds)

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

        oof_nn[val_idx] = fold_oof_nn
        test_nn += fold_test_nn / n_splits

    oof_list = [oof_lgb, oof_cb, oof_xgb, oof_et, oof_mlp, oof_nn]
    test_list = [test_lgb, test_cb, test_xgb, test_et, test_mlp, test_nn]

    final_oof, final_test, _ = ensemble_opt_weights(oof_list, y.values, test_list)

    final_validation_score = log_loss(y.values, final_oof)

    submission = pd.DataFrame({target_col: final_test})
    submission.to_csv('submission.csv', index=False)

    print(f'Final Validation Performance: {final_validation_score}')


if __name__ == '__main__':
    main()