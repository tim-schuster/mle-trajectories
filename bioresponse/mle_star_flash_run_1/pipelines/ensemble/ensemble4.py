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
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from scipy.optimize import minimize
from scipy.special import expit, logit
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
import warnings

warnings.filterwarnings('ignore')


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


def calibrate_fold(val_pred, test_pred_fold, y_val):
    iso = IsotonicRegression(out_of_bounds='clip', y_min=1e-6, y_max=1.0 - 1e-6)
    val_cal = iso.fit_transform(np.clip(val_pred, 1e-6, 1.0 - 1e-6), y_val)
    test_cal = iso.transform(np.clip(test_pred_fold, 1e-6, 1.0 - 1e-6))
    return np.clip(val_cal, 1e-6, 1.0 - 1e-6), np.clip(test_cal, 1e-6, 1.0 - 1e-6)


def optimize_intra_family(oof_matrix, y_true, test_matrix):
    n_models = oof_matrix.shape[1]
    if n_models == 1:
        oof_prob = oof_matrix[:, 0]
        test_prob = test_matrix[:, 0]
        oof_prob = np.clip(oof_prob, 1e-6, 1.0 - 1e-6)
        test_prob = np.clip(test_prob, 1e-6, 1.0 - 1e-6)
        return oof_prob, test_prob, logit(oof_prob), logit(test_prob)

    def obj(w):
        w = w / np.sum(w)
        pred = np.clip(np.dot(oof_matrix, w), 1e-6, 1.0 - 1e-6)
        return log_loss(y_true, pred)

    init_w = np.ones(n_models) / n_models
    bounds = [(0.0, 1.0) for _ in range(n_models)]
    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})

    res = minimize(obj, init_w, method='SLSQP', bounds=bounds, constraints=constraints,
                   options={'maxiter': 500, 'ftol': 1e-7})
    best_w = res.x / np.sum(res.x)

    oof_prob = np.clip(np.dot(oof_matrix, best_w), 1e-6, 1.0 - 1e-6)
    test_prob = np.clip(np.dot(test_matrix, best_w), 1e-6, 1.0 - 1e-6)
    return oof_prob, test_prob, logit(oof_prob), logit(test_prob)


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
    y = train_df[target_col].copy().values
    X_test_raw = test_df[feature_cols].copy()

    # Feature Engineering
    stats_train = extract_row_stats(X_raw, feature_cols)
    stats_test = extract_row_stats(X_test_raw, feature_cols)

    n_components = min(15, len(feature_cols))
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    svd_train = pd.DataFrame(
        svd.fit_transform(X_raw),
        index=X_raw.index,
        columns=[f'svd_{i}' for i in range(n_components)]
    )
    svd_test = pd.DataFrame(
        svd.transform(X_test_raw),
        index=X_test_raw.index,
        columns=[f'svd_{i}' for i in range(n_components)]
    )

    X_all = pd.concat([X_raw, stats_train, svd_train], axis=1).values
    X_test_all = pd.concat([X_test_raw, stats_test, svd_test], axis=1).values

    n_splits = 5
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    # Models:
    # Family 1 (GBT): LGBM, CatBoost, XGBoost
    # Family 2 (RF): ExtraTrees
    # Family 3 (NN): TabularNN, Calibrated MLP
    model_names = ['lgb', 'cb', 'xgb', 'et', 'tabnn', 'mlp']
    oof_preds = {m: np.zeros(len(train_df)) for m in model_names}
    test_preds = {m: np.zeros(len(test_df)) for m in model_names}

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
        'verbose': -1,
        'n_jobs': -1,
        'random_state': 42,
        'n_estimators': 1500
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
        'early_stopping_rounds': 50,
        'random_state': 42
    }

    for fold, (trn_idx, val_idx) in enumerate(skf.split(X_all, y)):
        X_train, y_train = X_all[trn_idx], y[trn_idx]
        X_val, y_val = X_all[val_idx], y[val_idx]

        # 1. LightGBM
        model_lgb = lgb.LGBMClassifier(**lgb_params)
        model_lgb.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
        )
        val_lgb_raw = model_lgb.predict_proba(X_val)[:, 1]
        test_lgb_raw = model_lgb.predict_proba(X_test_all)[:, 1]
        val_lgb_cal, test_lgb_cal = calibrate_fold(val_lgb_raw, test_lgb_raw, y_val)
        oof_preds['lgb'][val_idx] = val_lgb_cal
        test_preds['lgb'] += test_lgb_cal / n_splits

        # 2. CatBoost
        model_cb = CatBoostClassifier(**cb_params)
        model_cb.fit(
            X_train, y_train,
            eval_set=(X_val, y_val),
            early_stopping_rounds=50,
            verbose=False
        )
        val_cb_raw = model_cb.predict_proba(X_val)[:, 1]
        test_cb_raw = model_cb.predict_proba(X_test_all)[:, 1]
        val_cb_cal, test_cb_cal = calibrate_fold(val_cb_raw, test_cb_raw, y_val)
        oof_preds['cb'][val_idx] = val_cb_cal
        test_preds['cb'] += test_cb_cal / n_splits

        # 3. XGBoost
        model_xgb = xgb.XGBClassifier(**xgb_params)
        model_xgb.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        val_xgb_raw = model_xgb.predict_proba(X_val)[:, 1]
        test_xgb_raw = model_xgb.predict_proba(X_test_all)[:, 1]
        val_xgb_cal, test_xgb_cal = calibrate_fold(val_xgb_raw, test_xgb_raw, y_val)
        oof_preds['xgb'][val_idx] = val_xgb_cal
        test_preds['xgb'] += test_xgb_cal / n_splits

        # 4. ExtraTrees
        model_et = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('clf', ExtraTreesClassifier(
                n_estimators=300,
                max_depth=12,
                min_samples_split=5,
                min_samples_leaf=2,
                max_features=0.6,
                random_state=42 + fold,
                n_jobs=-1
            ))
        ])
        model_et.fit(X_train, y_train)
        val_et_raw = model_et.predict_proba(X_val)[:, 1]
        test_et_raw = model_et.predict_proba(X_test_all)[:, 1]
        val_et_cal, test_et_cal = calibrate_fold(val_et_raw, test_et_raw, y_val)
        oof_preds['et'][val_idx] = val_et_cal
        test_preds['et'] += test_et_cal / n_splits

        # 5. TabularNN
        scaler_nn = StandardScaler()
        X_train_scaled = scaler_nn.fit_transform(X_train)
        X_val_scaled = scaler_nn.transform(X_val)
        X_test_scaled = scaler_nn.transform(X_test_all)

        train_dataset = TensorDataset(torch.FloatTensor(X_train_scaled), torch.FloatTensor(y_train))
        val_tensor = torch.FloatTensor(X_val_scaled).to(device)
        test_tensor = torch.FloatTensor(X_test_scaled).to(device)
        train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)

        tabnn = TabularNN(in_features=X_all.shape[1], hidden_dim=256, dropout=0.3).to(device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(tabnn.parameters(), lr=1e-3, weight_decay=1e-4)

        for epoch in range(35):
            tabnn.train()
            for bx, by in train_loader:
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad()
                out = tabnn(bx)
                loss = criterion(out, by)
                loss.backward()
                optimizer.step()

        tabnn.eval()
        with torch.no_grad():
            val_tabnn_raw = torch.sigmoid(tabnn(val_tensor)).cpu().numpy()
            test_tabnn_raw = torch.sigmoid(tabnn(test_tensor)).cpu().numpy()
        val_tabnn_cal, test_tabnn_cal = calibrate_fold(val_tabnn_raw, test_tabnn_raw, y_val)
        oof_preds['tabnn'][val_idx] = val_tabnn_cal
        test_preds['tabnn'] += test_tabnn_cal / n_splits

        # 6. MLPClassifier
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
            random_state=42 + fold
        )
        model_mlp_pipe = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('mlp', base_mlp)
        ])
        model_mlp = CalibratedClassifierCV(estimator=model_mlp_pipe, method='isotonic', cv=3)
        model_mlp.fit(X_train, y_train)
        val_mlp_raw = model_mlp.predict_proba(X_val)[:, 1]
        test_mlp_raw = model_mlp.predict_proba(X_test_all)[:, 1]
        val_mlp_cal, test_mlp_cal = calibrate_fold(val_mlp_raw, test_mlp_raw, y_val)
        oof_preds['mlp'][val_idx] = val_mlp_cal
        test_preds['mlp'] += test_mlp_cal / n_splits

    # Tier 1: Intra-Family Ensembling
    # Family 1: GBT (LGB, CB, XGB)
    gbt_oof_mat = np.column_stack([oof_preds['lgb'], oof_preds['cb'], oof_preds['xgb']])
    gbt_test_mat = np.column_stack([test_preds['lgb'], test_preds['cb'], test_preds['xgb']])
    gbt_oof_p, gbt_test_p, gbt_oof_logit, gbt_test_logit = optimize_intra_family(gbt_oof_mat, y, gbt_test_mat)

    # Family 2: RF (ExtraTrees)
    rf_oof_mat = np.column_stack([oof_preds['et']])
    rf_test_mat = np.column_stack([test_preds['et']])
    rf_oof_p, rf_test_p, rf_oof_logit, rf_test_logit = optimize_intra_family(rf_oof_mat, y, rf_test_mat)

    # Family 3: Deep Tabular (TabularNN, MLP)
    nn_oof_mat = np.column_stack([oof_preds['tabnn'], oof_preds['mlp']])
    nn_test_mat = np.column_stack([test_preds['tabnn'], test_preds['mlp']])
    nn_oof_p, nn_test_p, nn_oof_logit, nn_test_logit = optimize_intra_family(nn_oof_mat, y, nn_test_mat)

    # Family matrices
    family_oof_probs = np.column_stack([gbt_oof_p, rf_oof_p, nn_oof_p])
    family_test_probs = np.column_stack([gbt_test_p, rf_test_p, nn_test_p])
    family_oof_logits = np.column_stack([gbt_oof_logit, rf_oof_logit, nn_oof_logit])
    family_test_logits = np.column_stack([gbt_test_logit, rf_test_logit, nn_test_logit])

    # Tier 2: Global Dual-Space Blending with Temperature Scaling & Adaptive Margin Optimization
    def compute_dual_pred(alpha, lam, tau, eps, p_mat, l_mat):
        alpha = alpha / np.sum(alpha)
        prob_blend = np.dot(p_mat, alpha)
        logit_blend = np.dot(l_mat, alpha) / max(tau, 1e-4)
        geom_blend = expit(logit_blend)
        combined = lam * prob_blend + (1.0 - lam) * geom_blend
        return np.clip(combined, eps, 1.0 - eps)

    def global_loss_objective(params):
        alpha = params[:3]
        lam = params[3]
        tau = params[4]
        eps = params[5]

        # Entropy penalty on family weights
        norm_alpha = alpha / np.sum(alpha)
        entropy = -np.sum(norm_alpha * np.log(norm_alpha + 1e-8))
        reg = -0.001 * entropy

        preds = compute_dual_pred(alpha, lam, tau, eps, family_oof_probs, family_oof_logits)
        return log_loss(y, preds) + reg

    best_val_score = float('inf')
    best_opt_params = None

    bounds = [
        (0.01, 1.0), (0.01, 1.0), (0.01, 1.0),  # alpha
        (0.0, 1.0),                             # lambda
        (0.5, 2.0),                             # tau
        (1e-15, 1e-3)                           # eps
    ]
    constraints = ({'type': 'eq', 'fun': lambda p: np.sum(p[:3]) - 1.0})

    starts = [
        [0.6, 0.2, 0.2, 0.5, 1.0, 1e-6],
        [0.4, 0.3, 0.3, 0.7, 1.0, 1e-5],
        [0.8, 0.1, 0.1, 0.3, 0.9, 1e-7],
        [0.33, 0.33, 0.34, 0.5, 1.1, 1e-6]
    ]

    for init in starts:
        res = minimize(
            global_loss_objective,
            init,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 500, 'ftol': 1e-9}
        )
        if res.fun < best_val_score:
            best_val_score = res.fun
            best_opt_params = res.x

    opt_alpha = best_opt_params[:3] / np.sum(best_opt_params[:3])
    opt_lam = best_opt_params[3]
    opt_tau = best_opt_params[4]
    opt_eps = best_opt_params[5]

    final_oof_preds = compute_dual_pred(opt_alpha, opt_lam, opt_tau, opt_eps, family_oof_probs, family_oof_logits)
    final_test_preds = compute_dual_pred(opt_alpha, opt_lam, opt_tau, opt_eps, family_test_probs, family_test_logits)

    final_validation_score = log_loss(y, final_oof_preds)

    submission = pd.DataFrame({target_col: final_test_preds})
    submission.to_csv('submission.csv', index=False)

    print(f'Final Validation Performance: {final_validation_score}')


if __name__ == '__main__':
    main()