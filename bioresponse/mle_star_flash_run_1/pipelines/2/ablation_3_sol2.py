import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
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


def ensemble_baseline(val_predictions, y_true):
    val_matrix = np.column_stack(val_predictions)
    n_models = val_matrix.shape[1]

    # Stage 1: Isotonic Calibration
    val_calibrated = np.zeros_like(val_matrix, dtype=float)
    for i in range(n_models):
        iso = IsotonicRegression(out_of_bounds='clip', y_min=1e-6, y_max=1.0 - 1e-6)
        val_calibrated[:, i] = iso.fit_transform(val_matrix[:, i], y_true)

    val_calibrated = np.clip(val_calibrated, 1e-6, 1.0 - 1e-6)
    val_logits = logit(val_calibrated)

    # Stage 2: Temperature-regularized Blending with Learned Clipping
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
        return np.clip(probs, eps, 1.0 - eps)

    def objective(params):
        probs = predict_from_params(params, val_logits)
        return log_loss(y_true, probs)

    best_loss = float('inf')
    best_params = None
    for seed in [42, 123, 999, 2024, 7]:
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

    return predict_from_params(best_params, val_logits)


def ensemble_ablation_no_isotonic(val_predictions, y_true):
    val_matrix = np.column_stack(val_predictions)
    n_models = val_matrix.shape[1]

    val_clipped = np.clip(val_matrix, 1e-6, 1.0 - 1e-6)
    val_logits = logit(val_clipped)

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
        return np.clip(probs, eps, 1.0 - eps)

    def objective(params):
        probs = predict_from_params(params, val_logits)
        return log_loss(y_true, probs)

    best_loss = float('inf')
    best_params = None
    for seed in [42, 123, 999, 2024, 7]:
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

    return predict_from_params(best_params, val_logits)


def ensemble_ablation_no_temperature_and_eps(val_predictions, y_true):
    val_matrix = np.column_stack(val_predictions)
    n_models = val_matrix.shape[1]

    val_calibrated = np.zeros_like(val_matrix, dtype=float)
    for i in range(n_models):
        iso = IsotonicRegression(out_of_bounds='clip', y_min=1e-6, y_max=1.0 - 1e-6)
        val_calibrated[:, i] = iso.fit_transform(val_matrix[:, i], y_true)

    val_calibrated = np.clip(val_calibrated, 1e-6, 1.0 - 1e-6)
    val_logits = logit(val_calibrated)

    def predict_from_params(w_raw, logits_mat):
        weights = np.exp(w_raw - np.max(w_raw))
        weights /= np.sum(weights)
        blended_logit = np.dot(logits_mat, weights)
        probs = expit(blended_logit)
        return np.clip(probs, 1e-15, 1.0 - 1e-15)

    def objective(w_raw):
        probs = predict_from_params(w_raw, val_logits)
        return log_loss(y_true, probs)

    best_loss = float('inf')
    best_params = None
    for seed in [42, 123, 999, 2024, 7]:
        np.random.seed(seed)
        init_w = np.zeros(n_models) + np.random.normal(0, 0.2, size=n_models)
        res = minimize(
            objective,
            init_w,
            method='Nelder-Mead',
            options={'maxiter': 1000, 'xatol': 1e-5, 'fatol': 1e-5}
        )
        if res.fun < best_loss:
            best_loss = res.fun
            best_params = res.x

    return predict_from_params(best_params, val_logits)


def ensemble_ablation_probability_space_slsqp(val_predictions, y_true):
    val_matrix = np.column_stack(val_predictions)
    n_models = val_matrix.shape[1]

    def objective(weights):
        probs = np.dot(val_matrix, weights)
        probs = np.clip(probs, 1e-15, 1.0 - 1e-15)
        return log_loss(y_true, probs)

    init_weights = np.ones(n_models) / n_models
    bounds = [(0.0, 1.0) for _ in range(n_models)]
    constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}

    res = minimize(
        objective,
        init_weights,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'maxiter': 500, 'ftol': 1e-7}
    )
    opt_probs = np.clip(np.dot(val_matrix, res.x), 1e-15, 1.0 - 1e-15)
    return opt_probs


def main():
    seed_everything(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_path = './input/train.csv'
    train_df = pd.read_csv(train_path)

    target_col = 'Activity'
    feature_cols = [col for col in train_df.columns if col != target_col]

    X = train_df[feature_cols].values
    y = train_df[target_col].values

    n_splits = 5
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    oof_preds_cb = np.zeros(len(X))
    oof_preds_lgb = np.zeros(len(X))
    oof_preds_xgb = np.zeros(len(X))
    oof_preds_nn = np.zeros(len(X))

    cb_params = {
        'loss_function': 'Logloss',
        'eval_metric': 'Logloss',
        'iterations': 2500,
        'learning_rate': 0.03,
        'depth': 6,
        'rsm': 0.4,
        'l2_leaf_reg': 5.0,
        'random_seed': 42,
        'verbose': False
    }

    lgb_params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'boosting_type': 'gbdt',
        'learning_rate': 0.03,
        'num_leaves': 31,
        'feature_fraction': 0.3,
        'bagging_fraction': 0.8,
        'bagging_freq': 1,
        'lambda_l1': 1.0,
        'lambda_l2': 5.0,
        'random_state': 42,
        'verbose': -1,
        'n_estimators': 2000
    }

    xgb_params = {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'learning_rate': 0.03,
        'max_depth': 6,
        'subsample': 0.8,
        'colsample_bytree': 0.4,
        'n_estimators': 2000,
        'random_state': 42,
        'tree_method': 'hist'
    }

    print("Training 5-Fold Stratified Cross-Validation Base Models...")
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        # 1. CatBoost
        cb_model = CatBoostClassifier(**cb_params)
        cb_model.fit(
            X_train, y_train,
            eval_set=(X_val, y_val),
            early_stopping_rounds=50,
            verbose=False
        )
        oof_preds_cb[val_idx] = cb_model.predict_proba(X_val)[:, 1]

        # 2. LightGBM
        lgb_model = lgb.LGBMClassifier(**lgb_params)
        lgb_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
        )
        oof_preds_lgb[val_idx] = lgb_model.predict_proba(X_val)[:, 1]

        # 3. XGBoost
        xgb_model = xgb.XGBClassifier(**xgb_params, early_stopping_rounds=50)
        xgb_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        oof_preds_xgb[val_idx] = xgb_model.predict_proba(X_val)[:, 1]

        # 4. Neural Network
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        train_dataset = TensorDataset(
            torch.FloatTensor(X_train_scaled),
            torch.FloatTensor(y_train)
        )
        val_tensor = torch.FloatTensor(X_val_scaled).to(device)

        train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)

        nn_model = TabularNN(in_features=X.shape[1], hidden_dim=256, dropout=0.3).to(device)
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
            oof_preds_nn[val_idx] = torch.sigmoid(nn_model(val_tensor)).cpu().numpy()

    oof_list = [oof_preds_cb, oof_preds_lgb, oof_preds_xgb, oof_preds_nn]

    cb_score = log_loss(y, oof_preds_cb)
    lgb_score = log_loss(y, oof_preds_lgb)
    xgb_score = log_loss(y, oof_preds_xgb)
    nn_score = log_loss(y, oof_preds_nn)

    print("\n--- Base Model Standalone OOF Log Loss ---")
    print(f"CatBoost OOF Log Loss:   {cb_score:.5f}")
    print(f"LightGBM OOF Log Loss:   {lgb_score:.5f}")
    print(f"XGBoost OOF Log Loss:    {xgb_score:.5f}")
    print(f"TabularNN OOF Log Loss:  {nn_score:.5f}")

    # Baseline: Two-Stage Isotonic + Temperature Logit Optimization
    baseline_oof = ensemble_baseline(oof_list, y)
    baseline_loss = log_loss(y, baseline_oof)

    # Ablation 1: Disable Stage 1 Isotonic Calibration
    ablation1_oof = ensemble_ablation_no_isotonic(oof_list, y)
    ablation1_loss = log_loss(y, ablation1_oof)

    # Ablation 2: Disable Temperature Scaling & Dynamic Clipping (tau=1, eps=1e-15)
    ablation2_oof = ensemble_ablation_no_temperature_and_eps(oof_list, y)
    ablation2_loss = log_loss(y, ablation2_oof)

    # Ablation 3: Probability Space Blending (Standard SLSQP without Logit Space Mapping)
    ablation3_oof = ensemble_ablation_probability_space_slsqp(oof_list, y)
    ablation3_loss = log_loss(y, ablation3_oof)

    print("\n=======================================================")
    print("                ABLATION STUDY RESULTS                 ")
    print("=======================================================")
    print(f"Baseline (Isotonic + Temperature Logit Blending): Log Loss = {baseline_loss:.5f}")
    print(f"Ablation 1 (No Isotonic Pre-Calibration):         Log Loss = {ablation1_loss:.5f} | Delta = {ablation1_loss - baseline_loss:+.5f}")
    print(f"Ablation 2 (No Temperature & Clipping Tuning):   Log Loss = {ablation2_loss:.5f} | Delta = {ablation2_loss - baseline_loss:+.5f}")
    print(f"Ablation 3 (Linear Probability Space SLSQP):     Log Loss = {ablation3_loss:.5f} | Delta = {ablation3_loss - baseline_loss:+.5f}")
    print("=======================================================\n")

    deltas = {
        "Stage 1 Isotonic Pre-Calibration": ablation1_loss - baseline_loss,
        "Temperature Regularization & Dynamic Clipping Optimization": ablation2_loss - baseline_loss,
        "Logit-Space Non-Linear Formulation vs Linear Probability Space": ablation3_loss - baseline_loss
    }

    most_critical_component = max(deltas, key=deltas.get)
    max_impact = deltas[most_critical_component]

    print(f"Conclusion: '{most_critical_component}' contributes the most to the overall ensembling performance "
          f"(removal causes a performance drop of +{max_impact:.5f} in Log Loss).")


if __name__ == '__main__':
    main()