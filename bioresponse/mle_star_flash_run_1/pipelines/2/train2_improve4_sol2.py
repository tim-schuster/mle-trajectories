import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss
from scipy.optimize import minimize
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


import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold


def ensemble_opt_weights(val_predictions, y_true, test_predictions):
    val_matrix = np.column_stack(val_predictions)
    test_matrix = np.column_stack(test_predictions)
    n_samples_val, n_models = val_matrix.shape
    n_samples_test = test_matrix.shape[0]

    eps = 1e-7
    val_matrix_clipped = np.clip(val_matrix, eps, 1.0 - eps)
    test_matrix_clipped = np.clip(test_matrix, eps, 1.0 - eps)
    y_true = np.asarray(y_true, dtype=np.float64)

    # -------------------------------------------------------------
    # 1. Stream 1: Constrained Non-Linear Logit Optimization
    # -------------------------------------------------------------
    val_logits = logit(val_matrix_clipped)
    test_logits = logit(test_matrix_clipped)

    def logit_stream_objective(params):
        w = params[:n_models]
        b = params[n_models]
        tau = np.exp(params[n_models + 1])
        # Softmax normalized mixture weights
        w_norm = np.exp(w) / np.sum(np.exp(w))
        combined_logit = (np.dot(val_logits, w_norm) + b) / tau
        p_pred = expit(combined_logit)
        p_pred = np.clip(p_pred, 1e-15, 1.0 - 1e-15)
        # Loss with mild L2 regularization on bias
        return log_loss(y_true, p_pred) + 1e-4 * (b**2)

    init_params = np.zeros(n_models + 2)
    init_params[:n_models] = 1.0 / n_models
    init_params[-1] = 0.0  # log(tau) -> tau = 1

    opt_res = minimize(
        logit_stream_objective,
        init_params,
        method='L-BFGS-B',
        options={'maxiter': 500, 'ftol': 1e-12}
    )
    best_w = np.exp(opt_res.x[:n_models]) / np.sum(np.exp(opt_res.x[:n_models]))
    best_b = opt_res.x[n_models]
    best_tau = np.exp(opt_res.x[n_models + 1])

    stream1_val = expit((np.dot(val_logits, best_w) + best_b) / best_tau)
    stream1_test = expit((np.dot(test_logits, best_w) + best_b) / best_tau)

    # -------------------------------------------------------------
    # 2. Stream 2: Meta-Stacker on Engineered Feature Representations
    # -------------------------------------------------------------
    def extract_meta_features(pred_mat):
        n_rows, _ = pred_mat.shape
        # Rank-transformed CDF logits
        ranks = (rankdata(pred_mat, axis=0) - 0.5) / n_rows
        rank_cdf_logits = logit(np.clip(ranks, eps, 1.0 - eps))

        # Prediction entropy across predictions
        p_c = np.clip(pred_mat, eps, 1.0 - eps)
        entropy = - (p_c * np.log(p_c) + (1.0 - p_c) * np.log(1.0 - p_c))
        mean_entropy = np.mean(entropy, axis=1, keepdims=True)

        # Model disagreement features
        pred_std = np.std(pred_mat, axis=1, keepdims=True)
        pred_range = (np.max(pred_mat, axis=1) - np.min(pred_mat, axis=1))[:, None]

        return np.hstack([
            pred_mat,
            rank_cdf_logits,
            mean_entropy,
            pred_std,
            pred_range
        ])

    X_meta_val = extract_meta_features(val_matrix_clipped)
    X_meta_test = extract_meta_features(test_matrix_clipped)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    stream2_val = np.zeros(n_samples_val)
    stream2_test = np.zeros(n_samples_test)

    for train_idx, oof_idx in skf.split(X_meta_val, y_true.astype(int)):
        meta_clf = LogisticRegression(C=0.1, penalty='l2', solver='lbfgs', max_iter=1000)
        meta_clf.fit(X_meta_val[train_idx], y_true[train_idx])
        stream2_val[oof_idx] = meta_clf.predict_proba(X_meta_val[oof_idx])[:, 1]
        stream2_test += meta_clf.predict_proba(X_meta_test)[:, 1] / skf.n_splits

    # -------------------------------------------------------------
    # 3. Joint Beta-Calibration Layer with Temperature Scaling
    # -------------------------------------------------------------
    # Blended stream output for calibration
    dual_val_p = np.clip(0.5 * stream1_val + 0.5 * stream2_val, eps, 1.0 - eps)
    dual_test_p = np.clip(0.5 * stream1_test + 0.5 * stream2_test, eps, 1.0 - eps)

    def beta_calibration_objective(params):
        alpha, beta, gamma, tau = params
        tau_safe = np.maximum(tau, 1e-3)
        calibrated_logit = (alpha * np.log(dual_val_p) - beta * np.log(1.0 - dual_val_p) + gamma) / tau_safe
        p_cal = expit(calibrated_logit)
        p_cal = np.clip(p_cal, 1e-15, 1.0 - 1e-15)
        return log_loss(y_true, p_cal) + 1e-5 * (alpha**2 + beta**2 + gamma**2)

    calib_init = [1.0, 1.0, 0.0, 1.0]
    calib_bounds = [(1e-3, 10.0), (1e-3, 10.0), (-5.0, 5.0), (0.1, 5.0)]
    calib_res = minimize(
        beta_calibration_objective,
        calib_init,
        method='L-BFGS-B',
        bounds=calib_bounds
    )
    c_alpha, c_beta, c_gamma, c_tau = calib_res.x

    cal_val_logit = (c_alpha * np.log(dual_val_p) - c_beta * np.log(1.0 - dual_val_p) + c_gamma) / c_tau
    cal_test_logit = (c_alpha * np.log(dual_test_p) - c_beta * np.log(1.0 - dual_test_p) + c_gamma) / c_tau

    cal_val_p = expit(cal_val_logit)
    cal_test_p = expit(cal_test_logit)

    # -------------------------------------------------------------
    # 4. Precision-Adaptive Boundary Regularization
    # -------------------------------------------------------------
    def apply_precision_adaptive_regularization(probs, ensemble_stds):
        # Adaptive shrinkage delta proportional to model disagreement/uncertainty
        delta_base = 1e-5
        delta_adaptive = delta_base * (1.0 + 10.0 * ensemble_stds)
        p_reg = probs * (1.0 - 2.0 * delta_adaptive) + delta_adaptive
        return np.clip(p_reg, 1e-15, 1.0 - 1e-15)

    val_model_std = np.std(val_matrix_clipped, axis=1)
    test_model_std = np.std(test_matrix_clipped, axis=1)

    final_val = apply_precision_adaptive_regularization(cal_val_p, val_model_std)
    final_test = apply_precision_adaptive_regularization(cal_test_p, test_model_std)

    best_weights = best_w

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

    X = train_df[feature_cols].values
    y = train_df[target_col].values
    test_X = test_df[feature_cols].values

    n_splits = 5
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    oof_preds_cb = np.zeros(len(X))
    oof_preds_lgb = np.zeros(len(X))
    oof_preds_xgb = np.zeros(len(X))
    oof_preds_nn = np.zeros(len(X))

    test_preds_cb = np.zeros(len(test_X))
    test_preds_lgb = np.zeros(len(test_X))
    test_preds_xgb = np.zeros(len(test_X))
    test_preds_nn = np.zeros(len(test_X))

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

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        # 1. Train CatBoost
        cb_model = CatBoostClassifier(**cb_params)
        cb_model.fit(
            X_train, y_train,
            eval_set=(X_val, y_val),
            early_stopping_rounds=50,
            verbose=False
        )
        oof_preds_cb[val_idx] = cb_model.predict_proba(X_val)[:, 1]
        test_preds_cb += cb_model.predict_proba(test_X)[:, 1] / n_splits

        # 2. Train LightGBM
        lgb_model = lgb.LGBMClassifier(**lgb_params)
        lgb_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
        )
        oof_preds_lgb[val_idx] = lgb_model.predict_proba(X_val)[:, 1]
        test_preds_lgb += lgb_model.predict_proba(test_X)[:, 1] / n_splits

        # 3. Train XGBoost
        xgb_model = xgb.XGBClassifier(**xgb_params, early_stopping_rounds=50)
        xgb_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        oof_preds_xgb[val_idx] = xgb_model.predict_proba(X_val)[:, 1]
        test_preds_xgb += xgb_model.predict_proba(test_X)[:, 1] / n_splits

        # 4. Train Neural Network
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        X_test_scaled = scaler.transform(test_X)

        train_dataset = TensorDataset(
            torch.FloatTensor(X_train_scaled),
            torch.FloatTensor(y_train)
        )
        val_tensor = torch.FloatTensor(X_val_scaled).to(device)
        test_tensor = torch.FloatTensor(X_test_scaled).to(device)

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
            test_preds_nn += torch.sigmoid(nn_model(test_tensor)).cpu().numpy() / n_splits

    # Optimal Ensembling
    oof_list = [oof_preds_cb, oof_preds_lgb, oof_preds_xgb, oof_preds_nn]
    test_list = [test_preds_cb, test_preds_lgb, test_preds_xgb, test_preds_nn]

    final_oof, final_test, _ = ensemble_opt_weights(oof_list, y, test_list)

    final_validation_score = log_loss(y, final_oof)

    submission = pd.DataFrame({target_col: final_test})
    submission.to_csv('submission.csv', index=False)

    print(f'Final Validation Performance: {final_validation_score:.5f}')


if __name__ == '__main__':
    main()