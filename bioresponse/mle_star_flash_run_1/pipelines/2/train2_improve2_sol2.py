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
from scipy.special import logit, expit
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.linear_model import LogisticRegression

def ensemble_opt_weights(val_predictions, y_true, test_predictions):
    y_true = np.asarray(y_true)
    val_matrix = np.clip(np.column_stack(val_predictions), 1e-7, 1.0 - 1e-7)
    test_matrix = np.clip(np.column_stack(test_predictions), 1e-7, 1.0 - 1e-7)
    n_samples, n_models = val_matrix.shape
    n_test = test_matrix.shape[0]

    val_logit = logit(val_matrix)
    test_logit = logit(test_matrix)

    n_splits = 5
    unique_classes = np.unique(y_true)
    if len(unique_classes) == 2 and np.all(np.isin(y_true, [0, 1])):
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    else:
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    oof_geom = np.zeros(n_samples)
    oof_arith = np.zeros(n_samples)
    test_geom_folds = np.zeros((n_test, n_splits))
    test_arith_folds = np.zeros((n_test, n_splits))
    fold_weights = []

    for fold_idx, (trn_idx, val_idx) in enumerate(cv.split(val_matrix, y_true)):
        clf = LogisticRegression(C=1.0, penalty='l2', solver='lbfgs', max_iter=1000)
        clf.fit(val_logit[trn_idx], y_true[trn_idx])

        oof_geom[val_idx] = clf.predict_proba(val_logit[val_idx])[:, 1]
        test_geom_folds[:, fold_idx] = clf.predict_proba(test_logit)[:, 1]

        def arith_obj(w):
            w_norm = np.clip(w, 0, None)
            s = np.sum(w_norm)
            if s > 0:
                w_norm /= s
            p = np.clip(np.dot(val_matrix[trn_idx], w_norm), 1e-7, 1.0 - 1e-7)
            return log_loss(y_true[trn_idx], p) + 1e-4 * np.sum(w_norm ** 2)

        init_w = np.ones(n_models) / n_models
        res_arith = minimize(
            arith_obj, init_w, method='L-BFGS-B',
            bounds=[(0, 1) for _ in range(n_models)]
        )
        w_opt = np.clip(res_arith.x, 0, None)
        w_opt = w_opt / np.sum(w_opt) if np.sum(w_opt) > 0 else init_w
        fold_weights.append(w_opt)

        oof_arith[val_idx] = np.clip(np.dot(val_matrix[val_idx], w_opt), 1e-7, 1.0 - 1e-7)
        test_arith_folds[:, fold_idx] = np.clip(np.dot(test_matrix, w_opt), 1e-7, 1.0 - 1e-7)

    test_geom = np.mean(test_geom_folds, axis=1)
    test_arith = np.mean(test_arith_folds, axis=1)
    best_weights = np.mean(fold_weights, axis=0)

    def mixing_obj(params):
        alpha = 1.0 / (1.0 + np.exp(-params[0]))
        blend = alpha * oof_arith + (1.0 - alpha) * oof_geom
        blend = np.clip(blend, 1e-7, 1.0 - 1e-7)
        return log_loss(y_true, blend)

    mix_res = minimize(mixing_obj, [0.0], method='L-BFGS-B')
    opt_alpha = 1.0 / (1.0 + np.exp(-mix_res.x[0]))

    oof_hybrid = np.clip(opt_alpha * oof_arith + (1.0 - opt_alpha) * oof_geom, 1e-7, 1.0 - 1e-7)
    test_hybrid = np.clip(opt_alpha * test_arith + (1.0 - opt_alpha) * test_geom, 1e-7, 1.0 - 1e-7)

    def beta_calibration_obj(params):
        a, b, c = params
        log_p = np.log(oof_hybrid)
        log_1mp = np.log(1.0 - oof_hybrid)
        calib_logit = a * log_p - b * log_1mp + c
        p_calib = expit(np.clip(calib_logit, -30, 30))
        p_calib = np.clip(p_calib, 1e-15, 1.0 - 1e-15)
        reg = 1e-3 * ((a - 1.0) ** 2 + (b - 1.0) ** 2 + c ** 2)
        return log_loss(y_true, p_calib) + reg

    init_calib = [1.0, 1.0, 0.0]
    bounds_calib = [(0.1, 10.0), (0.1, 10.0), (-5.0, 5.0)]
    calib_res = minimize(beta_calibration_obj, init_calib, method='L-BFGS-B', bounds=bounds_calib)
    a_opt, b_opt, c_opt = calib_res.x

    final_val_logit = a_opt * np.log(oof_hybrid) - b_opt * np.log(1.0 - oof_hybrid) + c_opt
    final_val = np.clip(expit(np.clip(final_val_logit, -30, 30)), 1e-15, 1.0 - 1e-15)

    final_test_logit = a_opt * np.log(test_hybrid) - b_opt * np.log(1.0 - test_hybrid) + c_opt
    final_test = np.clip(expit(np.clip(final_test_logit, -30, 30)), 1e-15, 1.0 - 1e-15)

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