import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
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


class GatedDenseBlock(nn.Module):
    def __init__(self, in_features, out_features, dropout=0.2):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features * 2)
        self.norm = nn.BatchNorm1d(out_features)
        self.drop = nn.Dropout(dropout)
        self.shortcut = nn.Linear(in_features, out_features) if in_features != out_features else nn.Identity()

    def forward(self, x):
        res = self.shortcut(x)
        h1, h2 = self.fc(x).chunk(2, dim=-1)
        h = F.silu(h1) * torch.sigmoid(h2)
        h = self.norm(h)
        h = self.drop(h)
        return h + res


class TabularMLP(nn.Module):
    def __init__(self, in_features, hidden_dims=[512, 256, 128], dropout=0.25):
        super().__init__()
        self.input_norm = nn.BatchNorm1d(in_features)
        
        layers = []
        prev_dim = in_features
        for h_dim in hidden_dims:
            layers.append(GatedDenseBlock(prev_dim, h_dim, dropout=dropout))
            prev_dim = h_dim
        self.backbone = nn.Sequential(*layers)
        
        self.head = nn.Sequential(
            nn.Linear(prev_dim, 64),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.input_norm(x)
        feat = self.backbone(x)
        out = self.head(feat).squeeze(-1)
        return out


def ensemble_opt_weights(val_predictions, y_true, test_predictions):
    val_matrix = np.column_stack(val_predictions)
    test_matrix = np.column_stack(test_predictions)
    n_models = val_matrix.shape[1]

    def objective(weights):
        weights = np.maximum(weights, 0)
        s = np.sum(weights)
        if s > 0:
            weights = weights / s
        else:
            weights = np.ones(n_models) / n_models
        blend = np.clip(np.dot(val_matrix, weights), 1e-15, 1 - 1e-15)
        return log_loss(y_true, blend)

    init_weights = np.ones(n_models) / n_models
    bounds = [(0, 1) for _ in range(n_models)]
    constraints = ({'type': 'eq', 'fun': lambda w: 1.0 - np.sum(w)})

    res = minimize(objective, init_weights, method='SLSQP', bounds=bounds, constraints=constraints)
    best_weights = np.maximum(res.x, 0)
    best_weights = best_weights / np.sum(best_weights)

    final_val = np.clip(np.dot(val_matrix, best_weights), 1e-15, 1 - 1e-15)
    final_test = np.clip(np.dot(test_matrix, best_weights), 1e-15, 1 - 1e-15)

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

    X = train_df[feature_cols].values.astype(np.float32)
    y = train_df[target_col].values.astype(np.float32)
    test_X = test_df[feature_cols].values.astype(np.float32)

    n_splits = 5
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    oof_preds_cb = np.zeros(len(X), dtype=np.float64)
    oof_preds_lgb = np.zeros(len(X), dtype=np.float64)
    oof_preds_xgb = np.zeros(len(X), dtype=np.float64)
    oof_preds_nn = np.zeros(len(X), dtype=np.float64)

    test_preds_cb = np.zeros(len(test_X), dtype=np.float64)
    test_preds_lgb = np.zeros(len(test_X), dtype=np.float64)
    test_preds_xgb = np.zeros(len(test_X), dtype=np.float64)
    test_preds_nn = np.zeros(len(test_X), dtype=np.float64)

    cb_params = {
        'loss_function': 'Logloss',
        'eval_metric': 'Logloss',
        'iterations': 1200,
        'learning_rate': 0.03,
        'depth': 6,
        'rsm': 0.4,
        'l2_leaf_reg': 5.0,
        'random_seed': 42,
        'verbose': False,
        'thread_count': -1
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
        'n_estimators': 1200,
        'n_jobs': -1
    }

    xgb_params = {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'learning_rate': 0.03,
        'max_depth': 6,
        'subsample': 0.8,
        'colsample_bytree': 0.4,
        'n_estimators': 1200,
        'random_state': 42,
        'tree_method': 'hist',
        'n_jobs': -1
    }

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        # 1. Train CatBoost
        cb_model = CatBoostClassifier(**cb_params)
        cb_model.fit(
            X_train, y_train,
            eval_set=(X_val, y_val),
            early_stopping_rounds=40,
            verbose=False
        )
        oof_preds_cb[val_idx] = cb_model.predict_proba(X_val)[:, 1]
        test_preds_cb += cb_model.predict_proba(test_X)[:, 1] / n_splits

        # 2. Train LightGBM
        lgb_model = lgb.LGBMClassifier(**lgb_params)
        lgb_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)]
        )
        oof_preds_lgb[val_idx] = lgb_model.predict_proba(X_val)[:, 1]
        test_preds_lgb += lgb_model.predict_proba(test_X)[:, 1] / n_splits

        # 3. Train XGBoost
        xgb_model = xgb.XGBClassifier(**xgb_params, early_stopping_rounds=40)
        xgb_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        oof_preds_xgb[val_idx] = xgb_model.predict_proba(X_val)[:, 1]
        test_preds_xgb += xgb_model.predict_proba(test_X)[:, 1] / n_splits

        # 4. Train Neural Network (Fast Gated MLP)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        X_test_scaled = scaler.transform(test_X)

        train_dataset = TensorDataset(
            torch.tensor(X_train_scaled, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.float32)
        )
        val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32).to(device)
        test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32).to(device)

        train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)

        nn_model = TabularMLP(in_features=X.shape[1], hidden_dims=[512, 256, 128], dropout=0.3).to(device)
        criterion = nn.BCELoss()
        optimizer = torch.optim.AdamW(nn_model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)

        best_val_loss = float('inf')
        best_val_preds = None
        best_test_preds = None

        for epoch in range(30):
            nn_model.train()
            for bx, by in train_loader:
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad()
                preds = nn_model(bx)
                loss = criterion(preds, by)
                loss.backward()
                optimizer.step()
            scheduler.step()

            nn_model.eval()
            with torch.no_grad():
                val_p = nn_model(val_tensor).cpu().numpy()
                val_loss_epoch = log_loss(y_val, np.clip(val_p, 1e-15, 1 - 1e-15))
                if val_loss_epoch < best_val_loss:
                    best_val_loss = val_loss_epoch
                    best_val_preds = val_p
                    best_test_preds = nn_model(test_tensor).cpu().numpy()

        oof_preds_nn[val_idx] = best_val_preds
        test_preds_nn += best_test_preds / n_splits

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