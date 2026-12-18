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


class StandardDenseBlock(nn.Module):
    def __init__(self, in_features, out_features, dropout=0.2):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)
        self.norm = nn.BatchNorm1d(out_features)
        self.drop = nn.Dropout(dropout)
        self.shortcut = nn.Linear(in_features, out_features) if in_features != out_features else nn.Identity()

    def forward(self, x):
        res = self.shortcut(x)
        h = F.silu(self.fc(x))
        h = self.norm(h)
        h = self.drop(h)
        return h + res


class TabularMLP(nn.Module):
    def __init__(self, in_features, hidden_dims=[512, 256, 128], dropout=0.25, gated=True):
        super().__init__()
        self.input_norm = nn.BatchNorm1d(in_features)
        
        block_cls = GatedDenseBlock if gated else StandardDenseBlock
        layers = []
        prev_dim = in_features
        for h_dim in hidden_dims:
            layers.append(block_cls(prev_dim, h_dim, dropout=dropout))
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


def optimize_ensemble_weights(val_predictions, y_true):
    val_matrix = np.column_stack(val_predictions)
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
    return final_val, log_loss(y_true, final_val)


def run_pipeline(X, y, splits, use_feature_subsampling=True, use_gated_nn=True, use_nn_best_checkpoint=True):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    n_samples = len(X)
    
    oof_cb = np.zeros(n_samples, dtype=np.float64)
    oof_lgb = np.zeros(n_samples, dtype=np.float64)
    oof_xgb = np.zeros(n_samples, dtype=np.float64)
    oof_nn = np.zeros(n_samples, dtype=np.float64)

    rsm_val = 0.4 if use_feature_subsampling else 1.0
    feat_frac_val = 0.3 if use_feature_subsampling else 1.0
    colsample_val = 0.4 if use_feature_subsampling else 1.0

    cb_params = {
        'loss_function': 'Logloss',
        'eval_metric': 'Logloss',
        'iterations': 1200,
        'learning_rate': 0.03,
        'depth': 6,
        'rsm': rsm_val,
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
        'feature_fraction': feat_frac_val,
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
        'colsample_bytree': colsample_val,
        'n_estimators': 1200,
        'random_state': 42,
        'tree_method': 'hist',
        'n_jobs': -1
    }

    for fold, (train_idx, val_idx) in enumerate(splits):
        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        # 1. CatBoost
        cb = CatBoostClassifier(**cb_params)
        cb.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=40, verbose=False)
        oof_cb[val_idx] = cb.predict_proba(X_val)[:, 1]

        # 2. LightGBM
        lgb_model = lgb.LGBMClassifier(**lgb_params)
        lgb_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)]
        )
        oof_lgb[val_idx] = lgb_model.predict_proba(X_val)[:, 1]

        # 3. XGBoost
        xgb_model = xgb.XGBClassifier(**xgb_params, early_stopping_rounds=40)
        xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        oof_xgb[val_idx] = xgb_model.predict_proba(X_val)[:, 1]

        # 4. Tabular NN
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        train_dataset = TensorDataset(
            torch.tensor(X_train_scaled, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.float32)
        )
        val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32).to(device)
        train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)

        nn_model = TabularMLP(
            in_features=X.shape[1],
            hidden_dims=[512, 256, 128],
            dropout=0.3,
            gated=use_gated_nn
        ).to(device)

        criterion = nn.BCELoss()
        optimizer = torch.optim.AdamW(nn_model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)

        best_val_loss = float('inf')
        best_val_preds = None
        last_val_preds = None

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
                last_val_preds = val_p
                if val_loss_epoch < best_val_loss:
                    best_val_loss = val_loss_epoch
                    best_val_preds = val_p

        oof_nn[val_idx] = best_val_preds if use_nn_best_checkpoint else last_val_preds

    oof_models = [oof_cb, oof_lgb, oof_xgb, oof_nn]
    _, ensemble_score = optimize_ensemble_weights(oof_models, y)
    
    return {
        'ensemble': ensemble_score,
        'cb': log_loss(y, oof_cb),
        'lgb': log_loss(y, oof_lgb),
        'xgb': log_loss(y, oof_xgb),
        'nn': log_loss(y, np.clip(oof_nn, 1e-15, 1 - 1e-15))
    }


def main():
    seed_everything(42)
    train_path = './input/train.csv'
    train_df = pd.read_csv(train_path)

    target_col = 'Activity'
    feature_cols = [col for col in train_df.columns if col != target_col]

    X = train_df[feature_cols].values.astype(np.float32)
    y = train_df[target_col].values.astype(np.float32)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(skf.split(X, y))

    print("================================================================")
    print("                     STARTING ABLATION STUDY                    ")
    print("================================================================")

    # 1. Baseline Full System
    print("\n[Running Baseline Configuration]...")
    baseline_res = run_pipeline(
        X, y, splits,
        use_feature_subsampling=True,
        use_gated_nn=True,
        use_nn_best_checkpoint=True
    )
    print(f"Baseline Ensemble Log Loss: {baseline_res['ensemble']:.5f}")
    print(f"  - CatBoost OOF: {baseline_res['cb']:.5f}")
    print(f"  - LightGBM OOF: {baseline_res['lgb']:.5f}")
    print(f"  - XGBoost OOF:  {baseline_res['xgb']:.5f}")
    print(f"  - TabularNN OOF:{baseline_res['nn']:.5f}")

    # 2. Ablation 1: Disable Feature Subsampling in Tree Models (colsample / rsm / feature_fraction = 1.0)
    print("\n[Ablation 1: Disable Tree Feature Subsampling (colsample/rsm = 1.0)]...")
    ablation1_res = run_pipeline(
        X, y, splits,
        use_feature_subsampling=False,
        use_gated_nn=True,
        use_nn_best_checkpoint=True
    )
    delta1 = ablation1_res['ensemble'] - baseline_res['ensemble']
    print(f"Ablation 1 Ensemble Log Loss: {ablation1_res['ensemble']:.5f} (Delta: {delta1:+.5f})")
    print(f"  - CatBoost OOF: {ablation1_res['cb']:.5f}")
    print(f"  - LightGBM OOF: {ablation1_res['lgb']:.5f}")
    print(f"  - XGBoost OOF:  {ablation1_res['xgb']:.5f}")

    # 3. Ablation 2: Standard Dense MLP instead of Gated MLP
    print("\n[Ablation 2: Replace Gated Dense Blocks with Standard Linear Blocks in NN]...")
    ablation2_res = run_pipeline(
        X, y, splits,
        use_feature_subsampling=True,
        use_gated_nn=False,
        use_nn_best_checkpoint=True
    )
    delta2 = ablation2_res['ensemble'] - baseline_res['ensemble']
    print(f"Ablation 2 Ensemble Log Loss: {ablation2_res['ensemble']:.5f} (Delta: {delta2:+.5f})")
    print(f"  - TabularNN OOF: {ablation2_res['nn']:.5f}")

    # 4. Ablation 3: Disable Best Validation Checkpointing in NN (Use Last Epoch Preds)
    print("\n[Ablation 3: Disable NN Best Checkpoint Selection (Use Last Epoch Checkpoint)]...")
    ablation3_res = run_pipeline(
        X, y, splits,
        use_feature_subsampling=True,
        use_gated_nn=True,
        use_nn_best_checkpoint=False
    )
    delta3 = ablation3_res['ensemble'] - baseline_res['ensemble']
    print(f"Ablation 3 Ensemble Log Loss: {ablation3_res['ensemble']:.5f} (Delta: {delta3:+.5f})")
    print(f"  - TabularNN OOF: {ablation3_res['nn']:.5f}")

    print("\n================================================================")
    print("                      ABLATION SUMMARY RESULTS                  ")
    print("================================================================")
    print(f"Baseline (Full Pipeline):                     Log Loss = {baseline_res['ensemble']:.5f}")
    print(f"Ablation 1 (No Tree Feature Subsampling):     Log Loss = {ablation1_res['ensemble']:.5f} | Delta = {delta1:+.5f}")
    print(f"Ablation 2 (Standard MLP instead of Gated):   Log Loss = {ablation2_res['ensemble']:.5f} | Delta = {delta2:+.5f}")
    print(f"Ablation 3 (No NN Best Checkpoint Selection): Log Loss = {ablation3_res['ensemble']:.5f} | Delta = {delta3:+.5f}")
    print("----------------------------------------------------------------")

    deltas = {
        'Tree Feature Subsampling Regularization (rsm/colsample)': delta1,
        'Gated Dense Mechanism in Tabular MLP': delta2,
        'NN Best Validation Checkpoint Selection': delta3
    }
    most_critical = max(deltas, key=deltas.get)
    print(f"Conclusion: '{most_critical}' contributes the most to the overall performance degradation when removed (Delta: {deltas[most_critical]:+.5f}).")


if __name__ == '__main__':
    main()