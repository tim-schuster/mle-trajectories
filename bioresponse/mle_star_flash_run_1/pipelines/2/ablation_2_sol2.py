import copy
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


def ensemble_opt_weights(val_predictions, y_true):
    val_matrix = np.column_stack(val_predictions)
    n_models = val_matrix.shape[1]

    def objective(weights):
        weights = weights / np.sum(weights)
        blend = np.clip(np.dot(val_matrix, weights), 1e-15, 1 - 1e-15)
        return log_loss(y_true, blend)

    init_weights = np.ones(n_models) / n_models
    bounds = [(0, 1) for _ in range(n_models)]
    constraints = ({'type': 'eq', 'fun': lambda w: 1.0 - np.sum(w)})

    res = minimize(objective, init_weights, method='SLSQP', bounds=bounds, constraints=constraints)
    best_weights = res.x / np.sum(res.x)
    final_val = np.clip(np.dot(val_matrix, best_weights), 1e-15, 1 - 1e-15)

    return final_val, best_weights


def train_tree_models(X, y, folds):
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

    oof_cb = np.zeros(len(X))
    oof_lgb = np.zeros(len(X))
    oof_xgb = np.zeros(len(X))

    for train_idx, val_idx in folds:
        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        # CatBoost
        cb_model = CatBoostClassifier(**cb_params)
        cb_model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=50, verbose=False)
        oof_cb[val_idx] = cb_model.predict_proba(X_val)[:, 1]

        # LightGBM
        lgb_model = lgb.LGBMClassifier(**lgb_params)
        lgb_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
        )
        oof_lgb[val_idx] = lgb_model.predict_proba(X_val)[:, 1]

        # XGBoost
        xgb_model = xgb.XGBClassifier(**xgb_params, early_stopping_rounds=50)
        xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        oof_xgb[val_idx] = xgb_model.predict_proba(X_val)[:, 1]

    return oof_cb, oof_lgb, oof_xgb


def train_nn_oof(X, y, folds, use_mixup=True, use_ema=True, use_onecycle=True):
    seed_everything(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    oof_preds_nn = np.zeros(len(X))

    for train_idx, val_idx in folds:
        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        train_dataset = TensorDataset(
            torch.FloatTensor(X_train_scaled),
            torch.FloatTensor(y_train)
        )
        val_tensor = torch.FloatTensor(X_val_scaled).to(device)
        train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, drop_last=False)

        nn_model = TabularNN(in_features=X.shape[1], hidden_dim=256, dropout=0.3).to(device)

        if use_ema:
            ema_model = copy.deepcopy(nn_model).eval()
            for param in ema_model.parameters():
                param.requires_grad_(False)

        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(nn_model.parameters(), lr=1e-3, weight_decay=1e-4)

        epochs = 35
        if use_onecycle:
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=3e-3,
                steps_per_epoch=len(train_loader),
                epochs=epochs,
                pct_start=0.1,
                anneal_strategy='cos'
            )
        else:
            scheduler = None

        mixup_alpha = 0.2 if use_mixup else 0.0
        ema_decay = 0.995

        for epoch in range(epochs):
            nn_model.train()
            for bx, by in train_loader:
                bx, by = bx.to(device), by.to(device)

                if mixup_alpha > 0 and bx.size(0) > 1:
                    lam = np.random.beta(mixup_alpha, mixup_alpha)
                    perm = torch.randperm(bx.size(0))
                    bx_mixed = lam * bx + (1.0 - lam) * bx[perm]
                    by_mixed = lam * by + (1.0 - lam) * by[perm]
                else:
                    bx_mixed, by_mixed = bx, by

                optimizer.zero_grad()
                preds = nn_model(bx_mixed)
                loss = criterion(preds, by_mixed)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(nn_model.parameters(), max_norm=1.0)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

                if use_ema:
                    with torch.no_grad():
                        for p_ema, p in zip(ema_model.parameters(), nn_model.parameters()):
                            p_ema.copy_(p_ema * ema_decay + p.data * (1.0 - ema_decay))

        eval_model = ema_model if use_ema else nn_model
        eval_model.eval()
        with torch.no_grad():
            oof_preds_nn[val_idx] = torch.sigmoid(eval_model(val_tensor)).cpu().numpy()

    return oof_preds_nn


def main():
    seed_everything(42)
    train_path = './input/train.csv'
    train_df = pd.read_csv(train_path)

    target_col = 'Activity'
    feature_cols = [col for col in train_df.columns if col != target_col]

    X = train_df[feature_cols].values
    y = train_df[target_col].values

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(X, y))

    print("=== Training Fixed GBDT Models ===")
    oof_cb, oof_lgb, oof_xgb = train_tree_models(X, y, folds)

    print(f"CatBoost OOF Log Loss: {log_loss(y, oof_cb):.5f}")
    print(f"LightGBM OOF Log Loss: {log_loss(y, oof_lgb):.5f}")
    print(f"XGBoost  OOF Log Loss: {log_loss(y, oof_xgb):.5f}")
    print("-" * 65)

    experiments = {
        "Baseline (Full Pipeline: Mixup + EMA + OneCycleLR)": {
            "use_mixup": True, "use_ema": True, "use_onecycle": True
        },
        "Ablation 1: Disable Mixup Augmentation (mixup_alpha=0.0)": {
            "use_mixup": False, "use_ema": True, "use_onecycle": True
        },
        "Ablation 2: Disable Exponential Moving Average (No EMA)": {
            "use_mixup": True, "use_ema": False, "use_onecycle": True
        },
        "Ablation 3: Disable OneCycleLR Scheduler (Constant LR)": {
            "use_mixup": True, "use_ema": True, "use_onecycle": False
        }
    }

    results = {}
    print("=== Running Ablation Studies on Neural Regularization Components ===")

    for exp_name, params in experiments.items():
        oof_nn = train_nn_oof(X, y, folds, **params)
        nn_score = log_loss(y, oof_nn)

        oof_list = [oof_cb, oof_lgb, oof_xgb, oof_nn]
        final_oof, weights = ensemble_opt_weights(oof_list, y)
        ensemble_score = log_loss(y, final_oof)

        results[exp_name] = {
            "nn_score": nn_score,
            "ensemble_score": ensemble_score,
            "weights": weights
        }
        print(f"[{exp_name}]")
        print(f"  -> NN OOF Log Loss: {nn_score:.5f}")
        print(f"  -> Ensemble OOF Log Loss: {ensemble_score:.5f} | Weights (CB, LGB, XGB, NN): {np.round(weights, 3)}")

    baseline_ens_score = results["Baseline (Full Pipeline: Mixup + EMA + OneCycleLR)"]["ensemble_score"]
    baseline_nn_score = results["Baseline (Full Pipeline: Mixup + EMA + OneCycleLR)"]["nn_score"]

    print("\n" + "=" * 80)
    print("ABLATION STUDY PERFORMANCE SUMMARY")
    print("=" * 80)
    print(f"{'Experiment':<58} | {'NN Loss':<8} | {'Ens Loss':<8} | {'Delta Ens'}")
    print("-" * 80)

    max_delta = -1.0
    most_impactful_part = None

    for exp_name, res in results.items():
        delta = res["ensemble_score"] - baseline_ens_score
        print(f"{exp_name:<58} | {res['nn_score']:.5f}  | {res['ensemble_score']:.5f}   | {delta:+.5f}")
        if exp_name != "Baseline (Full Pipeline: Mixup + EMA + OneCycleLR)":
            if abs(delta) > max_delta or (delta > 0 and delta > max_delta):
                max_delta = delta
                most_impactful_part = exp_name

    print("=" * 80)
    print(f"Conclusion: The component contributing most to overall ensemble performance is: {most_impactful_part} (Harm when removed / Delta = {max_delta:+.5f}).")


if __name__ == '__main__':
    main()