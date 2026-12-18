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


class TabularNN(nn.Module):
    def __init__(self, in_features, hidden_dim=256, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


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
        criterion = nn.BCELoss()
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
            oof_preds_nn[val_idx] = nn_model(val_tensor).cpu().numpy()

    # --- Single Model Standalone Evaluations ---
    score_cb = log_loss(y, np.clip(oof_preds_cb, 1e-15, 1 - 1e-15))
    score_lgb = log_loss(y, np.clip(oof_preds_lgb, 1e-15, 1 - 1e-15))
    score_xgb = log_loss(y, np.clip(oof_preds_xgb, 1e-15, 1 - 1e-15))
    score_nn = log_loss(y, np.clip(oof_preds_nn, 1e-15, 1 - 1e-15))

    # --- Baseline: Full Ensemble ---
    all_models = {
        'CatBoost': oof_preds_cb,
        'LightGBM': oof_preds_lgb,
        'XGBoost': oof_preds_xgb,
        'TabularNN': oof_preds_nn
    }

    full_oof_blend, full_weights = ensemble_opt_weights(list(all_models.values()), y)
    full_score = log_loss(y, full_oof_blend)

    # --- Ablation 1: Simple Equal Averaging vs SLSQP Optimization ---
    equal_blend = np.clip(np.mean(list(all_models.values()), axis=0), 1e-15, 1 - 1e-15)
    score_equal_weighting = log_loss(y, equal_blend)

    # --- Ablations 2-5: Leave-One-Model-Out Ablations ---
    ablation_results = {}
    for excluded_model in all_models.keys():
        subset_preds = [preds for name, preds in all_models.items() if name != excluded_model]
        ablated_oof_blend, _ = ensemble_opt_weights(subset_preds, y)
        ablated_score = log_loss(y, ablated_oof_blend)
        ablation_results[f'Exclude {excluded_model}'] = ablated_score

    print("================ ABLATION STUDY RESULTS ================")
    print(f"Individual Model - CatBoost Log Loss:    {score_cb:.5f}")
    print(f"Individual Model - LightGBM Log Loss:    {score_lgb:.5f}")
    print(f"Individual Model - XGBoost Log Loss:     {score_xgb:.5f}")
    print(f"Individual Model - TabularNN Log Loss:   {score_nn:.5f}")
    print("--------------------------------------------------------")
    print(f"Baseline (Full 4-Model SLSQP Ensemble):   {full_score:.5f}")
    print(f"Ablation: Simple Equal Averaging:        {score_equal_weighting:.5f} (Delta: {score_equal_weighting - full_score:+.5f})")

    impacts = {}
    for ablation_name, score in ablation_results.items():
        delta = score - full_score
        impacts[ablation_name] = delta
        print(f"Ablation: {ablation_name:<28} Log Loss: {score:.5f} (Delta: {delta:+.5f})")

    # Determine highest performance contributor
    most_impactful_ablation = max(impacts, key=impacts.get)
    highest_delta = impacts[most_impactful_ablation]
    most_critical_component = most_impactful_ablation.replace("Exclude ", "")

    print("========================================================")
    print(f"Conclusion: '{most_critical_component}' contributes the most to the overall performance (Exclusion increases Log Loss by {highest_delta:.5f}).")


if __name__ == '__main__':
    main()