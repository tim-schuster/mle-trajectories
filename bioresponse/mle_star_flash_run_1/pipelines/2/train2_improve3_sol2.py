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
from scipy.interpolate import PchipInterpolator
from sklearn.metrics import log_loss
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.linear_model import LogisticRegression


def ensemble_opt_weights(val_predictions, y_true, test_predictions):
    val_matrix = np.column_stack(val_predictions)
    test_matrix = np.column_stack(test_predictions)
    
    eps = 1e-7
    val_clipped = np.clip(val_matrix, eps, 1.0 - eps)
    test_clipped = np.clip(test_matrix, eps, 1.0 - eps)
    n_samples, n_models = val_clipped.shape
    n_test = test_clipped.shape[0]
    y_true = np.asarray(y_true, dtype=float)

    # 1. Optimize continuous power-mean (generalized mean) weights & power parameter
    def compute_power_mean(probs, weights, p):
        w_norm = weights / np.maximum(np.sum(weights), 1e-12)
        if abs(p) < 1e-3:
            log_p = np.dot(np.log(probs), w_norm)
            return np.exp(log_p)
        else:
            powered = np.dot(np.power(probs, p), w_norm)
            powered = np.maximum(powered, 1e-15)
            return np.power(powered, 1.0 / p)

    def power_mean_objective(params):
        p = params[0]
        weights = np.maximum(params[1:], 1e-6)
        blend = compute_power_mean(val_clipped, weights, p)
        blend = np.clip(blend, eps, 1.0 - eps)
        return log_loss(y_true, blend)

    init_params = np.concatenate([[1.0], np.ones(n_models) / n_models])
    bounds = [(-3.0, 3.0)] + [(0.0, 1.0) for _ in range(n_models)]
    
    res_pm = minimize(
        power_mean_objective,
        init_params,
        method='L-BFGS-B',
        bounds=bounds,
        options={'maxiter': 250, 'ftol': 1e-7}
    )
    opt_p = res_pm.x[0]
    opt_weights = np.maximum(res_pm.x[1:], 1e-6)
    opt_weights = opt_weights / np.sum(opt_weights)

    val_pm = compute_power_mean(val_clipped, opt_weights, opt_p)
    test_pm = compute_power_mean(test_clipped, opt_weights, opt_p)

    # 2. Extract augmented feature matrix: logits, pairwise interactions, prediction-entropy, power-mean
    def build_augmented_features(probs, pm_feat):
        prob_c = np.clip(probs, eps, 1.0 - eps)
        logit_feats = logit(prob_c)
        
        # Entropy across models
        entropy_feat = -np.mean(prob_c * np.log(prob_c) + (1.0 - prob_c) * np.log(1.0 - prob_c), axis=1, keepdims=True)
        # Model disagreement / variance
        var_feat = np.var(logit_feats, axis=1, keepdims=True)
        # Generalized power-mean feature in logit space
        pm_logit = logit(np.clip(pm_feat, eps, 1.0 - eps))[:, None]

        # Pairwise interaction features between model logits
        interactions = []
        for i in range(n_models):
            for j in range(i + 1, n_models):
                interactions.append((logit_feats[:, i] * logit_feats[:, j])[:, None])
                interactions.append(np.abs(logit_feats[:, i] - logit_feats[:, j])[:, None])

        if len(interactions) > 0:
            interaction_matrix = np.hstack(interactions)
            X_aug = np.hstack([logit_feats, pm_logit, entropy_feat, var_feat, interaction_matrix])
        else:
            X_aug = np.hstack([logit_feats, pm_logit, entropy_feat, var_feat])
        return X_aug

    X_val_aug = build_augmented_features(val_clipped, val_pm)
    X_test_aug = build_augmented_features(test_clipped, test_pm)

    # 3. Repeated Stratified K-Fold Logit Stacking with ElasticNet Regularization
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
    oof_stack_preds = np.zeros(n_samples)
    oof_counts = np.zeros(n_samples)
    test_stack_preds = np.zeros(n_test)

    for train_idx, fold_val_idx in rskf.split(X_val_aug, y_true.astype(int)):
        X_tr, y_tr = X_val_aug[train_idx], y_true[train_idx]
        X_va = X_val_aug[fold_val_idx]

        meta_clf = LogisticRegression(
            penalty='elasticnet',
            solver='saga',
            l1_ratio=0.3,
            C=0.5,
            max_iter=500,
            random_state=42
        )
        meta_clf.fit(X_tr, y_tr)

        val_pred = meta_clf.predict_proba(X_va)[:, 1]
        oof_stack_preds[fold_val_idx] += val_pred
        oof_counts[fold_val_idx] += 1
        test_stack_preds += meta_clf.predict_proba(X_test_aug)[:, 1] / rskf.get_n_splits()

    oof_stack_preds /= np.maximum(oof_counts, 1)

    # 4. Monotonic P-spline Calibration with Adaptive Tail-Shrinkage
    def fit_monotonic_spline_calibrator(preds, y, n_knots=15, tail_shrink=0.01):
        order = np.argsort(preds)
        sorted_preds = preds[order]
        sorted_y = y[order]

        # Uniform quantile knot placement with boundary anchor padding
        quantiles = np.linspace(0.01, 0.99, n_knots)
        knot_x = np.quantile(sorted_preds, quantiles)
        knot_x = np.unique(np.clip(knot_x, eps, 1.0 - eps))
        
        # Calculate smoothed target rates at knot bins
        knot_y = []
        bin_edges = np.concatenate([[-np.inf], (knot_x[:-1] + knot_x[1:]) / 2.0, [np.inf]])
        global_mean = np.mean(y)
        
        for i in range(len(knot_x)):
            mask = (sorted_preds >= bin_edges[i]) & (sorted_preds < bin_edges[i+1])
            if np.sum(mask) >= 5:
                # Empirical Bayesian smoothing towards global prior
                emp_rate = np.mean(sorted_y[mask])
                weight = len(sorted_y[mask]) / (len(sorted_y[mask]) + 10.0)
                knot_y.append(weight * emp_rate + (1.0 - weight) * global_mean)
            else:
                knot_y.append(knot_x[i])
        
        knot_x = np.concatenate([[0.0], knot_x, [1.0]])
        knot_y = np.maximum.accumulate(np.concatenate([[0.0], knot_y, [1.0]]))
        knot_y = np.clip(knot_y, 0.0, 1.0)
        
        # PCHIP ensures monotonicity preserving cubic spline
        pchip = PchipInterpolator(knot_x, knot_y, extrapolate=False)

        def calibrate(p):
            p_bounded = np.clip(p, 0.0, 1.0)
            calibrated = pchip(p_bounded)
            calibrated = np.nan_to_num(calibrated, nan=p_bounded)
            
            # Adaptive tail shrinkage to prevent log loss degradation near 0 and 1
            calibrated_shrunk = (1.0 - 2.0 * tail_shrink) * calibrated + tail_shrink
            return np.clip(calibrated_shrunk, 1e-15, 1.0 - 1e-15)

        return calibrate

    calibrator = fit_monotonic_spline_calibrator(oof_stack_preds, y_true)
    final_val = calibrator(oof_stack_preds)
    final_test = calibrator(test_stack_preds)

    return final_val, final_test, opt_weights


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