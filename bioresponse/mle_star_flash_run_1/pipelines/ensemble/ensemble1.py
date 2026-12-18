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
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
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
    os.environ['PYTHONHASHSEED'] = str(seed)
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
    y = train_df[target_col].values
    X_test_raw = test_df[feature_cols].copy()

    # 1. Feature Engineering
    stats_train = extract_row_stats(X_raw, feature_cols)
    stats_test = extract_row_stats(X_test_raw, feature_cols)

    n_components = min(15, len(feature_cols))
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    svd_train = pd.DataFrame(
        svd.fit_transform(X_raw[feature_cols]),
        index=X_raw.index,
        columns=[f'svd_{i}' for i in range(n_components)]
    )
    svd_test = pd.DataFrame(
        svd.transform(X_test_raw[feature_cols]),
        index=X_test_raw.index,
        columns=[f'svd_{i}' for i in range(n_components)]
    )

    X_full = pd.concat([X_raw, stats_train, svd_train], axis=1).values
    X_test_full = pd.concat([X_test_raw, stats_test, svd_test], axis=1).values

    n_splits = 5
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    model_names = ['lgb1', 'cb1', 'xgb1', 'et', 'mlp', 'lgb2', 'cb2', 'xgb2', 'nn']
    n_models = len(model_names)

    oof_preds = {m: np.zeros(len(X_full)) for m in model_names}
    test_preds = {m: np.zeros(len(X_test_full)) for m in model_names}

    # Model Hyperparameter Specifications
    lgb1_params = {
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
        'n_estimators': 1500,
        'random_state': 42
    }

    cb1_params = {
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

    xgb1_params = {
        'n_estimators': 1500,
        'learning_rate': 0.03,
        'max_depth': 6,
        'subsample': 0.8,
        'colsample_bytree': 0.6,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'tree_method': 'hist',
        'eval_metric': 'logloss',
        'random_state': 42
    }

    lgb2_params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'boosting_type': 'gbdt',
        'learning_rate': 0.03,
        'num_leaves': 48,
        'extra_trees': True,
        'path_smooth': 0.1,
        'feature_fraction': 0.3,
        'bagging_fraction': 0.8,
        'bagging_freq': 1,
        'lambda_l1': 1.0,
        'lambda_l2': 5.0,
        'random_state': 42,
        'verbose': -1,
        'n_estimators': 1500
    }

    cb2_params = {
        'loss_function': 'Logloss',
        'eval_metric': 'Logloss',
        'iterations': 1500,
        'learning_rate': 0.03,
        'depth': 5,
        'bootstrap_type': 'MVS',
        'border_count': 128,
        'rsm': 0.4,
        'l2_leaf_reg': 5.0,
        'random_seed': 42,
        'verbose': False
    }

    xgb2_params = {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'learning_rate': 0.03,
        'max_depth': 6,
        'grow_policy': 'lossguide',
        'subsample': 0.8,
        'colsample_bytree': 0.4,
        'colsample_bynode': 0.7,
        'n_estimators': 1500,
        'random_state': 42,
        'tree_method': 'hist'
    }

    # Helper function for fold-wise isotonic calibration
    def calibrate_fold(train_prob, val_prob, test_prob, y_fold_train):
        calibrator = IsotonicRegression(out_of_bounds='clip', y_min=1e-6, y_max=1.0 - 1e-6)
        calibrator.fit(train_prob, y_fold_train)
        val_cal = np.clip(calibrator.transform(val_prob), 1e-6, 1.0 - 1e-6)
        test_cal = np.clip(calibrator.transform(test_prob), 1e-6, 1.0 - 1e-6)
        return val_cal, test_cal

    for fold, (trn_idx, val_idx) in enumerate(skf.split(X_full, y)):
        X_train, y_train = X_full[trn_idx], y[trn_idx]
        X_val, y_val = X_full[val_idx], y[val_idx]
        X_test = X_test_full

        # 1. LGBM 1
        model_lgb1 = lgb.LGBMClassifier(**lgb1_params)
        model_lgb1.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
        )
        tr_p = model_lgb1.predict_proba(X_train)[:, 1]
        va_p = model_lgb1.predict_proba(X_val)[:, 1]
        te_p = model_lgb1.predict_proba(X_test)[:, 1]
        va_cal, te_cal = calibrate_fold(tr_p, va_p, te_p, y_train)
        oof_preds['lgb1'][val_idx] = va_cal
        test_preds['lgb1'] += te_cal / n_splits

        # 2. CatBoost 1
        model_cb1 = CatBoostClassifier(**cb1_params)
        model_cb1.fit(
            X_train, y_train,
            eval_set=(X_val, y_val),
            early_stopping_rounds=50,
            verbose=False
        )
        tr_p = model_cb1.predict_proba(X_train)[:, 1]
        va_p = model_cb1.predict_proba(X_val)[:, 1]
        te_p = model_cb1.predict_proba(X_test)[:, 1]
        va_cal, te_cal = calibrate_fold(tr_p, va_p, te_p, y_train)
        oof_preds['cb1'][val_idx] = va_cal
        test_preds['cb1'] += te_cal / n_splits

        # 3. XGBoost 1
        model_xgb1 = xgb.XGBClassifier(**xgb1_params, early_stopping_rounds=50)
        model_xgb1.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        tr_p = model_xgb1.predict_proba(X_train)[:, 1]
        va_p = model_xgb1.predict_proba(X_val)[:, 1]
        te_p = model_xgb1.predict_proba(X_test)[:, 1]
        va_cal, te_cal = calibrate_fold(tr_p, va_p, te_p, y_train)
        oof_preds['xgb1'][val_idx] = va_cal
        test_preds['xgb1'] += te_cal / n_splits

        # 4. ExtraTrees
        model_et = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('clf', ExtraTreesClassifier(
                n_estimators=300,
                max_depth=12,
                min_samples_split=5,
                min_samples_leaf=2,
                max_features=0.6,
                random_state=42,
                n_jobs=-1
            ))
        ])
        model_et.fit(X_train, y_train)
        tr_p = model_et.predict_proba(X_train)[:, 1]
        va_p = model_et.predict_proba(X_val)[:, 1]
        te_p = model_et.predict_proba(X_test)[:, 1]
        va_cal, te_cal = calibrate_fold(tr_p, va_p, te_p, y_train)
        oof_preds['et'][val_idx] = va_cal
        test_preds['et'] += te_cal / n_splits

        # 5. MLP Classifier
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
            random_state=42
        )
        model_mlp_pipe = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('mlp', base_mlp)
        ])
        model_mlp = CalibratedClassifierCV(estimator=model_mlp_pipe, method='isotonic', cv=3)
        model_mlp.fit(X_train, y_train)
        tr_p = model_mlp.predict_proba(X_train)[:, 1]
        va_p = model_mlp.predict_proba(X_val)[:, 1]
        te_p = model_mlp.predict_proba(X_test)[:, 1]
        va_cal, te_cal = calibrate_fold(tr_p, va_p, te_p, y_train)
        oof_preds['mlp'][val_idx] = va_cal
        test_preds['mlp'] += te_cal / n_splits

        # 6. LGBM 2 (Diversified)
        model_lgb2 = lgb.LGBMClassifier(**lgb2_params)
        model_lgb2.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
        )
        tr_p = model_lgb2.predict_proba(X_train)[:, 1]
        va_p = model_lgb2.predict_proba(X_val)[:, 1]
        te_p = model_lgb2.predict_proba(X_test)[:, 1]
        va_cal, te_cal = calibrate_fold(tr_p, va_p, te_p, y_train)
        oof_preds['lgb2'][val_idx] = va_cal
        test_preds['lgb2'] += te_cal / n_splits

        # 7. CatBoost 2 (Diversified)
        model_cb2 = CatBoostClassifier(**cb2_params)
        model_cb2.fit(
            X_train, y_train,
            eval_set=(X_val, y_val),
            early_stopping_rounds=50,
            verbose=False
        )
        tr_p = model_cb2.predict_proba(X_train)[:, 1]
        va_p = model_cb2.predict_proba(X_val)[:, 1]
        te_p = model_cb2.predict_proba(X_test)[:, 1]
        va_cal, te_cal = calibrate_fold(tr_p, va_p, te_p, y_train)
        oof_preds['cb2'][val_idx] = va_cal
        test_preds['cb2'] += te_cal / n_splits

        # 8. XGBoost 2 (Diversified)
        model_xgb2 = xgb.XGBClassifier(**xgb2_params, early_stopping_rounds=50)
        model_xgb2.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        tr_p = model_xgb2.predict_proba(X_train)[:, 1]
        va_p = model_xgb2.predict_proba(X_val)[:, 1]
        te_p = model_xgb2.predict_proba(X_test)[:, 1]
        va_cal, te_cal = calibrate_fold(tr_p, va_p, te_p, y_train)
        oof_preds['xgb2'][val_idx] = va_cal
        test_preds['xgb2'] += te_cal / n_splits

        # 9. TabularNN (PyTorch ResNet)
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_train)
        X_va_scaled = scaler.transform(X_val)
        X_te_scaled = scaler.transform(X_test)

        train_ds = TensorDataset(torch.FloatTensor(X_tr_scaled), torch.FloatTensor(y_train))
        train_ldr = DataLoader(train_ds, batch_size=128, shuffle=True)

        nn_model = TabularNN(in_features=X_full.shape[1], hidden_dim=256, dropout=0.3).to(device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(nn_model.parameters(), lr=1e-3, weight_decay=1e-4)

        for _ in range(35):
            nn_model.train()
            for bx, by_val in train_ldr:
                bx, by_val = bx.to(device), by_val.to(device)
                optimizer.zero_grad()
                pred_out = nn_model(bx)
                loss_val = criterion(pred_out, by_val)
                loss_val.backward()
                optimizer.step()

        nn_model.eval()
        with torch.no_grad():
            tr_t = torch.FloatTensor(X_tr_scaled).to(device)
            va_t = torch.FloatTensor(X_va_scaled).to(device)
            te_t = torch.FloatTensor(X_te_scaled).to(device)

            tr_p = torch.sigmoid(nn_model(tr_t)).cpu().numpy()
            va_p = torch.sigmoid(nn_model(va_t)).cpu().numpy()
            te_p = torch.sigmoid(nn_model(te_t)).cpu().numpy()

        va_cal, te_cal = calibrate_fold(tr_p, va_p, te_p, y_train)
        oof_preds['nn'][val_idx] = va_cal
        test_preds['nn'] += te_cal / n_splits

    # Constrained Regularized Logit Meta-Blending
    val_matrix = np.column_stack([oof_preds[m] for m in model_names])
    test_matrix = np.column_stack([test_preds[m] for m in model_names])

    val_matrix = np.clip(val_matrix, 1e-6, 1.0 - 1e-6)
    test_matrix = np.clip(test_matrix, 1e-6, 1.0 - 1e-6)

    val_logits = logit(val_matrix)
    test_logits = logit(test_matrix)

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
        return log_loss(y, probs)

    best_loss = float('inf')
    best_params = None

    seeds = [42, 123, 999, 2024, 7, 2025, 888]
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
            options={'maxiter': 1500, 'xatol': 1e-5, 'fatol': 1e-5}
        )
        if res.fun < best_loss:
            best_loss = res.fun
            best_params = res.x

    final_oof, _, _, _ = predict_from_params(best_params, val_logits)
    final_test, _, _, _ = predict_from_params(best_params, test_logits)

    final_validation_score = log_loss(y, final_oof)

    submission = pd.DataFrame({'Activity': final_test})
    submission.to_csv('submission.csv', index=False)

    print(f'Final Validation Performance: {final_validation_score}')


if __name__ == '__main__':
    main()