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
    raw_feature_cols = [col for col in train_df.columns if col != target_col]

    X_raw = train_df[raw_feature_cols].copy()
    y = train_df[target_col].to_numpy(dtype=np.float64)
    X_test_raw = test_df[raw_feature_cols].copy()

    # 1. Multi-Perspective Feature Enhancement
    stats_train = extract_row_stats(X_raw, raw_feature_cols)
    stats_test = extract_row_stats(X_test_raw, raw_feature_cols)

    n_components = min(15, len(raw_feature_cols))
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

    X_enhanced = pd.concat([X_raw, stats_train, svd_train], axis=1)
    X_test_enhanced = pd.concat([X_test_raw, stats_test, svd_test], axis=1)

    X_feat = X_enhanced.values
    test_X_feat = X_test_enhanced.values

    # CV Scheme
    n_splits = 5
    seeds = [42, 2024]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    # Model identifiers: 4 Tree models + 2 Neural models
    model_names_tree = ['lgb', 'cb', 'xgb', 'et']
    model_names_nn = ['tabnn', 'mlp']
    all_models = model_names_tree + model_names_nn

    oof_preds = {m: np.zeros(len(train_df)) for m in all_models}
    test_preds = {m: np.zeros(len(test_df)) for m in all_models}

    # Hyperparameters
    lgb_base_params = {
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
        'n_jobs': -1
    }

    cb_base_params = {
        'iterations': 1500,
        'learning_rate': 0.03,
        'depth': 6,
        'loss_function': 'Logloss',
        'eval_metric': 'Logloss',
        'rsm': 0.6,
        'l2_leaf_reg': 3.0,
        'verbose': False
    }

    xgb_base_params = {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'n_estimators': 1500,
        'learning_rate': 0.03,
        'max_depth': 6,
        'grow_policy': 'lossguide',
        'subsample': 0.8,
        'colsample_bytree': 0.6,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'tree_method': 'hist',
        'early_stopping_rounds': 50
    }

    for fold, (trn_idx, val_idx) in enumerate(skf.split(X_feat, y)):
        X_train, y_train = X_feat[trn_idx], y[trn_idx]
        X_val, y_val = X_feat[val_idx], y[val_idx]

        fold_oof = {m: np.zeros(len(val_idx)) for m in all_models}
        fold_test = {m: np.zeros(len(test_df)) for m in all_models}

        # Scaler for NN representations
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        X_test_scaled = scaler.transform(test_X_feat)

        for seed in seeds:
            seed_everything(seed)

            # 1. LightGBM
            lgb_params = {**lgb_base_params, 'random_state': seed}
            model_lgb = lgb.LGBMClassifier(**lgb_params, n_estimators=1500)
            model_lgb.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
            )
            fold_oof['lgb'] += model_lgb.predict_proba(X_val)[:, 1] / len(seeds)
            fold_test['lgb'] += model_lgb.predict_proba(test_X_feat)[:, 1] / len(seeds)

            # 2. CatBoost
            cb_params = {**cb_base_params, 'random_seed': seed}
            model_cb = CatBoostClassifier(**cb_params)
            model_cb.fit(
                X_train, y_train,
                eval_set=(X_val, y_val),
                early_stopping_rounds=50,
                verbose=False
            )
            fold_oof['cb'] += model_cb.predict_proba(X_val)[:, 1] / len(seeds)
            fold_test['cb'] += model_cb.predict_proba(test_X_feat)[:, 1] / len(seeds)

            # 3. XGBoost
            xgb_params = {**xgb_base_params, 'random_state': seed}
            model_xgb = xgb.XGBClassifier(**xgb_params)
            model_xgb.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
            fold_oof['xgb'] += model_xgb.predict_proba(X_val)[:, 1] / len(seeds)
            fold_test['xgb'] += model_xgb.predict_proba(test_X_feat)[:, 1] / len(seeds)

            # 4. ExtraTrees
            model_et = Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('clf', ExtraTreesClassifier(
                    n_estimators=300,
                    max_depth=12,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    max_features=0.6,
                    random_state=seed,
                    n_jobs=-1
                ))
            ])
            model_et.fit(X_train, y_train)
            fold_oof['et'] += model_et.predict_proba(X_val)[:, 1] / len(seeds)
            fold_test['et'] += model_et.predict_proba(test_X_feat)[:, 1] / len(seeds)

            # 5. PyTorch TabularNN
            train_dataset = TensorDataset(
                torch.FloatTensor(X_train_scaled),
                torch.FloatTensor(y_train)
            )
            val_tensor = torch.FloatTensor(X_val_scaled).to(device)
            test_tensor = torch.FloatTensor(X_test_scaled).to(device)
            train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)

            nn_model = TabularNN(in_features=X_feat.shape[1], hidden_dim=256, dropout=0.3).to(device)
            criterion = nn.BCEWithLogitsLoss()
            optimizer = torch.optim.AdamW(nn_model.parameters(), lr=1e-3, weight_decay=1e-4)

            best_val_loss = float('inf')
            best_nn_val_preds = None
            best_nn_test_preds = None

            for epoch in range(30):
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
                    val_logits = nn_model(val_tensor)
                    cur_val_loss = criterion(val_logits, torch.FloatTensor(y_val).to(device)).item()
                    if cur_val_loss < best_val_loss:
                        best_val_loss = cur_val_loss
                        best_nn_val_preds = torch.sigmoid(val_logits).cpu().numpy()
                        best_nn_test_preds = torch.sigmoid(nn_model(test_tensor)).cpu().numpy()

            fold_oof['tabnn'] += best_nn_val_preds / len(seeds)
            fold_test['tabnn'] += best_nn_test_preds / len(seeds)

            # 6. MLPClassifier with Calibration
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
                random_state=seed
            )
            model_mlp_pipe = Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler()),
                ('mlp', base_mlp)
            ])
            model_mlp = CalibratedClassifierCV(estimator=model_mlp_pipe, method='isotonic', cv=3)
            model_mlp.fit(X_train, y_train)
            fold_oof['mlp'] += model_mlp.predict_proba(X_val)[:, 1] / len(seeds)
            fold_test['mlp'] += model_mlp.predict_proba(test_X_feat)[:, 1] / len(seeds)

        for m in all_models:
            oof_preds[m][val_idx] = fold_oof[m]
            test_preds[m] += fold_test[m] / n_splits

    # 3. Probability Calibration and Logit Transformation
    calibrated_oof = {}
    calibrated_test = {}
    eps_prob = 1e-6

    for m in all_models:
        iso = IsotonicRegression(out_of_bounds='clip', y_min=eps_prob, y_max=1.0 - eps_prob)
        calibrated_oof[m] = np.clip(iso.fit_transform(oof_preds[m], y), eps_prob, 1.0 - eps_prob)
        calibrated_test[m] = np.clip(iso.transform(test_preds[m]), eps_prob, 1.0 - eps_prob)

    # Matrix representation of logits
    tree_logits_oof = np.column_stack([logit(calibrated_oof[m]) for m in model_names_tree])
    tree_logits_test = np.column_stack([logit(calibrated_test[m]) for m in model_names_tree])

    nn_logits_oof = np.column_stack([logit(calibrated_oof[m]) for m in model_names_nn])
    nn_logits_test = np.column_stack([logit(calibrated_test[m]) for m in model_names_nn])

    # 4. Hierarchical Family-Aware Meta-Stacking in Log-Odds Space
    # Step 4a: Intra-family weights optimization for Tree ensemble
    def opt_intra_family(logits_oof):
        n_m = logits_oof.shape[1]
        def obj(w):
            weights = np.exp(w - np.max(w))
            weights /= np.sum(weights)
            blended_logit = np.dot(logits_oof, weights)
            p = np.clip(expit(blended_logit), 1e-15, 1.0 - 1e-15)
            return log_loss(y, p)

        best_w, best_l = None, float('inf')
        for seed in [42, 123, 2024]:
            np.random.seed(seed)
            init_w = np.random.normal(0, 0.1, size=n_m)
            res = minimize(obj, init_w, method='Nelder-Mead', options={'maxiter': 500})
            if res.fun < best_l:
                best_l = res.fun
                best_w = res.x
        norm_w = np.exp(best_w - np.max(best_w))
        return norm_w / np.sum(norm_w)

    w_tree = opt_intra_family(tree_logits_oof)
    w_nn = opt_intra_family(nn_logits_oof)

    meta_tree_oof = np.dot(tree_logits_oof, w_tree)
    meta_tree_test = np.dot(tree_logits_test, w_tree)

    meta_nn_oof = np.dot(nn_logits_oof, w_nn)
    meta_nn_test = np.dot(nn_logits_test, w_nn)

    # Step 4b: Inter-family logit blending, temperature scaling & margin clipping optimization
    def meta_predict(params, tree_log, nn_log):
        alpha_raw, log_tau, log_eps = params
        alpha = expit(alpha_raw)
        tau = np.exp(log_tau)
        eps = np.clip(expit(log_eps) * 0.01, 1e-15, 0.05)

        blended_logit = (alpha * tree_log + (1.0 - alpha) * nn_log) / tau
        p = np.clip(expit(blended_logit), eps, 1.0 - eps)
        return p

    def meta_objective(params):
        preds = meta_predict(params, meta_tree_oof, meta_nn_oof)
        return log_loss(y, preds)

    best_meta_loss = float('inf')
    best_meta_params = None

    for seed in [42, 100, 2024, 7, 999]:
        np.random.seed(seed)
        init_params = [np.random.normal(1.0, 0.5), np.random.normal(0.0, 0.1), -5.0 + np.random.normal(0.0, 0.5)]
        res = minimize(
            meta_objective,
            init_params,
            method='Nelder-Mead',
            options={'maxiter': 1000, 'xatol': 1e-6, 'fatol': 1e-6}
        )
        if res.fun < best_meta_loss:
            best_meta_loss = res.fun
            best_meta_params = res.x

    # 5. Final Inference and Submission
    final_oof = meta_predict(best_meta_params, meta_tree_oof, meta_nn_oof)
    final_test = meta_predict(best_meta_params, meta_tree_test, meta_nn_test)

    final_validation_score = log_loss(y, final_oof)

    submission = pd.DataFrame({'Activity': final_test})
    submission.to_csv('submission.csv', index=False)

    print(f'Final Validation Performance: {final_validation_score}')


if __name__ == '__main__':
    main()