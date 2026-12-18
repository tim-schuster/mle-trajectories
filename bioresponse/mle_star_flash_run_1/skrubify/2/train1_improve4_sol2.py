import copy
import random

import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import torch
import torch.nn as nn
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


EPS = 1e-15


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
        out = self.norm1(x)
        out = self.linear1(out)
        out = self.act(out)
        out = self.dropout1(out)
        out = self.norm2(out)
        out = self.linear2(out)
        out = self.dropout2(out)
        return self.act(x + out)


class TabularNN(nn.Module):
    def __init__(self, in_features, hidden_dim=256, num_blocks=2, dropout=0.2):
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.BatchNorm1d(in_features),
            nn.Linear(in_features, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList(
            [TabularResBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)]
        )
        self.head = nn.Sequential(
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        x = self.input_layer(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x).squeeze(-1)


class TorchTabularClassifier(ClassifierMixin, BaseEstimator):
    """Fit the original PyTorch loop; scaling is a separate DataOps node."""

    def __init__(self, random_state=42):
        self.random_state = random_state

    def fit(self, X, y):
        # Use the original base seed for each independent fit rather than
        # carrying a global random stream across outer folds.
        seed_everything(self.random_state)
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classes_ = np.unique(y)
        dataset = TensorDataset(
            torch.from_numpy(np.array(X, dtype=np.float32, copy=True)),
            torch.from_numpy(np.array(y, dtype=np.float32, copy=True).reshape(-1)),
        )
        train_loader = DataLoader(
            dataset, batch_size=128, shuffle=True, drop_last=False
        )

        model = TabularNN(
            in_features=X.shape[1], hidden_dim=256, num_blocks=2, dropout=0.3
        ).to(self.device_)
        self.ema_model_ = copy.deepcopy(model).eval()
        for param in self.ema_model_.parameters():
            param.requires_grad_(False)

        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        epochs = 35
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=3e-3,
            steps_per_epoch=len(train_loader),
            epochs=epochs,
            pct_start=0.1,
            anneal_strategy="cos",
        )

        mixup_alpha = 0.2
        ema_decay = 0.995
        for _ in range(epochs):
            model.train()
            for bx, by in train_loader:
                bx, by = bx.to(self.device_), by.to(self.device_)
                if mixup_alpha > 0 and bx.size(0) > 1:
                    lam = np.random.beta(mixup_alpha, mixup_alpha)
                    perm = torch.randperm(bx.size(0))
                    bx_mixed = lam * bx + (1.0 - lam) * bx[perm]
                    by_mixed = lam * by + (1.0 - lam) * by[perm]
                else:
                    bx_mixed, by_mixed = bx, by

                optimizer.zero_grad()
                loss = criterion(model(bx_mixed), by_mixed)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()

                # The original averages parameters only, not BatchNorm buffers.
                with torch.no_grad():
                    for p_ema, p in zip(self.ema_model_.parameters(), model.parameters()):
                        p_ema.copy_(p_ema * ema_decay + p.data * (1.0 - ema_decay))

        return self

    def predict_proba(self, X):
        tensor = torch.from_numpy(
            np.array(X, dtype=np.float32, copy=True)
        ).to(self.device_)
        self.ema_model_.eval()
        with torch.no_grad():
            positive = torch.sigmoid(self.ema_model_(tensor)).cpu().numpy()
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class GetXY(TransformerMixin, BaseEstimator):
    """Reserve validation rows from each outer fold's training data."""

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y=None):
        X_fit, X_val, y_fit, y_val = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )
        return {
            "X": X_fit, "X_val": X_val, "y": y_fit, "y_val": y_val, "X_eval": X_val,
        }

    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None, "X_eval": X}


class SimplexBlend(ClassifierMixin, BaseEstimator):
    """Fit nonnegative weights that sum to one using the original SLSQP objective."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        matrix = np.asarray(X, dtype=np.float64)
        n_models = matrix.shape[1]

        def objective(weights):
            weights = weights / np.sum(weights)
            blended = np.clip(np.dot(matrix, weights), EPS, 1.0 - EPS)
            return log_loss(y, blended)

        result = minimize(
            objective,
            np.ones(n_models) / n_models,
            method="SLSQP",
            bounds=[(0, 1)] * n_models,
            constraints={"type": "eq", "fun": lambda w: 1.0 - np.sum(w)},
        )
        self.weights_ = result.x / np.sum(result.x)
        return self

    def predict_proba(self, X):
        matrix = np.asarray(X, dtype=np.float64)
        positive = np.clip(np.dot(matrix, self.weights_), EPS, 1.0 - EPS)
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


with skrub.config_context(eager_data_ops=False):
    # 1. Load data lazily. Test prediction and submission writing are omitted.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and keep every other column in its original order.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Fit the base models and blend. The original early-stopped on the outer
    #    validation rows, then optimized and scored the blend on the same pooled
    #    OOF predictions. Use a shared stratified 80/20 split inside each outer
    #    training fold for early stopping and weight fitting instead.
    X_y = X.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)
    X_fit = X_y["X"]
    y_fit = X_y.get("y", y)
    X_val = X_y["X_val"]
    y_val = X_y["y_val"]
    X_eval = X_y["X_eval"]

    cb_node = X_fit.skb.apply(
        CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="Logloss",
            iterations=2500,
            learning_rate=0.03,
            depth=6,
            rsm=0.4,
            l2_leaf_reg=5.0,
            random_seed=42,
            verbose=False,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": (X_val, y_val),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )

    lgb_node = X_fit.skb.apply(
        lgb.LGBMClassifier(
            objective="binary",
            metric="binary_logloss",
            boosting_type="gbdt",
            learning_rate=0.03,
            num_leaves=31,
            feature_fraction=0.3,
            bagging_fraction=0.8,
            bagging_freq=1,
            lambda_l1=1.0,
            lambda_l2=5.0,
            random_state=42,
            verbose=-1,
            n_estimators=2000,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": [(X_val, y_val)],
            "callbacks": [lgb.early_stopping(stopping_rounds=50, verbose=False)],
        },
    )

    xgb_node = X_fit.skb.apply(
        xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            learning_rate=0.03,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.4,
            n_estimators=2000,
            random_state=42,
            tree_method="hist",
            early_stopping_rounds=50,
        ),
        y=y_fit,
        fit_kwargs={"eval_set": [(X_val, y_val)], "verbose": False},
    )

    # Only the neural-network branch uses scaling. Reuse that branch's fitted
    # scaler on both the inner validation rows and the outer scoring rows.
    X_fit_scaled = X_fit.skb.apply(StandardScaler())
    X_eval_scaled = X_fit_scaled.skb.applied_estimator.transform(X_eval)
    nn_node = X_fit_scaled.skb.apply(TorchTabularClassifier(random_state=42), y=y_fit)

    p_cb = cb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1]
    p_lgb = lgb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1]
    p_xgb = xgb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1]
    p_nn = nn_node.skb.applied_estimator.predict_proba(X_eval_scaled)[:, 1]
    probs = X_eval[[]].assign(cb=p_cb, lgb=p_lgb, xgb=p_xgb, nn=p_nn)
    pred = probs.skb.apply(SimplexBlend(), y=y_val)

    # 4. Score with the declared five folds. Report positive log loss, now
    #    averaged across held-out folds rather than computed on the pooled OOF fit.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="neg_log_loss"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {-variant_score}")
        print(f"Final Validation Performance: {-search.results_['mean_test_score'].iloc[0]}")
