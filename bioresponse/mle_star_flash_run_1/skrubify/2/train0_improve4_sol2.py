import random
from copy import deepcopy

import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import torch
import torch.nn as nn
import torch.nn.functional as F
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


class GatedDenseBlock(nn.Module):
    def __init__(self, in_features, out_features, dropout=0.2):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features * 2)
        self.norm = nn.BatchNorm1d(out_features)
        self.drop = nn.Dropout(dropout)
        self.shortcut = (
            nn.Linear(in_features, out_features)
            if in_features != out_features
            else nn.Identity()
        )

    def forward(self, x):
        res = self.shortcut(x)
        h1, h2 = self.fc(x).chunk(2, dim=-1)
        h = F.silu(h1) * torch.sigmoid(h2)
        h = self.norm(h)
        h = self.drop(h)
        return h + res


class TabularMLP(nn.Module):
    def __init__(self, in_features, hidden_dims=(512, 256, 128), dropout=0.25):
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
            nn.Sigmoid(),
        )

    def forward(self, x):
        feat = self.backbone(self.input_norm(x))
        return self.head(feat).squeeze(-1)


class GatedMLPClassifier(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        hidden_dims=(512, 256, 128),
        dropout=0.3,
        batch_size=128,
        epochs=30,
        learning_rate=1e-3,
        weight_decay=1e-4,
        random_state=42,
    ):
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.batch_size = batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.random_state = random_state

    def fit(self, X, y, *, X_val, y_val):
        # Each fit is independent in CV, so initialize it with the base seed
        # instead of relying on the RNG state left by the preceding fold.
        seed_everything(self.random_state)
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classes_ = np.unique(y)
        train_dataset = TensorDataset(
            torch.tensor(np.asarray(X), dtype=torch.float32),
            torch.tensor(np.asarray(y), dtype=torch.float32),
        )
        val_tensor = torch.tensor(
            np.asarray(X_val), dtype=torch.float32, device=self.device_
        )
        train_loader = DataLoader(
            train_dataset, batch_size=self.batch_size, shuffle=True
        )

        self.model_ = TabularMLP(
            in_features=X.shape[1],
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
        ).to(self.device_)
        criterion = nn.BCELoss()
        optimizer = torch.optim.AdamW(
            self.model_.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.epochs
        )

        best_val_loss = float("inf")
        for _ in range(self.epochs):
            self.model_.train()
            for bx, by in train_loader:
                bx, by = bx.to(self.device_), by.to(self.device_)
                optimizer.zero_grad()
                loss = criterion(self.model_(bx), by)
                loss.backward()
                optimizer.step()
            scheduler.step()

            self.model_.eval()
            with torch.no_grad():
                val_p = self.model_(val_tensor).cpu().numpy()
            val_loss = log_loss(y_val, np.clip(val_p, EPS, 1.0 - EPS))
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = deepcopy(self.model_.state_dict())

        # Restore the epoch whose predictions the original kept.
        self.model_.load_state_dict(best_state)
        return self

    def predict_proba(self, X):
        values = torch.tensor(
            np.asarray(X), dtype=torch.float32, device=self.device_
        )
        self.model_.eval()
        with torch.no_grad():
            positive = self.model_(values).cpu().numpy()
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class GetXY(TransformerMixin, BaseEstimator):
    """Create a shared inner validation set from the outer training rows."""

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y=None):
        X_fit, X_val, y_fit, y_val = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state,
            stratify=y,
        )
        return {
            "X": X_fit,
            "X_val": X_val,
            "y": y_fit,
            "y_val": y_val,
            "X_eval": X_val,
        }

    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None, "X_eval": X}


class SimplexBlend(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        val_matrix = np.asarray(X, dtype=np.float64)
        n_models = val_matrix.shape[1]
        init_weights = np.ones(n_models) / n_models

        def objective(weights):
            weights = np.maximum(weights, 0)
            total = np.sum(weights)
            weights = weights / total if total > 0 else init_weights
            blend = np.clip(np.dot(val_matrix, weights), EPS, 1.0 - EPS)
            return log_loss(y, blend)

        result = minimize(
            objective,
            init_weights,
            method="SLSQP",
            bounds=[(0, 1)] * n_models,
            constraints={"type": "eq", "fun": lambda w: 1.0 - np.sum(w)},
        )
        best_weights = np.maximum(result.x, 0)
        self.weights_ = best_weights / np.sum(best_weights)
        return self

    def predict_proba(self, X):
        matrix = np.asarray(X, dtype=np.float64)
        positive = np.clip(np.dot(matrix, self.weights_), EPS, 1.0 - EPS)
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the training CSV read. Omit test and submission code.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark raw Activity and preserve the original outer folds.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Fit the four branches and blend. The original used scored rows to stop
    #    the boosters, select the MLP epoch, and fit the blend weights. Use one
    #    shared inner 80/20 split for those steps, leaving outer validation unseen.
    features = X.astype(np.float32)
    X_y = features.skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
    )
    X_fit = X_y["X"]
    y_fit = X_y.get("y", y)
    X_val, y_val = X_y["X_val"], X_y["y_val"]
    X_eval = X_y["X_eval"]

    # Keep the original float32 array inputs for the boosters.
    booster_fit = X_fit.to_numpy()
    booster_val = X_val.to_numpy()
    booster_eval = X_eval.to_numpy()

    cb_node = booster_fit.skb.apply(
        CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="Logloss",
            iterations=1200,
            learning_rate=0.03,
            depth=6,
            rsm=0.4,
            l2_leaf_reg=5.0,
            random_seed=42,
            verbose=False,
            thread_count=-1,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": (booster_val, y_val),
            "early_stopping_rounds": 40,
            "verbose": False,
        },
    )
    lgb_node = booster_fit.skb.apply(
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
            n_estimators=1200,
            n_jobs=-1,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": [(booster_val, y_val)],
            "callbacks": [lgb.early_stopping(stopping_rounds=40, verbose=False)],
        },
    )
    xgb_node = booster_fit.skb.apply(
        xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            learning_rate=0.03,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.4,
            n_estimators=1200,
            random_state=42,
            tree_method="hist",
            n_jobs=-1,
            early_stopping_rounds=40,
        ),
        y=y_fit,
        fit_kwargs={"eval_set": [(booster_val, y_val)], "verbose": False},
    )

    # Only the MLP uses scaling. During fit, X_eval is the inner validation set;
    # at prediction time it holds the outer validation rows.
    scaled_fit = X_fit.skb.apply(StandardScaler())
    scaled_eval = scaled_fit.skb.applied_estimator.transform(X_eval)
    mlp_node = scaled_fit.skb.apply(
        GatedMLPClassifier(),
        y=y_fit,
        fit_kwargs={"X_val": scaled_eval, "y_val": y_val},
    )

    p_cb = cb_node.skb.applied_estimator.predict_proba(booster_eval)[:, 1]
    p_lgb = lgb_node.skb.applied_estimator.predict_proba(booster_eval)[:, 1]
    p_xgb = xgb_node.skb.applied_estimator.predict_proba(booster_eval)[:, 1]
    p_mlp = mlp_node.skb.applied_estimator.predict_proba(scaled_eval)[:, 1]
    probs = X_eval[[]].assign(cb=p_cb, lgb=p_lgb, xgb=p_xgb, mlp=p_mlp)
    pred = probs.skb.apply(SimplexBlend(), y=y_val)

    # 4. Score — report positive log loss averaged over the five outer folds.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="neg_log_loss"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {-variant_score}")
        print(
            f"Final Validation Performance: "
            f"{-search.results_['mean_test_score'].iloc[0]:.5f}"
        )
