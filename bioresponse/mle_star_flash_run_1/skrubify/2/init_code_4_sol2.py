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
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


EPS = 1e-15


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
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class TorchTabularClassifier(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        hidden_dim=256,
        dropout=0.3,
        batch_size=128,
        epochs=30,
        learning_rate=1e-3,
        weight_decay=1e-4,
        random_state=42,
    ):
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.batch_size = batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.random_state = random_state

    def fit(self, X, y):
        seed_everything(self.random_state)
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classes_ = np.unique(y)
        dataset = TensorDataset(
            torch.FloatTensor(np.asarray(X)),
            torch.FloatTensor(np.asarray(y)),
        )
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self.model_ = TabularNN(
            in_features=X.shape[1],
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
        ).to(self.device_)
        criterion = nn.BCELoss()
        optimizer = torch.optim.AdamW(
            self.model_.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        for _ in range(self.epochs):
            self.model_.train()
            for bx, by in loader:
                bx, by = bx.to(self.device_), by.to(self.device_)
                optimizer.zero_grad()
                loss = criterion(self.model_(bx), by)
                loss.backward()
                optimizer.step()

        self.model_.eval()
        return self

    def predict_proba(self, X):
        tensor = torch.FloatTensor(np.asarray(X)).to(self.device_)
        with torch.no_grad():
            positive = self.model_(tensor).cpu().numpy()
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class GetXY(TransformerMixin, BaseEstimator):
    """Hold out rows from the outer training split to learn blend weights."""

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y=None):
        X_fit, X_val, y_fit, y_val = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )
        return {"X": X_fit, "y": y_fit, "y_val": y_val, "X_eval": X_val}

    def transform(self, X):
        return {"X": X, "y": None, "y_val": None, "X_eval": X}


class SimplexBlend(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        val_matrix = np.asarray(X)
        n_models = val_matrix.shape[1]

        def objective(weights):
            weights = weights / np.sum(weights)
            blend = np.clip(np.dot(val_matrix, weights), EPS, 1.0 - EPS)
            return log_loss(y, blend)

        result = minimize(
            objective,
            np.ones(n_models) / n_models,
            method="SLSQP",
            bounds=[(0, 1)] * n_models,
            constraints={"type": "eq", "fun": lambda w: 1 - np.sum(w)},
        )
        self.weights_ = result.x / np.sum(result.x)
        return self

    def predict_proba(self, X):
        positive = np.clip(
            np.dot(np.asarray(X), self.weights_), EPS, 1.0 - EPS
        )
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


with skrub.config_context(eager_data_ops=False):
    # 1. Load data lazily. Omit the test read and submission output.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original stratified holdout.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Fit the four base models and the blend. The original optimized weights
    #    on the same rows it scored; learn them on an inner holdout instead.
    X_y = X.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)
    y_fit = X_y.get("y", y)
    y_val = X_y["y_val"]
    X_eval = X_y["X_eval"]

    # Preserve the original ndarray inputs, and scale only the neural-net branch.
    X_fit_array = X_y["X"].to_numpy()
    X_eval_array = X_eval.to_numpy()

    lgb_node = X_fit_array.skb.apply(
        lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.05, random_state=42, verbose=-1
        ),
        y=y_fit,
    )
    xgb_node = X_fit_array.skb.apply(
        xgb.XGBClassifier(
            n_estimators=300, learning_rate=0.05, random_state=42, eval_metric="logloss"
        ),
        y=y_fit,
    )
    cb_node = X_fit_array.skb.apply(
        CatBoostClassifier(
            iterations=300, learning_rate=0.05, random_seed=42, verbose=0
        ),
        y=y_fit,
    )

    X_fit_scaled = X_fit_array.skb.apply(StandardScaler(), no_wrap=True)
    X_eval_scaled = X_fit_scaled.skb.applied_estimator.transform(X_eval_array)
    nn_node = X_fit_scaled.skb.apply(
        TorchTabularClassifier(
            hidden_dim=256,
            dropout=0.3,
            batch_size=128,
            epochs=30,
            learning_rate=1e-3,
            weight_decay=1e-4,
            random_state=42,
        ),
        y=y_fit,
    )

    p_lgb = lgb_node.skb.applied_estimator.predict_proba(X_eval_array)[:, 1]
    p_xgb = xgb_node.skb.applied_estimator.predict_proba(X_eval_array)[:, 1]
    p_cb = cb_node.skb.applied_estimator.predict_proba(X_eval_array)[:, 1]
    p_nn = nn_node.skb.applied_estimator.predict_proba(X_eval_scaled)[:, 1]
    probs = X_eval[[]].assign(lgb=p_lgb, xgb=p_xgb, cb=p_cb, nn=p_nn)
    pred = probs.skb.apply(SimplexBlend(), y=y_val)

    # 4. Score the untouched outer holdout and report positive log loss.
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
