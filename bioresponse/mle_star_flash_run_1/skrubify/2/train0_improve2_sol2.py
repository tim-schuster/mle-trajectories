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


class GetXY(TransformerMixin, BaseEstimator):
    """Split the outer fold's training rows into model-fit and inner eval rows."""

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y=None):
        X_fit, X_val, y_fit, y_val = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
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
        return {
            "X": X,
            "X_val": None,
            "y": None,
            "y_val": None,
            "X_eval": X,
        }


class TabularNN(nn.Module):
    """Weight-normalized bottleneck MLP with input and hidden-layer dropout."""

    def __init__(
        self, in_features, hidden_dims=(512, 256, 128), input_dropout=0.15, dropout=0.25
    ):
        super().__init__()
        self.in_features = in_features
        self.hidden_dims = hidden_dims
        self.input_dropout_val = input_dropout
        self.dropout_val = dropout
        self.in_dropout = (
            nn.Dropout(input_dropout) if input_dropout > 0 else nn.Identity()
        )

        layers = []
        prev_dim = in_features
        for h_dim in hidden_dims:
            layers.extend(
                [
                    nn.BatchNorm1d(prev_dim),
                    nn.utils.parametrizations.weight_norm(nn.Linear(prev_dim, h_dim)),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                ]
            )
            prev_dim = h_dim

        layers.extend(
            [
                nn.BatchNorm1d(prev_dim),
                nn.utils.parametrizations.weight_norm(nn.Linear(prev_dim, 1)),
            ]
        )
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(self.in_dropout(x)).squeeze(-1)


class ModelEMA:
    """Average model parameters and copy the latest batch-normalization buffers."""

    def __init__(self, model, decay=0.99):
        self.model = TabularNN(
            in_features=model.in_features,
            hidden_dims=model.hidden_dims,
            input_dropout=model.input_dropout_val,
            dropout=model.dropout_val,
        ).to(next(model.parameters()).device)
        self.model.load_state_dict(model.state_dict())
        self.model.eval()
        self.decay = decay
        for param in self.model.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def update(self, model):
        for ema_p, p in zip(self.model.parameters(), model.parameters()):
            ema_p.lerp_(p, 1.0 - self.decay)
        for ema_b, b in zip(self.model.buffers(), model.buffers()):
            ema_b.copy_(b)


class TorchEMAClassifier(ClassifierMixin, BaseEstimator):
    """Run the original PyTorch training loop on already-scaled features."""

    def __init__(
        self,
        hidden_dims=(512, 256, 128),
        input_dropout=0.15,
        dropout=0.25,
        ema_decay=0.99,
        batch_size=128,
        epochs=35,
        learning_rate=1e-3,
        weight_decay=1e-4,
        random_state=42,
    ):
        self.hidden_dims = hidden_dims
        self.input_dropout = input_dropout
        self.dropout = dropout
        self.ema_decay = ema_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.random_state = random_state

    def fit(self, X, y):
        # Give each independently fitted fold the original base seed.
        seed_everything(self.random_state)
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classes_ = np.unique(y)

        dataset = TensorDataset(
            torch.tensor(np.asarray(X), dtype=torch.float32),
            torch.tensor(np.asarray(y), dtype=torch.float32),
        )
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        model = TabularNN(
            in_features=X.shape[1],
            hidden_dims=self.hidden_dims,
            input_dropout=self.input_dropout,
            dropout=self.dropout,
        ).to(self.device_)
        ema = ModelEMA(model, decay=self.ema_decay)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )

        for _ in range(self.epochs):
            model.train()
            for bx, by in loader:
                bx, by = bx.to(self.device_), by.to(self.device_)
                optimizer.zero_grad()
                loss = criterion(model(bx), by)
                loss.backward()
                optimizer.step()
                ema.update(model)

        self.model_ = ema.model.eval()
        return self

    @torch.no_grad()
    def predict_proba(self, X):
        tensor = torch.tensor(np.asarray(X), dtype=torch.float32, device=self.device_)
        positive = torch.sigmoid(self.model_(tensor)).cpu().numpy()
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class SimplexBlend(ClassifierMixin, BaseEstimator):
    """Fit the original SLSQP probability weights on inner eval rows."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        val_matrix = np.asarray(X, dtype=np.float64)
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
            constraints={"type": "eq", "fun": lambda w: 1.0 - np.sum(w)},
        )
        self.weights_ = result.x / np.sum(result.x)
        return self

    def predict_proba(self, X):
        positive = np.clip(
            np.dot(np.asarray(X, dtype=np.float64), self.weights_), EPS, 1.0 - EPS
        )
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the training CSV read; omit test predictions and submission.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and keep all other columns in CSV order.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Models and blend — the original early-stopped on the outer validation
    #    rows and optimized the blend on the same OOF predictions it scored.
    #    Use a shared inner 80/20 split for both instead, leaving the outer
    #    validation rows untouched until scoring.
    X_y = X.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)
    X_fit = X_y["X"].to_numpy()
    y_fit = X_y.get("y", y)
    X_eval = X_y["X_eval"]
    X_eval_array = X_eval.to_numpy()
    # During fit X_eval is X_val; during prediction it is the outer scored matrix.
    y_val = X_y["y_val"]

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
            "eval_set": (X_eval_array, y_val),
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
            "eval_set": [(X_eval_array, y_val)],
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
        fit_kwargs={"eval_set": [(X_eval_array, y_val)], "verbose": False},
    )

    # Only the neural-network branch uses StandardScaler.
    X_fit_scaled = X_fit.skb.apply(StandardScaler())
    X_eval_scaled = X_fit_scaled.skb.applied_estimator.transform(X_eval_array)
    nn_node = X_fit_scaled.skb.apply(TorchEMAClassifier(), y=y_fit)

    probs = X_eval[[]].assign(
        cb=cb_node.skb.applied_estimator.predict_proba(X_eval_array)[:, 1],
        lgb=lgb_node.skb.applied_estimator.predict_proba(X_eval_array)[:, 1],
        xgb=xgb_node.skb.applied_estimator.predict_proba(X_eval_array)[:, 1],
        nn=nn_node.skb.applied_estimator.predict_proba(X_eval_scaled)[:, 1],
    )
    pred = probs.skb.apply(SimplexBlend(), y=y_val)

    # 4. Score — report positive log loss, averaged across the five outer folds.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="neg_log_loss"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {-variant_score}")
        print(
            f"Final Validation Performance: "
            f"{-search.results_['mean_test_score'].iloc[0]}"
        )
