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


def seed_everything(seed):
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


class TabularNNClassifier(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        hidden_dim=256,
        dropout=0.3,
        batch_size=128,
        epochs=35,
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
        # Reset to the original base seed so a fit does not depend on which
        # variant ran before it.
        seed_everything(self.random_state)
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classes_ = np.unique(y)

        dataset = TensorDataset(
            torch.FloatTensor(X),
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
        with torch.no_grad():
            positive = self.model_(torch.FloatTensor(X).to(self.device_))
            # The original stored the float32 network output in a float64 OOF array.
            positive = positive.cpu().numpy().astype(np.float64)
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class GetXY(TransformerMixin, BaseEstimator):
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
        return {"X": X, "X_val": None, "y": None, "y_val": None, "X_eval": X}


class ProbabilityBlend(ClassifierMixin, BaseEstimator):
    def __init__(self, optimize=False):
        self.optimize = optimize

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        if self.optimize:
            matrix = np.asarray(X, dtype=np.float64)
            n_models = matrix.shape[1]

            def objective(weights):
                weights = weights / np.sum(weights)
                positive = np.clip(np.dot(matrix, weights), EPS, 1.0 - EPS)
                return log_loss(y, positive)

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
        if self.optimize:
            positive = np.dot(matrix, self.weights_)
        else:
            positive = np.mean(matrix, axis=1)
        positive = np.clip(positive, EPS, 1.0 - EPS)
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def blend_node(X_eval, y_val, *, optimize=False, **columns):
    probs = X_eval[[]].assign(**columns)
    return probs.skb.apply(ProbabilityBlend(optimize=optimize), y=y_val)


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the training CSV read.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark raw Activity and the original five stratified folds.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Models and ablations — the original early-stopped on scored rows and
    #    also optimized blend weights on the OOF predictions it scored.
    #    Use a shared inner hold-out from each outer training fold for both
    #    purposes. All four models use the same inner fitting rows; the scaler
    #    is fitted only for the neural-network branch.
    X_y = X.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)
    X_fit = X_y["X"].to_numpy()
    y_fit = X_y.get("y", y)
    X_val = X_y["X_val"].to_numpy()
    y_val = X_y["y_val"]
    X_eval = X_y["X_eval"]
    X_eval_array = X_eval.to_numpy()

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

    X_fit_scaled = X_fit.skb.apply(StandardScaler())
    X_eval_scaled = X_fit_scaled.skb.applied_estimator.transform(X_eval_array)
    nn_node = X_fit_scaled.skb.apply(
        TabularNNClassifier(
            hidden_dim=256,
            dropout=0.3,
            batch_size=128,
            epochs=35,
            learning_rate=1e-3,
            weight_decay=1e-4,
            random_state=42,
        ),
        y=y_fit,
    )

    p_cb = cb_node.skb.applied_estimator.predict_proba(X_eval_array)[:, 1]
    p_lgb = lgb_node.skb.applied_estimator.predict_proba(X_eval_array)[:, 1]
    p_xgb = xgb_node.skb.applied_estimator.predict_proba(X_eval_array)[:, 1]
    p_nn = nn_node.skb.applied_estimator.predict_proba(X_eval_scaled)[:, 1]

    # A one-column blend applies only the original standalone probability clip.
    variants = {
        "Individual Model - CatBoost": blend_node(X_eval, y_val, CatBoost=p_cb),
        "Individual Model - LightGBM": blend_node(X_eval, y_val, LightGBM=p_lgb),
        "Individual Model - XGBoost": blend_node(X_eval, y_val, XGBoost=p_xgb),
        "Individual Model - TabularNN": blend_node(X_eval, y_val, TabularNN=p_nn),
        "Baseline (Full 4-Model SLSQP Ensemble)": blend_node(
            X_eval, y_val, optimize=True,
            CatBoost=p_cb, LightGBM=p_lgb, XGBoost=p_xgb, TabularNN=p_nn,
        ),
        "Simple Equal Averaging": blend_node(
            X_eval, y_val,
            CatBoost=p_cb, LightGBM=p_lgb, XGBoost=p_xgb, TabularNN=p_nn,
        ),
        "Exclude CatBoost": blend_node(
            X_eval, y_val, optimize=True,
            LightGBM=p_lgb, XGBoost=p_xgb, TabularNN=p_nn,
        ),
        "Exclude LightGBM": blend_node(
            X_eval, y_val, optimize=True,
            CatBoost=p_cb, XGBoost=p_xgb, TabularNN=p_nn,
        ),
        "Exclude XGBoost": blend_node(
            X_eval, y_val, optimize=True,
            CatBoost=p_cb, LightGBM=p_lgb, TabularNN=p_nn,
        ),
        "Exclude TabularNN": blend_node(
            X_eval, y_val, optimize=True,
            CatBoost=p_cb, LightGBM=p_lgb, XGBoost=p_xgb,
        ),
    }
    pred = skrub.choose_from(variants, name="variant").as_data_op()

    # 4. Score — report positive mean fold log loss rather than pooled OOF loss.
    #    The first result is the best-scoring variant, not necessarily the baseline.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="neg_log_loss"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {-variant_score}")
        print(f"Final Validation Performance: {-search.results_['mean_test_score'].iloc[0]}")
