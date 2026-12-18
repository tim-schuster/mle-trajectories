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
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


BLEND_EPS = 1e-7
CALIBRATION_EPS = 1e-15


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
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList(
            [TabularResBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)]
        )
        self.head = nn.Sequential(nn.BatchNorm1d(hidden_dim), nn.Linear(hidden_dim, 1))

    def forward(self, x):
        x = self.input_layer(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x).squeeze(-1)


class TorchTabularClassifier(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        hidden_dim=256,
        num_blocks=2,
        dropout=0.3,
        batch_size=128,
        epochs=35,
        learning_rate=1e-3,
        weight_decay=1e-4,
        random_state=42,
    ):
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.dropout = dropout
        self.batch_size = batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.random_state = random_state

    def fit(self, X, y):
        # Each independent fit uses the original base seed.
        seed_everything(self.random_state)
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classes_ = np.unique(y)
        dataset = TensorDataset(
            torch.tensor(np.asarray(X), dtype=torch.float32),
            torch.tensor(np.asarray(y), dtype=torch.float32),
        )
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        self.model_ = TabularNN(
            in_features=X.shape[1],
            hidden_dim=self.hidden_dim,
            num_blocks=self.num_blocks,
            dropout=self.dropout,
        ).to(self.device_)
        criterion = nn.BCEWithLogitsLoss()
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
        tensor = torch.tensor(np.asarray(X), dtype=torch.float32).to(self.device_)
        with torch.no_grad():
            positive = torch.sigmoid(self.model_(tensor)).cpu().numpy()
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class GetXY(TransformerMixin, BaseEstimator):
    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y):
        return self

    def fit_transform(self, X, y):
        X_fit, X_val, y_fit, y_val = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )
        return {"X": X_fit, "X_val": X_val, "y": y_fit, "y_val": y_val, "X_eval": X_val}

    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None, "X_eval": X}


class ArithmeticWeights(ClassifierMixin, BaseEstimator):
    """Fit the original regularized, nonnegative arithmetic weights."""

    def fit(self, X, y):
        values = np.asarray(X)
        self.classes_ = np.unique(y)
        n_models = values.shape[1]
        initial = np.ones(n_models) / n_models

        def objective(weights):
            normalized = np.clip(weights, 0, None)
            total = normalized.sum()
            if total > 0:
                normalized /= total
            positive = np.clip(values @ normalized, BLEND_EPS, 1.0 - BLEND_EPS)
            return log_loss(y, positive) + 1e-4 * np.sum(normalized**2)

        result = minimize(
            objective,
            initial,
            method="L-BFGS-B",
            bounds=[(0, 1)] * n_models,
        )
        weights = np.clip(result.x, 0, None)
        total = weights.sum()
        self.weights_ = weights / total if total > 0 else initial
        return self

    def predict_proba(self, X):
        positive = np.clip(
            np.asarray(X) @ self.weights_, BLEND_EPS, 1.0 - BLEND_EPS
        )
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class HybridMix(TransformerMixin, BaseEstimator):
    def fit(self, X, y):
        arith, geom = X["arith"].to_numpy(), X["geom"].to_numpy()

        def objective(params):
            alpha = 1.0 / (1.0 + np.exp(-params[0]))
            positive = np.clip(
                alpha * arith + (1.0 - alpha) * geom, BLEND_EPS, 1.0 - BLEND_EPS
            )
            return log_loss(y, positive)

        result = minimize(objective, [0.0], method="L-BFGS-B")
        self.alpha_ = 1.0 / (1.0 + np.exp(-result.x[0]))
        return self

    def transform(self, X):
        return X[[]].assign(
            hybrid=self.alpha_ * X["arith"] + (1.0 - self.alpha_) * X["geom"]
        )


class BetaCalibrator(ClassifierMixin, BaseEstimator):
    @staticmethod
    def _positive(X, params):
        a, b, c = params
        calibrated_logit = a * X[:, 0] - b * X[:, 1] + c
        return np.clip(
            expit(np.clip(calibrated_logit, -30, 30)),
            CALIBRATION_EPS,
            1.0 - CALIBRATION_EPS,
        )

    def fit(self, X, y):
        values = np.asarray(X)
        self.classes_ = np.unique(y)

        def objective(params):
            a, b, c = params
            regularization = 1e-3 * ((a - 1.0) ** 2 + (b - 1.0) ** 2 + c**2)
            return log_loss(y, self._positive(values, params)) + regularization

        result = minimize(
            objective,
            [1.0, 1.0, 0.0],
            method="L-BFGS-B",
            bounds=[(0.1, 10.0), (0.1, 10.0), (-5.0, 5.0)],
        )
        self.params_ = result.x
        return self

    def predict_proba(self, X):
        positive = self._positive(np.asarray(X), self.params_)
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record only the training read; omit test and submission code.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and keep the original five outer folds.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Fit the models and blend. The original used the scored rows for early
    # stopping and learned mixing/calibration on the predictions it scored.
    # Use one stratified 80/20 split of each outer training fold instead.
    X_y = X.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)
    X_fit = X_y["X"].to_numpy()
    y_fit = X_y.get("y", y)
    y_val = X_y["y_val"]
    X_eval = X_y["X_eval"]
    # X_eval is the inner validation table during fitting and the unseen
    # outer holdout during scoring. Preserve NumPy inputs to the base models.
    eval_matrix = X_eval.to_numpy()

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
            "eval_set": (eval_matrix, y_val),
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
            "eval_set": [(eval_matrix, y_val)],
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
        fit_kwargs={"eval_set": [(eval_matrix, y_val)], "verbose": False},
    )

    scaled_fit = X_fit.skb.apply(StandardScaler(), no_wrap=True)
    scaled_eval = scaled_fit.skb.applied_estimator.transform(eval_matrix)
    nn_node = scaled_fit.skb.apply(TorchTabularClassifier(), y=y_fit)

    p_cb = cb_node.skb.applied_estimator.predict_proba(eval_matrix)[:, 1]
    p_lgb = lgb_node.skb.applied_estimator.predict_proba(eval_matrix)[:, 1]
    p_xgb = xgb_node.skb.applied_estimator.predict_proba(eval_matrix)[:, 1]
    p_nn = nn_node.skb.applied_estimator.predict_proba(scaled_eval)[:, 1]
    probs = (
        X_eval[[]]
        .assign(cb=p_cb, lgb=p_lgb, xgb=p_xgb, nn=p_nn)
        .astype(np.float64)
        .clip(lower=BLEND_EPS, upper=1.0 - BLEND_EPS)
    )

    # Replace the second OOF loop with one fit per blend branch on the inner
    # validation probabilities. Mixing and calibration use the fitted branches'
    # outputs on those same inner rows; no outer holdout labels enter any fit.
    logits = probs.skb.apply_func(logit)
    geom_node = logits.skb.apply(
        LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=1000),
        y=y_val,
    )
    arith_node = probs.skb.apply(ArithmeticWeights(), y=y_val)
    p_geom = geom_node.skb.applied_estimator.predict_proba(logits)[:, 1]
    p_arith = arith_node.skb.applied_estimator.predict_proba(probs)[:, 1]
    branches = X_eval[[]].assign(arith=p_arith, geom=p_geom)

    mixed = branches.skb.apply(HybridMix(), y=y_val, no_wrap=True)
    hybrid = mixed["hybrid"].clip(lower=BLEND_EPS, upper=1.0 - BLEND_EPS)
    calibration_features = mixed[[]].assign(
        log_p=hybrid.skb.apply_func(np.log),
        log_one_minus_p=(1.0 - hybrid).skb.apply_func(np.log),
    )
    pred = calibration_features.skb.apply(BetaCalibrator(), y=y_val)

    # 4. Score — report positive log loss, averaged over the outer folds.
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
