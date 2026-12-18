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


SEED = 42
EPS = 1e-7
LOSS_EPS = 1e-15
PROB_COLS = ["catboost", "lightgbm", "xgboost", "neural_net"]
RANK_COLS = ["catboost_rank", "lightgbm_rank", "xgboost_rank", "neural_net_rank"]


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
            TabularResBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)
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
        # Use the original base seed for independent fits rather than sharing
        # mutable RNG state across outer folds.
        seed_everything(self.random_state)
        self.classes_ = np.unique(y)
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dataset = TensorDataset(
            torch.tensor(np.asarray(X), dtype=torch.float32),
            torch.tensor(np.asarray(y).reshape(-1), dtype=torch.float32),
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
        return self

    def predict_proba(self, X):
        self.model_.eval()
        with torch.no_grad():
            tensor = torch.tensor(
                np.asarray(X), dtype=torch.float32, device=self.device_
            )
            positive = torch.sigmoid(self.model_(tensor)).cpu().numpy()
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class GetXY(TransformerMixin, BaseEstimator):
    """Reserve an inner hold-out for early stopping and blend fitting."""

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
        return {"X": X_fit, "X_val": X_val, "y": y_fit, "y_val": y_val, "X_eval": X_val}

    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None, "X_eval": X}


class LogitStream(TransformerMixin, BaseEstimator):
    """Learn the softmax mixture, bias, and temperature of stream 1."""

    def fit(self, X, y):
        logits = np.asarray(X)
        n_models = logits.shape[1]

        def objective(params):
            w = np.exp(params[:n_models])
            w /= np.sum(w)
            bias = params[n_models]
            tau = np.exp(params[n_models + 1])
            p = expit((logits @ w + bias) / tau)
            return log_loss(y, np.clip(p, LOSS_EPS, 1.0 - LOSS_EPS)) + 1e-4 * bias**2

        initial = np.zeros(n_models + 2)
        initial[:n_models] = 1.0 / n_models
        result = minimize(
            objective,
            initial,
            method="L-BFGS-B",
            options={"maxiter": 500, "ftol": 1e-12},
        )
        weights = np.exp(result.x[:n_models])
        self.weights_ = weights / np.sum(weights)
        self.bias_ = result.x[n_models]
        self.temperature_ = np.exp(result.x[n_models + 1])
        return self

    def transform(self, X):
        p = expit((np.asarray(X) @ self.weights_ + self.bias_) / self.temperature_)
        return pd.DataFrame({"stream1": p}, index=X.index)


class BetaCalibratedClassifier(ClassifierMixin, BaseEstimator):
    """Fit beta calibration and apply disagreement-based shrinkage."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        log_p = np.asarray(X["log_p"])
        log_one_minus_p = np.asarray(X["log_one_minus_p"])

        def objective(params):
            alpha, beta, gamma, tau = params
            logits = (alpha * log_p - beta * log_one_minus_p + gamma) / max(tau, 1e-3)
            p = np.clip(expit(logits), LOSS_EPS, 1.0 - LOSS_EPS)
            return log_loss(y, p) + 1e-5 * (alpha**2 + beta**2 + gamma**2)

        result = minimize(
            objective,
            [1.0, 1.0, 0.0, 1.0],
            method="L-BFGS-B",
            bounds=[(1e-3, 10.0), (1e-3, 10.0), (-5.0, 5.0), (0.1, 5.0)],
        )
        self.params_ = result.x
        return self

    def predict_proba(self, X):
        alpha, beta, gamma, tau = self.params_
        logits = (
            alpha * np.asarray(X["log_p"])
            - beta * np.asarray(X["log_one_minus_p"])
            + gamma
        ) / tau
        calibrated = expit(logits)
        delta = np.asarray(X["delta"])
        positive = np.clip(
            calibrated * (1.0 - 2.0 * delta) + delta,
            LOSS_EPS,
            1.0 - LOSS_EPS,
        )
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


with skrub.config_context(eager_data_ops=False):
    # 1. Load the training data lazily. Omit test prediction and submission output.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and keep the original five stratified outer folds.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
        split_kwargs={},
    )

    # 3. The original early-stopped on the scored rows and tuned the blend on
    # pooled OOF predictions that it also scored. Use one shared inner 80/20
    # split for early stopping and blend fitting; outer validation is score-only.
    X_y = X.skb.apply(GetXY(test_size=0.2, random_state=SEED), y=y, no_wrap=True)
    X_fit = X_y["X"].to_numpy()
    y_fit = X_y.get("y", y)
    X_val = X_y["X_val"]
    y_val = X_y["y_val"]
    X_eval = X_y["X_eval"]
    X_eval_values = X_eval.to_numpy()
    X_val_values = skrub.eval_mode().skb.match(
        {"fit": X_val.to_numpy(), "preview": X_val.to_numpy()}, default=None
    )

    cb_node = X_fit.skb.apply(
        CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="Logloss",
            iterations=2500,
            learning_rate=0.03,
            depth=6,
            rsm=0.4,
            l2_leaf_reg=5.0,
            random_seed=SEED,
            verbose=False,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": (X_val_values, y_val),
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
            random_state=SEED,
            verbose=-1,
            n_estimators=2000,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": [(X_val_values, y_val)],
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
            random_state=SEED,
            tree_method="hist",
            early_stopping_rounds=50,
        ),
        y=y_fit,
        fit_kwargs={"eval_set": [(X_val_values, y_val)], "verbose": False},
    )

    # Scale only the neural-network branch, using its own fitting rows.
    scaled_fit = X_fit.skb.apply(StandardScaler())
    scaled_eval = scaled_fit.skb.applied_estimator.transform(X_eval_values)
    nn_node = scaled_fit.skb.apply(
        TorchTabularClassifier(
            hidden_dim=256,
            num_blocks=2,
            dropout=0.3,
            batch_size=128,
            epochs=35,
            learning_rate=1e-3,
            weight_decay=1e-4,
            random_state=SEED,
        ),
        y=y_fit,
    )

    probs = X_eval[[]].assign(
        catboost=cb_node.skb.applied_estimator.predict_proba(X_eval_values)[:, 1],
        lightgbm=lgb_node.skb.applied_estimator.predict_proba(X_eval_values)[:, 1],
        xgboost=xgb_node.skb.applied_estimator.predict_proba(X_eval_values)[:, 1],
        neural_net=nn_node.skb.applied_estimator.predict_proba(scaled_eval)[:, 1],
    )
    clipped = probs[PROB_COLS].astype(np.float64).clip(EPS, 1.0 - EPS)

    stream1 = clipped.skb.apply_func(logit).skb.apply(
        LogitStream(), y=y_val, no_wrap=True
    )

    # Match the original's batch-local average ranks, including ties.
    ranks = (clipped.rank(axis=0, method="average") - 0.5) / clipped.shape[0]
    rank_logits = (
        ranks.clip(EPS, 1.0 - EPS).skb.apply_func(logit).set_axis(RANK_COLS, axis=1)
    )
    complement = 1.0 - clipped
    entropy = -(
        clipped * clipped.skb.apply_func(np.log)
        + complement * complement.skb.apply_func(np.log)
    )
    disagreement = clipped.std(axis=1, ddof=0)
    meta_stats = clipped[[]].assign(
        mean_entropy=entropy.mean(axis=1),
        pred_std=disagreement,
        pred_range=clipped.max(axis=1) - clipped.min(axis=1),
    )
    meta_features = clipped.skb.concat([rank_logits, meta_stats], axis=1)

    # Fit one bare logistic stacker on the shared inner hold-out rather than
    # cross-fitting five stackers. Calibration uses the stacker's fitted
    # probabilities on that inner set, never the outer scored labels.
    stacker = meta_features.skb.apply(
        LogisticRegression(C=0.1, penalty="l2", solver="lbfgs", max_iter=1000),
        y=y_val,
        no_wrap=True,
    )
    stream2 = stacker.skb.applied_estimator.predict_proba(meta_features)[:, 1]

    dual = (0.5 * stream1["stream1"] + 0.5 * stream2).clip(EPS, 1.0 - EPS)
    calibration_features = X_eval[[]].assign(
        log_p=dual.skb.apply_func(np.log),
        log_one_minus_p=(1.0 - dual).skb.apply_func(np.log),
        delta=1e-5 * (1.0 + 10.0 * disagreement),
    )
    pred = calibration_features.skb.apply(
        BetaCalibratedClassifier(), y=y_val, no_wrap=True
    )

    # 4. Report positive log loss from the five outer validation folds.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="neg_log_loss"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {-variant_score}")
        print(f"Final Validation Performance: {-search.results_['mean_test_score'].iloc[0]}")
