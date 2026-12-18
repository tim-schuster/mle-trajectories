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
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


CALIBRATION_EPS = 1e-6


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
    """Expose the original PyTorch training loop as one predictor node."""

    def __init__(self, random_state=42):
        self.random_state = random_state

    def fit(self, X, y):
        seed_everything(self.random_state)
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classes_ = np.unique(y)
        dataset = TensorDataset(
            torch.from_numpy(np.array(X, dtype=np.float32, copy=True)),
            torch.from_numpy(np.array(y, dtype=np.float32, copy=True)),
        )
        loader = DataLoader(dataset, batch_size=128, shuffle=True)
        self.model_ = TabularNN(
            in_features=X.shape[1], hidden_dim=256, num_blocks=2, dropout=0.3
        ).to(self.device_)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=1e-3, weight_decay=1e-4
        )

        for _ in range(35):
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
        tensor = torch.from_numpy(np.array(X, dtype=np.float32, copy=True))
        with torch.no_grad():
            positive = torch.sigmoid(self.model_(tensor.to(self.device_))).cpu().numpy()
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class GetXY(TransformerMixin, BaseEstimator):
    """Reserve an inner holdout for stopping, calibration, and blending."""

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


class TemperatureBlend(ClassifierMixin, BaseEstimator):
    """Fit the original softmax weights, temperature, and probability clip."""

    @staticmethod
    def _positive_probability(params, logits):
        n_models = logits.shape[1]
        w_raw = params[:n_models]
        weights = np.exp(w_raw - np.max(w_raw))
        weights /= np.sum(weights)
        tau = np.exp(params[n_models])
        eps = np.clip(expit(params[n_models + 1]) * 0.01, 1e-15, 0.05)
        return np.clip(expit(np.dot(logits, weights) / tau), eps, 1.0 - eps)

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        logits = np.asarray(X, dtype=np.float64)
        n_models = logits.shape[1]

        def objective(params):
            return log_loss(y, self._positive_probability(params, logits))

        best_loss = float("inf")
        self.params_ = None
        for seed in (42, 123, 999, 2024, 7):
            # Match the original seeded draws without changing global RNG state.
            rng = np.random.RandomState(seed)
            init_w = rng.normal(0, 0.2, size=n_models)
            init_log_tau = rng.normal(0, 0.1)
            init_log_eps = -5.0 + rng.normal(0, 0.5)
            result = minimize(
                objective,
                np.concatenate([init_w, [init_log_tau, init_log_eps]]),
                method="Nelder-Mead",
                options={"maxiter": 1000, "xatol": 1e-5, "fatol": 1e-5},
            )
            if result.fun < best_loss:
                best_loss = result.fun
                self.params_ = result.x
        return self

    def predict_proba(self, X):
        positive = self._positive_probability(
            self.params_, np.asarray(X, dtype=np.float64)
        )
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the training read; omit test predictions and submission.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw labels and retain the original five folds.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Train and blend. The original early-stopped on the scored rows and
    #    fitted the calibrators and blend on the same OOF rows it scored.
    #    Use a stratified 20% holdout from each outer training fold instead,
    #    keeping the outer validation rows untouched until scoring.
    X_y = X.to_numpy().skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
    )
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
            depth=5,
            bootstrap_type="MVS",
            border_count=128,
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
            num_leaves=48,
            extra_trees=True,
            path_smooth=0.1,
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
            grow_policy="lossguide",
            subsample=0.8,
            colsample_bytree=0.4,
            colsample_bynode=0.7,
            n_estimators=2000,
            random_state=42,
            tree_method="hist",
            early_stopping_rounds=50,
        ),
        y=y_fit,
        fit_kwargs={"eval_set": [(X_val, y_val)], "verbose": False},
    )

    # Only the neural branch uses scaling. Each independent fit starts from
    # the original base seed rather than sharing RNG state across folds.
    X_fit_scaled = X_fit.skb.apply(StandardScaler())
    X_eval_scaled = X_fit_scaled.skb.applied_estimator.transform(X_eval)
    nn_node = X_fit_scaled.skb.apply(TorchTabularClassifier(random_state=42), y=y_fit)

    # The original stored positive probabilities in float64 OOF arrays before
    # fitting the four independent isotonic calibrators.
    p_cb = cb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1].astype(np.float64)
    p_lgb = lgb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1].astype(np.float64)
    p_xgb = xgb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1].astype(np.float64)
    p_nn = nn_node.skb.applied_estimator.predict_proba(X_eval_scaled)[:, 1].astype(
        np.float64
    )

    iso_kwargs = {
        "out_of_bounds": "clip",
        "y_min": CALIBRATION_EPS,
        "y_max": 1.0 - CALIBRATION_EPS,
    }
    cal_cb = p_cb.skb.apply(IsotonicRegression(**iso_kwargs), y=y_val, no_wrap=True)
    cal_lgb = p_lgb.skb.apply(IsotonicRegression(**iso_kwargs), y=y_val, no_wrap=True)
    cal_xgb = p_xgb.skb.apply(IsotonicRegression(**iso_kwargs), y=y_val, no_wrap=True)
    cal_nn = p_nn.skb.apply(IsotonicRegression(**iso_kwargs), y=y_val, no_wrap=True)

    logits = X_eval.skb.apply_func(pd.DataFrame)[[]].assign(
        cb=cal_cb.clip(CALIBRATION_EPS, 1.0 - CALIBRATION_EPS).skb.apply_func(logit),
        lgb=cal_lgb.clip(CALIBRATION_EPS, 1.0 - CALIBRATION_EPS).skb.apply_func(logit),
        xgb=cal_xgb.clip(CALIBRATION_EPS, 1.0 - CALIBRATION_EPS).skb.apply_func(logit),
        nn=cal_nn.clip(CALIBRATION_EPS, 1.0 - CALIBRATION_EPS).skb.apply_func(logit),
    )
    pred = logits.skb.apply(TemperatureBlend(), y=y_val)

    # 4. Score — report positive log loss, averaged over the five outer folds
    #    rather than pooled over the original's calibration-and-scoring rows.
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
