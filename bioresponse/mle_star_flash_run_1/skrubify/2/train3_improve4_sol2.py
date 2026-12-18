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


SEED = 42
BATCH_SIZE = 128
CALIBRATION_EPS = 1e-6


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class GetXY(TransformerMixin, BaseEstimator):
    """Split the outer training rows for base fitting and calibration."""

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y=None):
        n_val = int(np.ceil(len(X) * self.test_size))
        # The new inner split must not leave a singleton BatchNorm batch.
        # If needed, put one more row in the inner validation set.
        if (len(X) - n_val) % BATCH_SIZE == 1:
            n_val += 1
        X_fit, X_val, y_fit, y_val = train_test_split(
            X, y, test_size=n_val, random_state=self.random_state, stratify=y
        )
        return {"X": X_fit, "X_val": X_val, "y": y_fit, "y_val": y_val,
                "X_eval": X_val}

    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None, "X_eval": X}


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
        self.head = nn.Sequential(nn.BatchNorm1d(hidden_dim), nn.Linear(hidden_dim, 1))

    def forward(self, x):
        x = self.input_layer(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x).squeeze(-1)


class TorchTabularClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, random_state=42):
        self.random_state = random_state

    def fit(self, X, y):
        # Independent estimator fits use the original base seed, not fold indices
        # or the RNG state left behind by a previous fit.
        seed_everything(self.random_state)
        self.classes_ = np.unique(y)
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dataset = TensorDataset(
            torch.tensor(np.asarray(X), dtype=torch.float32),
            torch.tensor(np.asarray(y), dtype=torch.float32),
        )
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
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

        self.model_.eval()
        return self

    def predict_proba(self, X):
        with torch.no_grad():
            values = torch.tensor(
                np.asarray(X), dtype=torch.float32, device=self.device_
            )
            positive = torch.sigmoid(self.model_(values)).cpu().numpy()
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class TemperatureBlend(ClassifierMixin, BaseEstimator):
    """Fit the original logit weights, temperature, and clipping bound."""

    @staticmethod
    def _unpack(params, n_models):
        w_raw = params[:n_models]
        weights = np.exp(w_raw - np.max(w_raw))
        weights /= np.sum(weights)
        tau = np.exp(params[n_models])
        eps = np.clip(expit(params[n_models + 1]) * 0.01, 1e-15, 0.05)
        return weights, tau, eps

    @staticmethod
    def _positive(logits, weights, tau, eps):
        return np.clip(expit(np.dot(logits, weights) / tau), eps, 1.0 - eps)

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        logits = np.asarray(X, dtype=np.float64, order="C")
        n_models = logits.shape[1]

        def objective(params):
            weights, tau, eps = self._unpack(params, n_models)
            return log_loss(y, self._positive(logits, weights, tau, eps))

        best_loss = float("inf")
        best_params = None
        # RandomState reproduces the original NumPy draws without resetting
        # the global RNG; these are optimizer restarts, not fold seed offsets.
        for seed in (42, 123, 999, 2024, 7):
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
                best_params = result.x

        self.weights_, self.tau_, self.eps_ = self._unpack(best_params, n_models)
        return self

    def predict_proba(self, X):
        logits = np.asarray(X, dtype=np.float64, order="C")
        positive = self._positive(logits, self.weights_, self.tau_, self.eps_)
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


with skrub.config_context(eager_data_ops=False):
    # 1. Load data. Test-set prediction and submission output are omitted.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and retain all other columns in their original order.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
        split_kwargs={},
    )

    # 3. Fit the models and blend. The original used scored rows for early
    # stopping and fitted the calibrators and blend on the same OOF predictions
    # it scored. Use an inner hold-out instead, leaving each outer fold untouched.
    X_y = X.skb.apply(GetXY(test_size=0.2, random_state=SEED), y=y, no_wrap=True)
    X_fit = X_y["X"].skb.apply_func(np.asarray)
    y_fit = X_y.get("y", y)
    X_val = X_y["X_val"].skb.apply_func(np.asarray)
    y_val = X_y["y_val"]
    X_eval = X_y["X_eval"]
    X_eval_values = X_eval.skb.apply_func(np.asarray)

    cb_node = X_fit.skb.apply(
        CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="Logloss",
            iterations=3000,
            learning_rate=0.02,
            depth=6,
            rsm=0.3,
            l2_leaf_reg=10.0,
            random_seed=SEED,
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
            learning_rate=0.02,
            max_depth=6,
            num_leaves=31,
            min_child_samples=30,
            feature_fraction=0.3,
            bagging_fraction=0.8,
            bagging_freq=1,
            lambda_l1=1.0,
            lambda_l2=10.0,
            random_state=SEED,
            verbose=-1,
            n_estimators=2500,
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
            learning_rate=0.02,
            max_depth=6,
            min_child_weight=4.0,
            subsample=0.8,
            colsample_bytree=0.3,
            reg_lambda=10.0,
            n_estimators=2500,
            random_state=SEED,
            tree_method="hist",
            early_stopping_rounds=50,
        ),
        y=y_fit,
        fit_kwargs={"eval_set": [(X_val, y_val)], "verbose": False},
    )

    scaled_fit = X_fit.skb.apply(StandardScaler(), no_wrap=True)
    scaled_eval = scaled_fit.skb.applied_estimator.transform(X_eval_values)
    nn_node = scaled_fit.skb.apply(TorchTabularClassifier(random_state=SEED), y=y_fit)

    # Match the original float64 OOF buffers before fitting each calibrator.
    p_cb = cb_node.skb.applied_estimator.predict_proba(X_eval_values)[:, 1].astype(np.float64)
    p_lgb = lgb_node.skb.applied_estimator.predict_proba(X_eval_values)[:, 1].astype(np.float64)
    p_xgb = xgb_node.skb.applied_estimator.predict_proba(X_eval_values)[:, 1].astype(np.float64)
    p_nn = nn_node.skb.applied_estimator.predict_proba(scaled_eval)[:, 1].astype(np.float64)

    isotonic = IsotonicRegression(
        out_of_bounds="clip", y_min=CALIBRATION_EPS, y_max=1.0 - CALIBRATION_EPS
    )
    cb_cal = p_cb.skb.apply(isotonic, y=y_val, no_wrap=True)
    lgb_cal = p_lgb.skb.apply(isotonic, y=y_val, no_wrap=True)
    xgb_cal = p_xgb.skb.apply(isotonic, y=y_val, no_wrap=True)
    nn_cal = p_nn.skb.apply(isotonic, y=y_val, no_wrap=True)

    calibrated = X_eval[[]].assign(cb=cb_cal, lgb=lgb_cal, xgb=xgb_cal, nn=nn_cal)
    logits = calibrated.clip(CALIBRATION_EPS, 1.0 - CALIBRATION_EPS).apply(logit)
    pred = logits.skb.apply(TemperatureBlend(), y=y_val)

    # 4. Report positive mean outer-fold log loss rather than pooled OOF loss.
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
