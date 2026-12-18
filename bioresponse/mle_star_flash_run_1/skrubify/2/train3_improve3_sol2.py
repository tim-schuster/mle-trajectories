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


class GetXY(TransformerMixin, BaseEstimator):
    """Reserve validation rows from the current outer training fold."""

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
        return {"X": X_fit, "y": y_fit, "y_val": y_val, "X_eval": X_val}

    def transform(self, X):
        return {"X": X, "y": None, "y_val": None, "X_eval": X}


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
        # Use the original base seed for each independent fit instead of
        # depending on RNG state left by earlier outer folds.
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
        tensor = torch.tensor(
            np.asarray(X), dtype=torch.float32, device=self.device_
        )
        with torch.no_grad():
            positive = torch.sigmoid(self.model_(tensor)).cpu().numpy()
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class TemperatureBlend(ClassifierMixin, BaseEstimator):
    """Fit blend weights, temperature, and clipping on calibrated logits."""

    def _predict_positive(self, params, logits):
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
            return log_loss(y, self._predict_positive(params, logits))

        best_loss = float("inf")
        self.best_params_ = None
        for seed in (42, 123, 999, 2024, 7):
            # RandomState reproduces the original seeded NumPy draws without
            # mutating the process-wide RNG.
            rng = np.random.RandomState(seed)
            init_w = rng.normal(0, 0.2, size=n_models)
            init_log_tau = rng.normal(0, 0.1)
            init_log_eps = -5.0 + rng.normal(0, 0.5)
            result = minimize(
                objective,
                np.concatenate((init_w, [init_log_tau, init_log_eps])),
                method="Nelder-Mead",
                options={"maxiter": 1000, "xatol": 1e-5, "fatol": 1e-5},
            )
            if result.fun < best_loss:
                best_loss = result.fun
                self.best_params_ = result.x
        return self

    def predict_proba(self, X):
        positive = self._predict_positive(
            self.best_params_, np.asarray(X, dtype=np.float64)
        )
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


with skrub.config_context(eager_data_ops=False):
    # 1. Load data. Record only the training read; omit test predictions and
    # submission output, which do not contribute to validation.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and all other columns, preserving the outer splitter.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Fit the four base models, calibrators, and blend. The original
    # early-stopped on the scored rows and fitted the calibrators and blend on
    # the same OOF predictions it scored. Use an inner stratified 80/20 split
    # for all three steps so that the outer validation rows remain untouched.
    X_y = X.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)
    X_fit = X_y["X"].to_numpy()
    y_fit = X_y.get("y", y)
    y_val = X_y["y_val"]
    X_eval = X_y["X_eval"]
    # During fitting X_eval is the inner validation set; during scoring it is
    # the outer validation set. The fit kwargs only consume it during fitting.
    eval_values = X_eval.to_numpy()

    cb_node = X_fit.skb.apply(
        CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="Logloss",
            iterations=2500,
            learning_rate=0.03,
            depth=6,
            rsm=0.4,
            bootstrap_type="Bernoulli",
            subsample=0.8,
            l2_leaf_reg=9.0,
            random_seed=42,
            verbose=False,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": (eval_values, y_val),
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
            num_leaves=63,
            max_depth=7,
            feature_fraction=0.4,
            bagging_fraction=0.8,
            bagging_freq=1,
            lambda_l1=0.5,
            lambda_l2=4.0,
            random_state=42,
            verbose=-1,
            n_estimators=2000,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": [(eval_values, y_val)],
            "callbacks": [lgb.early_stopping(stopping_rounds=50, verbose=False)],
        },
    )
    xgb_node = X_fit.skb.apply(
        xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            learning_rate=0.03,
            grow_policy="depthwise",
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.7,
            colsample_bylevel=0.7,
            reg_alpha=0.5,
            n_estimators=2000,
            random_state=42,
            tree_method="hist",
            early_stopping_rounds=50,
        ),
        y=y_fit,
        fit_kwargs={"eval_set": [(eval_values, y_val)], "verbose": False},
    )

    scaled_fit = X_fit.skb.apply(StandardScaler(), no_wrap=True)
    scaled_eval = scaled_fit.skb.applied_estimator.transform(eval_values)
    nn_node = scaled_fit.skb.apply(
        TorchTabularClassifier(
            hidden_dim=256,
            num_blocks=2,
            dropout=0.3,
            batch_size=128,
            epochs=35,
            learning_rate=1e-3,
            weight_decay=1e-4,
            random_state=42,
        ),
        y=y_fit,
    )

    # Match the original float64 OOF buffers before isotonic calibration.
    p_cb = cb_node.skb.applied_estimator.predict_proba(eval_values)[:, 1].astype(np.float64)
    p_lgb = lgb_node.skb.applied_estimator.predict_proba(eval_values)[:, 1].astype(np.float64)
    p_xgb = xgb_node.skb.applied_estimator.predict_proba(eval_values)[:, 1].astype(np.float64)
    p_nn = nn_node.skb.applied_estimator.predict_proba(scaled_eval)[:, 1].astype(np.float64)

    iso_kwargs = {
        "out_of_bounds": "clip",
        "y_min": CALIBRATION_EPS,
        "y_max": 1.0 - CALIBRATION_EPS,
    }
    cb_cal = p_cb.skb.apply(IsotonicRegression(**iso_kwargs), y=y_val, no_wrap=True)
    lgb_cal = p_lgb.skb.apply(IsotonicRegression(**iso_kwargs), y=y_val, no_wrap=True)
    xgb_cal = p_xgb.skb.apply(IsotonicRegression(**iso_kwargs), y=y_val, no_wrap=True)
    nn_cal = p_nn.skb.apply(IsotonicRegression(**iso_kwargs), y=y_val, no_wrap=True)

    logits = X_eval[[]].assign(
        cb=cb_cal.clip(CALIBRATION_EPS, 1.0 - CALIBRATION_EPS).skb.apply_func(logit),
        lgb=lgb_cal.clip(CALIBRATION_EPS, 1.0 - CALIBRATION_EPS).skb.apply_func(logit),
        xgb=xgb_cal.clip(CALIBRATION_EPS, 1.0 - CALIBRATION_EPS).skb.apply_func(logit),
        nn=nn_cal.clip(CALIBRATION_EPS, 1.0 - CALIBRATION_EPS).skb.apply_func(logit),
    )
    pred = logits.skb.apply(TemperatureBlend(), y=y_val)

    # 4. Score mean outer-fold log loss, reversing sklearn's negated score.
    # Grid search reports the fold mean rather than pooling the held-out rows.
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
