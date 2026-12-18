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


def seed_everything(seed):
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
        # Use the original base seed on each fit rather than sharing RNG state
        # across outer folds.
        seed_everything(self.random_state)
        self.classes_ = np.unique(y)
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
        return self

    def predict_proba(self, X):
        self.model_.eval()
        with torch.no_grad():
            tensor = torch.tensor(np.asarray(X), dtype=torch.float32).to(self.device_)
            positive = torch.sigmoid(self.model_(tensor)).cpu().numpy()
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class GetXY(TransformerMixin, BaseEstimator):
    """Hold out rows from each outer training fold for stopping and blending."""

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
            "X": X_fit,
            "X_val": X_val,
            "y": y_fit,
            "y_val": y_val,
            "X_eval": X_val,
        }

    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None, "X_eval": X}


class TemperatureBlend(ClassifierMixin, BaseEstimator):
    """Fit softmax weights, temperature, and clipping on calibrated logits."""

    @staticmethod
    def _blend(params, logits):
        n_models = logits.shape[1]
        w_raw = params[:n_models]
        weights = np.exp(w_raw - np.max(w_raw))
        weights /= np.sum(weights)
        tau = np.exp(params[n_models])
        eps = np.clip(expit(params[n_models + 1]) * 0.01, 1e-15, 0.05)
        positive = expit(np.dot(logits, weights) / tau)
        return np.clip(positive, eps, 1.0 - eps)

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        logits = np.asarray(X, dtype=np.float64)
        n_models = logits.shape[1]

        def objective(params):
            return log_loss(y, self._blend(params, logits))

        best_loss = float("inf")
        # Keep all five optimizer starts. Local RandomState instances reproduce
        # the original draws without resetting NumPy's global RNG.
        for seed in (42, 123, 999, 2024, 7):
            rng = np.random.RandomState(seed)
            init_w = rng.normal(0, 0.2, size=n_models)
            init_log_tau = rng.normal(0, 0.1)
            init_log_eps = -5.0 + rng.normal(0, 0.5)
            init_params = np.concatenate([init_w, [init_log_tau, init_log_eps]])
            result = minimize(
                objective,
                init_params,
                method="Nelder-Mead",
                options={"maxiter": 1000, "xatol": 1e-5, "fatol": 1e-5},
            )
            if result.fun < best_loss:
                best_loss = result.fun
                self.params_ = result.x
        return self

    def predict_proba(self, X):
        positive = self._blend(self.params_, np.asarray(X, dtype=np.float64))
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


with skrub.config_context(eager_data_ops=False):
    # 1. Load data — record the training CSV read; omit test prediction and submission.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare data — mark the raw target and preserve the original five folds.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Fit the four base models and the blend. The original early-stopped on
    #    the scored rows and fitted calibration and blend parameters on the OOF
    #    rows it scored. Use a shared inner 80/20 split of the outer training
    #    rows for those steps; the outer validation rows are used only to score.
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
            l2_leaf_reg=7.0,
            random_strength=0.8,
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
            extra_trees=True,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=25,
            path_smooth=0.2,
            feature_fraction=0.3,
            bagging_fraction=0.8,
            bagging_freq=1,
            lambda_l1=1.5,
            lambda_l2=6.0,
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
            max_leaves=36,
            gamma=0.15,
            min_child_weight=3,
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

    # Only the neural network uses scaling, fitted on its own training rows.
    X_fit_scaled = X_fit.skb.apply(StandardScaler(), no_wrap=True)
    X_eval_scaled = X_fit_scaled.skb.applied_estimator.transform(X_eval_array)
    nn_node = X_fit_scaled.skb.apply(TorchTabularClassifier(), y=y_fit)

    # Match the float64 probability buffers in the original before calibration.
    p_cb = cb_node.skb.applied_estimator.predict_proba(X_eval_array)[:, 1].astype(np.float64)
    p_lgb = lgb_node.skb.applied_estimator.predict_proba(X_eval_array)[:, 1].astype(np.float64)
    p_xgb = xgb_node.skb.applied_estimator.predict_proba(X_eval_array)[:, 1].astype(np.float64)
    p_nn = nn_node.skb.applied_estimator.predict_proba(X_eval_scaled)[:, 1].astype(np.float64)

    isotonic = IsotonicRegression(
        out_of_bounds="clip", y_min=CALIBRATION_EPS, y_max=1.0 - CALIBRATION_EPS
    )
    cb_cal = p_cb.skb.apply(isotonic, y=y_val, no_wrap=True)
    lgb_cal = p_lgb.skb.apply(isotonic, y=y_val, no_wrap=True)
    xgb_cal = p_xgb.skb.apply(isotonic, y=y_val, no_wrap=True)
    nn_cal = p_nn.skb.apply(isotonic, y=y_val, no_wrap=True)

    probs = X_eval[[]].assign(cb=cb_cal, lgb=lgb_cal, xgb=xgb_cal, nn=nn_cal)
    logits = probs.clip(
        lower=CALIBRATION_EPS, upper=1.0 - CALIBRATION_EPS
    ).skb.apply_func(logit)
    pred = logits.skb.apply(TemperatureBlend(), y=y_val)

    # 4. Score — report the mean outer-fold log loss with its original positive sign.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="neg_log_loss"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {-variant_score}")
        print(f"Final Validation Performance: {-search.results_['mean_test_score'].iloc[0]}")
