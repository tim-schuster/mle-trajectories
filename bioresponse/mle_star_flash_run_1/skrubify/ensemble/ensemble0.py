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
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


SEEDS = (42, 2024)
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
            TabularResBlock(hidden_dim, dropout=dropout)
            for _ in range(num_blocks)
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
    """Run the original PyTorch loop on the supplied, already scaled rows."""

    def __init__(self, random_state=42):
        self.random_state = random_state

    def fit(self, X, y):
        seed_everything(self.random_state)
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classes_ = np.unique(y)
        train_dataset = TensorDataset(
            torch.tensor(np.asarray(X), dtype=torch.float32),
            torch.tensor(np.asarray(y), dtype=torch.float32),
        )
        train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
        self.model_ = TabularNN(
            in_features=X.shape[1], hidden_dim=256, dropout=0.3
        ).to(self.device_)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=1e-3, weight_decay=1e-4
        )

        for _ in range(35):
            self.model_.train()
            for bx, by in train_loader:
                bx, by = bx.to(self.device_), by.to(self.device_)
                optimizer.zero_grad()
                loss = criterion(self.model_(bx), by)
                loss.backward()
                optimizer.step()

        self.model_.eval()
        return self

    def predict_proba(self, X):
        with torch.no_grad():
            tensor = torch.tensor(
                np.asarray(X), dtype=torch.float32, device=self.device_
            )
            positive = torch.sigmoid(self.model_(tensor)).cpu().numpy()
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class GetXY(TransformerMixin, BaseEstimator):
    """Reserve rows within the outer training fold for stopping and blending."""

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y=None):
        # If the new inner split would leave a singleton training batch, move
        # one more row to validation so BatchNorm can use the original batches.
        n_val = int(np.ceil(len(X) * self.test_size))
        if (len(X) - n_val) % 128 == 1:
            n_val += 1
        X_fit, X_val, y_fit, y_val = train_test_split(
            X, y, test_size=n_val, random_state=self.random_state, stratify=y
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


class TemperatureLogitBlend(ClassifierMixin, BaseEstimator):
    """Fit the original softmax weights, temperature, and clipping parameter."""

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
                self.params_ = result.x
        return self

    def predict_proba(self, X):
        positive = self._positive_probability(
            self.params_, np.asarray(X, dtype=np.float64)
        )
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def seed_mean(first, second, X_eval):
    # Divide in each model's output dtype, then add in float64, as the
    # original did when accumulating into its float64 fold arrays.
    p_first = first.skb.applied_estimator.predict_proba(X_eval)[:, 1]
    p_second = second.skb.applied_estimator.predict_proba(X_eval)[:, 1]
    return (p_first / len(SEEDS)).astype(np.float64) + (
        p_second / len(SEEDS)
    ).astype(np.float64)


def calibrated_logit(probability, y_val):
    calibrated = probability.skb.apply(
        IsotonicRegression(
            out_of_bounds="clip",
            y_min=CALIBRATION_EPS,
            y_max=1.0 - CALIBRATION_EPS,
        ),
        y=y_val,
        no_wrap=True,
    )
    return calibrated.clip(
        CALIBRATION_EPS, 1.0 - CALIBRATION_EPS
    ).skb.apply_func(logit)


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record only the training CSV; omit test prediction and
    #    submission output.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — keep the raw Activity target and the original five folds.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Features and models — preserve the row-statistic dtypes and column order.
    mat = X.to_numpy(dtype=np.float32)
    X_stats = X.assign(
        row_mean=mat.skb.apply_func(np.mean, axis=1),
        row_std=mat.skb.apply_func(np.std, axis=1),
        row_min=mat.skb.apply_func(np.min, axis=1),
        row_max=mat.skb.apply_func(np.max, axis=1),
        row_sum=mat.skb.apply_func(np.sum, axis=1),
        row_nonzero_count=mat.skb.apply_func(np.count_nonzero, axis=1),
        row_skew=X.skew(axis=1).values,
    )

    # The Activity feature table is assumed to have at least 15 columns, so
    # min(15, len(feature_cols)) is 15. Fit SVD per outer fold rather than on
    # the full dataset, which exposed the scored rows to the original SVD fit.
    svd_features = X.skb.apply(
        TruncatedSVD(n_components=15, random_state=42).set_output(transform="pandas"),
        no_wrap=True,
    ).set_axis([f"svd_{i}" for i in range(15)], axis=1)
    features = X_stats.skb.concat([svd_features], axis=1)

    # The original stopped the boosters on the scored folds, then calibrated
    # and optimized the blend on the same OOF predictions it scored. Use one
    # shared inner holdout for those fits, leaving the outer rows for scoring.
    X_y = features.skb.apply(GetXY(), y=y, no_wrap=True)
    X_fit = X_y["X"]
    y_fit = X_y.get("y", y)
    X_val = X_y["X_val"]
    y_val = X_y["y_val"]
    X_eval = X_y["X_eval"]

    # The seed branches share deterministic preprocessing where it was fitted
    # on the same rows. Keep MLP preprocessing inside its calibration CV.
    et_imputer = X_fit.skb.apply(SimpleImputer(strategy="median"), no_wrap=True)
    X_fit_et = et_imputer
    X_eval_et = et_imputer.skb.applied_estimator.transform(X_eval)

    nn_scaler = X_fit.fillna(0).skb.apply(StandardScaler(), no_wrap=True)
    X_fit_nn = nn_scaler
    X_eval_nn = nn_scaler.skb.applied_estimator.transform(X_eval.fillna(0))

    lgb_nodes = []
    cb_nodes = []
    xgb_nodes = []
    et_nodes = []
    mlp_nodes = []
    nn_nodes = []

    for seed in SEEDS:
        lgb_nodes.append(
            X_fit.skb.apply(
                lgb.LGBMClassifier(
                    objective="binary",
                    metric="binary_logloss",
                    boosting_type="gbdt",
                    learning_rate=0.03,
                    num_leaves=31,
                    max_depth=-1,
                    feature_fraction=0.6,
                    bagging_fraction=0.8,
                    bagging_freq=1,
                    lambda_l1=0.1,
                    lambda_l2=1.0,
                    verbose=-1,
                    n_jobs=-1,
                    random_state=seed,
                    n_estimators=1500,
                ),
                y=y_fit,
                fit_kwargs={
                    "eval_set": [(X_val, y_val)],
                    "callbacks": [
                        lgb.early_stopping(stopping_rounds=50, verbose=False)
                    ],
                },
            )
        )

        cb_nodes.append(
            X_fit.skb.apply(
                CatBoostClassifier(
                    iterations=1500,
                    learning_rate=0.03,
                    depth=6,
                    loss_function="Logloss",
                    eval_metric="Logloss",
                    rsm=0.6,
                    l2_leaf_reg=3.0,
                    verbose=False,
                    random_seed=seed,
                ),
                y=y_fit,
                fit_kwargs={
                    "eval_set": (X_val, y_val),
                    "early_stopping_rounds": 50,
                    "verbose": False,
                },
            )
        )

        xgb_nodes.append(
            X_fit.skb.apply(
                xgb.XGBClassifier(
                    n_estimators=1500,
                    learning_rate=0.03,
                    max_depth=6,
                    subsample=0.8,
                    colsample_bytree=0.6,
                    reg_alpha=0.1,
                    reg_lambda=1.0,
                    tree_method="hist",
                    eval_metric="logloss",
                    early_stopping_rounds=50,
                    random_state=seed,
                ),
                y=y_fit,
                fit_kwargs={"eval_set": [(X_val, y_val)], "verbose": False},
            )
        )

        et_nodes.append(
            X_fit_et.skb.apply(
                ExtraTreesClassifier(
                    n_estimators=300,
                    max_depth=12,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    max_features=0.6,
                    random_state=seed,
                    n_jobs=-1,
                ),
                y=y_fit,
            )
        )

        mlp_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPClassifier(
                        hidden_layer_sizes=(128, 64),
                        activation="relu",
                        alpha=0.01,
                        batch_size=128,
                        learning_rate_init=0.003,
                        max_iter=200,
                        early_stopping=True,
                        validation_fraction=0.15,
                        n_iter_no_change=15,
                        random_state=seed,
                    ),
                ),
            ]
        )
        mlp_nodes.append(
            X_fit.skb.apply(
                CalibratedClassifierCV(
                    estimator=mlp_pipeline, method="isotonic", cv=3
                ),
                y=y_fit,
            )
        )

        nn_nodes.append(
            X_fit_nn.skb.apply(TorchTabularClassifier(random_state=seed), y=y_fit)
        )

    # Average the two seeds within each model family before isotonic
    # calibration. The optimizer sees the six calibrated logits in source order.
    p_lgb = seed_mean(*lgb_nodes, X_eval)
    p_cb = seed_mean(*cb_nodes, X_eval)
    p_xgb = seed_mean(*xgb_nodes, X_eval)
    p_et = seed_mean(*et_nodes, X_eval_et)
    p_mlp = seed_mean(*mlp_nodes, X_eval)
    p_nn = seed_mean(*nn_nodes, X_eval_nn)

    logits = X_eval[[]].assign(
        lgb=calibrated_logit(p_lgb, y_val),
        cb=calibrated_logit(p_cb, y_val),
        xgb=calibrated_logit(p_xgb, y_val),
        et=calibrated_logit(p_et, y_val),
        mlp=calibrated_logit(p_mlp, y_val),
        nn=calibrated_logit(p_nn, y_val),
    )
    pred = logits.skb.apply(TemperatureLogitBlend(), y=y_val)

    # 4. Score — report mean outer-fold log loss rather than the original
    #    pooled, in-sample blend loss. Negate the scorer to print positive loss.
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
