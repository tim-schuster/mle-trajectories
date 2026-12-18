from copy import deepcopy
import os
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


EPS_PROB = 1e-6


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class GetXY(TransformerMixin, BaseEstimator):
    """Reserve validation rows from each outer training fold."""

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y=None):
        X_fit, X_val, y_fit, y_val = train_test_split(
            X, y,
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


class TabularNNClassifier(ClassifierMixin, BaseEstimator):
    """Run the original torch loop and retain its best validation checkpoint."""

    def __init__(self, random_state=42):
        self.random_state = random_state

    def fit(self, X, y, *, eval_set):
        seed_everything(self.random_state)
        self.classes_ = np.unique(y)
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        X_val, y_val = eval_set

        dataset = TensorDataset(
            torch.tensor(np.asarray(X), dtype=torch.float32),
            torch.tensor(np.asarray(y), dtype=torch.float32),
        )
        train_loader = DataLoader(dataset, batch_size=128, shuffle=True)
        val_tensor = torch.tensor(np.asarray(X_val), dtype=torch.float32, device=self.device_)
        val_target = torch.tensor(np.asarray(y_val), dtype=torch.float32, device=self.device_)

        self.model_ = TabularNN(
            in_features=X.shape[1], hidden_dim=256, dropout=0.3
        ).to(self.device_)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=1e-3, weight_decay=1e-4
        )

        best_loss = float("inf")
        for _ in range(30):
            self.model_.train()
            for bx, by in train_loader:
                bx, by = bx.to(self.device_), by.to(self.device_)
                optimizer.zero_grad()
                loss = criterion(self.model_(bx), by)
                loss.backward()
                optimizer.step()

            self.model_.eval()
            with torch.no_grad():
                val_loss = criterion(self.model_(val_tensor), val_target).item()
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = deepcopy(self.model_.state_dict())

        # The original kept probabilities from the best epoch; keeping the
        # checkpoint gives those same predictions on rows unseen during fit.
        self.model_.load_state_dict(best_state)
        return self

    def predict_proba(self, X):
        self.model_.eval()
        tensor = torch.tensor(np.asarray(X), dtype=torch.float32, device=self.device_)
        with torch.no_grad():
            positive = torch.sigmoid(self.model_(tensor)).cpu().numpy()
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class FamilyLogitBlend(TransformerMixin, BaseEstimator):
    """Fit one family's softmax weights with the original three restarts."""

    def __init__(self, output_name):
        self.output_name = output_name

    @staticmethod
    def _weights(w):
        weights = np.exp(w - np.max(w))
        return weights / np.sum(weights)

    def fit(self, X, y):
        logits = X.to_numpy()

        def objective(w):
            p = np.clip(expit(logits @ self._weights(w)), 1e-15, 1.0 - 1e-15)
            return log_loss(y, p)

        best_loss = float("inf")
        for seed in (42, 123, 2024):
            init = np.random.RandomState(seed).normal(0.0, 0.1, size=logits.shape[1])
            result = minimize(
                objective, init, method="Nelder-Mead", options={"maxiter": 500}
            )
            if result.fun < best_loss:
                best_loss = result.fun
                best_w = result.x
        self.weights_ = self._weights(best_w)
        return self

    def transform(self, X):
        return pd.DataFrame(
            {self.output_name: X.to_numpy() @ self.weights_}, index=X.index
        )


class InterFamilyBlend(ClassifierMixin, BaseEstimator):
    """Jointly optimize the family mix, temperature, and probability margin."""

    @staticmethod
    def _positive_probability(params, tree_log, nn_log):
        alpha_raw, log_tau, log_eps = params
        alpha = expit(alpha_raw)
        tau = np.exp(log_tau)
        eps = np.clip(expit(log_eps) * 0.01, 1e-15, 0.05)
        blended_logit = (alpha * tree_log + (1.0 - alpha) * nn_log) / tau
        return np.clip(expit(blended_logit), eps, 1.0 - eps)

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        tree_log = X["tree"].to_numpy()
        nn_log = X["nn"].to_numpy()

        def objective(params):
            return log_loss(y, self._positive_probability(params, tree_log, nn_log))

        best_loss = float("inf")
        for seed in (42, 100, 2024, 7, 999):
            rng = np.random.RandomState(seed)
            init = [
                rng.normal(1.0, 0.5),
                rng.normal(0.0, 0.1),
                -5.0 + rng.normal(0.0, 0.5),
            ]
            result = minimize(
                objective,
                init,
                method="Nelder-Mead",
                options={"maxiter": 1000, "xatol": 1e-6, "fatol": 1e-6},
            )
            if result.fun < best_loss:
                best_loss = result.fun
                self.params_ = result.x
        return self

    def predict_proba(self, X):
        p = self._positive_probability(
            self.params_, X["tree"].to_numpy(), X["nn"].to_numpy()
        )
        return np.column_stack((1.0 - p, p))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def build_seed_probabilities(
    seed, X_fit, y_fit, X_val, y_val, X_eval,
    X_fit_et, X_eval_et, X_fit_scaled, X_val_scaled, X_eval_scaled,
):
    """Record six separate model nodes for one of the two original seeds."""
    lgb_node = X_fit.skb.apply(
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
            "callbacks": [lgb.early_stopping(stopping_rounds=50, verbose=False)],
        },
    )
    cb_node = X_fit.skb.apply(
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
    xgb_node = X_fit.skb.apply(
        xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=1500,
            learning_rate=0.03,
            max_depth=6,
            grow_policy="lossguide",
            subsample=0.8,
            colsample_bytree=0.6,
            reg_alpha=0.1,
            reg_lambda=1.0,
            tree_method="hist",
            early_stopping_rounds=50,
            random_state=seed,
        ),
        y=y_fit,
        fit_kwargs={"eval_set": [(X_val, y_val)], "verbose": False},
    )
    et_node = X_fit_et.skb.apply(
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
    tabnn_node = X_fit_scaled.skb.apply(
        TabularNNClassifier(random_state=seed),
        y=y_fit,
        fit_kwargs={"eval_set": (X_val_scaled, y_val)},
    )

    # Keep the MLP's imputer and scaler inside its calibration CV so each
    # calibration split fits its own preprocessing, as in the original.
    mlp_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(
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
        )),
    ])
    mlp_node = X_fit.skb.apply(
        CalibratedClassifierCV(estimator=mlp_pipe, method="isotonic", cv=3),
        y=y_fit,
    )

    return {
        "lgb": lgb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1],
        "cb": cb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1],
        "xgb": xgb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1],
        "et": et_node.skb.applied_estimator.predict_proba(X_eval_et)[:, 1],
        "tabnn": tabnn_node.skb.applied_estimator.predict_proba(X_eval_scaled)[:, 1],
        "mlp": mlp_node.skb.applied_estimator.predict_proba(X_eval)[:, 1],
    }


def calibrated_logit(p42, p2024, y_val):
    # Divide in each model's output dtype, then sum into float64, as the
    # original did with its float64 fold accumulators.
    p = (p42 / 2).astype(np.float64) + (p2024 / 2).astype(np.float64)
    calibrated = p.skb.apply(
        IsotonicRegression(
            out_of_bounds="clip", y_min=EPS_PROB, y_max=1.0 - EPS_PROB
        ),
        y=y_val,
        no_wrap=True,
    )
    return calibrated.clip(EPS_PROB, 1.0 - EPS_PROB).skb.apply_func(logit)


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the training read; omit test inference and submission.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare data — mark the raw Activity target and the original five folds.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Record feature engineering, models, calibration, and blending.
    # Preserve the float32 NumPy reductions and pandas' separate skew calculation.
    matrix = X.to_numpy(dtype=np.float32)
    with_stats = X.assign(
        row_mean=matrix.skb.apply_func(np.mean, axis=1),
        row_std=matrix.skb.apply_func(np.std, axis=1),
        row_min=matrix.skb.apply_func(np.min, axis=1),
        row_max=matrix.skb.apply_func(np.max, axis=1),
        row_sum=matrix.skb.apply_func(np.sum, axis=1),
        row_nonzero_count=matrix.skb.apply_func(np.count_nonzero, axis=1),
        row_skew=X.skew(axis=1),
    )
    # The wide Activity feature table implies min(15, n_features) == 15.
    # Fit SVD per outer fold instead of leaking the scored rows into its fit.
    svd = X.skb.apply(
        TruncatedSVD(n_components=15, random_state=42).set_output(transform="pandas"),
        no_wrap=True,
    ).set_axis([f"svd_{i}" for i in range(15)], axis="columns")
    features = with_stats.skb.concat([svd], axis=1)

    # The original used the scored rows for booster stopping, torch checkpoint
    # selection, and fitting/scoring the calibrators and blend on the same OOF
    # predictions. Use an inner 80/20 split for those fits instead, leaving the
    # outer held-out rows untouched until scoring.
    X_y = features.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)
    y_fit = X_y.get("y", y)
    y_val = X_y["y_val"]
    eval_frame = X_y["X_eval"]
    X_fit = X_y["X"].to_numpy()
    X_val = X_y["X_val"].to_numpy()
    X_eval = eval_frame.to_numpy()

    # The ExtraTrees imputer and torch scaler are fitted only on the inner
    # fitting rows and can be shared across the two seeds.
    X_fit_et = X_fit.skb.apply(SimpleImputer(strategy="median"), no_wrap=True)
    X_eval_et = X_fit_et.skb.applied_estimator.transform(X_eval)
    X_fit_scaled = X_fit.skb.apply(StandardScaler(), no_wrap=True)
    X_val_scaled = X_fit_scaled.skb.applied_estimator.transform(X_val)
    X_eval_scaled = X_fit_scaled.skb.applied_estimator.transform(X_eval)

    p42 = build_seed_probabilities(
        42, X_fit, y_fit, X_val, y_val, X_eval,
        X_fit_et, X_eval_et, X_fit_scaled, X_val_scaled, X_eval_scaled,
    )
    p2024 = build_seed_probabilities(
        2024, X_fit, y_fit, X_val, y_val, X_eval,
        X_fit_et, X_eval_et, X_fit_scaled, X_val_scaled, X_eval_scaled,
    )

    tree_logits = eval_frame[[]].assign(
        lgb=calibrated_logit(p42["lgb"], p2024["lgb"], y_val),
        cb=calibrated_logit(p42["cb"], p2024["cb"], y_val),
        xgb=calibrated_logit(p42["xgb"], p2024["xgb"], y_val),
        et=calibrated_logit(p42["et"], p2024["et"], y_val),
    )
    nn_logits = eval_frame[[]].assign(
        tabnn=calibrated_logit(p42["tabnn"], p2024["tabnn"], y_val),
        mlp=calibrated_logit(p42["mlp"], p2024["mlp"], y_val),
    )
    tree_blend = tree_logits.skb.apply(FamilyLogitBlend("tree"), y=y_val, no_wrap=True)
    nn_blend = nn_logits.skb.apply(FamilyLogitBlend("nn"), y=y_val, no_wrap=True)
    meta_features = eval_frame[[]].assign(tree=tree_blend["tree"], nn=nn_blend["nn"])
    pred = meta_features.skb.apply(InterFamilyBlend(), y=y_val)

    # 4. Score with the splitter on mark_as_X. Grid search averages fold losses;
    # negate its scores to report positive log loss as in the original.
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
