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
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


N_MODELS = 8
# The original caps the SVD at 15 components for the wide Activity design matrix.
N_SVD_COMPONENTS = 15
CALIBRATION_EPS = 1e-6
LOSS_EPS = 1e-15


class GetXY(TransformerMixin, BaseEstimator):
    """Reserve validation rows from the current outer training fold."""

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y):
        X_fit, X_val, y_fit, y_val = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )
        return {
            "X": X_fit, "X_val": X_val, "y": y_fit, "y_val": y_val,
            "X_eval": X_val,
        }

    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None, "X_eval": X}


def seed_everything(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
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


class TabularResNet(nn.Module):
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


class ResNetClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, random_state=42):
        self.random_state = random_state

    def fit(self, X, y):
        seed_everything(self.random_state)
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classes_ = np.unique(y)
        dataset = TensorDataset(
            torch.tensor(np.asarray(X), dtype=torch.float32),
            torch.tensor(np.asarray(y).reshape(-1), dtype=torch.float32),
        )
        loader = DataLoader(dataset, batch_size=128, shuffle=True)

        self.model_ = TabularResNet(
            in_features=X.shape[1], hidden_dim=256, num_blocks=2, dropout=0.25
        ).to(self.device_)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=1e-3, weight_decay=1e-4
        )

        for _ in range(35):
            self.model_.train()
            # The new inner split can leave a singleton final batch. Merge that
            # row into the preceding batch so BatchNorm can train on every row.
            batches = iter(loader)
            for i, (bx, by) in enumerate(batches):
                if len(dataset) % 128 == 1 and i == len(loader) - 2:
                    last_x, last_y = next(batches)
                    bx = torch.cat((bx, last_x))
                    by = torch.cat((by, last_y))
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


class NonnegativeLogitStacker(ClassifierMixin, BaseEstimator):
    """Constrain the eight base-logit weights, not the disagreement weights."""

    def __init__(self, n_models=8, l2_reg=0.05):
        self.n_models = n_models
        self.l2_reg = l2_reg

    def fit(self, X, y):
        matrix = np.asarray(X, dtype=np.float64)
        self.classes_ = np.unique(y)
        n_features = matrix.shape[1]

        def loss(params):
            weights, bias = params[:-1], params[-1]
            probs = np.clip(expit(matrix @ weights + bias), LOSS_EPS, 1.0 - LOSS_EPS)
            return log_loss(y, probs) + self.l2_reg * np.sum(weights**2)

        initial = np.zeros(n_features + 1)
        initial[:self.n_models] = 1.0 / self.n_models
        bounds = (
            [(0.0, None)] * self.n_models
            + [(None, None)] * (n_features - self.n_models + 1)
        )
        result = minimize(
            loss, initial, method="L-BFGS-B", bounds=bounds,
            options={"maxiter": 1000, "ftol": 1e-9},
        )
        self.weights_ = result.x[:-1]
        self.bias_ = result.x[-1]
        return self

    def decision_function(self, X):
        return np.asarray(X, dtype=np.float64) @ self.weights_ + self.bias_

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]


class TemperatureAndClipping(ClassifierMixin, BaseEstimator):
    @staticmethod
    def _parameters(params):
        tau = np.exp(params[0])
        eps = np.clip(expit(params[1]) * 0.001, LOSS_EPS, 1e-3)
        return tau, eps

    def fit(self, X, y):
        logits = np.asarray(X, dtype=np.float64).reshape(-1)
        self.classes_ = np.unique(y)

        def loss(params):
            tau, eps = self._parameters(params)
            return log_loss(y, np.clip(expit(logits / tau), eps, 1.0 - eps))

        best_loss = float("inf")
        best_params = None
        for seed in (42, 123, 2024):
            # RandomState reproduces the original seeded starts without
            # resetting the global random state.
            rng = np.random.RandomState(seed)
            initial = [rng.normal(0.0, 0.1), -6.0 + rng.normal(0.0, 0.5)]
            result = minimize(
                loss, initial, method="Nelder-Mead",
                options={"maxiter": 500, "xatol": 1e-5, "fatol": 1e-5},
            )
            if result.fun < best_loss:
                best_loss = result.fun
                best_params = result.x
        self.tau_, self.eps_ = self._parameters(best_params)
        return self

    def predict_proba(self, X):
        logits = np.asarray(X, dtype=np.float64).reshape(-1)
        positive = np.clip(expit(logits / self.tau_), self.eps_, 1.0 - self.eps_)
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def calibrated_logit(model_node, model_input, X_eval, y_val):
    """Build the recorded Platt calibration branch for one base model."""
    raw = model_node.skb.applied_estimator.predict_proba(model_input)[:, 1]
    # The original probability buffers were float64, including for XGB and Torch.
    raw_logit = (
        raw.astype(np.float64)
        .clip(CALIBRATION_EPS, 1.0 - CALIBRATION_EPS)
        .skb.apply_func(logit)
    )
    design = X_eval[[]].assign(raw_logit=raw_logit)
    calibrator = design.skb.apply(
        LogisticRegression(C=1.0, solver="lbfgs", max_iter=200), y=y_val
    )
    calibrated = calibrator.skb.applied_estimator.predict_proba(design)[:, 1]
    return calibrated.clip(CALIBRATION_EPS, 1.0 - CALIBRATION_EPS).skb.apply_func(
        logit
    )


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the training read; omit the test read and submission.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — keep the raw Activity labels and the original outer CV.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Preprocess and fit — preserve the float32 row reductions and use the
    #    original frame for pandas skew. Fit SVD on each outer training fold
    #    rather than on the full table, which leaked validation information.
    mat = X.to_numpy(dtype=np.float32)
    row_stats = X[[]].assign(
        row_mean=mat.mean(axis=1),
        row_std=mat.std(axis=1),
        row_min=mat.min(axis=1),
        row_max=mat.max(axis=1),
        row_sum=mat.sum(axis=1),
        row_nonzero_count=mat.skb.apply_func(np.count_nonzero, axis=1),
        row_skew=X.skew(axis=1),
    )
    svd = X.skb.apply(
        TruncatedSVD(n_components=N_SVD_COMPONENTS, random_state=42)
        .set_output(transform="pandas")
    ).set_axis([f"svd_{i}" for i in range(N_SVD_COMPONENTS)], axis=1)
    features = X.skb.concat([row_stats, svd], axis=1)

    # The original scored rows used for early stopping, calibration, stacking,
    # and temperature tuning. All four now use an inner 80/20 split from the
    # outer training fold. The outer validation rows are reserved for scoring.
    X_y = features.skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
    )
    X_fit = X_y["X"]
    y_fit = X_y.get("y", y)
    X_val, y_val = X_y["X_val"], X_y["y_val"]
    X_eval = X_y["X_eval"]

    lgb_std = X_fit.skb.apply(
        lgb.LGBMClassifier(
            objective="binary", metric="binary_logloss", boosting_type="gbdt",
            learning_rate=0.03, num_leaves=31, max_depth=-1,
            feature_fraction=0.6, bagging_fraction=0.8, bagging_freq=1,
            lambda_l1=0.1, lambda_l2=1.0, verbose=-1,
            n_estimators=1500, random_state=42,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": [(X_val, y_val)],
            "callbacks": [lgb.early_stopping(stopping_rounds=50, verbose=False)],
        },
    )
    lgb_rand = X_fit.skb.apply(
        lgb.LGBMClassifier(
            objective="binary", metric="binary_logloss", boosting_type="gbdt",
            learning_rate=0.03, num_leaves=48, extra_trees=True, path_smooth=0.1,
            feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1,
            lambda_l1=1.0, lambda_l2=5.0, verbose=-1,
            n_estimators=2000, random_state=42,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": [(X_val, y_val)],
            "callbacks": [lgb.early_stopping(stopping_rounds=50, verbose=False)],
        },
    )

    cb_fit_kwargs = {
        "eval_set": (X_val, y_val), "early_stopping_rounds": 50, "verbose": False,
    }
    cb_std = X_fit.skb.apply(
        CatBoostClassifier(
            loss_function="Logloss", eval_metric="Logloss", iterations=1500,
            learning_rate=0.03, depth=6, rsm=0.6, l2_leaf_reg=3.0,
            random_seed=42, verbose=False,
        ),
        y=y_fit,
        fit_kwargs=cb_fit_kwargs,
    )
    cb_mvs = X_fit.skb.apply(
        CatBoostClassifier(
            loss_function="Logloss", eval_metric="Logloss", iterations=2000,
            learning_rate=0.03, depth=5, bootstrap_type="MVS", border_count=128,
            rsm=0.4, l2_leaf_reg=5.0, random_seed=42, verbose=False,
        ),
        y=y_fit,
        fit_kwargs=cb_fit_kwargs,
    )

    xgb_fit_kwargs = {"eval_set": [(X_val, y_val)], "verbose": False}
    xgb_std = X_fit.skb.apply(
        xgb.XGBClassifier(
            objective="binary:logistic", eval_metric="logloss", n_estimators=1500,
            learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.6,
            reg_alpha=0.1, reg_lambda=1.0, tree_method="hist",
            random_state=42, early_stopping_rounds=50,
        ),
        y=y_fit,
        fit_kwargs=xgb_fit_kwargs,
    )
    xgb_lossguide = X_fit.skb.apply(
        xgb.XGBClassifier(
            objective="binary:logistic", eval_metric="logloss", n_estimators=2000,
            learning_rate=0.03, max_depth=6, grow_policy="lossguide",
            subsample=0.8, colsample_bytree=0.4, colsample_bynode=0.7,
            tree_method="hist", random_state=42, early_stopping_rounds=50,
        ),
        y=y_fit,
        fit_kwargs=xgb_fit_kwargs,
    )

    imputed = X_fit.skb.apply(SimpleImputer(strategy="median"))
    trees = imputed.skb.apply(
        ExtraTreesClassifier(
            n_estimators=300, max_depth=12, min_samples_split=5,
            min_samples_leaf=2, max_features=0.6, random_state=42, n_jobs=-1,
        ),
        y=y_fit,
    )
    X_eval_imputed = imputed.skb.applied_estimator.transform(X_eval)

    scaled = X_fit.skb.apply(StandardScaler())
    resnet = scaled.skb.apply(ResNetClassifier(random_state=42), y=y_fit)
    X_eval_scaled = scaled.skb.applied_estimator.transform(X_eval)

    # Retain the original branch order in the stacker's design matrix.
    logits = X_eval[[]].assign(
        lgb_std=calibrated_logit(lgb_std, X_eval, X_eval, y_val),
        lgb_rand=calibrated_logit(lgb_rand, X_eval, X_eval, y_val),
        cb_std=calibrated_logit(cb_std, X_eval, X_eval, y_val),
        cb_mvs=calibrated_logit(cb_mvs, X_eval, X_eval, y_val),
        xgb_std=calibrated_logit(xgb_std, X_eval, X_eval, y_val),
        xgb_lossguide=calibrated_logit(xgb_lossguide, X_eval, X_eval, y_val),
        extra_trees=calibrated_logit(trees, X_eval_imputed, X_eval, y_val),
        resnet=calibrated_logit(resnet, X_eval_scaled, X_eval, y_val),
    )
    logits_mat = logits.to_numpy()
    clamped = logits_mat.skb.apply_func(expit).clip(1e-12, 1.0 - 1e-12)
    complement = 1.0 - clamped
    entropy = -(
        clamped * clamped.skb.apply_func(np.log)
        + complement * complement.skb.apply_func(np.log)
    )
    meta_features = logits.assign(
        mean_logit=logits_mat.mean(axis=1),
        var_logit=logits_mat.var(axis=1),
        spread_logit=logits_mat.max(axis=1) - logits_mat.min(axis=1),
        mean_entropy=entropy.mean(axis=1),
    )
    stacker = meta_features.skb.apply(
        NonnegativeLogitStacker(n_models=N_MODELS, l2_reg=0.05), y=y_val
    )
    stack_logit = stacker.skb.applied_estimator.decision_function(meta_features)
    post_features = X_eval[[]].assign(stack_logit=stack_logit)
    pred = post_features.skb.apply(TemperatureAndClipping(), y=y_val)

    # 4. Score — use the splitter on mark_as_X and print positive log loss.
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
