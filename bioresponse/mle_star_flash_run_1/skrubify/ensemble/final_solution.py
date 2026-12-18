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


class CappedSVD(TransformerMixin, BaseEstimator):
    """Fit one TruncatedSVD with the original schema-dependent component cap."""

    def __init__(self, max_components=15, random_state=42):
        self.max_components = max_components
        self.random_state = random_state

    def fit_transform(self, X, y=None):
        n_components = min(self.max_components, X.shape[1])
        self.svd_ = TruncatedSVD(
            n_components=n_components, random_state=self.random_state
        )
        values = self.svd_.fit_transform(X)
        self.columns_ = [f"svd_{i}" for i in range(n_components)]
        return pd.DataFrame(values, index=X.index, columns=self.columns_)

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def transform(self, X):
        return pd.DataFrame(
            self.svd_.transform(X), index=X.index, columns=self.columns_
        )


class GetXY(TransformerMixin, BaseEstimator):
    """Reserve an inner validation set from each outer training fold."""

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y=None):
        X_fit, X_val, y_fit, y_val = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state,
            stratify=y,
        )
        return {
            "X": X_fit, "X_val": X_val, "y": y_fit, "y_val": y_val,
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
            TabularResBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)
        )
        self.head = nn.Sequential(
            nn.BatchNorm1d(hidden_dim), nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        x = self.input_layer(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x).squeeze(-1)


class ResNetClassifier(ClassifierMixin, BaseEstimator):
    def __init__(
        self, hidden_dim=256, num_blocks=2, dropout=0.25, epochs=35,
        batch_size=128, learning_rate=1e-3, weight_decay=1e-4, random_state=42,
    ):
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.random_state = random_state

    def fit(self, X, y):
        # Use the original base seed per fit rather than depending on the
        # global RNG state left behind by earlier outer folds.
        random.seed(self.random_state)
        os.environ["PYTHONHASHSEED"] = str(self.random_state)
        np.random.seed(self.random_state)
        torch.manual_seed(self.random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_state)
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classes_ = np.unique(y)

        features = torch.from_numpy(np.array(X, dtype=np.float32, copy=True))
        labels = torch.from_numpy(np.array(y, dtype=np.float32, copy=True).reshape(-1))
        loader = DataLoader(
            TensorDataset(features, labels), batch_size=self.batch_size, shuffle=True
        )
        self.model_ = TabularResNet(
            in_features=features.shape[1],
            hidden_dim=self.hidden_dim,
            num_blocks=self.num_blocks,
            dropout=self.dropout,
        ).to(self.device_)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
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
        features = torch.from_numpy(np.array(X, dtype=np.float32, copy=True))
        self.model_.eval()
        with torch.no_grad():
            p = torch.sigmoid(self.model_(features.to(self.device_))).cpu().numpy()
        return np.column_stack((1.0 - p, p))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class NonnegativeLogitStacker(TransformerMixin, BaseEstimator):
    """Fit the constrained stacker and emit its unscaled logits."""

    def __init__(self, n_models=8, l2_reg=0.05):
        self.n_models = n_models
        self.l2_reg = l2_reg

    def fit(self, X, y):
        matrix = X.to_numpy()
        n_features = matrix.shape[1]

        def objective(params):
            weights, bias = params[:-1], params[-1]
            p = np.clip(expit(matrix @ weights + bias), 1e-15, 1.0 - 1e-15)
            return log_loss(y, p) + self.l2_reg * np.sum(weights ** 2)

        initial = np.zeros(n_features + 1)
        initial[:self.n_models] = 1.0 / self.n_models
        bounds = (
            [(0.0, None)] * self.n_models
            + [(None, None)] * (n_features - self.n_models + 1)
        )
        result = minimize(
            objective, initial, method="L-BFGS-B", bounds=bounds,
            options={"maxiter": 1000, "ftol": 1e-9},
        )
        self.weights_, self.bias_ = result.x[:-1], result.x[-1]
        return self

    def transform(self, X):
        return pd.DataFrame(
            {"stacked_logit": X.to_numpy() @ self.weights_ + self.bias_},
            index=X.index,
        )


class TemperatureClipClassifier(ClassifierMixin, BaseEstimator):
    """Fit the original temperature and adaptive probability clipping."""

    def __init__(self, seeds=(42, 123, 2024)):
        self.seeds = seeds

    def fit(self, X, y):
        logits = np.asarray(X).reshape(-1)
        self.classes_ = np.unique(y)

        def objective(params):
            tau = np.exp(params[0])
            eps = np.clip(expit(params[1]) * 0.001, 1e-15, 1e-3)
            return log_loss(y, np.clip(expit(logits / tau), eps, 1.0 - eps))

        best_loss = float("inf")
        for seed in self.seeds:
            rng = np.random.RandomState(seed)
            initial = [rng.normal(0.0, 0.1), -6.0 + rng.normal(0.0, 0.5)]
            result = minimize(
                objective, initial, method="Nelder-Mead",
                options={"maxiter": 500, "xatol": 1e-5, "fatol": 1e-5},
            )
            if result.fun < best_loss:
                best_loss = result.fun
                best_params = result.x

        self.tau_ = np.exp(best_params[0])
        self.eps_ = np.clip(expit(best_params[1]) * 0.001, 1e-15, 1e-3)
        return self

    def predict_proba(self, X):
        logits = np.asarray(X).reshape(-1)
        p = np.clip(expit(logits / self.tau_), self.eps_, 1.0 - self.eps_)
        return np.column_stack((1.0 - p, p))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def calibrated_logit(model_node, model_input, eval_frame, y_val):
    """Build one recorded Platt-calibration branch."""
    p = model_node.skb.applied_estimator.predict_proba(model_input)[:, 1]
    # The original stored all raw probabilities in a float64 matrix.
    raw_logit = p.astype(np.float64).clip(1e-6, 1.0 - 1e-6).skb.apply_func(logit)
    calibration_input = eval_frame[[]].assign(raw_logit=raw_logit)
    calibrator = calibration_input.skb.apply(
        LogisticRegression(C=1.0, solver="lbfgs", max_iter=200), y=y_val
    )
    p_cal = calibrator.skb.applied_estimator.predict_proba(calibration_input)[:, 1]
    return p_cal.clip(1e-6, 1.0 - 1e-6).skb.apply_func(logit)


with skrub.config_context(eager_data_ops=False):
    # 1. Record the training CSV read; omit the test read and submission output.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and features with the original five stratified folds.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Record row statistics in their original order. Fit SVD on each outer
    #    training fold rather than on the full table, fixing the original leak.
    mat = X.to_numpy(dtype=np.float32)
    stats = X[[]].assign(
        row_mean=mat.skb.apply_func(np.mean, axis=1),
        row_std=mat.skb.apply_func(np.std, axis=1),
        row_min=mat.skb.apply_func(np.min, axis=1),
        row_max=mat.skb.apply_func(np.max, axis=1),
        row_sum=mat.skb.apply_func(np.sum, axis=1),
        row_nonzero_count=mat.skb.apply_func(np.count_nonzero, axis=1),
        row_skew=X.skew(axis=1).to_numpy(),
    )
    svd = X.skb.apply(CappedSVD(max_components=15, random_state=42), no_wrap=True)
    features = X.skb.concat([stats, svd], axis=1)

    # 3a. The original early-stopped and calibrated on the scored rows, then
    #     fitted the stacker and temperature on the same OOF labels it scored.
    #     Use one inner stratified 80/20 split for all these fits. The outer
    #     validation rows are used only for scoring, so the leaky score is not
    #     reproduced. Preserve the ndarray inputs to the original base models.
    X_y = features.skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
    )
    X_fit = X_y["X"].skb.apply_func(np.asarray)
    y_fit = X_y.get("y", y)
    X_val = X_y["X_val"].skb.apply_func(np.asarray)
    y_val = X_y["y_val"]
    X_eval = X_y["X_eval"]
    eval_values = X_eval.skb.apply_func(np.asarray)

    lgb_std = X_fit.skb.apply(
        lgb.LGBMClassifier(
            objective="binary", metric="binary_logloss", boosting_type="gbdt",
            learning_rate=0.03, num_leaves=31, max_depth=-1, feature_fraction=0.6,
            bagging_fraction=0.8, bagging_freq=1, lambda_l1=0.1, lambda_l2=1.0,
            verbose=-1, n_estimators=1500, random_state=42,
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
            lambda_l1=1.0, lambda_l2=5.0, verbose=-1, n_estimators=2000,
            random_state=42,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": [(X_val, y_val)],
            "callbacks": [lgb.early_stopping(stopping_rounds=50, verbose=False)],
        },
    )
    cb_std = X_fit.skb.apply(
        CatBoostClassifier(
            loss_function="Logloss", eval_metric="Logloss", iterations=1500,
            learning_rate=0.03, depth=6, rsm=0.6, l2_leaf_reg=3.0,
            random_seed=42, verbose=False,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": (X_val, y_val), "early_stopping_rounds": 50, "verbose": False,
        },
    )
    cb_mvs = X_fit.skb.apply(
        CatBoostClassifier(
            loss_function="Logloss", eval_metric="Logloss", iterations=2000,
            learning_rate=0.03, depth=5, bootstrap_type="MVS", border_count=128,
            rsm=0.4, l2_leaf_reg=5.0, random_seed=42, verbose=False,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": (X_val, y_val), "early_stopping_rounds": 50, "verbose": False,
        },
    )
    xgb_std = X_fit.skb.apply(
        xgb.XGBClassifier(
            objective="binary:logistic", eval_metric="logloss", n_estimators=1500,
            learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.6,
            reg_alpha=0.1, reg_lambda=1.0, tree_method="hist", random_state=42,
            early_stopping_rounds=50,
        ),
        y=y_fit,
        fit_kwargs={"eval_set": [(X_val, y_val)], "verbose": False},
    )
    xgb_lossguide = X_fit.skb.apply(
        xgb.XGBClassifier(
            objective="binary:logistic", eval_metric="logloss", learning_rate=0.03,
            max_depth=6, grow_policy="lossguide", subsample=0.8,
            colsample_bytree=0.4, colsample_bynode=0.7, n_estimators=2000,
            tree_method="hist", random_state=42, early_stopping_rounds=50,
        ),
        y=y_fit,
        fit_kwargs={"eval_set": [(X_val, y_val)], "verbose": False},
    )

    # 3b. Fit each branch's preprocessing on the inner fitting rows only.
    imputed = X_fit.skb.apply(SimpleImputer(strategy="median"))
    eval_imputed = imputed.skb.applied_estimator.transform(eval_values)
    extra_trees = imputed.skb.apply(
        ExtraTreesClassifier(
            n_estimators=300, max_depth=12, min_samples_split=5,
            min_samples_leaf=2, max_features=0.6, random_state=42, n_jobs=-1,
        ),
        y=y_fit,
    )
    scaled = X_fit.skb.apply(StandardScaler())
    eval_scaled = scaled.skb.applied_estimator.transform(eval_values)
    resnet = scaled.skb.apply(ResNetClassifier(), y=y_fit)

    # 3c. Calibrate each branch, then record the four disagreement features.
    logits = X_eval[[]].assign(
        lgb_std=calibrated_logit(lgb_std, eval_values, X_eval, y_val),
        lgb_rand=calibrated_logit(lgb_rand, eval_values, X_eval, y_val),
        cb_std=calibrated_logit(cb_std, eval_values, X_eval, y_val),
        cb_mvs=calibrated_logit(cb_mvs, eval_values, X_eval, y_val),
        xgb_std=calibrated_logit(xgb_std, eval_values, X_eval, y_val),
        xgb_lossguide=calibrated_logit(xgb_lossguide, eval_values, X_eval, y_val),
        extra_trees=calibrated_logit(extra_trees, eval_imputed, X_eval, y_val),
        resnet=calibrated_logit(resnet, eval_scaled, X_eval, y_val),
    )
    logit_matrix = logits.to_numpy()
    probs = logit_matrix.skb.apply_func(expit).clip(1e-12, 1.0 - 1e-12)
    complement = 1.0 - probs
    entropy = -(
        probs * probs.skb.apply_func(np.log)
        + complement * complement.skb.apply_func(np.log)
    )
    meta = logits.assign(
        mean_logit=logit_matrix.skb.apply_func(np.mean, axis=1),
        var_logit=logit_matrix.skb.apply_func(np.var, axis=1),
        spread_logit=(
            logit_matrix.skb.apply_func(np.max, axis=1)
            - logit_matrix.skb.apply_func(np.min, axis=1)
        ),
        mean_entropy=entropy.skb.apply_func(np.mean, axis=1),
    )
    stacked = meta.skb.apply(NonnegativeLogitStacker(), y=y_val, no_wrap=True)
    pred = stacked.skb.apply(TemperatureClipClassifier(), y=y_val)

    # 4. Score on the outer folds and report positive log loss.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="neg_log_loss"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {-variant_score}")
        print(f"Final Validation Performance: {-search.results_['mean_test_score'].iloc[0]}")
