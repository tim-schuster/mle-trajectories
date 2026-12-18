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

PROB_MIN = 1e-6
PROB_MAX = 1.0 - PROB_MIN


class GetXY(TransformerMixin, BaseEstimator):
    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y):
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


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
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
        out = self.dropout1(self.act(self.linear1(self.norm1(x))))
        out = self.dropout2(self.linear2(self.norm2(out)))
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
        self.head = nn.Sequential(
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        x = self.input_layer(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x).squeeze(-1)


class TabularNNClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, random_state=42):
        self.random_state = random_state

    def fit(self, X, y):
        # Each independent fit uses the original base seed.
        seed_everything(self.random_state)
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classes_ = np.unique(y)
        train_ds = TensorDataset(
            torch.tensor(np.asarray(X), dtype=torch.float32),
            torch.tensor(np.asarray(y), dtype=torch.float32),
        )
        train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
        self.model_ = TabularNN(
            in_features=X.shape[1], hidden_dim=256, dropout=0.3,
        ).to(self.device_)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=1e-3, weight_decay=1e-4,
        )
        for _ in range(35):
            self.model_.train()
            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(self.device_)
                batch_y = batch_y.to(self.device_)
                optimizer.zero_grad()
                loss = criterion(self.model_(batch_X), batch_y)
                loss.backward()
                optimizer.step()
        return self

    def predict_proba(self, X):
        self.model_.eval()
        with torch.no_grad():
            X_tensor = torch.tensor(
                np.asarray(X), dtype=torch.float32, device=self.device_,
            )
            positive = torch.sigmoid(self.model_(X_tensor)).cpu().numpy()
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class RegularizedLogitBlend(ClassifierMixin, BaseEstimator):
    @staticmethod
    def _positive_probability(params, logits):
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
        logits = logit(np.clip(np.asarray(X, dtype=np.float64), PROB_MIN, PROB_MAX))
        n_models = logits.shape[1]

        def objective(params):
            return log_loss(y, self._positive_probability(params, logits))

        best_loss = float("inf")
        self.params_ = None
        for seed in (42, 123, 999, 2024, 7, 2025, 888):
            rng = np.random.RandomState(seed)
            init_w = rng.normal(0, 0.2, size=n_models)
            init_log_tau = rng.normal(0, 0.1)
            init_log_eps = -5.0 + rng.normal(0, 0.5)
            init_params = np.concatenate([init_w, [init_log_tau, init_log_eps]])
            result = minimize(
                objective,
                init_params,
                method="Nelder-Mead",
                options={"maxiter": 1500, "xatol": 1e-5, "fatol": 1e-5},
            )
            if result.fun < best_loss:
                best_loss = result.fun
                self.params_ = result.x
        return self

    def predict_proba(self, X):
        logits = logit(np.clip(np.asarray(X, dtype=np.float64), PROB_MIN, PROB_MAX))
        positive = self._positive_probability(self.params_, logits)
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def calibrated_probability(model_node, X_fit, X_eval, y_fit):
    # Build recorded nodes: fit isotonic calibration on the model's in-sample
    # probabilities, as in the original, then transform the evaluation rows.
    estimator = model_node.skb.applied_estimator
    p_fit = estimator.predict_proba(X_fit)[:, 1]
    p_eval = estimator.predict_proba(X_eval)[:, 1]
    calibration = p_fit.skb.apply(
        IsotonicRegression(out_of_bounds="clip", y_min=PROB_MIN, y_max=PROB_MAX),
        y=y_fit,
        no_wrap=True,
    )
    calibrated = calibration.skb.applied_estimator.transform(p_eval)
    return calibrated.skb.apply_func(np.clip, PROB_MIN, PROB_MAX)


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record only the training read; omit test predictions and submission.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — keep the raw target and the original five stratified folds.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Record features, base models, per-model calibration, and the final blend.
    row_values = X.to_numpy(dtype=np.float32)
    row_stats = X[[]].assign(
        row_mean=row_values.skb.apply_func(np.mean, axis=1),
        row_std=row_values.skb.apply_func(np.std, axis=1),
        row_min=row_values.skb.apply_func(np.min, axis=1),
        row_max=row_values.skb.apply_func(np.max, axis=1),
        row_sum=row_values.skb.apply_func(np.sum, axis=1),
        row_nonzero_count=row_values.skb.apply_func(np.count_nonzero, axis=1),
        row_skew=X.skew(axis=1).to_numpy(),
    )

    # The Activity descriptor table has at least 15 features, so the original
    # min(15, len(feature_cols)) is 15. Fit SVD per fold, not on the full table.
    svd = X.skb.apply(
        TruncatedSVD(n_components=15, random_state=42).set_output(transform="pandas"),
        no_wrap=True,
    ).rename(columns={f"truncatedsvd{i}": f"svd_{i}" for i in range(15)})
    features = X.skb.concat([row_stats, svd], axis=1)

    # The original used outer validation labels for early stopping and scored its
    # blend on the same OOF predictions used to optimize it. Share a stratified
    # 80/20 split within each outer training fold instead, keeping the scored rows
    # untouched and fitting each base branch once per outer fold.
    X_y = features.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)
    X_fit = X_y["X"].to_numpy()
    y_fit = X_y.get("y", y)
    X_val = X_y["X_val"]
    y_val = X_y["y_val"]
    X_eval = X_y["X_eval"]
    X_eval_values = X_eval.to_numpy()

    # In fit mode X_eval is X_val, so the boosters receive the inner eval array.
    # Unlike X_val, X_eval also has a table value in prediction mode.
    lgb1 = X_fit.skb.apply(
        lgb.LGBMClassifier(
            objective="binary", metric="binary_logloss", boosting_type="gbdt",
            learning_rate=0.03, num_leaves=31, max_depth=-1, feature_fraction=0.6,
            bagging_fraction=0.8, bagging_freq=1, lambda_l1=0.1, lambda_l2=1.0,
            verbose=-1, n_jobs=-1, n_estimators=1500, random_state=42,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": [(X_eval_values, y_val)],
            "callbacks": [lgb.early_stopping(stopping_rounds=50, verbose=False)],
        },
    )
    cb1 = X_fit.skb.apply(
        CatBoostClassifier(
            iterations=1500, learning_rate=0.03, depth=6, loss_function="Logloss",
            eval_metric="Logloss", rsm=0.6, l2_leaf_reg=3.0, random_seed=42,
            verbose=False,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": (X_eval_values, y_val),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )
    xgb1 = X_fit.skb.apply(
        xgb.XGBClassifier(
            n_estimators=1500, learning_rate=0.03, max_depth=6, subsample=0.8,
            colsample_bytree=0.6, reg_alpha=0.1, reg_lambda=1.0,
            tree_method="hist", eval_metric="logloss", random_state=42,
            early_stopping_rounds=50,
        ),
        y=y_fit,
        fit_kwargs={"eval_set": [(X_eval_values, y_val)], "verbose": False},
    )

    et_fit = X_fit.skb.apply(SimpleImputer(strategy="median"))
    et_eval = et_fit.skb.applied_estimator.transform(X_eval_values)
    et = et_fit.skb.apply(
        ExtraTreesClassifier(
            n_estimators=300, max_depth=12, min_samples_split=5,
            min_samples_leaf=2, max_features=0.6, random_state=42, n_jobs=-1,
        ),
        y=y_fit,
    )

    # Keep preprocessing inside the MLP's built-in three-fold calibration so
    # each calibration split refits its imputer and scaler. Keep MLP early stopping.
    mlp = X_fit.skb.apply(
        CalibratedClassifierCV(
            estimator=Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("mlp", MLPClassifier(
                    hidden_layer_sizes=(128, 64), activation="relu", alpha=0.01,
                    batch_size=128, learning_rate_init=0.003, max_iter=200,
                    early_stopping=True, validation_fraction=0.15,
                    n_iter_no_change=15, random_state=42,
                )),
            ]),
            method="isotonic",
            cv=3,
        ),
        y=y_fit,
    )

    lgb2 = X_fit.skb.apply(
        lgb.LGBMClassifier(
            objective="binary", metric="binary_logloss", boosting_type="gbdt",
            learning_rate=0.03, num_leaves=48, extra_trees=True, path_smooth=0.1,
            feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1,
            lambda_l1=1.0, lambda_l2=5.0, random_state=42, verbose=-1,
            n_estimators=1500,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": [(X_eval_values, y_val)],
            "callbacks": [lgb.early_stopping(stopping_rounds=50, verbose=False)],
        },
    )
    cb2 = X_fit.skb.apply(
        CatBoostClassifier(
            loss_function="Logloss", eval_metric="Logloss", iterations=1500,
            learning_rate=0.03, depth=5, bootstrap_type="MVS", border_count=128,
            rsm=0.4, l2_leaf_reg=5.0, random_seed=42, verbose=False,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": (X_eval_values, y_val),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )
    xgb2 = X_fit.skb.apply(
        xgb.XGBClassifier(
            objective="binary:logistic", eval_metric="logloss", learning_rate=0.03,
            max_depth=6, grow_policy="lossguide", subsample=0.8,
            colsample_bytree=0.4, colsample_bynode=0.7, n_estimators=1500,
            random_state=42, tree_method="hist", early_stopping_rounds=50,
        ),
        y=y_fit,
        fit_kwargs={"eval_set": [(X_eval_values, y_val)], "verbose": False},
    )

    nn_fit = X_fit.skb.apply(StandardScaler())
    nn_eval = nn_fit.skb.applied_estimator.transform(X_eval_values)
    nn_node = nn_fit.skb.apply(TabularNNClassifier(random_state=42), y=y_fit)

    probs = X_eval[[]].assign(
        lgb1=calibrated_probability(lgb1, X_fit, X_eval_values, y_fit),
        cb1=calibrated_probability(cb1, X_fit, X_eval_values, y_fit),
        xgb1=calibrated_probability(xgb1, X_fit, X_eval_values, y_fit),
        et=calibrated_probability(et, et_fit, et_eval, y_fit),
        mlp=calibrated_probability(mlp, X_fit, X_eval_values, y_fit),
        lgb2=calibrated_probability(lgb2, X_fit, X_eval_values, y_fit),
        cb2=calibrated_probability(cb2, X_fit, X_eval_values, y_fit),
        xgb2=calibrated_probability(xgb2, X_fit, X_eval_values, y_fit),
        nn=calibrated_probability(nn_node, nn_fit, nn_eval, y_fit),
    )
    pred = probs.skb.apply(RegularizedLogitBlend(), y=y_val)

    # 4. Score — report positive log loss, averaged across the outer folds.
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
