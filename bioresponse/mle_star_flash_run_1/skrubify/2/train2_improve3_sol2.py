import random

import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import torch
import torch.nn as nn
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize
from scipy.special import logit
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    train_test_split,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


EPS = 1e-7
STACK_SPLITS = 5
STACK_REPEATS = 3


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
        self, hidden_dim=256, num_blocks=2, dropout=0.3, batch_size=128,
        epochs=35, lr=1e-3, weight_decay=1e-4, random_state=42,
    ):
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.dropout = dropout
        self.batch_size = batch_size
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.random_state = random_state

    def fit(self, X, y):
        # Cloneable fits use the original base seed rather than a shared RNG stream.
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
            self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay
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
            inputs = torch.tensor(np.asarray(X), dtype=torch.float32).to(self.device_)
            positive = torch.sigmoid(self.model_(inputs)).cpu().numpy()
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class GetXY(TransformerMixin, BaseEstimator):
    """Carve a shared evaluation and blending set out of each outer training fold."""

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y=None):
        X_fit, X_val, y_fit, y_val = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )
        return {"X": X_fit, "X_val": X_val, "y": y_fit, "y_val": y_val, "X_eval": X_val}

    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None, "X_eval": X}


class PowerMeanFeature(TransformerMixin, BaseEstimator):
    """Fit the original bounded power and weights for the power-mean feature."""

    @staticmethod
    def _power_mean(probs, weights, power):
        weights = weights / np.maximum(np.sum(weights), 1e-12)
        if abs(power) < 1e-3:
            return np.exp(np.dot(np.log(probs), weights))
        powered = np.dot(np.power(probs, power), weights)
        return np.power(np.maximum(powered, 1e-15), 1.0 / power)

    def fit(self, X, y):
        probs = np.asarray(X, dtype=np.float64)
        n_models = probs.shape[1]

        def objective(params):
            weights = np.maximum(params[1:], 1e-6)
            blend = self._power_mean(probs, weights, params[0])
            return log_loss(y, np.clip(blend, EPS, 1.0 - EPS))

        result = minimize(
            objective,
            np.concatenate([[1.0], np.ones(n_models) / n_models]),
            method="L-BFGS-B",
            bounds=[(-3.0, 3.0)] + [(0.0, 1.0)] * n_models,
            options={"maxiter": 250, "ftol": 1e-7},
        )
        self.power_ = result.x[0]
        weights = np.maximum(result.x[1:], 1e-6)
        self.weights_ = weights / np.sum(weights)
        return self

    def transform(self, X):
        probs = np.asarray(X, dtype=np.float64)
        values = self._power_mean(probs, self.weights_, self.power_)
        return pd.DataFrame({"power_mean": values}, index=X.index)


class StackingSplits(TransformerMixin, BaseEstimator):
    """Expose the original repeated inner splits to the bare logistic models."""

    def __init__(self, n_splits=5, n_repeats=3, random_state=42):
        self.n_splits = n_splits
        self.n_repeats = n_repeats
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y=None):
        splitter = RepeatedStratifiedKFold(
            n_splits=self.n_splits,
            n_repeats=self.n_repeats,
            random_state=self.random_state,
        )
        labels = np.asarray(y)
        rows = np.arange(len(X))
        folds = [
            {
                "X": X.iloc[train_idx],
                "y": labels[train_idx],
                "weight": np.isin(rows, val_idx),
            }
            for train_idx, val_idx in splitter.split(X, labels)
        ]
        # Each row receives exactly one held-out prediction per repeat.
        return {"folds": folds, "divisor": self.n_repeats}

    def transform(self, X):
        n_models = self.n_splits * self.n_repeats
        # On new rows, average all fitted logistic models as in the original.
        return {
            "folds": [{"X": X, "y": None, "weight": 1.0 / n_models}] * n_models,
            "divisor": 1,
        }


class MonotonicSplineCalibrator(ClassifierMixin, BaseEstimator):
    def __init__(self, n_knots=15, tail_shrink=0.01):
        self.n_knots = n_knots
        self.tail_shrink = tail_shrink

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        preds = np.asarray(X).ravel()
        labels = np.asarray(y)
        order = np.argsort(preds)
        sorted_preds = preds[order]
        sorted_y = labels[order]

        quantiles = np.linspace(0.01, 0.99, self.n_knots)
        knot_x = np.quantile(sorted_preds, quantiles)
        knot_x = np.unique(np.clip(knot_x, EPS, 1.0 - EPS))
        bin_edges = np.concatenate(
            [[-np.inf], (knot_x[:-1] + knot_x[1:]) / 2.0, [np.inf]]
        )
        global_mean = np.mean(labels)

        knot_y = []
        for i, x in enumerate(knot_x):
            mask = (sorted_preds >= bin_edges[i]) & (sorted_preds < bin_edges[i + 1])
            count = np.sum(mask)
            if count >= 5:
                weight = count / (count + 10.0)
                knot_y.append(weight * np.mean(sorted_y[mask]) + (1.0 - weight) * global_mean)
            else:
                knot_y.append(x)

        knot_x = np.concatenate([[0.0], knot_x, [1.0]])
        knot_y = np.maximum.accumulate(np.concatenate([[0.0], knot_y, [1.0]]))
        self.pchip_ = PchipInterpolator(
            knot_x, np.clip(knot_y, 0.0, 1.0), extrapolate=False
        )
        return self

    def predict_proba(self, X):
        bounded = np.clip(np.asarray(X).ravel(), 0.0, 1.0)
        calibrated = np.nan_to_num(self.pchip_(bounded), nan=bounded)
        shrunk = (1.0 - 2.0 * self.tail_shrink) * calibrated + self.tail_shrink
        positive = np.clip(shrunk, 1e-15, 1.0 - 1e-15)
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


with skrub.config_context(eager_data_ops=False):
    # 1. Record the training CSV read. Omit test.csv and submission generation.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and keep the original five stratified outer folds.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. The original used the scored rows for early stopping, blend optimization,
    # and calibration. Keep the stopping patience and fit those steps on a shared
    # 20% holdout from each outer training fold instead; the outer score is untouched.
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
            num_leaves=31,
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

    scaler_node = X_fit.skb.apply(StandardScaler(), no_wrap=True)
    X_eval_scaled = scaler_node.skb.applied_estimator.transform(X_eval_array)
    nn_node = scaler_node.skb.apply(
        TorchTabularClassifier(
            hidden_dim=256,
            num_blocks=2,
            dropout=0.3,
            batch_size=128,
            epochs=35,
            lr=1e-3,
            weight_decay=1e-4,
            random_state=42,
        ),
        y=y_fit,
    )

    p_cb = cb_node.skb.applied_estimator.predict_proba(X_eval_array)[:, 1]
    p_lgb = lgb_node.skb.applied_estimator.predict_proba(X_eval_array)[:, 1]
    p_xgb = xgb_node.skb.applied_estimator.predict_proba(X_eval_array)[:, 1]
    p_nn = nn_node.skb.applied_estimator.predict_proba(X_eval_scaled)[:, 1]
    probs = X_eval[[]].assign(cb=p_cb, lgb=p_lgb, xgb=p_xgb, nn=p_nn)
    clipped = probs.astype(np.float64).clip(EPS, 1.0 - EPS)

    # Keep the learned power mean separate from the stateless augmented features.
    pm = clipped.skb.apply(PowerMeanFeature(), y=y_val, no_wrap=True)
    logits = clipped.skb.apply_func(logit)
    cb_logit, lgb_logit = logits["cb"], logits["lgb"]
    xgb_logit, nn_logit = logits["xgb"], logits["nn"]
    complement = 1.0 - clipped
    entropy = -(
        clipped * clipped.skb.apply_func(np.log)
        + complement * complement.skb.apply_func(np.log)
    ).mean(axis=1)

    X_aug = logits.assign(
        pm_logit=pm["power_mean"].clip(EPS, 1.0 - EPS).skb.apply_func(logit),
        entropy=entropy,
        logit_variance=logits.var(axis=1, ddof=0),
        cb_lgb_product=cb_logit * lgb_logit,
        cb_lgb_gap=(cb_logit - lgb_logit).abs(),
        cb_xgb_product=cb_logit * xgb_logit,
        cb_xgb_gap=(cb_logit - xgb_logit).abs(),
        cb_nn_product=cb_logit * nn_logit,
        cb_nn_gap=(cb_logit - nn_logit).abs(),
        lgb_xgb_product=lgb_logit * xgb_logit,
        lgb_xgb_gap=(lgb_logit - xgb_logit).abs(),
        lgb_nn_product=lgb_logit * nn_logit,
        lgb_nn_gap=(lgb_logit - nn_logit).abs(),
        xgb_nn_product=xgb_logit * nn_logit,
        xgb_nn_gap=(xgb_logit - nn_logit).abs(),
    )

    # Repeat only the logistic stacking fits, not the four base-model fits.
    # Fit the spline on the stacker's held-out predictions within the inner set.
    stacking = X_aug.skb.apply(
        StackingSplits(n_splits=STACK_SPLITS, n_repeats=STACK_REPEATS, random_state=42),
        y=y_val,
        no_wrap=True,
    )
    stack_eval = X_aug.to_numpy()
    contributions = []
    for inner_split in range(STACK_SPLITS * STACK_REPEATS):
        fold = stacking["folds"][inner_split]
        stack_y_fit = fold.get("y", y_val)
        stack_node = fold["X"].to_numpy().skb.apply(
            LogisticRegression(
                penalty="elasticnet",
                solver="saga",
                l1_ratio=0.3,
                C=0.5,
                max_iter=500,
                random_state=42,
            ),
            y=stack_y_fit,
        )
        p_stack = stack_node.skb.applied_estimator.predict_proba(stack_eval)[:, 1]
        contributions.append(p_stack * fold["weight"])

    stacked = X_aug[[]].assign(
        stack_probability=sum(contributions) / stacking["divisor"]
    )
    pred = stacked.skb.apply(
        MonotonicSplineCalibrator(n_knots=15, tail_shrink=0.01), y=y_val
    )

    # 4. Score mean outer-fold log loss; reverse sklearn's negative scorer sign.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="neg_log_loss"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {-variant_score}")
        print(f"Final Validation Performance: {-search.results_['mean_test_score'].iloc[0]:.5f}")
