from itertools import combinations

import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split


def categorical_columns(X, numeric_columns):
    categorical = X.columns.difference(numeric_columns, sort=False)
    if len(categorical) == 0:
        counts = X[numeric_columns].nunique()
        categorical = counts.index[counts <= 20]
    return categorical


class TopNumericInteractions(TransformerMixin, BaseEstimator):
    """Learn the source columns for the original difference, product, and ratio features."""

    def fit(self, X, y):
        numeric = X.select_dtypes(include=[np.number]).columns
        numeric = numeric.difference(categorical_columns(X, numeric), sort=False)
        self.top_columns_ = []
        if len(numeric) >= 2:
            target = pd.Series(np.asarray(y).reshape(-1), index=X.index)
            correlations = X[numeric].corrwith(target).abs()
            self.top_columns_ = correlations.nlargest(min(5, len(numeric))).index.tolist()
        return self

    def transform(self, X):
        for f1, f2 in combinations(self.top_columns_, 2):
            X = X.assign(
                **{
                    f"{f1}_minus_{f2}": X[f1] - X[f2],
                    f"{f1}_mul_{f2}": X[f1] * X[f2],
                    f"{f1}_div_{f2}": X[f1] / (X[f2] + 1e-6),
                }
            )
        return X


class SmoothTargetEncoding(TransformerMixin, BaseEstimator):
    def __init__(self, smooth_weight=10.0):
        self.smooth_weight = smooth_weight

    def fit(self, X, y, *, base_columns):
        # The original identified categoricals before adding interactions.
        base = X[base_columns]
        numeric = base.select_dtypes(include=[np.number]).columns
        self.categorical_columns_ = categorical_columns(base, numeric)
        target = pd.Series(np.asarray(y).reshape(-1), index=X.index)
        self.global_mean_ = target.mean()
        self.mappings_ = {}
        self.drop_columns_ = []
        for col in self.categorical_columns_:
            grouped = target.groupby(X[col])
            counts = grouped.count()
            means = grouped.mean()
            self.mappings_[col] = (
                counts * means + self.smooth_weight * self.global_mean_
            ) / (counts + self.smooth_weight)
            if X[col].dtype == "object" or isinstance(X[col].dtype, pd.CategoricalDtype):
                self.drop_columns_.append(col)
        return self

    def fit_transform(self, X, y=None, *, base_columns):
        return self.fit(X, y, base_columns=base_columns).transform(X)

    def transform(self, X):
        encoded = {
            f"{col}_te": X[col].map(self.mappings_[col]).fillna(self.global_mean_)
            for col in self.categorical_columns_
        }
        return X.assign(**encoded).drop(columns=self.drop_columns_)


class GetXY(TransformerMixin, BaseEstimator):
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
            "X": X_fit, "X_val": X_val, "y": y_fit, "y_val": y_val, "X_eval": X_val,
        }

    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None, "X_eval": X}


class JointWeightClipBlend(ClassifierMixin, BaseEstimator):
    """Fit the final SLSQP simplex weights and probability clipping threshold."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        matrix = np.asarray(X, dtype=np.float64)
        target = np.asarray(y).reshape(-1)

        def loss(params):
            weights, eps = params[:3], params[3]
            return log_loss(target, np.clip(matrix @ weights, eps, 1.0 - eps))

        result = minimize(
            loss,
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1e-15],
            method="SLSQP",
            bounds=[(0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (1e-15, 1e-3)],
            constraints={"type": "eq", "fun": lambda p: np.sum(p[:3]) - 1.0},
            options={"maxiter": 500, "ftol": 1e-9},
        )
        self.weights_ = result.x[:3] / np.sum(result.x[:3])
        self.eps_ = result.x[3]
        return self

    def predict_proba(self, X):
        p = np.clip(
            np.asarray(X, dtype=np.float64) @ self.weights_,
            self.eps_,
            1.0 - self.eps_,
        )
        return np.column_stack((1.0 - p, p))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the training CSV read; omit test data and submission output.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark raw Activity and preserve all descriptor columns.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Engineer features, fit the three boosters, and calibrate and blend them.
    # The NumPy reductions use float32 as in the original; pandas skew uses the
    # uncast descriptors. SVD now fits per outer fold, not on the full table.
    mat = X.to_numpy(dtype=np.float32)
    X_stats = X.assign(
        row_mean=mat.skb.apply_func(np.mean, axis=1),
        row_std=mat.skb.apply_func(np.std, axis=1),
        row_min=mat.skb.apply_func(np.min, axis=1),
        row_max=mat.skb.apply_func(np.max, axis=1),
        row_sum=mat.skb.apply_func(np.sum, axis=1),
        row_nonzero_count=mat.skb.apply_func(np.count_nonzero, axis=1),
        row_skew=X.skew(axis=1),
    )
    # Use the original 15-component cap for the descriptor table at plan construction.
    svd = X.skb.apply(
        TruncatedSVD(n_components=15, random_state=42).set_output(transform="pandas"),
        no_wrap=True,
    ).set_axis([f"svd_{i}" for i in range(15)], axis=1)
    features = X_stats.skb.concat([svd], axis=1)

    # The original used scored rows for early stopping and calibration, then fit
    # blend weights on the same OOF predictions it scored. Use a stratified 20%
    # holdout within each outer training fold for all of those steps instead.
    X_y = features.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)
    X_fit = X_y["X"]
    y_fit = X_y.get("y", y)
    y_val = X_y["y_val"]

    # Fit the supervised feature steps on the inner fitting rows only. This also
    # keeps the interaction ranking and target-encoding prior off the held-out rows.
    interactions = X_fit.skb.apply(TopNumericInteractions(), y=y_fit, no_wrap=True)
    encoded = interactions.skb.apply(
        SmoothTargetEncoding(smooth_weight=10.0),
        y=y_fit,
        no_wrap=True,
        fit_transform_kwargs={"base_columns": X_fit.columns},
    )
    eval_interactions = interactions.skb.applied_estimator.transform(X_y["X_eval"])
    X_eval = encoded.skb.applied_estimator.transform(eval_interactions)
    X_val = skrub.eval_mode().skb.match({"fit": X_eval, "preview": X_eval}, default=None)

    lgb_node = encoded.skb.apply(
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
            random_state=42,
            verbose=-1,
            n_jobs=-1,
            n_estimators=1500,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": [(X_val, y_val)],
            "callbacks": [lgb.early_stopping(stopping_rounds=50, verbose=False)],
        },
    )
    cb_node = encoded.skb.apply(
        CatBoostClassifier(
            iterations=1500,
            learning_rate=0.03,
            depth=6,
            loss_function="Logloss",
            eval_metric="Logloss",
            rsm=0.6,
            subsample=0.8,
            l2_leaf_reg=3.0,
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
    xgb_node = encoded.skb.apply(
        xgb.XGBClassifier(
            n_estimators=1500,
            learning_rate=0.03,
            max_depth=6,
            grow_policy="depthwise",
            subsample=0.8,
            colsample_bytree=0.6,
            reg_alpha=0.1,
            reg_lambda=1.0,
            tree_method="hist",
            eval_metric="logloss",
            random_state=42,
            early_stopping_rounds=50,
        ),
        y=y_fit,
        fit_kwargs={"eval_set": [(X_val, y_val)], "verbose": False},
    )

    # Apply Platt scaling to each model's positive-class probability, then fit
    # a separate isotonic calibrator on each Platt-scaled output.
    raw_lgb = X_eval[[]].assign(p=lgb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1])
    raw_cb = X_eval[[]].assign(p=cb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1])
    raw_xgb = X_eval[[]].assign(p=xgb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1])

    platt_lgb = raw_lgb.skb.apply(
        LogisticRegression(C=1.0, solver="lbfgs", random_state=42), y=y_val
    )
    platt_cb = raw_cb.skb.apply(
        LogisticRegression(C=1.0, solver="lbfgs", random_state=42), y=y_val
    )
    platt_xgb = raw_xgb.skb.apply(
        LogisticRegression(C=1.0, solver="lbfgs", random_state=42), y=y_val
    )

    p_lgb = platt_lgb.skb.applied_estimator.predict_proba(raw_lgb)[:, 1]
    p_cb = platt_cb.skb.applied_estimator.predict_proba(raw_cb)[:, 1]
    p_xgb = platt_xgb.skb.applied_estimator.predict_proba(raw_xgb)[:, 1]
    cal_lgb = p_lgb.skb.apply(IsotonicRegression(out_of_bounds="clip"), y=y_val, no_wrap=True)
    cal_cb = p_cb.skb.apply(IsotonicRegression(out_of_bounds="clip"), y=y_val, no_wrap=True)
    cal_xgb = p_xgb.skb.apply(IsotonicRegression(out_of_bounds="clip"), y=y_val, no_wrap=True)

    # The preliminary Powell blend never fed the reported score. Keep only the
    # final blend of isotonic-calibrated probabilities.
    probs = X_eval[[]].assign(lgb=cal_lgb, cb=cal_cb, xgb=cal_xgb)
    pred = probs.skb.apply(JointWeightClipBlend(), y=y_val)

    # 4. Score the five outer folds and report positive log loss.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="neg_log_loss"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {-search.results_['mean_test_score'].iloc[0]}")
