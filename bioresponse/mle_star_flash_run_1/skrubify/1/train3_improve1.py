import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split


class GetXY(TransformerMixin, BaseEstimator):
    """Reserve part of each outer fold's training rows for stopping and blending."""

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
        return {
            "X": X_fit,
            "X_val": X_val,
            "y": y_fit,
            "y_val": y_val,
            "X_eval": X_val,
        }

    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None, "X_eval": X}


class ClippedProbabilityBlend(ClassifierMixin, BaseEstimator):
    """Learn the original three blend weights and clipping threshold."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        # The original OOF arrays stored all three model outputs as float64.
        matrix = np.asarray(X, dtype=np.float64)

        def loss_func(params):
            weights = params[:3]
            eps = params[3]
            weights = weights / (np.sum(weights) + 1e-12)
            positive = np.dot(matrix, weights)
            return log_loss(y, np.clip(positive, eps, 1.0 - eps))

        result = minimize(
            loss_func,
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.005],
            method="SLSQP",
            bounds=[(0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (1e-6, 0.05)],
            constraints={"type": "eq", "fun": lambda p: np.sum(p[:3]) - 1.0},
            options={"maxiter": 500, "ftol": 1e-9},
        )
        self.weights_ = result.x[:3] / np.sum(result.x[:3])
        self.eps_ = result.x[3]
        return self

    def predict_proba(self, X):
        positive = np.dot(np.asarray(X, dtype=np.float64), self.weights_)
        positive = np.clip(positive, self.eps_, 1.0 - self.eps_)
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


with skrub.config_context(eager_data_ops=False):
    # 1. Load data lazily. Omit test-set inference and submission output.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw Activity target and retain the original five outer folds.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Keep the original feature order: inputs, six float32-based row
    #    summaries, then 20 SVD components. Fit SVD per outer training fold
    #    rather than on the full table, so scored rows cannot influence it.
    mat = X.to_numpy(dtype=np.float32)
    row_stats = X[[]].assign(
        row_mean=mat.skb.apply_func(np.mean, axis=1),
        row_std=mat.skb.apply_func(np.std, axis=1),
        row_min=mat.skb.apply_func(np.min, axis=1),
        row_max=mat.skb.apply_func(np.max, axis=1),
        row_sum=mat.skb.apply_func(np.sum, axis=1),
        row_nonzero_count=mat.skb.apply_func(np.count_nonzero, axis=1),
    )

    n_components = 20
    svd = TruncatedSVD(n_components=n_components, random_state=42).set_output(
        transform="pandas"
    )
    components = X.skb.apply(svd).set_axis(
        [f"svd_{i}" for i in range(n_components)], axis=1
    )
    features = X.skb.concat([row_stats, components], axis=1)

    #    The original used the scored rows for both early stopping and blend
    #    optimization. Use one shared stratified 80/20 split of each outer
    #    training fold instead, fitting each booster once per outer fold.
    X_y = features.skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
    )
    X_fit = X_y["X"]
    y_fit = X_y.get("y", y)
    X_val, y_val = X_y["X_val"], X_y["y_val"]
    X_eval = X_y["X_eval"]

    lgb_node = X_fit.skb.apply(
        lgb.LGBMClassifier(
            objective="binary",
            metric="binary_logloss",
            boosting_type="gbdt",
            learning_rate=0.03,
            num_leaves=31,
            max_depth=6,
            feature_fraction=0.6,
            bagging_fraction=0.8,
            bagging_freq=1,
            lambda_l1=0.1,
            lambda_l2=1.0,
            random_state=42,
            verbose=-1,
            n_jobs=-1,
            n_estimators=1200,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": [(X_val, y_val)],
            "callbacks": [lgb.early_stopping(stopping_rounds=50, verbose=False)],
        },
    )

    xgb_node = X_fit.skb.apply(
        xgb.XGBClassifier(
            n_estimators=1200,
            learning_rate=0.03,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.6,
            reg_alpha=0.1,
            reg_lambda=1.0,
            tree_method="hist",
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
            early_stopping_rounds=50,
        ),
        y=y_fit,
        fit_kwargs={"eval_set": [(X_val, y_val)], "verbose": False},
    )

    cb_node = X_fit.skb.apply(
        CatBoostClassifier(
            iterations=1200,
            learning_rate=0.03,
            depth=5,
            loss_function="Logloss",
            eval_metric="Logloss",
            rsm=0.6,
            subsample=0.8,
            l2_leaf_reg=3.0,
            random_seed=42,
            verbose=False,
            thread_count=-1,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": (X_val, y_val),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )

    probabilities = X_eval[[]].assign(
        lgb=lgb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1],
        xgb=xgb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1],
        cb=cb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1],
    )
    pred = probabilities.skb.apply(ClippedProbabilityBlend(), y=y_val)

    # 4. Score on the five outer folds. Report positive mean fold log loss
    #    rather than the original pooled log loss on the blend's fitting rows.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="neg_log_loss"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(
            f"Final Validation Performance: "
            f"{-search.results_['mean_test_score'].iloc[0]}"
        )
