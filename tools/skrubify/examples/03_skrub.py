import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split

EPS = 1e-15


class GetXY(TransformerMixin, BaseEstimator):
    """Split each outer training fold into fitting and validation rows."""

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y):
        return self

    def fit_transform(self, X, y):
        X_fit, X_val, y_fit, y_val = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state,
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
        return {
            "X": X,
            "X_val": None,
            "y": None,
            "y_val": None,
            "X_eval": X,
        }


class SimplexBlend(ClassifierMixin, BaseEstimator):
    """Optimize non-negative simplex weights minimizing log loss on held-out probs."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        oof_matrix = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)

        def ensemble_loss(weights):
            w = weights / np.sum(weights)
            return log_loss(y_arr, np.clip(oof_matrix @ w, EPS, 1.0 - EPS))

        n_models = oof_matrix.shape[1]
        res = minimize(
            ensemble_loss,
            np.ones(n_models) / n_models,
            method="SLSQP",
            bounds=[(0, 1)] * n_models,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        )
        self.weights_ = res.x / np.sum(res.x)
        return self

    def predict_proba(self, X):
        positive = np.clip(
            np.asarray(X, dtype=np.float64) @ self.weights_, EPS, 1.0 - EPS
        )
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the training CSV read; omit test.csv and submission output.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and keep all other columns as features.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Models and blend — the original used the scored outer validation rows for
    #    both early stopping and SLSQP weight optimization (leaky). Carve an inner
    #    80/20 split per outer fold with GetXY, keep every booster bare in the plan,
    #    pull held-out/test probabilities via .skb.applied_estimator, and fit only
    #    SimplexBlend on (X_val, y_val).
    X_y = X.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)
    X_fit = X_y["X"]
    y_fit = X_y.get("y", y)
    X_val = X_y["X_val"]
    y_val = X_y["y_val"]
    X_eval = X_y["X_eval"]

    lgb_node = X_fit.skb.apply(
        lgb.LGBMClassifier(
            n_estimators=1500, learning_rate=0.03, num_leaves=31,
            random_state=42, verbose=-1, n_jobs=-1,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": [(X_val, y_val)],
            "callbacks": [lgb.early_stopping(stopping_rounds=50, verbose=False)],
        },
    )
    xgb_node = X_fit.skb.apply(
        xgb.XGBClassifier(
            n_estimators=1500, learning_rate=0.03, max_depth=6,
            tree_method="hist", eval_metric="logloss",
            early_stopping_rounds=50, random_state=42,
        ),
        y=y_fit,
        fit_kwargs={"eval_set": [(X_val, y_val)], "verbose": False},
    )

    p_lgb = lgb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1]
    p_xgb = xgb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1]
    probs = X_eval[[]].assign(lgb=p_lgb, xgb=p_xgb)
    pred = probs.skb.apply(SimplexBlend(), y=y_val)

    # 4. Score — negate sklearn's neg_log_loss to report positive log loss.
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
