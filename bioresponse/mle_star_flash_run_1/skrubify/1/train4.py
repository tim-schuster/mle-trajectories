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
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split


class DescriptorSVD(TransformerMixin, BaseEstimator):
    """Fit the descriptor projection and retain its named output columns."""

    def __init__(self, max_components=15, random_state=42):
        self.max_components = max_components
        self.random_state = random_state

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        n_components = min(self.max_components, X.shape[1])
        self.svd_ = TruncatedSVD(
            n_components=n_components, random_state=self.random_state
        )
        values = self.svd_.fit_transform(X)
        self.columns_ = pd.RangeIndex(n_components).astype(str).map("svd_{}".format)
        return pd.DataFrame(values, index=X.index, columns=self.columns_)

    def transform(self, X):
        return pd.DataFrame(
            self.svd_.transform(X), index=X.index, columns=self.columns_
        )


class GetXY(TransformerMixin, BaseEstimator):
    """Reserve an inner hold-out for early stopping, calibration, and blending."""

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y):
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


class ClippedSimplexBlend(ClassifierMixin, BaseEstimator):
    """Optimize the three blend weights and the clipping threshold jointly."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        matrix = np.asarray(X, dtype=np.float64)

        def loss_func(params):
            eps = params[3]
            positive = np.clip(np.dot(matrix, params[:3]), eps, 1.0 - eps)
            return log_loss(y, positive)

        result = minimize(
            loss_func,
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
        positive = np.clip(
            np.dot(np.asarray(X, dtype=np.float64), self.weights_),
            self.eps_,
            1.0 - self.eps_,
        )
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def record_boosters(seed, X_fit, y_fit, X_val, y_val):
    """Record the three booster nodes for one of the original model seeds."""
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
            n_estimators=1500,
            random_state=seed,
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
    return lgb_node, cb_node, xgb_node


def record_seed_average(node_42, node_2024, X_eval):
    p42 = node_42.skb.applied_estimator.predict_proba(X_eval)[:, 1]
    p2024 = node_2024.skb.applied_estimator.predict_proba(X_eval)[:, 1]
    # The original divided each prediction in its native dtype, then added
    # the two contributions to a float64 accumulator.
    return (p42 / 2).astype(np.float64) + (p2024 / 2).astype(np.float64)


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the training read; omit test prediction and submission.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and all original descriptor columns.
    #    The two model seeds are averaged within each fold, not used as CV seeds.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Feature engineering and models. Keep the original float32 NumPy
    #    reductions and compute pandas skew separately on the uncast frame.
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

    # Fit SVD on each outer fold's training rows, not on the full table.
    svd = X.skb.apply(DescriptorSVD(max_components=15, random_state=42))
    features = X.skb.concat([stats, svd], axis=1)

    # The original early-stopped on scored rows and fitted the calibrators and
    # blend on the same OOF predictions it scored. Use a stratified 20% inner
    # hold-out instead, leaving the outer validation rows untouched.
    X_y = features.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)
    X_fit = X_y["X"]
    y_fit = X_y.get("y", y)
    X_val, y_val, X_eval = X_y["X_val"], X_y["y_val"], X_y["X_eval"]

    # ExtraTrees and the calibrated MLP never enter the scored blend.
    lgb_42, cb_42, xgb_42 = record_boosters(42, X_fit, y_fit, X_val, y_val)
    lgb_2024, cb_2024, xgb_2024 = record_boosters(2024, X_fit, y_fit, X_val, y_val)

    p_lgb = record_seed_average(lgb_42, lgb_2024, X_eval)
    p_cb = record_seed_average(cb_42, cb_2024, X_eval)
    p_xgb = record_seed_average(xgb_42, xgb_2024, X_eval)

    p_lgb_cal = p_lgb.skb.apply(
        IsotonicRegression(out_of_bounds="clip"), y=y_val, no_wrap=True
    )
    p_cb_cal = p_cb.skb.apply(
        IsotonicRegression(out_of_bounds="clip"), y=y_val, no_wrap=True
    )
    p_xgb_cal = p_xgb.skb.apply(
        IsotonicRegression(out_of_bounds="clip"), y=y_val, no_wrap=True
    )
    probs = X_eval[[]].assign(lgb=p_lgb_cal, cb=p_cb_cal, xgb=p_xgb_cal)
    pred = probs.skb.apply(ClippedSimplexBlend(), y=y_val)

    # 4. Score — report positive mean fold log loss. The original pooled its
    #    OOF predictions into one log loss; grid search averages the five folds.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="neg_log_loss"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {-search.results_['mean_test_score'].iloc[0]}")
