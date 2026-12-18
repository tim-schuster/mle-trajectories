import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.stats import skew
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.decomposition import FastICA, PCA, TruncatedSVD
from sklearn.feature_selection import VarianceThreshold
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler


class GetXY(TransformerMixin, BaseEstimator):
    """Reserve a stratified hold-out from the current outer training fold."""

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
    """Fit the original SLSQP weights and clipping threshold."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        probabilities = np.asarray(X, dtype=np.float64)

        def loss_func(params):
            weights, eps = params[:3], params[3]
            positive = np.dot(probabilities, weights)
            return log_loss(y, np.clip(positive, eps, 1.0 - eps))

        result = minimize(
            loss_func,
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1e-15],
            method="SLSQP",
            bounds=[(0.0, 1.0)] * 3 + [(1e-15, 1e-3)],
            constraints={"type": "eq", "fun": lambda p: np.sum(p[:3]) - 1.0},
            options={"maxiter": 500, "ftol": 1e-9},
        )
        weights = result.x[:3]
        self.weights_ = weights / np.sum(weights)
        self.eps_ = result.x[3]
        return self

    def predict_proba(self, X):
        positive = np.dot(np.asarray(X, dtype=np.float64), self.weights_)
        positive = np.clip(positive, self.eps_, 1.0 - self.eps_)
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


N_COMPONENTS = 6
SVD_COLUMNS = [f"svd_comp_{i}" for i in range(N_COMPONENTS)]
PCA_COLUMNS = [f"pca_comp_{i}" for i in range(N_COMPONENTS)]
ICA_COLUMNS = [f"ica_comp_{i}" for i in range(N_COMPONENTS)]


with skrub.config_context(eager_data_ops=False):
    # 1. Load data lazily. Test-set processing and submission output are omitted.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original five stratified folds.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Record each row statistic with the original NumPy/SciPy semantics.
    values = X.to_numpy()
    row_stats = X[[]].assign(
        row_mean=values.skb.apply_func(np.mean, axis=1),
        row_std=values.skb.apply_func(np.std, axis=1),
        row_median=values.skb.apply_func(np.median, axis=1),
        row_l1_norm=values.skb.apply_func(np.linalg.norm, ord=1, axis=1),
        row_l2_norm=values.skb.apply_func(np.linalg.norm, ord=2, axis=1),
        row_nonzero_count=values.skb.apply_func(np.count_nonzero, axis=1),
        row_skew=values.skb.apply_func(skew, axis=1, nan_policy="omit"),
    )
    row_stats = row_stats.assign(row_skew=row_stats["row_skew"].fillna(0.0))

    # The original fitted these transformations before splitting. Fit them on
    # each outer training fold instead, preserving feature names and block order.
    scaled = X.skb.apply(
        StandardScaler().set_output(transform="pandas"), no_wrap=True
    )
    svd_features = scaled.skb.apply(
        TruncatedSVD(n_components=N_COMPONENTS, random_state=42).set_output(
            transform="pandas"
        ),
        no_wrap=True,
    ).set_axis(SVD_COLUMNS, axis=1)
    pca_features = scaled.skb.apply(
        PCA(n_components=N_COMPONENTS, random_state=42).set_output(
            transform="pandas"
        ),
        no_wrap=True,
    ).set_axis(PCA_COLUMNS, axis=1)
    ica_features = scaled.skb.apply(
        FastICA(
            n_components=N_COMPONENTS, random_state=42, max_iter=500
        ).set_output(transform="pandas"),
        no_wrap=True,
    ).set_axis(ICA_COLUMNS, axis=1)

    combined = X.skb.concat(
        [row_stats, svd_features, pca_features, ica_features], axis=1
    )
    features = combined.skb.apply(
        VarianceThreshold(threshold=1e-4).set_output(transform="pandas"),
        no_wrap=True,
    )

    # The original used scored rows for early stopping and then fit calibration
    # and blend parameters on the same OOF predictions it scored. Use a shared
    # stratified 20% split inside each outer training fold for those steps instead.
    X_y = features.skb.apply(GetXY(), y=y, no_wrap=True)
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
    cb_node = X_fit.skb.apply(
        CatBoostClassifier(
            iterations=1500,
            learning_rate=0.03,
            depth=6,
            loss_function="Logloss",
            eval_metric="Logloss",
            rsm=0.6,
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
            random_state=42,
            early_stopping_rounds=50,
        ),
        y=y_fit,
        fit_kwargs={"eval_set": [(X_val, y_val)], "verbose": False},
    )

    # Match the float64 storage of the original OOF probability arrays.
    p_lgb = lgb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1].astype(
        np.float64
    )
    p_cb = cb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1].astype(
        np.float64
    )
    p_xgb = xgb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1].astype(
        np.float64
    )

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
    pred = probs.skb.apply(ClippedProbabilityBlend(), y=y_val)

    # 4. Score mean outer-fold log loss rather than pooling the leaky OOF fit.
    # Negate sklearn's scorer to report positive log loss as in the original.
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
