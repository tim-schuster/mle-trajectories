import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.stats import skew
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from skrub import selectors as s


class GetXY(TransformerMixin, BaseEstimator):
    """Reserve part of each outer training fold for stopping and blending."""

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


class ClippedSimplexBlend(ClassifierMixin, BaseEstimator):
    """Fit the original joint weight and probability-clipping objective."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        probabilities = np.asarray(X, dtype=np.float64)

        def loss_func(params):
            weights, eps = params[:3], params[3]
            positive = np.clip(np.dot(probabilities, weights), eps, 1.0 - eps)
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


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the training CSV read; omit test.csv and submission output.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark raw Activity and keep every descriptor in source order.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Build both rounds of row statistics, preserving the original overwrites.
    descriptors = X.to_numpy(dtype=np.float32)
    X_stats = X.assign(
        row_mean=descriptors.skb.apply_func(np.mean, axis=1),
        row_std=descriptors.skb.apply_func(np.std, axis=1),
        row_min=descriptors.skb.apply_func(np.min, axis=1),
        row_max=descriptors.skb.apply_func(np.max, axis=1),
        row_sum=descriptors.skb.apply_func(np.sum, axis=1),
        row_nonzero_count=descriptors.skb.apply_func(np.count_nonzero, axis=1),
        row_skew=X.skew(axis=1).to_numpy(),
    )

    # The wide descriptor table yields 15 components under the original cap.
    # Fit SVD on each outer training fold, not on the full table before CV.
    n_components = 15
    svd_columns = [f"svd_{i}" for i in range(n_components)]
    svd_features = X.skb.apply(
        TruncatedSVD(n_components=n_components, random_state=42).set_output(
            transform="pandas"
        ),
        no_wrap=True,
    ).set_axis(svd_columns, axis=1)

    augmented = X_stats.skb.concat([svd_features], axis=1)
    numeric_values = augmented.skb.select(s.numeric()).to_numpy()
    features = augmented.assign(
        row_mean=numeric_values.skb.apply_func(np.nanmean, axis=1),
        row_std=numeric_values.skb.apply_func(np.nanstd, axis=1),
        row_skew=numeric_values.skb.apply_func(skew, axis=1, nan_policy="omit"),
        row_min=numeric_values.skb.apply_func(np.nanmin, axis=1),
        row_max=numeric_values.skb.apply_func(np.nanmax, axis=1),
        row_nonzero_count=(numeric_values != 0).sum(axis=1),
    )

    # 4. Fit the three boosters, isotonic calibrators, and final blend.
    # The original early-stopped, calibrated, and optimized weights on the rows
    # it scored. Use a stratified 80/20 split inside each outer training fold
    # for those steps, leaving the outer validation rows untouched.
    X_y = features.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)
    X_fit = X_y["X"]
    y_fit = X_y.get("y", y)
    X_val, y_val = X_y["X_val"], X_y["y_val"]
    X_eval = X_y["X_eval"]

    lgb_node = X_fit.skb.apply(
        lgb.LGBMClassifier(
            objective="binary",
            metric="binary_logloss",
            boosting_type="goss",
            learning_rate=0.03,
            num_leaves=31,
            max_depth=-1,
            feature_fraction=0.6,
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
            grow_policy="SymmetricTree",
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

    p_lgb = lgb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1]
    p_cb = cb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1]
    p_xgb = xgb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1]

    p_lgb_cal = p_lgb.skb.apply(
        IsotonicRegression(out_of_bounds="clip"), y=y_val, no_wrap=True
    )
    p_cb_cal = p_cb.skb.apply(
        IsotonicRegression(out_of_bounds="clip"), y=y_val, no_wrap=True
    )
    p_xgb_cal = p_xgb.skb.apply(
        IsotonicRegression(out_of_bounds="clip"), y=y_val, no_wrap=True
    )

    # The preliminary uncalibrated blend was never used in the reported score.
    probs = X_eval[[]].assign(lgb=p_lgb_cal, cb=p_cb_cal, xgb=p_xgb_cal)
    pred = probs.skb.apply(ClippedSimplexBlend(), y=y_val)

    # 5. Score — report positive mean fold log loss rather than the original
    # pooled OOF loss, which was computed on the rows used to fit the blend.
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
