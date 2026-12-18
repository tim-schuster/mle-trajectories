import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.stats import skew
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import RobustScaler


class GetXY(TransformerMixin, BaseEstimator):
    """Hold out rows from the outer training fold for stopping and blending."""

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
        return {
            "X": X,
            "X_val": None,
            "y": None,
            "y_val": None,
            "X_eval": X,
        }


class JointClippedBlend(ClassifierMixin, BaseEstimator):
    """Fit the original three simplex weights and clipping threshold."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        matrix = np.asarray(X, dtype=np.float64)

        def loss_func(params):
            positive = np.dot(matrix, params[:3])
            eps = params[3]
            return log_loss(y, np.clip(positive, eps, 1.0 - eps))

        opt_res = minimize(
            loss_func,
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1e-15],
            method="SLSQP",
            bounds=[(0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (1e-15, 1e-3)],
            constraints={"type": "eq", "fun": lambda p: np.sum(p[:3]) - 1.0},
            options={"maxiter": 500, "ftol": 1e-9},
        )
        weights = opt_res.x[:3]
        self.weights_ = weights / np.sum(weights)
        self.eps_ = opt_res.x[3]
        return self

    def predict_proba(self, X):
        matrix = np.asarray(X, dtype=np.float64)
        positive = np.clip(
            np.dot(matrix, self.weights_), self.eps_, 1.0 - self.eps_
        )
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record only the training read; omit test predictions and
    #    submission output because they do not contribute to validation.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and retain the original five folds.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Features and models — fit the scaler, SVD, and KMeans within each
    #    outer fold instead of fitting them on all rows before splitting.
    scaled = X.to_numpy(dtype=np.float32).skb.apply(RobustScaler(), no_wrap=True)
    num_cols = scaled.shape[1]
    high_act = (scaled > 2.0).skb.apply_func(np.sum, axis=1)
    suppressed = (scaled < -2.0).skb.apply_func(np.sum, axis=1)
    p10 = scaled.skb.apply_func(np.percentile, 10, axis=1)
    p25 = scaled.skb.apply_func(np.percentile, 25, axis=1)
    p50 = scaled.skb.apply_func(np.percentile, 50, axis=1)
    p75 = scaled.skb.apply_func(np.percentile, 75, axis=1)
    p90 = scaled.skb.apply_func(np.percentile, 90, axis=1)

    with_stats = X.assign(
        row_std_mean=scaled.skb.apply_func(np.mean, axis=1),
        row_std_std=scaled.skb.apply_func(np.std, axis=1),
        row_l1_norm=scaled.skb.apply_func(np.linalg.norm, ord=1, axis=1),
        row_l2_norm=scaled.skb.apply_func(np.linalg.norm, ord=2, axis=1),
        row_high_act_count=high_act,
        row_high_act_ratio=high_act / num_cols,
        row_suppressed_count=suppressed,
        row_suppressed_ratio=suppressed / num_cols,
        row_p10=p10,
        row_p25=p25,
        row_median=p50,
        row_p75=p75,
        row_p90=p90,
        row_iqr=p75 - p25,
        row_skew=scaled.skb.apply_func(skew, axis=1),
    )

    # The Activity descriptor table is expected to have at least 15 features,
    # so the original min(15, n_features) and min(8, n_features) caps are 15 and 8.
    svd_features = scaled.skb.apply(
        TruncatedSVD(n_components=15, random_state=42), no_wrap=True
    ).skb.apply_func(
        pd.DataFrame, index=X.index, columns=[f"svd_{i}" for i in range(15)]
    )
    cluster_features = scaled.skb.apply(
        MiniBatchKMeans(n_clusters=8, batch_size=1024, random_state=42),
        no_wrap=True,
    ).skb.apply_func(
        pd.DataFrame, index=X.index, columns=[f"kmeans_dist_{i}" for i in range(8)]
    )
    features = with_stats.skb.concat([svd_features, cluster_features], axis=1)

    # The original stopped on the scored rows and fitted calibration and blend
    # weights on the same OOF predictions it scored. Use an inner stratified
    # 80/20 split so none of these fits sees the outer scored rows.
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

    # Preserve the float64 inputs supplied by the original OOF buffers.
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
    pred = probs.skb.apply(JointClippedBlend(), y=y_val)

    # 4. Score — report mean outer-fold log loss, not the original pooled
    #    in-sample blend loss. Negate sklearn's scorer for the final printout.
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
