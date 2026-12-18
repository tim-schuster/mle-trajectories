import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import QuantileTransformer


class NeighborDistances(TransformerMixin, BaseEstimator):
    """Fit the neighbor index and exclude the first distance on training rows."""

    def __init__(self, max_k=30):
        self.max_k = max_k

    def fit(self, X, y=None):
        self.nn_ = NearestNeighbors(
            n_neighbors=self.max_k + 1, metric="euclidean", n_jobs=-1
        ).fit(X)
        return self

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self.nn_.kneighbors(X, return_distance=True)[0][:, 1:]

    def transform(self, X):
        return self.nn_.kneighbors(
            X, n_neighbors=self.max_k, return_distance=True
        )[0]


class GetXY(TransformerMixin, BaseEstimator):
    """Reserve fold-training rows for early stopping, calibration, and blending."""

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


class ClippedSimplexBlend(ClassifierMixin, BaseEstimator):
    """Learn the three blend weights and the probability clipping threshold."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        matrix = np.asarray(X, dtype=np.float64)

        def loss_func(params):
            eps = params[3]
            return log_loss(y, np.clip(np.dot(matrix, params[:3]), eps, 1.0 - eps))

        result = minimize(
            loss_func,
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1e-15],
            method="SLSQP",
            bounds=[(0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (1e-15, 1e-3)],
            constraints={"type": "eq", "fun": lambda p: np.sum(p[:3]) - 1.0},
            options={"maxiter": 500, "ftol": 1e-9},
        )
        weights = result.x[:3]
        self.weights_ = weights / np.sum(weights)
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
    # 1. Load Data — record the training CSV read; omit test predictions and submission.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark raw Activity and retain all original descriptor columns.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Features and models — fit quantiles, PCA, and the neighbor index on
    # each outer fold's training rows, not on the full table as in the original.
    # Use the original 1,000-quantile cap (sklearn clamps it to the fit row
    # count) and the 15-component cap for this wide descriptor matrix.
    q = X.skb.apply(
        QuantileTransformer(
            output_distribution="uniform", random_state=42, n_quantiles=1000
        ),
        no_wrap=True,
    ).astype(np.float32)

    row_mass = q.skb.apply_func(np.sum, axis=1, keepdims=True)
    p = q / (row_mass + 1e-12)
    entropy = -(p * (p + 1e-12).skb.apply_func(np.log)).skb.apply_func(
        np.sum, axis=1
    )
    features = X.assign(
        q_row_mean=q.skb.apply_func(np.mean, axis=1),
        q_row_std=q.skb.apply_func(np.std, axis=1),
        q_row_min=q.skb.apply_func(np.min, axis=1),
        q_row_max=q.skb.apply_func(np.max, axis=1),
        q_row_skew=q.skb.apply_func(pd.DataFrame).skew(axis=1).to_numpy(),
        q_row_l2_norm=q.skb.apply_func(np.linalg.norm, axis=1),
        q_tail_gt_90=(q > 0.90).skb.apply_func(np.mean, axis=1),
        q_tail_gt_95=(q > 0.95).skb.apply_func(np.mean, axis=1),
        q_tail_lt_10=(q < 0.10).skb.apply_func(np.mean, axis=1),
        q_tail_lt_05=(q < 0.05).skb.apply_func(np.mean, axis=1),
        q_row_entropy=entropy,
    )

    q_pca = q.skb.apply(PCA(n_components=15, random_state=42), no_wrap=True)
    distances = q_pca.skb.apply(NeighborDistances(max_k=30), no_wrap=True)
    dist_5 = distances[:, :5]
    dist_15 = distances[:, :15]
    dist_30 = distances[:, :30]

    mean_5 = dist_5.skb.apply_func(np.mean, axis=1)
    std_5 = dist_5.skb.apply_func(np.std, axis=1)
    mean_15 = dist_15.skb.apply_func(np.mean, axis=1)
    std_15 = dist_15.skb.apply_func(np.std, axis=1)
    mean_30 = dist_30.skb.apply_func(np.mean, axis=1)
    std_30 = dist_30.skb.apply_func(np.std, axis=1)
    features = features.assign(
        knn_5_dist_mean=mean_5,
        knn_5_dist_std=std_5,
        knn_5_dist_dispersion=std_5 / (mean_5 + 1e-8),
        knn_15_dist_mean=mean_15,
        knn_15_dist_std=std_15,
        knn_15_dist_dispersion=std_15 / (mean_15 + 1e-8),
        knn_30_dist_mean=mean_30,
        knn_30_dist_std=std_30,
        knn_30_dist_dispersion=std_30 / (mean_30 + 1e-8),
    )

    # The original early-stopped on the scored folds and calibrated and blended
    # on the same OOF labels it scored. Use an inner stratified 80/20 split
    # instead, so the outer validation rows are used only for scoring.
    X_y = features.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)
    X_fit = X_y["X"]
    y_fit = X_y.get("y", y)
    X_val = X_y["X_val"]
    y_val = X_y["y_val"]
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

    # Match the original float64 OOF buffers before fitting each calibrator.
    p_lgb = lgb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1].astype(np.float64)
    p_cb = cb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1].astype(np.float64)
    p_xgb = xgb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1].astype(np.float64)
    p_lgb_cal = p_lgb.skb.apply(IsotonicRegression(out_of_bounds="clip"), y=y_val)
    p_cb_cal = p_cb.skb.apply(IsotonicRegression(out_of_bounds="clip"), y=y_val)
    p_xgb_cal = p_xgb.skb.apply(IsotonicRegression(out_of_bounds="clip"), y=y_val)

    probs = X_eval[[]].assign(lgb=p_lgb_cal, cb=p_cb_cal, xgb=p_xgb_cal)
    pred = probs.skb.apply(ClippedSimplexBlend(), y=y_val)

    # 4. Score — report positive log loss, averaged across the five outer folds
    # rather than pooled over the original, leaky OOF predictions.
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
