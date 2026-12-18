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
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import QuantileTransformer, StandardScaler


class NeighborLookup(TransformerMixin, BaseEstimator):
    """Fit the neighbor index and return distances and reference centroids."""

    def fit(self, X, y=None):
        self.reference_ = X
        self.neighbors_ = NearestNeighbors(
            n_neighbors=16, metric="euclidean", n_jobs=-1
        ).fit(X)
        return self

    def _query(self, X, *, training):
        distances, indices = self.neighbors_.kneighbors(
            X, n_neighbors=16 if training else 15
        )
        if training:
            # Match the original: discard the first result, even for tied rows.
            distances = distances[:, 1:]
            indices = indices[:, 1:]
        return {
            "distances": distances,
            "centroid_5": np.mean(self.reference_[indices[:, :5]], axis=1),
            "centroid_15": np.mean(self.reference_[indices[:, :15]], axis=1),
        }

    def fit_transform(self, X, y=None):
        return self.fit(X, y)._query(X, training=True)

    def transform(self, X):
        return self._query(X, training=False)


def append_neighbor_features(frame, scaled, distances, centroid, sample_norm, k):
    """Build recorded feature nodes for one neighborhood size."""
    prefix = f"knn_{k}_"
    local_distances = distances[:, :k]
    displacement = scaled - centroid
    centroid_norm = centroid.skb.apply_func(np.linalg.norm, axis=1)
    dot_product = (scaled * centroid).sum(axis=1)
    return frame.assign(
        **{
            f"{prefix}mean_dist": local_distances.mean(axis=1),
            f"{prefix}min_dist": local_distances.min(axis=1),
            f"{prefix}max_dist": local_distances.max(axis=1),
            f"{prefix}dist_ratio": (
                local_distances[:, -1] / (local_distances[:, 0] + 1e-8)
            ),
            f"{prefix}centroid_dist": displacement.skb.apply_func(
                np.linalg.norm, axis=1
            ),
            f"{prefix}centroid_cosine": (
                dot_product / (sample_norm * centroid_norm + 1e-8)
            ),
        }
    )


class GetXY(TransformerMixin, BaseEstimator):
    """Reserve an inner validation set from each outer fold's training rows."""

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
            "X": X_fit,
            "X_val": X_val,
            "y": y_fit,
            "y_val": y_val,
            "X_eval": X_val,
        }

    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None, "X_eval": X}


class ClippedSimplexBlend(ClassifierMixin, BaseEstimator):
    """Fit the original joint SLSQP optimization of weights and clipping."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        matrix = np.asarray(X, dtype=np.float64)

        def loss_func(params):
            eps = params[3]
            positive = np.clip(np.dot(matrix, params[:3]), eps, 1.0 - eps)
            return log_loss(y, positive)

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
        positive = np.clip(
            np.dot(np.asarray(X, dtype=np.float64), self.weights_),
            self.eps_,
            1.0 - self.eps_,
        )
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the training read; omit test prediction and submission.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — preserve the raw target and the original five folds.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Features and models — fit learned feature steps on each outer training
    #    fold, rather than on the full table as in the original.
    descriptors = X.to_numpy(dtype=np.float32)
    # QuantileTransformer caps this at the number of rows it is fitted on.
    ranks = descriptors.skb.apply(
        QuantileTransformer(
            n_quantiles=1000, output_distribution="uniform", random_state=42
        ),
        no_wrap=True,
    )
    q25 = ranks.skb.apply_func(np.percentile, 25, axis=1)
    q50 = ranks.skb.apply_func(np.percentile, 50, axis=1)
    q75 = ranks.skb.apply_func(np.percentile, 75, axis=1)
    stats = X[[]].assign(
        row_mean=ranks.mean(axis=1),
        row_std=ranks.std(axis=1),
        row_skew=ranks.skb.apply_func(skew, axis=1),
        row_q25=q25,
        row_median=q50,
        row_q75=q75,
        row_iqr=q75 - q25,
        row_min=ranks.min(axis=1),
        row_max=ranks.max(axis=1),
    )

    scaled = descriptors.skb.apply(StandardScaler(), no_wrap=True)
    neighbors = scaled.skb.apply(NeighborLookup(), no_wrap=True)
    distances = neighbors["distances"]
    sample_norm = scaled.skb.apply_func(np.linalg.norm, axis=1)
    geometry = append_neighbor_features(
        X[[]], scaled, distances, neighbors["centroid_5"], sample_norm, 5
    )
    geometry = append_neighbor_features(
        geometry, scaled, distances, neighbors["centroid_15"], sample_norm, 15
    )

    # Use the original 15-component cap for the wide molecular descriptor table.
    latent = scaled.skb.apply(
        TruncatedSVD(n_components=15, random_state=42), no_wrap=True
    )
    svd_features = latent.skb.apply_func(pd.DataFrame, index=X.index).add_prefix(
        "svd_"
    )
    features = X.skb.concat([stats, geometry, svd_features], axis=1)

    # The original used scored rows for early stopping and fitted isotonic
    # calibration and blend weights on the same OOF rows it scored. Use one
    # shared inner split instead, leaving each outer validation fold untouched.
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

    # Match the original float64 OOF buffers before isotonic calibration.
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
    pred = probs.skb.apply(ClippedSimplexBlend(), y=y_val)

    # 4. Score — report the mean outer-fold log loss with its original sign.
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
