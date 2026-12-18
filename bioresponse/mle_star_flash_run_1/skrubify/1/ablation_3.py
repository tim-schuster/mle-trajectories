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
    """Look up neighbors in the scaled outer-training reference table."""

    def __init__(self, max_k=15):
        self.max_k = max_k

    def fit(self, X, y=None):
        self.reference_ = X
        self.neighbors_ = NearestNeighbors(
            n_neighbors=self.max_k + 1,
            metric="euclidean",
            n_jobs=-1,
        ).fit(X)
        return self

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        distances, indices = self.neighbors_.kneighbors(
            X, n_neighbors=self.max_k + 1
        )
        # Preserve the original's first-result exclusion on a self-query.
        return self._pack(distances[:, 1:], indices[:, 1:])

    def transform(self, X):
        # Scored rows are not in the fitted reference; keep the closest result.
        distances, indices = self.neighbors_.kneighbors(X, n_neighbors=self.max_k)
        return self._pack(distances, indices)

    def _pack(self, distances, indices):
        return {
            "distances": distances,
            "indices": indices,
            "reference": self.reference_,
        }


def add_knn_features(frame, scaled, sample_norm, lookup, k):
    """Build recorded arithmetic nodes for one neighborhood size."""
    sub_dists = lookup["distances"][:, :k]
    neighbor_indices = lookup["indices"][:, :k]
    centroids = lookup["reference"][neighbor_indices].mean(axis=1)
    centroid_norm = centroids.skb.apply_func(np.linalg.norm, axis=1)
    dot_product = (scaled * centroids).sum(axis=1)

    return frame.assign(
        **{
            f"knn_{k}_mean_dist": sub_dists.mean(axis=1),
            f"knn_{k}_min_dist": sub_dists.min(axis=1),
            f"knn_{k}_max_dist": sub_dists.max(axis=1),
            f"knn_{k}_dist_ratio": sub_dists[:, -1] / (sub_dists[:, 0] + 1e-8),
            f"knn_{k}_centroid_dist": (scaled - centroids).skb.apply_func(
                np.linalg.norm, axis=1
            ),
            f"knn_{k}_centroid_cosine": dot_product
            / (sample_norm * centroid_norm + 1e-8),
        }
    )


class GetXY(TransformerMixin, BaseEstimator):
    """Reserve an inner validation set from each outer training fold."""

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
    """Fit the original SLSQP blend weights and clipping epsilon."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        probabilities = np.asarray(X, dtype=np.float64)

        def loss(params):
            weights, eps = params[:3], params[3]
            positive = np.clip(np.dot(probabilities, weights), eps, 1.0 - eps)
            return log_loss(y, positive)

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
        positive = np.clip(
            np.dot(np.asarray(X, dtype=np.float64), self.weights_),
            self.eps_,
            1.0 - self.eps_,
        )
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


# The descriptor table has at least 15 raw features, so the original cap is 15.
N_SVD_COMPONENTS = 15
SVD_COLUMNS = [f"scaled_svd_{i}" for i in range(N_SVD_COMPONENTS)]


with skrub.config_context(eager_data_ops=False):
    # 1. Load data with a recorded CSV read.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and descriptors. All five ablations use the
    #    original stratified five-fold splitter.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Fit feature blocks on the outer training rows, not the full table.
    raw_float32 = X.to_numpy(dtype=np.float32)
    empty = X[[]]

    # QuantileTransformer caps n_quantiles at its fit row count.
    ranks = raw_float32.skb.apply(
        QuantileTransformer(
            n_quantiles=1000,
            output_distribution="uniform",
            random_state=42,
        ),
        no_wrap=True,
    )
    quartiles = ranks.skb.apply_func(np.percentile, [25, 50, 75], axis=1)
    q25, q50, q75 = quartiles[0], quartiles[1], quartiles[2]
    quantile_stats = empty.assign(
        qrow_mean=ranks.mean(axis=1),
        qrow_std=ranks.std(axis=1),
        qrow_skew=ranks.skb.apply_func(skew, axis=1),
        qrow_q25=q25,
        qrow_median=q50,
        qrow_q75=q75,
        qrow_iqr=q75 - q25,
        qrow_min=ranks.min(axis=1),
        qrow_max=ranks.max(axis=1),
    )

    scaled = raw_float32.skb.apply(StandardScaler(), no_wrap=True)
    lookup = scaled.skb.apply(NeighborLookup(max_k=15), no_wrap=True)
    sample_norm = scaled.skb.apply_func(np.linalg.norm, axis=1)
    knn_features = add_knn_features(empty, scaled, sample_norm, lookup, k=5)
    knn_features = add_knn_features(
        knn_features, scaled, sample_norm, lookup, k=15
    )

    svd_values = scaled.skb.apply(
        TruncatedSVD(n_components=N_SVD_COMPONENTS, random_state=42),
        no_wrap=True,
    )
    svd_features = svd_values.skb.apply_func(
        pd.DataFrame, index=X.index, columns=SVD_COLUMNS
    )

    feature_sets = {
        "Full Proposed Feature Set (Raw + Quantile Stats + KNN Manifold + SVD)":
            X.skb.concat([quantile_stats, knn_features, svd_features], axis=1),
        "Without KNN Manifold Features (Raw + Quantile Stats + SVD)":
            X.skb.concat([quantile_stats, svd_features], axis=1),
        "Without SVD Components (Raw + Quantile Stats + KNN Manifold)":
            X.skb.concat([quantile_stats, knn_features], axis=1),
        "Without Quantile Stats (Raw + KNN Manifold + SVD)":
            X.skb.concat([knn_features, svd_features], axis=1),
        "Baseline Raw Features Only": X,
    }
    features = skrub.choose_from(feature_sets, name="variant").as_data_op()

    # The original used the scored folds for early stopping, then calibrated
    # and optimized the blend on the same pooled OOF predictions it scored.
    # Use a stratified inner 80/20 split for those fits, leaving the scored
    # outer rows untouched and preserving the models' early-stopping patience.
    X_y = features.skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
    )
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

    cal_lgb = p_lgb.skb.apply(
        IsotonicRegression(out_of_bounds="clip"), y=y_val, no_wrap=True
    )
    cal_cb = p_cb.skb.apply(
        IsotonicRegression(out_of_bounds="clip"), y=y_val, no_wrap=True
    )
    cal_xgb = p_xgb.skb.apply(
        IsotonicRegression(out_of_bounds="clip"), y=y_val, no_wrap=True
    )
    probs = X_eval[[]].assign(lgb=cal_lgb, cb=cal_cb, xgb=cal_xgb)
    pred = probs.skb.apply(ClippedSimplexBlend(), y=y_val)

    # 4. Score all five variants in one search. Report positive mean fold log
    #    loss rather than pooled OOF loss; results are sorted best-first.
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
