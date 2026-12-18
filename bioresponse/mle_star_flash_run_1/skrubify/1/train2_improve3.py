import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import RobustScaler
from skrub import selectors as s


class CorrelationGroupProfiles(TransformerMixin, BaseEstimator):
    """Learn descriptor groups on training rows and reuse them at prediction."""

    def fit(self, X, y=None):
        corr = X.corr().fillna(0.0).to_numpy()
        distance = np.clip(1.0 - np.abs(corr), 0.0, 2.0)
        np.fill_diagonal(distance, 0.0)
        tree = linkage(squareform(distance, checks=False), method="average")
        n_groups = min(8, max(2, X.shape[1] // 4))
        labels = fcluster(tree, t=n_groups, criterion="maxclust")
        self.groups_ = [
            (group_id, X.columns[labels == group_id].tolist())
            for group_id in np.unique(labels)
        ]
        return self

    def transform(self, X):
        profiles = {}
        for group_id, columns in self.groups_:
            matrix = X[columns].to_numpy(dtype=np.float32)
            mean = np.mean(matrix, axis=1)
            profiles[f"grp_{group_id}_mean"] = mean
            profiles[f"grp_{group_id}_std"] = np.std(matrix, axis=1)
            profiles[f"grp_{group_id}_peak_to_avg"] = (
                np.max(matrix, axis=1) / (np.abs(mean) + 1e-6)
            )
        return pd.DataFrame(profiles, index=X.index)


class TopCentroidInteractions(TransformerMixin, BaseEstimator):
    """Freeze the training-fold centroid ranking and its ordered feature pairs."""

    def fit(self, X, y=None):
        centroids = np.ascontiguousarray(X.to_numpy())
        variances = np.var(centroids, axis=0)
        top = np.argsort(-variances)[:min(4, centroids.shape[1])]
        self.pairs_ = [
            (a, b, X.columns[a], X.columns[b])
            for i, a in enumerate(top)
            for b in top[i + 1:]
        ]
        return self

    def transform(self, X):
        interactions = {}
        for a, b, col_a, col_b in self.pairs_:
            interactions[f"centroid_diff_{a}_{b}"] = X[col_a] - X[col_b]
            interactions[f"centroid_mult_{a}_{b}"] = X[col_a] * X[col_b]
        return pd.DataFrame(interactions, index=X.index)


class GetXY(TransformerMixin, BaseEstimator):
    """Reserve part of each outer training fold for early stopping and blending."""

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
        matrix = np.ascontiguousarray(X, dtype=np.float64)
        self.classes_ = np.unique(y)

        def loss_func(params):
            positive = np.dot(matrix, params[:3])
            eps = params[3]
            return log_loss(y, np.clip(positive, eps, 1.0 - eps))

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
        matrix = np.ascontiguousarray(X, dtype=np.float64)
        positive = np.clip(
            np.dot(matrix, self.weights_), self.eps_, 1.0 - self.eps_
        )
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


with skrub.config_context(eager_data_ops=False):
    # 1. Load data lazily. The test CSV, test predictions, and submission
    #    file are omitted because they do not contribute to validation.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and retain all descriptor columns, using the
    #    original five stratified folds.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Build feature blocks in the original column order. Clustering,
    #    centroid ranking, scaling, PCA, and SVD now fit on each outer
    #    training fold instead of on the full training table.
    matrix = X.to_numpy(dtype=np.float32)
    row_stats = X[[]].assign(
        row_mean=matrix.skb.apply_func(np.mean, axis=1),
        row_std=matrix.skb.apply_func(np.std, axis=1),
        row_min=matrix.skb.apply_func(np.min, axis=1),
        row_max=matrix.skb.apply_func(np.max, axis=1),
        row_sum=matrix.skb.apply_func(np.sum, axis=1),
        row_nonzero_count=matrix.skb.apply_func(np.count_nonzero, axis=1),
        row_skew=X.skew(axis=1).to_numpy(),
    )

    group_stats = X.skb.apply(CorrelationGroupProfiles(), no_wrap=True)
    centroids = group_stats.skb.select(s.glob("grp_*_mean"))
    interactions = centroids.skb.apply(TopCentroidInteractions(), no_wrap=True)

    # Use the original component caps for the wide descriptor matrix:
    # min(10, max(2, n_features // 3)) and min(15, n_features), respectively.
    scaled = X.fillna(0.0).skb.apply(RobustScaler(), no_wrap=True)
    latent = scaled.skb.apply(PCA(n_components=10, random_state=42), no_wrap=True)
    reconstructed = latent.skb.applied_estimator.inverse_transform(latent)
    residual = scaled - reconstructed
    residual_squared = residual ** 2
    residual_mass = residual_squared.skb.apply_func(
        np.sum, axis=1, keepdims=True
    )
    p = residual_squared / (residual_mass + 1e-8)
    entropy_terms = p * (p + 1e-12).skb.apply_func(np.log)
    reconstruction_features = X[[]].assign(
        recon_l2_norm=residual.skb.apply_func(np.linalg.norm, ord=2, axis=1),
        recon_l1_norm=residual.skb.apply_func(np.linalg.norm, ord=1, axis=1),
        recon_residual_var=residual.skb.apply_func(np.var, axis=1),
        recon_residual_entropy=-entropy_terms.skb.apply_func(np.sum, axis=1),
    )

    svd_values = X.skb.apply(
        TruncatedSVD(n_components=15, random_state=42), no_wrap=True
    )
    svd_features = svd_values.skb.apply_func(
        pd.DataFrame, index=X.index, columns=[f"svd_{i}" for i in range(15)]
    )
    features = X.skb.concat(
        [row_stats, group_stats, interactions, reconstruction_features, svd_features],
        axis=1,
    )

    # The original used the scored folds for early stopping and then fitted
    # calibration and blend parameters on the same OOF predictions it scored.
    # Use a shared stratified 20% holdout within each outer training fold for
    # those steps, leaving the outer validation rows for scoring only.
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

    # Preserve the float64 inputs that the original OOF buffers supplied to
    # each independent isotonic calibrator.
    p_lgb = lgb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1].astype(np.float64)
    p_cb = cb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1].astype(np.float64)
    p_xgb = xgb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1].astype(np.float64)

    p_lgb_cal = p_lgb.skb.apply(
        IsotonicRegression(out_of_bounds="clip"), y=y_val, no_wrap=True
    )
    p_cb_cal = p_cb.skb.apply(
        IsotonicRegression(out_of_bounds="clip"), y=y_val, no_wrap=True
    )
    p_xgb_cal = p_xgb.skb.apply(
        IsotonicRegression(out_of_bounds="clip"), y=y_val, no_wrap=True
    )
    probabilities = X_eval[[]].assign(lgb=p_lgb_cal, cb=p_cb_cal, xgb=p_xgb_cal)
    pred = probabilities.skb.apply(ClippedProbabilityBlend(), y=y_val)

    # 4. Score the five outer folds. Grid search reports their mean rather
    #    than pooled OOF loss; negate the scorer to report positive log loss.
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
