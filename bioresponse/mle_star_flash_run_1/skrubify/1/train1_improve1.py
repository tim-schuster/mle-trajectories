import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.feature_selection import VarianceThreshold
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import QuantileTransformer


class NeighborDistances(TransformerMixin, BaseEstimator):
    def __init__(self, k_neighbors=5, metric="euclidean", n_jobs=-1):
        self.k_neighbors = k_neighbors
        self.metric = metric
        self.n_jobs = n_jobs

    def fit(self, X, y=None):
        self.neighbors_ = NearestNeighbors(
            n_neighbors=self.k_neighbors + 1,
            metric=self.metric,
            n_jobs=self.n_jobs,
        ).fit(X)
        self.columns_ = [f"knn_dist_{i + 1}" for i in range(self.k_neighbors)]
        return self

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        distances = self.neighbors_.kneighbors(X, return_distance=True)[0]
        # Query explicitly with X and discard the first distance, as in the original.
        return pd.DataFrame(distances[:, 1:], columns=self.columns_, index=X.index)

    def transform(self, X):
        distances = self.neighbors_.kneighbors(
            X, n_neighbors=self.k_neighbors, return_distance=True
        )[0]
        return pd.DataFrame(distances, columns=self.columns_, index=X.index)


class GetXY(TransformerMixin, BaseEstimator):
    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y):
        return self

    def fit_transform(self, X, y):
        X_fit, X_val, y_fit, y_val = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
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
    """Fit the original three weights and clipping threshold jointly."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        matrix = np.asarray(X, dtype=np.float64)

        def loss_func(params):
            weights, eps = params[:3], params[3]
            positive = np.clip(np.dot(matrix, weights), eps, 1.0 - eps)
            return log_loss(y, positive)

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
        matrix = np.asarray(X, dtype=np.float64)
        positive = np.clip(
            np.dot(matrix, self.weights_), self.eps_, 1.0 - self.eps_
        )
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the training CSV read; omit test data and submission output.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark raw Activity and retain all other columns in source order.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Preprocess and fit — learn each shared feature block on the outer training
    #    rows only, rather than on the entire table as in the original.
    selected = X.skb.apply(
        VarianceThreshold(threshold=1e-4).set_output(transform="pandas"),
        no_wrap=True,
    )
    # Use the original caps of 1000 quantiles and eight clusters for this dataset.
    # QuantileTransformer also caps its effective quantile count at its fit size.
    scaled = selected.skb.apply(
        QuantileTransformer(
            n_quantiles=1000,
            output_distribution="normal",
            random_state=42,
            subsample=200000,
        ).set_output(transform="pandas"),
        no_wrap=True,
    )
    qt_features = scaled.add_prefix("qt_")
    cluster_features = scaled.skb.apply(
        KMeans(n_clusters=8, random_state=42, n_init=10).set_output(transform="pandas"),
        no_wrap=True,
    ).set_axis([f"kmeans_dist_{i}" for i in range(8)], axis=1)
    neighbor_features = scaled.skb.apply(
        NeighborDistances(k_neighbors=5, metric="euclidean", n_jobs=-1),
        no_wrap=True,
    )
    features = selected.skb.concat(
        [qt_features, cluster_features, neighbor_features], axis=1
    )

    # The original early-stopped on its scored rows and then fit calibration and
    # blend weights on those same OOF predictions. Use a shared stratified inner
    # 80/20 split instead so none of those steps sees the scored outer fold.
    X_y = features.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)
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

    # The original stored positive-class probabilities in float64 OOF arrays.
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
    probs = X_eval[[]].assign(lgb=p_lgb_cal, cb=p_cb_cal, xgb=p_xgb_cal)
    pred = probs.skb.apply(ClippedSimplexBlend(), y=y_val)

    # 4. Score — report positive log loss. Grid search averages the five fold
    #    losses rather than pooling predictions into one OOF loss.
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
