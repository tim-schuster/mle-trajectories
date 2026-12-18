from itertools import combinations

import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold, f_classif
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler


class DescriptorClusterPooling(TransformerMixin, BaseEstimator):
    """Learn clusters of standardized descriptors, then pool each row."""

    def fit(self, X, y=None):
        n_clusters = min(30, max(5, X.shape[1] // 8))
        cluster_ids = AgglomerativeClustering(
            n_clusters=n_clusters, metric="euclidean", linkage="ward"
        ).fit_predict(X.to_numpy().T)
        self.members_ = tuple(
            np.flatnonzero(cluster_ids == c) for c in range(n_clusters)
        )
        return self

    def transform(self, X):
        values = X.to_numpy()
        means = {
            f"clust_mean_{c}": np.mean(values[:, idx], axis=1)
            for c, idx in enumerate(self.members_)
            if idx.size
        }
        stds = {
            f"clust_std_{c}": np.std(values[:, idx], axis=1)
            for c, idx in enumerate(self.members_)
            if idx.size
        }
        return pd.DataFrame({**means, **stds}, index=X.index)


class TopDescriptors(TransformerMixin, BaseEstimator):
    """Retain the original argsort order, including its tie behavior."""

    def __init__(self, max_features=12):
        self.max_features = max_features

    def fit(self, X, y):
        scores, _ = f_classif(np.nan_to_num(X.to_numpy(), nan=0.0), y)
        scores = np.nan_to_num(scores, nan=0.0)
        top_k = min(self.max_features, X.shape[1])
        self.indices_ = np.argsort(scores)[-top_k:]
        return self

    def transform(self, X):
        return X.iloc[:, self.indices_]


class DescriptorInteractions(TransformerMixin, BaseEstimator):
    """Generate named interactions from the columns selected in this fold."""

    def __init__(self, eps=1e-6):
        self.eps = eps

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        names = []
        values = []
        for i, j in combinations(range(X.shape[1]), 2):
            left = X.iloc[:, i].to_numpy()
            right = X.iloc[:, j].to_numpy()
            suffix = f"{X.columns[i]}_{X.columns[j]}"
            names.extend((f"diff_{suffix}", f"prod_{suffix}", f"ratio_{suffix}"))
            values.extend((left - right, left * right, left / (right + self.eps)))

        # Preserve pair order, duplicate names, and the original block's dtype
        # promotion. Duplicate names are removed after concatenating all blocks.
        dtype = np.result_type(*(value.dtype for value in values))
        return pd.concat(
            [
                pd.Series(value, index=X.index, name=name, dtype=dtype)
                for name, value in zip(names, values)
            ],
            axis=1,
        )


class CappedPCA(TransformerMixin, BaseEstimator):
    """Keep the original dimension cap without inspecting data at import."""

    def __init__(self, max_components=15, random_state=42):
        self.max_components = max_components
        self.random_state = random_state

    def _make_pca(self, X):
        return PCA(
            n_components=min(self.max_components, X.shape[1], X.shape[0]),
            random_state=self.random_state,
        )

    def _as_frame(self, values, index):
        return pd.DataFrame(
            values,
            index=index,
            columns=[f"pca_{i}" for i in range(self.pca_.n_components_)],
        )

    def fit(self, X, y=None):
        self.pca_ = self._make_pca(X).fit(X.to_numpy())
        return self

    def fit_transform(self, X, y=None):
        self.pca_ = self._make_pca(X)
        values = self.pca_.fit_transform(X.to_numpy())
        return self._as_frame(values, X.index)

    def transform(self, X):
        return self._as_frame(self.pca_.transform(X.to_numpy()), X.index)


class GetXY(TransformerMixin, BaseEstimator):
    """Reserve an inner validation set from each outer training fold."""

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y):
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


class JointClippedBlend(ClassifierMixin, BaseEstimator):
    """Fit the original SLSQP weights and probability clipping threshold."""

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
    # 1. Load data. Record only the training read; omit test predictions and submission.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and features with the original five-fold splitter.
    y = data["Activity"].skb.mark_as_y()
    X_raw = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Fit each preprocessing step on outer training rows, not the whole table.
    #    Preserve the original block order and remove duplicate names before
    #    fitting the variance filter. The PCA cap is 15, bounded by the fold shape.
    X_scaled = X_raw.skb.apply(
        StandardScaler().set_output(transform="pandas"), no_wrap=True
    )
    clusters = X_scaled.skb.apply(DescriptorClusterPooling(), no_wrap=True)
    top = X_raw.skb.apply(TopDescriptors(max_features=12), y=y, no_wrap=True)
    interactions = top.skb.apply(DescriptorInteractions(eps=1e-6), no_wrap=True)
    pca = X_scaled.skb.apply(CappedPCA(max_components=15, random_state=42), no_wrap=True)

    combined = skrub.deferred(pd.concat)(
        [X_raw, clusters, interactions, pca], axis=1
    )
    unique = combined.loc[:, ~combined.columns.duplicated()]
    X = unique.skb.apply(
        VarianceThreshold(threshold=1e-5).set_output(transform="pandas"),
        no_wrap=True,
    )

    # 4. Fit the original boosters. Early stopping originally used the scored
    #    fold; calibration and blending also reused the scored OOF predictions.
    #    Use a shared inner stratified 80/20 split instead, leaving the outer
    #    validation rows untouched. The original leaky score is not reproduced.
    X_y = X.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)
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

    # 5. Calibrate each model independently, then fit the joint clipped blend.
    #    Match the float64 storage of the original OOF probability arrays.
    p_lgb = lgb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1].astype(np.float64)
    p_cb = cb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1].astype(np.float64)
    p_xgb = xgb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1].astype(np.float64)

    p_lgb_cal = p_lgb.skb.apply(IsotonicRegression(out_of_bounds="clip"), y=y_val)
    p_cb_cal = p_cb.skb.apply(IsotonicRegression(out_of_bounds="clip"), y=y_val)
    p_xgb_cal = p_xgb.skb.apply(IsotonicRegression(out_of_bounds="clip"), y=y_val)

    probs = X_eval[[]].assign(lgb=p_lgb_cal, cb=p_cb_cal, xgb=p_xgb_cal)
    pred = probs.skb.apply(JointClippedBlend(), y=y_val)

    # 6. Score with the splitter on mark_as_X. Report positive log loss.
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
