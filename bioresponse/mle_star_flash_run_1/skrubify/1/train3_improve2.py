import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split


class DescriptorSVD(TransformerMixin, BaseEstimator):
    """Fit the width-capped SVD and return its components as named columns."""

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
        self.columns_ = [f"svd_{i}" for i in range(n_components)]
        return pd.DataFrame(values, index=X.index, columns=self.columns_)

    def transform(self, X):
        values = self.svd_.transform(X)
        return pd.DataFrame(values, index=X.index, columns=self.columns_)


class VarianceColumnSelector(VarianceThreshold):
    """Use the fitted variance mask without changing the retained columns' dtypes."""

    def transform(self, X):
        return X.loc[:, self.get_support()]


class MutualInformationSelector(TransformerMixin, BaseEstimator):
    def fit(self, X, y):
        sample_size = min(len(X), 5000)
        sample_idx = np.random.RandomState(42).choice(
            len(X), size=sample_size, replace=False
        )
        # The original computed MI on VarianceThreshold's float64 output,
        # then selected columns from the feature frame without casting them.
        scores = mutual_info_classif(
            X.iloc[sample_idx].to_numpy(dtype=np.float64),
            np.asarray(y)[sample_idx],
            random_state=42,
        )
        keep = scores > np.percentile(scores, 15)
        if np.sum(keep) < 5:
            keep = np.ones_like(scores, dtype=bool)
        self.cols_ = X.columns[keep]
        return self

    def transform(self, X):
        return X[self.cols_]


class GetXY(TransformerMixin, BaseEstimator):
    """Make a shared inner split for early stopping and blend fitting."""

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
        return {
            "X": X,
            "X_val": None,
            "y": None,
            "y_val": None,
            "X_eval": X,
        }


class JointWeightClipBlend(ClassifierMixin, BaseEstimator):
    """Learn the three blend weights and the symmetric clipping threshold."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        matrix = np.asarray(X, dtype=np.float64)

        def loss(params):
            weights, eps = params[:3], params[3]
            positive = np.clip(np.dot(matrix, weights), eps, 1.0 - eps)
            return log_loss(y, positive)

        result = minimize(
            loss,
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
    # 1. Load Data — record the training CSV read; omit test data and submission.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and preserve the original five folds.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Features and models. Row statistics use float32 except for pandas skew,
    # which uses the original descriptors. SVD and both screening steps now fit
    # on each outer fold's training rows, not on the entire table.
    mat = X.to_numpy(dtype=np.float32)
    with_stats = X.assign(
        row_mean=mat.mean(axis=1),
        row_std=mat.std(axis=1),
        row_min=mat.min(axis=1),
        row_max=mat.max(axis=1),
        row_sum=mat.sum(axis=1),
        row_nonzero_count=mat.skb.apply_func(np.count_nonzero, axis=1),
        row_skew=X.skew(axis=1),
    )
    svd_features = X.skb.apply(
        DescriptorSVD(max_components=15, random_state=42), no_wrap=True
    )
    features = with_stats.skb.concat([svd_features], axis=1)
    variance_filtered = features.skb.apply(
        VarianceColumnSelector(threshold=1e-4), no_wrap=True
    )
    screened = variance_filtered.skb.apply(
        MutualInformationSelector(), y=y, no_wrap=True
    )

    # The original early-stopped on its scored rows and fitted calibration and
    # blend weights on the OOF predictions it scored. Use an inner stratified
    # 80/20 split instead, so the outer validation rows are only used for scoring.
    X_y = screened.skb.apply(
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

    # The original overwrote the logit stacker's predictions before scoring.
    # Only the isotonic calibrators and joint weight/clip blend affect the score.
    # Casting here matches the original float64 OOF probability buffers.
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
    pred = probs.skb.apply(JointWeightClipBlend(), y=y_val)

    # 4. Score — report positive log loss by negating the mean CV score.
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
