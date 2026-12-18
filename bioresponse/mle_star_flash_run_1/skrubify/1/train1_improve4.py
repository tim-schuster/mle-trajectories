import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler


class GetXY(TransformerMixin, BaseEstimator):
    """Return a fit partition and a held-out partition of this node's rows."""

    def __init__(self, test_size, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y):
        return self

    def fit_transform(self, X, y):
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


class GaussianMixtureFeatures(TransformerMixin, BaseEstimator):
    """Produce posteriors and diagonal-covariance distances from one GMM fit."""

    def fit(self, X, y=None):
        # The original capped the component count at six and at the fit size.
        self.gmm_ = GaussianMixture(
            n_components=min(6, len(X)), covariance_type="diag", random_state=42
        ).fit(X)
        return self

    def transform(self, X):
        posteriors = self.gmm_.predict_proba(X)
        features = {
            f"gmm_prob_{k}": posteriors[:, k]
            for k in range(self.gmm_.n_components)
        }
        values = np.asarray(X)
        covariances = self.gmm_.covariances_ + 1e-6
        for k in range(self.gmm_.n_components):
            delta = values - self.gmm_.means_[k]
            features[f"gmm_dist_{k}"] = np.sqrt(
                np.sum(delta**2 / covariances[k], axis=1)
            )
        return pd.DataFrame(features, index=X.index)


class MutualInformationInteractions(TransformerMixin, BaseEstimator):
    """Select columns by fold-local MI and generate their named interactions."""

    def fit(self, X, y):
        scores = mutual_info_classif(X, y, random_state=42)
        top_indices = np.argsort(scores)[::-1][:min(8, X.shape[1])]
        self.top_features_ = X.columns.take(top_indices)
        return self

    def transform(self, X):
        # The names and order depend on the columns discovered in fit.
        features = {}
        for i, f1 in enumerate(self.top_features_):
            for f2 in self.top_features_[i + 1:]:
                features[f"diff_{f1}_{f2}"] = X[f1] - X[f2]
                features[f"ratio_{f1}_{f2}"] = (
                    (X[f1] + 1e-6) / (X[f2].abs() + 1e-6)
                )
        return pd.DataFrame(features, index=X.index)


class CorrelationPruner(TransformerMixin, BaseEstimator):
    """Learn the original upper-triangle correlation filter on fit rows."""

    def fit(self, X, y=None):
        correlations = X.corr().abs()
        upper_mask = np.triu(np.ones(correlations.shape, dtype=bool), k=1)
        drop = correlations.where(upper_mask).gt(0.95).any(axis=0)
        self.keep_columns_ = correlations.columns[~drop]
        return self

    def transform(self, X):
        return X[self.keep_columns_]


class JointWeightClipBlend(ClassifierMixin, BaseEstimator):
    """Fit the original simplex weights and clipping bound by SLSQP."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        matrix = np.asarray(X)

        def objective(params):
            weights, eps = params[:3], params[3]
            return log_loss(
                y, np.clip(np.dot(matrix, weights), eps, 1.0 - eps)
            )

        result = minimize(
            objective,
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
            np.dot(np.asarray(X), self.weights_), self.eps_, 1.0 - self.eps_
        )
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the training CSV read; omit test prediction and
    # submission output because neither contributes to validation.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and retain the original five
    # stratified scoring folds.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Build features and fit the stack.
    # The original built LR/ExtraTrees OOF columns before outer CV. Use one
    # split inside each outer training fold instead of nesting five more fits:
    # reserve 20% for the two feature learners and feed their out-of-sample
    # probabilities on the remaining 80% to the booster stage.
    meta_split = X.skb.apply(GetXY(test_size=0.8), y=y, no_wrap=True)
    X_meta_fit = meta_split["X"]
    y_meta_fit = meta_split.get("y", y)
    X_stack = meta_split["X_eval"]
    y_stack = meta_split.get("y_val", y)

    # Fit the shared scaler without the rows receiving the meta-features.
    scaled_meta_fit = X_meta_fit.skb.apply(
        StandardScaler().set_output(transform="pandas"), no_wrap=True
    )
    scaler = scaled_meta_fit.skb.applied_estimator
    scaled_stack = scaler.transform(X_stack)

    lr_node = scaled_meta_fit.skb.apply(
        LogisticRegression(C=0.1, max_iter=1000, random_state=42),
        y=y_meta_fit,
    )
    et_node = scaled_meta_fit.skb.apply(
        ExtraTreesClassifier(
            n_estimators=100, max_depth=8, min_samples_leaf=4,
            n_jobs=-1, random_state=42,
        ),
        y=y_meta_fit,
    )
    X_stack = X_stack.assign(
        lr_meta=lr_node.skb.applied_estimator.predict_proba(scaled_stack)[:, 1],
        et_meta=et_node.skb.applied_estimator.predict_proba(scaled_stack)[:, 1],
    )

    # The original early-stopped on the scored folds and learned isotonic
    # calibration and blend parameters from the same OOF rows it scored.
    # Use an inner 80/20 split for all three operations, leaving the outer
    # scored rows untouched.
    X_y = X_stack.skb.apply(GetXY(test_size=0.2), y=y_stack, no_wrap=True)
    stack_fit = X_y["X"]
    stack_eval = X_y["X_eval"]
    y_fit = X_y.get("y", y)
    y_val = X_y["y_val"]

    raw_fit = stack_fit[X.columns]
    raw_eval = stack_eval[X.columns]
    meta_fit = stack_fit[["lr_meta", "et_meta"]]
    meta_eval = stack_eval[["lr_meta", "et_meta"]]

    # Learn GMM parameters, MI rankings and pruning only on fit rows, rather
    # than precomputing them on the full table as in the original.
    scaled_fit = scaler.transform(raw_fit)
    scaled_eval = scaler.transform(raw_eval)
    gmm_fit = scaled_fit.skb.apply(GaussianMixtureFeatures(), no_wrap=True)
    gmm_eval = gmm_fit.skb.applied_estimator.transform(scaled_eval)

    interactions_fit = raw_fit.skb.apply(
        MutualInformationInteractions(), y=y_fit, no_wrap=True
    )
    interactions_eval = interactions_fit.skb.applied_estimator.transform(raw_eval)
    pruned_fit = interactions_fit.skb.apply(CorrelationPruner(), no_wrap=True)
    pruned_eval = pruned_fit.skb.applied_estimator.transform(interactions_eval)

    X_fit = (
        raw_fit.skb.concat([gmm_fit, meta_fit, pruned_fit], axis=1)
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )
    X_eval = (
        raw_eval.skb.concat([gmm_eval, meta_eval, pruned_eval], axis=1)
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )
    # X_eval is the inner validation matrix during fit and the scored matrix
    # during prediction. Only fit_kwargs consume it as an early-stopping set.
    X_val = X_eval

    lgb_node = X_fit.skb.apply(
        lgb.LGBMClassifier(
            objective="binary",
            metric="binary_logloss",
            boosting_type="gbdt",
            n_estimators=1500,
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

    probs = X_eval[[]].assign(lgb=p_lgb_cal, cb=p_cb_cal, xgb=p_xgb_cal)
    pred = probs.skb.apply(JointWeightClipBlend(), y=y_val)

    # 4. Score — report positive log loss. Grid search averages the five fold
    # losses rather than pooling the original script's OOF predictions.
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
