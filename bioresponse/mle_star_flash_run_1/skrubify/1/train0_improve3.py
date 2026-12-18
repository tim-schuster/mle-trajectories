import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split


META_EPS = 1e-6
BETA_EPS = 1e-7
OUTPUT_EPS = 1e-15


class GetXY(TransformerMixin, BaseEstimator):
    """Split the training inputs and expose the held-out rows downstream."""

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
        return {
            "X": X,
            "X_val": None,
            "y": None,
            "y_val": None,
            "X_eval": X,
        }


class BetaCalibrator(ClassifierMixin, BaseEstimator):
    """Fit the original bounded beta-calibration objective on log features."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        log_p = X["log_p"].to_numpy()
        neg_log_one_minus_p = X["neg_log_one_minus_p"].to_numpy()

        def loss(params):
            a, b, c = params
            positive = expit(a * log_p + b * neg_log_one_minus_p + c)
            return log_loss(y, np.clip(positive, OUTPUT_EPS, 1.0 - OUTPUT_EPS))

        result = minimize(
            loss,
            [1.0, 1.0, 0.0],
            method="L-BFGS-B",
            bounds=[(1e-4, 10.0), (1e-4, 10.0), (-5.0, 5.0)],
        )
        self.params_ = result.x
        return self

    def predict_proba(self, X):
        a, b, c = self.params_
        positive = expit(
            a * X["log_p"].to_numpy()
            + b * X["neg_log_one_minus_p"].to_numpy()
            + c
        )
        positive = np.clip(positive, OUTPUT_EPS, 1.0 - OUTPUT_EPS)
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the training CSV read; omit test prediction and submission.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and keep every other column.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Fit the boosters, stacker, and calibrator.
    #    The original reused scored rows for early stopping and fit calibration
    #    on the predictions it scored. Keep the five outer folds for scoring
    #    only and draw the early-stopping set from each fold's training rows.
    base_split = X.skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
    )
    X_fit = base_split["X"]
    y_fit = base_split.get("y", y)
    X_val = base_split["X_val"]
    y_val = base_split["y_val"]
    X_eval = base_split["X_eval"]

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

    # Match the original float64 OOF buffers before clipping the probabilities.
    p_lgb = lgb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1]
    p_cb = cb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1]
    p_xgb = xgb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1]
    p_lgb = p_lgb.astype(np.float64).clip(META_EPS, 1.0 - META_EPS)
    p_cb = p_cb.astype(np.float64).clip(META_EPS, 1.0 - META_EPS)
    p_xgb = p_xgb.astype(np.float64).clip(META_EPS, 1.0 - META_EPS)

    l_lgb = p_lgb.skb.apply_func(logit)
    l_cb = p_cb.skb.apply_func(logit)
    l_xgb = p_xgb.skb.apply_func(logit)
    geometric = (p_lgb * p_cb * p_xgb) ** (1.0 / 3)
    harmonic = 3 / (1.0 / p_lgb + 1.0 / p_cb + 1.0 / p_xgb)
    arithmetic = (p_lgb + p_cb + p_xgb) / 3

    X_meta = X_eval[[]].assign(
        logit_lgb=l_lgb,
        logit_cb=l_cb,
        logit_xgb=l_xgb,
        lgb_minus_cb=l_lgb - l_cb,
        lgb_minus_xgb=l_lgb - l_xgb,
        cb_minus_xgb=l_cb - l_xgb,
        logit_geometric=geometric.clip(META_EPS, 1.0 - META_EPS).skb.apply_func(logit),
        logit_harmonic=harmonic.clip(META_EPS, 1.0 - META_EPS).skb.apply_func(logit),
        logit_arithmetic=arithmetic.clip(META_EPS, 1.0 - META_EPS).skb.apply_func(logit),
    )

    # Replace the second full-table OOF loop with an inner holdout so calibration
    # sees probabilities from rows not used to fit the stacker. Preserve the
    # stacker's own three-fold hyperparameter CV.
    meta_split = X_meta.skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y_val, no_wrap=True
    )
    X_meta_fit = meta_split["X"]
    y_meta_fit = meta_split.get("y", y_val)
    X_meta_eval = meta_split["X_eval"]
    y_cal = meta_split["y_val"]

    meta_node = X_meta_fit.skb.apply(
        LogisticRegressionCV(
            Cs=np.logspace(-3, 3, 10),
            penalty="elasticnet",
            solver="saga",
            l1_ratios=[0.1, 0.5, 0.9],
            cv=3,
            scoring="neg_log_loss",
            max_iter=1000,
            random_state=42,
        ),
        y=y_meta_fit,
    )
    p_raw = meta_node.skb.applied_estimator.predict_proba(X_meta_eval)[:, 1]
    p_clipped = p_raw.clip(BETA_EPS, 1.0 - BETA_EPS)
    X_cal = X_meta_eval[[]].assign(
        log_p=p_clipped.skb.apply_func(np.log),
        neg_log_one_minus_p=-(1.0 - p_clipped).skb.apply_func(np.log),
    )
    pred = X_cal.skb.apply(BetaCalibrator(), y=y_cal)

    # 4. Score — grid search averages the five held-out fold scores rather than
    #    pooling OOF predictions. Negate sklearn's score to report log loss.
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
