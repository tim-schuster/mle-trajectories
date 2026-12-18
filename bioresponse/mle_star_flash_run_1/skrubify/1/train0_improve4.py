import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split

EPS = 1e-6


class GetXY(TransformerMixin, BaseEstimator):
    """Reserve a stratified holdout from the rows available during fit."""

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y):
        X_fit, X_val, y_fit, y_val = train_test_split(
            X, y,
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


def build_meta_features(X_eval, lgb_node, cb_node, xgb_node):
    """Build recorded nodes for the original 15 features, in their original order."""
    probs = X_eval[[]].assign(
        lgb=lgb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1],
        cb=cb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1],
        xgb=xgb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1],
    ).astype(np.float64)

    clipped = probs.clip(EPS, 1.0 - EPS)
    # Average tie ranks divided by batch size, as in rankdata(p) / len(p).
    ranks = probs.rank(method="average").div(probs.shape[0])
    clipped_mean = probs.mean(axis=1, skipna=False).clip(EPS, 1.0 - EPS)
    complement = 1.0 - clipped_mean
    entropy = -(
        clipped_mean * clipped_mean.skb.apply_func(np.log)
        + complement * complement.skb.apply_func(np.log)
    )

    return probs.assign(
        logit_lgb=clipped["lgb"].skb.apply_func(logit),
        logit_cb=clipped["cb"].skb.apply_func(logit),
        logit_xgb=clipped["xgb"].skb.apply_func(logit),
        rank_lgb=ranks["lgb"],
        rank_cb=ranks["cb"],
        rank_xgb=ranks["xgb"],
        pred_variance=probs.var(axis=1, ddof=0, skipna=False),
        pred_entropy=entropy,
        pred_range=probs.max(axis=1, skipna=False) - probs.min(axis=1, skipna=False),
        diff_01=(probs["lgb"] - probs["cb"]).abs(),
        diff_02=(probs["lgb"] - probs["xgb"]).abs(),
        diff_12=(probs["cb"] - probs["xgb"]).abs(),
    )


class NelderMeadCalibration(ClassifierMixin, BaseEstimator):
    """Fit the original blend weight, temperature, and clipping bounds."""

    @staticmethod
    def _calibrate(lr_preds, et_preds, params):
        w, temp, clip_low, clip_high = params
        w = np.clip(w, 0.0, 1.0)
        temp = np.maximum(temp, 1e-4)
        clip_low = np.clip(clip_low, 1e-7, 0.2)
        clip_high = np.clip(clip_high, 0.8, 1.0 - 1e-7)

        blended = w * lr_preds + (1.0 - w) * et_preds
        blended_clipped = np.clip(blended, EPS, 1.0 - EPS)
        scaled_probs = expit(logit(blended_clipped) / temp)
        return np.clip(scaled_probs, clip_low, clip_high)

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        lr_preds, et_preds = np.asarray(X, dtype=np.float64).T

        def objective(params):
            return log_loss(y, self._calibrate(lr_preds, et_preds, params))

        result = minimize(
            objective,
            [0.65, 1.0, 1e-4, 1.0 - 1e-4],
            method="Nelder-Mead",
            options={"maxiter": 600, "xatol": 1e-4},
        )
        self.params_ = result.x
        return self

    def predict_proba(self, X):
        lr_preds, et_preds = np.asarray(X, dtype=np.float64).T
        positive = self._calibrate(lr_preds, et_preds, self.params_)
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

    # 3. Fit the boosters, meta-learners, and calibrator once per outer fold.
    # The original early-stopped on the scored folds and optimized calibration
    # on the same OOF predictions it scored. Reserve 20% of the outer training
    # rows for calibration, then reserve 20% of the remainder for booster early
    # stopping and meta-learner training. No stage sees the outer scored rows.
    calibration_parts = X.skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
    )
    X_develop = calibration_parts["X"]
    y_develop = calibration_parts.get("y", y)
    X_cal_eval = calibration_parts["X_eval"]
    y_cal = calibration_parts["y_val"]

    base_parts = X_develop.skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y_develop, no_wrap=True
    )
    X_fit = base_parts["X"]
    y_fit = base_parts.get("y", y_develop)
    X_val, y_val = base_parts["X_val"], base_parts["y_val"]
    X_meta_eval = base_parts["X_eval"]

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

    # Keep ranks batch-relative as in the original, but compute them separately
    # for meta training, calibration, and outer scoring.
    X_meta_fit = build_meta_features(X_meta_eval, lgb_node, cb_node, xgb_node)
    X_meta_cal = build_meta_features(X_cal_eval, lgb_node, cb_node, xgb_node)

    lr_node = X_meta_fit.skb.apply(
        LogisticRegression(C=0.1, penalty="l2", max_iter=1000, random_state=42),
        y=y_val,
    )
    et_node = X_meta_fit.skb.apply(
        ExtraTreesClassifier(
            n_estimators=150,
            max_depth=5,
            min_samples_leaf=15,
            random_state=42,
            n_jobs=-1,
        ),
        y=y_val,
    )

    calibration_probs = X_cal_eval[[]].assign(
        lr=lr_node.skb.applied_estimator.predict_proba(X_meta_cal)[:, 1],
        et=et_node.skb.applied_estimator.predict_proba(X_meta_cal)[:, 1],
    )
    pred = calibration_probs.skb.apply(NelderMeadCalibration(), y=y_cal)

    # 4. Score — use the splitter on X. Grid search averages fold log losses
    # rather than computing one pooled OOF loss. Report log loss as positive.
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
