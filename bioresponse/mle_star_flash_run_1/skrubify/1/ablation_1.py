import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split

EPS = 1e-15
MAX_EPS = 1e-2


class GetXY(TransformerMixin, BaseEstimator):
    """Split each outer training fold into booster-fit and held-out rows."""

    def __init__(self, test_size=0.2, random_state=42):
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
        return {
            "X": X, "X_val": None, "y": None, "y_val": None,
            "X_eval": X,
        }


class ProbabilityBlend(ClassifierMixin, BaseEstimator):
    """Fit the original ablation's blend weights and clipping bound."""

    def __init__(self, optimize_weights=True, optimize_eps=True):
        self.optimize_weights = optimize_weights
        self.optimize_eps = optimize_eps

    def fit(self, X, y):
        matrix = np.asarray(X, dtype=np.float64)
        self.classes_ = np.unique(y)
        equal_weights = [1.0 / 3.0] * 3
        weight_bounds = [(0.0, 1.0)] * 3
        self.weights_ = np.array(equal_weights)
        self.eps_ = EPS

        if self.optimize_weights and self.optimize_eps:
            def loss(params):
                eps = params[3]
                pred = np.dot(matrix, params[:3])
                return log_loss(y, np.clip(pred, eps, 1.0 - eps))

            result = minimize(
                loss,
                equal_weights + [EPS],
                method="SLSQP",
                bounds=weight_bounds + [(EPS, MAX_EPS)],
                constraints={"type": "eq", "fun": lambda p: np.sum(p[:3]) - 1.0},
            )
            self.weights_ = result.x[:3] / np.sum(result.x[:3])
            self.eps_ = result.x[3]

        elif self.optimize_weights:
            def loss(weights):
                pred = np.dot(matrix, weights)
                return log_loss(y, np.clip(pred, EPS, 1.0 - EPS))

            result = minimize(
                loss,
                equal_weights,
                method="SLSQP",
                bounds=weight_bounds,
                constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            )
            self.weights_ = result.x / np.sum(result.x)

        elif self.optimize_eps:
            pred_base = np.dot(matrix, self.weights_)

            def loss(eps):
                return log_loss(y, np.clip(pred_base, eps[0], 1.0 - eps[0]))

            result = minimize(
                loss, [EPS], method="Nelder-Mead", bounds=[(EPS, MAX_EPS)]
            )
            self.eps_ = result.x[0]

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
    # 1. Load data: record the training CSV read without opening it on import.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare data: mark raw Activity and keep every other column in order.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Fit the boosters and post-processing. The original reused scored OOF
    #    labels for early stopping, calibration, and blend optimization. Use a
    #    stratified 80/20 split of each outer training fold for those steps
    #    instead; the outer validation rows are used only for scoring.
    X_y = X.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)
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

    # Match the float64 arrays that held the original OOF probabilities.
    p_lgb = lgb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1].astype(np.float64)
    p_cb = cb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1].astype(np.float64)
    p_xgb = xgb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1].astype(np.float64)

    p_lgb_cal = p_lgb.skb.apply(IsotonicRegression(out_of_bounds="clip"), y=y_val)
    p_cb_cal = p_cb.skb.apply(IsotonicRegression(out_of_bounds="clip"), y=y_val)
    p_xgb_cal = p_xgb.skb.apply(IsotonicRegression(out_of_bounds="clip"), y=y_val)

    probs_raw = X_eval[[]].assign(lgb=p_lgb, cb=p_cb, xgb=p_xgb)
    probs_cal = X_eval[[]].assign(lgb=p_lgb_cal, cb=p_cb_cal, xgb=p_xgb_cal)

    # Enumerate only the five configurations scored by the original ablation.
    variants = {
        "Full Solution (Isotonic Calibration + SLSQP Weights + Clip Optimization)":
            probs_cal.skb.apply(
                ProbabilityBlend(optimize_weights=True, optimize_eps=True), y=y_val
            ),
        "Without Isotonic Calibration":
            probs_raw.skb.apply(
                ProbabilityBlend(optimize_weights=True, optimize_eps=True), y=y_val
            ),
        "Without SLSQP Weight Optimization (Equal Weights)":
            probs_cal.skb.apply(
                ProbabilityBlend(optimize_weights=False, optimize_eps=True), y=y_val
            ),
        "Without Probability Clipping Optimization":
            probs_cal.skb.apply(
                ProbabilityBlend(optimize_weights=True, optimize_eps=False), y=y_val
            ),
        "Naive Baseline (Raw Probabilities + Equal Weights + Fixed 1e-15)":
            probs_raw.skb.apply(
                ProbabilityBlend(optimize_weights=False, optimize_eps=False), y=y_val
            ),
    }
    pred = skrub.choose_from(variants, name="variant").as_data_op()

    # 4. Score all variants with the marked splitter. Report positive log loss;
    #    unlike the pooled OOF metric, this is the mean of the five fold losses.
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
