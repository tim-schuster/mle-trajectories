import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.model_selection import StratifiedKFold, train_test_split


class GetXY(TransformerMixin, BaseEstimator):
    """Reserve early-stopping rows from each outer fold's training set."""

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


class MeanPositiveProbability(ClassifierMixin, BaseEstimator):
    """Average the selected positive-class probabilities without learning weights."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        # The original stored every positive-class prediction in a float64
        # OOF array before averaging or passing it directly to log_loss.
        positive = np.asarray(X, dtype=np.float64).mean(axis=1)
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


with skrub.config_context(eager_data_ops=False):
    # 1. Load data: record the training CSV read without executing it on import.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare data: mark the raw target and keep all other columns as features.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Fit the original boosters and assemble the seven ablations.
    # The original early-stopped on the same rows it scored. Use a shared
    # stratified 80/20 split of each outer training fold instead, preserving
    # all three iteration limits and 50-round patience settings.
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

    p_lgb = lgb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1]
    p_cb = cb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1]
    p_xgb = xgb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1]
    empty = X_eval[[]]

    variants = {
        "Full Ensemble (LGBM + CatBoost + XGBoost)": empty.assign(
            lgb=p_lgb, cb=p_cb, xgb=p_xgb
        ).skb.apply(MeanPositiveProbability(), y=y_val),
        "Ablation: Standalone LightGBM": empty.assign(lgb=p_lgb).skb.apply(
            MeanPositiveProbability(), y=y_val
        ),
        "Ablation: Standalone CatBoost": empty.assign(cb=p_cb).skb.apply(
            MeanPositiveProbability(), y=y_val
        ),
        "Ablation: Standalone XGBoost": empty.assign(xgb=p_xgb).skb.apply(
            MeanPositiveProbability(), y=y_val
        ),
        "Ablation: Without LightGBM (CatBoost + XGBoost)": empty.assign(
            cb=p_cb, xgb=p_xgb
        ).skb.apply(MeanPositiveProbability(), y=y_val),
        "Ablation: Without CatBoost (LightGBM + XGBoost)": empty.assign(
            lgb=p_lgb, xgb=p_xgb
        ).skb.apply(MeanPositiveProbability(), y=y_val),
        "Ablation: Without XGBoost (LightGBM + CatBoost)": empty.assign(
            lgb=p_lgb, cb=p_cb
        ).skb.apply(MeanPositiveProbability(), y=y_val),
    }
    pred = skrub.choose_from(variants, name="variant").as_data_op()

    # 4. Score all variants. Grid search averages fold log losses rather than
    # pooling OOF rows; these differ in weighting only if fold sizes differ.
    # Negate the best score to report positive log loss, as in the original.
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
