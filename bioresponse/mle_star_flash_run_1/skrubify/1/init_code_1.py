import lightgbm as lgb
import pandas as pd
import skrub
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedKFold, train_test_split


class GetXY(TransformerMixin, BaseEstimator):
    """Split each outer training fold into fitting and early-stopping rows."""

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
        return {"X": X_fit, "X_val": X_val, "y": y_fit, "y_val": y_val}

    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None}


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the training CSV read. Omit the test CSV,
    # test predictions, and submission file because they do not affect the score.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and preserve the original five folds.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Fit the original model. The original early-stopped on the scored rows;
    # reserve 20% of each outer training fold instead to avoid that leakage.
    X_y = X.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)
    X_fit = X_y["X"]
    # Select the labels for X_fit without changing their values or dtype.
    y_fit = X_y.get("y", y)
    X_val, y_val = X_y["X_val"], X_y["y_val"]

    model = lgb.LGBMClassifier(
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
    )
    pred = X_fit.skb.apply(
        model,
        y=y_fit,
        fit_kwargs={
            "eval_set": [(X_val, y_val)],
            "callbacks": [lgb.early_stopping(stopping_rounds=50, verbose=False)],
        },
    )

    # 4. Score binary probabilities with log loss. Grid search gives each
    # fold equal weight; the original pooled score weighted by fold size.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="neg_log_loss"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        # Report positive log loss, as in the original.
        print(
            f"Final Validation Performance: "
            f"{-search.results_['mean_test_score'].iloc[0]}"
        )
