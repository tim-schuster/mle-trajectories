import random

import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import torch
import torch.nn as nn
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


CALIBRATION_EPS = 1e-6
PROBABILITY_EPS = 1e-15
OPTIMIZER_SEEDS = (42, 123, 999, 2024, 7)


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class GetXY(TransformerMixin, BaseEstimator):
    """Reserve validation rows from the current outer training fold."""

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


class TabularResBlock(nn.Module):
    def __init__(self, dim, dropout=0.2):
        super().__init__()
        self.norm1 = nn.BatchNorm1d(dim)
        self.linear1 = nn.Linear(dim, dim)
        self.act = nn.SiLU()
        self.dropout1 = nn.Dropout(dropout)
        self.norm2 = nn.BatchNorm1d(dim)
        self.linear2 = nn.Linear(dim, dim)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        out = self.norm1(x)
        out = self.linear1(out)
        out = self.act(out)
        out = self.dropout1(out)
        out = self.norm2(out)
        out = self.linear2(out)
        out = self.dropout2(out)
        return self.act(residual + out)


class TabularNN(nn.Module):
    def __init__(self, in_features, hidden_dim=256, num_blocks=2, dropout=0.2):
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.BatchNorm1d(in_features),
            nn.Linear(in_features, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList(
            [TabularResBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)]
        )
        self.head = nn.Sequential(
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        x = self.input_layer(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x).squeeze(-1)


class TorchTabularClassifier(ClassifierMixin, BaseEstimator):
    """Run the original PyTorch training loop on already-scaled features."""

    def __init__(
        self,
        hidden_dim=256,
        num_blocks=2,
        dropout=0.3,
        batch_size=128,
        epochs=35,
        learning_rate=1e-3,
        weight_decay=1e-4,
        random_state=42,
    ):
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.dropout = dropout
        self.batch_size = batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.random_state = random_state

    def fit(self, X, y):
        seed_everything(self.random_state)
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classes_ = np.unique(y)
        dataset = TensorDataset(
            torch.tensor(np.asarray(X), dtype=torch.float32),
            torch.tensor(np.asarray(y).reshape(-1), dtype=torch.float32),
        )
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        self.model_ = TabularNN(
            in_features=X.shape[1],
            hidden_dim=self.hidden_dim,
            num_blocks=self.num_blocks,
            dropout=self.dropout,
        ).to(self.device_)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(
            self.model_.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        for _ in range(self.epochs):
            self.model_.train()
            for bx, by in loader:
                bx, by = bx.to(self.device_), by.to(self.device_)
                optimizer.zero_grad()
                loss = criterion(self.model_(bx), by)
                loss.backward()
                optimizer.step()
        return self

    def predict_proba(self, X):
        self.model_.eval()
        inputs = torch.tensor(
            np.asarray(X), dtype=torch.float32, device=self.device_
        )
        with torch.no_grad():
            positive = torch.sigmoid(self.model_(inputs)).cpu().numpy()
        # The original stored its sigmoid outputs in a float64 OOF array.
        positive = positive.astype(np.float64)
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class LogitBlend(ClassifierMixin, BaseEstimator):
    """Fit the original multi-start Nelder–Mead blend on recorded logits."""

    def __init__(self, tune_temperature_and_eps=True):
        self.tune_temperature_and_eps = tune_temperature_and_eps

    def _positive_proba(self, params, logits):
        n_models = logits.shape[1]
        w_raw = params[:n_models]
        weights = np.exp(w_raw - np.max(w_raw))
        weights /= np.sum(weights)
        blended_logit = np.dot(logits, weights)
        eps = PROBABILITY_EPS
        if self.tune_temperature_and_eps:
            blended_logit = blended_logit / np.exp(params[n_models])
            eps = np.clip(expit(params[n_models + 1]) * 0.01, PROBABILITY_EPS, 0.05)
        return np.clip(expit(blended_logit), eps, 1.0 - eps)

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        logits = np.ascontiguousarray(X, dtype=np.float64)
        n_models = logits.shape[1]

        def objective(params):
            return log_loss(y, self._positive_proba(params, logits))

        best_loss = float("inf")
        self.params_ = None
        for seed in OPTIMIZER_SEEDS:
            # Match np.random.seed(seed) without changing the global RNG.
            rng = np.random.RandomState(seed)
            init = np.zeros(n_models) + rng.normal(0, 0.2, size=n_models)
            if self.tune_temperature_and_eps:
                init_log_tau = rng.normal(0, 0.1)
                init_log_eps = -5.0 + rng.normal(0, 0.5)
                init = np.concatenate((init, [init_log_tau, init_log_eps]))

            result = minimize(
                objective,
                init,
                method="Nelder-Mead",
                options={"maxiter": 1000, "xatol": 1e-5, "fatol": 1e-5},
            )
            if result.fun < best_loss:
                best_loss = result.fun
                self.params_ = result.x
        return self

    def predict_proba(self, X):
        logits = np.ascontiguousarray(X, dtype=np.float64)
        positive = self._positive_proba(self.params_, logits)
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class ProbabilitySpaceBlend(ClassifierMixin, BaseEstimator):
    """Fit the original constrained SLSQP blend on raw probabilities."""

    @staticmethod
    def _positive_proba(weights, matrix):
        return np.clip(
            np.dot(matrix, weights), PROBABILITY_EPS, 1.0 - PROBABILITY_EPS
        )

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        matrix = np.ascontiguousarray(X, dtype=np.float64)
        n_models = matrix.shape[1]

        def objective(weights):
            return log_loss(y, self._positive_proba(weights, matrix))

        result = minimize(
            objective,
            np.ones(n_models) / n_models,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * n_models,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            options={"maxiter": 500, "ftol": 1e-7},
        )
        self.weights_ = result.x
        return self

    def predict_proba(self, X):
        matrix = np.ascontiguousarray(X, dtype=np.float64)
        positive = self._positive_proba(self.weights_, matrix)
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the CSV read without loading data on import.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — keep the raw Activity target and the original five folds.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Fit the base models, calibrators, and blends. The original reused scored
    #    rows for early stopping and fitted/scored its blends on the same pooled
    #    OOF rows. Use a stratified one-fifth split inside each training fold for
    #    early stopping, calibration, and blend fitting, leaving scored rows unseen.
    X_y = X.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)
    X_fit = X_y["X"]
    y_fit = X_y.get("y", y)
    X_val = X_y["X_val"]
    y_val = X_y["y_val"]
    X_eval = X_y["X_eval"]

    fit_values = X_fit.to_numpy()
    val_values = X_val.to_numpy()
    eval_values = X_eval.to_numpy()

    cb_node = fit_values.skb.apply(
        CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="Logloss",
            iterations=2500,
            learning_rate=0.03,
            depth=6,
            rsm=0.4,
            l2_leaf_reg=5.0,
            random_seed=42,
            verbose=False,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": (val_values, y_val),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )
    lgb_node = fit_values.skb.apply(
        lgb.LGBMClassifier(
            objective="binary",
            metric="binary_logloss",
            boosting_type="gbdt",
            learning_rate=0.03,
            num_leaves=31,
            feature_fraction=0.3,
            bagging_fraction=0.8,
            bagging_freq=1,
            lambda_l1=1.0,
            lambda_l2=5.0,
            random_state=42,
            verbose=-1,
            n_estimators=2000,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": [(val_values, y_val)],
            "callbacks": [lgb.early_stopping(stopping_rounds=50, verbose=False)],
        },
    )
    xgb_node = fit_values.skb.apply(
        xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            learning_rate=0.03,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.4,
            n_estimators=2000,
            random_state=42,
            tree_method="hist",
            early_stopping_rounds=50,
        ),
        y=y_fit,
        fit_kwargs={"eval_set": [(val_values, y_val)], "verbose": False},
    )

    # The NN uses the base fitting rows for the blends, but retains the full
    # outer training fold when scored on its own: it does not early-stop.
    # Each training run starts from the fixed base seed rather than shared RNG state.
    nn_model = TorchTabularClassifier()
    scaled_fit = fit_values.skb.apply(StandardScaler())
    scaled_eval = scaled_fit.skb.applied_estimator.transform(eval_values)
    nn_node = scaled_fit.skb.apply(nn_model, y=y_fit)

    standalone_scaled = X.to_numpy().skb.apply(StandardScaler())
    standalone_nn = standalone_scaled.skb.apply(nn_model, y=y)

    p_cb = cb_node.skb.applied_estimator.predict_proba(eval_values)[:, 1].astype(
        np.float64
    )
    p_lgb = lgb_node.skb.applied_estimator.predict_proba(eval_values)[:, 1].astype(
        np.float64
    )
    p_xgb = xgb_node.skb.applied_estimator.predict_proba(eval_values)[:, 1].astype(
        np.float64
    )
    p_nn = nn_node.skb.applied_estimator.predict_proba(scaled_eval)[:, 1]
    raw_probs = X_eval[[]].assign(cb=p_cb, lgb=p_lgb, xgb=p_xgb, nn=p_nn)

    isotonic = IsotonicRegression(
        out_of_bounds="clip", y_min=CALIBRATION_EPS, y_max=1.0 - CALIBRATION_EPS
    )
    calibrated_probs = X_eval[[]].assign(
        cb=p_cb.skb.apply(isotonic, y=y_val, no_wrap=True),
        lgb=p_lgb.skb.apply(isotonic, y=y_val, no_wrap=True),
        xgb=p_xgb.skb.apply(isotonic, y=y_val, no_wrap=True),
        nn=p_nn.skb.apply(isotonic, y=y_val, no_wrap=True),
    )
    calibrated_logits = calibrated_probs.clip(
        lower=CALIBRATION_EPS, upper=1.0 - CALIBRATION_EPS
    ).apply(logit)
    raw_logits = raw_probs.clip(
        lower=CALIBRATION_EPS, upper=1.0 - CALIBRATION_EPS
    ).apply(logit)

    tuned_logit_blend = LogitBlend(tune_temperature_and_eps=True)
    variants = {
        "CatBoost OOF Log Loss": cb_node,
        "LightGBM OOF Log Loss": lgb_node,
        "XGBoost OOF Log Loss": xgb_node,
        "TabularNN OOF Log Loss": standalone_nn,
        "Baseline (Isotonic + Temperature Logit Blending)": (
            calibrated_logits.skb.apply(tuned_logit_blend, y=y_val)
        ),
        "Ablation 1 (No Isotonic Pre-Calibration)": (
            raw_logits.skb.apply(tuned_logit_blend, y=y_val)
        ),
        "Ablation 2 (No Temperature & Clipping Tuning)": (
            calibrated_logits.skb.apply(
                LogitBlend(tune_temperature_and_eps=False), y=y_val
            )
        ),
        "Ablation 3 (Linear Probability Space SLSQP)": (
            raw_probs.skb.apply(ProbabilitySpaceBlend(), y=y_val)
        ),
    }
    pred = skrub.choose_from(variants, name="variant").as_data_op()

    # 4. Score all eight original variants. Grid search reports mean fold log loss
    #    rather than pooled OOF log loss; negate its scores for positive reporting.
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
