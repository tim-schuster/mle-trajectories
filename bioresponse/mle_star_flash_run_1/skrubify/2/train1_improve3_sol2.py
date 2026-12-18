import random

import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

EPS = 1e-15


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class GetXY(TransformerMixin, BaseEstimator):
    """Reserve validation rows from the current outer fold's training rows."""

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


class SwiGLUBlock(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.2):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.linear_gate = nn.Linear(dim, hidden_dim)
        self.linear_val = nn.Linear(dim, hidden_dim)
        self.proj_out = nn.Linear(hidden_dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        norm_x = self.norm(x)
        gated = F.silu(self.linear_gate(norm_x)) * self.linear_val(norm_x)
        return x + self.dropout(self.proj_out(gated))


class TabularSwiGLUNN(nn.Module):
    def __init__(self, in_features, hidden_dim=256, num_blocks=3, dropout=0.2):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList(
            [
                SwiGLUBlock(hidden_dim, hidden_dim * 2, dropout=dropout)
                for _ in range(num_blocks)
            ]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x).squeeze(-1)


class SwiGLUClassifier(ClassifierMixin, BaseEstimator):
    """Run the original PyTorch training loop on the supplied fit/eval rows."""

    def __init__(self, random_state=42):
        self.random_state = random_state

    def fit(self, X, y, *, eval_set):
        # Use the original base seed for each independent fit.
        seed_everything(self.random_state)
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classes_ = np.unique(y)
        X_val, y_val = eval_set

        train_dataset = TensorDataset(
            torch.tensor(np.asarray(X), dtype=torch.float32),
            torch.tensor(np.asarray(y), dtype=torch.float32),
        )
        train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
        val_tensor = torch.tensor(
            np.asarray(X_val), dtype=torch.float32, device=self.device_
        )
        val_y_tensor = torch.tensor(
            np.asarray(y_val), dtype=torch.float32, device=self.device_
        )

        self.model_ = TabularSwiGLUNN(
            in_features=X.shape[1], hidden_dim=256, num_blocks=3, dropout=0.25
        ).to(self.device_)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=1.5e-3, weight_decay=1e-4
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=10, T_mult=2, eta_min=1e-5
        )

        best_val_loss = float("inf")
        best_model_state = None
        for _ in range(35):
            self.model_.train()
            for bx, by in train_loader:
                bx, by = bx.to(self.device_), by.to(self.device_)
                optimizer.zero_grad()
                loss = criterion(self.model_(bx), by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), max_norm=1.0)
                optimizer.step()
            scheduler.step()

            self.model_.eval()
            with torch.no_grad():
                val_loss = criterion(self.model_(val_tensor), val_y_tensor).item()
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    # Preserve the original checkpoint behavior, including CPU aliasing.
                    best_model_state = {
                        k: v.cpu() for k, v in self.model_.state_dict().items()
                    }

        if best_model_state is not None:
            self.model_.load_state_dict(
                {k: v.to(self.device_) for k, v in best_model_state.items()}
            )
        return self

    def _logits(self, X):
        self.model_.eval()
        with torch.no_grad():
            return self.model_(
                torch.tensor(np.asarray(X), dtype=torch.float32, device=self.device_)
            )

    def decision_function(self, X):
        return self._logits(X).cpu().numpy()

    def predict_proba(self, X):
        positive = torch.sigmoid(self._logits(X)).cpu().numpy()
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class TemperatureScaling(TransformerMixin, BaseEstimator):
    """Fit the neural branch's original LBFGS temperature on validation logits."""

    def fit(self, X, y=None):
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logits = torch.tensor(
            X["logit"].to_numpy(), dtype=torch.float32, device=self.device_
        )
        targets = torch.tensor(
            np.asarray(y), dtype=torch.float32, device=self.device_
        )
        criterion = nn.BCEWithLogitsLoss()
        temperature = nn.Parameter(torch.ones(1, device=self.device_))
        optimizer = torch.optim.LBFGS([temperature], lr=0.01, max_iter=50)

        def eval_temperature():
            optimizer.zero_grad()
            loss = criterion(logits / torch.clamp(temperature, min=1e-3), targets)
            loss.backward()
            return loss

        optimizer.step(eval_temperature)
        self.temperature_ = torch.clamp(temperature.detach(), min=1e-3)
        return self

    def transform(self, X):
        logits = torch.tensor(
            X["logit"].to_numpy(), dtype=torch.float32, device=self.device_
        )
        with torch.no_grad():
            positive = torch.sigmoid(logits / self.temperature_).cpu().numpy()
        return pd.DataFrame({"p_nn": positive}, index=X.index)


class SimplexBlend(ClassifierMixin, BaseEstimator):
    """Fit the original nonnegative, sum-to-one SLSQP probability blend."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        val_matrix = np.asarray(X, dtype=np.float64)
        n_models = val_matrix.shape[1]

        def objective(weights):
            weights = weights / np.sum(weights)
            blend = np.clip(np.dot(val_matrix, weights), EPS, 1.0 - EPS)
            return log_loss(y, blend)

        result = minimize(
            objective,
            np.ones(n_models) / n_models,
            method="SLSQP",
            bounds=[(0, 1)] * n_models,
            constraints={"type": "eq", "fun": lambda w: 1.0 - np.sum(w)},
        )
        self.weights_ = result.x / np.sum(result.x)
        return self

    def predict_proba(self, X):
        positive = np.clip(
            np.dot(np.asarray(X, dtype=np.float64), self.weights_), EPS, 1.0 - EPS
        )
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the training CSV read; omit test-set prediction
    #    and the submission file because neither contributes to validation.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and preserve the five outer folds.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Fit the four branches, calibrate the neural logits, and learn the blend.
    #    The original used scored rows for early stopping, checkpoint selection,
    #    calibration, and blend fitting. Use a shared inner 80/20 split instead
    #    so none of those steps sees the scored outer rows.
    X_y = X.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)
    X_fit = X_y["X"]
    y_fit = X_y.get("y", y)
    X_val, y_val = X_y["X_val"], X_y["y_val"]
    X_eval = X_y["X_eval"]

    # Keep the original ndarray inputs and feature order.
    fit_array = X_fit.to_numpy()
    val_array = X_val.to_numpy()
    eval_array = X_eval.to_numpy()

    cb_node = fit_array.skb.apply(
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
            "eval_set": (val_array, y_val),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )
    lgb_node = fit_array.skb.apply(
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
            "eval_set": [(val_array, y_val)],
            "callbacks": [lgb.early_stopping(stopping_rounds=50, verbose=False)],
        },
    )
    xgb_node = fit_array.skb.apply(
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
        fit_kwargs={"eval_set": [(val_array, y_val)], "verbose": False},
    )

    # Only the neural branch uses the scaler. During fit, X_eval is X_val;
    # during prediction, it contains the scored rows.
    scaled_fit = fit_array.skb.apply(StandardScaler(), no_wrap=True)
    scaled_eval = scaled_fit.skb.applied_estimator.transform(eval_array)
    nn_node = scaled_fit.skb.apply(
        SwiGLUClassifier(random_state=42),
        y=y_fit,
        no_wrap=True,
        fit_kwargs={"eval_set": (scaled_eval, y_val)},
    )
    logits = X_eval[[]].assign(
        logit=nn_node.skb.applied_estimator.decision_function(scaled_eval)
    )
    calibrated = logits.skb.apply(TemperatureScaling(), y=y_val, no_wrap=True)

    probs = X_eval[[]].assign(
        cb=cb_node.skb.applied_estimator.predict_proba(eval_array)[:, 1],
        lgb=lgb_node.skb.applied_estimator.predict_proba(eval_array)[:, 1],
        xgb=xgb_node.skb.applied_estimator.predict_proba(eval_array)[:, 1],
        nn=calibrated["p_nn"],
    )
    pred = probs.skb.apply(SimplexBlend(), y=y_val)

    # 4. Score — report mean outer-fold log loss with the original positive sign.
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
