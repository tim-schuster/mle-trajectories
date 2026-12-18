import copy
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
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset


EPS = 1e-15


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SqueezeExcitationBlock(nn.Module):
    def __init__(self, dim, reduction=4):
        super().__init__()
        reduced_dim = max(dim // reduction, 8)
        self.fc = nn.Sequential(
            nn.Linear(dim, reduced_dim),
            nn.SiLU(),
            nn.Linear(reduced_dim, dim),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class GatedLinearUnit(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features * 2)

    def forward(self, x):
        val, gate = self.linear(x).chunk(2, dim=-1)
        return val * torch.sigmoid(gate)


class GatedResidualBlock(nn.Module):
    def __init__(self, dim, dropout=0.2):
        super().__init__()
        self.norm = nn.BatchNorm1d(dim)
        self.glu = GatedLinearUnit(dim, dim)
        self.se = SqueezeExcitationBlock(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = self.norm(x)
        out = self.glu(out)
        out = self.se(out)
        out = self.dropout(out)
        return x + out


class TabularNN(nn.Module):
    def __init__(self, in_features, hidden_dim=256, num_layers=3, dropout=0.2):
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            GatedResidualBlock(hidden_dim, dropout=dropout)
            for _ in range(num_layers)
        )
        self.head = nn.Sequential(
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        h = self.input_layer(x)
        for block in self.blocks:
            h = block(h)
        return self.head(h).squeeze(-1)


class GetXY(TransformerMixin, BaseEstimator):
    """Split each outer training fold into fitting and validation rows."""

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
        return {"X": X, "X_val": None, "y": None, "y_val": None, "X_eval": X}


class TorchTabularClassifier(ClassifierMixin, BaseEstimator):
    """Run the original PyTorch training loop and keep its best checkpoint."""

    def __init__(self, random_state=42):
        self.random_state = random_state

    def fit(self, X, y, *, eval_set):
        seed_everything(self.random_state)
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classes_ = np.unique(y)
        X_val, y_val = eval_set

        train_dataset = TensorDataset(
            torch.tensor(np.asarray(X), dtype=torch.float32),
            torch.tensor(np.asarray(y), dtype=torch.float32),
        )
        val_dataset = TensorDataset(
            torch.tensor(np.asarray(X_val), dtype=torch.float32),
            torch.tensor(np.asarray(y_val), dtype=torch.float32),
        )
        train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)

        self.model_ = TabularNN(
            in_features=X.shape[1], hidden_dim=256, num_layers=3, dropout=0.3
        ).to(self.device_)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=1e-3, weight_decay=1e-4
        )
        scheduler = CosineAnnealingLR(optimizer, T_max=40, eta_min=1e-6)

        best_val_loss = float("inf")
        best_weights = copy.deepcopy(self.model_.state_dict())

        for _ in range(40):
            self.model_.train()
            for bx, by in train_loader:
                bx, by = bx.to(self.device_), by.to(self.device_)
                optimizer.zero_grad()
                loss = criterion(self.model_(bx), by)
                loss.backward()
                optimizer.step()

            scheduler.step()

            self.model_.eval()
            val_loss = 0.0
            val_samples = 0
            with torch.no_grad():
                for bx, by in val_loader:
                    bx, by = bx.to(self.device_), by.to(self.device_)
                    loss = criterion(self.model_(bx), by)
                    val_loss += loss.item() * len(by)
                    val_samples += len(by)
            val_loss /= max(val_samples, 1)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_weights = copy.deepcopy(self.model_.state_dict())

        self.model_.load_state_dict(best_weights)
        self.model_.eval()
        return self

    def predict_proba(self, X):
        with torch.no_grad():
            tensor = torch.tensor(
                np.asarray(X), dtype=torch.float32, device=self.device_
            )
            positive = torch.sigmoid(self.model_(tensor)).cpu().numpy()
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class SimplexBlend(ClassifierMixin, BaseEstimator):
    """Fit the original SLSQP blend on held-out positive-class probabilities."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        matrix = np.asarray(X, dtype=np.float64)
        n_models = matrix.shape[1]

        def objective(weights):
            weights = weights / np.sum(weights)
            blend = np.clip(np.dot(matrix, weights), EPS, 1.0 - EPS)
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
        matrix = np.asarray(X, dtype=np.float64)
        positive = np.clip(np.dot(matrix, self.weights_), EPS, 1.0 - EPS)
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


with skrub.config_context(eager_data_ops=False):
    # 1. Load data lazily. Test-set prediction and submission output are omitted.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and retain the original five stratified outer folds.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. The original reused scored rows for booster stopping, NN checkpoint
    #    selection, and blend optimization. Use a stratified 80/20 split of each
    #    outer fold's training rows for those steps, leaving scored rows untouched.
    X_y = X.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)
    y_fit = X_y.get("y", y)
    y_val = X_y["y_val"]
    X_eval = X_y["X_eval"]
    X_fit_array = X_y["X"].to_numpy()
    # X_eval is the inner validation frame during fit and the scored frame
    # during prediction. Keep the frame separately to index the blend features.
    X_eval_array = X_eval.to_numpy()

    cb_node = X_fit_array.skb.apply(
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
            "eval_set": (X_eval_array, y_val),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )

    lgb_node = X_fit_array.skb.apply(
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
            "eval_set": [(X_eval_array, y_val)],
            "callbacks": [lgb.early_stopping(stopping_rounds=50, verbose=False)],
        },
    )

    xgb_node = X_fit_array.skb.apply(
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
        fit_kwargs={"eval_set": [(X_eval_array, y_val)], "verbose": False},
    )

    # Only the NN uses scaling. Seed each fit with the original base seed rather
    # than carrying mutable RNG state from one outer fold into the next.
    X_fit_scaled = X_fit_array.skb.apply(StandardScaler(), no_wrap=True)
    X_eval_scaled = X_fit_scaled.skb.applied_estimator.transform(X_eval_array)
    nn_node = X_fit_scaled.skb.apply(
        TorchTabularClassifier(random_state=42),
        y=y_fit,
        fit_kwargs={"eval_set": (X_eval_scaled, y_val)},
    )

    p_cb = cb_node.skb.applied_estimator.predict_proba(X_eval_array)[:, 1]
    p_lgb = lgb_node.skb.applied_estimator.predict_proba(X_eval_array)[:, 1]
    p_xgb = xgb_node.skb.applied_estimator.predict_proba(X_eval_array)[:, 1]
    p_nn = nn_node.skb.applied_estimator.predict_proba(X_eval_scaled)[:, 1]
    probs = X_eval[[]].assign(cb=p_cb, lgb=p_lgb, xgb=p_xgb, nn=p_nn)
    pred = probs.skb.apply(SimplexBlend(), y=y_val)

    # 4. Report mean outer-fold log loss rather than the original pooled OOF
    #    loss. Negate the sklearn scorer to print positive log loss.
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
