from copy import deepcopy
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


class GatedDenseBlock(nn.Module):
    def __init__(self, in_features, out_features, dropout=0.2):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features * 2)
        self.norm = nn.BatchNorm1d(out_features)
        self.drop = nn.Dropout(dropout)
        self.shortcut = (
            nn.Linear(in_features, out_features)
            if in_features != out_features
            else nn.Identity()
        )

    def forward(self, x):
        h1, h2 = self.fc(x).chunk(2, dim=-1)
        h = F.silu(h1) * torch.sigmoid(h2)
        return self.drop(self.norm(h)) + self.shortcut(x)


class StandardDenseBlock(nn.Module):
    def __init__(self, in_features, out_features, dropout=0.2):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)
        self.norm = nn.BatchNorm1d(out_features)
        self.drop = nn.Dropout(dropout)
        self.shortcut = (
            nn.Linear(in_features, out_features)
            if in_features != out_features
            else nn.Identity()
        )

    def forward(self, x):
        h = F.silu(self.fc(x))
        return self.drop(self.norm(h)) + self.shortcut(x)


class TabularMLP(nn.Module):
    def __init__(self, in_features, hidden_dims=(512, 256, 128),
                 dropout=0.25, gated=True):
        super().__init__()
        self.input_norm = nn.BatchNorm1d(in_features)
        block_cls = GatedDenseBlock if gated else StandardDenseBlock
        layers = []
        prev_dim = in_features
        for h_dim in hidden_dims:
            layers.append(block_cls(prev_dim, h_dim, dropout=dropout))
            prev_dim = h_dim
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Linear(prev_dim, 64),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.head(self.backbone(self.input_norm(x))).squeeze(-1)


class TabularNNClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, gated=True, use_best_checkpoint=True, random_state=42):
        self.gated = gated
        self.use_best_checkpoint = use_best_checkpoint
        self.random_state = random_state

    def fit(self, X, y, *, X_val, y_val):
        # Use the base seed for each independent sklearn fit, rather than
        # depending on the order in which the grid search executes fits.
        seed_everything(self.random_state)
        self.classes_ = np.unique(y)
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        train_dataset = TensorDataset(
            torch.tensor(np.asarray(X), dtype=torch.float32),
            torch.tensor(np.asarray(y), dtype=torch.float32),
        )
        train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
        val_tensor = torch.tensor(
            np.asarray(X_val), dtype=torch.float32, device=self.device_
        )
        self.model_ = TabularMLP(
            in_features=X.shape[1],
            hidden_dims=(512, 256, 128),
            dropout=0.3,
            gated=self.gated,
        ).to(self.device_)

        criterion = nn.BCELoss()
        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=1e-3, weight_decay=1e-4
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)

        best_val_loss = float("inf")
        best_state = None
        for _ in range(30):
            self.model_.train()
            for bx, by in train_loader:
                bx, by = bx.to(self.device_), by.to(self.device_)
                optimizer.zero_grad()
                loss = criterion(self.model_(bx), by)
                loss.backward()
                optimizer.step()
            scheduler.step()

            self.model_.eval()
            with torch.no_grad():
                val_p = self.model_(val_tensor).cpu().numpy()
            val_loss = log_loss(y_val, np.clip(val_p, EPS, 1.0 - EPS))
            if self.use_best_checkpoint and val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = deepcopy(self.model_.state_dict())

        # Save the epoch's weights and batch-norm state, not its validation
        # predictions, so the selected checkpoint can predict unseen rows.
        if self.use_best_checkpoint and best_state is not None:
            self.model_.load_state_dict(best_state)
        return self

    def predict_proba(self, X):
        self.model_.eval()
        features = torch.tensor(
            np.asarray(X), dtype=torch.float32, device=self.device_
        )
        with torch.no_grad():
            positive = self.model_(features).cpu().numpy()
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class GetXY(TransformerMixin, BaseEstimator):
    """Make one shared inner split from each outer fold's training rows."""

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y=None):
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


class SimplexBlend(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        val_matrix = np.asarray(X, dtype=np.float64)
        n_models = val_matrix.shape[1]

        def objective(weights):
            weights = np.maximum(weights, 0)
            total = np.sum(weights)
            if total > 0:
                weights = weights / total
            else:
                weights = np.ones(n_models) / n_models
            blend = np.clip(np.dot(val_matrix, weights), EPS, 1.0 - EPS)
            return log_loss(y, blend)

        result = minimize(
            objective,
            np.ones(n_models) / n_models,
            method="SLSQP",
            bounds=[(0, 1)] * n_models,
            constraints={"type": "eq", "fun": lambda w: 1.0 - np.sum(w)},
        )
        weights = np.maximum(result.x, 0)
        self.weights_ = weights / np.sum(weights)
        return self

    def predict_proba(self, X):
        positive = np.clip(
            np.dot(np.asarray(X, dtype=np.float64), self.weights_),
            EPS, 1.0 - EPS,
        )
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class ComponentProbabilities(ClassifierMixin, BaseEstimator):
    """Score a component's positive-class column as in the original OOF report."""

    def __init__(self, clip=False):
        self.clip = clip

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        # The original collected every component's probabilities in float64
        # OOF arrays, and clipped only the NN for the standalone scores.
        positive = np.asarray(X, dtype=np.float64)[:, 0]
        if self.clip:
            positive = np.clip(positive, EPS, 1.0 - EPS)
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


# These helpers build recorded nodes; they do not execute feature or model code.
def tree_probabilities(X_fit, y_fit, X_val, y_val, X_eval, *,
                       rsm, feature_fraction, colsample_bytree):
    cb = X_fit.skb.apply(
        CatBoostClassifier(
            loss_function="Logloss", eval_metric="Logloss", iterations=1200,
            learning_rate=0.03, depth=6, rsm=rsm, l2_leaf_reg=5.0,
            random_seed=42, verbose=False, thread_count=-1,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": (X_val, y_val),
            "early_stopping_rounds": 40,
            "verbose": False,
        },
    )
    lgb_model = X_fit.skb.apply(
        lgb.LGBMClassifier(
            objective="binary", metric="binary_logloss", boosting_type="gbdt",
            learning_rate=0.03, num_leaves=31, feature_fraction=feature_fraction,
            bagging_fraction=0.8, bagging_freq=1, lambda_l1=1.0, lambda_l2=5.0,
            random_state=42, verbose=-1, n_estimators=1200, n_jobs=-1,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": [(X_val, y_val)],
            "callbacks": [lgb.early_stopping(stopping_rounds=40, verbose=False)],
        },
    )
    xgb_model = X_fit.skb.apply(
        xgb.XGBClassifier(
            objective="binary:logistic", eval_metric="logloss",
            learning_rate=0.03, max_depth=6, subsample=0.8,
            colsample_bytree=colsample_bytree, n_estimators=1200,
            random_state=42, tree_method="hist", n_jobs=-1,
            early_stopping_rounds=40,
        ),
        y=y_fit,
        fit_kwargs={"eval_set": [(X_val, y_val)], "verbose": False},
    )
    return (
        cb.skb.applied_estimator.predict_proba(X_eval)[:, 1],
        lgb_model.skb.applied_estimator.predict_proba(X_eval)[:, 1],
        xgb_model.skb.applied_estimator.predict_proba(X_eval)[:, 1],
    )


def nn_probability(X_fit, y_fit, X_val, y_val, X_eval, *, gated, best_checkpoint):
    node = X_fit.skb.apply(
        TabularNNClassifier(gated=gated, use_best_checkpoint=best_checkpoint),
        y=y_fit,
        fit_kwargs={"X_val": X_val, "y_val": y_val},
    )
    return node.skb.applied_estimator.predict_proba(X_eval)[:, 1]


def ensemble(X_eval, y_val, trees, p_nn):
    p_cb, p_lgb, p_xgb = trees
    probs = X_eval[[]].assign(cb=p_cb, lgb=p_lgb, xgb=p_xgb, nn=p_nn)
    return probs.skb.apply(SimplexBlend(), y=y_val)


def component(X_eval, y_val, positive, *, clip=False):
    probs = X_eval[[]].assign(positive=positive)
    return probs.skb.apply(ComponentProbabilities(clip=clip), y=y_val)


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the training CSV read without reading it at import.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark raw Activity and preserve the five stratified folds.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Fit models and blend. The original used scored rows for early stopping
    #    and NN checkpointing, then fit SLSQP on the OOF predictions it scored.
    #    Use a shared inner 80/20 split instead, leaving outer test rows untouched.
    X_y = X.astype(np.float32).skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
    )
    X_fit = X_y["X"]
    y_fit = X_y.get("y", y)
    X_val, y_val = X_y["X_val"], X_y["y_val"]
    X_eval = X_y["X_eval"]

    # Preserve the original positional float32 inputs to the tree models.
    tree_fit = X_fit.to_numpy()
    tree_val = X_val.to_numpy()
    tree_eval = X_eval.to_numpy()
    subsampled_trees = tree_probabilities(
        tree_fit, y_fit, tree_val, y_val, tree_eval,
        rsm=0.4, feature_fraction=0.3, colsample_bytree=0.4,
    )
    full_feature_trees = tree_probabilities(
        tree_fit, y_fit, tree_val, y_val, tree_eval,
        rsm=1.0, feature_fraction=1.0, colsample_bytree=1.0,
    )

    # Only the NN branch is scaled. Use the same fitted scaler for the inner
    # checkpoint set and the rows on which each NN is asked to predict.
    nn_fit = X_fit.skb.apply(StandardScaler())
    scaler = nn_fit.skb.applied_estimator
    # X_eval is X_val in fit mode, and the outer test features in predict mode.
    nn_eval = scaler.transform(X_eval)
    gated_best = nn_probability(
        nn_fit, y_fit, nn_eval, y_val, nn_eval, gated=True, best_checkpoint=True
    )
    standard_best = nn_probability(
        nn_fit, y_fit, nn_eval, y_val, nn_eval, gated=False, best_checkpoint=True
    )
    gated_last = nn_probability(
        nn_fit, y_fit, nn_eval, y_val, nn_eval, gated=True, best_checkpoint=False
    )

    # Enumerate the four reported ensembles and only the component scores
    # printed under each configuration. Summary repeats and deltas are not
    # additional fits.
    base_cb, base_lgb, base_xgb = subsampled_trees
    full_cb, full_lgb, full_xgb = full_feature_trees
    variants = {
        "Baseline (Full Pipeline)": ensemble(
            X_eval, y_val, subsampled_trees, gated_best
        ),
        "Baseline — CatBoost OOF": component(X_eval, y_val, base_cb),
        "Baseline — LightGBM OOF": component(X_eval, y_val, base_lgb),
        "Baseline — XGBoost OOF": component(X_eval, y_val, base_xgb),
        "Baseline — TabularNN OOF": component(X_eval, y_val, gated_best, clip=True),
        "Ablation 1 (No Tree Feature Subsampling)": ensemble(
            X_eval, y_val, full_feature_trees, gated_best
        ),
        "Ablation 1 — CatBoost OOF": component(X_eval, y_val, full_cb),
        "Ablation 1 — LightGBM OOF": component(X_eval, y_val, full_lgb),
        "Ablation 1 — XGBoost OOF": component(X_eval, y_val, full_xgb),
        "Ablation 2 (Standard MLP instead of Gated)": ensemble(
            X_eval, y_val, subsampled_trees, standard_best
        ),
        "Ablation 2 — TabularNN OOF": component(
            X_eval, y_val, standard_best, clip=True
        ),
        "Ablation 3 (No NN Best Checkpoint Selection)": ensemble(
            X_eval, y_val, subsampled_trees, gated_last
        ),
        "Ablation 3 — TabularNN OOF": component(
            X_eval, y_val, gated_last, clip=True
        ),
    }
    pred = skrub.choose_from(variants, name="variant").as_data_op()

    # 4. Score — grid search averages outer-fold log losses rather than pooling
    #    their predictions. Negate sklearn's scores to report positive log loss.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="neg_log_loss"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {-variant_score}")
        print(f"Final Validation Performance: {-search.results_['mean_test_score'].iloc[0]}")
