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
from torch.utils.data import DataLoader, TensorDataset


EPS = 1e-15

EXPERIMENTS = {
    "Baseline (Full Pipeline: Mixup + EMA + OneCycleLR)": {
        "use_mixup": True,
        "use_ema": True,
        "use_onecycle": True,
    },
    "Ablation 1: Disable Mixup Augmentation (mixup_alpha=0.0)": {
        "use_mixup": False,
        "use_ema": True,
        "use_onecycle": True,
    },
    "Ablation 2: Disable Exponential Moving Average (No EMA)": {
        "use_mixup": True,
        "use_ema": False,
        "use_onecycle": True,
    },
    "Ablation 3: Disable OneCycleLR Scheduler (Constant LR)": {
        "use_mixup": True,
        "use_ema": True,
        "use_onecycle": False,
    },
}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class GetXY(TransformerMixin, BaseEstimator):
    """Reserve rows within each outer training fold for stopping and blending."""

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
        out = self.norm1(x)
        out = self.linear1(out)
        out = self.act(out)
        out = self.dropout1(out)
        out = self.norm2(out)
        out = self.linear2(out)
        out = self.dropout2(out)
        return self.act(x + out)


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
    def __init__(
        self, use_mixup=True, use_ema=True, use_onecycle=True, random_state=42
    ):
        self.use_mixup = use_mixup
        self.use_ema = use_ema
        self.use_onecycle = use_onecycle
        self.random_state = random_state

    def fit(self, X, y):
        # Independent CV fits start from the base seed, not a fold index.
        seed_everything(self.random_state)
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classes_ = np.unique(y)

        dataset = TensorDataset(
            torch.tensor(np.asarray(X), dtype=torch.float32),
            torch.tensor(np.asarray(y), dtype=torch.float32),
        )
        loader = DataLoader(dataset, batch_size=128, shuffle=True, drop_last=False)
        model = TabularNN(
            in_features=X.shape[1], hidden_dim=256, dropout=0.3
        ).to(self.device_)

        if self.use_ema:
            ema_model = copy.deepcopy(model).eval()
            for param in ema_model.parameters():
                param.requires_grad_(False)

        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        epochs = 35
        scheduler = None
        if self.use_onecycle:
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=3e-3,
                steps_per_epoch=len(loader),
                epochs=epochs,
                pct_start=0.1,
                anneal_strategy="cos",
            )

        mixup_alpha = 0.2 if self.use_mixup else 0.0
        ema_decay = 0.995

        for _ in range(epochs):
            model.train()
            for bx, by in loader:
                bx, by = bx.to(self.device_), by.to(self.device_)
                if mixup_alpha > 0 and bx.size(0) > 1:
                    lam = np.random.beta(mixup_alpha, mixup_alpha)
                    perm = torch.randperm(bx.size(0))
                    bx_mixed = lam * bx + (1.0 - lam) * bx[perm]
                    by_mixed = lam * by + (1.0 - lam) * by[perm]
                else:
                    bx_mixed, by_mixed = bx, by

                optimizer.zero_grad()
                loss = criterion(model(bx_mixed), by_mixed)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

                if self.use_ema:
                    # Match the original: update parameters, not BatchNorm buffers.
                    with torch.no_grad():
                        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                            p_ema.copy_(p_ema * ema_decay + p * (1.0 - ema_decay))

        self.model_ = (ema_model if self.use_ema else model).eval()
        return self

    def predict_proba(self, X):
        inputs = torch.tensor(np.asarray(X), dtype=torch.float32).to(self.device_)
        with torch.no_grad():
            positive = torch.sigmoid(self.model_(inputs)).cpu().numpy().astype(np.float64)
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class ProbabilityScoreModel(ClassifierMixin, BaseEstimator):
    """Expose one model's probabilities or learn the original simplex blend."""

    def __init__(self, blend=False):
        self.blend = blend

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        if self.blend:
            matrix = np.asarray(X, dtype=np.float64)
            n_models = matrix.shape[1]

            def objective(weights):
                weights = weights / np.sum(weights)
                positive = np.clip(np.dot(matrix, weights), EPS, 1.0 - EPS)
                return log_loss(y, positive)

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
        # The original stored each positive-class probability in a float64 OOF
        # array. Standalone scores did not apply the blend's explicit clipping.
        matrix = np.asarray(X, dtype=np.float64)
        if self.blend:
            positive = np.clip(np.dot(matrix, self.weights_), EPS, 1.0 - EPS)
        else:
            positive = matrix[:, 0]
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


with skrub.config_context(eager_data_ops=False):
    # 1. Load data — record the CSV read without loading anything at import time.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and all other columns, keeping the original five folds.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Models and ablations. The original early-stopped on scored rows and
    #    optimized weights on the OOF rows it then scored. Use a shared inner
    #    stratified 80/20 split instead, leaving every outer test fold untouched.
    X_y = X.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)
    X_fit = X_y["X"]
    y_fit = X_y.get("y", y)
    y_val = X_y["y_val"]
    X_eval = X_y["X_eval"]

    X_fit_array = X_fit.to_numpy()
    # X_eval is the inner validation frame at fit time and the outer test
    # frame at score time. The fit kwargs consume only the former.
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

    p_cb = cb_node.skb.applied_estimator.predict_proba(X_eval_array)[:, 1]
    p_lgb = lgb_node.skb.applied_estimator.predict_proba(X_eval_array)[:, 1]
    p_xgb = xgb_node.skb.applied_estimator.predict_proba(X_eval_array)[:, 1]

    empty = X_eval[[]]
    tree_probs = empty.assign(cb=p_cb, lgb=p_lgb, xgb=p_xgb)
    variants = {
        "CatBoost OOF Log Loss": tree_probs[["cb"]].skb.apply(
            ProbabilityScoreModel(), y=y_val
        ),
        "LightGBM OOF Log Loss": tree_probs[["lgb"]].skb.apply(
            ProbabilityScoreModel(), y=y_val
        ),
        "XGBoost  OOF Log Loss": tree_probs[["xgb"]].skb.apply(
            ProbabilityScoreModel(), y=y_val
        ),
    }

    # Fit the scaler only on the NN's fit rows. Each standalone NN score uses
    # the same NN branch as its ensemble, as in the original experiment.
    scaled_fit = X_fit_array.skb.apply(StandardScaler())
    scaled_eval = scaled_fit.skb.applied_estimator.transform(X_eval_array)
    for name, params in EXPERIMENTS.items():
        nn_node = scaled_fit.skb.apply(
            TorchTabularClassifier(**params, random_state=42), y=y_fit
        )
        p_nn = nn_node.skb.applied_estimator.predict_proba(scaled_eval)[:, 1]
        variants[f"{name} — NN OOF Log Loss"] = empty.assign(nn=p_nn).skb.apply(
            ProbabilityScoreModel(), y=y_val
        )
        variants[f"{name} — Ensemble OOF Log Loss"] = tree_probs.assign(
            nn=p_nn
        ).skb.apply(ProbabilityScoreModel(blend=True), y=y_val)

    pred = skrub.choose_from(variants, name="variant").as_data_op()

    # 4. Score all 11 reported variants with the splitter on mark_as_X. The
    #    search averages fold losses rather than computing one pooled OOF loss.
    #    Report positive log loss and omit the original progress/summary prints.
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
