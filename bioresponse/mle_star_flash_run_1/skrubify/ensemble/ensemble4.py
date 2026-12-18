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
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


EPS = 1e-6


class CappedTruncatedSVD(TransformerMixin, BaseEstimator):
    """Preserve the original width-dependent component cap and column names."""

    def __init__(self, n_components=15, random_state=42):
        self.n_components = n_components
        self.random_state = random_state

    def _make_svd(self, X):
        width = min(self.n_components, X.shape[1])
        self.columns_ = [f"svd_{i}" for i in range(width)]
        return TruncatedSVD(n_components=width, random_state=self.random_state)

    def fit(self, X, y=None):
        self.svd_ = self._make_svd(X).fit(X)
        return self

    def fit_transform(self, X, y=None):
        self.svd_ = self._make_svd(X)
        values = self.svd_.fit_transform(X)
        return pd.DataFrame(values, index=X.index, columns=self.columns_)

    def transform(self, X):
        return pd.DataFrame(
            self.svd_.transform(X), index=X.index, columns=self.columns_
        )


class GetXY(TransformerMixin, BaseEstimator):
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
        # Booster fit and eval inputs must both be unnamed arrays. Keep the
        # indexed validation frame separately for assembling meta-features.
        return {
            "X": X_fit,
            "X_val": X_val.to_numpy(),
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
        self.head = nn.Sequential(nn.BatchNorm1d(hidden_dim), nn.Linear(hidden_dim, 1))

    def forward(self, x):
        x = self.input_layer(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x).squeeze(-1)


class TabularNNClassifier(ClassifierMixin, BaseEstimator):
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
        # Start each independent fit at the original base seed.
        random.seed(self.random_state)
        np.random.seed(self.random_state)
        torch.manual_seed(self.random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_state)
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
        with torch.no_grad():
            tensor = torch.tensor(
                np.asarray(X), dtype=torch.float32, device=self.device_
            )
            positive = torch.sigmoid(self.model_(tensor)).cpu().numpy()
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class IntraFamilyBlend(TransformerMixin, BaseEstimator):
    """Fit one family's nonnegative simplex weights."""

    def fit(self, X, y):
        matrix = np.asarray(X, dtype=np.float64)
        n_models = matrix.shape[1]

        def objective(weights):
            weights = weights / np.sum(weights)
            return log_loss(y, np.clip(matrix @ weights, EPS, 1.0 - EPS))

        result = minimize(
            objective,
            np.ones(n_models) / n_models,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * n_models,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            options={"maxiter": 500, "ftol": 1e-7},
        )
        self.weights_ = result.x / np.sum(result.x)
        return self

    def transform(self, X):
        positive = np.clip(np.asarray(X) @ self.weights_, EPS, 1.0 - EPS)
        return pd.DataFrame({"positive": positive}, index=X.index)


class DualSpaceBlend(ClassifierMixin, BaseEstimator):
    """Blend the three family probabilities in probability and logit space."""

    @staticmethod
    def _positive_probability(params, probabilities, logits):
        alpha, lam, tau, eps = params[:3], params[3], params[4], params[5]
        alpha = alpha / np.sum(alpha)
        arithmetic = probabilities @ alpha
        geometric = expit((logits @ alpha) / max(tau, 1e-4))
        return np.clip(lam * arithmetic + (1.0 - lam) * geometric, eps, 1.0 - eps)

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        values = np.asarray(X, dtype=np.float64)
        probabilities, logits = values[:, :3], values[:, 3:]

        def objective(params):
            alpha = params[:3] / np.sum(params[:3])
            entropy = -np.sum(alpha * np.log(alpha + 1e-8))
            positive = self._positive_probability(params, probabilities, logits)
            return log_loss(y, positive) - 0.001 * entropy

        bounds = [(0.01, 1.0)] * 3 + [(0.0, 1.0), (0.5, 2.0), (1e-15, 1e-3)]
        constraints = {"type": "eq", "fun": lambda p: np.sum(p[:3]) - 1.0}
        starts = [
            [0.6, 0.2, 0.2, 0.5, 1.0, 1e-6],
            [0.4, 0.3, 0.3, 0.7, 1.0, 1e-5],
            [0.8, 0.1, 0.1, 0.3, 0.9, 1e-7],
            [0.33, 0.33, 0.34, 0.5, 1.1, 1e-6],
        ]
        best_loss = float("inf")
        for start in starts:
            result = minimize(
                objective,
                start,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": 500, "ftol": 1e-9},
            )
            if result.fun < best_loss:
                best_loss = result.fun
                self.params_ = result.x.copy()
        self.params_[:3] /= np.sum(self.params_[:3])
        return self

    def predict_proba(self, X):
        values = np.asarray(X, dtype=np.float64)
        positive = self._positive_probability(
            self.params_, values[:, :3], values[:, 3:]
        )
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def calibrated_probability(model_node, X_eval, y_val):
    """Build recorded prediction, clipping, and calibration nodes."""
    raw = model_node.skb.applied_estimator.predict_proba(X_eval)[:, 1]
    clipped = raw.clip(EPS, 1.0 - EPS)
    calibrated = clipped.skb.apply(
        IsotonicRegression(out_of_bounds="clip", y_min=EPS, y_max=1.0 - EPS),
        y=y_val,
        no_wrap=True,
    )
    # The original stored the clipped calibrator output in float64 OOF arrays.
    return calibrated.clip(EPS, 1.0 - EPS).astype(np.float64)


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record only the training read; omit test and submission work.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and retain the original five outer folds.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Record feature engineering, base models, calibration, and both blend tiers.
    # NumPy's float32 reductions preserve the original NaN and ddof semantics.
    mat = X.to_numpy(dtype=np.float32)
    stats = X[[]].assign(
        row_mean=mat.skb.apply_func(np.mean, axis=1),
        row_std=mat.skb.apply_func(np.std, axis=1),
        row_min=mat.skb.apply_func(np.min, axis=1),
        row_max=mat.skb.apply_func(np.max, axis=1),
        row_sum=mat.skb.apply_func(np.sum, axis=1),
        row_nonzero_count=mat.skb.apply_func(np.count_nonzero, axis=1),
        row_skew=X.skew(axis=1),
    )
    # The original fitted SVD on all rows before CV; fit it per outer fold.
    svd = X.skb.apply(CappedTruncatedSVD(n_components=15, random_state=42), no_wrap=True)
    features = X.skb.concat([stats, svd], axis=1)

    # The original used scored rows for early stopping, calibration, and blend
    # optimization. Use a stratified 20% split of each outer training fold for
    # those steps instead, leaving the outer validation rows untouched.
    X_y = features.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)
    X_fit = X_y["X"].to_numpy()
    y_fit = X_y.get("y", y)
    X_val, y_val = X_y["X_val"], X_y["y_val"]
    X_eval = X_y["X_eval"]
    eval_array = X_eval.to_numpy()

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
            verbose=-1,
            n_jobs=-1,
            random_state=42,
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
            early_stopping_rounds=50,
            random_state=42,
        ),
        y=y_fit,
        fit_kwargs={"eval_set": [(X_val, y_val)], "verbose": False},
    )

    # Use the fixed base seed rather than the original outer-fold offsets.
    et_imputed = X_fit.skb.apply(SimpleImputer(strategy="median"), no_wrap=True)
    et_eval = et_imputed.skb.applied_estimator.transform(eval_array)
    et_node = et_imputed.skb.apply(
        ExtraTreesClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features=0.6,
            random_state=42,
            n_jobs=-1,
        ),
        y=y_fit,
    )

    nn_scaled = X_fit.skb.apply(StandardScaler(), no_wrap=True)
    nn_eval = nn_scaled.skb.applied_estimator.transform(eval_array)
    tabnn_node = nn_scaled.skb.apply(TabularNNClassifier(), y=y_fit)

    # Keep preprocessing inside the calibrated MLP's existing three-fold CV,
    # and keep the MLP's own 15% early-stopping split.
    mlp_node = X_fit.skb.apply(
        CalibratedClassifierCV(
            estimator=Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("mlp", MLPClassifier(
                    hidden_layer_sizes=(128, 64),
                    activation="relu",
                    alpha=0.01,
                    batch_size=128,
                    learning_rate_init=0.003,
                    max_iter=200,
                    early_stopping=True,
                    validation_fraction=0.15,
                    n_iter_no_change=15,
                    random_state=42,
                )),
            ]),
            method="isotonic",
            cv=3,
        ),
        y=y_fit,
    )

    p_lgb = calibrated_probability(lgb_node, eval_array, y_val)
    p_cb = calibrated_probability(cb_node, eval_array, y_val)
    p_xgb = calibrated_probability(xgb_node, eval_array, y_val)
    p_et = calibrated_probability(et_node, et_eval, y_val)
    p_tabnn = calibrated_probability(tabnn_node, nn_eval, y_val)
    p_mlp = calibrated_probability(mlp_node, eval_array, y_val)

    gbt_probs = X_eval[[]].assign(lgb=p_lgb, cb=p_cb, xgb=p_xgb)
    nn_probs = X_eval[[]].assign(tabnn=p_tabnn, mlp=p_mlp)
    gbt = gbt_probs.skb.apply(IntraFamilyBlend(), y=y_val, no_wrap=True)["positive"]
    rf = p_et.clip(EPS, 1.0 - EPS)  # Single-model family: no weight optimization.
    neural = nn_probs.skb.apply(IntraFamilyBlend(), y=y_val, no_wrap=True)["positive"]

    family_features = X_eval[[]].assign(
        gbt=gbt,
        rf=rf,
        neural=neural,
        gbt_logit=gbt.skb.apply_func(logit),
        rf_logit=rf.skb.apply_func(logit),
        neural_logit=neural.skb.apply_func(logit),
    )
    pred = family_features.skb.apply(DualSpaceBlend(), y=y_val)

    # 4. Score — report positive mean outer-fold log loss, without a final refit.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="neg_log_loss"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {-variant_score}")
        print(f"Final Validation Performance: {-search.results_['mean_test_score'].iloc[0]}")
