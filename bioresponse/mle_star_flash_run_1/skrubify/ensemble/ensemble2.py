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

CALIBRATION_EPS = 1e-6


class GetXY(TransformerMixin, BaseEstimator):
    """Reserve training-fold rows for early stopping and blend fitting."""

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
            TabularResBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)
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
    def __init__(self, random_state=42):
        self.random_state = random_state

    def fit(self, X, y, *, rng_state=None):
        self.classes_ = np.unique(y)
        use_cuda = torch.cuda.is_available()
        cuda_device = torch.cuda.current_device() if use_cuda else None
        self.device_ = (
            torch.device("cuda", cuda_device) if use_cuda else torch.device("cpu")
        )
        devices = [cuda_device] if use_cuda else []

        # The original's two NN fits consume one RNG stream, not the two booster
        # seeds. Keep consecutive draws within a fold, without cross-fold state.
        with torch.random.fork_rng(devices=devices):
            if rng_state is None:
                torch.random.default_generator.manual_seed(self.random_state)
                if use_cuda:
                    torch.cuda.manual_seed(self.random_state)
            else:
                cpu_state, cuda_state = rng_state
                torch.random.set_rng_state(cpu_state)
                if use_cuda:
                    torch.cuda.set_rng_state(cuda_state, cuda_device)

            dataset = TensorDataset(
                torch.tensor(np.asarray(X), dtype=torch.float32),
                torch.tensor(np.asarray(y), dtype=torch.float32),
            )
            loader = DataLoader(dataset, batch_size=128, shuffle=True)
            self.model_ = TabularNN(
                in_features=X.shape[1], hidden_dim=128, dropout=0.2
            ).to(self.device_)
            criterion = nn.BCEWithLogitsLoss()
            optimizer = torch.optim.AdamW(
                self.model_.parameters(), lr=1e-3, weight_decay=1e-4
            )

            for _ in range(30):
                self.model_.train()
                for bx, by in loader:
                    bx, by = bx.to(self.device_), by.to(self.device_)
                    optimizer.zero_grad()
                    loss = criterion(self.model_(bx), by)
                    loss.backward()
                    optimizer.step()

            self.rng_state_ = (
                torch.random.get_rng_state(),
                torch.cuda.get_rng_state(cuda_device) if use_cuda else None,
            )
        self.model_.eval()
        return self

    def predict_proba(self, X):
        tensor = torch.tensor(
            np.asarray(X), dtype=torch.float32, device=self.device_
        )
        with torch.no_grad():
            positive = torch.sigmoid(self.model_(tensor)).cpu().numpy()
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class LogitBlend(ClassifierMixin, BaseEstimator):
    """Learn softmax weights, a temperature, and clipping on calibrated logits."""

    def __init__(self, l2_reg=1e-4):
        self.l2_reg = l2_reg

    @staticmethod
    def _blend(params, logits):
        n_models = logits.shape[1]
        w_raw = params[:n_models]
        weights = np.exp(w_raw - np.max(w_raw))
        weights /= np.sum(weights)
        tau = np.exp(params[n_models])
        eps = np.clip(expit(params[n_models + 1]) * 0.01, 1e-15, 0.05)
        positive = expit(np.dot(logits, weights) / tau)
        return np.clip(positive, eps, 1.0 - eps), weights

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        logits = np.asarray(X, dtype=np.float64)
        n_models = logits.shape[1]

        def objective(params):
            positive, weights = self._blend(params, logits)
            penalty = self.l2_reg * np.sum((weights - 1.0 / n_models) ** 2)
            return log_loss(y, positive) + penalty

        best_loss = float("inf")
        for seed in (42, 123, 999, 2024, 7):
            rng = np.random.RandomState(seed)
            init_w = rng.normal(0, 0.2, size=n_models)
            init_log_tau = rng.normal(0, 0.1)
            init_log_eps = -5.0 + rng.normal(0, 0.5)
            result = minimize(
                objective,
                np.concatenate([init_w, [init_log_tau, init_log_eps]]),
                method="Nelder-Mead",
                options={"maxiter": 1500, "xatol": 1e-5, "fatol": 1e-5},
            )
            if result.fun < best_loss:
                best_loss = result.fun
                self.params_ = result.x
        return self

    def predict_proba(self, X):
        positive, _ = self._blend(self.params_, np.asarray(X, dtype=np.float64))
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def calibrated_mlp(seed):
    # Keep imputation and scaling inside the calibration CV, so each of its
    # three MLP fits learns preprocessing on its own training rows.
    return CalibratedClassifierCV(
        estimator=Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPClassifier(
                        hidden_layer_sizes=(128, 64),
                        activation="relu",
                        alpha=0.01,
                        batch_size=128,
                        learning_rate_init=0.003,
                        max_iter=200,
                        early_stopping=True,
                        validation_fraction=0.15,
                        n_iter_no_change=15,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        method="isotonic",
        cv=3,
    )


def mean_probability(first, second, X_eval):
    p_first = first.skb.applied_estimator.predict_proba(X_eval)[:, 1]
    p_second = second.skb.applied_estimator.predict_proba(X_eval)[:, 1]
    # The original divides each prediction before adding to a float64 buffer.
    return (p_first / 2).astype(np.float64) + (p_second / 2).astype(np.float64)


def calibrated_logit(probability, y_val):
    calibrated = probability.skb.apply(
        IsotonicRegression(
            out_of_bounds="clip",
            y_min=CALIBRATION_EPS,
            y_max=1.0 - CALIBRATION_EPS,
        ),
        y=y_val,
        no_wrap=True,
    )
    return calibrated.clip(CALIBRATION_EPS, 1.0 - CALIBRATION_EPS).skb.apply_func(
        logit
    )


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the training read; omit test.csv and submission output.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and the original five stratified folds.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Record the original raw features, row statistics, and SVD in that order.
    # The first six statistics use float32 NumPy reductions; skew uses raw pandas
    # columns. The wide Activity feature table uses the original 15-component cap.
    # Fit SVD within each outer fold instead of fitting it on the full table.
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
    svd = X.skb.apply(
        TruncatedSVD(n_components=15, random_state=42).set_output(transform="pandas"),
        no_wrap=True,
    ).set_axis([f"svd_{i}" for i in range(15)], axis=1)
    features = X.skb.concat([stats, svd], axis=1)

    # The original early-stopped on the scored folds and fitted the calibrators
    # and blend on the same OOF rows it scored. Use an inner stratified 80/20
    # split for those steps, so the outer validation rows are only scored.
    X_y = features.skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
    )
    y_fit = X_y.get("y", y)
    y_val = X_y["y_val"]
    X_eval = X_y["X_eval"]
    X_fit_array = X_y["X"].to_numpy()
    X_val_array = X_y["X_val"].to_numpy()
    X_eval_array = X_eval.to_numpy()

    et_fit = X_fit_array.skb.apply(SimpleImputer(strategy="median"), no_wrap=True)
    et_eval = et_fit.skb.applied_estimator.transform(X_eval_array)
    nn_fit = X_fit_array.skb.apply(StandardScaler(), no_wrap=True)
    nn_eval = nn_fit.skb.applied_estimator.transform(X_eval_array)

    lgb_nodes, cb_nodes, xgb_nodes, et_nodes, mlp_nodes = [], [], [], [], []
    for seed in (42, 2024):
        lgb_nodes.append(
            X_fit_array.skb.apply(
                lgb.LGBMClassifier(
                    objective="binary",
                    metric="binary_logloss",
                    boosting_type="gbdt",
                    learning_rate=0.03,
                    num_leaves=31,
                    max_depth=-1,
                    feature_fraction=0.5,
                    bagging_fraction=0.8,
                    bagging_freq=1,
                    lambda_l1=0.5,
                    lambda_l2=2.0,
                    verbose=-1,
                    n_jobs=-1,
                    n_estimators=1500,
                    random_state=seed,
                ),
                y=y_fit,
                fit_kwargs={
                    "eval_set": [(X_val_array, y_val)],
                    "callbacks": [lgb.early_stopping(50, verbose=False)],
                },
            )
        )
        cb_nodes.append(
            X_fit_array.skb.apply(
                CatBoostClassifier(
                    iterations=1500,
                    learning_rate=0.03,
                    depth=6,
                    loss_function="Logloss",
                    eval_metric="Logloss",
                    rsm=0.5,
                    l2_leaf_reg=4.0,
                    verbose=False,
                    random_seed=seed,
                ),
                y=y_fit,
                fit_kwargs={
                    "eval_set": (X_val_array, y_val),
                    "early_stopping_rounds": 50,
                    "verbose": False,
                },
            )
        )
        xgb_nodes.append(
            X_fit_array.skb.apply(
                xgb.XGBClassifier(
                    n_estimators=1500,
                    learning_rate=0.03,
                    max_depth=6,
                    subsample=0.8,
                    colsample_bytree=0.5,
                    reg_alpha=0.2,
                    reg_lambda=2.0,
                    tree_method="hist",
                    eval_metric="logloss",
                    early_stopping_rounds=50,
                    random_state=seed,
                ),
                y=y_fit,
                fit_kwargs={"eval_set": [(X_val_array, y_val)], "verbose": False},
            )
        )
        et_nodes.append(
            et_fit.skb.apply(
                ExtraTreesClassifier(
                    n_estimators=300,
                    max_depth=12,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    max_features=0.6,
                    random_state=seed,
                    n_jobs=-1,
                ),
                y=y_fit,
            )
        )
        mlp_nodes.append(X_fit_array.skb.apply(calibrated_mlp(seed), y=y_fit))

    nn_first = nn_fit.skb.apply(TorchTabularClassifier(random_state=42), y=y_fit)
    nn_second = nn_fit.skb.apply(
        TorchTabularClassifier(random_state=42),
        y=y_fit,
        fit_kwargs={"rng_state": nn_first.skb.applied_estimator.rng_state_},
    )

    p_lgb = mean_probability(*lgb_nodes, X_eval_array)
    p_cb = mean_probability(*cb_nodes, X_eval_array)
    p_xgb = mean_probability(*xgb_nodes, X_eval_array)
    p_et = mean_probability(*et_nodes, et_eval)
    p_mlp = mean_probability(*mlp_nodes, X_eval_array)
    p_nn = mean_probability(nn_first, nn_second, nn_eval)

    # Calibrate after averaging the pair, then fit the original logit blend.
    probs = X_eval[[]].assign(
        lgb=calibrated_logit(p_lgb, y_val),
        cb=calibrated_logit(p_cb, y_val),
        xgb=calibrated_logit(p_xgb, y_val),
        et=calibrated_logit(p_et, y_val),
        mlp=calibrated_logit(p_mlp, y_val),
        nn=calibrated_logit(p_nn, y_val),
    )
    pred = probs.skb.apply(LogitBlend(l2_reg=1e-4), y=y_val)

    # 4. Score the outer folds; reverse sklearn's sign to report positive log loss.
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
