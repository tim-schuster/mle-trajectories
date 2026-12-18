from copy import deepcopy

import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import torch
import torch.nn as nn
import torch.optim as optim
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


class GetXY(TransformerMixin, BaseEstimator):
    """Split each outer training fold for fitting and checkpoint selection."""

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
            "X": X_fit,
            "X_val": X_val,
            "y": y_fit,
            "y_val": y_val,
            "X_eval": X_val,
        }

    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None, "X_eval": X}


class TabularNN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.act1 = nn.SiLU()
        self.drop1 = nn.Dropout(0.3)

        self.fc2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.act2 = nn.SiLU()
        self.drop2 = nn.Dropout(0.3)

        self.fc3 = nn.Linear(256, 128)
        self.bn3 = nn.BatchNorm1d(128)
        self.act3 = nn.SiLU()
        self.drop3 = nn.Dropout(0.2)

        self.out = nn.Linear(128, 1)

    def forward(self, x):
        x = self.drop1(self.act1(self.bn1(self.fc1(x))))
        x = self.drop2(self.act2(self.bn2(self.fc2(x))))
        x = self.drop3(self.act3(self.bn3(self.fc3(x))))
        return self.out(x)


class TorchTabularClassifier(ClassifierMixin, BaseEstimator):
    """Run the original PyTorch loop and retain its best validation checkpoint."""

    def __init__(self, batch_size=128, max_epochs=80, random_state=42):
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.random_state = random_state

    @staticmethod
    def _dataset(X, y):
        return TensorDataset(
            torch.tensor(np.asarray(X), dtype=torch.float32),
            torch.tensor(np.asarray(y), dtype=torch.float32).unsqueeze(1),
        )

    def fit(self, X, y, eval_set):
        use_cuda = torch.cuda.is_available()
        self.device_ = torch.device("cuda" if use_cuda else "cpu")
        # Use the fixed base seed instead of offsetting it by the outer fold.
        np.random.seed(self.random_state)
        torch.manual_seed(self.random_state)
        if use_cuda:
            torch.cuda.manual_seed_all(self.random_state)

        self.classes_ = np.unique(y)
        X_val, y_val = eval_set
        train_loader = DataLoader(
            self._dataset(X, y), batch_size=self.batch_size, shuffle=True
        )
        val_loader = DataLoader(
            self._dataset(X_val, y_val), batch_size=self.batch_size, shuffle=False
        )

        self.model_ = TabularNN(input_dim=X.shape[1]).to(self.device_)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.AdamW(self.model_.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.max_epochs, eta_min=1e-5
        )

        best_val_loss = float("inf")
        best_state = None
        for _ in range(self.max_epochs):
            self.model_.train()
            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device_)
                batch_y = batch_y.to(self.device_)
                optimizer.zero_grad()
                loss = criterion(self.model_(batch_x), batch_y)
                loss.backward()
                optimizer.step()

            scheduler.step()

            self.model_.eval()
            val_losses = []
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    logits = self.model_(batch_x.to(self.device_))
                    val_losses.append(criterion(logits, batch_y.to(self.device_)).item())

            # Keep the original unweighted mean of the validation batch losses.
            epoch_val_loss = np.mean(val_losses)
            if epoch_val_loss < best_val_loss:
                best_val_loss = epoch_val_loss
                best_state = deepcopy(self.model_.state_dict())

        self.model_.load_state_dict(best_state)
        return self

    def predict_proba(self, X):
        self.model_.eval()
        inputs = torch.tensor(np.asarray(X), dtype=torch.float32)
        batches = []
        with torch.no_grad():
            for batch in inputs.split(self.batch_size):
                logits = self.model_(batch.to(self.device_))
                batches.append(torch.sigmoid(logits).cpu().numpy().ravel())
        positive = np.concatenate(batches)
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class EqualProbabilityBlend(ClassifierMixin, BaseEstimator):
    """Average the four positive-class probabilities and clip as in the original."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        p_lgb = np.asarray(X["lgb"], dtype=np.float64)
        p_cb = np.asarray(X["cb"], dtype=np.float64)
        p_xgb = np.asarray(X["xgb"], dtype=np.float64)
        p_nn = np.asarray(X["nn"], dtype=np.float64)
        positive = np.clip((p_lgb + p_cb + p_xgb + p_nn) / 4.0, 1e-15, 1 - 1e-15)
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the training CSV read; omit test predictions and submission.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and retain the original five outer folds.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Fit the four models and average their probabilities. The original used
    #    scored rows for booster early stopping and NN checkpoint selection.
    #    A shared stratified 80/20 split within each training fold keeps those
    #    decisions off the scored rows while preserving patience and epoch limits.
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

    # Fit the NN scaler on the fitting rows only, not on the full dataset.
    X_fit_nn = X_fit.astype(np.float32).skb.apply(StandardScaler())
    X_eval_nn = X_fit_nn.skb.applied_estimator.transform(X_eval.astype(np.float32))
    nn_node = X_fit_nn.skb.apply(
        TorchTabularClassifier(batch_size=128, max_epochs=80, random_state=42),
        y=y_fit,
        fit_kwargs={"eval_set": (X_eval_nn, y_val)},
    )

    probs = X_eval[[]].assign(
        lgb=lgb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1],
        cb=cb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1],
        xgb=xgb_node.skb.applied_estimator.predict_proba(X_eval)[:, 1],
        nn=nn_node.skb.applied_estimator.predict_proba(X_eval_nn)[:, 1],
    )
    pred = probs.skb.apply(EqualProbabilityBlend(), y=y_val)

    # 4. Score — report positive log loss. Grid search averages fold scores;
    #    the original pooled all out-of-fold predictions before scoring.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="neg_log_loss"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {-variant_score}")
        print(f"Final Validation Performance: {-search.results_['mean_test_score'].iloc[0]}")
