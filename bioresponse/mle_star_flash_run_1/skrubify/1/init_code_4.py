from copy import deepcopy

import numpy as np
import pandas as pd
import skrub
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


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


class TabularNNClassifier(ClassifierMixin, BaseEstimator):
    def __init__(
        self, batch_size=128, max_epochs=80, validation_fraction=0.2, random_state=42
    ):
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.validation_fraction = validation_fraction
        self.random_state = random_state

    def fit(self, X, y):
        np.random.seed(self.random_state)
        torch.manual_seed(self.random_state)
        use_cuda = torch.cuda.is_available()
        if use_cuda:
            torch.cuda.manual_seed_all(self.random_state)
        self.device_ = torch.device("cuda" if use_cuda else "cpu")
        self.classes_ = np.unique(y)

        # Select the checkpoint on an inner split, not on the scored outer fold.
        X_fit, X_val, y_fit, y_val = train_test_split(
            X,
            y,
            test_size=self.validation_fraction,
            random_state=self.random_state,
            stratify=y,
        )
        train_dataset = TensorDataset(
            torch.tensor(np.asarray(X_fit), dtype=torch.float32),
            torch.tensor(np.asarray(y_fit), dtype=torch.float32).unsqueeze(1),
        )
        val_dataset = TensorDataset(
            torch.tensor(np.asarray(X_val), dtype=torch.float32),
            torch.tensor(np.asarray(y_val), dtype=torch.float32).unsqueeze(1),
        )
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)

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

            # Match the original's unweighted mean of validation batch losses.
            epoch_val_loss = np.mean(val_losses)
            if epoch_val_loss < best_val_loss:
                best_val_loss = epoch_val_loss
                best_state = deepcopy(self.model_.state_dict())

        self.model_.load_state_dict(best_state)
        return self

    def predict_proba(self, X):
        dataset = TensorDataset(torch.tensor(np.asarray(X), dtype=torch.float32))
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
        batches = []
        self.model_.eval()
        with torch.no_grad():
            for (batch_x,) in loader:
                logits = self.model_(batch_x.to(self.device_))
                batches.append(torch.sigmoid(logits).cpu().numpy().ravel())

        # The original stored the probabilities in a float64 OOF array before clipping.
        positive = np.concatenate(batches).astype(np.float64)
        positive = np.clip(positive, 1e-15, 1.0 - 1e-15)
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the training read; omit test predictions and submission output.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and keep the original five stratified folds.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )

    # 3. Preprocess and fit — learn scaling on each outer training fold rather than
    #    the full dataset. Select the best epoch within that fold's training rows,
    #    using the fixed base seed instead of the original per-fold seed offsets.
    features = X.astype(np.float32).skb.apply(StandardScaler())
    pred = features.skb.apply(
        TabularNNClassifier(
            batch_size=128, max_epochs=80, validation_fraction=0.2, random_state=42
        ),
        y=y,
    )

    # 4. Score — report positive log loss. Grid search averages fold losses;
    #    the original pooled all out-of-fold predictions before computing the loss.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="neg_log_loss"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {-variant_score}")
        print(f"Final Validation Performance: {-search.results_['mean_test_score'].iloc[0]}")
