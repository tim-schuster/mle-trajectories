import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from catboost import CatBoostClassifier
import lightgbm as lgb
import xgboost as xgb
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

# Set device and random seed for reproducibility
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(42)

# Load data
train_path = './input/train.csv'
test_path = './input/test.csv'

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

target_col = 'Activity'
feature_cols = [col for col in train_df.columns if col != target_col]

X = train_df[feature_cols]
y = train_df[target_col]
X_test = test_df[feature_cols]

# Scale features for Neural Network
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X.values.astype(np.float32))
X_test_scaled = scaler.transform(X_test.values.astype(np.float32))
y_nn = y.values.astype(np.float32)

# Neural Network Architecture for Tabular Data
class TabularNN(nn.Module):
    def __init__(self, input_dim):
        super(TabularNN, self).__init__()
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

# Stratified K-Fold setup
n_splits = 5
folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

# OOF and Test prediction arrays
oof_lgb = np.zeros(len(train_df))
test_lgb = np.zeros(len(test_df))

oof_cb = np.zeros(len(train_df))
test_cb = np.zeros(len(test_df))

oof_xgb = np.zeros(len(train_df))
test_xgb = np.zeros(len(test_df))

oof_nn = np.zeros(len(train_df))
test_nn = np.zeros(len(test_df))

# LightGBM Parameters
lgb_params = {
    'objective': 'binary',
    'metric': 'binary_logloss',
    'boosting_type': 'gbdt',
    'learning_rate': 0.03,
    'num_leaves': 31,
    'max_depth': -1,
    'feature_fraction': 0.6,
    'bagging_fraction': 0.8,
    'bagging_freq': 1,
    'lambda_l1': 0.1,
    'lambda_l2': 1.0,
    'random_state': 42,
    'verbose': -1,
    'n_jobs': -1
}

# CatBoost Parameters
cb_params = {
    'iterations': 1500,
    'learning_rate': 0.03,
    'depth': 6,
    'loss_function': 'Logloss',
    'eval_metric': 'Logloss',
    'rsm': 0.6,
    'l2_leaf_reg': 3.0,
    'random_seed': 42,
    'verbose': False
}

# XGBoost Parameters
xgb_params = {
    'n_estimators': 1500,
    'learning_rate': 0.03,
    'max_depth': 6,
    'subsample': 0.8,
    'colsample_bytree': 0.6,
    'reg_alpha': 0.1,
    'reg_lambda': 1.0,
    'tree_method': 'hist',
    'eval_metric': 'logloss',
    'random_state': 42,
    'early_stopping_rounds': 50
}

# Neural Network Parameters
batch_size = 128
max_epochs = 80
test_tensor_nn = torch.tensor(X_test_scaled, dtype=torch.float32).to(device)

for fold, (trn_idx, val_idx) in enumerate(folds.split(X, y)):
    X_train, y_train = X.iloc[trn_idx], y.iloc[trn_idx]
    X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

    # Train LightGBM
    model_lgb = lgb.LGBMClassifier(**lgb_params, n_estimators=1500)
    model_lgb.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
    )
    oof_lgb[val_idx] = model_lgb.predict_proba(X_val)[:, 1]
    test_lgb += model_lgb.predict_proba(X_test)[:, 1] / n_splits

    # Train CatBoost
    model_cb = CatBoostClassifier(**cb_params)
    model_cb.fit(
        X_train, y_train,
        eval_set=(X_val, y_val),
        early_stopping_rounds=50,
        verbose=False
    )
    oof_cb[val_idx] = model_cb.predict_proba(X_val)[:, 1]
    test_cb += model_cb.predict_proba(X_test)[:, 1] / n_splits

    # Train XGBoost
    model_xgb = xgb.XGBClassifier(**xgb_params)
    model_xgb.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )
    oof_xgb[val_idx] = model_xgb.predict_proba(X_val)[:, 1]
    test_xgb += model_xgb.predict_proba(X_test)[:, 1] / n_splits

    # Train Tabular Neural Network
    set_seed(42 + fold)
    X_train_nn, y_train_nn = X_scaled[trn_idx], y_nn[trn_idx]
    X_val_nn, y_val_nn = X_scaled[val_idx], y_nn[val_idx]

    train_dataset = TensorDataset(torch.tensor(X_train_nn, dtype=torch.float32), torch.tensor(y_train_nn, dtype=torch.float32).unsqueeze(1))
    val_dataset = TensorDataset(torch.tensor(X_val_nn, dtype=torch.float32), torch.tensor(y_val_nn, dtype=torch.float32).unsqueeze(1))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model_nn = TabularNN(input_dim=X_scaled.shape[1]).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model_nn.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)

    best_val_loss = float('inf')
    best_val_preds = None
    best_test_preds = None

    for epoch in range(max_epochs):
        model_nn.train()
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            logits = model_nn(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

        scheduler.step()

        model_nn.eval()
        val_losses = []
        val_preds_list = []
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                logits = model_nn(batch_x)
                loss = criterion(logits, batch_y)
                val_losses.append(loss.item())
                probs = torch.sigmoid(logits)
                val_preds_list.append(probs.cpu().numpy())

        epoch_val_loss = np.mean(val_losses)
        epoch_val_preds = np.vstack(val_preds_list).ravel()

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_val_preds = epoch_val_preds
            with torch.no_grad():
                best_test_preds = torch.sigmoid(model_nn(test_tensor_nn)).cpu().numpy().ravel()

    oof_nn[val_idx] = best_val_preds
    test_nn += best_test_preds / n_splits

# Ensemble predictions across all models
oof_preds = (oof_lgb + oof_cb + oof_xgb + oof_nn) / 4.0
test_preds = (test_lgb + test_cb + test_xgb + test_nn) / 4.0

oof_preds_clipped = np.clip(oof_preds, 1e-15, 1 - 1e-15)
test_preds_clipped = np.clip(test_preds, 1e-15, 1 - 1e-15)

final_validation_score = log_loss(y, oof_preds_clipped)

# Save submission
submission = pd.DataFrame({'Activity': test_preds_clipped})
submission.to_csv('submission.csv', index=False)

print(f'Final Validation Performance: {final_validation_score}')