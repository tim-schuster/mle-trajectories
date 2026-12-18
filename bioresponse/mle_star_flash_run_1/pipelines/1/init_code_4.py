import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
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

# Load dataset
train_path = './input/train.csv'
test_path = './input/test.csv'

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

target_col = 'Activity'
feature_cols = [col for col in train_df.columns if col != target_col]

X = train_df[feature_cols].values.astype(np.float32)
y = train_df[target_col].values.astype(np.float32)
X_test = test_df[feature_cols].values.astype(np.float32)

# Preprocess / Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_test_scaled = scaler.transform(X_test)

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

# Setup 5-fold Stratified Cross-Validation
n_splits = 5
folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

oof_preds = np.zeros(len(train_df))
test_preds = np.zeros(len(test_df))

batch_size = 128
max_epochs = 80

for fold, (trn_idx, val_idx) in enumerate(folds.split(X_scaled, y)):
    set_seed(42 + fold)
    X_train, y_train = X_scaled[trn_idx], y[trn_idx]
    X_val, y_val = X_scaled[val_idx], y[val_idx]

    train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32).unsqueeze(1))
    val_dataset = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.float32).unsqueeze(1))
    test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32).to(device)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = TabularNN(input_dim=X_scaled.shape[1]).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)

    best_val_loss = float('inf')
    best_val_preds = None
    best_test_preds = None

    for epoch in range(max_epochs):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

        scheduler.step()

        # Validation
        model.eval()
        val_losses = []
        val_preds_list = []
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                logits = model(batch_x)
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
                best_test_preds = torch.sigmoid(model(test_tensor)).cpu().numpy().ravel()

    oof_preds[val_idx] = best_val_preds
    test_preds += best_test_preds / n_splits

oof_preds_clipped = np.clip(oof_preds, 1e-15, 1 - 1e-15)
test_preds_clipped = np.clip(test_preds, 1e-15, 1 - 1e-15)

final_validation_score = log_loss(y, oof_preds_clipped)

# Generate submission
submission = pd.DataFrame({'Activity': test_preds_clipped})
submission.to_csv('submission.csv', index=False)

print(f'Final Validation Performance: {final_validation_score}')