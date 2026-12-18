import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
import lightgbm as lgb
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
import xgboost as xgb

# Load training data
train_path = './input/train.csv'
train_df = pd.read_csv(train_path)

target_col = 'Activity'
feature_cols = [col for col in train_df.columns if col != target_col]

X = train_df[feature_cols]
y = train_df[target_col]

# Stratified K-Fold setup
n_splits = 5
folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

# OOF prediction arrays
oof_lgb = np.zeros(len(train_df))
oof_cb = np.zeros(len(train_df))
oof_xgb = np.zeros(len(train_df))

# Model Hyperparameters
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

# Cross-validation training loop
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

    # Train CatBoost
    model_cb = CatBoostClassifier(**cb_params)
    model_cb.fit(
        X_train, y_train,
        eval_set=(X_val, y_val),
        early_stopping_rounds=50,
        verbose=False
    )
    oof_cb[val_idx] = model_cb.predict_proba(X_val)[:, 1]

    # Train XGBoost
    model_xgb = xgb.XGBClassifier(**xgb_params)
    model_xgb.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )
    oof_xgb[val_idx] = model_xgb.predict_proba(X_val)[:, 1]

# Define ablation configurations
ablations = {
    'Full Ensemble (LGBM + CatBoost + XGBoost)': (oof_lgb + oof_cb + oof_xgb) / 3.0,
    'Ablation: Standalone LightGBM': oof_lgb,
    'Ablation: Standalone CatBoost': oof_cb,
    'Ablation: Standalone XGBoost': oof_xgb,
    'Ablation: Without LightGBM (CatBoost + XGBoost)': (oof_cb + oof_xgb) / 2.0,
    'Ablation: Without CatBoost (LightGBM + XGBoost)': (oof_lgb + oof_xgb) / 2.0,
    'Ablation: Without XGBoost (LightGBM + CatBoost)': (oof_lgb + oof_cb) / 2.0,
}

# Evaluate log loss for each ablation
scores = {}
print("--- Ablation Study Results ---")
for name, preds in ablations.items():
    score = log_loss(y, preds)
    scores[name] = score
    print(f"{name}: Log Loss = {score:.5f}")

baseline_score = scores['Full Ensemble (LGBM + CatBoost + XGBoost)']

# Calculate impact of removing individual models from ensemble (drop in performance)
removal_impacts = {
    'LightGBM': scores['Ablation: Without LightGBM (CatBoost + XGBoost)'] - baseline_score,
    'CatBoost': scores['Ablation: Without CatBoost (LightGBM + XGBoost)'] - baseline_score,
    'XGBoost': scores['Ablation: Without XGBoost (LightGBM + CatBoost)'] - baseline_score,
}

# Identify key contributor
most_critical_component = max(removal_impacts, key=removal_impacts.get)

print("\n--- Contribution Analysis ---")
for model_name, loss_increase in removal_impacts.items():
    print(f"Removing {model_name} degrades Log Loss by: +{loss_increase:.5f}")

print(f"\nConclusion: {most_critical_component} contributes the most to overall performance, as removing it causes the largest loss degradation.")