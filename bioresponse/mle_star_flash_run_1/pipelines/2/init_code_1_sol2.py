import numpy as np
import os
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb

def main():
    train_path = './input/train.csv'
    test_path = './input/test.csv'
    
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path) if os.path.exists(test_path) else None
    
    target_col = 'Activity'
    feature_cols = [c for c in train_df.columns if c != target_col]
    
    X = train_df[feature_cols]
    y = train_df[target_col]
    
    test_X = test_df[feature_cols] if test_df is not None else None
    
    n_splits = 5
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    oof_preds = np.zeros(len(X))
    if test_X is not None:
        test_preds = np.zeros(len(test_X))
    
    params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'boosting_type': 'gbdt',
        'learning_rate': 0.03,
        'num_leaves': 31,
        'feature_fraction': 0.3,
        'bagging_fraction': 0.8,
        'bagging_freq': 1,
        'lambda_l1': 1.0,
        'lambda_l2': 5.0,
        'random_state': 42,
        'verbose': -1,
        'n_estimators': 2000
    }
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
        
        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
        )
        
        val_pred = model.predict_proba(X_val)[:, 1]
        oof_preds[val_idx] = val_pred
        
        if test_X is not None:
            test_preds += model.predict_proba(test_X)[:, 1] / n_splits
            
    oof_loss = log_loss(y, oof_preds)
    
    if test_X is not None:
        submission = pd.DataFrame({target_col: test_preds})
        submission.to_csv('submission.csv', index=False)
        
    print(f"Final Validation Performance: {oof_loss:.5f}")

if __name__ == '__main__':
    main()