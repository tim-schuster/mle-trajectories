import os
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold


def main():
    train_path = './input/train.csv'
    test_path = './input/test.csv'

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    target_col = 'Activity'
    feature_cols = [col for col in train_df.columns if col != target_col]

    X = train_df[feature_cols]
    y = train_df[target_col]
    test_X = test_df[feature_cols]

    n_splits = 5
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(test_X))

    params = {
        'loss_function': 'Logloss',
        'eval_metric': 'Logloss',
        'iterations': 2500,
        'learning_rate': 0.03,
        'depth': 6,
        'rsm': 0.4,
        'l2_leaf_reg': 5.0,
        'random_seed': 42,
        'verbose': False
    }

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

        model = CatBoostClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_set=(X_val, y_val),
            early_stopping_rounds=50,
            verbose=False
        )

        oof_preds[val_idx] = model.predict_proba(X_val)[:, 1]
        test_preds += model.predict_proba(test_X)[:, 1] / n_splits

    final_validation_score = log_loss(y, oof_preds)

    submission = pd.DataFrame({target_col: test_preds})
    submission.to_csv('submission.csv', index=False)

    print(f'Final Validation Performance: {final_validation_score:.5f}')


if __name__ == '__main__':
    main()