import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from scipy.optimize import minimize
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

train_df = pd.read_csv("./input/train.csv")
test_df = pd.read_csv("./input/test.csv")

target_col = "Activity"
feature_cols = [c for c in train_df.columns if c != target_col]
X = train_df[feature_cols]
y = train_df[target_col]
X_test = test_df[feature_cols]

folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_lgb = np.zeros(len(train_df))
oof_xgb = np.zeros(len(train_df))
test_lgb = np.zeros(len(test_df))
test_xgb = np.zeros(len(test_df))

for trn_idx, val_idx in folds.split(X, y):
    X_tr, y_tr = X.iloc[trn_idx], y.iloc[trn_idx]
    X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]

    model_lgb = lgb.LGBMClassifier(
        n_estimators=1500, learning_rate=0.03, num_leaves=31,
        random_state=42, verbose=-1, n_jobs=-1,
    )
    model_lgb.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    oof_lgb[val_idx] = model_lgb.predict_proba(X_va)[:, 1]
    test_lgb += model_lgb.predict_proba(X_test)[:, 1] / 5

    model_xgb = xgb.XGBClassifier(
        n_estimators=1500, learning_rate=0.03, max_depth=6,
        tree_method="hist", eval_metric="logloss",
        early_stopping_rounds=50, random_state=42,
    )
    model_xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    oof_xgb[val_idx] = model_xgb.predict_proba(X_va)[:, 1]
    test_xgb += model_xgb.predict_proba(X_test)[:, 1] / 5

oof_matrix = np.column_stack([oof_lgb, oof_xgb])
test_matrix = np.column_stack([test_lgb, test_xgb])


def ensemble_loss(weights):
    w = np.asarray(weights) / np.sum(weights)
    return log_loss(y, np.clip(oof_matrix @ w, 1e-15, 1.0 - 1e-15))


res = minimize(
    ensemble_loss, [0.5, 0.5], method="SLSQP",
    bounds=[(0, 1), (0, 1)],
    constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
)
best_weights = res.x / np.sum(res.x)

oof_preds = np.clip(oof_matrix @ best_weights, 1e-15, 1.0 - 1e-15)
test_preds = np.clip(test_matrix @ best_weights, 1e-15, 1.0 - 1e-15)
pd.DataFrame({"Activity": test_preds}).to_csv("submission.csv", index=False)
print(f"Final Validation Performance: {log_loss(y, oof_preds)}")
