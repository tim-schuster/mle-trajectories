import unittest
from pathlib import Path
import sys

TOOLS_DIR = Path(__file__).resolve().parents[2]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from skrubify.checks import run_checks
from skrubify.prompt import load_examples


class TestEnsembleChecksAndExamples(unittest.TestCase):
    def test_nested_make_learner_is_rejected(self):
        src = """\
import pandas as pd
import skrub
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedKFold

class OOFBlend(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        learner = plan.skb.make_learner()
        learner.fit({"X": X, "y": y})
        return self
    def predict(self, X):
        return X

with skrub.config_context(eager_data_ops=False):
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["y"]).skb.mark_as_X(cv=StratifiedKFold(5), split_kwargs={})
    pred = X.skb.apply(OOFBlend(), y=y)
    if __name__ == "__main__":
        pred.skb.make_grid_search(n_jobs=1, fitted=True, refit=False, scoring="neg_log_loss")
"""
        report = run_checks(src)
        self.assertTrue(any("make_learner()" in e for e in report.errors), report.errors)

    def test_opaque_multi_model_wrapper_is_rejected(self):
        src = """\
import lightgbm as lgb
import pandas as pd
import skrub
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedKFold

class WrappedEnsemble(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        self.m1_ = lgb.LGBMClassifier().fit(X, y)
        self.m2_ = xgb.XGBClassifier().fit(X, y)
        return self
    def predict(self, X):
        return self.m1_.predict(X)

with skrub.config_context(eager_data_ops=False):
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["y"]).skb.mark_as_X(cv=StratifiedKFold(5), split_kwargs={})
    pred = X.skb.apply(WrappedEnsemble(), y=y)
    if __name__ == "__main__":
        pred.skb.make_grid_search(n_jobs=1, fitted=True, refit=False, scoring="accuracy")
"""
        report = run_checks(src)
        self.assertTrue(any("hides multiple standard models" in e for e in report.errors), report.errors)

    def test_inner_cv_fit_loop_in_wrapper_is_rejected(self):
        src = """\
import pandas as pd
import skrub
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

class OOFTransformer(TransformerMixin, BaseEstimator):
    def fit_transform(self, X, y):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for tr, va in cv.split(X, y):
            LogisticRegression().fit(X.iloc[tr], y.iloc[tr])
        return X
    def transform(self, X):
        return X

with skrub.config_context(eager_data_ops=False):
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["y"]).skb.mark_as_X(cv=StratifiedKFold(5), split_kwargs={})
    pred = X.skb.apply(OOFTransformer(), y=y).skb.apply(LogisticRegression(), y=y)
    if __name__ == "__main__":
        pred.skb.make_grid_search(n_jobs=1, fitted=True, refit=False, scoring="accuracy")
"""
        report = run_checks(src)
        self.assertTrue(any("runs an inner CV" in e for e in report.errors), report.errors)

    def test_nested_make_estimator_is_rejected(self):
        src = """\
import pandas as pd
import skrub
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedKFold

def build_nested(X, y):
    return X.skb.make_estimator()

class NestedWrap(TransformerMixin, BaseEstimator):
    def fit_transform(self, X, y):
        self.m_ = build_nested(X, y)
        return X
    def transform(self, X):
        return X

with skrub.config_context(eager_data_ops=False):
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["y"]).skb.mark_as_X(cv=StratifiedKFold(5), split_kwargs={})
    pred = X.skb.apply(NestedWrap(), y=y)
    if __name__ == "__main__":
        pred.skb.make_grid_search(n_jobs=1, fitted=True, refit=False, scoring="accuracy")
"""
        report = run_checks(src)
        self.assertTrue(any("make_estimator()" in e for e in report.errors), report.errors)

    def test_same_class_multi_model_and_helper_wrapper_are_rejected(self):
        same_cls = """\
import lightgbm as lgb
import pandas as pd
import skrub
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedKFold

class TwoLGBM(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        self.m1_ = lgb.LGBMClassifier(max_depth=3).fit(X, y)
        self.m2_ = lgb.LGBMClassifier(max_depth=8).fit(X, y)
        return self
    def predict(self, X):
        return self.m1_.predict(X)

with skrub.config_context(eager_data_ops=False):
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["y"]).skb.mark_as_X(cv=StratifiedKFold(5), split_kwargs={})
    pred = X.skb.apply(TwoLGBM(), y=y)
    if __name__ == "__main__":
        pred.skb.make_grid_search(n_jobs=1, fitted=True, refit=False, scoring="accuracy")
"""
        via_helper = """\
import lightgbm as lgb
import pandas as pd
import skrub
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedKFold

def make_models():
    return [lgb.LGBMClassifier(), xgb.XGBClassifier()]

class HelperEnsemble(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        self.models_ = [m.fit(X, y) for m in make_models()]
        return self
    def predict(self, X):
        return self.models_[0].predict(X)

with skrub.config_context(eager_data_ops=False):
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["y"]).skb.mark_as_X(cv=StratifiedKFold(5), split_kwargs={})
    pred = X.skb.apply(HelperEnsemble(), y=y)
    if __name__ == "__main__":
        pred.skb.make_grid_search(n_jobs=1, fitted=True, refit=False, scoring="accuracy")
"""
        r_same = run_checks(same_cls)
        r_help = run_checks(via_helper)
        self.assertTrue(any("hides multiple standard models" in e for e in r_same.errors), r_same.errors)
        self.assertTrue(any("hides multiple standard models" in e for e in r_help.errors), r_help.errors)

    def test_str_split_and_meta_calibrator_cv_are_allowed(self):
        str_split = """\
import pandas as pd
import skrub
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder

class SplitEncoder(TransformerMixin, BaseEstimator):
    def fit_transform(self, X, y=None):
        for col in "a,b".split(","):
            OneHotEncoder(sparse_output=False).fit_transform(X[[col]])
        return X
    def transform(self, X):
        return X

with skrub.config_context(eager_data_ops=False):
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["y"]).skb.mark_as_X(cv=StratifiedKFold(5), split_kwargs={})
    pred = X.skb.apply(SplitEncoder()).skb.apply(LogisticRegression(), y=y)
    if __name__ == "__main__":
        pred.skb.make_grid_search(n_jobs=1, fitted=True, refit=False, scoring="accuracy")
"""
        meta_cal = """\
import numpy as np
import pandas as pd
import skrub
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold, StratifiedKFold

class MetaCalibrator(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        cv = KFold(n_splits=5, shuffle=True, random_state=42)
        for tr, va in cv.split(X, y):
            IsotonicRegression(out_of_bounds="clip").fit(X.iloc[tr, 0], y[tr])
        return self
    def predict(self, X):
        return (X.iloc[:, 0] >= 0.5).astype(int)

with skrub.config_context(eager_data_ops=False):
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["y"]).skb.mark_as_X(cv=StratifiedKFold(5), split_kwargs={})
    pred = X.skb.apply(MetaCalibrator(), y=y)
    if __name__ == "__main__":
        pred.skb.make_grid_search(n_jobs=1, fitted=True, refit=False, scoring="accuracy")
"""
        self.assertEqual(run_checks(str_split).errors, [])
        self.assertEqual(run_checks(meta_cal).errors, [])

    def test_raw_space_blend_of_log_target_base_models_passes(self):
        src = """\
import numpy as np
import pandas as pd
import skrub
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, train_test_split

class GetXY(TransformerMixin, BaseEstimator):
    def fit(self, X, y):
        return self
    def fit_transform(self, X, y):
        Xf, Xv, yf, yv = train_test_split(X, y, test_size=0.2, random_state=42)
        return {"X": Xf, "X_val": Xv, "y": yf, "y_val": yv, "X_eval": Xv}
    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None, "X_eval": X}

with skrub.config_context(eager_data_ops=False):
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["y"]).skb.mark_as_X(cv=KFold(5), split_kwargs={})
    X_y = X.skb.apply(GetXY(), y=y, no_wrap=True)
    X_fit = X_y["X"]
    y_fit = X_y.get("y", y)
    X_val = X_y["X_val"]
    y_val = X_y["y_val"]
    X_eval = X_y["X_eval"]
    y_fit_log = y_fit.skb.apply_func(np.log1p)
    r1 = X_fit.skb.apply(Ridge(alpha=1.0), y=y_fit_log)
    r2 = X_fit.skb.apply(Ridge(alpha=10.0), y=y_fit_log)
    p1 = r1.skb.applied_estimator.predict(X_eval).skb.apply_func(np.expm1)
    p2 = r2.skb.applied_estimator.predict(X_eval).skb.apply_func(np.expm1)
    preds = X_eval[[]].assign(r1=p1, r2=p2)
    pred = preds.skb.apply(Ridge(alpha=1.0), y=y_val)
    if __name__ == "__main__":
        pred.skb.make_grid_search(n_jobs=1, fitted=True, refit=False, scoring="neg_root_mean_squared_error")
"""
        report = run_checks(src)
        self.assertEqual(report.errors, [])
        self.assertEqual(report.warnings, [])

    def test_getxy_iloc_tuple_slice_does_not_regress_target_transform(self):
        src = """\
import pandas as pd
import skrub
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

class GetXY(TransformerMixin, BaseEstimator):
    def fit(self, X, y):
        return self
    def fit_transform(self, X, y):
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        tr, va = next(sss.split(X, y))
        X_fit, y_fit = X.iloc[tr], y.iloc[tr]
        X_val, y_val = X.iloc[va], y.iloc[va]
        return {"X": X_fit, "X_val": X_val, "y": y_fit, "y_val": y_val, "X_eval": X_val}
    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None, "X_eval": X}

with skrub.config_context(eager_data_ops=False):
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["y"]).skb.mark_as_X(cv=StratifiedKFold(5), split_kwargs={})
    X_y = X.skb.apply(GetXY(), y=y, no_wrap=True)
    X_fit = X_y["X"]
    y_fit = X_y.get("y", y)
    X_val = X_y["X_val"]
    y_val = X_y["y_val"]
    X_eval = X_y["X_eval"]
    lr = X_fit.skb.apply(LogisticRegression(), y=y_fit)
    p_lr = lr.skb.applied_estimator.predict_proba(X_eval)[:, 1]
    pred = X_eval[[]].assign(lr=p_lr).skb.apply(LogisticRegression(), y=y_val)
    if __name__ == "__main__":
        pred.skb.make_grid_search(n_jobs=1, fitted=True, refit=False, scoring="neg_log_loss")
"""
        report = run_checks(src)
        self.assertEqual(report.errors, [])
        self.assertEqual(report.warnings, [])

    def test_uninverted_target_transform_on_getxy_split_is_rejected(self):
        src = """\
import numpy as np
import pandas as pd
import skrub
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, train_test_split

class GetXY(TransformerMixin, BaseEstimator):
    def fit(self, X, y):
        return self
    def fit_transform(self, X, y):
        Xf, Xv, yf, yv = train_test_split(X, y, test_size=0.2, random_state=42)
        return {"X": Xf, "X_val": Xv, "y": yf, "y_val": yv, "X_eval": Xv}
    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None, "X_eval": X}

with skrub.config_context(eager_data_ops=False):
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["y"]).skb.mark_as_X(cv=KFold(5), split_kwargs={})
    X_y = X.skb.apply(GetXY(), y=y, no_wrap=True)
    X_fit = X_y["X"]
    y_fit = X_y.get("y", y)
    y_fit_log = y_fit.skb.apply_func(np.log1p)
    pred = X_fit.skb.apply(Ridge(alpha=1.0), y=y_fit_log)
    if __name__ == "__main__":
        pred.skb.make_grid_search(n_jobs=1, fitted=True, refit=False, scoring="neg_root_mean_squared_error")
"""
        report = run_checks(src)
        self.assertTrue(any("TRANSFORMED target" in e for e in report.errors), report.errors)

    def test_log_space_meta_without_eval_mode_is_rejected(self):
        src = """\
import numpy as np
import pandas as pd
import skrub
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, train_test_split

class GetXY(TransformerMixin, BaseEstimator):
    def fit(self, X, y):
        return self
    def fit_transform(self, X, y):
        Xf, Xv, yf, yv = train_test_split(X, y, test_size=0.2, random_state=42)
        return {"X": Xf, "X_val": Xv, "y": yf, "y_val": yv, "X_eval": Xv}
    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None, "X_eval": X}

with skrub.config_context(eager_data_ops=False):
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["y"]).skb.mark_as_X(cv=KFold(5), split_kwargs={})
    X_y = X.skb.apply(GetXY(), y=y, no_wrap=True)
    X_fit = X_y["X"]
    y_fit = X_y.get("y", y)
    X_val = X_y["X_val"]
    y_val = X_y["y_val"]
    X_eval = X_y["X_eval"]
    y_fit_log = y_fit.skb.apply_func(np.log1p)
    y_val_log = y_val.skb.apply_func(np.log1p)
    r1 = X_fit.skb.apply(Ridge(alpha=1.0), y=y_fit_log)
    p1 = r1.skb.applied_estimator.predict(X_eval)
    preds = X_eval[[]].assign(r1=p1)
    pred = preds.skb.apply(Ridge(alpha=1.0), y=y_val_log)
    if __name__ == "__main__":
        pred.skb.make_grid_search(n_jobs=1, fitted=True, refit=False, scoring="neg_root_mean_squared_error")
"""
        report = run_checks(src)
        self.assertTrue(any("TRANSFORMED target" in e for e in report.errors), report.errors)

    def test_upstream_supervised_transformer_does_not_mask_uninverted_applied_estimator(self):
        src = """\
import numpy as np
import pandas as pd
import skrub
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import TargetEncoder

class GetXY(TransformerMixin, BaseEstimator):
    def fit(self, X, y):
        return self
    def fit_transform(self, X, y):
        Xf, Xv, yf, yv = train_test_split(X, y, test_size=0.2, random_state=42)
        return {"X": Xf, "X_val": Xv, "y": yf, "y_val": yv, "X_eval": Xv}
    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None, "X_eval": X}

with skrub.config_context(eager_data_ops=False):
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["y"]).skb.mark_as_X(cv=KFold(5), split_kwargs={})
    X_enc = X.skb.apply(TargetEncoder(), y=y)
    X_y = X_enc.skb.apply(GetXY(), y=y, no_wrap=True)
    X_fit = X_y["X"]
    y_fit = X_y.get("y", y)
    X_eval = X_y["X_eval"]
    y_fit_log = y_fit.skb.apply_func(np.log1p)
    r1 = X_fit.skb.apply(Ridge(alpha=1.0), y=y_fit_log)
    pred = r1.skb.applied_estimator.predict(X_eval)
    if __name__ == "__main__":
        pred.skb.make_grid_search(n_jobs=1, fitted=True, refit=False, scoring="neg_root_mean_squared_error")
"""
        report = run_checks(src)
        self.assertTrue(any("TRANSFORMED target" in e for e in report.errors), report.errors)

    def test_all_loaded_examples_pass_checks(self):
        examples = load_examples()
        self.assertGreaterEqual(len(examples), 3)
        for ex in examples:
            with self.subTest(example=ex.name):
                report = run_checks(ex.skrubified, original=ex.source)
                self.assertEqual(report.errors, [])
                self.assertEqual(report.warnings, [])

    def test_fixed_weight_classifier_blend_passes_and_scores_all_metrics(self):
        src = """\
import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedKFold

class FixedWeightedBlend(ClassifierMixin, BaseEstimator):
    def __init__(self, weights=(0.3, 0.7)):
        self.weights = weights
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self
    def predict_proba(self, X):
        w = np.asarray(self.weights, dtype=np.float64)
        w = w / w.sum()
        pos = np.clip(np.asarray(X, dtype=np.float64) @ w, 1e-15, 1.0 - 1e-15)
        return np.column_stack((1.0 - pos, pos))
    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

with skrub.config_context(eager_data_ops=False):
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["y"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        split_kwargs={},
    )
    lgb_node = X.skb.apply(lgb.LGBMClassifier(n_estimators=20, random_state=42, verbose=-1), y=y)
    xgb_node = X.skb.apply(xgb.XGBClassifier(n_estimators=20, random_state=42, eval_metric="logloss"), y=y)
    p_lgb = lgb_node.skb.applied_estimator.predict_proba(X)[:, 1]
    p_xgb = xgb_node.skb.applied_estimator.predict_proba(X)[:, 1]
    probs = X[[]].assign(lgb=p_lgb, xgb=p_xgb)
    pred = probs.skb.apply(FixedWeightedBlend(weights=(0.3, 0.7)), y=y)
    if __name__ == "__main__":
        pred.skb.make_grid_search(n_jobs=1, fitted=True, refit=False, scoring="roc_auc")
"""
        report = run_checks(src)
        self.assertEqual(report.errors, [])
        self.assertEqual(report.warnings, [])

    def test_single_model_wrapper_helper_if_else_and_non_skb_make_estimator_pass(self):
        helper_and_make_estimator = """\
import lightgbm as lgb
import pandas as pd
import skrub
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedKFold

class WeightedLGBM(ClassifierMixin, BaseEstimator):
    def make_estimator(self, cw):
        return lgb.LGBMClassifier(n_estimators=50, class_weight=cw, verbose=-1)
    def fit(self, X, y):
        self.model_ = self.make_estimator("balanced").fit(X, y)
        return self
    def predict(self, X):
        return self.model_.predict(X)

with skrub.config_context(eager_data_ops=False):
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["y"]).skb.mark_as_X(cv=StratifiedKFold(5), split_kwargs={})
    pred = X.skb.apply(WeightedLGBM(), y=y)
    if __name__ == "__main__":
        pred.skb.make_grid_search(n_jobs=1, fitted=True, refit=False, scoring="accuracy")
"""
        if_else_branch = """\
import lightgbm as lgb
import pandas as pd
import skrub
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedKFold

class AdaptiveLGBM(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        if len(y) > 100:
            self.model_ = lgb.LGBMClassifier(num_leaves=31, verbose=-1)
        else:
            self.model_ = lgb.LGBMClassifier(num_leaves=7, verbose=-1)
        self.model_.fit(X, y)
        return self
    def predict(self, X):
        return self.model_.predict(X)

with skrub.config_context(eager_data_ops=False):
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["y"]).skb.mark_as_X(cv=StratifiedKFold(5), split_kwargs={})
    pred = X.skb.apply(AdaptiveLGBM(), y=y)
    if __name__ == "__main__":
        pred.skb.make_grid_search(n_jobs=1, fitted=True, refit=False, scoring="accuracy")
"""
        self.assertEqual(run_checks(helper_and_make_estimator).errors, [])
        self.assertEqual(run_checks(if_else_branch).errors, [])

    def test_opaque_wrapper_bypasses_are_rejected(self):
        helper_inner_cv = """\
import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedKFold

def fit_oof(X, y):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    return [lgb.LGBMClassifier(verbose=-1).fit(X.iloc[tr], y.iloc[tr]) for tr, _ in cv.split(X, y)]

class OOFBagged(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        self.models_ = fit_oof(X, y)
        self.classes_ = np.unique(y)
        return self
    def predict(self, X):
        return self.models_[0].predict(X)

with skrub.config_context(eager_data_ops=False):
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["y"]).skb.mark_as_X(cv=StratifiedKFold(5), split_kwargs={})
    pred = X.skb.apply(OOFBagged(), y=y)
    if __name__ == "__main__":
        pred.skb.make_grid_search(n_jobs=1, fitted=True, refit=False, scoring="accuracy")
"""
        init_cv_param = """\
import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedKFold

class OOFParamCV(ClassifierMixin, BaseEstimator):
    def __init__(self, cv):
        self.cv = cv
    def fit(self, X, y):
        self.models_ = []
        for tr, _ in self.cv.split(X, y):
            self.models_.append(lgb.LGBMClassifier(verbose=-1).fit(X.iloc[tr], y.iloc[tr]))
        self.classes_ = np.unique(y)
        return self
    def predict(self, X):
        return self.models_[0].predict(X)

with skrub.config_context(eager_data_ops=False):
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["y"]).skb.mark_as_X(cv=StratifiedKFold(5), split_kwargs={})
    pred = X.skb.apply(OOFParamCV(cv=StratifiedKFold(5)), y=y)
    if __name__ == "__main__":
        pred.skb.make_grid_search(n_jobs=1, fitted=True, refit=False, scoring="accuracy")
"""
        injected_models = """\
import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold

class OpaqueBlend(ClassifierMixin, BaseEstimator):
    def __init__(self, estimators):
        self.estimators = estimators
    def fit(self, X, y):
        self.models_ = [clone(e).fit(X, y) for e in self.estimators]
        self.classes_ = np.unique(y)
        return self
    def predict(self, X):
        return self.models_[0].predict(X)

with skrub.config_context(eager_data_ops=False):
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["y"]).skb.mark_as_X(cv=StratifiedKFold(5), split_kwargs={})
    pred = X.skb.apply(OpaqueBlend([lgb.LGBMClassifier(), xgb.XGBClassifier()]), y=y)
    if __name__ == "__main__":
        pred.skb.make_grid_search(n_jobs=1, fitted=True, refit=False, scoring="accuracy")
"""
        no_mixin_reg = """\
import lightgbm as lgb
import pandas as pd
import skrub
import xgboost as xgb
from sklearn.base import BaseEstimator
from sklearn.model_selection import KFold

class NoMixinRegEnsemble(BaseEstimator):
    def fit(self, X, y):
        self.m1_ = lgb.LGBMRegressor(verbose=-1).fit(X, y)
        self.m2_ = xgb.XGBRegressor().fit(X, y)
        return self
    def predict(self, X):
        return 0.5 * self.m1_.predict(X) + 0.5 * self.m2_.predict(X)

with skrub.config_context(eager_data_ops=False):
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["y"]).skb.mark_as_X(cv=KFold(5), split_kwargs={})
    pred = X.skb.apply(NoMixinRegEnsemble(), y=y)
    if __name__ == "__main__":
        pred.skb.make_grid_search(n_jobs=1, fitted=True, refit=False, scoring="neg_root_mean_squared_error")
"""
        cvp_wrapper = """\
import lightgbm as lgb
import pandas as pd
import skrub
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

class CrossValOOF(TransformerMixin, BaseEstimator):
    def fit_transform(self, X, y):
        self.model_ = lgb.LGBMClassifier(n_estimators=20, verbose=-1)
        oof = cross_val_predict(self.model_, X, y, cv=5, method="predict_proba")[:, 1]
        self.model_.fit(X, y)
        return pd.DataFrame({"lgb": oof}, index=X.index)
    def transform(self, X):
        return pd.DataFrame({"lgb": self.model_.predict_proba(X)[:, 1]}, index=X.index)

with skrub.config_context(eager_data_ops=False):
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["y"]).skb.mark_as_X(cv=StratifiedKFold(5), split_kwargs={})
    pred = X.skb.apply(CrossValOOF(), y=y).skb.apply(LogisticRegression(), y=y)
    if __name__ == "__main__":
        pred.skb.make_grid_search(n_jobs=1, fitted=True, refit=False, scoring="neg_log_loss")
"""
        for label, src in (
            ("helper_inner_cv", helper_inner_cv),
            ("init_cv_param", init_cv_param),
            ("injected_models", injected_models),
            ("no_mixin_reg", no_mixin_reg),
            ("cvp_wrapper", cvp_wrapper),
        ):
            with self.subTest(case=label):
                self.assertNotEqual(run_checks(src).errors, [])

    def test_platt_meta_calibrator_inner_cv_is_allowed(self):
        src = """\
import numpy as np
import pandas as pd
import skrub
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold

class PlattMetaCalibrator(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        cv = KFold(n_splits=5, shuffle=True, random_state=42)
        for tr, _ in cv.split(X, y):
            LogisticRegression().fit(X.iloc[tr], y[tr])
        return self
    def predict(self, X):
        return (X.iloc[:, 0] >= 0.5).astype(int)

with skrub.config_context(eager_data_ops=False):
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["y"]).skb.mark_as_X(cv=StratifiedKFold(5), split_kwargs={})
    pred = X.skb.apply(PlattMetaCalibrator(), y=y)
    if __name__ == "__main__":
        pred.skb.make_grid_search(n_jobs=1, fitted=True, refit=False, scoring="accuracy")
"""
        self.assertEqual(run_checks(src).errors, [])

    def test_target_transform_dataflow_edge_cases(self):
        header = """\
import numpy as np
import pandas as pd
import skrub
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import TargetEncoder

class GetXY(TransformerMixin, BaseEstimator):
    def fit(self, X, y):
        return self
    def fit_transform(self, X, y):
        Xf, Xv, yf, yv = train_test_split(X, y, test_size=0.2, random_state=42)
        return {"X": Xf, "X_val": Xv, "y": yf, "y_val": yv, "X_eval": Xv}
    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None, "X_eval": X}
"""
        direct_xy_log = header + """\
with skrub.config_context(eager_data_ops=False):
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["y"]).skb.mark_as_X(cv=KFold(5), split_kwargs={})
    X_y = X.skb.apply(GetXY(), y=y, no_wrap=True)
    X_fit = X_y["X"]
    X_eval = X_y["X_eval"]
    y_fit_log = X_y["y"].skb.apply_func(np.log1p)
    y_val_log = X_y["y_val"].skb.apply_func(np.log1p)
    r1 = X_fit.skb.apply(Ridge(alpha=1.0), y=y_fit_log)
    p1 = r1.skb.applied_estimator.predict(X_eval)
    pred = X_eval[[]].assign(r1=p1).skb.apply(Ridge(alpha=1.0), y=y_val_log)
    if __name__ == "__main__":
        pred.skb.make_grid_search(n_jobs=1, fitted=True, refit=False, scoring="neg_root_mean_squared_error")
"""
        unrelated_later_raw = header + """\
with skrub.config_context(eager_data_ops=False):
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["y"]).skb.mark_as_X(cv=KFold(5), split_kwargs={})
    X_y = X.skb.apply(GetXY(), y=y, no_wrap=True)
    X_fit = X_y["X"]
    y_fit = X_y.get("y", y)
    X_eval = X_y["X_eval"]
    y_fit_log = y_fit.skb.apply_func(np.log1p)
    r1 = X_fit.skb.apply(Ridge(alpha=1.0), y=y_fit_log)
    X_enc = X_fit.skb.apply(TargetEncoder(), y=y_fit)
    pred = r1.skb.applied_estimator.predict(X_eval)
    if __name__ == "__main__":
        pred.skb.make_grid_search(n_jobs=1, fitted=True, refit=False, scoring="neg_root_mean_squared_error")
"""
        chained_raw_blend = header + """\
with skrub.config_context(eager_data_ops=False):
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["y"]).skb.mark_as_X(cv=KFold(5), split_kwargs={})
    X_y = X.skb.apply(GetXY(), y=y, no_wrap=True)
    X_fit = X_y["X"]
    y_fit = X_y.get("y", y)
    y_val = X_y["y_val"]
    X_eval = X_y["X_eval"]
    y_fit_log = y_fit.skb.apply_func(np.log1p)
    p1 = X_fit.skb.apply(Ridge(alpha=1.0), y=y_fit_log).skb.applied_estimator.predict(X_eval).skb.apply_func(np.expm1)
    pred = X_eval[[]].assign(r1=p1).skb.apply(Ridge(alpha=1.0), y=y_val)
    if __name__ == "__main__":
        pred.skb.make_grid_search(n_jobs=1, fitted=True, refit=False, scoring="neg_root_mean_squared_error")
"""
        fixed_raw_blend = header + """\
with skrub.config_context(eager_data_ops=False):
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["y"]).skb.mark_as_X(cv=KFold(5), split_kwargs={})
    X_y = X.skb.apply(GetXY(), y=y, no_wrap=True)
    X_fit = X_y["X"]
    y_fit = X_y.get("y", y)
    X_eval = X_y["X_eval"]
    y_fit_log = y_fit.skb.apply_func(np.log1p)
    r1 = X_fit.skb.apply(Ridge(alpha=1.0), y=y_fit_log)
    r2 = X_fit.skb.apply(Ridge(alpha=10.0), y=y_fit_log)
    p1 = r1.skb.applied_estimator.predict(X_eval).skb.apply_func(np.expm1)
    p2 = r2.skb.applied_estimator.predict(X_eval).skb.apply_func(np.expm1)
    pred = 0.5 * p1 + 0.5 * p2
    if __name__ == "__main__":
        pred.skb.make_grid_search(n_jobs=1, fitted=True, refit=False, scoring="neg_root_mean_squared_error")
"""
        meta_helper_above = header + """\
def blend(preds, y_val):
    return preds.skb.apply(Ridge(alpha=1.0), y=y_val)

with skrub.config_context(eager_data_ops=False):
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["y"]).skb.mark_as_X(cv=KFold(5), split_kwargs={})
    X_y = X.skb.apply(GetXY(), y=y, no_wrap=True)
    X_fit = X_y["X"]
    y_fit = X_y.get("y", y)
    y_val = X_y["y_val"]
    X_eval = X_y["X_eval"]
    y_fit_log = y_fit.skb.apply_func(np.log1p)
    r1 = X_fit.skb.apply(Ridge(alpha=1.0), y=y_fit_log)
    p1 = r1.skb.applied_estimator.predict(X_eval).skb.apply_func(np.expm1)
    pred = blend(X_eval[[]].assign(r1=p1), y_val)
    if __name__ == "__main__":
        pred.skb.make_grid_search(n_jobs=1, fitted=True, refit=False, scoring="neg_root_mean_squared_error")
"""
        self.assertTrue(any("TRANSFORMED target" in e for e in run_checks(direct_xy_log).errors))
        self.assertTrue(any("TRANSFORMED target" in e for e in run_checks(unrelated_later_raw).errors))
        self.assertEqual(run_checks(chained_raw_blend).errors, [])
        self.assertEqual(run_checks(fixed_raw_blend).errors, [])
        self.assertEqual(run_checks(meta_helper_above).errors, [])


if __name__ == "__main__":
    unittest.main()
