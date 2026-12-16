import sys
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[2]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from skrubify.checks import run_checks


def _minimal_plan(body: str, *, imports: str = "", defs: str = "", scoring: str = "r2") -> str:
    extra_imports = f"{imports}\n" if imports else ""
    extra_defs = f"\n{defs}\n" if defs else ""
    return (
        "import pandas as pd\n"
        "import skrub\n"
        "from sklearn.model_selection import KFold\n"
        f"{extra_imports}"
        f"{extra_defs}\n"
        "with skrub.config_context(eager_data_ops=False):\n"
        '    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)\n'
        '    y = data["y"].skb.mark_as_y()\n'
        '    X = data.drop(columns=["y"]).skb.mark_as_X(cv=KFold(5), split_kwargs={})\n'
        f"{body}\n"
        '    if __name__ == "__main__":\n'
        f'        pred.skb.make_grid_search(n_jobs=1, fitted=True, refit=False, scoring="{scoring}")\n'
    )


class TestThreadArgCheck(unittest.TestCase):
    def test_adding_thread_cap_when_original_has_none_is_error(self):
        original = """\
import lightgbm as lgb
from catboost import CatBoostRegressor
model = lgb.LGBMRegressor(n_estimators=100)
cb = CatBoostRegressor(iterations=100)
"""
        lgb_cand = _minimal_plan(
            "    pred = X.skb.apply(lgb.LGBMRegressor(n_estimators=100, n_jobs=1), y=y)",
            imports="import lightgbm as lgb",
        )
        cb_cand = _minimal_plan(
            "    pred = X.skb.apply(CatBoostRegressor(iterations=100, thread_count=4), y=y)",
            imports="from catboost import CatBoostRegressor",
        )
        r_lgb = run_checks(lgb_cand, original=original)
        r_cb = run_checks(cb_cand, original=original)
        self.assertTrue(any("n_jobs=1" in e for e in r_lgb.errors), r_lgb.errors)
        self.assertTrue(any("thread_count=4" in e for e in r_cb.errors), r_cb.errors)

    def test_altering_thread_cap_in_call_dict_or_subscript_is_error(self):
        original = """\
import lightgbm as lgb
model = lgb.LGBMRegressor(n_estimators=100, n_jobs=-1)
"""
        via_call = _minimal_plan(
            "    pred = X.skb.apply(lgb.LGBMRegressor(n_estimators=100, n_jobs=4), y=y)",
            imports="import lightgbm as lgb",
        )
        via_dict = _minimal_plan(
            '    params = {"n_estimators": 100, "n_jobs": 4}\n'
            "    pred = X.skb.apply(lgb.LGBMRegressor(**params), y=y)",
            imports="import lightgbm as lgb",
        )
        via_subscript = _minimal_plan(
            '    params = {"n_estimators": 100}\n'
            '    params["nthread"] = 4\n'
            "    pred = X.skb.apply(xgb.XGBRegressor(**params), y=y)",
            imports="import xgboost as xgb",
        )
        for label, cand in (("call", via_call), ("dict", via_dict), ("subscript", via_subscript)):
            with self.subTest(case=label):
                report = run_checks(cand, original=original)
                self.assertTrue(any("=4" in e for e in report.errors), report.errors)

    def test_native_nthread_translated_to_sklearn_n_jobs_passes(self):
        original = """\
import xgboost as xgb
params = {"eta": 0.05, "nthread": 4}
bst = xgb.train(params, dtrain, num_boost_round=100)
"""
        cand = _minimal_plan(
            "    pred = X.skb.apply(xgb.XGBRegressor(learning_rate=0.05, n_estimators=100, n_jobs=4), y=y)",
            imports="import xgboost as xgb",
        )
        report = run_checks(cand, original=original)
        self.assertEqual(report.errors, [])
        self.assertEqual(report.warnings, [])

    def test_contract_make_grid_search_n_jobs_1_passes_when_original_has_none(self):
        original = """\
from sklearn.ensemble import RandomForestRegressor
model = RandomForestRegressor(n_estimators=50)
"""
        cand = _minimal_plan(
            "    pred = X.skb.apply(RandomForestRegressor(n_estimators=50), y=y)",
            imports="from sklearn.ensemble import RandomForestRegressor",
        )
        report = run_checks(cand, original=original)
        self.assertEqual(report.errors, [])
        self.assertEqual(report.warnings, [])

    def test_self_forwarding_and_module_constant_matching_default_pass(self):
        original = """\
import lightgbm as lgb
N_JOBS = 8
model = lgb.LGBMRegressor(n_estimators=50, n_jobs=N_JOBS)
"""
        wrapper_def = """\
class CustomLGBM(RegressorMixin, BaseEstimator):
    def __init__(self, n_jobs=8):
        self.n_jobs = n_jobs
    def fit(self, X, y):
        self.model_ = lgb.LGBMRegressor(n_estimators=50, n_jobs=self.n_jobs).fit(X, y)
        return self
    def predict(self, X):
        return self.model_.predict(X)
"""
        cand = _minimal_plan(
            "    pred = X.skb.apply(CustomLGBM(), y=y)",
            imports=(
                "import lightgbm as lgb\n"
                "from sklearn.base import BaseEstimator, RegressorMixin"
            ),
            defs=wrapper_def,
        )
        report = run_checks(cand, original=original)
        self.assertEqual(report.errors, [])
        self.assertEqual(report.warnings, [])

    def test_dropping_original_thread_arg_warns_not_errors(self):
        original = """\
import lightgbm as lgb
model = lgb.LGBMRegressor(n_estimators=100, n_jobs=-1)
"""
        cand = _minimal_plan(
            "    pred = X.skb.apply(lgb.LGBMRegressor(n_estimators=100), y=y)",
            imports="import lightgbm as lgb",
        )
        report = run_checks(cand, original=original)
        self.assertEqual(report.errors, [])
        self.assertTrue(any("-1" in w for w in report.warnings), report.warnings)

    def test_original_none_does_not_fire(self):
        cand = _minimal_plan(
            "    pred = X.skb.apply(lgb.LGBMRegressor(n_estimators=100, n_jobs=4), y=y)",
            imports="import lightgbm as lgb",
        )
        report = run_checks(cand, original=None)
        self.assertEqual(report.errors, [])
        self.assertEqual(report.warnings, [])

    def test_cpu_count_call_matches_across_aliases(self):
        original = """\
import os
import lightgbm as lgb
model = lgb.LGBMRegressor(n_jobs=os.cpu_count())
"""
        cand = _minimal_plan(
            "    pred = X.skb.apply(lgb.LGBMRegressor(n_jobs=multiprocessing.cpu_count()), y=y)",
            imports="import multiprocessing\nimport lightgbm as lgb",
        )
        report = run_checks(cand, original=original)
        self.assertEqual(report.errors, [])
        self.assertEqual(report.warnings, [])

    def test_multiline_string_expressions_do_not_disable_thread_check(self):
        original = '''\
import lightgbm as lgb
NOTES = """
line one
line two
"""
model = lgb.LGBMRegressor(n_estimators=100)
'''
        cand = _minimal_plan(
            '    NOTES = """\n    line one\n    line two\n    """\n'
            "    pred = X.skb.apply(lgb.LGBMRegressor(n_estimators=100, n_jobs=1), y=y)",
            imports="import lightgbm as lgb",
        )
        report = run_checks(cand, original=original)
        self.assertTrue(any("n_jobs=1" in e for e in report.errors), report.errors)


class TestMercedesPatterns(unittest.TestCase):
    def test_builtin_stacking_and_voting_pass_directly(self):
        stack_cand = _minimal_plan(
            "    est = StackingRegressor(\n"
            '        estimators=[("r1", Ridge(alpha=1.0)), ("r2", Ridge(alpha=10.0))],\n'
            "        final_estimator=Ridge(alpha=1.0),\n"
            "    )\n"
            "    pred = X.skb.apply(est, y=y)",
            imports=(
                "from sklearn.ensemble import StackingRegressor\n"
                "from sklearn.linear_model import Ridge"
            ),
        )
        vote_cand = _minimal_plan(
            "    est = VotingClassifier(\n"
            '        estimators=[("l1", LogisticRegression()), ("l2", LogisticRegression(C=0.5))],\n'
            '        voting="soft",\n'
            "    )\n"
            "    pred = X.skb.apply(est, y=y)",
            imports=(
                "from sklearn.ensemble import VotingClassifier\n"
                "from sklearn.linear_model import LogisticRegression"
            ),
            scoring="roc_auc",
        )
        for label, cand in (("StackingRegressor", stack_cand), ("VotingClassifier", vote_cand)):
            with self.subTest(estimator=label):
                report = run_checks(cand)
                self.assertEqual(report.errors, [])
                self.assertEqual(report.warnings, [])

    def test_transformed_target_regressor_passes(self):
        defs = """\
class ShiftLogTarget(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.shift_ = float(abs(np.min(X)) + 1.0)
        return self
    def transform(self, X):
        return np.log1p(np.asarray(X, dtype=float) + self.shift_)
    def inverse_transform(self, X):
        return np.expm1(np.asarray(X, dtype=float)) - self.shift_
"""
        cand = _minimal_plan(
            "    model = TransformedTargetRegressor(regressor=Ridge(alpha=1.0), transformer=ShiftLogTarget())\n"
            "    pred = X.skb.apply(model, y=y)",
            imports=(
                "import numpy as np\n"
                "from sklearn.base import BaseEstimator, TransformerMixin\n"
                "from sklearn.compose import TransformedTargetRegressor\n"
                "from sklearn.linear_model import Ridge"
            ),
            defs=defs,
        )
        report = run_checks(cand)
        self.assertEqual(report.errors, [])
        self.assertEqual(report.warnings, [])

    def test_target_shift_log_anchored_on_X_passes(self):
        defs = """\
class TargetShiftLog(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.shift_ = float(abs(np.min(y)) + 1.0)
        return self
    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return np.log1p(np.asarray(y, dtype=float) + self.shift_)
    def transform(self, X):
        return None
    def invert(self, pred):
        return np.expm1(pred) - self.shift_

def invert_predictions(pred, tx, mode):
    if mode == "fit":
        return None
    return tx.invert(pred)
"""
        cand = _minimal_plan(
            "    y_state = X.skb.apply(TargetShiftLog(), y=y, no_wrap=True)\n"
            "    pred_log = X.skb.apply(Ridge(alpha=1.0), y=y_state)\n"
            "    pred = pred_log.skb.apply_func(invert_predictions, y_state.skb.applied_estimator, skrub.eval_mode())",
            imports=(
                "import numpy as np\n"
                "from sklearn.base import BaseEstimator, TransformerMixin\n"
                "from sklearn.linear_model import Ridge"
            ),
            defs=defs,
        )
        report = run_checks(cand)
        self.assertEqual(report.errors, [])
        self.assertEqual(report.warnings, [])


if __name__ == "__main__":
    unittest.main()
