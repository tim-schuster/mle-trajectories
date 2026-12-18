import sys
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[2]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from skrubify.checks import run_checks


def _minimal_plan(
    body: str,
    *,
    imports: str = "",
    defs: str = "",
    scoring: str = "r2",
    engine: str = "skrub",
    search_n_jobs: int = 1,
) -> str:
    extra_imports = f"{imports}\n" if imports else ""
    extra_defs = f"\n{defs}\n" if defs else ""
    skrub_import = "import stratum as skrub" if engine == "stratum" else "import skrub"
    if engine == "stratum":
        score_block = (
            '    if __name__ == "__main__":\n'
            "        with skrub.config(scheduler=True):\n"
            f'            search = pred.skb.make_grid_search(n_jobs={search_n_jobs}, fitted=True, refit=False, scoring="{scoring}")\n'
            '        print(search.results_["scores"][0])\n'
        )
    else:
        score_block = (
            '    if __name__ == "__main__":\n'
            f'        pred.skb.make_grid_search(n_jobs={search_n_jobs}, fitted=True, refit=False, scoring="{scoring}")\n'
        )
    return (
        "import pandas as pd\n"
        f"{skrub_import}\n"
        "from sklearn.model_selection import KFold\n"
        f"{extra_imports}"
        f"{extra_defs}\n"
        "with skrub.config_context(eager_data_ops=False):\n"
        '    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)\n'
        '    y = data["y"].skb.mark_as_y()\n'
        '    X = data.drop(columns=["y"]).skb.mark_as_X(cv=KFold(5), split_kwargs={})\n'
        f"{body}\n"
        f"{score_block}"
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

    def test_explicit_none_and_overridden_or_unused_defaults(self):
        orig_none = """\
import lightgbm as lgb
model = lgb.LGBMRegressor(n_estimators=100, n_jobs=None)
"""
        cand_no_arg = _minimal_plan(
            "    pred = X.skb.apply(lgb.LGBMRegressor(n_estimators=100), y=y)",
            imports="import lightgbm as lgb",
        )
        cand_explicit_none = _minimal_plan(
            "    pred = X.skb.apply(lgb.LGBMRegressor(n_estimators=100, n_jobs=None), y=y)",
            imports="import lightgbm as lgb",
        )
        orig_no_arg = """\
import lightgbm as lgb
model = lgb.LGBMRegressor(n_estimators=100)
"""
        for label, cand, orig in (
            ("orig_none_cand_omitted", cand_no_arg, orig_none),
            ("orig_omitted_cand_none", cand_explicit_none, orig_no_arg),
        ):
            with self.subTest(case=label):
                r = run_checks(cand, original=orig)
                self.assertEqual(r.errors, [])
                self.assertEqual(r.warnings, [])

        init_none_def = """\
class CustomLGBM(RegressorMixin, BaseEstimator):
    def __init__(self, n_jobs=None):
        self.n_jobs = n_jobs
    def fit(self, X, y):
        self.model_ = lgb.LGBMRegressor(n_jobs=self.n_jobs).fit(X, y)
        return self
    def predict(self, X):
        return self.model_.predict(X)
"""
        cand_init_none = _minimal_plan(
            "    pred = X.skb.apply(CustomLGBM(), y=y)",
            imports="import lightgbm as lgb\nfrom sklearn.base import BaseEstimator, RegressorMixin",
            defs=init_none_def,
        )
        r = run_checks(cand_init_none, original=orig_no_arg)
        self.assertEqual(r.errors, [])
        self.assertEqual(r.warnings, [])

        orig_4 = """\
import lightgbm as lgb
model = lgb.LGBMRegressor(n_estimators=50, n_jobs=4)
"""
        override_def = """\
class CustomLGBM(RegressorMixin, BaseEstimator):
    def __init__(self, n_jobs=1):
        self.n_jobs = n_jobs
    def fit(self, X, y):
        self.model_ = lgb.LGBMRegressor(n_estimators=50, n_jobs=self.n_jobs).fit(X, y)
        return self
    def predict(self, X):
        return self.model_.predict(X)
"""
        cand_override = _minimal_plan(
            "    pred = X.skb.apply(CustomLGBM(n_jobs=4), y=y)",
            imports="import lightgbm as lgb\nfrom sklearn.base import BaseEstimator, RegressorMixin",
            defs=override_def,
        )
        r = run_checks(cand_override, original=orig_4)
        self.assertEqual(r.errors, [])
        self.assertEqual(r.warnings, [])

        orig_helper = """\
import lightgbm as lgb
def make_model(n_jobs=1):
    return lgb.LGBMRegressor(n_estimators=50, n_jobs=n_jobs)
model = make_model(4)
"""
        cand_faithful = _minimal_plan(
            "    pred = X.skb.apply(lgb.LGBMRegressor(n_estimators=50, n_jobs=4), y=y)",
            imports="import lightgbm as lgb",
        )
        cand_buggy = _minimal_plan(
            "    pred = X.skb.apply(lgb.LGBMRegressor(n_estimators=50, n_jobs=1), y=y)",
            imports="import lightgbm as lgb",
        )
        r_ok = run_checks(cand_faithful, original=orig_helper)
        self.assertEqual(r_ok.errors, [])
        self.assertEqual(r_ok.warnings, [])
        r_bad = run_checks(cand_buggy, original=orig_helper)
        self.assertTrue(any("n_jobs=1" in e for e in r_bad.errors), r_bad.errors)

    def test_lexical_scoping_reassignment_chains_unpacking_cfg_and_argparse(self):
        orig_two_funcs = """\
import lightgbm as lgb
import xgboost as xgb
def f1():
    n_jobs = 4
    return lgb.LGBMRegressor(n_jobs=n_jobs)
def f2():
    n_jobs = 8
    return xgb.XGBRegressor(n_jobs=n_jobs)
"""
        cand_two = _minimal_plan(
            "    p1 = X.skb.apply(lgb.LGBMRegressor(n_jobs=4), y=y)\n"
            "    pred = X.skb.apply(xgb.XGBRegressor(n_jobs=8), y=y)",
            imports="import lightgbm as lgb\nimport xgboost as xgb",
        )
        r = run_checks(cand_two, original=orig_two_funcs)
        self.assertEqual(r.errors, [])
        self.assertEqual(r.warnings, [])

        orig_neg1 = """\
import lightgbm as lgb
model = lgb.LGBMRegressor(n_jobs=-1)
"""
        cand_reassigned = _minimal_plan(
            "    n_jobs = -1\n"
            "    p1 = X.skb.apply(lgb.LGBMRegressor(n_jobs=n_jobs), y=y)\n"
            "    n_jobs = 1\n"
            "    pred = X.skb.apply(lgb.LGBMRegressor(n_jobs=n_jobs), y=y)",
            imports="import lightgbm as lgb",
        )
        r = run_checks(cand_reassigned, original=orig_neg1)
        self.assertTrue(any("n_jobs=1" in e for e in r.errors), r.errors)

        orig_chain = """\
import lightgbm as lgb
THREADS = 4
N_JOBS = THREADS
arr = [0] * 10
arr[N_JOBS] = 0
model = lgb.LGBMRegressor(n_jobs=N_JOBS)
"""
        cand_4 = _minimal_plan(
            "    pred = X.skb.apply(lgb.LGBMRegressor(n_jobs=4), y=y)",
            imports="import lightgbm as lgb",
        )
        r = run_checks(cand_4, original=orig_chain)
        self.assertEqual(r.errors, [])
        self.assertEqual(r.warnings, [])

        orig_unpack = """\
import lightgbm as lgb
import xgboost as xgb
a, b = 4, 8
m1 = lgb.LGBMRegressor(n_jobs=a)
m2 = xgb.XGBRegressor(n_jobs=b)
"""
        r = run_checks(cand_two, original=orig_unpack)
        self.assertEqual(r.errors, [])
        self.assertEqual(r.warnings, [])

        orig_cfg = """\
import lightgbm as lgb
class CFG:
    n_jobs = 4
model = lgb.LGBMRegressor(n_jobs=CFG.n_jobs)
"""
        r = run_checks(cand_4, original=orig_cfg)
        self.assertEqual(r.errors, [])
        self.assertEqual(r.warnings, [])

        orig_argparse = """\
import argparse
import lightgbm as lgb
parser = argparse.ArgumentParser()
parser.add_argument("--n-jobs", type=int, default=4)
args = parser.parse_args()
model = lgb.LGBMRegressor(n_jobs=args.n_jobs)
"""
        r = run_checks(cand_4, original=orig_argparse)
        self.assertEqual(r.errors, [])
        self.assertEqual(r.warnings, [])

    def test_contract_make_grid_search_and_outer_sklearn_cv_wrappers(self):
        orig_lgb_neg1 = """\
import lightgbm as lgb
model = lgb.LGBMRegressor(n_jobs=-1)
"""
        cand_bad_search = _minimal_plan(
            "    pred = X.skb.apply(lgb.LGBMRegressor(n_jobs=-1), y=y)",
            imports="import lightgbm as lgb",
            search_n_jobs=-1,
        )
        r = run_checks(cand_bad_search, original=orig_lgb_neg1)
        self.assertTrue(any("make_grid_search" in e for e in r.errors), r.errors)

        for wrapper in ("GridSearchCV", "RandomizedSearchCV"):
            orig_outer = f"""\
import lightgbm as lgb
from sklearn.model_selection import {wrapper}
gs = {wrapper}(lgb.LGBMRegressor(), {{"max_depth": [3, 5]}}, n_jobs=-1)
"""
            cand_clean = _minimal_plan(
                "    pred = X.skb.apply(lgb.LGBMRegressor(), y=y)",
                imports="import lightgbm as lgb",
            )
            cand_leaked = _minimal_plan(
                "    pred = X.skb.apply(lgb.LGBMRegressor(n_jobs=-1), y=y)",
                imports="import lightgbm as lgb",
            )
            with self.subTest(wrapper=wrapper):
                r_ok = run_checks(cand_clean, original=orig_outer)
                self.assertEqual(r_ok.errors, [])
                self.assertEqual(r_ok.warnings, [])
                r_bad = run_checks(cand_leaked, original=orig_outer)
                self.assertTrue(any("n_jobs=-1" in e for e in r_bad.errors), r_bad.errors)

    def test_multi_model_family_attribution_and_param_validation(self):
        orig_lgb_only_cap = """\
import lightgbm as lgb
from catboost import CatBoostRegressor
m1 = lgb.LGBMRegressor(n_jobs=1)
m2 = CatBoostRegressor(iterations=100)
"""
        cand_added_cb = _minimal_plan(
            "    p1 = X.skb.apply(lgb.LGBMRegressor(n_jobs=1), y=y)\n"
            "    pred = X.skb.apply(CatBoostRegressor(iterations=100, thread_count=1), y=y)",
            imports="import lightgbm as lgb\nfrom catboost import CatBoostRegressor",
        )
        r = run_checks(cand_added_cb, original=orig_lgb_only_cap)
        self.assertTrue(any("thread_count=1" in e for e in r.errors), r.errors)

        orig_distinct = """\
import lightgbm as lgb
import xgboost as xgb
m1 = lgb.LGBMRegressor(n_jobs=4)
m2 = xgb.XGBRegressor(n_jobs=-1)
"""
        cand_swapped = _minimal_plan(
            "    p1 = X.skb.apply(lgb.LGBMRegressor(n_jobs=-1), y=y)\n"
            "    pred = X.skb.apply(xgb.XGBRegressor(n_jobs=4), y=y)",
            imports="import lightgbm as lgb\nimport xgboost as xgb",
        )
        r = run_checks(cand_swapped, original=orig_distinct)
        self.assertTrue(any("n_jobs=-1" in e for e in r.errors), r.errors)
        self.assertTrue(any("n_jobs=4" in e for e in r.errors), r.errors)

        orig_lgb1_xgb4 = """\
import lightgbm as lgb
import xgboost as xgb
m1 = lgb.LGBMRegressor(n_jobs=1)
m2 = xgb.XGBRegressor(n_jobs=4)
"""
        cand_xgb_altered = _minimal_plan(
            "    p1 = X.skb.apply(lgb.LGBMRegressor(n_jobs=1), y=y)\n"
            "    pred = X.skb.apply(xgb.XGBRegressor(n_jobs=1), y=y)",
            imports="import lightgbm as lgb\nimport xgboost as xgb",
        )
        r = run_checks(cand_xgb_altered, original=orig_lgb1_xgb4)
        self.assertTrue(any("n_jobs=1" in e for e in r.errors), r.errors)

        orig_both4 = """\
import lightgbm as lgb
import xgboost as xgb
m1 = lgb.LGBMRegressor(n_jobs=4)
m2 = xgb.XGBRegressor(n_jobs=4)
"""
        cand_drop_xgb = _minimal_plan(
            "    p1 = X.skb.apply(lgb.LGBMRegressor(n_jobs=4), y=y)\n"
            "    pred = X.skb.apply(xgb.XGBRegressor(), y=y)",
            imports="import lightgbm as lgb\nimport xgboost as xgb",
        )
        r = run_checks(cand_drop_xgb, original=orig_both4)
        self.assertEqual(r.errors, [])
        self.assertTrue(any("xgb" in w and "4" in w for w in r.warnings), r.warnings)

        orig_xgb4 = """\
import xgboost as xgb
m = xgb.XGBRegressor(n_jobs=4)
"""
        cand_wrong_param = _minimal_plan(
            "    pred = X.skb.apply(xgb.XGBRegressor(thread_count=4), y=y)",
            imports="import xgboost as xgb",
        )
        r = run_checks(cand_wrong_param, original=orig_xgb4)
        self.assertTrue(
            any("thread_count=4" in e and "not a valid thread parameter for xgb" in e for e in r.errors),
            r.errors,
        )

        orig_shared_dict = """\
import lightgbm as lgb
params = {"n_estimators": 50, "n_jobs": -1}
m = lgb.LGBMRegressor(**params)
"""
        cand_expanded = _minimal_plan(
            "    p1 = X.skb.apply(lgb.LGBMRegressor(n_estimators=50, n_jobs=-1), y=y)\n"
            "    pred = X.skb.apply(lgb.LGBMRegressor(n_estimators=100, n_jobs=-1), y=y)",
            imports="import lightgbm as lgb",
        )
        r = run_checks(cand_expanded, original=orig_shared_dict)
        self.assertEqual(r.errors, [])
        self.assertEqual(r.warnings, [])

    def test_lgb_native_num_thread_singular_translates_to_n_jobs(self):
        original = """\
import lightgbm as lgb
bst = lgb.train({"num_thread": 4, "learning_rate": 0.05}, dtrain)
"""
        cand = _minimal_plan(
            "    pred = X.skb.apply(lgb.LGBMRegressor(learning_rate=0.05, n_jobs=4), y=y)",
            imports="import lightgbm as lgb",
        )
        r = run_checks(cand, original=original)
        self.assertEqual(r.errors, [])
        self.assertEqual(r.warnings, [])

    def test_attr_write_setdefault_dynamic_exprs_and_lambda_default_caught(self):
        original = """\
import lightgbm as lgb
model = lgb.LGBMRegressor(n_estimators=100)
"""
        cases = (
            (
                "attr_write",
                "    m = lgb.LGBMRegressor(n_estimators=100)\n"
                "    m.n_jobs = 1\n"
                "    pred = X.skb.apply(m, y=y)",
                "import lightgbm as lgb",
            ),
            (
                "setdefault",
                '    params = {"n_estimators": 100}\n'
                '    params.setdefault("n_jobs", 1)\n'
                "    pred = X.skb.apply(lgb.LGBMRegressor(**params), y=y)",
                "import lightgbm as lgb",
            ),
            (
                "cpu_count_or_1",
                "    pred = X.skb.apply(lgb.LGBMRegressor(n_jobs=os.cpu_count() or 1), y=y)",
                "import os\nimport lightgbm as lgb",
            ),
            (
                "min_cpu_count",
                "    pred = X.skb.apply(lgb.LGBMRegressor(n_jobs=min(4, os.cpu_count() or 4)), y=y)",
                "import os\nimport lightgbm as lgb",
            ),
            (
                "int_cast",
                "    pred = X.skb.apply(lgb.LGBMRegressor(n_jobs=int(1)), y=y)",
                "import lightgbm as lgb",
            ),
            (
                "lambda_default",
                "    fn = lambda n_jobs=1: lgb.LGBMRegressor(n_jobs=n_jobs)\n"
                "    pred = X.skb.apply(fn(), y=y)",
                "import lightgbm as lgb",
            ),
        )
        for label, body, imports in cases:
            with self.subTest(case=label):
                cand = _minimal_plan(body, imports=imports)
                r = run_checks(cand, original=original)
                self.assertNotEqual(r.errors, [], f"expected error for {label}")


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

    def test_transformed_target_regressor_variable_positional_and_dual_use(self):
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
        imports = (
            "import numpy as np\n"
            "from sklearn.base import BaseEstimator, TransformerMixin\n"
            "from sklearn.compose import TransformedTargetRegressor\n"
            "from sklearn.linear_model import Ridge"
        )
        kw_inline = _minimal_plan(
            "    model = TransformedTargetRegressor(regressor=Ridge(alpha=1.0), transformer=ShiftLogTarget())\n"
            "    pred = X.skb.apply(model, y=y)",
            imports=imports,
            defs=defs,
        )
        kw_var_chain = _minimal_plan(
            "    tx = ShiftLogTarget()\n"
            "    tx2 = tx\n"
            "    model = TransformedTargetRegressor(regressor=Ridge(alpha=1.0), transformer=tx2)\n"
            "    pred = X.skb.apply(model, y=y)",
            imports=imports,
            defs=defs,
        )
        pos_arg = _minimal_plan(
            "    model = TransformedTargetRegressor(Ridge(alpha=1.0), ShiftLogTarget())\n"
            "    pred = X.skb.apply(model, y=y)",
            imports=imports,
            defs=defs,
        )
        for label, cand in (("kw_inline", kw_inline), ("kw_var_chain", kw_var_chain), ("pos_arg", pos_arg)):
            with self.subTest(case=label):
                report = run_checks(cand)
                self.assertEqual(report.errors, [])
                self.assertEqual(report.warnings, [])

        dual_use = _minimal_plan(
            "    tx = ShiftLogTarget()\n"
            "    X_t = X.skb.apply(tx)\n"
            "    model = TransformedTargetRegressor(regressor=Ridge(alpha=1.0), transformer=tx)\n"
            "    pred = X_t.skb.apply(model, y=y)",
            imports=imports,
            defs=defs,
        )
        r_dual = run_checks(dual_use)
        self.assertEqual(r_dual.errors, [])
        self.assertTrue(any("ShiftLogTarget.transform returns np.log1p" in w for w in r_dual.warnings), r_dual.warnings)

    def test_target_shift_log_dict_recipe_passes_skrub_and_stratum_checks(self):
        defs = """\
class TargetShiftLog(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.shift_ = float(abs(np.min(y)) + 1.0)
        return self
    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return {
            "y_t": np.log1p(np.asarray(y, dtype=float) + self.shift_),
            "tx": self,
        }
    def transform(self, X):
        return {"y_t": None, "tx": self}
    def invert(self, pred):
        return np.expm1(pred) - self.shift_

def invert_predictions(pred, tx, mode):
    if mode == "fit":
        return None
    return tx.invert(pred)
"""
        body = (
            "    y_state = X.skb.apply(TargetShiftLog(), y=y, no_wrap=True)\n"
            '    y_t = y_state["y_t"]\n'
            "    pred_log = X.skb.apply(Ridge(alpha=1.0), y=y_t)\n"
            '    pred = pred_log.skb.apply_func(invert_predictions, y_state["tx"], skrub.eval_mode())'
        )
        imports = (
            "import numpy as np\n"
            "from sklearn.base import BaseEstimator, TransformerMixin\n"
            "from sklearn.linear_model import Ridge"
        )
        for engine in ("skrub", "stratum"):
            with self.subTest(engine=engine):
                cand = _minimal_plan(body, imports=imports, defs=defs, engine=engine)
                report = run_checks(cand, engine=engine)
                self.assertEqual(report.errors, [])
                self.assertEqual(report.warnings, [])

    def test_uninverted_target_shift_log_rejected_and_feature_tx_allowed(self):
        imports = (
            "import numpy as np\n"
            "from sklearn.base import BaseEstimator, TransformerMixin\n"
            "from sklearn.linear_model import Ridge"
        )
        dict_defs = """\
class TargetShiftLog(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.shift_ = float(abs(np.min(y)) + 1.0)
        return self
    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return {"y_t": np.log1p(np.asarray(y, dtype=float) + self.shift_), "tx": self}
    def transform(self, X):
        return {"y_t": None, "tx": self}
"""
        uninv_dict = _minimal_plan(
            "    y_state = X.skb.apply(TargetShiftLog(), y=y, no_wrap=True)\n"
            '    y_t = y_state["y_t"]\n'
            "    pred = X.skb.apply(Ridge(alpha=1.0), y=y_t)",
            imports=imports,
            defs=dict_defs,
        )
        direct_defs = """\
class TargetShiftLog(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.shift_ = float(abs(np.min(y)) + 1.0)
        return self
    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return np.log1p(np.asarray(y, dtype=float) + self.shift_)
    def transform(self, X):
        return None
"""
        uninv_direct = _minimal_plan(
            "    y_state = X.skb.apply(TargetShiftLog(), y=y, no_wrap=True)\n"
            "    pred = X.skb.apply(Ridge(alpha=1.0), y=y_state)",
            imports=imports,
            defs=direct_defs,
        )
        for label, cand in (("dict", uninv_dict), ("direct", uninv_direct)):
            with self.subTest(case=label):
                report = run_checks(cand)
                self.assertTrue(any("TRANSFORMED target" in e for e in report.errors), report.errors)

        feature_tx_defs = """\
class TopDescriptors(TransformerMixin, BaseEstimator):
    def fit(self, X, y):
        self.cols_ = list(X.columns[:2])
        return self
    def transform(self, X):
        return X[self.cols_]
"""
        feature_tx_plan = _minimal_plan(
            "    top = X.skb.apply(TopDescriptors(), y=y, no_wrap=True)\n"
            "    pred = top.skb.apply(Ridge(alpha=1.0), y=y)",
            imports=imports,
            defs=feature_tx_defs,
        )
        r_feat = run_checks(feature_tx_plan)
        self.assertEqual(r_feat.errors, [])
        self.assertEqual(r_feat.warnings, [])

    def test_section8_target_shift_log_runs_end_to_end_on_skrub_and_stratum(self):
        import os
        import tempfile
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmpdir:
            env = {
                "SKB_DATA_DIRECTORY": os.path.join(tmpdir, "skrub_data"),
                "MPLCONFIGDIR": os.path.join(tmpdir, "mpl"),
            }
            with mock.patch.dict(os.environ, env):
                import numpy as np
                import pandas as pd
                import skrub as skrub_mod
                import stratum as stratum_mod
                from sklearn.base import BaseEstimator, TransformerMixin
                from sklearn.linear_model import Ridge
                from sklearn.model_selection import KFold

                class TargetShiftLog(TransformerMixin, BaseEstimator):
                    def fit(self, X, y=None):
                        self.shift_ = float(abs(np.min(y)) + 1.0)
                        return self

                    def fit_transform(self, X, y=None):
                        self.fit(X, y)
                        return {
                            "y_t": np.log1p(np.asarray(y, dtype=float) + self.shift_),
                            "tx": self,
                        }

                    def transform(self, X):
                        return {"y_t": None, "tx": self}

                    def invert(self, pred):
                        return np.expm1(pred) - self.shift_

                def invert_predictions(pred, tx, mode):
                    if mode == "fit":
                        return None
                    return tx.invert(pred)

                rng = np.random.default_rng(0)
                df = pd.DataFrame({
                    "x1": rng.normal(size=60),
                    "x2": rng.normal(size=60),
                    "y": rng.normal(loc=-2.0, scale=1.5, size=60),
                })

                def build_plan(mod):
                    data = mod.var("data", df)
                    y_node = data["y"].skb.mark_as_y()
                    X_node = data.drop(columns=["y"]).skb.mark_as_X(
                        cv=KFold(n_splits=3, shuffle=True, random_state=42),
                        split_kwargs={},
                    )
                    y_state = X_node.skb.apply(TargetShiftLog(), y=y_node, no_wrap=True)
                    y_t = y_state["y_t"]
                    pred_log = X_node.skb.apply(Ridge(alpha=1.0), y=y_t)
                    return pred_log.skb.apply_func(
                        invert_predictions, y_state["tx"], mod.eval_mode()
                    )

                pred_skrub = build_plan(skrub_mod)
                preview = pred_skrub.skb.preview()
                self.assertEqual(len(preview), len(df))
                search_skrub = pred_skrub.skb.make_grid_search(
                    n_jobs=1, fitted=True, refit=False, scoring="r2"
                )
                score_skrub = float(search_skrub.results_["mean_test_score"].iloc[0])

                learner = pred_skrub.skb.make_learner(fitted=True)
                X_only = df.drop(columns=["y"]).iloc[:10]
                preds_no_y = learner.predict({"_skrub_X": X_only})
                self.assertEqual(len(preds_no_y), 10)
                self.assertTrue(np.all(np.isfinite(preds_no_y)))

                pred_stratum = build_plan(stratum_mod)
                with stratum_mod.config(scheduler=True):
                    search_stratum = pred_stratum.skb.make_grid_search(
                        n_jobs=1, fitted=True, refit=False, scoring="r2"
                    )
                score_stratum = float(search_stratum.results_["scores"][0])
                self.assertAlmostEqual(score_skrub, score_stratum, places=10)

    def test_comment_sicko_regressions(self):
        orig_lgb = (
            "import lightgbm as lgb\n"
            "from sklearn.pipeline import Pipeline\n"
            "from sklearn.preprocessing import StandardScaler\n"
            "def make_pipe(n_jobs=4):\n"
            "    return Pipeline([('s', StandardScaler()), ('m', lgb.LGBMRegressor(n_jobs=n_jobs))])\n"
            "m = make_pipe(n_jobs=4)\n"
        )
        cand_cat_added = _minimal_plan(
            "    m1 = X.skb.apply(lgb.LGBMRegressor(n_jobs=4), y=y)\n"
            "    m2 = X.skb.apply(CatBoostRegressor(thread_count=4), y=y)\n"
            "    pred = m1",
            imports="import lightgbm as lgb\nfrom catboost import CatBoostRegressor",
        )
        r_pipe = run_checks(cand_cat_added, original=orig_lgb)
        self.assertTrue(any("thread_count=4" in e for e in r_pipe.errors), r_pipe.errors)

        orig_branch = (
            "import lightgbm as lgb\n"
            "flag = True\n"
            "if flag:\n"
            "    params = {'n_jobs': 1}\n"
            "else:\n"
            "    params = {'n_jobs': 4}\n"
            "m = lgb.LGBMRegressor(**params)\n"
        )
        cand_branch_ok = _minimal_plan(
            "    m1 = X.skb.apply(lgb.LGBMRegressor(n_jobs=1), y=y)\n"
            "    m2 = X.skb.apply(lgb.LGBMRegressor(n_jobs=4), y=y)\n"
            "    pred = m1",
            imports="import lightgbm as lgb",
        )
        cand_branch_leak = _minimal_plan(
            "    m1 = X.skb.apply(lgb.LGBMRegressor(n_jobs=1), y=y)\n"
            "    m2 = X.skb.apply(CatBoostRegressor(thread_count=1), y=y)\n"
            "    pred = m1",
            imports="import lightgbm as lgb\nfrom catboost import CatBoostRegressor",
        )
        self.assertEqual(run_checks(cand_branch_ok, original=orig_branch).errors, [])
        r_leak = run_checks(cand_branch_leak, original=orig_branch)
        self.assertTrue(any("thread_count=1" in e for e in r_leak.errors), r_leak.errors)

        orig_arg = (
            "import argparse\n"
            "import lightgbm as lgb\n"
            "parser = argparse.ArgumentParser()\n"
            "parser.add_argument('--n-jobs', type=int, default=4)\n"
            "args = parser.parse_args()\n"
            "m = lgb.LGBMRegressor(n_jobs=other.n_jobs)\n"
        )
        cand_arg_leak = _minimal_plan(
            "    pred = X.skb.apply(lgb.LGBMRegressor(n_jobs=4), y=y)",
            imports="import lightgbm as lgb",
        )
        r_arg = run_checks(cand_arg_leak, original=orig_arg)
        self.assertTrue(any("n_jobs=4" in e for e in r_arg.errors), r_arg.errors)

        combined_defs = (
            "class SplitAndLogY(TransformerMixin, BaseEstimator):\n"
            "    def fit(self, X, y=None):\n"
            "        return self\n"
            "    def fit_transform(self, X, y=None):\n"
            "        X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, random_state=42)\n"
            "        return {'X': X_tr, 'X_val': X_va, 'y': np.log1p(y_tr), 'y_val': y_va}\n"
            "    def transform(self, X):\n"
            "        return {'X': X, 'X_val': None, 'y': None, 'y_val': None}\n"
        )
        combined_uninv = _minimal_plan(
            "    parts = X.skb.apply(SplitAndLogY(), y=y, no_wrap=True)\n"
            "    X_fit = parts['X']\n"
            "    y_fit = parts['y']\n"
            "    pred = X_fit.skb.apply(Ridge(alpha=1.0), y=y_fit)",
            imports=(
                "import numpy as np\n"
                "from sklearn.base import BaseEstimator, TransformerMixin\n"
                "from sklearn.linear_model import Ridge\n"
                "from sklearn.model_selection import train_test_split"
            ),
            defs=combined_defs,
        )
        r_comb = run_checks(combined_uninv)
        self.assertTrue(any("TRANSFORMED target" in e for e in r_comb.errors), r_comb.errors)

        non_x_split_defs = (
            "class CustomSplit(TransformerMixin, BaseEstimator):\n"
            "    def fit(self, X, y=None):\n"
            "        return self\n"
            "    def fit_transform(self, X, y=None):\n"
            "        f_tr, f_va, t_tr, t_va = train_test_split(X, y, test_size=0.2, random_state=42)\n"
            "        return {'features': f_tr, 'target': t_tr}\n"
            "    def transform(self, X):\n"
            "        return {'features': X, 'target': None}\n"
        )
        non_x_split = _minimal_plan(
            "    parts = X.skb.apply(CustomSplit(), y=y, no_wrap=True)\n"
            "    f_tr = parts['features']\n"
            "    t_tr = parts.get('target', y)\n"
            "    pred = f_tr.skb.apply(Ridge(alpha=1.0), y=t_tr)",
            imports=(
                "from sklearn.base import BaseEstimator, TransformerMixin\n"
                "from sklearn.linear_model import Ridge\n"
                "from sklearn.model_selection import train_test_split"
            ),
            defs=non_x_split_defs,
        )
        r_nonx = run_checks(non_x_split)
        self.assertEqual(r_nonx.errors, [])
        self.assertEqual(r_nonx.warnings, [])

    def test_fold_seed_tracking_rejected(self):
        bad = _minimal_plan(
            "    cv = KFold(n_splits=5, shuffle=True, random_state=42)\n"
            "    fold_ids = data.skb.apply_func(cv._make_test_folds, data['y'])\n"
            "    X2 = X.assign(__cv_fold__=fold_ids)\n"
            "    pred = X2.drop(columns=['__cv_fold__']).skb.apply(Ridge(), y=y)",
            imports="from sklearn.linear_model import Ridge",
        )
        r = run_checks(bad)
        self.assertTrue(
            any("seed + fold" in e for e in r.errors),
            r.errors,
        )

    def test_duplicate_node_id_caught_at_build_time(self):
        import tempfile
        from pathlib import Path
        from skrubify.validate import build_plan

        src = (
            "import pandas as pd\n"
            "import skrub\n"
            "from sklearn.linear_model import Ridge\n"
            "from sklearn.model_selection import KFold\n"
            "with skrub.config_context(eager_data_ops=False):\n"
            "    data = skrub.as_data_op('train.csv').skb.apply_func(pd.read_csv)\n"
            "    target = data['y']\n"
            "    y = target.skb.mark_as_y()\n"
            "    X = data.drop(columns=['y']).assign(dup=target).skb.mark_as_X(\n"
            "        cv=KFold(n_splits=5, shuffle=True, random_state=42), split_kwargs={}\n"
            "    )\n"
            "    pred = X.skb.apply(Ridge(), y=y)\n"
            "    if __name__ == '__main__':\n"
            "        search = pred.skb.make_grid_search(n_jobs=1, fitted=True, refit=False, scoring='r2')\n"
            "        print(search.results_)\n"
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "dup_id.py"
            p.write_text(src)
            ok, err, _ = build_plan(p)
        self.assertFalse(ok)
        self.assertIn("Node IDs must be unique", err or "")

    def test_cpu_affinity_hack_rejected(self):
        bad_affinity = _minimal_plan(
            "    os.sched_setaffinity(0, {0, 1})\n"
            "    pred = X.skb.apply(Ridge(), y=y)",
            imports="import os\nfrom sklearn.linear_model import Ridge",
        )
        bad_tp = _minimal_plan(
            "    with threadpool_limits(limits=4, user_api='openmp'):\n"
            "        pred = X.skb.apply(Ridge(), y=y)",
            imports="from threadpoolctl import threadpool_limits\nfrom sklearn.linear_model import Ridge",
        )
        for label, cand in (("sched_setaffinity", bad_affinity), ("threadpool_limits", bad_tp)):
            with self.subTest(case=label):
                r = run_checks(cand)
                self.assertTrue(any("CPU affinity or threadpool_limits" in e for e in r.errors), r.errors)

    def test_run_timed_out_property_and_feedback(self):
        from skrubify.checks import CheckReport
        from skrubify.validate import Validation

        v = Validation(
            checks=CheckReport(errors=[], warnings=[]),
            build_ok=True,
            info={"n_nodes": 50, "has_X": True, "has_y": True, "cv": "KFold(n_splits=5)"},
            run_ok=False,
            run_error="the run timed out after 1800s",
        )
        self.assertTrue(v.run_timed_out)
        self.assertFalse(v.ok)
        self.assertIn("RUN TIMED OUT", v.summary())
        self.assertNotIn("RUN FAILED", v.summary())
        fb = v.feedback()
        self.assertIn("timed out", fb)
        self.assertNotIn("breaks once rows flow through it", fb)

    def test_nested_listcomp_splitter_is_not_flagged_as_target_transform(self):
        defs = """\
class StackingSplits(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        return self
    def fit_transform(self, X, y=None):
        labels = np.asarray(y)
        folds = [
            {"X": X.iloc[tr], "y": labels[tr]}
            for tr, _ in KFold(n_splits=2).split(X, labels)
        ]
        return {"folds": folds}
    def transform(self, X):
        return {"folds": [{"X": X, "y": None}, {"X": X, "y": None}]}
"""
        cand = _minimal_plan(
            "    stacking = X.skb.apply(StackingSplits(), y=y, no_wrap=True)\n"
            "    fold = stacking['folds'][0]\n"
            "    y_fold = fold.get('y', y)\n"
            "    pred = fold['X'].skb.apply(Ridge(), y=y_fold)",
            imports=(
                "import numpy as np\n"
                "from sklearn.base import BaseEstimator, TransformerMixin\n"
                "from sklearn.linear_model import Ridge"
            ),
            defs=defs,
        )
        r = run_checks(cand)
        self.assertEqual(r.errors, [])
        self.assertEqual(r.warnings, [])


if __name__ == "__main__":
    unittest.main()
