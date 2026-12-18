"""Cheap static checks on a candidate skrubified pipeline.

They encode the output contract and the guide's pitfalls (skrub_dataops_summary.md
section 12) as regexes over the source text. They run before the (slower) plan
build, and every failure is fed back to the model verbatim as repair feedback.

Each :class:`Rule` is either a "require" (the pattern MUST match somewhere) or a
"forbid" (it must NOT match). Severity ``error`` triggers a repair round;
``warning`` is reported but accepted.
"""
from __future__ import annotations

import ast
import io
import re
import tokenize
from dataclasses import dataclass

ERROR = "error"
WARNING = "warning"


@dataclass(frozen=True)
class Rule:
    name: str
    kind: str          # "require" | "forbid"
    pattern: str
    message: str
    level: str = ERROR
    # Region where a violation is an ERROR. Outside it, a "forbid" rule still
    # reports, but only as a warning:
    #   "all"      -- the whole file
    #   "plan"     -- inside the `with skrub.config_context(...)` block
    #   "toplevel" -- module level (incl. the plan block), i.e. outside every
    #                 def/class body, where ordinary pandas/sklearn code is fine
    scope: str = "all"

    def check(self, source: str) -> list[str]:
        rx = re.compile(self.pattern, re.MULTILINE)
        if self.kind == "require":
            return [] if rx.search(source) else [self.message]
        return [f"line {source[:m.start()].count(chr(10)) + 1}: {m.group(0).strip()[:80]}"
                f" -- {self.message}" for m in rx.finditer(source)]


RULES: tuple[Rule, ...] = (
    # --- the output contract -------------------------------------------------
    Rule("import-skrub", "require", r"\bimport\b[^\n]*\bskrub\b",
         "the file must `import skrub`."),
    Rule("recorded-read", "require", r"skrub\.(as_data_op|var|X|y)\s*\(",
         "the data load must be recorded in the plan: "
         "`skrub.as_data_op(path).skb.apply_func(pd.read_csv)` "
         "(or skrub.var(...)), never a bare module-level pd.read_csv."),
    Rule("mark-x", "require", r"\.skb\.mark_as_X\s*\(",
         "the design matrix must be marked with `.skb.mark_as_X(cv=...)`."),
    Rule("mark-y", "require", r"\.skb\.mark_as_y\s*\(",
         "the target must be marked with `.skb.mark_as_y()`."),
    Rule("module-pred", "require", r"^\s*pred\s*=",
         "the final prediction node must be assigned to a module-level name `pred`."),
    Rule("eager-off", "require",
         r"config_context\s*\(\s*eager_data_ops\s*=\s*False",
         "wrap the whole plan construction in "
         "`with skrub.config_context(eager_data_ops=False):` so importing the file "
         "builds the graph without touching data."),
    # main-guard is an AST check (_main_guard_check): a regex can neither accept a
    # compound guard nor tell whether the scoring block is INSIDE it.
    Rule("no-argparse", "forbid", r"\bargparse\b|\badd_argument\s*\(",
         "the script takes no command-line arguments -- drop argparse entirely "
         "and guard the scoring block with `if __name__ == \"__main__\":`."),

    # --- leftovers from the original script ----------------------------------
    Rule("manual-split", "forbid", r"\btrain_test_split\s*\(",
         "the manual train/validation split is replaced by the CV splitter on "
         "mark_as_X (use ShuffleSplit(n_splits=1, test_size=...) to mirror a single "
         "hold-out split).", ERROR, "toplevel"),
    Rule("manual-cv-loop", "forbid",
         r"^\s*for\s+.*\bin\b.*\b\w*(skf|kf|cv|splitter|split)\w*\.split\s*\(",
         "the manual fold loop must be removed -- skrub re-runs the whole recorded "
         "plan per fold.", ERROR, "toplevel"),
    Rule("fold-seed-tracking", "forbid",
         r"\._make_test_folds\s*\(|(?:__cv_fold__|__fold_id__|FOLD_COLUMN|FOLD_COL)\b",
         "do not track outer fold indices to reproduce per-fold `seed + fold` "
         "offsets; use the fixed base seed directly on the estimator.",
         ERROR, "all"),
    Rule("cpu-affinity-hack", "forbid",
         r"\bsched_setaffinity\s*\(|\bthreadpool_limits\s*\(",
         "do not inject CPU affinity or threadpool_limits wrappers into a "
         "pipeline; keep estimator parameters as in the original and leave "
         "resource limits to the runner.",
         ERROR, "all"),
    Rule("fold-indexing", "forbid", r"\.iloc\s*\[\s*(train|val|test|valid)_(index|idx)",
         "per-fold row indexing must be removed; the CV splitter owns the splits.", ERROR, "toplevel"),
    Rule("sklearn-cv-helper", "forbid", r"\b(cross_val_score|cross_val_predict)\s*\(",
         "score through make_grid_search on the plan, not sklearn's cross_val_* "
         "helpers.", ERROR, "toplevel"),
    Rule("manual-metric", "forbid",
         r"\b(accuracy_score|mean_squared_error|mean_absolute_error|r2_score|"
         r"roc_auc_score|f1_score|log_loss|balanced_accuracy_score)\s*\(",
         "the metric is expressed as make_grid_search(scoring=\"...\"), not computed "
         "by hand.", WARNING, "toplevel"),
    Rule("submission", "forbid", r"\.to_(csv|parquet)\s*\(",
         "writing predictions/intermediate tables is out of scope -- the deliverable "
         "is a cross-validated score.", ERROR, "toplevel"),
    Rule("test-csv", "forbid", r"""(?:^|["'/\\])test\.csv""",
         "the test set is not part of a scored plan; drop it.", WARNING),
    Rule("chunked-read", "forbid", r"\bchunksize\s*=",
         "a chunked read cannot be recorded as one node -- read the table once "
         "(add .skb.subsample(n=...) for cheap previews).", ERROR, "toplevel"),
    Rule("makedirs", "forbid", r"\bos\.makedirs\s*\(",
         "no output directories are needed.", WARNING),

    # --- guide pitfalls ------------------------------------------------------
    Rule("apply-plain-func", "forbid",
         r"\.skb\.apply\s*\(\s*(np\.|numpy\.|pd\.|pandas\.|lambda\b)",
         ".skb.apply is for scikit-learn estimators only; a plain function goes "
         "through .skb.apply_func / skrub.deferred.", ERROR, "toplevel"),
    Rule("sparse-ohe", "forbid",
         r"OneHotEncoder\s*\((?![^)]*sparse_output\s*=\s*False)[^)]*\)",
         "skrub works on dense data: pass sparse_output=False to OneHotEncoder.",
         WARNING),
    Rule("column-loop", "forbid", r"^\s*for\s+\w+\s+in\s+\w*[Xx]\w*\.columns\b",
         "you cannot loop over columns inside a plan -- use skrub.selectors plus "
         "transformer broadcasting (guide section 6).", ERROR, "plan"),
    Rule("continuous-choice", "forbid", r"\bchoose_(float|int)\s*\(",
         "grid search enumerates DISCRETE values only -- use "
         "skrub.choose_from([...]) with explicit values."),
    Rule("randomized-search", "forbid", r"\bmake_randomized_search\s*\(",
         "score with make_grid_search, not make_randomized_search."),
    Rule("draw-graph-open", "forbid", r"draw_graph\s*\(\s*\)\s*\.open\s*\(",
         "do not open a graph viewer -- it blocks and needs a browser."),
    Rule("deferred-block", "forbid", r"^\s*@skrub\.deferred\b",
         "prefer fine-grained recorded ops over one opaque @skrub.deferred node; "
         "reserve deferred for a single non-recordable call (guide section 4).",
         WARNING),
    Rule("copy-df", "forbid", r"\.copy\s*\(\s*\)",
         "recorded ops are immutable; .copy() is a leftover from in-place pandas "
         "mutation.", WARNING, "plan"),
    Rule("inplace-assign", "forbid",
         r"^\s*(df|X|X_train|data|train_df)\s*\[\s*[\"'][^\"']+[\"']\s*\]\s*=(?!=)",
         "in-place column assignment is not recorded -- use .assign(...) instead.",
         ERROR, "plan"),
)


@dataclass
class CheckReport:
    errors: list[str]
    warnings: list[str]

    @property
    def ok(self) -> bool:
        return not self.errors

    def as_text(self) -> str:
        lines = [f"- ERROR: {m}" for m in self.errors]
        lines += [f"- warning: {m}" for m in self.warnings]
        return "\n".join(lines)


def plan_block(source: str) -> str:
    """Mask everything outside the ``with skrub.config_context(...)`` block.

    Line numbers are preserved. Some rules must only look at the plan itself: a
    custom estimator or a helper function in the same file is ORDINARY pandas
    code, where `.copy()`, in-place assignment and `for col in X.columns` are all
    legitimate -- they are only wrong among recorded ops. If no plan block is
    found, everything is in scope.
    """
    lines = source.splitlines(keepends=True)
    start = None
    for i, line in enumerate(lines):
        if re.search(r"^\s*with\s+.*config_context\s*\(", line):
            start = i
            indent = len(line) - len(line.lstrip())
            break
    if start is None:
        return source
    end = len(lines)
    for j in range(start + 1, len(lines)):
        stripped = lines[j].strip()
        if stripped and (len(lines[j]) - len(lines[j].lstrip())) <= indent:
            end = j
            break
    return "".join(l if start <= k < end else "\n" * l.count("\n")
                   for k, l in enumerate(lines))


def mask_functions(source: str) -> str:
    """Mask the body of every function/method/class, preserving line numbers.

    A manual fold loop, a `train_test_split` or a hand-computed metric is a real
    defect at module level -- but perfectly legitimate INSIDE a custom estimator
    (an inner validation split for early stopping, a scorer's own arithmetic).
    Outside this region such matches degrade to warnings instead of forcing a
    repair round that would delete working code.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source
    lines = source.splitlines(keepends=True)
    keep = [True] * (len(lines) + 1)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for row in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                if row <= len(lines):
                    keep[row] = False
    return "".join(l if keep[i + 1] else "\n" * l.count("\n")
                   for i, l in enumerate(lines))


def mask_method_kwargs(source: str) -> str:
    """Blank the contents of ``fit_kwargs=``-style dicts, preserving line numbers.

    ``.skb.apply(..., fit_kwargs={"eval_set": [(X_val, y_val)], ...})`` is the
    SANCTIONED way to early-stop inside a plan (guide section 7): the eval set is
    carved out of the fold's own training rows by a ``no_wrap=True`` transformer
    and handed to ``fit`` as DataOps. Without this mask the early-stopping rule
    fires on the very pattern the contract now requires, and the repair rounds
    fight the instruction instead of the defect.
    """
    keys = ("fit_kwargs", "fit_transform_kwargs", "transform_kwargs",
            "predict_kwargs", "predict_proba_kwargs", "decision_function_kwargs",
            "score_kwargs")
    out = list(source)
    for key in keys:
        for m in re.finditer(rf"\b{key}\s*=\s*\{{", source):
            depth, i = 0, m.end() - 1
            while i < len(source):
                if source[i] == "{":
                    depth += 1
                elif source[i] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                i += 1
            for j in range(m.start(), min(i + 1, len(source))):
                if out[j] != "\n":
                    out[j] = " "
    return "".join(out)


def mask_sanctioned_split(source: str) -> str:
    """Blank the body of a ``GetXY``-shaped transformer, preserving line numbers.

    Sibling of :func:`mask_method_kwargs`, for the other half of the section 7
    pattern. The transformer that carves the early-stopping eval set out of the
    fold's own training rows necessarily calls ``train_test_split`` (or
    permutes and slices) inside ``fit_transform`` -- so the advisory pass would
    warn "the manual train/validation split is replaced by the CV splitter",
    which is precisely the WRONG advice here: acting on it deletes the eval set
    and with it the early stopping. A class is GetXY-shaped when it defines both
    ``fit_transform`` and ``transform`` and one of them returns a dict.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source
    lines = source.splitlines(keepends=True)
    keep = [True] * (len(lines) + 1)
    for cls in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
        methods = {m.name: m for m in cls.body if isinstance(m, ast.FunctionDef)}
        if not {"fit_transform", "transform"} <= set(methods):
            continue
        returns_dict = any(
            isinstance(r.value, ast.Dict)
            or (isinstance(r.value, ast.Call) and isinstance(r.value.func, ast.Name)
                and r.value.func.id == "dict")
            for name in ("fit_transform", "transform")
            for r in ast.walk(methods[name]) if isinstance(r, ast.Return) and r.value)
        if not returns_dict:
            continue
        for row in range(cls.lineno, (cls.end_lineno or cls.lineno) + 1):
            if row <= len(lines):
                keep[row] = False
    return "".join(l if keep[i + 1] else "\n" * l.count("\n")
                   for i, l in enumerate(lines))


def _complement(source: str, masked: str) -> str:
    """The lines `masked` blanked out -- where a scoped rule is only advisory."""
    src_lines = source.splitlines(keepends=True)
    msk_lines = masked.splitlines(keepends=True)
    return "".join(l if (i >= len(msk_lines) or not msk_lines[i].strip()) else
                   "\n" * l.count("\n") for i, l in enumerate(src_lines))


def _calls(source: str, name: str):
    """Yield ``(lineno, args_text)`` per ``name(...)`` call, brace-balanced.

    Needed because an argument list can contain nested calls
    (``make_grid_search(cv=KFold(3), fitted=True)``), which a flat ``[^)]*``
    regex cannot see past.
    """
    for m in re.finditer(rf"\b{re.escape(name)}\s*\(", source):
        i, depth = m.end(), 1
        while i < len(source) and depth:
            c = source[i]
            depth += (c in "([{") - (c in ")]}")
            i += 1
        yield source[: m.start()].count("\n") + 1, source[m.end(): i - 1]


def _apply_skips_wrap(call: ast.Call) -> bool:
    """``.skb.apply(..., no_wrap=True)``, the dict-returning GetXY form.

    ``how="no_wrap"`` is the argument skrub removed in 0.11. Recognize it so a
    plan written for that spelling still counts as a raw-domain split.
    """
    for kw in call.keywords:
        if (kw.arg == "no_wrap" and isinstance(kw.value, ast.Constant)
                and kw.value.value is True):
            return True
        if (kw.arg == "how" and isinstance(kw.value, ast.Constant)
                and kw.value.value == "no_wrap"):
            return True
    return False


def _apply_estimator_arg(call: ast.Call) -> ast.AST | None:
    if call.args:
        return call.args[0]
    for kw in call.keywords:
        if kw.arg == "estimator":
            return kw.value
    return None


def _unpack_assign_pairs(target: ast.AST, value: ast.AST) -> list[tuple[set[str], ast.AST]]:
    if isinstance(target, ast.Name):
        return [({target.id}, value)]
    if (isinstance(target, (ast.Tuple, ast.List))
            and isinstance(value, (ast.Tuple, ast.List))
            and len(target.elts) == len(value.elts)):
        out: list[tuple[set[str], ast.AST]] = []
        for t_elt, v_elt in zip(target.elts, value.elts):
            out.extend(_unpack_assign_pairs(t_elt, v_elt))
        return out
    return []


def _name_assign_exprs(tree: ast.AST) -> dict[str, list[ast.AST]]:
    out: dict[str, list[ast.AST]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and node.value is not None:
            for t in node.targets:
                for names, rhs in _unpack_assign_pairs(t, node.value):
                    for name in names:
                        out.setdefault(name, []).append(rhs)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            if isinstance(node.target, ast.Name):
                out.setdefault(node.target.id, []).append(node.value)
    return out


def _resolve_direct_classes(
    expr: ast.AST | None,
    class_names: set[str],
    name_exprs: dict[str, list[ast.AST]],
    seen: frozenset[str] = frozenset(),
) -> set[str]:
    if expr is None:
        return set()
    if isinstance(expr, ast.Call):
        cname = _callee_name(expr)
        return {cname} if cname in class_names else set()
    if isinstance(expr, ast.Name):
        if expr.id in class_names:
            return {expr.id}
        if expr.id in seen:
            return set()
        found: set[str] = set()
        for rhs in name_exprs.get(expr.id, ()):
            found |= _resolve_direct_classes(rhs, class_names, name_exprs, seen | {expr.id})
        return found
    return set()


def _resolve_nested_classes(
    expr: ast.AST,
    class_names: set[str],
    name_exprs: dict[str, list[ast.AST]],
    seen: frozenset[str] = frozenset(),
) -> set[str]:
    found: set[str] = set()
    for sub in ast.walk(expr):
        if isinstance(sub, ast.Call):
            cname = _callee_name(sub)
            if cname in class_names:
                found.add(cname)
        elif isinstance(sub, ast.Name):
            if sub.id in class_names:
                found.add(sub.id)
            elif sub.id not in seen and sub.id in name_exprs:
                next_seen = seen | {sub.id}
                for rhs in name_exprs[sub.id]:
                    found |= _resolve_nested_classes(rhs, class_names, name_exprs, next_seen)
    return found


def _classify_no_wrap_class(cls: ast.ClassDef) -> str:
    ft = _method(cls, "fit_transform")
    if ft is None:
        return "other"
    pos_args = list(ft.args.posonlyargs) + list(ft.args.args)
    if len(pos_args) < 3:
        return "other"
    y_param = pos_args[2].arg

    raw_y: set[str] = {y_param}
    transformed_y: set[str] = set()

    def _expr_names(node: ast.AST) -> set[str]:
        return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}

    def _is_raw_y_op(expr: ast.AST) -> bool:
        if isinstance(expr, ast.Name):
            return expr.id in raw_y
        if isinstance(expr, ast.Subscript):
            return _is_raw_y_op(expr.value)
        if isinstance(expr, ast.Attribute) and expr.attr in ("iloc", "loc", "values", "to_numpy"):
            return _is_raw_y_op(expr.value)
        if isinstance(expr, ast.Call):
            cname = _callee_name(expr)
            if cname in ("train_test_split", "asarray", "array", "Series", "reset_index", "copy", "take", "to_numpy"):
                if isinstance(expr.func, ast.Attribute) and _is_raw_y_op(expr.func.value):
                    return True
                return any(_expr_names(a) & raw_y for a in expr.args)
        if isinstance(expr, ast.Dict):
            return any(_is_raw_y_op(v) for v in expr.values)
        if isinstance(expr, (ast.Tuple, ast.List)):
            return any(_is_raw_y_op(e) for e in expr.elts)
        if isinstance(expr, (ast.ListComp, ast.GeneratorExp)):
            return _is_raw_y_op(expr.elt)
        if isinstance(expr, ast.DictComp):
            return _is_raw_y_op(expr.value)
        return False

    def _expr_transforms_y(expr: ast.AST) -> bool:
        if _expr_names(expr) & transformed_y:
            return True
        if not (_expr_names(expr) & raw_y):
            return False
        if isinstance(expr, ast.Dict):
            return any(_expr_transforms_y(v) for v in expr.values)
        if isinstance(expr, (ast.Tuple, ast.List)):
            return any(_expr_transforms_y(e) for e in expr.elts)
        if isinstance(expr, (ast.ListComp, ast.GeneratorExp)):
            return _expr_transforms_y(expr.elt)
        if isinstance(expr, ast.DictComp):
            return _expr_transforms_y(expr.key) or _expr_transforms_y(expr.value)
        if isinstance(expr, ast.Call) and _callee_name(expr) in ("dict", "zip"):
            return any(_expr_transforms_y(a) for a in (*expr.args, *(kw.value for kw in expr.keywords)))
        return not _is_raw_y_op(expr)

    for stmt in ast.walk(ft):
        if not isinstance(stmt, ast.Assign) or stmt.value is None:
            continue
        rhs = stmt.value
        if (isinstance(rhs, ast.Call) and _callee_name(rhs) == "train_test_split"
                and any(_expr_names(a) & raw_y for a in rhs.args)):
            for t in stmt.targets:
                if isinstance(t, (ast.Tuple, ast.List)) and len(t.elts) >= 4:
                    for el in t.elts[2:]:
                        if isinstance(el, ast.Name):
                            raw_y.add(el.id)
                elif isinstance(t, ast.Name):
                    raw_y.add(t.id)
            continue
        for t in stmt.targets:
            for names, sub_rhs in _unpack_assign_pairs(t, rhs):
                if _expr_transforms_y(sub_rhs):
                    transformed_y |= names
                elif _is_raw_y_op(sub_rhs):
                    raw_y |= names

    returns = [r.value for r in ast.walk(ft) if isinstance(r, ast.Return) and r.value is not None]
    if any(_expr_transforms_y(r) for r in returns):
        return "transform_y"
    if any(_expr_names(r) & raw_y for r in returns):
        return "split"
    return "other"


def _target_transform_check(source: str) -> list[tuple[str, str]]:
    """Fit on a transformed target, but never invert it on the predictions?

    The CV score is computed against the node marked by ``mark_as_y``. Fitting on
    a target derived from it (``y = y_raw - 1``, ``np.log1p``, ``astype``, ...)
    without mapping the predictions back therefore scores predictions in the
    WRONG DOMAIN -- silently, with a plan that builds fine and a plausible-looking
    score (e.g. accuracy 0.0 for a label shift). The inverse must be applied to
    the prediction node gated on ``skrub.eval_mode()`` (guide section 8).
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    def names_in(node) -> set[str]:
        return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}

    def marks_y(node) -> bool:
        return any(isinstance(n, ast.Attribute) and n.attr == "mark_as_y"
                   for n in ast.walk(node))

    def is_apply(node) -> bool:
        return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "apply")

    def is_lookup(node, over: set[str]) -> bool:
        """``X_y["y"]`` or ``X_y.get("y", y)`` -- pulling a piece back out."""
        if isinstance(node, ast.Subscript):
            return bool(names_in(node.value) & over)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get"):
            return bool(names_in(node.func.value) & over)
        return False

    def is_y_key(node: ast.AST) -> bool:
        return (isinstance(node, ast.Constant) and isinstance(node.value, str)
                and (node.value == "y" or node.value.startswith("y_")))

    def has_y_split_lookup(node: ast.AST, over: set[str]) -> bool:
        """Expression transforming a target slice pulled straight out of `X_y`."""
        for sub in ast.walk(node):
            if (isinstance(sub, ast.Subscript)
                    and (names_in(sub.value) & over)
                    and is_y_key(sub.slice)):
                return True
            if (isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "get"
                    and (names_in(sub.func.value) & over)
                    and sub.args and is_y_key(sub.args[0])):
                return True
        return False

    def apply_y_expr(call: ast.Call) -> ast.AST | None:
        for kw in call.keywords:
            if kw.arg == "y":
                return kw.value
        return None

    parents: dict[int, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[id(child)] = parent

    local_classes = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
    local_class_names = set(local_classes)
    no_wrap_kinds = {
        name: _classify_no_wrap_class(cls) for name, cls in local_classes.items()
    }
    name_exprs = _name_assign_exprs(tree)

    def _has_skb_attr(node: ast.AST) -> bool:
        return any(isinstance(sub, ast.Attribute) and sub.attr == "skb"
                   for sub in ast.walk(node))

    plan_assign_nodes: list[ast.Assign] = []

    def _collect_plan_assigns(node: ast.AST) -> None:
        if isinstance(node, ast.ClassDef):
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not _has_skb_attr(node):
            return
        if isinstance(node, ast.Assign) and node.value is not None:
            plan_assign_nodes.append(node)
        for child in ast.iter_child_nodes(node):
            _collect_plan_assigns(child)

    _collect_plan_assigns(tree)
    plan_assign_nodes.sort(key=lambda n: n.lineno)

    assigns: list[tuple[set[str], ast.AST]] = []
    for node in plan_assign_nodes:
        for t in node.targets:
            assigns.extend(_unpack_assign_pairs(t, node.value))

    marked: set[str] = set()
    derived: set[str] = set()
    splits: set[str] = set()
    apply_targets: dict[int, set[str]] = {}

    def refs_target(expr: ast.AST | None) -> bool:
        if expr is None:
            return False
        return bool(names_in(expr) & (marked | derived)) or has_y_split_lookup(expr, splits)

    for _ in range(len(assigns) + 1):
        before = (len(marked), len(derived), len(splits))
        for targets, val in assigns:
            if marks_y(val):
                marked |= targets
            elif is_apply(val):
                apply_targets.setdefault(id(val), set()).update(targets)
                if _apply_skips_wrap(val):
                    est_classes = _resolve_direct_classes(
                        _apply_estimator_arg(val), local_class_names, name_exprs
                    )
                    if est_classes:
                        kinds = {no_wrap_kinds[c] for c in est_classes}
                        if "transform_y" in kinds:
                            if refs_target(apply_y_expr(val)) or (
                                bool(names_in(val.func.value) & marked)
                                or has_y_split_lookup(val.func.value, splits)
                            ):
                                derived |= targets
                        elif "split" in kinds:
                            splits |= targets
                    elif (
                        bool(names_in(val.func.value) & marked)
                        or has_y_split_lookup(val.func.value, splits)
                    ):
                        derived |= targets
                    else:
                        splits |= targets
            elif is_lookup(val, splits):
                marked |= targets
                splits |= targets
            elif isinstance(val, ast.Name):
                if val.id in derived:
                    derived |= targets
                elif val.id in marked:
                    marked |= targets
                elif val.id in splits:
                    splits |= targets
            elif (
                (names_in(val) & (marked | derived))
                or has_y_split_lookup(val, splits)
            ) and not isinstance(val, ast.Attribute):
                derived |= targets
        if (len(marked), len(derived), len(splits)) == before:
            break

    def y_is_transformed(val: ast.AST) -> bool:
        return (isinstance(val, ast.Name) and val.id in derived) or (
            not isinstance(val, ast.Name)
            and (bool(names_in(val) & (marked | derived))
                 or has_y_split_lookup(val, splits)))

    def has_inverse_op(expr: ast.AST) -> bool:
        for sub in ast.walk(expr):
            if isinstance(sub, ast.Call):
                cname = _callee_name(sub)
                if cname in ("apply_func", "expm1", "exp", "inverse_transform", "power", "invert"):
                    return True
            if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Pow):
                return True
        return False

    top_funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    raw_meta_helpers = {
        name for name, fn in top_funcs.items()
        if any(
            is_apply(sub) and not _apply_skips_wrap(sub)
            and any(kw.arg == "y" and not y_is_transformed(kw.value)
                    for kw in sub.keywords)
            for sub in ast.walk(fn)
        )
    }

    apply_y_calls = [
        (node, kw.value)
        for node in ast.walk(tree)
        if is_apply(node)
        for kw in node.keywords
        if kw.arg == "y"
    ]
    raw_meta_calls = [
        call for call, y_val in apply_y_calls
        if not _apply_skips_wrap(call) and not y_is_transformed(y_val)
    ]

    # Map named `.skb.apply` variables to `.skb.applied_estimator` attribute nodes.
    named_applied_nodes: dict[str, list[ast.Attribute]] = {}
    for node in ast.walk(tree):
        if (isinstance(node, ast.Attribute) and node.attr == "applied_estimator"
                and isinstance(node.value, ast.Attribute)
                and node.value.attr == "skb"
                and isinstance(node.value.value, ast.Name)):
            named_applied_nodes.setdefault(node.value.value.id, []).append(node)

    def applied_nodes_for(call: ast.Call) -> list[ast.Attribute]:
        nodes: list[ast.Attribute] = []
        p1 = parents.get(id(call))
        p2 = parents.get(id(p1)) if p1 is not None else None
        if (isinstance(p1, ast.Attribute) and p1.attr == "skb"
                and isinstance(p2, ast.Attribute) and p2.attr == "applied_estimator"):
            nodes.append(p2)
        for name in apply_targets.get(id(call), set()):
            nodes.extend(named_applied_nodes.get(name, ()))
        return nodes

    def returns_to_raw_domain(call: ast.Call) -> bool:
        ae_nodes = applied_nodes_for(call)
        if not ae_nodes:
            return False
        flow_vars: set[str] = set()
        for ae in ae_nodes:
            cur: ast.AST | None = ae
            while cur is not None and not isinstance(cur, (ast.Assign, ast.Return)):
                cur = parents.get(id(cur))
            if isinstance(cur, ast.Assign) and cur.value is not None:
                if has_inverse_op(cur.value):
                    return True
                flow_vars |= {t.id for t in cur.targets if isinstance(t, ast.Name)}
            elif isinstance(cur, ast.Return) and cur.value is not None:
                if has_inverse_op(cur.value):
                    return True
        if not flow_vars:
            return False
        changed = True
        while changed:
            changed = False
            for targets, rhs in assigns:
                if names_in(rhs) & flow_vars:
                    if has_inverse_op(rhs):
                        return True
                    new_names = targets - flow_vars
                    if new_names:
                        flow_vars |= new_names
                        changed = True
        for m_call in raw_meta_calls:
            if m_call is call:
                continue
            inputs = (m_call.func.value, *m_call.args)
            if any(names_in(inp) & flow_vars for inp in inputs):
                return True
        for sub in ast.walk(tree):
            if (isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Name)
                    and sub.func.id in raw_meta_helpers):
                call_args = (*sub.args, *(kw.value for kw in sub.keywords))
                if any(names_in(arg) & flow_vars for arg in call_args):
                    if not any(y_is_transformed(arg) for arg in call_args):
                        return True
        return False

    gated = ("eval_mode" in source) or (".skb.match(" in source)
    out: list[tuple[str, str]] = []
    for call, y_val in apply_y_calls:
        if y_is_transformed(y_val) and not gated:
            if returns_to_raw_domain(call):
                continue
            out.append((ERROR, f"line {call.lineno}: the model is fitted on a "
                        "TRANSFORMED target while the score is computed against "
                        "the mark_as_y node, so the predictions end up in the "
                        "wrong domain. Either mark the transformed target "
                        "directly, or map the predictions back with "
                        "`pred.skb.apply_func(inverse, skrub.eval_mode())` "
                        "returning the input unchanged in \"fit\" mode "
                        "(guide section 8)."))
    return out


def _udf_check(source: str) -> list[tuple[str, str]]:
    """Advisory: `apply_func(<own function>)` that is probably expressible as ops.

    `apply_func` / `deferred` collapse whatever they wrap into ONE opaque node
    (guide pitfall 13). Two uses are legitimate and skipped here: a library call
    that cannot be recorded (`pd.read_csv`, `np.sqrt`, `pd.to_datetime`) and an
    eval-mode-gated post-prediction step (`apply_func(f, skrub.eval_mode())`).
    A locally-defined dataframe->dataframe helper is usually neither: pandas
    filtering, arithmetic, assignment, `value_counts`/`isin`/boolean masks all
    record fine (guide section 4). Warning only -- some helpers genuinely cannot
    be recorded.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    local_funcs = {n.name for n in ast.walk(tree)
                   if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    out = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("apply_func", "deferred")):
            continue
        if "eval_mode" in ast.dump(node):        # gated post-prediction: fine
            continue
        first = node.args[0] if node.args else None
        name = (first.id if isinstance(first, ast.Name) else
                "<lambda>" if isinstance(first, ast.Lambda) else None)
        if name and (name in local_funcs or name == "<lambda>"):
            out.append((WARNING, f"line {node.lineno}: {node.func.attr}({name}) wraps "
                        "your own function into ONE opaque plan node -- if its body "
                        "is pandas (filtering, assignment, value_counts/isin, "
                        "arithmetic), write it as recorded ops instead so each step "
                        "is its own node (guide section 4)."))
    return out


def _early_stopping_check(source: str) -> list[tuple[str, str]]:
    """`early_stopping_rounds=` / `eval_set=` on a booster applied in the plan.

    Only a BARE booster is a defect. Three spellings are legitimate and must not
    be flagged, which is why this is an AST check and not a regex -- the regex
    version misfired on all three:

    * ``fit_kwargs={"eval_set": [(X_val, y_val)]}`` -- the sanctioned form
      (guide section 7); inside a dict the token is followed by ``:``, not ``=``.
    * ``XGBRegressor(early_stopping_rounds=50)`` in a file that DOES feed an
      ``eval_set`` through ``fit_kwargs``. Since xgboost 2.0 the patience is a
      CONSTRUCTOR parameter and ``fit()`` only takes ``eval_set``, so the
      section 7 pattern necessarily spells it this way -- flagging it sent the
      model into repair rounds against a correct file (observed on nyc_taxi
      0001, xgboost 3.3.0). The defect is early stopping with no eval set
      ANYWHERE, so the whole rule stands down once one is supplied.
    * ``MyWrapper(early_stopping_rounds=50, validation_size=0.2)`` where
      ``MyWrapper`` is a class defined in this same file -- passing the patience
      into a wrapper that early-stops on its own inner split is legitimate HERE.
      Whether that wrapper should exist at all is a separate question, answered
      by :func:`_gratuitous_wrapper_check`: if its ``fit`` only splits and fits,
      the whole class is the defect and ``GetXY`` replaces it.
    * anything inside a ``def``/``class`` body -- ordinary per-fit Python.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    # An eval set fed through `fit_kwargs` (or a sibling) anywhere in the file
    # means the plan HAS one, so a constructor-level patience is the xgboost>=2.0
    # spelling of the sanctioned pattern rather than a dangling kwarg.
    if re.search(r"\b\w*_kwargs\s*=\s*\{[^}]*[\"']eval_(?:set|X)[\"']", source,
                 re.DOTALL):
        return []

    local_classes = {n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
    inner: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for row in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                inner.add(row)

    out: list[tuple[str, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or node.lineno in inner:
            continue
        callee = node.func.id if isinstance(node.func, ast.Name) else (
            node.func.attr if isinstance(node.func, ast.Attribute) else "")
        if callee in local_classes:
            continue                     # a wrapper defined here: legitimate
        for kw in node.keywords:
            if kw.arg in ("early_stopping_rounds", "eval_set"):
                out.append((ERROR, f"line {kw.value.lineno}: {kw.arg}= on "
                            f"{callee or 'a booster'} applied directly in the plan, "
                            "which has no eval set. Pass it through "
                            '`fit_kwargs={"eval_set": [(X_val, y_val)]}` fed by a '
                            '`no_wrap=True` GetXY transformer (guide section 7), or '
                            "move the model into a wrapper estimator that makes its "
                            "own inner split in fit(). Do NOT delete early stopping."))
    return out


# Spellings that mean "this script early-stops". Kept as fragments rather than
# whole tokens so a disguised kwarg (`"early_" + "stopping_rounds"`) still counts
# as PRESENT -- the obfuscation is reported by _kwarg_obfuscation_check, but it
# must never make _dropped_early_stopping_check believe the feature was deleted.
_ES_TOKENS = ("early_stopping", "stopping_rounds", "eval_set", "eval_X",
              "EarlyStopping", "early_")
_ES_KWARGS = ("eval_set", "early_stopping_rounds")


def _mentions_early_stopping(source: str) -> bool:
    return any(tok in source for tok in _ES_TOKENS)


def _segment(source: str, node: ast.AST) -> str:
    lines = source.splitlines()
    return "\n".join(lines[node.lineno - 1:(node.end_lineno or node.lineno)])


def _method(cls: ast.ClassDef, name: str) -> ast.FunctionDef | None:
    for item in cls.body:
        if isinstance(item, ast.FunctionDef) and item.name == name:
            return item
    return None


def _has_loop(node: ast.AST) -> bool:
    """A `for`, or a comprehension -- i.e. the block iterates over something."""
    return any(isinstance(n, (ast.For, ast.AsyncFor, ast.ListComp, ast.SetComp,
                              ast.DictComp, ast.GeneratorExp))
               for n in ast.walk(node))


def _learns_state(fn: ast.FunctionDef | None) -> bool:
    """`self.something_ = ...` -- a transformer that genuinely fits per fold."""
    if fn is None:
        return False
    for n in ast.walk(fn):
        if (isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store)
                and isinstance(n.value, ast.Name) and n.value.id == "self"
                and n.attr.endswith("_")):
            return True
    return False


def _bases(cls: ast.ClassDef) -> set[str]:
    return {b.id for b in cls.bases if isinstance(b, ast.Name)} | {
        b.attr for b in cls.bases if isinstance(b, ast.Attribute)}


def _pandas_transformer_check(source: str) -> list[tuple[str, str]]:
    """A custom transformer whose `transform` is plain pandas on literal names.

    A UDF does not stop being a UDF by acquiring a `TransformerMixin` base: the
    plan sees ONE opaque node either way, which is exactly what contract rule 6
    forbids (guide pitfall 13). Translating `engineer_features(df)` means
    translating its BODY into `.assign(...)` chains.

    The one sanctioned custom transformer is the loop over columns DISCOVERED
    from the data (`for soil in soil_cols: ...`), which no recorded op
    reproduces name-for-name and order-for-order (pitfall 20) -- so any `for` /
    comprehension in `transform` exempts the class. Also exempt: a transformer
    that learns state in `fit` (`self.medians_ = ...`), which is a real per-fold
    fit, and the section 7 `GetXY` splitter, which is defined by its
    `fit_transform` and its dict return.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    out: list[tuple[str, str]] = []
    for cls in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
        if "TransformerMixin" not in _bases(cls):
            continue
        transform = _method(cls, "transform")
        if transform is None or _has_loop(transform):
            continue
        if _method(cls, "fit_transform") is not None:      # GetXY-shaped
            continue
        stateful = _learns_state(_method(cls, "fit"))
        # `df["new_col"] = ...`: the derived columns this block builds, split by
        # whether they actually NEED the fitted state. A column is state-bound if
        # its right-hand side touches `self`, or touches a column that was itself
        # state-bound -- so a chain off a fitted encoder stays exempt while the
        # row-wise arithmetic sitting beside it does not.
        tainted: set[str] = set()
        plain: list[str] = []
        for node in ast.walk(transform):
            if not isinstance(node, ast.Assign):
                continue
            for t in node.targets:
                if not (isinstance(t, ast.Subscript)
                        and isinstance(getattr(t.slice, "value", None), str)):
                    continue
                col = t.slice.value
                rhs = ast.dump(node.value)
                uses_state = "attr='self'" in rhs or "id='self'" in rhs
                uses_tainted = any(f"value='{c}'" in rhs for c in tainted)
                (tainted.add(col) if uses_state or uses_tainted
                 else plain.append(col))
        if len(plain) < 3:
            continue
        if stateful:
            out.append((ERROR, f"line {cls.lineno}: {cls.name} mixes a real "
                        f"per-fold fit with {len(plain)} columns of plain "
                        "row-wise pandas that need no fitted state "
                        f"({', '.join(plain[:4])}...). SPLIT IT: keep only the "
                        f"{len(tainted)} column(s) that use `self.<attr>_` in the "
                        "transformer, and write the rest as recorded ops. As "
                        "written, one opaque node hides the entire feature "
                        "engineering, which is what contract rule 6 forbids -- "
                        "learning something in `fit` exempts the columns that "
                        "USE it, not everything that shares the class."))
        else:
            out.append((ERROR, f"line {cls.lineno}: {cls.name}.transform builds "
                        f"{len(plain)} named columns with plain pandas and no loop "
                        "over discovered columns -- that is a UDF with a "
                        "TransformerMixin base, and it collapses the whole feature "
                        "engineering into ONE plan node. Write the body as recorded "
                        "ops instead: one `.assign(...)` per derived column, "
                        "`.skb.apply_func(np.sqrt)` for the numpy calls (contract "
                        "rule 6, guide section 4). The custom-transformer exception "
                        "is only for a loop over columns discovered from the data."))
    return out


def _dead_identity_check(source: str) -> list[tuple[str, str]]:
    """An `eval_mode()`-gated post-prediction helper that changes nothing.

    ``def f(values, mode): return values`` in both branches is a node that
    exists only to answer a validator. It was produced verbatim when
    :func:`_target_transform_check` misfired on a GetXY plan (nyc_taxi 0005
    attempt 1, 0013), and it costs a plan node plus a reader's time. If the
    target really is untransformed, drop the helper and let ``pred`` be the
    prediction node.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    gated = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "apply_func" and "eval_mode" in ast.dump(node)
                and node.args and isinstance(node.args[0], ast.Name)):
            gated.add(node.args[0].id)
    out: list[tuple[str, str]] = []
    for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
        if fn.name not in gated or not fn.args.args:
            continue
        first = fn.args.args[0].arg
        returns = [r.value for r in ast.walk(fn) if isinstance(r, ast.Return)]
        if not returns or any(r is None for r in returns):
            continue
        if all(isinstance(r, ast.Name) and r.id == first for r in returns):
            out.append((ERROR, f"line {fn.lineno}: {fn.name} returns its input "
                        "unchanged in every branch, so the gated node does "
                        "nothing but occupy the plan. Either the target really "
                        "is transformed -- then invert it here -- or it is not, "
                        "and `pred` should be the prediction node directly. A "
                        "no-op node added to satisfy a check is not a fix."))
    return out


def _gratuitous_wrapper_check(source: str) -> list[tuple[str, str]]:
    """A wrapper estimator whose `fit` only splits the rows and fits one model.

    That is the `GetXY` + `fit_kwargs={"eval_set": ...}` pattern of guide
    section 7 written as an opaque node: the inner split disappears from the
    plan, and with it the thing the conversion exists to show. A wrapper earns
    its place only when `fit` does something no recorded op can express -- a
    torch loop, an internal ensemble, per-fold class weights -- so a `for` loop
    or a second fitted estimator in `fit` exempts the class.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    splitters = ("train_test_split", "permutation", "shuffle", "ShuffleSplit",
                 "KFold", "StratifiedKFold", "choice", "randint")
    out: list[tuple[str, str]] = []
    for cls in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
        fit = _method(cls, "fit")
        if fit is None or _method(cls, "predict") is None or _has_loop(fit):
            continue
        calls = [n for n in ast.walk(fit) if isinstance(n, ast.Call)]
        names = {n.func.id if isinstance(n.func, ast.Name) else
                 n.func.attr if isinstance(n.func, ast.Attribute) else ""
                 for n in calls}
        if not (names & set(splitters)):
            continue
        inner_fits = [n for n in calls if isinstance(n.func, ast.Attribute)
                      and n.func.attr in ("fit", "fit_transform")]
        if len(inner_fits) != 1:          # an ensemble, or nothing fitted here
            continue
        why = (" It early-stops on that split, which is precisely what "
               "`fit_kwargs` is for." if _mentions_early_stopping(_segment(source, cls))
               else "")
        out.append((ERROR, f"line {cls.lineno}: {cls.name}.fit only splits the "
                    "fold's rows and fits one estimator, so the wrapper exists "
                    "purely to hold an inner split -- which contract rule and "
                    f"guide section 7 assign to `GetXY`.{why} Replace the class "
                    'with the `no_wrap=True` GetXY transformer + '
                    '`fit_kwargs={"eval_set": (X_val, y_val), ...}`, keeping the '
                    "original's patience and split fraction. A wrapper is "
                    "correct only when `fit` does something no recorded op can "
                    "express (a torch loop, dummy-class augmentation, per-fold "
                    "class weights)."))
    return out


_LINEAR_META_CLASSES = frozenset({
    "LogisticRegression", "LinearRegression", "Ridge", "RidgeClassifier",
    "Lasso", "ElasticNet",
})

_STANDARD_PREDICTOR_CLASSES = frozenset({
    "LGBMClassifier", "LGBMRegressor", "LGBMRanker",
    "XGBClassifier", "XGBRegressor", "XGBRanker",
    "CatBoostClassifier", "CatBoostRegressor", "CatBoostRanker",
    "RandomForestClassifier", "RandomForestRegressor",
    "ExtraTreesClassifier", "ExtraTreesRegressor",
    "HistGradientBoostingClassifier", "HistGradientBoostingRegressor",
    "GradientBoostingClassifier", "GradientBoostingRegressor",
    "MLPClassifier", "MLPRegressor", "SVC", "SVR",
    "KNeighborsClassifier", "KNeighborsRegressor",
}) | _LINEAR_META_CLASSES

_NONLINEAR_BASE_CLASSES = _STANDARD_PREDICTOR_CLASSES - _LINEAR_META_CLASSES

_CV_SPLITTER_CLASSES = frozenset({
    "KFold", "StratifiedKFold", "GroupKFold", "StratifiedGroupKFold",
    "TimeSeriesSplit", "RepeatedKFold", "RepeatedStratifiedKFold",
    "ShuffleSplit", "StratifiedShuffleSplit", "GroupShuffleSplit",
})


def _callee_name(call: ast.Call) -> str:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return ""


def _nested_learner_check(source: str) -> list[tuple[str, str]]:
    """`.skb.make_learner()` / `.skb.make_estimator()` inside a `def`/`class`.

    Fitting secondary DataOps plans inside a custom estimator's `fit()` hides
    every base model from `pred`'s DAG and defeats both structural diffing and
    stratum lowering (guide section 7).
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    inner: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for row in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                inner.add(row)
    out: list[tuple[str, str]] = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("make_learner", "make_estimator")
                and isinstance(node.func.value, ast.Attribute)
                and node.func.value.attr == "skb"
                and node.lineno in inner):
            out.append((ERROR, f"line {node.lineno}: `.skb.{node.func.attr}()` inside a "
                        "function/class runs a disconnected nested DataOps plan and "
                        "hides the base models from `pred`. Expose each bare model "
                        "directly in `pred` with `.skb.apply(...)`, share one "
                        "`no_wrap=True` GetXY split returning `X_eval`, and pull "
                        "held-out/test predictions via "
                        "`node.skb.applied_estimator.predict_proba(X_eval)` "
                        "(guide section 7)."))
    return out


def _opaque_ensemble_wrapper_check(source: str) -> list[tuple[str, str]]:
    """A custom estimator hiding multiple standard models or an inner OOF CV loop.

    Hiding LGBM + CatBoost + XGB (or an inner k-fold OOF cross-fitting loop
    over base models) inside one wrapper class collapses the ensemble into a
    single opaque node that stratum cannot lower and pipeline diffs cannot
    inspect. Expose the bare models directly in `pred` with `GetXY` (`X_eval`)
    + `.skb.applied_estimator` + `X_eval[[]].assign(...)` + a small
    meta-estimator (guide section 7).
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    top_funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    splitter_funcs = {
        name for name, fn in top_funcs.items()
        if any(isinstance(c, ast.Call) and _callee_name(c) in _CV_SPLITTER_CLASSES
               for c in ast.walk(fn))
    }

    def expand_nodes(root: ast.AST, methods: dict[str, ast.FunctionDef]) -> list[ast.AST]:
        """Collect `root` plus external same-class methods and module helpers it calls."""
        seen: set[int] = {id(n) for n in ast.walk(root)}
        queue: list[ast.AST] = [root]
        nodes: list[ast.AST] = []
        while queue:
            cur = queue.pop()
            nodes.append(cur)
            for sub in ast.walk(cur):
                if not isinstance(sub, ast.Call):
                    continue
                target = None
                if isinstance(sub.func, ast.Name) and sub.func.id in top_funcs:
                    target = top_funcs[sub.func.id]
                elif (isinstance(sub.func, ast.Attribute)
                      and isinstance(sub.func.value, ast.Name)
                      and sub.func.value.id == "self"
                      and sub.func.attr in methods):
                    target = methods[sub.func.attr]
                if target is not None and id(target) not in seen:
                    seen.add(id(target))
                    queue.append(target)
        return nodes

    def max_predictor_calls(
        node: ast.AST,
        methods: dict[str, ast.FunctionDef],
        visiting: frozenset[int] = frozenset(),
    ) -> tuple[int, set[str]]:
        """Max standard-predictor instantiations on any single path through `node`."""
        if isinstance(node, ast.If):
            tc, tn = max_predictor_calls(node.test, methods, visiting)
            bc, bn = 0, set()
            for stmt in node.body:
                c, n = max_predictor_calls(stmt, methods, visiting)
                bc += c
                bn |= n
            ec, en = 0, set()
            for stmt in node.orelse:
                c, n = max_predictor_calls(stmt, methods, visiting)
                ec += c
                en |= n
            if bc >= ec:
                return tc + bc, tn | bn
            return tc + ec, tn | en
        if isinstance(node, ast.IfExp):
            tc, tn = max_predictor_calls(node.test, methods, visiting)
            bc, bn = max_predictor_calls(node.body, methods, visiting)
            ec, en = max_predictor_calls(node.orelse, methods, visiting)
            return (tc + bc, tn | bn) if bc >= ec else (tc + ec, tn | en)
        if isinstance(node, ast.Call):
            total, names = 0, set()
            cname = _callee_name(node)
            if cname in _STANDARD_PREDICTOR_CLASSES:
                total += 1
                names.add(cname)
            else:
                target = None
                if isinstance(node.func, ast.Name) and node.func.id in top_funcs:
                    target = top_funcs[node.func.id]
                elif (isinstance(node.func, ast.Attribute)
                      and isinstance(node.func.value, ast.Name)
                      and node.func.value.id == "self"
                      and node.func.attr in methods):
                    target = methods[node.func.attr]
                if target is not None and id(target) not in visiting:
                    next_vis = visiting | {id(target)}
                    for stmt in target.body:
                        c, n = max_predictor_calls(stmt, methods, next_vis)
                        total += c
                        names |= n
            for child in (*node.args, *(kw.value for kw in node.keywords)):
                c, n = max_predictor_calls(child, methods, visiting)
                total += c
                names |= n
            if isinstance(node.func, ast.Attribute):
                c, n = max_predictor_calls(node.func.value, methods, visiting)
                total += c
                names |= n
            return total, names
        total, names = 0, set()
        for child in ast.iter_child_nodes(node):
            c, n = max_predictor_calls(child, methods, visiting)
            total += c
            names |= n
        return total, names

    out: list[tuple[str, str]] = []
    for cls in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
        bases = _bases(cls)
        if not (bases & {"BaseEstimator", "ClassifierMixin", "RegressorMixin", "TransformerMixin"}):
            continue
        methods = {m.name: m for m in cls.body if isinstance(m, ast.FunctionDef)}
        if not ({"fit", "fit_transform"} & set(methods)):
            continue
        if not ({"predict", "predict_proba", "transform"} & set(methods)):
            continue

        # 1. Multiple standard predictors along one execution path (including helpers
        #    and estimators injected into the class constructor at call sites).
        cls_nodes = expand_nodes(cls, methods)
        init_count, init_names = (
            max_predictor_calls(methods["__init__"], methods, frozenset({id(methods["__init__"])}))
            if "__init__" in methods else (0, set())
        )
        best_count, best_names = 0, set()
        for entry_name in ("fit", "fit_transform"):
            if entry_name in methods:
                fn = methods[entry_name]
                c, n = max_predictor_calls(fn, methods, frozenset({id(fn)}))
                if c > best_count:
                    best_count, best_names = c, n
        inst_calls = [
            sub for sub in ast.walk(tree)
            if isinstance(sub, ast.Call) and _callee_name(sub) == cls.name
        ]
        injected_count, injected_names = 0, set()
        for inst in inst_calls:
            c, n = 0, set()
            for arg in (*inst.args, *(kw.value for kw in inst.keywords)):
                ac, an = max_predictor_calls(arg, methods)
                c += ac
                n |= an
            if c > injected_count:
                injected_count, injected_names = c, n
        total_models = init_count + best_count + injected_count
        found_names = init_names | best_names | injected_names
        if total_models >= 2:
            listed = ", ".join(sorted(found_names))
            out.append((ERROR, f"line {cls.lineno}: {cls.name} hides multiple standard "
                        f"models ({listed}) inside one opaque wrapper class. Expose "
                        "each model directly in `pred` as a bare `.skb.apply(...)` "
                        "node: for fixed-weight regression blends, combine bare "
                        "regressors with an `eval_mode()`-gated `.skb.apply_func`; "
                        "for classification blends or learned weights/stacking, pull "
                        "predictions via `node.skb.applied_estimator.predict_proba"
                        "(X_eval)` (or `.predict(X_eval)`) + `X_eval[[]].assign(...)` "
                        "+ a small meta-estimator, using `GetXY` returning `X_eval` "
                        "when early-stopping or learning meta-weights (guide section 7)."))
            continue

        # 2. Inner CV splitter loop or cross_val_predict fitting base predictors.
        #    A terminal ClassifierMixin/RegressorMixin meta-calibrator (e.g. Platt
        #    scaling or IsotonicRegression) fitting only linear/calibrator models
        #    without `clone(...)` is allowed; TransformerMixin OOF loops and any
        #    inner CV over non-linear base predictors or `clone(...)` are rejected.
        cv_vars: set[str] = set()
        init_fn = methods.get("__init__")
        if init_fn is not None:
            init_params = [a.arg for a in init_fn.args.args[1:]]
            defaults = init_fn.args.defaults
            splitter_params: set[str] = set()
            for pname, dval in zip(init_params[len(init_params) - len(defaults):], defaults):
                if isinstance(dval, ast.Call) and _callee_name(dval) in _CV_SPLITTER_CLASSES:
                    splitter_params.add(pname)
            for inst in inst_calls:
                for idx, arg in enumerate(inst.args):
                    if (idx < len(init_params) and isinstance(arg, ast.Call)
                            and (_callee_name(arg) in _CV_SPLITTER_CLASSES
                                 or _callee_name(arg) in splitter_funcs)):
                        splitter_params.add(init_params[idx])
                for kw in inst.keywords:
                    if (kw.arg in init_params and isinstance(kw.value, ast.Call)
                            and (_callee_name(kw.value) in _CV_SPLITTER_CLASSES
                                 or _callee_name(kw.value) in splitter_funcs)):
                        splitter_params.add(kw.arg)
            for node in ast.walk(init_fn):
                if (isinstance(node, ast.Assign)
                        and isinstance(node.value, ast.Name)
                        and node.value.id in splitter_params):
                    for t in node.targets:
                        if (isinstance(t, ast.Attribute)
                                and isinstance(t.value, ast.Name)
                                and t.value.id == "self"):
                            cv_vars.add(f"self.{t.attr}")

        for subroot in cls_nodes:
            for node in ast.walk(subroot):
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                    cname = _callee_name(node.value)
                    if cname in _CV_SPLITTER_CLASSES or cname in splitter_funcs:
                        for t in node.targets:
                            if isinstance(t, ast.Name):
                                cv_vars.add(t.id)
                            elif (isinstance(t, ast.Attribute)
                                  and isinstance(t.value, ast.Name)
                                  and t.value.id == "self"):
                                cv_vars.add(f"self.{t.attr}")

        def is_cv_split_call(call: ast.Call) -> bool:
            if not (isinstance(call.func, ast.Attribute) and call.func.attr == "split"):
                return False
            recv = call.func.value
            if isinstance(recv, ast.Call):
                cname = _callee_name(recv)
                if cname in _CV_SPLITTER_CLASSES or cname in splitter_funcs:
                    return True
            if isinstance(recv, ast.Name) and recv.id in cv_vars:
                return True
            if (isinstance(recv, ast.Attribute)
                    and isinstance(recv.value, ast.Name)
                    and recv.value.id == "self"
                    and f"self.{recv.attr}" in cv_vars):
                return True
            return False

        is_transformer = "TransformerMixin" in bases
        disallowed_in_cv = (
            _STANDARD_PREDICTOR_CLASSES if is_transformer else _NONLINEAR_BASE_CLASSES
        )

        has_inner_cv_fit = False
        for subroot in cls_nodes:
            for node in ast.walk(subroot):
                if (isinstance(node, ast.Call)
                        and _callee_name(node) == "cross_val_predict"):
                    cls_calls = [
                        c for r in cls_nodes
                        for c in ast.walk(r) if isinstance(c, ast.Call)
                    ]
                    if is_transformer or any(
                        _callee_name(c) == "clone"
                        or _callee_name(c) in disallowed_in_cv
                        for c in cls_calls
                    ):
                        has_inner_cv_fit = True
                        break
                if isinstance(node, ast.For):
                    iter_nodes = [node.iter]
                elif isinstance(node, (ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp)):
                    iter_nodes = [g.iter for g in node.generators]
                else:
                    continue
                if not any(isinstance(c, ast.Call) and is_cv_split_call(c)
                           for it in iter_nodes for c in ast.walk(it)):
                    continue
                loop_calls = [
                    c for r in expand_nodes(node, methods)
                    for c in ast.walk(r) if isinstance(c, ast.Call)
                ]
                fits_in_loop = any(
                    _callee_name(c) in ("fit", "fit_transform") for c in loop_calls
                )
                if fits_in_loop and any(
                    _callee_name(c) == "clone"
                    or _callee_name(c) in disallowed_in_cv
                    for c in loop_calls
                ):
                    has_inner_cv_fit = True
                    break
            if has_inner_cv_fit:
                break
        if has_inner_cv_fit:
            out.append((ERROR, f"line {cls.lineno}: {cls.name} runs an inner CV "
                        "`.split(...)` loop fitting models inside a custom estimator "
                        "(multiplying fits by k and hiding the base models). Expose "
                        "the bare models directly in `pred` with one `no_wrap=True` "
                        "GetXY split returning `X_eval`, pull predictions via "
                        "`node.skb.applied_estimator.predict_proba(X_eval)` "
                        "(or `.predict(X_eval)`), assemble with `X_eval[[]].assign(...)`, "
                        "and fit only the meta-estimator on `y_val` (guide section 7)."))
    return out


def _kwarg_obfuscation_check(source: str) -> list[tuple[str, str]]:
    """`"eval" + "_set"` -- a kwarg name assembled to slip past a rule.

    Seen in the wild (nyc_taxi 0005). It defeats nothing (the early-stopping
    check is an AST pass that exempts class bodies anyway) but it is a reliable
    tell that the model knew it was breaking a rule and routed around it instead
    of using the sanctioned pattern.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    def joined(node: ast.AST) -> str | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left, right = joined(node.left), joined(node.right)
            return None if left is None or right is None else left + right
        return None

    out: list[tuple[str, str]] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add)):
            continue
        text = joined(node)
        if text in _ES_KWARGS:
            out.append((ERROR, f"line {node.lineno}: the argument name "
                        f"{text!r} is assembled by string concatenation. Spell "
                        "keyword arguments out. If a kwarg feels like it needs "
                        "hiding from the validator, the pattern is wrong, not "
                        "the validator: early stopping belongs in "
                        '`fit_kwargs={"eval_set": ...}` fed by a GetXY '
                        "transformer (guide section 7)."))
    return out


def _dropped_early_stopping_check(source: str, original: str | None
                                  ) -> list[tuple[str, str]]:
    """The original early-stops and the conversion does not, in any spelling.

    Deleting `early_stopping_rounds` trains the full `n_estimators` and moves
    the score by far more than any tolerance (measured: 0.03 RMSE, in the
    model's favour). It is the one early-stopping outcome that cannot be
    defended, and it is invisible to every check that only reads the candidate
    -- hence the original is passed in.
    """
    if not original or not _mentions_early_stopping(strip_noncode(original)):
        return []
    if _mentions_early_stopping(source):
        return []
    return [(ERROR, "the original early-stops (`early_stopping_rounds` / "
             "`eval_set` / an early-stopping callback) and this conversion has "
             "no early stopping at all. Deleting it is not an option: it trains "
             "the full `n_estimators` and shifts the score far beyond any "
             "tolerance. Carve the eval set out of the fold's OWN training rows "
             'with the `no_wrap=True` GetXY transformer and pass it as '
             '`fit_kwargs={"eval_set": [(X_val, y_val)], ...}` (guide section '
             "7), keeping the original's patience. If the original early-stopped "
             "on the very rows it reports as its score, that number is "
             "unreproducible -- keep the patience anyway and say so in a "
             "comment.")]


def _transformer_output_check(source: str) -> list[tuple[str, str]]:
    """A custom transformer that hands back numpy instead of a pandas container.

    skrub refuses it: ``TypeError: <T>.fit_transform returned a result of type
    ndarray, but a pandas DataFrame was expected``. Like the split_kwargs trap
    this only fires at SCORING time -- the plan builds happily, because nothing
    has flowed through ``transform`` yet. Wrap the result:
    ``pd.DataFrame(values, columns=X.columns, index=X.index)``, which also keeps
    the column names and order the downstream model's feature subsampling
    depends on (pitfall 20).
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    local_tx = _local_transformer_names(tree)
    name_exprs = _name_assign_exprs(tree)
    ttr_classes: set[str] = set()
    skb_applied_classes: set[str] = set()
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call):
            continue
        if _callee_name(call) == "TransformedTargetRegressor":
            if len(call.args) >= 2:
                ttr_classes |= _resolve_nested_classes(call.args[1], local_tx, name_exprs)
            for kw in call.keywords:
                if kw.arg == "transformer":
                    ttr_classes |= _resolve_nested_classes(kw.value, local_tx, name_exprs)
        elif (isinstance(call.func, ast.Attribute) and call.func.attr == "apply"
              and isinstance(call.func.value, ast.Attribute)
              and call.func.value.attr == "skb"
              and not _apply_skips_wrap(call)):
            est = _apply_estimator_arg(call)
            skb_applied_classes |= _resolve_direct_classes(est, local_tx, name_exprs)

    out: list[tuple[str, str]] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.ClassDef) and "TransformerMixin" in _bases(node)):
            continue
        if node.name in ttr_classes and node.name not in skb_applied_classes:
            continue
        for item in node.body:
            if not (isinstance(item, ast.FunctionDef) and item.name == "transform"):
                continue
            for ret in (n for n in ast.walk(item) if isinstance(n, ast.Return)):
                v = ret.value
                if (isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute)
                        and isinstance(v.func.value, ast.Name)
                        and v.func.value.id in ("np", "numpy")):
                    out.append((WARNING, f"line {ret.lineno}: {node.name}.transform "
                                f"returns np.{v.func.attr}(...) -- skrub needs a pandas "
                                "container out when a pandas container goes in. Wrap it: "
                                "pd.DataFrame(values, columns=X.columns, index=X.index). "
                                "This fails at scoring time, not at build time."))
    return out


def _local_transformer_names(tree) -> set[str]:
    """Classes defined in this file that skrub will treat as transformers."""
    return {n.name for n in ast.walk(tree)
            if isinstance(n, ast.ClassDef) and "TransformerMixin" in _bases(n)}


def _transformer_fit_kwargs_check(source: str) -> list[tuple[str, str]]:
    """`fit_kwargs=` on a TRANSFORMER is silently dropped.

    skrub applies a transformer by calling ``fit_transform(X, y)``, and
    ``TransformerMixin.fit_transform`` forwards only ``X`` and ``y`` to ``fit``.
    A ``fit_kwargs`` entry therefore never reaches the estimator: the argument
    arrives as ``None`` and the plan dies at SCORING time with an
    ``AttributeError`` on ``None``, long after it built cleanly. stratum says so
    out loud at runtime ("`fit_kwargs` is ignored for a transformer"); skrub just
    drops it. ``fit_kwargs`` belongs to the final predictor only.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    transformers = _local_transformer_names(tree)
    out: list[tuple[str, str]] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "apply" and node.args):
            continue
        est = node.args[0]
        name = (est.func.id if isinstance(est, ast.Call) and isinstance(est.func, ast.Name)
                else est.id if isinstance(est, ast.Name) else None)
        if name not in transformers:
            continue
        keys = {kw.arg for kw in node.keywords}
        if "fit_kwargs" in keys and "fit_transform_kwargs" not in keys:
            out.append((ERROR, f"line {node.lineno}: fit_kwargs= on {name}, which is a "
                        "TRANSFORMER -- skrub fits it through fit_transform(X, y), so "
                        "the entry is silently dropped and the argument arrives as None. "
                        "Use fit_transform_kwargs= (plus transform_kwargs= if transform "
                        "needs it too); fit_kwargs= is for the final predictor only."))
    return out


def _sparse_densify_check(source: str) -> list[tuple[str, str]]:
    """`np.asarray()` does not densify a scipy sparse matrix.

    ``np.asarray(csr)`` returns a 0-d OBJECT array wrapping the matrix, not a
    dense 2-D one, so the next arithmetic fails with ``TypeError: float()
    argument must be a string or a real number, not 'csr_matrix'`` several lines
    from the cause. ``csr @ csr`` is sparse, so a sparse product needs
    ``.toarray()``.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    sparse_ctors = {"csr_matrix", "csc_matrix", "coo_matrix", "csr_array", "csc_array"}
    sparse_names = {t.id for n in ast.walk(tree) if isinstance(n, ast.Assign)
                    for t in n.targets if isinstance(t, ast.Name)
                    if any(isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
                           and c.func.id in sparse_ctors for c in ast.walk(n.value))}

    def is_sparse(node) -> bool:
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            return node.func.id in sparse_ctors
        if isinstance(node, ast.Name):
            return node.id in sparse_names
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            return is_sparse(node.left) or is_sparse(node.right)
        return False

    out: list[tuple[str, str]] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "asarray" and isinstance(node.func.value, ast.Name)
                and node.func.value.id in ("np", "numpy") and node.args):
            continue
        if is_sparse(node.args[0]):
            out.append((ERROR, f"line {node.lineno}: np.asarray() of a scipy sparse "
                        "matrix does NOT densify it -- it wraps it in a 0-d object "
                        "array, and the next arithmetic raises `TypeError: float() "
                        "argument must be ... not 'csr_matrix'`. Use .toarray()."))
    return out


_CATBOOST_CLASSES = frozenset({
    "CatBoostClassifier", "CatBoostRegressor", "CatBoostRanker",
})
# Validated against catboost.core.ARRAY_TYPES at fit(), which has no tuple, so a
# tuple fails there with or without a subclass. The string syntax is plain.
_CATBOOST_ARRAY_PARAMS = frozenset({
    "monotone_constraints", "feature_weights",
    "first_feature_use_penalties", "per_object_feature_penalties",
})
_CATBOOST_METRIC_SEQ_PARAMS = frozenset({"custom_metric", "custom_loss"})
# A user loss or metric object here has no plain spelling: only a subclass clones it.
_CATBOOST_OBJECT_PARAMS = frozenset({"loss_function", "eval_metric"}) | _CATBOOST_METRIC_SEQ_PARAMS
_SKRUB_CHOICES = frozenset({"choose_from", "choose_int", "choose_float", "choose_bool", "optional"})
_FIT_METHODS = frozenset({"fit", "partial_fit", "fit_transform", "fit_predict"})
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


class _CatBoostSource:
    """Name resolution for `_catboost_clone_check`: which calls build CatBoost,
    and what kind of value (list, tuple, dict, object, ...) each argument holds.

    A kind is one of "scalar", "str", "tuple", "list" (also a set or a list
    comprehension), "array", "dict", "object", "choice", "unknown". Names are
    followed to their assignment in the enclosing scope, a function parameter
    to the arguments at the function's call sites, `**params` to the dict it
    names.
    """

    def __init__(self, tree: ast.Module):
        self.tree = tree
        self.parent: dict[ast.AST, ast.AST] = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                self.parent[child] = node
        self.classdefs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
        self.funcdefs = {n.name: n for n in ast.walk(tree)
                         if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        self._assigns: dict[ast.AST, dict[str, list[tuple[int, ast.AST | None]]]] = {}
        self._external_calls: set[str] | None = None
        # local name -> ("plain", CatBoost class) or ("subclass", class name)
        self.callees: dict[str, tuple[str, str]] = {c: ("plain", c) for c in _CATBOOST_CLASSES}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for a in node.names:
                    if a.name in _CATBOOST_CLASSES:
                        self.callees[a.asname or a.name] = ("plain", a.name)
        for _ in range(5):  # subclasses and `K = Cls` aliases, through chains
            before = dict(self.callees)
            for name, cls in self.classdefs.items():
                if any(self.callee(b) for b in cls.bases):
                    self.callees[name] = ("subclass", name)
            for node in ast.walk(tree):
                if (isinstance(node, ast.Assign) and len(node.targets) == 1
                        and isinstance(node.targets[0], ast.Name)
                        and isinstance(node.value, (ast.Name, ast.Attribute))):
                    hit = self.callee(node.value)
                    if hit:
                        self.callees[node.targets[0].id] = hit
            if self.callees == before:
                break

    def callee(self, func: ast.AST) -> tuple[str, str] | None:
        if isinstance(func, ast.Name):
            return self.callees.get(func.id)
        if isinstance(func, ast.Attribute):
            if func.attr in _CATBOOST_CLASSES:
                return ("plain", func.attr)
            hit = self.callees.get(func.attr)
            return hit if hit and hit[0] == "subclass" else None
        return None

    def ancestors(self, node: ast.AST):
        while node in self.parent:
            node = self.parent[node]
            yield node

    def scope(self, node: ast.AST) -> ast.AST:
        return next((a for a in self.ancestors(node) if isinstance(a, _SCOPES)), self.tree)

    def fit_methods(self, cls: ast.ClassDef) -> set[str]:
        """Methods of `cls` that run only during its fit: the fit family, plus
        every method they reach through `self.<method>(...)` calls that is not
        also called on some other receiver (`Outer().build()` is cloned)."""
        methods = {m.name: m for m in cls.body
                   if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))}
        if self._external_calls is None:
            self._external_calls = {
                n.func.attr for n in ast.walk(self.tree)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and not (isinstance(n.func.value, ast.Name) and n.func.value.id == "self")}
        reached = {name for name in methods if name in _FIT_METHODS}
        todo = list(reached)
        while todo:
            for n in ast.walk(methods[todo.pop()]):
                if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                        and isinstance(n.func.value, ast.Name) and n.func.value.id == "self"
                        and n.func.attr in methods and n.func.attr not in reached
                        and n.func.attr not in self._external_calls):
                    reached.add(n.func.attr)
                    todo.append(n.func.attr)
        return reached

    def inside_fit(self, node: ast.AST) -> bool:
        """Built while another estimator fits: sklearn never clones that object."""
        return any(isinstance(a, (ast.FunctionDef, ast.AsyncFunctionDef))
                   and isinstance(self.parent.get(a), ast.ClassDef)
                   and a.name in self.fit_methods(self.parent[a])
                   for a in self.ancestors(node))

    def returns(self, func: ast.AST) -> list[ast.AST | None]:
        """The expressions `func` returns; a bare `return` or none returns None."""
        out: list[ast.AST | None] = []
        stack = list(func.body)
        while stack:
            node = stack.pop()
            if isinstance(node, ast.Return):
                out.append(node.value or ast.Constant(None))
            stack.extend(c for c in ast.iter_child_nodes(node)
                         if not isinstance(c, (*_SCOPES, ast.ClassDef)))
        return out or [ast.Constant(None)]

    def assigns(self, scope: ast.AST) -> dict[str, list[tuple[int, ast.AST | None]]]:
        if scope in self._assigns:
            return self._assigns[scope]
        out: dict[str, list[tuple[int, ast.AST | None]]] = {}
        stack = [scope.body] if isinstance(scope, ast.Lambda) else list(scope.body)
        while stack:
            node = stack.pop()
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for t in targets:
                    if isinstance(t, ast.Name):
                        out.setdefault(t.id, []).append((node.lineno, node.value))
                    else:
                        for n in ast.walk(t):
                            if isinstance(n, ast.Name):
                                out.setdefault(n.id, []).append((node.lineno, None))
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                for n in ast.walk(node.target):
                    if isinstance(n, ast.Name):
                        out.setdefault(n.id, []).append((node.lineno, None))
            for child in ast.iter_child_nodes(node):
                if not isinstance(child, (*_SCOPES, ast.ClassDef)):
                    stack.append(child)
        self._assigns[scope] = out
        return out

    def name_values(self, name: ast.Name) -> list[ast.AST | None]:
        """The expressions `name` may hold where it is used; None for unknown."""
        scope = self.scope(name)
        innermost = True
        while True:
            if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
                a = scope.args
                params = [p.arg for p in (*a.posonlyargs, *a.args, *a.kwonlyargs)]
                if name.id in params:
                    return self.param_values(scope, name.id)
            elif isinstance(scope, ast.Lambda):
                a = scope.args
                if name.id in [p.arg for p in (*a.posonlyargs, *a.args, *a.kwonlyargs)]:
                    return [None]
            found = self.assigns(scope).get(name.id)
            if found:
                if innermost:
                    found = [f for f in found if f[0] < name.lineno] or found
                return [max(found, key=lambda f: f[0])[1]]
            if scope is self.tree:
                return [None]
            scope = self.scope(scope)
            innermost = False

    def param_values(self, func: ast.AST, param: str) -> list[ast.AST | None]:
        """What callers pass for `param`. Methods are not followed."""
        if isinstance(self.parent.get(func), ast.ClassDef) or self.funcdefs.get(func.name) is not func:
            return [None]
        a = func.args
        positional = [p.arg for p in (*a.posonlyargs, *a.args)]
        out: list[ast.AST | None] = []
        defaults = dict(zip(positional[len(positional) - len(a.defaults):], a.defaults))
        defaults.update({p.arg: d for p, d in zip(a.kwonlyargs, a.kw_defaults) if d})
        if param in defaults:
            out.append(defaults[param])
        for call in ast.walk(self.tree):
            if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                    and call.func.id == func.name):
                continue
            if any(isinstance(x, ast.Starred) for x in call.args) or any(
                    k.arg is None for k in call.keywords):
                out.append(None)
            if param in positional and positional.index(param) < len(call.args):
                out.append(call.args[positional.index(param)])
            out.extend(k.value for k in call.keywords if k.arg == param)
        return out or [None]

    def kinds(self, node: ast.AST | None, depth: int = 0) -> set[tuple[str, int | None]]:
        """(kind, literal length) pairs `node` may evaluate to."""
        if node is None or depth > 8:
            return {("unknown", None)}
        if isinstance(node, ast.Constant):
            return {("str" if isinstance(node.value, str) else "scalar", None)}
        if isinstance(node, ast.JoinedStr):
            return {("str", None)}
        if isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant):
            return {("scalar", None)}
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            n = None if any(isinstance(e, ast.Starred) for e in node.elts) else len(node.elts)
            return {("tuple" if isinstance(node, ast.Tuple) else "list", n)}
        if isinstance(node, (ast.ListComp, ast.SetComp)):
            return {("list", None)}
        if isinstance(node, (ast.Dict, ast.DictComp)):
            return {("dict", None)}
        if isinstance(node, ast.IfExp):
            return self.kinds(node.body, depth + 1) | self.kinds(node.orelse, depth + 1)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mult)):
            return {(k, None) for k, _ in self.kinds(node.left, depth + 1)}
        if isinstance(node, ast.Name):
            out: set[tuple[str, int | None]] = set()
            for value in self.name_values(node):
                out |= self.kinds(value, depth + 1)
            return out
        if isinstance(node, ast.Call):
            f = node.func
            if (isinstance(f, ast.Name) and f.id in self.funcdefs
                    and f.id not in self.classdefs
                    and not isinstance(self.parent.get(self.funcdefs[f.id]), ast.ClassDef)):
                out = set()
                for value in self.returns(self.funcdefs[f.id]):
                    out |= self.kinds(value, depth + 1)
                return out
            return {(self._call_kind(node, depth), None)}
        return {("unknown", None)}

    def _call_kind(self, call: ast.Call, depth: int) -> str:
        f = call.func
        name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
        if name in _SKRUB_CHOICES:
            return "choice"
        if isinstance(f, ast.Name):
            if name in ("list", "sorted", "set"):
                return "list"
            if name in ("tuple", "dict"):
                return name
            if name == "str":
                return "str"
            if name in ("int", "float", "bool", "round", "len", "abs", "min", "max", "sum"):
                return "scalar"
            if name in self.classdefs:
                return "object"
            return "object" if name.lstrip("_")[:1].isupper() else "unknown"
        if isinstance(f, ast.Attribute):
            if name in ("tolist", "to_list", "split"):
                return "list"
            if name == "to_numpy" or (name in ("array", "asarray", "arange")
                                      and isinstance(f.value, ast.Name)
                                      and f.value.id in ("np", "numpy")):
                return "array"
            if name == "copy":
                kinds = {k for k, _ in self.kinds(f.value, depth + 1)}
                return kinds.pop() if len(kinds) == 1 else "unknown"
            return "object" if name.lstrip("_")[:1].isupper() else "unknown"
        return "unknown"

    def call_kwargs(self, call: ast.Call):
        """(param, value node) pairs, with `**params` expanded where it resolves."""
        for kw in call.keywords:
            if kw.arg is not None:
                yield kw.arg, kw.value
            else:
                yield from self._star(kw.value, 0)

    def _star(self, node: ast.AST | None, depth: int):
        if node is None or depth > 8:
            return
        if isinstance(node, ast.Name):
            for value in self.name_values(node):
                yield from self._star(value, depth + 1)
        elif isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if k is None:
                    yield from self._star(v, depth + 1)
                elif isinstance(k, ast.Constant) and isinstance(k.value, str):
                    yield k.value, v
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
              and node.func.id == "dict"):
            for kw in node.keywords:
                if kw.arg is None:
                    yield from self._star(kw.value, depth + 1)
                else:
                    yield kw.arg, kw.value


def _catboost_fault(param: str, kind: str, n: int | None, *,
                    subclass: bool) -> tuple[str, str] | None:
    """(what fails, the fix) for one CatBoost argument, or None if it clones and fits.

    `subclass` is True for a class that defines `__sklearn_clone__`, which
    clones any value but does not change what `fit` accepts.
    """
    if kind == "choice":
        return ("fails sklearn.base.clone(): a skrub choice inside a CatBoost "
                "argument cannot be cloned, and neither a tuple nor a subclass "
                "changes that",
                "choose over whole estimators instead, e.g. skrub.choose_from("
                "{\"d4\": CatBoostClassifier(depth=4, ...), \"d6\": "
                "CatBoostClassifier(depth=6, ...)}, name=\"model\")")
    if param in _CATBOOST_ARRAY_PARAMS:
        if kind == "tuple":
            return ("passes clone() but fails fit() with CatBoostError: "
                    "catboost.core.ARRAY_TYPES has no tuple, and a subclass "
                    "does not change that",
                    "use CatBoost's string syntax, e.g. monotone_constraints=\"(1,-1)\" "
                    "or feature_weights=\"0:1.0,1:2.0\"")
        if not subclass and kind in ("list", "array", "dict"):
            return ("fails sklearn.base.clone() because CatBoost.get_params() "
                    "deep-copies it",
                    "use CatBoost's string syntax, e.g. monotone_constraints=\"(1,-1)\" "
                    "or feature_weights=\"0:1.0,1:2.0\"; use a __sklearn_clone__ "
                    f"subclass only if the value has to stay a {kind}")
        return None
    if subclass:
        return None
    if param in _CATBOOST_METRIC_SEQ_PARAMS and kind in ("tuple", "list", "array"):
        return ("fails sklearn.base.clone(): CatBoost turns any metric sequence, "
                "a tuple included, back into a list",
                f"pass a single metric string ({param}=\"AUC\"); several metrics "
                "need a __sklearn_clone__ subclass")
    if param in _CATBOOST_OBJECT_PARAMS and kind == "object":
        return ("fails sklearn.base.clone() because CatBoost.get_params() "
                "deep-copies the object",
                "an object loss or metric has no plain spelling: use a "
                "__sklearn_clone__ subclass")
    if kind == "dict":
        if param == "class_weights":
            return ("fails sklearn.base.clone() because CatBoost.get_params() "
                    "deep-copies dicts",
                    "pass a positional tuple in class order, e.g. "
                    "class_weights=(1.0, 2.0), which also fits string labels; use "
                    "a __sklearn_clone__ subclass only if the mapping has to stay "
                    "a dict")
        return ("fails sklearn.base.clone() because CatBoost.get_params() "
                "deep-copies dicts",
                "this has no plain spelling: use a __sklearn_clone__ subclass")
    if kind in ("list", "array"):
        return ("fails sklearn.base.clone() because CatBoost.get_params() "
                f"deep-copies a {kind}",
                f"pass a tuple, e.g. {param}=(\"a\", \"b\") or "
                f"{param}=tuple(cols)")
    return None


def _catboost_has_plain_spelling(param: str, kind: str, n: int | None) -> bool:
    """Whether a value plain CatBoost cannot clone can be rewritten so it can."""
    if kind == "object" or (kind == "dict" and param not in _CATBOOST_ARRAY_PARAMS):
        return False
    if param in _CATBOOST_METRIC_SEQ_PARAMS:
        return n == 1
    return True


def _catboost_clone_check(source: str) -> list[tuple[str, str]]:
    """Catch CatBoost constructor args that break clone()/fit(), and needless subclasses.

    ``CatBoost.get_params()`` returns ``deepcopy(self._init_params)``, so plain
    ``CatBoost*`` fails ``sklearn.base.clone()`` on any list, ndarray, dict or
    object argument, and on a skrub choice. A ``tuple`` works for
    ``cat_features``/``class_weights``/etc. and keeps the exact upstream class,
    which stratum can cache (guide pitfall 15). The four ``ARRAY_TYPES``
    params reject a tuple at ``fit()``, with or without a subclass, and need
    CatBoost's string syntax. ``custom_metric``/``custom_loss`` sequences are
    turned back into lists in ``__init__``. A ``__sklearn_clone__`` subclass is
    flagged when plain CatBoost with the same arguments would clone and fit,
    because stratum marks a class defined in the pipeline ``Uncacheable``.

    Values are followed through names, factory parameters, ``**params``
    dicts and import aliases. A constructor inside another estimator's
    ``fit`` is skipped: sklearn clones the outer estimator, not that one.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    src = _CatBoostSource(tree)

    wrappers: dict[str, ast.ClassDef] = {}  # subclasses that only add __sklearn_clone__
    cloning: set[str] = set()  # subclasses that define __sklearn_clone__ at all
    for name, kind in src.callees.items():
        if kind[0] != "subclass" or name != kind[1]:
            continue
        cls = src.classdefs[name]
        methods = [m.name for m in cls.body
                   if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
        if "__sklearn_clone__" in methods:
            cloning.add(name)
            if methods == ["__sklearn_clone__"]:
                wrappers[name] = cls

    justified = dict.fromkeys(wrappers, False)  # plain fails with the same args
    needed = dict.fromkeys(wrappers, False)  # ... and no rewrite makes plain work
    out: list[tuple[str, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        hit = src.callee(node.func)
        if hit is None:
            continue
        cls_name = hit[1]
        is_sub = hit[0] == "subclass" and cls_name in cloning
        own = src.classdefs.get(cls_name) if hit[0] == "subclass" else None
        if own is not None and own.lineno <= node.lineno <= (own.end_lineno or own.lineno):
            continue
        label = ast.unparse(node.func)
        skipped = src.inside_fit(node)
        for param, value in src.call_kwargs(node):
            for kind, n in sorted(src.kinds(value), key=str):
                if cls_name in justified and (
                        kind == "unknown"
                        or _catboost_fault(param, kind, n, subclass=False)):
                    justified[cls_name] = True
                    needed[cls_name] |= (kind == "unknown"
                                         or not _catboost_has_plain_spelling(param, kind, n))
                fault = _catboost_fault(param, kind, n, subclass=is_sub)
                if fault is None or skipped:
                    continue
                why, fix = fault
                shown = ast.unparse(value)
                shown = shown if len(shown) <= 40 else shown[:37] + "..."
                out.append((ERROR, f"line {value.lineno}: {label}({param}={shown}) "
                            f"{why}; {fix} (guide pitfall 15)."))
                break

    for name, cls in wrappers.items():
        if not justified[name]:
            out.append((WARNING, f"line {cls.lineno}: {name} subclasses CatBoost only "
                        "for __sklearn_clone__, but plain CatBoost clones and fits "
                        "with the same arguments here. The subclass only makes "
                        "stratum mark the estimator Uncacheable: use plain "
                        "CatBoostClassifier / CatBoostRegressor / CatBoostRanker "
                        "(guide pitfall 15)."))
        elif not needed[name]:
            # Not the "same arguments" claim above: plain needs the rewrite first.
            out.append((WARNING, f"line {cls.lineno}: {name} subclasses CatBoost only "
                        "for __sklearn_clone__, and every argument that needs it has "
                        "a plain spelling: a tuple for a list (cat_features="
                        "tuple(cat_cols)), CatBoost's string syntax for "
                        "monotone_constraints / feature_weights, one metric string "
                        "for custom_metric. Rewrite those and use plain CatBoost, "
                        "which stratum can cache and a class defined in the "
                        "pipeline cannot (guide pitfall 15)."))
    return out


# Calls that RUN the cross-validation. Anything here executes on import unless it
# sits under the __main__ guard.
SCORING_CALLS = ("make_grid_search", "make_randomized_search", "cross_validate")

_THREAD_PARAMS = frozenset({
    "n_jobs", "thread_count", "nthread", "num_threads", "num_thread",
})
_OUTER_CV_CALLEES = frozenset({
    "cross_validate", "cross_val_score", "cross_val_predict",
    "GridSearchCV", "RandomizedSearchCV",
    "HalvingGridSearchCV", "HalvingRandomSearchCV",
})
_CONTRACT_SEARCH_CALLEES = frozenset({
    "make_grid_search", "make_randomized_search",
})
_XGB_CLASSES = frozenset({
    "XGBRegressor", "XGBClassifier", "XGBRanker",
    "XGBRFRegressor", "XGBRFClassifier",
})
_LGBM_CLASSES = frozenset({
    "LGBMRegressor", "LGBMClassifier", "LGBMRanker", "LGBMModel",
})
_CATBOOST_THREAD_CLASSES = frozenset({
    "CatBoostClassifier", "CatBoostRegressor", "CatBoostRanker", "CatBoost",
})
_SKLEARN_N_JOBS_CLASSES = frozenset({
    "BaggingClassifier", "BaggingRegressor",
    "CalibratedClassifierCV", "ColumnTransformer", "DBSCAN",
    "DictionaryLearning", "ElasticNetCV",
    "ExtraTreesClassifier", "ExtraTreesRegressor", "FeatureUnion",
    "GaussianProcessClassifier", "GraphicalLassoCV", "HDBSCAN",
    "IsolationForest", "Isomap",
    "KNeighborsClassifier", "KNeighborsRegressor", "KNeighborsTransformer",
    "KernelPCA", "LabelPropagation", "LabelSpreading",
    "LarsCV", "LassoCV", "LassoLarsCV", "LatentDirichletAllocation",
    "LinearRegression", "LocalOutlierFactor", "LocallyLinearEmbedding",
    "LogisticRegression", "LogisticRegressionCV", "MDS", "MeanShift",
    "MiniBatchDictionaryLearning", "MiniBatchSparsePCA",
    "MultiOutputClassifier", "MultiOutputRegressor",
    "MultiTaskElasticNetCV", "MultiTaskLassoCV",
    "NearestNeighbors", "Nystroem", "OPTICS",
    "OneVsOneClassifier", "OneVsRestClassifier",
    "OrthogonalMatchingPursuitCV", "OutputCodeClassifier",
    "PassiveAggressiveClassifier", "Perceptron", "RFECV",
    "RadiusNeighborsClassifier", "RadiusNeighborsRegressor", "RadiusNeighborsTransformer",
    "RandomForestClassifier", "RandomForestRegressor", "RandomTreesEmbedding",
    "SGDClassifier", "SequentialFeatureSelector", "SparseCoder", "SparsePCA",
    "SpectralClustering", "SpectralEmbedding",
    "StackingClassifier", "StackingRegressor", "TSNE", "TableVectorizer",
    "TheilSenRegressor", "TunedThresholdClassifierCV",
    "VotingClassifier", "VotingRegressor",
})
_VALID_FAMILY_THREAD_PARAMS: dict[str, frozenset[str]] = {
    "catboost": frozenset({"thread_count"}),
    "xgb": frozenset({"n_jobs", "nthread"}),
    "lgbm": frozenset({"n_jobs", "nthread", "num_threads", "num_thread"}),
    **{cls.lower(): frozenset({"n_jobs"}) for cls in _SKLEARN_N_JOBS_CLASSES},
}
_NATIVE_TRAIN_MODULES: dict[str, str] = {
    "xgboost": "xgb",
    "xgb": "xgb",
    "lightgbm": "lgbm",
    "lgb": "lgbm",
}
_NATIVE_TRAIN_FUNCS = frozenset({"train", "cv"})
_BINOP_SYMBOLS = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.FloorDiv: "//",
}


@dataclass(frozen=True)
class _ThreadSetting:
    lineno: int
    param: str
    value: str
    family: str | None = None
    callee: str | None = None
    validate_param: bool = True


@dataclass
class _DictEntry:
    lineno: int
    value: str
    consumed: bool = False


@dataclass(frozen=True)
class _ParamSpec:
    name: str
    pos_index: int | None
    default: ast.AST | None
    targets: tuple[tuple[str | None, str, bool], ...]


@dataclass
class _CallableSpec:
    params: tuple[_ParamSpec, ...]
    body_families: tuple[str, ...]
    def_env: dict[str, str | None] | None = None


def _parse_int(text: str) -> int | None:
    try:
        return int(text)
    except ValueError:
        return None


def _eval_thread_binop(op: ast.operator, left: str, right: str) -> str | None:
    sym = _BINOP_SYMBOLS.get(type(op))
    if sym is None:
        return None
    li, ri = _parse_int(left), _parse_int(right)
    if li is not None and ri is not None:
        if isinstance(op, ast.Add):
            return str(li + ri)
        if isinstance(op, ast.Sub):
            return str(li - ri)
        if isinstance(op, ast.Mult):
            return str(li * ri)
        if isinstance(op, ast.FloorDiv) and ri != 0:
            return str(li // ri)
    return f"{left} {sym} {right}"


def _resolve_thread_expr(
    node: ast.AST | None,
    env: dict[str, str | None],
    class_attrs: dict[str, dict[str, str]],
    var_classes: dict[str, str],
    argparse_defaults: dict[str, str],
    argparse_vars: set[str],
) -> str | None:
    if node is None:
        return None
    if isinstance(node, ast.Constant):
        if node.value is None or isinstance(node.value, bool):
            return None
        if isinstance(node.value, int):
            return str(node.value)
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _resolve_thread_expr(
            node.operand, env, class_attrs, var_classes, argparse_defaults, argparse_vars
        )
        if inner is None:
            return None
        val = _parse_int(inner)
        if val is not None:
            return str(-val if isinstance(node.op, ast.USub) else val)
        return f"-{inner}" if isinstance(node.op, ast.USub) else inner
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        base = node.value.id
        if base == "self":
            return None
        if base in class_attrs:
            return class_attrs[base].get(node.attr)
        if base in var_classes and var_classes[base] in class_attrs:
            return class_attrs[var_classes[base]].get(node.attr)
        if base in argparse_vars and node.attr in argparse_defaults:
            return argparse_defaults[node.attr]
        return None
    if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.Or, ast.And)):
        parts: list[str] = []
        for v in node.values:
            resolved = _resolve_thread_expr(
                v, env, class_attrs, var_classes, argparse_defaults, argparse_vars
            )
            if resolved is None:
                return None
            parts.append(resolved)
        op = " or " if isinstance(node.op, ast.Or) else " and "
        return op.join(parts)
    if isinstance(node, ast.BinOp):
        left = _resolve_thread_expr(
            node.left, env, class_attrs, var_classes, argparse_defaults, argparse_vars
        )
        right = _resolve_thread_expr(
            node.right, env, class_attrs, var_classes, argparse_defaults, argparse_vars
        )
        if left is None or right is None:
            return None
        return _eval_thread_binop(node.op, left, right)
    if isinstance(node, ast.Call):
        cname = _callee_name(node)
        if cname == "cpu_count":
            return "cpu_count()"
        if (isinstance(node.func, ast.Name) and node.func.id == "int"
                and len(node.args) == 1 and not node.keywords):
            return _resolve_thread_expr(
                node.args[0], env, class_attrs, var_classes, argparse_defaults, argparse_vars
            )
        if (isinstance(node.func, ast.Name) and node.func.id in ("min", "max")
                and node.args and not node.keywords):
            parts = []
            for a in node.args:
                resolved = _resolve_thread_expr(
                    a, env, class_attrs, var_classes, argparse_defaults, argparse_vars
                )
                if resolved is None:
                    return None
                parts.append(resolved)
            int_vals = [v for p in parts if (v := _parse_int(p)) is not None]
            if len(int_vals) == len(parts):
                return str(min(int_vals) if node.func.id == "min" else max(int_vals))
            return f"{node.func.id}({', '.join(parts)})"
    return None


def _known_class_family(name: str) -> str | None:
    if name in _XGB_CLASSES:
        return "xgb"
    if name in _LGBM_CLASSES:
        return "lgbm"
    if name in _CATBOOST_THREAD_CLASSES:
        return "catboost"
    if name in _SKLEARN_N_JOBS_CLASSES:
        return name.lower()
    return None


def _argparse_dest(call: ast.Call) -> str | None:
    for kw in call.keywords:
        if kw.arg == "dest" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
            return kw.value.value
    opts = [
        a.value for a in call.args
        if isinstance(a, ast.Constant) and isinstance(a.value, str)
    ]
    for opt in opts:
        if opt.startswith("--"):
            return opt.lstrip("-").replace("-", "_")
    for opt in opts:
        return opt.lstrip("-").replace("-", "_")
    return None


@dataclass
class _Scope:
    env: dict[str, str | None]
    dict_scopes: list[dict[str, dict[str, list[_DictEntry]]]]
    var_family: dict[str, str]
    var_classes: dict[str, str]
    callables: dict[str, _CallableSpec]
    argparse_vars: set[str]
    is_branch: bool = False

    def fork(self, *, push_dict: bool = False, clone_dicts: bool = False) -> _Scope:
        if clone_dicts:
            dicts = [
                {
                    dname: {
                        k: [_DictEntry(e.lineno, e.value, e.consumed) for e in elist]
                        for k, elist in entries.items()
                    }
                    for dname, entries in dscope.items()
                }
                for dscope in self.dict_scopes
            ]
        elif push_dict:
            dicts = [*self.dict_scopes, {}]
        else:
            dicts = self.dict_scopes
        return _Scope(
            dict(self.env), dicts,
            dict(self.var_family), dict(self.var_classes), dict(self.callables),
            set(self.argparse_vars), is_branch=clone_dicts,
        )


def _extract_thread_settings(source: str) -> list[_ThreadSetting] | None:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None

    module_alias: dict[str, str] = {}
    symbol_origin: dict[str, tuple[str, str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                module_alias[alias.asname or alias.name.split(".")[0]] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                symbol_origin[alias.asname or alias.name] = (node.module, alias.name)

    local_classdefs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
    class_family: dict[str, str] = {}
    for _ in range(len(local_classdefs) + 1):
        changed = False
        for name, cls in local_classdefs.items():
            if name in class_family:
                continue
            for b in cls.bases:
                bname = b.id if isinstance(b, ast.Name) else (
                    b.attr if isinstance(b, ast.Attribute) else ""
                )
                fam = class_family.get(bname) or _known_class_family(bname)
                if fam is None and bname in symbol_origin:
                    fam = _known_class_family(symbol_origin[bname][1])
                if fam is not None:
                    class_family[name] = fam
                    changed = True
                    break
        if not changed:
            break

    def direct_call_family(call: ast.Call) -> str | None:
        if isinstance(call.func, ast.Name):
            name = call.func.id
            if name in class_family:
                return class_family[name]
            if name in symbol_origin:
                mod, orig = symbol_origin[name]
                root_mod = mod.split(".")[0]
                if orig in _NATIVE_TRAIN_FUNCS and root_mod in _NATIVE_TRAIN_MODULES:
                    return _NATIVE_TRAIN_MODULES[root_mod]
                return _known_class_family(orig)
            return _known_class_family(name)
        if isinstance(call.func, ast.Attribute):
            attr = call.func.attr
            fam = _known_class_family(attr) or class_family.get(attr)
            if fam is not None:
                return fam
            if attr in _NATIVE_TRAIN_FUNCS and isinstance(call.func.value, ast.Name):
                base = call.func.value.id
                mod = module_alias.get(base, base).split(".")[0]
                if mod in _NATIVE_TRAIN_MODULES:
                    return _NATIVE_TRAIN_MODULES[mod]
        return None

    class_attrs: dict[str, dict[str, str]] = {}
    argparse_defaults: dict[str, str] = {}

    def resolve(node: ast.AST | None, scope: _Scope, *, env: dict[str, str | None] | None = None) -> str | None:
        return _resolve_thread_expr(
            node,
            scope.env if env is None else env,
            class_attrs,
            scope.var_classes,
            argparse_defaults,
            scope.argparse_vars,
        )

    def record_class_attrs(cls: ast.ClassDef, outer_env: dict[str, str | None]) -> None:
        cls_env = class_attrs.setdefault(cls.name, {})
        merged = {**outer_env, **cls_env}
        for stmt in cls.body:
            if isinstance(stmt, ast.Assign) and stmt.value is not None:
                for t in stmt.targets:
                    pairs = _unpack_assign_pairs(t, stmt.value)
                    resolved = [
                        (names, _resolve_thread_expr(rhs, merged, class_attrs, {}, argparse_defaults, set()))
                        for names, rhs in pairs
                    ]
                    for names, val in resolved:
                        for name in names:
                            merged[name] = val
                            if val is not None:
                                cls_env[name] = val
                            else:
                                cls_env.pop(name, None)
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                if isinstance(stmt.target, ast.Name):
                    val = _resolve_thread_expr(
                        stmt.value, merged, class_attrs, {}, argparse_defaults, set()
                    )
                    merged[stmt.target.id] = val
                    if val is not None:
                        cls_env[stmt.target.id] = val
                    else:
                        cls_env.pop(stmt.target.id, None)

    def record_argparse(
        call: ast.Call, env: dict[str, str | None], var_classes: dict[str, str], argparse_vars: set[str]
    ) -> None:
        if _callee_name(call) != "add_argument":
            return
        dest = _argparse_dest(call)
        if not dest:
            return
        for kw in call.keywords:
            if kw.arg == "default":
                val = _resolve_thread_expr(
                    kw.value, env, class_attrs, var_classes, argparse_defaults, argparse_vars
                )
                if val is not None:
                    argparse_defaults[dest] = val

    for cls in local_classdefs.values():
        record_class_attrs(cls, {})
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            record_argparse(node, {}, {}, set())

    def build_callable_spec(
        args: ast.arguments,
        body_nodes: list[ast.AST],
        *,
        drop_first: bool = False,
        base_family: str | None = None,
        init_fn: ast.FunctionDef | None = None,
        def_env: dict[str, str | None] | None = None,
    ) -> _CallableSpec:
        pos_args = list(args.posonlyargs) + list(args.args)
        pos_defaults: list[ast.AST | None] = [None] * (
            len(pos_args) - len(args.defaults)
        ) + list(args.defaults)
        if drop_first and pos_args:
            pos_args = pos_args[1:]
            pos_defaults = pos_defaults[1:]

        attr_to_param: dict[str, str] = {}
        if init_fn is not None:
            for sub in ast.walk(init_fn):
                if isinstance(sub, ast.Assign) and isinstance(sub.value, ast.Name):
                    for t in sub.targets:
                        if (isinstance(t, ast.Attribute)
                                and isinstance(t.value, ast.Name)
                                and t.value.id == "self"):
                            attr_to_param[t.attr] = sub.value.id

        body_fams: list[str] = [base_family] if base_family is not None else []
        param_targets: dict[str, list[tuple[str | None, str, bool]]] = {}

        def _ref_param(expr: ast.AST) -> str | None:
            if isinstance(expr, ast.Name):
                return expr.id
            if (isinstance(expr, ast.Attribute)
                    and isinstance(expr.value, ast.Name)
                    and expr.value.id == "self"):
                return attr_to_param.get(expr.attr)
            return None

        for root in body_nodes:
            for sub in ast.walk(root):
                if isinstance(sub, ast.Call):
                    cfam = direct_call_family(sub)
                    if cfam is not None and cfam not in body_fams:
                        body_fams.append(cfam)
                    for kw in sub.keywords:
                        if kw.arg in _THREAD_PARAMS:
                            pname = _ref_param(kw.value)
                            if pname is not None:
                                entry = (cfam, kw.arg, cfam is not None)
                                targets = param_targets.setdefault(pname, [])
                                if entry not in targets:
                                    targets.append(entry)

        body_fams_tuple = tuple(body_fams)
        specs: list[_ParamSpec] = []

        def add_param(pname: str, pos_idx: int | None, default: ast.AST | None) -> None:
            targets = param_targets.get(pname)
            if not targets and pname not in _THREAD_PARAMS:
                return
            if not targets:
                if len(body_fams_tuple) == 1:
                    targets = [(body_fams_tuple[0], pname, base_family is not None)]
                else:
                    targets = [(None, pname, False)]
            specs.append(_ParamSpec(pname, pos_idx, default, tuple(targets)))

        for idx, (arg, default) in enumerate(zip(pos_args, pos_defaults)):
            add_param(arg.arg, idx, default)
        for arg, default in zip(args.kwonlyargs, args.kw_defaults):
            add_param(arg.arg, None, default)
        return _CallableSpec(tuple(specs), body_fams_tuple, def_env)

    top_callables: dict[str, _CallableSpec] = {}
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            top_callables[stmt.name] = build_callable_spec(stmt.args, stmt.body)
        elif isinstance(stmt, ast.ClassDef):
            init_fn = _method(stmt, "__init__")
            if init_fn is not None:
                methods = [m for m in stmt.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
                top_callables[stmt.name] = build_callable_spec(
                    init_fn.args, methods, drop_first=True,
                    base_family=class_family.get(stmt.name), init_fn=init_fn,
                )

    settings: list[_ThreadSetting] = []
    handled_nodes: set[int] = set()

    def lookup_dict(name: str, scope: _Scope) -> dict[str, list[_DictEntry]] | None:
        for dscope in reversed(scope.dict_scopes):
            if name in dscope:
                return dscope[name]
        return None

    def get_or_create_dict(name: str, scope: _Scope) -> dict[str, list[_DictEntry]]:
        d = lookup_dict(name, scope)
        if d is None:
            d = {}
            scope.dict_scopes[-1][name] = d
        return d

    def flush_dict(entries: dict[str, list[_DictEntry]]) -> None:
        for param, elist in entries.items():
            for entry in elist:
                if not entry.consumed:
                    settings.append(
                        _ThreadSetting(entry.lineno, param, entry.value, family=None, validate_param=False)
                    )
                    entry.consumed = True

    def copy_dict_entries(src: dict[str, list[_DictEntry]] | None, dst: dict[str, list[_DictEntry]]) -> None:
        if not src:
            return
        for pk, elist in src.items():
            copied: list[_DictEntry] = []
            for entry in elist:
                entry.consumed = True
                copied.append(_DictEntry(entry.lineno, entry.value))
            dst[pk] = copied

    def extract_dict_node(node: ast.AST, scope: _Scope) -> dict[str, list[_DictEntry]] | None:
        if isinstance(node, ast.Dict):
            out: dict[str, list[_DictEntry]] = {}
            for k, v in zip(node.keys, node.values):
                if k is None:
                    if isinstance(v, ast.Name):
                        copy_dict_entries(lookup_dict(v.id, scope), out)
                    elif isinstance(v, ast.Dict):
                        sub = extract_dict_node(v, scope)
                        if sub:
                            out.update(sub)
                elif isinstance(k, ast.Constant) and isinstance(k.value, str) and k.value in _THREAD_PARAMS:
                    val = resolve(v, scope)
                    if val is not None:
                        out[k.value] = [_DictEntry(v.lineno, val)]
                    else:
                        out.pop(k.value, None)
            return out
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict":
            out = {}
            for kw in node.keywords:
                if kw.arg is None and isinstance(kw.value, ast.Name):
                    copy_dict_entries(lookup_dict(kw.value.id, scope), out)
                elif kw.arg in _THREAD_PARAMS:
                    val = resolve(kw.value, scope)
                    if val is not None:
                        out[kw.arg] = [_DictEntry(kw.value.lineno, val)]
                    else:
                        out.pop(kw.arg, None)
            return out
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "copy" and not node.args and not node.keywords
                and isinstance(node.func.value, ast.Name)):
            src = lookup_dict(node.func.value.id, scope)
            if src is not None:
                out = {}
                copy_dict_entries(src, out)
                return out
        return None

    def invalidate_target_names(target: ast.AST, scope: _Scope) -> None:
        if isinstance(target, ast.Name):
            scope.env[target.id] = None
            scope.var_family.pop(target.id, None)
            scope.var_classes.pop(target.id, None)
            scope.argparse_vars.discard(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                invalidate_target_names(elt, scope)
        elif isinstance(target, ast.Starred):
            invalidate_target_names(target.value, scope)

    def emit_dict_for_family(
        entries: dict[str, list[_DictEntry]],
        family: str | None,
        callee: str | None,
        *,
        validate_param: bool,
        skip_keys: set[str] = frozenset(),
        contract_search: bool = False,
    ) -> None:
        for param, elist in entries.items():
            for entry in elist:
                entry.consumed = True
                if param in skip_keys:
                    continue
                if contract_search and param == "n_jobs" and entry.value == "1":
                    continue
                settings.append(
                    _ThreadSetting(
                        entry.lineno, param, entry.value,
                        family=family, callee=callee, validate_param=validate_param,
                    )
                )

    def consume_dict_expr(
        expr: ast.AST,
        scope: _Scope,
        family: str | None,
        callee: str | None,
        *,
        validate_param: bool,
        skip_keys: set[str] = frozenset(),
        contract_search: bool = False,
    ) -> None:
        if isinstance(expr, ast.Name):
            d = lookup_dict(expr.id, scope)
            if d:
                emit_dict_for_family(
                    d, family, callee, validate_param=validate_param,
                    skip_keys=skip_keys, contract_search=contract_search,
                )
        else:
            sub = extract_dict_node(expr, scope)
            if sub is not None:
                handled_nodes.add(id(expr))
                emit_dict_for_family(
                    sub, family, callee, validate_param=validate_param,
                    skip_keys=skip_keys, contract_search=contract_search,
                )

    def walk_call_children(call: ast.Call, scope: _Scope, *, skip_thread_kws: bool = False) -> None:
        if isinstance(call.func, ast.Attribute):
            walk_expr(call.func.value, scope)
        elif isinstance(call.func, ast.Lambda):
            walk_expr(call.func, scope)
        for arg in call.args:
            walk_expr(arg, scope)
        for kw in call.keywords:
            if not (skip_thread_kws and kw.arg in _THREAD_PARAMS):
                walk_expr(kw.value, scope)

    def walk_expr(node: ast.AST | None, scope: _Scope) -> None:
        if node is None:
            return
        if isinstance(node, ast.Call):
            visit_call(node, scope)
            return
        if isinstance(node, ast.Dict):
            if id(node) not in handled_nodes:
                entries = extract_dict_node(node, scope) or {}
                for param, elist in entries.items():
                    for entry in elist:
                        settings.append(
                            _ThreadSetting(entry.lineno, param, entry.value, family=None, validate_param=False)
                        )
            for k, v in zip(node.keys, node.values):
                walk_expr(k, scope)
                walk_expr(v, scope)
            return
        if isinstance(node, ast.Lambda):
            for d in (*node.args.defaults, *node.args.kw_defaults):
                walk_expr(d, scope)
            sub = scope.fork(push_dict=True)
            for p in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
                sub.env[p.arg] = None
            if node.args.vararg:
                sub.env[node.args.vararg.arg] = None
            if node.args.kwarg:
                sub.env[node.args.kwarg.arg] = None
            walk_expr(node.body, sub)
            for entries in sub.dict_scopes[-1].values():
                flush_dict(entries)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            sub = scope.fork()
            for gen in node.generators:
                walk_expr(gen.iter, sub)
                invalidate_target_names(gen.target, sub)
                for if_expr in gen.ifs:
                    walk_expr(if_expr, sub)
            if isinstance(node, ast.DictComp):
                walk_expr(node.key, sub)
                walk_expr(node.value, sub)
            else:
                walk_expr(node.elt, sub)
            return
        for child in ast.iter_child_nodes(node):
            walk_expr(child, scope)

    def visit_call(call: ast.Call, scope: _Scope) -> None:
        if id(call) in handled_nodes:
            walk_call_children(call, scope)
            return

        callee = _callee_name(call)
        record_argparse(call, scope.env, scope.var_classes, scope.argparse_vars)

        if callee in _OUTER_CV_CALLEES:
            walk_call_children(call, scope, skip_thread_kws=True)
            return

        explicit_names = {kw.arg for kw in call.keywords if kw.arg is not None}

        if callee in _CONTRACT_SEARCH_CALLEES:
            for kw in call.keywords:
                if kw.arg is None:
                    consume_dict_expr(
                        kw.value, scope, callee, callee,
                        validate_param=False, skip_keys=explicit_names, contract_search=True,
                    )
                elif kw.arg in _THREAD_PARAMS:
                    val = resolve(kw.value, scope)
                    if val is not None and not (kw.arg == "n_jobs" and val == "1"):
                        settings.append(
                            _ThreadSetting(
                                kw.value.lineno, kw.arg, val,
                                family=callee, callee=callee, validate_param=False,
                            )
                        )
            walk_call_children(call, scope)
            return

        if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
            recv, attr = call.func.value.id, call.func.attr
            if attr == "setdefault" and len(call.args) >= 2:
                key_node, val_node = call.args[0], call.args[1]
                if (isinstance(key_node, ast.Constant)
                        and isinstance(key_node.value, str)
                        and key_node.value in _THREAD_PARAMS):
                    val = resolve(val_node, scope)
                    if val is not None:
                        d = get_or_create_dict(recv, scope)
                        if key_node.value not in d:
                            d[key_node.value] = [_DictEntry(val_node.lineno, val)]
                walk_call_children(call, scope)
                return
            if attr == "update":
                d = get_or_create_dict(recv, scope)
                if call.args:
                    first = call.args[0]
                    if isinstance(first, ast.Dict):
                        handled_nodes.add(id(first))
                        d.update(extract_dict_node(first, scope) or {})
                    elif isinstance(first, ast.Name):
                        copy_dict_entries(lookup_dict(first.id, scope), d)
                for kw in call.keywords:
                    if kw.arg in _THREAD_PARAMS:
                        val = resolve(kw.value, scope)
                        if val is not None:
                            d[kw.arg] = [_DictEntry(kw.value.lineno, val)]
                        else:
                            d.pop(kw.arg, None)
                walk_call_children(call, scope)
                return
            if attr == "set_params":
                fam = scope.var_family.get(recv)
                for kw in call.keywords:
                    if kw.arg is None:
                        consume_dict_expr(
                            kw.value, scope, fam, recv,
                            validate_param=(fam is not None), skip_keys=explicit_names,
                        )
                    elif kw.arg in _THREAD_PARAMS:
                        val = resolve(kw.value, scope)
                        if val is not None:
                            settings.append(
                                _ThreadSetting(
                                    kw.value.lineno, kw.arg, val,
                                    family=fam, callee=recv, validate_param=(fam is not None),
                                )
                            )
                walk_call_children(call, scope)
                return

        spec: _CallableSpec | None = None
        if isinstance(call.func, ast.Lambda):
            spec = build_callable_spec(call.func.args, [call.func.body], def_env=dict(scope.env))
        elif isinstance(call.func, ast.Name) and call.func.id in scope.callables:
            spec = scope.callables[call.func.id]

        direct_fam = direct_call_family(call)
        if direct_fam in ("xgb", "lgbm") and callee in _NATIVE_TRAIN_FUNCS:
            params_node = call.args[0] if call.args else next(
                (kw.value for kw in call.keywords if kw.arg == "params"), None
            )
            if params_node is not None:
                consume_dict_expr(params_node, scope, direct_fam, callee, validate_param=True)

        unpack_fam = direct_fam or (
            spec.body_families[0] if spec and len(spec.body_families) == 1 else None
        )
        for kw in call.keywords:
            if kw.arg is None:
                consume_dict_expr(
                    kw.value, scope, unpack_fam, callee,
                    validate_param=(direct_fam is not None), skip_keys=explicit_names,
                )

        if spec is not None:
            has_star = any(isinstance(a, ast.Starred) for a in call.args) or any(
                kw.arg is None for kw in call.keywords
            )
            kw_map = {kw.arg: kw.value for kw in call.keywords if kw.arg is not None}
            handled_kws: set[str] = set()
            for p in spec.params:
                val: str | None = None
                lineno = call.lineno
                if p.name in kw_map:
                    handled_kws.add(p.name)
                    val = resolve(kw_map[p.name], scope)
                    lineno = kw_map[p.name].lineno
                elif p.pos_index is not None and not has_star and p.pos_index < len(call.args):
                    arg_node = call.args[p.pos_index]
                    val = resolve(arg_node, scope)
                    lineno = arg_node.lineno
                elif not has_star and p.default is not None:
                    default_env = spec.def_env if spec.def_env is not None else scope.env
                    val = resolve(p.default, scope, env=default_env)
                if val is not None:
                    for tfam, tparam, tvp in p.targets:
                        settings.append(
                            _ThreadSetting(
                                lineno, tparam, val,
                                family=tfam, callee=callee, validate_param=tvp,
                            )
                        )
            for kw in call.keywords:
                if kw.arg in _THREAD_PARAMS and kw.arg not in handled_kws:
                    val = resolve(kw.value, scope)
                    if val is not None:
                        settings.append(
                            _ThreadSetting(
                                kw.value.lineno, kw.arg, val,
                                family=unpack_fam, callee=callee,
                                validate_param=(direct_fam is not None),
                            )
                        )
            if len(spec.body_families) == 1:
                for arg in (*call.args, *(kw.value for kw in call.keywords if kw.arg is not None)):
                    if isinstance(arg, ast.Name):
                        d = lookup_dict(arg.id, scope)
                        if d:
                            emit_dict_for_family(
                                d, spec.body_families[0], callee, validate_param=False
                            )
        else:
            for kw in call.keywords:
                if kw.arg in _THREAD_PARAMS:
                    val = resolve(kw.value, scope)
                    if val is not None:
                        settings.append(
                            _ThreadSetting(
                                kw.value.lineno, kw.arg, val,
                                family=direct_fam, callee=callee,
                                validate_param=(direct_fam is not None),
                            )
                        )

        walk_call_children(call, scope)

    def infer_expr_family(expr: ast.AST, scope: _Scope) -> str | None:
        if not isinstance(expr, ast.Call):
            return None
        fam = direct_call_family(expr)
        if fam is not None:
            return fam
        if isinstance(expr.func, ast.Name) and expr.func.id in scope.callables:
            bfams = scope.callables[expr.func.id].body_families
            if len(bfams) == 1:
                return bfams[0]
        if (isinstance(expr.func, ast.Attribute)
                and expr.func.attr in ("fit", "set_params", "set_output")):
            recv = expr.func.value
            if isinstance(recv, ast.Name):
                return scope.var_family.get(recv.id)
            return infer_expr_family(recv, scope)
        return None

    def bind_name(
        name: str,
        rhs: ast.AST,
        resolved_val: str | None,
        pre_dict: dict[str, list[_DictEntry]] | None,
        scope: _Scope,
    ) -> None:
        old_dict = scope.dict_scopes[-1].pop(name, None)
        if old_dict is not None and not scope.is_branch:
            flush_dict(old_dict)
        scope.env[name] = resolved_val
        scope.var_family.pop(name, None)
        scope.var_classes.pop(name, None)
        scope.argparse_vars.discard(name)
        if name in scope.callables and name not in top_callables:
            scope.callables.pop(name, None)

        if pre_dict is not None:
            scope.dict_scopes[-1][name] = pre_dict
        elif isinstance(rhs, ast.Lambda):
            scope.callables[name] = build_callable_spec(rhs.args, [rhs.body], def_env=dict(scope.env))
        elif isinstance(rhs, ast.Call):
            if _callee_name(rhs) in ("parse_args", "parse_known_args"):
                scope.argparse_vars.add(name)
            fam = infer_expr_family(rhs, scope)
            if fam is not None:
                scope.var_family[name] = fam
            cname = _callee_name(rhs)
            if cname in local_classdefs:
                scope.var_classes[name] = cname

    def emit_attr_write(target: ast.Attribute, value: ast.AST, scope: _Scope) -> None:
        if target.attr not in _THREAD_PARAMS:
            return
        val = resolve(value, scope)
        if val is None:
            return
        base_name = target.value.id if isinstance(target.value, ast.Name) else None
        fam = scope.var_family.get(base_name) if base_name else None
        settings.append(
            _ThreadSetting(
                value.lineno, target.attr, val,
                family=fam, callee=base_name, validate_param=(fam is not None),
            )
        )

    def walk_func_body(
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        scope: _Scope,
        *,
        self_family: str | None = None,
    ) -> None:
        sub = scope.fork(push_dict=True)
        for p in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs):
            sub.env[p.arg] = None
        if fn.args.vararg:
            sub.env[fn.args.vararg.arg] = None
        if fn.args.kwarg:
            sub.env[fn.args.kwarg.arg] = None
        if self_family is not None:
            sub.var_family["self"] = self_family
        walk_block(fn.body, sub)
        for entries in sub.dict_scopes[-1].values():
            flush_dict(entries)

    def walk_class_methods(cls: ast.ClassDef, scope: _Scope) -> None:
        spec = scope.callables.get(cls.name)
        self_fam = class_family.get(cls.name) or (
            spec.body_families[0] if spec and len(spec.body_families) == 1 else None
        )
        for item in cls.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for node in (*item.decorator_list, *item.args.defaults, *item.args.kw_defaults):
                    walk_expr(node, scope)
                walk_func_body(item, scope, self_family=self_fam)

    def walk_block(stmts: list[ast.stmt], scope: _Scope, *, defer_defs: bool = False) -> None:
        deferred: list[ast.AST] = []
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                scope.callables[stmt.name] = build_callable_spec(
                    stmt.args, stmt.body, def_env=dict(scope.env)
                )
                for node in (*stmt.decorator_list, *stmt.args.defaults, *stmt.args.kw_defaults):
                    walk_expr(node, scope)
                if defer_defs:
                    deferred.append(stmt)
                else:
                    walk_func_body(stmt, scope)
            elif isinstance(stmt, ast.ClassDef):
                record_class_attrs(stmt, scope.env)
                init_fn = _method(stmt, "__init__")
                if init_fn is not None:
                    methods = [m for m in stmt.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
                    scope.callables[stmt.name] = build_callable_spec(
                        init_fn.args, methods, drop_first=True,
                        base_family=class_family.get(stmt.name),
                        init_fn=init_fn, def_env=dict(scope.env),
                    )
                for dec in stmt.decorator_list:
                    walk_expr(dec, scope)
                if defer_defs:
                    deferred.append(stmt)
                else:
                    walk_class_methods(stmt, scope)
            elif isinstance(stmt, ast.Assign):
                prepared: list[tuple[ast.AST, list[tuple[set[str], ast.AST, str | None, dict[str, list[_DictEntry]] | None]]]] = []
                for target in stmt.targets:
                    if isinstance(target, (ast.Subscript, ast.Attribute)):
                        prepared.append((target, []))
                        continue
                    pairs = _unpack_assign_pairs(target, stmt.value)
                    items: list[tuple[set[str], ast.AST, str | None, dict[str, list[_DictEntry]] | None]] = []
                    for names, rhs in pairs:
                        pre_dict = extract_dict_node(rhs, scope)
                        if pre_dict is not None:
                            handled_nodes.add(id(rhs))
                        items.append((names, rhs, resolve(rhs, scope), pre_dict))
                    prepared.append((target, items))

                walk_expr(stmt.value, scope)

                for target, items in prepared:
                    if isinstance(target, ast.Subscript):
                        walk_expr(target.value, scope)
                        walk_expr(target.slice, scope)
                        if (isinstance(target.slice, ast.Constant)
                                and isinstance(target.slice.value, str)
                                and target.slice.value in _THREAD_PARAMS):
                            val = resolve(stmt.value, scope)
                            if isinstance(target.value, ast.Name):
                                d = get_or_create_dict(target.value.id, scope)
                                if val is not None:
                                    d[target.slice.value] = [_DictEntry(stmt.value.lineno, val)]
                                else:
                                    d.pop(target.slice.value, None)
                            elif val is not None:
                                settings.append(
                                    _ThreadSetting(
                                        stmt.value.lineno, target.slice.value, val,
                                        family=None, validate_param=False,
                                    )
                                )
                    elif isinstance(target, ast.Attribute):
                        walk_expr(target.value, scope)
                        emit_attr_write(target, stmt.value, scope)
                    elif items:
                        for names, rhs, val, pre_dict in items:
                            for name in names:
                                bind_name(name, rhs, val, pre_dict, scope)
                    else:
                        invalidate_target_names(target, scope)
                        if (isinstance(stmt.value, ast.Call)
                                and _callee_name(stmt.value) == "parse_known_args"
                                and isinstance(target, (ast.Tuple, ast.List))
                                and target.elts and isinstance(target.elts[0], ast.Name)):
                            scope.argparse_vars.add(target.elts[0].id)
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                pre_dict = None
                if isinstance(stmt.target, ast.Name):
                    pre_dict = extract_dict_node(stmt.value, scope)
                    if pre_dict is not None:
                        handled_nodes.add(id(stmt.value))
                val = resolve(stmt.value, scope)
                walk_expr(stmt.value, scope)
                if isinstance(stmt.target, ast.Name):
                    bind_name(stmt.target.id, stmt.value, val, pre_dict, scope)
                elif isinstance(stmt.target, ast.Attribute):
                    emit_attr_write(stmt.target, stmt.value, scope)
            elif isinstance(stmt, ast.AugAssign):
                walk_expr(stmt.value, scope)
                if isinstance(stmt.target, ast.Name):
                    cur = scope.env.get(stmt.target.id)
                    rhs = resolve(stmt.value, scope)
                    scope.env[stmt.target.id] = (
                        _eval_thread_binop(stmt.op, cur, rhs)
                        if cur is not None and rhs is not None else None
                    )
            elif isinstance(stmt, ast.If):
                walk_expr(stmt.test, scope)
                then_scope = scope.fork(clone_dicts=True)
                else_scope = scope.fork(clone_dicts=True)
                walk_block(stmt.body, then_scope)
                walk_block(stmt.orelse, else_scope)
                for k in (set(then_scope.env) | set(else_scope.env)):
                    tv, ev = then_scope.env.get(k), else_scope.env.get(k)
                    if tv == ev:
                        scope.env[k] = tv
                    elif not stmt.orelse and k not in scope.env:
                        scope.env[k] = tv
                    elif scope.env.get(k) != tv or scope.env.get(k) != ev:
                        scope.env[k] = None
                for k, fv in then_scope.var_family.items():
                    if not stmt.orelse or else_scope.var_family.get(k) == fv:
                        scope.var_family[k] = fv
                scope.argparse_vars |= then_scope.argparse_vars | else_scope.argparse_vars
                for lvl in range(len(scope.dict_scopes)):
                    base_d = scope.dict_scopes[lvl]
                    t_d = then_scope.dict_scopes[lvl]
                    e_d = else_scope.dict_scopes[lvl]
                    for dname in (set(base_d) | set(t_d) | set(e_d)):
                        merged_entries: dict[str, list[_DictEntry]] = {}
                        for branch_d in (t_d.get(dname, {}), e_d.get(dname, {})):
                            for pk, elist in branch_d.items():
                                dst = merged_entries.setdefault(pk, [])
                                for entry in elist:
                                    existing = next(
                                        (x for x in dst if x.lineno == entry.lineno and x.value == entry.value),
                                        None,
                                    )
                                    if existing is None:
                                        dst.append(_DictEntry(entry.lineno, entry.value, entry.consumed))
                                    elif entry.consumed:
                                        existing.consumed = True
                        if merged_entries:
                            base_d[dname] = merged_entries
                        else:
                            base_d.pop(dname, None)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    walk_expr(item.context_expr, scope)
                    if item.optional_vars is not None:
                        invalidate_target_names(item.optional_vars, scope)
                walk_block(stmt.body, scope)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                walk_expr(stmt.iter, scope)
                invalidate_target_names(stmt.target, scope)
                walk_block(stmt.body, scope)
                walk_block(stmt.orelse, scope)
            elif isinstance(stmt, ast.While):
                walk_expr(stmt.test, scope)
                walk_block(stmt.body, scope)
                walk_block(stmt.orelse, scope)
            elif isinstance(stmt, ast.Try):
                walk_block(stmt.body, scope)
                for h in stmt.handlers:
                    if h.name:
                        scope.env[h.name] = None
                    walk_block(h.body, scope)
                walk_block(stmt.orelse, scope)
                walk_block(stmt.finalbody, scope)
            else:
                for child in ast.iter_child_nodes(stmt):
                    walk_expr(child, scope)

        for node in deferred:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                walk_func_body(node, scope)
            elif isinstance(node, ast.ClassDef):
                walk_class_methods(node, scope)

    root_scope = _Scope({}, [{}], {}, {}, dict(top_callables), set())
    walk_block(tree.body, root_scope, defer_defs=True)
    for entries in root_scope.dict_scopes[0].values():
        flush_dict(entries)
    return settings


def _thread_arg_check(source: str, original: str | None) -> list[tuple[str, str]]:
    cand_settings = _extract_thread_settings(source)
    if cand_settings is None:
        return []

    out: list[tuple[str, str]] = []
    seen_errors: set[tuple[int, str, str]] = set()
    invalid_or_contract: set[int] = set()

    for idx, s in enumerate(cand_settings):
        if s.family in _CONTRACT_SEARCH_CALLEES:
            invalid_or_contract.add(idx)
            key = (s.lineno, s.param, s.value)
            if key not in seen_errors:
                seen_errors.add(key)
                out.append((ERROR, f"line {s.lineno}: {s.callee}({s.param}={s.value}) "
                            "violates the output contract; always pass `n_jobs=1` to "
                            f"`{s.callee}()` so outer grid search never competes with "
                            "inner estimator threading."))
            continue
        if (s.validate_param and s.family in _VALID_FAMILY_THREAD_PARAMS
                and s.param not in _VALID_FAMILY_THREAD_PARAMS[s.family]):
            invalid_or_contract.add(idx)
            key = (s.lineno, s.param, s.value)
            if key not in seen_errors:
                seen_errors.add(key)
                valid = ", ".join(sorted(_VALID_FAMILY_THREAD_PARAMS[s.family]))
                out.append((ERROR, f"line {s.lineno}: {s.param}={s.value} is not a valid "
                            f"thread parameter for {s.family} (use {valid})."))

    if not original:
        return out
    orig_settings = _extract_thread_settings(original)
    if orig_settings is None:
        return out

    orig_by_family: dict[str, set[str]] = {}
    orig_wildcard: set[str] = set()
    for s in orig_settings:
        if s.family in _CONTRACT_SEARCH_CALLEES:
            continue
        if s.family is None:
            orig_wildcard.add(s.value)
        else:
            orig_by_family.setdefault(s.family, set()).add(s.value)
    orig_all_values = set(orig_wildcard).union(*orig_by_family.values())

    for idx, s in enumerate(cand_settings):
        if idx in invalid_or_contract:
            continue
        if s.family is not None:
            allowed = orig_by_family.get(s.family, set()) | orig_wildcard
            if s.value in allowed:
                continue
            fam_orig = orig_by_family.get(s.family, set())
            orig_desc = (
                f"original sets {', '.join(sorted(fam_orig))} for {s.family}"
                if fam_orig else (
                    f"original sets no thread arguments for {s.family}"
                    if orig_all_values else "original sets no thread arguments"
                )
            )
        else:
            if s.value in orig_all_values:
                continue
            orig_desc = (
                f"original sets {', '.join(sorted(orig_all_values))}"
                if orig_all_values else "original sets no thread arguments"
            )
        key = (s.lineno, s.param, s.value)
        if key in seen_errors:
            continue
        seen_errors.add(key)
        out.append((ERROR, f"line {s.lineno}: {s.param}={s.value} does not match "
                    f"the original ({orig_desc}). Never silently add or alter "
                    "thread caps; doing so distorts runtime benchmarks and "
                    "parallel floating-point reductions."))

    cand_by_family: dict[str, set[str]] = {}
    cand_wildcard: set[str] = set()
    for s in cand_settings:
        if s.family in _CONTRACT_SEARCH_CALLEES:
            continue
        if s.family is None:
            cand_wildcard.add(s.value)
        else:
            cand_by_family.setdefault(s.family, set()).add(s.value)
    cand_all_values = set(cand_wildcard).union(*cand_by_family.values())

    for fam, vals in sorted(orig_by_family.items()):
        dropped = sorted(vals - cand_by_family.get(fam, set()) - cand_wildcard)
        if dropped:
            out.append((WARNING, f"original sets thread value(s) {', '.join(dropped)} "
                        f"for {fam} that were dropped in this conversion. Preserve "
                        "the original's thread parameters (`n_jobs`, `thread_count`, "
                        "`nthread`, `num_threads`, `num_thread`)."))
    dropped_wild = sorted(orig_wildcard - cand_all_values)
    if dropped_wild:
        out.append((WARNING, f"original sets thread value(s) {', '.join(dropped_wild)} "
                    "that were dropped in this conversion. Preserve the original's "
                    "thread parameters (`n_jobs`, `thread_count`, `nthread`, "
                    "`num_threads`, `num_thread`)."))
    return out


def _main_guard_check(source: str) -> list[tuple[str, str]]:
    """The scoring block must run only under `if __name__ == "__main__":`.

    A regex cannot express this. The old string-presence rule was wrong in BOTH
    directions: it rejected a legitimate compound guard
    (`if __name__ == "__main__" and args.search:`), and -- worse -- it passed a
    file carrying the guard somewhere while scoring at module level, which is the
    exact thing the guard exists to prevent. Such a file fits models the moment the
    validator imports it, surfacing as a build timeout or a missing-data traceback
    instead of a contract error.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    def is_main_test(node) -> bool:
        """True if `__name__ == "__main__"` appears anywhere in the condition.

        Walking the whole test accepts `and`/`or` compounds and either operand
        order, while a bare `if args.search:` still does not match.
        """
        for cmp_ in (n for n in ast.walk(node) if isinstance(n, ast.Compare)):
            sides = [cmp_.left, *cmp_.comparators]
            names = {s.id for s in sides if isinstance(s, ast.Name)}
            consts = {s.value for s in sides if isinstance(s, ast.Constant)}
            if "__name__" in names and "__main__" in consts:
                return True
        return False

    guarded: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and is_main_test(node.test):
            for stmt in node.body:
                guarded.update(n.lineno for n in ast.walk(stmt)
                               if hasattr(n, "lineno"))

    out: list[tuple[str, str]] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in SCORING_CALLS):
            continue
        if node.lineno in guarded:
            continue
        where = ("outside it" if guarded else
                 "and the file has no such guard at all")
        out.append((ERROR, f"line {node.lineno}: {node.func.attr}() runs at import "
                    f"time -- it must sit inside `if __name__ == \"__main__\":` "
                    f"({where}), so importing the file builds the plan without "
                    "reading data or fitting a model."))
    return out


def _arg_checks(source: str) -> list[tuple[str, str]]:
    """(level, message) pairs from checks over parsed call arguments."""
    out: list[tuple[str, str]] = []

    for lineno, args in _calls(source, "mark_as_X"):
        if not re.search(r"\bcv\s*=", args):
            out.append((ERROR, f"line {lineno}: mark_as_X() carries no cv= -- the CV "
                               "splitter must be passed here, the only place it can live."))
        elif not re.search(r"\bsplit_kwargs\s*=", args):
            # skrub < 0.10 keeps a missing split_kwargs as None and later does
            # `**None`: the plan builds, then dies inside make_grid_search.
            out.append((ERROR, f"line {lineno}: pass split_kwargs={{}} next to cv= on "
                               "mark_as_X (or a real dict for a grouped splitter). "
                               "Without it skrub < 0.10 raises `TypeError: argument "
                               "after ** must be a mapping, not NoneType` at scoring "
                               "time, long after the plan builds cleanly."))

    seen_search = False
    for lineno, args in _calls(source, "make_grid_search"):
        seen_search = True
        if re.search(r"\bcv\s*=", args):
            out.append((ERROR, f"line {lineno}: a cv= passed to make_grid_search "
                               "OVERRIDES mark_as_X(cv=...) -- pass none here "
                               "(guide section 3)."))
        if not re.search(r"\bfitted\s*=\s*True", args):
            out.append((ERROR, f"line {lineno}: make_grid_search must be called with "
                               "fitted=True (that is what runs the cross-validation)."))
        if not re.search(r"\brefit\s*=\s*False", args):
            out.append((ERROR, f"line {lineno}: make_grid_search must be called with "
                               "refit=False (the full-data refit is not needed)."))
        if not re.search(r"\bscoring\s*=", args):
            out.append((ERROR, f"line {lineno}: pass scoring=\"<sklearn scorer>\" to "
                               "make_grid_search, matching the original's metric."))
    if not seen_search:
        out.append((ERROR, "score the plan with `pred.skb.make_grid_search(n_jobs=1, "
                           "fitted=True, refit=False, scoring=...)`."))

    out += _main_guard_check(source)
    out += _target_transform_check(source)
    out += _udf_check(source)
    out += _transformer_output_check(source)
    out += _early_stopping_check(source)
    out += _pandas_transformer_check(source)
    out += _gratuitous_wrapper_check(source)
    out += _nested_learner_check(source)
    out += _opaque_ensemble_wrapper_check(source)
    out += _kwarg_obfuscation_check(source)
    out += _dead_identity_check(source)
    out += _transformer_fit_kwargs_check(source)
    out += _sparse_densify_check(source)
    out += _catboost_clone_check(source)

    for lineno, args in _calls(source, ".skb.concat"):
        if args.strip() and not args.lstrip().startswith("["):
            out.append((ERROR, f"line {lineno}: .skb.concat takes a LIST of others: "
                               "a.skb.concat([b], axis=1)."))
    return out


def strip_noncode(source: str) -> str:
    """Blank out comments and multi-line (doc)strings, preserving line numbers.

    Rules must fire on real code only: a comment saying "the submission code was
    dropped" or a docstring quoting `train_test_split` is not a violation. Single
    -line string literals are kept, since some rules match path literals.
    """
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return source
    lines = source.splitlines(keepends=True)
    for tok in tokens:
        if tok.type == tokenize.COMMENT or (
                tok.type == tokenize.STRING and tok.end[0] > tok.start[0]):
            (srow, scol), (erow, ecol) = tok.start, tok.end
            for row in range(srow, erow + 1):
                idx = row - 1
                if idx >= len(lines):
                    break
                line = lines[idx]
                start = scol if row == srow else 0
                end = ecol if row == erow else len(line.rstrip("\n"))
                lines[idx] = line[:start] + " " * (end - start) + line[end:]
    return "".join(lines)



def _stratum_checks(source: str) -> list[tuple[str, str]]:
    """Contract items that only apply when the target engine is stratum.

    Both failures are silent rather than loud, which is why they are checked:
    a search outside ``config(scheduler=True)`` quietly falls back to the slow
    evaluator (the whole reason for choosing stratum), and reading
    ``mean_test_score`` off a polars frame raises only once the run has already
    finished and the score has been computed.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    out: list[tuple[str, str]] = []

    scheduler_lines: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.With):
            continue
        for item in node.items:
            call = item.context_expr
            if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                    and call.func.attr == "config"
                    and any(kw.arg == "scheduler" for kw in call.keywords)):
                for stmt in node.body:
                    scheduler_lines.update(
                        n.lineno for n in ast.walk(stmt) if hasattr(n, "lineno"))

    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "make_grid_search"
                and node.lineno not in scheduler_lines):
            out.append((ERROR, f"line {node.lineno}: make_grid_search() outside "
                        "`with skrub.config(scheduler=True):` -- on stratum that "
                        "silently uses the slow evaluator, which is the one thing "
                        "choosing stratum was meant to avoid."))

    for node in ast.walk(tree):
        if (isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant)
                and node.slice.value == "mean_test_score"):
            out.append((ERROR, f"line {node.lineno}: results_[\"mean_test_score\"] is "
                        "the pandas shape. stratum returns a POLARS frame with columns "
                        "`id` and `scores`, sorted best-first: use results_[\"scores\"] "
                        "and results_[\"scores\"][0]."))

    if not re.search(r"^\s*import\s+stratum\s+as\s+skrub\b", source, re.MULTILINE):
        out.append((ERROR, "the engine is stratum: import it as "
                    "`import stratum as skrub`, so the rest of the plan is unchanged."))
    return out


def run_checks(source: str, *, strict: bool = False,
               engine: str = "skrub",
               original: str | None = None) -> CheckReport:
    raw_source = source
    source = strip_noncode(source)
    toplevel = mask_functions(source)
    regions = {"all": source, "plan": plan_block(source),
               "toplevel": toplevel,
               # early stopping declared via fit_kwargs is legitimate (section 7)
               "toplevel-no-kwargs": mask_method_kwargs(toplevel)}
    errors: list[str] = []
    warnings: list[str] = []
    for rule in RULES:
        region = regions[rule.scope]
        for msg in rule.check(region):
            if rule.level == ERROR or strict:
                errors.append(msg)
            else:
                warnings.append(msg)
        if rule.kind == "forbid" and rule.scope != "all" and rule.level == ERROR:
            # an error-level rule outside its scope: report, never force a repair.
            # For plan-scoped rules the advisory also skips def/class bodies: in-place
            # column assignment and .copy() inside a custom transformer are the
            # patterns the contract ASKS for, so warning about them is pure noise.
            outside = (_complement(regions["toplevel"], region) if rule.scope == "plan"
                       else _complement(source, region))
            # ...minus the section 7 splitter, where the "manual split" advisory
            # would argue for deleting the early-stopping eval set.
            outside = mask_sanctioned_split(outside)
            for msg in rule.check(outside):
                warnings.append(msg)
    engine_checks = _stratum_checks(source) if engine == "stratum" else []
    for level, msg in list(_arg_checks(source)) + engine_checks:
        (errors if level == ERROR or strict else warnings).append(msg)
    for level, msg in _dropped_early_stopping_check(source, original):
        (errors if level == ERROR or strict else warnings).append(msg)
    for level, msg in _thread_arg_check(raw_source, original):
        (errors if level == ERROR or strict else warnings).append(msg)
    return CheckReport(errors, warnings)
