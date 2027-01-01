"""The emitter: every code cell of a `Program` as an `ast.Module`.

Code is built only as `ast` nodes and rendered by `ast.unparse`; this package holds no
f-string, no ``str.format`` and no ``%`` formatting (the scan of
``tests/test_longhand_emitter.py``). Every statement of the IR has one rule here, reached by a
``match`` that ends in `assert_never`, so a statement without a rule fails the type check and
the completeness test.

User text is written only as `ast.Constant` operands: a file name, a unit or a
step parameter is quoted by `ast.unparse` and can never become code. Names in the generated
code (``raw_1``, ``signal_2``, ``INPUT_1``) are made here from numbers, never from user text.

Exit codes of a generated file are those of the verification file (`spectrafit.report.verify`):
0 reproduced, 2 an inside input resolves outside the project, 3 an input is missing or has
another hash (nothing was read), 4 a file or a step no longer makes the document it made, 5 the
ResultDigest or the standalone check differs, 9 a notebook cannot find its own file.
"""

import ast
import math
from collections.abc import Sequence
from pathlib import PurePosixPath
from typing import Final, assert_never

from pydantic import JsonValue

from spectrafit.report.longhand.ir import (
    ArgExpr,
    BinaryExpr,
    CheckDigest,
    CheckInputs,
    CheckStandalone,
    CodeCell,
    ConstExpr,
    Expr,
    FindRoot,
    FitAndRebuild,
    FixedValue,
    Form,
    FreeValue,
    IsolateImports,
    ParameterValue,
    ReadColumnsInput,
    ReadTableInput,
    ReferenceSpec,
    RunStep,
    SolveStandalone,
    Statement,
    SummedValue,
    TiedValue,
    UnaryExpr,
    XExpr,
)
from spectrafit.report.verify import (
    EXIT_DIGEST_DIFFERS,
    EXIT_ERROR,
    EXIT_INPUT_CHANGED,
    EXIT_LINEAGE_DIFFERS,
    EXIT_NOT_FOUND,
    InsideLocator,
    OutsideLocator,
)

LONGHAND_FOLDER: Final[str] = "longhand"
"""Project folder that holds Longhand files; the project root is its parent."""

NOTEBOOK_MARK: Final[str] = "spectrafit_longhand"
"""Key of the code-cell metadata by which a notebook finds its own file; the value is the target."""

NOTEBOOK_CAP: Final[int] = 1 << 20
"""Largest notebook file, in bytes, the upward search reads (1 MiB)."""

SOLVER_TOLERANCE: Final[float] = 1e-15
"""xtol, ftol and gtol of the standalone ``least_squares`` call: tight, to reach the optimum."""

_SETTINGS_MODELS: Final[dict[str, str]] = {
    "lm": "LmSettings",
    "trf": "TrfSettings",
}
"""The public settings model of each solver name, which an api export builds."""

SOLVER_MAX_EVALUATIONS: Final[int] = 20_000
"""Function-evaluation budget of the standalone ``least_squares`` call."""

type Import = tuple[str, str | None]
"""``(module, None)`` for ``import module``; ``(module, name)`` for ``from module import name``."""


type EmittedCode = tuple[tuple[Import, ...], tuple[ast.stmt, ...]]
"""What one IR statement emits: the imports it needs, then its statements."""


def _emitted(imports: Sequence[Import], body: Sequence[ast.stmt]) -> EmittedCode:
    return tuple(imports), tuple(body)


def _load(name: str) -> ast.Name:
    return ast.Name(id=name, ctx=ast.Load())


def _store(name: str) -> ast.Name:
    return ast.Name(id=name, ctx=ast.Store())


def _attr(value: ast.expr, *names: str) -> ast.expr:
    """Build ``value.a.b``.

    Args:
        value (ast.expr): The object.
        *names (str): Attribute names, outermost last.

    Returns:
        ast.expr: The attribute access.
    """
    node = value
    for name in names:
        node = ast.Attribute(value=node, attr=name, ctx=ast.Load())
    return node


def _call(func: ast.expr, *args: ast.expr, **keywords: ast.expr) -> ast.Call:
    """Build a call.

    Args:
        func (ast.expr): The callee.
        *args (ast.expr): Positional arguments.
        **keywords (ast.expr): Keyword arguments.

    Returns:
        ast.Call: The call.
    """
    return ast.Call(
        func=func,
        args=list(args),
        keywords=[ast.keyword(arg=key, value=value) for key, value in keywords.items()],
    )


def _const(value: str | float | None) -> ast.Constant:
    return ast.Constant(value=value)


def _assign(name: str, value: ast.expr) -> ast.Assign:
    return ast.Assign(targets=[_store(name)], value=value)


def _expr(value: ast.expr) -> ast.Expr:
    return ast.Expr(value=value)


def _tuple(items: Sequence[ast.expr]) -> ast.Tuple:
    return ast.Tuple(elts=list(items), ctx=ast.Load())


def _not(value: ast.expr) -> ast.UnaryOp:
    return ast.UnaryOp(op=ast.Not(), operand=value)


def _compare(left: ast.expr, op: ast.cmpop, right: ast.expr) -> ast.Compare:
    return ast.Compare(left=left, ops=[op], comparators=[right])


def _concat(*parts: ast.expr) -> ast.expr:
    """Join string expressions with ``+``.

    Args:
        *parts (ast.expr): The parts, at least one.

    Returns:
        ast.expr: The sum.
    """
    node = parts[0]
    for part in parts[1:]:
        node = ast.BinOp(left=node, op=ast.Add(), right=part)
    return node


def _write(stream: str, *parts: ast.expr) -> ast.Expr:
    r"""Build ``sys.<stream>.write(<parts> + "\\n")``.

    Args:
        stream (str): ``stdout`` or ``stderr``.
        *parts (ast.expr): The message parts.

    Returns:
        ast.Expr: The statement.
    """
    return _expr(_call(_attr(_load("sys"), stream, "write"), _concat(*parts, _const("\n"))))


def _fail(code: int, *parts: ast.expr) -> list[ast.stmt]:
    """Write a message to standard error and exit with a code.

    Args:
        code (int): The exit code.
        *parts (ast.expr): The message parts.

    Returns:
        list[ast.stmt]: The two statements.
    """
    return [_write("stderr", *parts), _expr(_call(_attr(_load("sys"), "exit"), _const(code)))]


def _str(value: ast.expr) -> ast.Call:
    return _call(_load("str"), value)


def literal(value: JsonValue) -> ast.expr:
    """Write a JSON value as a Python literal.

    Args:
        value (JsonValue): The value.

    Returns:
        ast.expr: A constant, a list or a dict of them.

    Raises:
        ValueError: If a number is not finite (JSON has none).
    """
    match value:
        case None | bool() | str() | int():
            return ast.Constant(value=value)
        case float():
            if not math.isfinite(value):
                message = "a Longhand literal must be finite"
                raise ValueError(message)
            return _const(value)
        case list():
            return ast.List(elts=[literal(item) for item in value], ctx=ast.Load())
        case dict():
            return ast.Dict(
                keys=[_const(key) for key in value],
                values=[literal(item) for item in value.values()],
            )
        case _:
            assert_never(value)


def _path_filter(own: str) -> ast.stmt:
    """Build ``sys.path[:] = [p for p in sys.path if os.path.realpath(p or os.curdir) != <own>]``.

    Args:
        own (str): Name of the variable that holds the folder to drop.

    Returns:
        ast.stmt: The assignment.
    """
    real = _call(
        _attr(_load("os"), "path", "realpath"),
        ast.BoolOp(op=ast.Or(), values=[_load("p"), _attr(_load("os"), "curdir")]),
    )
    comprehension = ast.ListComp(
        elt=_load("p"),
        generators=[
            ast.comprehension(
                target=_store("p"),
                iter=_attr(_load("sys"), "path"),
                ifs=[_compare(real, ast.NotEq(), _load(own))],
                is_async=0,
            )
        ],
    )
    target = ast.Subscript(value=_attr(_load("sys"), "path"), slice=ast.Slice(), ctx=ast.Store())
    return ast.Assign(targets=[target], value=comprehension)


def _isolate(form: Form) -> EmittedCode:
    """Drop the file's folder, or a notebook's working folder, from ``sys.path``.

    Args:
        form (Form): Script or notebook.

    Returns:
        EmittedCode: ``import os``, ``import sys`` and the filter.
    """
    imports: list[Import] = [("os", None), ("sys", None)]
    if form == "script":
        here = _call(
            _attr(_load("os"), "path", "dirname"),
            _call(_attr(_load("os"), "path", "realpath"), _load("__file__")),
        )
        guard = ast.If(
            test=_not(_attr(_load("sys"), "flags", "isolated")),
            body=[_assign("_HERE", here), _path_filter("_HERE")],
            orelse=[],
        )
        return _emitted(tuple(imports), (guard,))
    cwd = _call(_attr(_load("os"), "path", "realpath"), _attr(_load("os"), "curdir"))
    return _emitted(tuple(imports), (_assign("_CWD", cwd), _path_filter("_CWD")))


def _search_function() -> ast.FunctionDef:
    """Build ``find_own_folder(start)``: the upward search of a notebook for its own file.

    A candidate is ``<folder>/<NOTEBOOK>`` when ``<folder>`` is named ``longhand``, or
    ``<folder>/longhand/<NOTEBOOK>``, for the start folder and every folder above it. It counts
    only if it is a file of at most `NOTEBOOK_CAP` bytes whose JSON has a cell with the
    target id under `NOTEBOOK_MARK` in its metadata; anything unreadable is skipped.

    Returns:
        ast.FunctionDef: The function.
    """
    candidate = _load("candidate")
    candidates = _tuple(
        [
            ast.BinOp(left=_load("folder"), op=ast.Div(), right=_load("NOTEBOOK")),
            ast.BinOp(
                left=ast.BinOp(left=_load("folder"), op=ast.Div(), right=_const(LONGHAND_FOLDER)),
                op=ast.Div(),
                right=_load("NOTEBOOK"),
            ),
        ]
    )
    cells = ast.Subscript(
        value=_call(_attr(_load("json"), "loads"), _call(_attr(candidate, "read_bytes"))),
        slice=_const("cells"),
        ctx=ast.Load(),
    )
    marked = _compare(
        _call(
            _attr(
                ast.Subscript(value=_load("cell"), slice=_const("metadata"), ctx=ast.Load()),
                "get",
            ),
            _const(NOTEBOOK_MARK),
        ),
        ast.Eq(),
        _load("TARGET"),
    )
    any_marked = _call(
        _load("any"),
        ast.GeneratorExp(
            elt=marked,
            generators=[ast.comprehension(target=_store("cell"), iter=cells, ifs=[], is_async=0)],
        ),
    )
    too_big = _compare(
        _attr(_call(_attr(candidate, "stat")), "st_size"), ast.Gt(), _const(NOTEBOOK_CAP)
    )
    errors = _tuple(
        [
            _load(name)
            for name in ("OSError", "ValueError", "KeyError", "TypeError", "AttributeError")
        ]
    )
    attempt = ast.Try(
        body=[
            ast.If(test=too_big, body=[ast.Continue()], orelse=[]),
            ast.If(test=any_marked, body=[ast.Return(value=_attr(candidate, "parent"))], orelse=[]),
        ],
        handlers=[ast.ExceptHandler(type=errors, name=None, body=[ast.Continue()])],
        orelse=[],
        finalbody=[],
    )
    inner = ast.For(
        target=_store("candidate"),
        iter=candidates,
        body=[
            ast.If(
                test=_compare(
                    _attr(candidate, "parent", "name"), ast.NotEq(), _const(LONGHAND_FOLDER)
                ),
                body=[ast.Continue()],
                orelse=[],
            ),
            attempt,
        ],
        orelse=[],
    )
    folders = _tuple(
        [_load("start"), ast.Starred(value=_attr(_load("start"), "parents"), ctx=ast.Load())]
    )
    outer = ast.For(target=_store("folder"), iter=folders, body=[inner], orelse=[])
    return ast.FunctionDef(
        name="find_own_folder",
        args=ast.arguments(
            posonlyargs=[], args=[ast.arg(arg="start")], kwonlyargs=[], kw_defaults=[], defaults=[]
        ),
        body=[outer, ast.Return(value=_const(None))],
        decorator_list=[],
        type_params=[],
    )


def _find_root(statement: FindRoot, form: Form, target: str) -> EmittedCode:
    """Set ``PROJECT_ROOT``: from ``__file__`` in a script, by the upward search in a notebook.

    Args:
        statement (FindRoot): The statement.
        form (Form): Script or notebook.
        target (str): The target id the notebook's metadata carries.

    Returns:
        EmittedCode: The code.
    """
    if form == "script":
        root = _attr(_call(_attr(_call(_load("Path"), _load("__file__")), "resolve")), "parent")
        return _emitted(
            (("pathlib", "Path"),),
            (_assign("PROJECT_ROOT", _attr(root, "parent")),),
        )
    start = _call(_attr(_call(_attr(_load("Path"), "cwd")), "resolve"))
    missing = _fail(
        EXIT_NOT_FOUND,
        _const("cannot find this notebook in a longhand folder from the working folder "),
        _const("or above it; run it from its project"),
    )
    body: list[ast.stmt] = [
        _assign("TARGET", _const(target)),
        _assign("NOTEBOOK", _const(statement.file_name)),
        _search_function(),
        _assign("FOLDER", _call(_load("find_own_folder"), start)),
        ast.If(test=_compare(_load("FOLDER"), ast.Is(), _const(None)), body=missing, orelse=[]),
        _assign("PROJECT_ROOT", _attr(_load("FOLDER"), "parent")),
    ]
    return _emitted((("json", None), ("sys", None), ("pathlib", "Path")), tuple(body))


def _input_path(locator: InsideLocator | OutsideLocator) -> ast.expr:
    """Write where an input file is: below ``PROJECT_ROOT`` inside, absolute outside.

    Args:
        locator (InsideLocator | OutsideLocator): The locator.

    Returns:
        ast.expr: The path expression.
    """
    match locator:
        case InsideLocator():
            parts = [_const(part) for part in PurePosixPath(locator.relative).parts]
            return _call(_attr(_load("PROJECT_ROOT"), "joinpath"), *parts)
        case OutsideLocator():
            return _call(_load("Path"), _const(locator.absolute))
        case _:
            assert_never(locator)


def _check_inputs(statement: CheckInputs) -> EmittedCode:
    """Name the inputs, keep inside ones inside, and check every hash before any read.

    Args:
        statement (CheckInputs): The statement.

    Returns:
        EmittedCode: ``INPUT_<n>`` and ``SHA256_<n>`` and the checks.
    """
    body: list[ast.stmt] = []
    pairs: list[ast.expr] = []
    inside: list[ast.expr] = []
    for number, entry in enumerate(statement.inputs, start=1):
        name = "INPUT_" + str(number)
        body.append(_assign(name, _input_path(entry.locator)))
        body.append(_assign("SHA256_" + str(number), _const(entry.sha256)))
        pairs.append(_tuple([_load(name), _load("SHA256_" + str(number))]))
        if isinstance(entry.locator, InsideLocator):
            inside.append(_load(name))
    path = _load("path")
    if inside:
        leaves = _not(
            _call(
                _attr(_call(_attr(path, "resolve")), "is_relative_to"),
                _call(_attr(_load("PROJECT_ROOT"), "resolve")),
            )
        )
        body.append(
            ast.For(
                target=_store("path"),
                iter=_tuple(inside),
                body=[
                    ast.If(
                        test=leaves,
                        body=_fail(
                            EXIT_ERROR,
                            _const("input file "),
                            _str(path),
                            _const(" resolves outside the project; nothing was read"),
                        ),
                        orelse=[],
                    )
                ],
                orelse=[],
            )
        )
    digest = _concat(
        _const("sha256:"),
        _call(
            _attr(
                _call(_attr(_load("hashlib"), "sha256"), _call(_attr(path, "read_bytes"))),
                "hexdigest",
            )
        ),
    )
    check = ast.For(
        target=_tuple([_store("path"), _store("expected")]),
        iter=_tuple(pairs),
        body=[
            ast.If(
                test=_not(_call(_attr(path, "is_file"))),
                body=_fail(
                    EXIT_INPUT_CHANGED,
                    _const("input file "),
                    _str(path),
                    _const(" is missing; nothing was read or fitted"),
                ),
                orelse=[],
            ),
            ast.If(
                test=_compare(digest, ast.NotEq(), _load("expected")),
                body=_fail(
                    EXIT_INPUT_CHANGED,
                    _const("input file "),
                    _str(path),
                    _const(" has another sha256 than when it was exported; "),
                    _const("nothing was read or fitted"),
                ),
                orelse=[],
            ),
        ],
        orelse=[],
    )
    body.append(check)
    return _emitted((("hashlib", None), ("sys", None), ("pathlib", "Path")), tuple(body))


def _lineage_check(document: str, content_id: str, *message: ast.expr) -> ast.If:
    """Exit with code 4 when a document's content id is not the recorded one.

    Args:
        document (str): Name of the document.
        content_id (str): The recorded content id.
        *message (ast.expr): Message parts.

    Returns:
        ast.If: The check.
    """
    found = _call(_load("content_hash"), _load(document))
    return ast.If(
        test=_compare(found, ast.NotEq(), _const(content_id)),
        body=_fail(EXIT_LINEAGE_DIFFERS, *message),
        orelse=[],
    )


def _named(document: str, stored_id: str | None) -> tuple[tuple[Import, ...], tuple[ast.stmt, ...]]:
    """Name a checked document by the id the later steps read it by (api).

    Args:
        document (str): Name of the document.
        stored_id (str | None): That id; None if it is the document's content id.

    Returns:
        tuple[tuple[Import, ...], tuple[ast.stmt, ...]]: The import and the statement; both
            empty for None, so a file of a project without a migration has neither.
    """
    if stored_id is None:
        return (), ()
    named = _call(_load("known_under"), _load(document), _const(stored_id))
    return (("spectrafit.project.hashing", "known_under"),), (_assign(document, named),)


def _read_columns(statement: ReadColumnsInput) -> EmittedCode:
    """Read an input with `read_columns` and check the raw signal (api).

    Args:
        statement (ReadColumnsInput): The statement.

    Returns:
        EmittedCode: ``raw_<n>``, its check and its stored id, if that is another one.
    """
    source = "INPUT_" + str(statement.input)
    name = "raw_" + str(statement.input)
    options = _call(_attr(_load("ColumnsOptions"), "model_validate"), literal(statement.options))
    read = _call(
        _load("read_columns"),
        _call(_attr(_load(source), "read_bytes")),
        path=_const(statement.source_path),
        options=options,
    )
    signal = ast.Subscript(
        value=_attr(read, "signals"), slice=_const(statement.signal), ctx=ast.Load()
    )
    check = _lineage_check(
        name,
        statement.content_id,
        _const("input file "),
        _str(_load(source)),
        _const(" no longer reads to the raw signal it gave"),
    )
    imports: list[Import] = [
        ("spectrafit.reading", "ColumnsOptions"),
        ("spectrafit.reading", "read_columns"),
        ("spectrafit.project.hashing", "content_hash"),
        ("sys", None),
    ]
    named_imports, named = _named(name, statement.stored_id)
    return _emitted((*imports, *named_imports), (_assign(name, signal), check, *named))


def _run_step(statement: RunStep, ids: dict[str, str]) -> EmittedCode:
    """Run one step and check its output (api).

    Args:
        statement (RunStep): The statement.
        ids (dict[str, str]): The id the steps name every document made so far by, by its name
            in the code; the output is added.

    Returns:
        EmittedCode: ``step_<n>``, ``signal_<n>``, the check and the output's stored id, if
            that is another one.
    """
    fields: dict[str, JsonValue] = dict(statement.parameters)
    reads: dict[str, str] = {}
    for binding in statement.inputs:
        given = [ids[document] for document in binding.documents]
        fields[binding.field] = list(given) if binding.many else given[0]
        reads.update({ids[document]: document for document in binding.documents})
    step = "step_" + str(statement.index)
    output = "signal_" + str(statement.index)
    fetch = _attr(
        ast.Dict(
            keys=[_const(key) for key in reads], values=[_load(doc) for doc in reads.values()]
        ),
        "__getitem__",
    )
    made = _call(
        _load("run_step"), _load(step), _attr(_load(statement.class_name), "output_model"), fetch
    )
    body: list[ast.stmt] = [
        _assign(step, _call(_attr(_load(statement.class_name), "model_validate"), literal(fields))),
        _assign(output, _call(_load("document_of"), made)),
        _lineage_check(
            output,
            statement.content_id,
            _const("preparation step " + str(statement.index)),
            _const(" no longer makes the signal it made"),
        ),
    ]
    named_imports, named = _named(output, statement.stored_id)
    ids[output] = statement.stored_id or statement.content_id
    imports: list[Import] = [
        (statement.module, statement.class_name),
        ("spectrafit.steps", "run_step"),
        ("spectrafit.project.recipe", "document_of"),
        ("spectrafit.project.hashing", "content_hash"),
        ("sys", None),
    ]
    return _emitted((*imports, *named_imports), (*body, *named))


def _fit(statement: FitAndRebuild) -> EmittedCode:
    """Fit the signal and rebuild the stored result as ``result`` (api).

    Args:
        statement (FitAndRebuild): The statement.

    Returns:
        EmittedCode: ``model``, ``settings``, ``fit`` and ``result``.
    """
    signal = _load(statement.signal)
    settings_model = _SETTINGS_MODELS[str(statement.settings["kind"])]
    request = _call(
        _load("FitRequest"),
        model=_load("model"),
        data=_call(_load("fit_data_from_signal"), signal),
        settings=_load("settings"),
    )
    conditions = _tuple(
        [
            _call(_attr(_load("Condition"), "model_validate"), literal(condition))
            for condition in statement.conditions
        ]
    )
    parent = (
        _call(_load("content_hash"), signal)
        if statement.parent is None
        else _const(statement.parent)
    )
    rebuilt = _call(
        _load("modelled_result"),
        _load("fit"),
        parents=_tuple([parent]),
        operation=_call(
            _attr(_load("OperationRef"), "model_validate"), literal(statement.operation)
        ),
        parent_conditions=_tuple([conditions]),
        units=literal(dict(statement.units)),
    )
    body: list[ast.stmt] = [
        _assign(
            "model", _call(_attr(_load("FitModel"), "model_validate"), literal(statement.model))
        ),
        _assign(
            "settings",
            _call(_attr(_load(settings_model), "model_validate"), literal(statement.settings)),
        ),
        _assign("fit", _call(_load("fit_spectrum"), request)),
        _assign("result", rebuilt),
    ]
    imports: list[Import] = [
        ("spectrafit.fitting", "FitRequest"),
        ("spectrafit.fitting", settings_model),
        ("spectrafit.fitting", "fit_data_from_signal"),
        ("spectrafit.fitting", "fit_spectrum"),
        ("spectrafit.fitting", "modelled_result"),
        ("spectrafit.model.components", "FitModel"),
        ("spectrafit.project.conditions", "Condition"),
        ("spectrafit.project.hashing", "content_hash"),
        ("spectrafit.project.tiers", "OperationRef"),
    ]
    return _emitted(tuple(imports), tuple(body))


def _check_digest(statement: CheckDigest) -> EmittedCode:
    """Compare the ResultDigest with the stored one.

    Args:
        statement (CheckDigest): The statement.

    Returns:
        EmittedCode: ``EXPECTED``, ``DIGEST`` and the comparison.
    """
    body: list[ast.stmt] = [
        _assign("EXPECTED", _const(statement.expected)),
        _assign("DIGEST", _call(_load("result_digest"), _load(statement.document))),
        ast.If(
            test=_compare(_load("DIGEST"), ast.NotEq(), _load("EXPECTED")),
            body=_fail(
                EXIT_DIGEST_DIFFERS,
                _const("the recomputed ResultDigest "),
                _load("DIGEST"),
                _const(" differs from the stored "),
                _load("EXPECTED"),
            ),
            orelse=[],
        ),
        _write("stdout", _const("reproduced: the ResultDigest is "), _load("DIGEST")),
    ]
    return _emitted(
        (("spectrafit.project.identities", "result_digest"), ("sys", None)),
        tuple(body),
    )


def _read_table(statement: ReadTableInput) -> EmittedCode:
    r"""Read an input with NumPy and check the hash of its arrays (standalone).

    The table is cut like `read_columns` cuts it: lines end at ``\\r\\n``, ``\\r`` or ``\\n``;
    blank lines and lines starting with the comment text are skipped; the first
    ``header_rows`` other lines are skipped; cells are split on white space or the delimiter.

    Args:
        statement (ReadTableInput): The statement.

    Returns:
        EmittedCode: ``x_<n>``, ``y_<n>`` and the array check.
    """
    number = str(statement.input)
    rows = "rows_" + number
    table = "table_" + number
    x_name = "x_" + number
    y_name = "y_" + number
    text = _call(_attr(_load("INPUT_" + number), "read_text"), encoding=_const("utf-8"))
    lines = _call(_attr(_load("re"), "split"), _const("\r\n|\r|\n"), text)
    stripped = ast.ListComp(
        elt=_call(_attr(_load("line"), "strip")),
        generators=[ast.comprehension(target=_store("line"), iter=lines, ifs=[], is_async=0)],
    )
    kept = ast.ListComp(
        elt=_load("line"),
        generators=[
            ast.comprehension(
                target=_store("line"),
                iter=stripped,
                ifs=[
                    _load("line"),
                    _not(_call(_attr(_load("line"), "startswith"), _const(statement.comment))),
                ],
                is_async=0,
            )
        ],
    )
    data_rows = ast.Subscript(
        value=kept, slice=ast.Slice(lower=_const(statement.header_rows)), ctx=ast.Load()
    )
    split_args: list[ast.expr] = (
        [] if statement.delimiter is None else [_const(statement.delimiter)]
    )
    cells = ast.ListComp(
        elt=_call(_load("float"), _load("cell")),
        generators=[
            ast.comprehension(
                target=_store("cell"),
                iter=_call(_attr(_load("row"), "split"), *split_args),
                ifs=[],
                is_async=0,
            )
        ],
    )
    matrix = ast.ListComp(
        elt=cells,
        generators=[ast.comprehension(target=_store("row"), iter=_load(rows), ifs=[], is_async=0)],
    )

    def column(index: int) -> ast.expr:
        return ast.Subscript(
            value=_load(table),
            slice=_tuple([ast.Slice(), _const(index)]),
            ctx=ast.Load(),
        )

    def little(name: str) -> ast.expr:
        return _call(_attr(_call(_attr(_load(name), "astype"), _const("<f8")), "tobytes"))

    digest = _call(
        _attr(
            _call(
                _attr(_load("hashlib"), "sha256"),
                ast.BinOp(left=little(x_name), op=ast.Add(), right=little(y_name)),
            ),
            "hexdigest",
        )
    )
    body: list[ast.stmt] = [
        _assign(rows, data_rows),
        _assign(
            table, _call(_attr(_load("np"), "array"), matrix, dtype=_attr(_load("np"), "float64"))
        ),
        _assign(x_name, column(statement.axis)),
        _assign(y_name, column(statement.value)),
        ast.If(
            test=_compare(digest, ast.NotEq(), _const(statement.arrays_sha256)),
            body=_fail(
                EXIT_LINEAGE_DIFFERS,
                _const("input file "),
                _str(_load("INPUT_" + number)),
                _const(" no longer reads to the axis and values it gave"),
            ),
            orelse=[],
        ),
    ]
    imports: list[Import] = [("hashlib", None), ("re", None), ("sys", None), ("numpy", "np")]
    return _emitted(tuple(imports), tuple(body))


def expression(expr: Expr, arguments: Sequence[str]) -> ast.expr:
    """Write a reference expression as NumPy code.

    Args:
        expr (Expr): The expression.
        arguments (Sequence[str]): The names of the reference's parameters.

    Returns:
        ast.expr: The code.
    """
    match expr:
        case XExpr():
            return _load("x")
        case ArgExpr():
            return _load(arguments[expr.index])
        case ConstExpr():
            return _const(expr.value)
        case UnaryExpr():
            return _unary(expr, expression(expr.operand, arguments))
        case BinaryExpr():
            return _binary(
                expr, expression(expr.left, arguments), expression(expr.right, arguments)
            )
        case _:
            assert_never(expr)


def _binary(expr: BinaryExpr, left: ast.expr, right: ast.expr) -> ast.expr:
    """Write a binary operation of a reference.

    ``pow_above_zero`` becomes ``np.where(l > 0.0, np.exp(r * np.log(np.where(l > 0.0, l,
    1.0))), 0.0)``, the form `spectrafit.report.longhand.references.pow_above_zero` evaluates;
    ``pow`` becomes ``np.power(l, r)``, so that a power of two scalars runs NumPy's function as an
    array would, not Python's; ``less`` becomes ``np.where(l < r, 1.0, 0.0)``. Every other op is
    a Python operator.

    Args:
        expr (BinaryExpr): The node.
        left (ast.expr): Its left operand's code.
        right (ast.expr): Its right operand's code.

    Returns:
        ast.expr: The code.
    """
    where = _attr(_load("np"), "where")
    if expr.op == "less":
        below = ast.Compare(left=left, ops=[ast.Lt()], comparators=[right])
        return _call(where, below, _const(1.0), _const(0.0))
    if expr.op == "pow":
        return _call(_attr(_load("np"), "power"), left, right)
    if expr.op == "pow_above_zero":
        above = ast.Compare(left=left, ops=[ast.Gt()], comparators=[_const(0.0)])
        logarithm = _call(_attr(_load("np"), "log"), _call(where, above, left, _const(1.0)))
        power = _call(
            _attr(_load("np"), "exp"), ast.BinOp(left=right, op=ast.Mult(), right=logarithm)
        )
        return _call(where, above, power, _const(0.0))
    operators: dict[str, ast.operator] = {
        "add": ast.Add(),
        "sub": ast.Sub(),
        "mul": ast.Mult(),
        "div": ast.Div(),
    }
    return ast.BinOp(left=left, op=operators[expr.op], right=right)


def _unary(expr: UnaryExpr, operand: ast.expr) -> ast.expr:
    """Write a unary function of a reference.

    Args:
        expr (UnaryExpr): The node.
        operand (ast.expr): Its operand's code.

    Returns:
        ast.expr: The code.
    """
    match expr.op:
        case "exp" | "arctan" | "tanh" | "log1p" | "log" | "cos":
            return _call(_attr(_load("np"), expr.op), operand)
        case "erfc":
            elementwise = _call(
                _attr(_load("np"), "frompyfunc"), _attr(_load("math"), "erfc"), _const(1), _const(1)
            )
            return _call(
                _attr(_load("np"), "asarray"),
                _call(elementwise, operand),
                dtype=_attr(_load("np"), "float64"),
            )
        case _:
            assert_never(expr.op)


def reference_function(spec: ReferenceSpec) -> ast.FunctionDef:
    """Write a reference line shape as a NumPy function named after its kind.

    Args:
        spec (ReferenceSpec): The reference.

    Returns:
        ast.FunctionDef: ``def <kind>(x, <parameters>): return <body>``.
    """
    return ast.FunctionDef(
        name=spec.kind,
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg=name) for name in ("x", *spec.parameters)],
            kwonlyargs=[],
            kw_defaults=[],
            defaults=[],
        ),
        body=[ast.Return(value=expression(spec.body, spec.parameters))],
        decorator_list=[],
        type_params=[],
    )


def _value_of(position: int, parameters: Sequence[ParameterValue]) -> ast.expr:
    """Write the value of one parameter from the free vector ``p``.

    Args:
        position (int): The parameter's position in the model order.
        parameters (Sequence[ParameterValue]): Where each parameter takes its value from.

    Returns:
        ast.expr: The code.
    """
    value = parameters[position]
    match value:
        case FreeValue():
            return ast.Subscript(value=_load("p"), slice=_const(value.index), ctx=ast.Load())
        case FixedValue():
            return _const(value.value)
        case TiedValue():
            read = _value_of(value.reads, parameters)
            scaled = ast.BinOp(left=_const(value.factor), op=ast.Mult(), right=read)
            return ast.BinOp(left=scaled, op=ast.Add(), right=_const(value.offset))
        case SummedValue():
            total = _const(value.offset)
            for factor, read in zip(value.factors, value.reads, strict=True):
                term = ast.BinOp(
                    left=_const(factor), op=ast.Mult(), right=_value_of(read, parameters)
                )
                total = ast.BinOp(left=total, op=ast.Add(), right=term)
            return total
        case _:
            assert_never(value)


def _function(name: str, arguments: Sequence[str], body: Sequence[ast.stmt]) -> ast.FunctionDef:
    return ast.FunctionDef(
        name=name,
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg=argument) for argument in arguments],
            kwonlyargs=[],
            kw_defaults=[],
            defaults=[],
        ),
        body=list(body),
        decorator_list=[],
        type_params=[],
    )


def _bound(values: Sequence[float | None], infinity: ast.expr) -> ast.expr:
    items = [infinity if value is None else _const(value) for value in values]
    return _call(_attr(_load("np"), "array"), _tuple(items), dtype=_attr(_load("np"), "float64"))


def _solve(statement: SolveStandalone) -> EmittedCode:
    """Define the references and the model, then fit with ``least_squares`` (standalone).

    Args:
        statement (SolveStandalone): The statement.

    Returns:
        EmittedCode: The functions, ``NAMES``, ``START``, ``LOWER``, ``UPPER`` and ``FOUND``.
    """
    values = _tuple([_value_of(i, statement.parameters) for i in range(len(statement.names))])
    terms: list[ast.expr] = []
    for term in statement.terms:
        args = [
            ast.Subscript(value=_load("v"), slice=_const(i), ctx=ast.Load()) for i in term.values
        ]
        terms.append(_call(_load(term.kind), _load("x"), *args))
    total = terms[0]
    for term_code in terms[1:]:
        total = ast.BinOp(left=total, op=ast.Add(), right=term_code)
    infinity = _attr(_load("np"), "inf")
    negative = ast.UnaryOp(op=ast.USub(), operand=infinity)
    fit = _call(
        _load("least_squares"),
        _load("residual"),
        _load("START"),
        bounds=_tuple([_load("LOWER"), _load("UPPER")]),
        method=_const("trf"),
        xtol=_const(SOLVER_TOLERANCE),
        ftol=_const(SOLVER_TOLERANCE),
        gtol=_const(SOLVER_TOLERANCE),
        max_nfev=_const(SOLVER_MAX_EVALUATIONS),
    )
    body: list[ast.stmt] = [
        *(reference_function(spec) for spec in statement.references),
        _assign("NAMES", _tuple([_const(name) for name in statement.names])),
        _function("values", ["p"], [ast.Return(value=values)]),
        _function(
            "model",
            ["p", "x"],
            [_assign("v", _call(_load("values"), _load("p"))), ast.Return(value=total)],
        ),
        _function(
            "residual",
            ["p"],
            [
                ast.Return(
                    value=ast.BinOp(
                        left=_load("y_1"),
                        op=ast.Sub(),
                        right=_call(_load("model"), _load("p"), _load("x_1")),
                    )
                )
            ],
        ),
        _assign("START", _bound(statement.start, infinity)),
        _assign("LOWER", _bound(statement.lower, negative)),
        _assign("UPPER", _bound(statement.upper, infinity)),
        _assign("FOUND", _attr(fit, "x")),
    ]
    imports: list[Import] = [
        ("math", None),
        ("numpy", "np"),
        ("scipy.optimize", "least_squares"),
    ]
    return _emitted(tuple(imports), tuple(body))


def _check_standalone(statement: CheckStandalone) -> EmittedCode:
    """Check the refit against the stored result: (a) the RSS, (b) every free parameter.

    Args:
        statement (CheckStandalone): The statement.

    Returns:
        EmittedCode: The comparison, one line per parameter on standard output.
    """
    array = _attr(_load("np"), "array")
    rss = _call(
        _load("float"),
        _call(
            _attr(_load("np"), "sum"),
            ast.BinOp(
                left=_call(_load("residual"), _load("STORED")), op=ast.Pow(), right=_const(2)
            ),
        ),
    )
    rss_off = _compare(
        _call(
            _load("abs"),
            ast.BinOp(left=_load("RSS_AT_STORED"), op=ast.Sub(), right=_load("STORED_RSS")),
        ),
        ast.Gt(),
        ast.BinOp(left=_const(statement.rss_rtol), op=ast.Mult(), right=_load("STORED_RSS")),
    )
    distance = _call(
        _attr(_load("np"), "abs"),
        ast.BinOp(left=_load("FOUND"), op=ast.Sub(), right=_load("STORED")),
    )
    allowed = ast.BinOp(left=_const(statement.sigma_fraction), op=ast.Mult(), right=_load("SIGMA"))
    report = ast.For(
        target=_tuple([_store("name"), _store("found"), _store("stored")]),
        iter=_call(
            _load("zip"),
            _load("FREE_NAMES"),
            _call(_attr(_load("FOUND"), "tolist")),
            _call(_attr(_load("STORED"), "tolist")),
        ),
        body=[
            _write(
                "stdout",
                _load("name"),
                _const(": standalone "),
                _call(_load("repr"), _load("found")),
                _const(", stored "),
                _call(_load("repr"), _load("stored")),
            )
        ],
        orelse=[],
    )
    body: list[ast.stmt] = [
        _assign("FREE_NAMES", _tuple([_const(name) for name in statement.names])),
        _assign("STORED", _call(array, _tuple([_const(v) for v in statement.stored]))),
        _assign("SIGMA", _call(array, _tuple([_const(v) for v in statement.sigma]))),
        _assign("STORED_RSS", _const(statement.rss)),
        _assign("RSS_AT_STORED", rss),
        ast.If(
            test=rss_off,
            body=_fail(
                EXIT_DIGEST_DIFFERS,
                _const("the residual sum of squares at the stored values is "),
                _call(_load("repr"), _load("RSS_AT_STORED")),
                _const(", not the stored "),
                _call(_load("repr"), _load("STORED_RSS")),
            ),
            orelse=[],
        ),
        report,
        ast.If(
            test=_call(
                _attr(_load("np"), "any"),
                _compare(distance, ast.Gt(), allowed),
            ),
            body=_fail(
                EXIT_DIGEST_DIFFERS,
                _const("a refitted parameter lies farther than "),
                _const(repr(statement.sigma_fraction)),
                _const(" standard uncertainties from its stored value"),
            ),
            orelse=[],
        ),
        _write("stdout", _const("reproduced: the standalone fit agrees with the stored result")),
    ]
    return _emitted((("numpy", "np"), ("sys", None)), tuple(body))


def emit_statement(  # noqa: C901, PLR0911  # one branch per statement kind
    statement: Statement, *, form: Form, target: str, ids: dict[str, str]
) -> EmittedCode:
    """Emit one statement: the one rule per statement kind.

    Args:
        statement (Statement): The statement.
        form (Form): Script or notebook.
        target (str): The exported target's content id.
        ids (dict[str, str]): The ids the steps name the documents made so far by, by name.

    Returns:
        EmittedCode: Its imports and statements.
    """
    match statement:
        case IsolateImports():
            return _isolate(form)
        case FindRoot():
            return _find_root(statement, form, target)
        case CheckInputs():
            return _check_inputs(statement)
        case ReadColumnsInput():
            ids["raw_" + str(statement.input)] = statement.stored_id or statement.content_id
            return _read_columns(statement)
        case RunStep():
            return _run_step(statement, ids)
        case CheckDigest():
            return _check_digest(statement)
        case FitAndRebuild():
            return _fit(statement)
        case ReadTableInput():
            return _read_table(statement)
        case SolveStandalone():
            return _solve(statement)
        case CheckStandalone():
            return _check_standalone(statement)
        case _:
            assert_never(statement)


def _imports(imports: Sequence[Import]) -> list[ast.stmt]:
    """Write the imports of a cell: plain imports first, then one ``from`` per module.

    Args:
        imports (Sequence[Import]): What the cell needs.

    Returns:
        list[ast.stmt]: The import statements, sorted.
    """
    plain = sorted({module for module, name in imports if name is None})
    named: dict[str, set[str]] = {}
    for module, name in imports:
        if name is not None:
            named.setdefault(module, set()).add(name)
    statements: list[ast.stmt] = [ast.Import(names=[ast.alias(name=m)]) for m in plain]
    for module in sorted(named):
        if module == "numpy":
            statements.append(ast.Import(names=[ast.alias(name="numpy", asname="np")]))
            continue
        aliases = [ast.alias(name=name) for name in sorted(named[module])]
        statements.append(ast.ImportFrom(module=module, names=aliases, level=0))
    return statements


def emit_cell(cell: CodeCell, *, form: Form, target: str, ids: dict[str, str]) -> ast.Module:
    """Emit one code cell as a module: its imports, then its statements in order.

    Args:
        cell (CodeCell): The cell.
        form (Form): Script or notebook.
        target (str): The exported target's content id.
        ids (dict[str, str]): The ids the steps name the documents made so far by, by name; updated.

    Returns:
        ast.Module: The module, locations filled.
    """
    emitted = [
        emit_statement(statement, form=form, target=target, ids=ids)
        for statement in cell.statements
    ]
    imports = [item for code in emitted for item in code[0]]
    body = [statement for code in emitted for statement in code[1]]
    module = ast.Module(body=[*_imports(imports), *body], type_ignores=[])
    return ast.fix_missing_locations(module)


def render(module: ast.Module) -> str:
    """Render a module with `ast.unparse`.

    Args:
        module (ast.Module): The module.

    Returns:
        str: Its source, ending in one newline.
    """
    return ast.unparse(module) + "\n"
