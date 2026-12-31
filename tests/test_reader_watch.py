"""Every listed fuzz test reads its reader under the watch on writes.

`tests.fuzz_inputs.isolated` compares the working and temporary folders before and after one
example. `unwatched` follows each fuzz test of `FUZZED`, and each fixed-input test of its file,
through helpers, tables of helpers and imports from other test modules: it must reach a watched
call, and no call by the reader's name may lie outside one.

A folder that a test makes and removes itself is gone before that second look, so
`unwatched_folders` asks that a helper with such a folder compares it around the read.

Limits: the walk reads names, not values. A reader reached under another name beside a watched
call is not found, and the walk does not tell the branches of a test apart beyond that.
`unwatched_folders` knows only ``tempfile.TemporaryDirectory`` in the body of the function itself: a
folder of pytest, one from ``mkdtemp`` and a comparison of the wrong folder are not found.
"""

import ast
import functools
from collections.abc import Iterator, Mapping
from pathlib import Path

import pytest
from tests.test_reader_inventory import FUZZED, TESTS

pytestmark = [
    pytest.mark.structural,
]


def _definitions(path: Path) -> Mapping[str, ast.AST]:
    """Map each name a test module defines or imports from the tests to its node.

    Args:
        path (Path): The test module.

    Returns:
        Mapping[str, ast.AST]: A function, the value of an assignment, or the ``from tests...``
            import that brings the name.
    """
    return _parsed(path.read_text(encoding="utf-8"))


@functools.cache
def _parsed(source: str) -> Mapping[str, ast.AST]:
    """Do the work of `_definitions` once for each text of a module.

    Args:
        source (str): The text of the module.

    Returns:
        Mapping[str, ast.AST]: As `_definitions` says.
    """
    found: dict[str, ast.AST] = {}
    for node in ast.parse(source).body:
        match node:
            case ast.FunctionDef(name=name):
                found[name] = node
            case ast.Assign(targets=[ast.Name(id=name)], value=value):
                found[name] = value
            case ast.AnnAssign(target=ast.Name(id=name), value=ast.expr() as value):
                found[name] = value
            case ast.ImportFrom(module=str(module)) if module.startswith("tests."):
                found.update({alias.asname or alias.name: node for alias in node.names})
    return found


def _is_watch(node: ast.AST) -> bool:
    """Tell whether a node is watched as a whole.

    Args:
        node (ast.AST): A node of a test module.

    Returns:
        bool: True for an ``@isolated`` function, an ``isolated(...)`` call and a dict
            comprehension that wraps each of its values in one.
    """
    if isinstance(node, ast.FunctionDef):
        return any(ast.unparse(decorator) == "isolated" for decorator in node.decorator_list)
    if isinstance(node, ast.DictComp):
        return _is_watch(node.value)
    return isinstance(node, ast.Call) and ast.unparse(node.func) == "isolated"


def _parts(node: ast.AST) -> Iterator[ast.AST]:
    """Yield a node and the nodes below it, without what lies inside a watched one.

    Args:
        node (ast.AST): A function body statement or an assigned value.

    Yields:
        ast.AST: Each node; a watched one is yielded and not entered.
    """
    yield node
    if not _is_watch(node):
        for child in ast.iter_child_nodes(node):
            yield from _parts(child)


def _used(node: ast.AST, *, table: bool) -> str | None:
    """Give the module name through which a node can run a helper.

    A function body runs what it calls, also out of a table; a value made at import, such as a
    seed, is no part of an example. In a table every name is a helper.

    Args:
        node (ast.AST): The node.
        table (bool): Whether the node is part of an assigned value.

    Returns:
        str | None: The name; None when the node runs nothing.
    """
    if table:
        return node.id if isinstance(node, ast.Name) else None
    if not isinstance(node, ast.Call):
        return None
    called = node.func.value if isinstance(node.func, ast.Subscript) else node.func
    return called.id if isinstance(called, ast.Name) else None


def _resolve(tests: Path, path: Path, name: str) -> tuple[Path, ast.AST] | None:
    """Find the definition of a name of a test module, in that module or in the one it is from.

    Args:
        tests (Path): The test folder.
        path (Path): The module that uses the name.
        name (str): The name.

    Returns:
        tuple[Path, ast.AST] | None: The defining module and the node; None for a name that no
            test module defines.
    """
    target = _definitions(path).get(name)
    if isinstance(target, ast.ImportFrom):
        path = tests / f"{str(target.module).removeprefix('tests.')}.py"
        original = next(a.name for a in target.names if (a.asname or a.name) == name)
        target = _definitions(path).get(original)
    return None if target is None else (path, target)


def unwatched(tests: Path, name: str, function: str, entry: str) -> str | None:
    """Say why a fuzz test does not watch its reader.

    Args:
        tests (Path): The test folder.
        name (str): The test file.
        function (str): The test.
        entry (str): The name under which the tests call the reader.

    Returns:
        str | None: The problem; None when the test reaches a watched call and no call by the
            reader's name lies outside one.
    """
    test = _definitions(tests / name)[function]
    assert isinstance(test, ast.FunctionDef)
    if _is_watch(test):
        return None
    todo: list[tuple[Path, ast.AST, bool]] = [(tests / name, part, False) for part in test.body]
    seen: set[tuple[Path, ast.AST]] = set()
    watched = False
    while todo:
        path, node, table = todo.pop()
        for part in _parts(node):
            if _is_watch(part):
                watched = True
                continue
            if isinstance(part, ast.Call):
                called = ast.unparse(part.func)
                if called == entry or called.endswith(f".{entry}"):
                    return f"{path.name} calls {called} unwatched"
            used = _used(part, table=table)
            found = None if used is None else _resolve(tests, path, used)
            if found is None or found in seen:
                continue
            seen.add(found)
            source, target = found
            if _is_watch(target):
                watched = True
            elif isinstance(target, ast.FunctionDef):
                todo.extend((source, statement, False) for statement in target.body)
            else:
                todo.append((source, target, True))
    return None if watched else "reaches no watched call"


def _fixed_input_tests(path: Path) -> list[str]:
    """Name the tests of a file that `poe fuzz` runs on inputs that Hypothesis does not make.

    Args:
        path (Path): The test file.

    Returns:
        list[str]: Its ``fuzz``-marked tests without ``@given``: replays of kept seeds, oversized
            inputs and the checks that a seed is valid.
    """
    module = _definitions(path)
    every = "mark.fuzz" in ast.unparse(module.get("pytestmark", ast.Constant(None)))
    found: list[str] = []
    for name, node in module.items():
        if not (name.startswith("test_") and isinstance(node, ast.FunctionDef)):
            continue
        decorators = [ast.unparse(decorator) for decorator in node.decorator_list]
        marked = every or bool({"fuzz", "pytest.mark.fuzz"} & set(decorators))
        if marked and not any(text.startswith("given(") for text in decorators):
            found.append(name)
    return found


def test_every_listed_fuzz_test_watches_its_reader() -> None:
    """The fuzz tests of `FUZZED` and the fixed-input tests of their files, per reader."""
    listed = {(node_id, row.entry) for row in FUZZED.values() for node_id in row.tests}
    fixed = {
        (f"{name}::{function}", entry)
        for name, entry in {(node_id.partition("::")[0], entry) for node_id, entry in listed}
        for function in _fixed_input_tests(TESTS / name)
    }
    assert any(node_id.endswith("::test_seed_replays_in_poe_fuzz") for node_id, _ in fixed)
    problems = [
        f"{node_id} ({entry}): {problem}"
        for node_id, entry in sorted(listed | fixed)
        if (problem := unwatched(TESTS, *node_id.split("::"), entry)) is not None
    ]
    assert problems == []


def unwatched_folders(source: str) -> list[str]:
    """Name the functions that read in a folder of their own without comparing it.

    Args:
        source (str): The text of a test module.

    Returns:
        list[str]: Functions that make a ``TemporaryDirectory`` and read there, in that they are
            helpers with an argument or call ``isolated``, and that neither use ``unchanged`` nor
            assert that a picture of the folder equals ``before``.
    """
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.FunctionDef):
            continue
        calls = {ast.unparse(part.func) for part in ast.walk(node) if isinstance(part, ast.Call)}
        helper = not node.name.startswith("test_") and bool(node.args.args)
        if "tempfile.TemporaryDirectory" not in calls or not (helper or "isolated" in calls):
            continue
        compared = any(
            isinstance(part, ast.Assert)
            and ast.unparse(part.test).endswith((" == before", " == inputs"))
            for part in ast.walk(node)
        )
        if "unchanged" not in calls and not compared:
            found.append(node.name)
    return found


def test_a_folder_of_its_own_is_compared_around_the_read() -> None:
    files = sorted({node_id.partition("::")[0] for row in FUZZED.values() for node_id in row.tests})
    problems = [
        f"{name}::{function}"
        for name in files
        for function in unwatched_folders((TESTS / name).read_text(encoding="utf-8"))
    ]
    assert problems == []


_OWN = "def check(d):\n    with tempfile.TemporaryDirectory() as f:\n"


@pytest.mark.parametrize(
    ("body", "found"),
    [
        (f"{_OWN}        read_x(f)\n", ["check"]),
        (f"{_OWN}        with unchanged(f):\n            read_x(f)\n", []),
        (f"{_OWN}        read_x(f)\n        assert tree(f) == before\n", []),
        (f"{_OWN}        read_x(f)\n        assert found == ()\n", ["check"]),
        (f"{_OWN.replace('check(d)', 'test_f()')}        isolated(read_x)(f)\n", ["test_f"]),
        (f"{_OWN.replace('check(d)', 'seed()')}        write(f)\n", []),
    ],
    ids=["bare", "unchanged", "picture", "other-assert", "test", "seed"],
)
def test_an_own_folder_that_is_not_compared_is_reported(body: str, found: list[str]) -> None:
    assert unwatched_folders(body) == found


_HELPER = "def run(d):\n    read_x(d)\n"


@pytest.mark.parametrize(
    ("body", "problem"),
    [
        ("def test_f(d):\n    isolated(read_x)(d)\n", None),
        (f"@isolated\n{_HELPER}def test_f(d):\n    run(d)\n", None),
        (f"@isolated\n{_HELPER}TABLE = {{1: run}}\ndef test_f(d):\n    TABLE[1](d)\n", None),
        ("run = isolated(read_x)\ndef test_f(d):\n    run(d)\n", None),
        (
            (
                f"{_HELPER}T = {{1: run}}\nC = {{k: isolated(f) for k, f in T.items()}}\n"
                "def test_f(d):\n    C[1](d)\n"
            ),
            None,
        ),
        (
            f"@isolated\n{_HELPER}SEED = read_x(1)\ndef test_f(d):\n    run(SEED)\n",
            None,
        ),
        (
            f"{_HELPER}T = {{1: run}}\ndef test_f(d):\n    T[1](d)\n",
            "test_x.py calls read_x unwatched",
        ),
        ("@isolated\ndef test_f(d):\n    read_x(d)\n", None),
        (
            "# isolated\nfrom y import isolated\ndef test_f(d):\n    read_x(d)\n",
            "test_x.py calls read_x unwatched",
        ),
        (f"{_HELPER}def test_f(d):\n    run(d)\n", "test_x.py calls read_x unwatched"),
        (
            (
                "@isolated\ndef ok(d):\n    pass\n"
                "def test_f(d):\n    if d:\n        ok(d)\n    else:\n        read_x(d)\n"
            ),
            "test_x.py calls read_x unwatched",
        ),
        ("def test_f(d):\n    m.read_x(d)\n", "test_x.py calls m.read_x unwatched"),
        ("def test_f(d):\n    other(d)\n", "reaches no watched call"),
    ],
    ids=[
        "inline",
        "helper",
        "table",
        "assigned",
        "wrapped-table",
        "seed-at-import",
        "bare-table",
        "test-itself",
        "word-only",
        "bare-helper",
        "bare-branch",
        "method",
        "no-watch",
    ],
)
def test_a_reader_called_outside_the_watch_is_reported(
    tmp_path: Path, body: str, problem: str | None
) -> None:
    (tmp_path / "test_x.py").write_text(body, encoding="utf-8")
    assert unwatched(tmp_path, "test_x.py", "test_f", "read_x") == problem


def test_a_helper_of_another_test_module_is_followed(tmp_path: Path) -> None:
    (tmp_path / "other.py").write_text(f"@isolated\n{_HELPER}", encoding="utf-8")
    (tmp_path / "bare.py").write_text(_HELPER, encoding="utf-8")
    for module, problem in (("other", None), ("bare", "bare.py calls read_x unwatched")):
        body = f"from tests.{module} import run as go\ndef test_f(d):\n    go(d)\n"
        (tmp_path / "test_x.py").write_text(body, encoding="utf-8")
        assert unwatched(tmp_path, "test_x.py", "test_f", "read_x") == problem
