"""Pin the skip table of `poe doctest` (tools/doctest_extras.py).

A module whose optional extra is missing is skipped alone and with its reason; the other modules
still run, and an import error of a module without a row stays a collection error. The table
itself names existing modules that import their extra at module level.
"""

import ast
from pathlib import Path

import pytest

from tools import doctest_extras
from tools.doctest_extras import EXTRA_MODULES, ExtraNeed, installed, skip_reason

pytest_plugins = ("pytester",)


ROOT = Path(__file__).resolve().parents[1]

GUARDED = "src/demo/guarded.py"

NEED = ExtraNeed(module="absent_extra_module", extra="demo", reason="the demo reader needs it")

EXAMPLE = '"""Module.\n\n>>> 1 + 1\n2\n"""\n'


def _plant(pytester: pytest.Pytester, path: str, text: str) -> None:
    target = pytester.path / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def _run(pytester: pytest.Pytester, capsys: pytest.CaptureFixture[str]) -> pytest.RunResult:
    """Run the inner session with the plugin module object, the one the tests monkeypatch.

    Passing the object instead of ``-p tools.doctest_extras`` keeps pytest from marking the
    already imported module for assertion rewriting, a warning that is an error under mutmut.

    The empty ``pytest.ini`` makes the inner directory the root whatever its parents hold:
    under mutmut the temporary directory lies below ``mutants/``, whose ``pyproject.toml`` would
    otherwise become the root and change the paths the skip table is keyed by.

    pytester repeats the inner output on the streams of the outer test; ``capsys`` takes that
    copy, and the result keeps the text.

    Args:
        pytester (pytest.Pytester): The inner test directory.
        capsys (pytest.CaptureFixture[str]): Takes the repeated output.

    Returns:
        pytest.RunResult: The outcome of the inner session.
    """
    pytester.makeini("[pytest]\n")
    result = pytester.runpytest_inprocess(
        "--doctest-modules",
        "--import-mode=importlib",
        "-p",
        "no:cacheprovider",
        "-W",
        "error",
        "-rs",
        "src",
        plugins=[doctest_extras],
    )
    repeated = capsys.readouterr()
    assert (repeated.out.strip(), repeated.err) == (str(result.stdout), "")
    return result


def test_installed_finds_a_present_module_and_not_an_absent_one() -> None:
    assert installed("json")
    assert not installed("absent_extra_module")


def test_skip_reason_names_the_extra_only_while_it_is_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(doctest_extras, "EXTRA_MODULES", {GUARDED: NEED})
    reason = skip_reason(tmp_path / GUARDED, tmp_path)
    assert reason == (
        f"{GUARDED} needs the 'demo' extra (absent_extra_module is not installed): "
        "the demo reader needs it"
    )
    assert skip_reason(tmp_path / "src/demo/other.py", tmp_path) is None
    assert skip_reason(Path("/elsewhere") / GUARDED, tmp_path) is None
    monkeypatch.setattr(doctest_extras, "installed", lambda _module: True)
    assert skip_reason(tmp_path / GUARDED, tmp_path) is None


def test_a_module_whose_extra_is_missing_is_skipped_alone_with_its_reason(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(doctest_extras, "EXTRA_MODULES", {GUARDED: NEED})
    _plant(pytester, GUARDED, EXAMPLE + "import absent_extra_module\n")
    _plant(pytester, "src/demo/plain.py", EXAMPLE)
    result = _run(pytester, capsys)
    assert result.ret == pytest.ExitCode.OK
    result.assert_outcomes(passed=1, skipped=1)
    result.stdout.fnmatch_lines(
        [f"SKIPPED [[]1[]] *: {GUARDED} needs the 'demo' extra (absent_extra_module is not *"]
    )


def test_an_import_error_without_a_row_stays_a_collection_error(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(doctest_extras, "EXTRA_MODULES", {GUARDED: NEED})
    _plant(pytester, "src/demo/broken.py", EXAMPLE + "import absent_extra_module\n")
    result = _run(pytester, capsys)
    assert result.ret == pytest.ExitCode.INTERRUPTED
    result.assert_outcomes(errors=1)


def test_an_installed_extra_runs_the_examples_of_its_module(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        doctest_extras, "EXTRA_MODULES", {GUARDED: NEED.model_copy(update={"module": "json"})}
    )
    _plant(pytester, GUARDED, EXAMPLE + "import json\n")
    result = _run(pytester, capsys)
    assert result.ret == pytest.ExitCode.OK
    result.assert_outcomes(passed=1)


def _top_level_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


@pytest.mark.structural
@pytest.mark.parametrize("path", sorted(EXTRA_MODULES))
def test_every_row_names_a_module_that_imports_its_extra_at_the_top(path: str) -> None:
    source = ROOT / path
    assert source.is_file(), path
    assert EXTRA_MODULES[path].module in _top_level_imports(source)
