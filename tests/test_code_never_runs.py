"""No SpectraFit path runs, imports or compiles a proposal or a promoted file.

`tests/conftest.py` installs an audit hook for the whole suite that records each `import`,
`compile` and `exec` of a file below ``procedures/`` or ``.spectrafit/proposals/``, and fails
the run if any test caused one. This file shows that the hook sees a planted load and that
propose, promote, a replay, a Longhand export and a report build cause none; the second test
runs all five on one project that holds a proposal and a promoted file.

The guard itself is shown to end a run red: a pytest of its own runs small planted suites with a
copy of the real conftest in one process, under two pytest-xdist workers and as the serial pass
(`MODES`). The planted files hold ``x = 1`` and lie in the temporary folder of the test.

The replay is run in this process (the commit's fresh-process replay is swapped for
`replay_recipe`, as `tests/test_audit.py` does), because an audit hook sees only its own
process.
"""

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Final
from xml.etree import ElementTree as ET

import pytest
import tests.conftest
from tests.longhand_project import export, make_project
from tests.report_fit import UNITS, gaussian_request

from spectrafit.project import commit as commit_module
from spectrafit.project.approval import HumanApproval
from spectrafit.project.commit import commit_result
from spectrafit.project.hashing import content_hash
from spectrafit.project.operations import commit_step
from spectrafit.project.paths import ProjectRoot
from spectrafit.project.promote import _write_promoted, promote_preview
from spectrafit.project.proposals import ProposeCode
from spectrafit.project.recipe import Recipe
from spectrafit.project.replay import ReplayReport, replay_recipe
from spectrafit.project.session import ProjectSession, init_project, open_project
from spectrafit.project.store import ObjectStore
from spectrafit.report.build_step import ParameterUnit, ReportBuild
from spectrafit.report.longhand.export import write_longhand
from spectrafit.report.longhand.ir import Flavour, Form
from spectrafit.steps.paths import PathPolicy

FLAVOURS: tuple[Flavour, ...] = ("api", "standalone")
FORMS: tuple[Form, ...] = ("script", "notebook")
CODE = "raise SystemExit('a proposal ran')\n"


def _units() -> tuple[ParameterUnit, ...]:
    return tuple(ParameterUnit(name=name, unit=unit) for name, unit in UNITS.items())


def _records() -> list[list[str]]:
    # pytest may load the conftest under two names, each with its own hook and record
    conftest = Path(tests.conftest.__file__).resolve()
    found = {
        id(loads): loads
        for module in list(sys.modules.values())
        if getattr(module, "__file__", None) and Path(str(module.__file__)).resolve() == conftest
        for loads in [getattr(module, "CODE_LOADS", None)]
        if isinstance(loads, list)
    }
    return list(found.values())


@pytest.mark.structural
def test_the_audit_hook_sees_a_planted_compile(tmp_path: Path) -> None:
    folder = tmp_path / "procedures"
    folder.mkdir()
    planted = folder / "planted.py"
    planted.write_text("x = 1\n")
    records = _records()
    seen = [len(loads) for loads in records]
    compile(planted.read_text(), str(planted), "exec")
    for loads, start in zip(records, seen, strict=True):
        assert loads[start:] == [f"compile {planted}"]
        del loads[start:]


def test_propose_promote_and_a_report_build_load_no_code(mcp_project: ProjectSession) -> None:
    seen = len(tests.conftest.CODE_LOADS)
    step = ProposeCode(code=CODE, missing_kind="probe_reader")
    approval = HumanApproval(preview_digest=None)
    commit_step(step, approval=approval, project=mcp_project, gate=None, door="library")
    proposal_id = hashlib.sha256(CODE.encode()).hexdigest()
    _write_promoted(mcp_project, promote_preview(mcp_project, proposal_id, "ran"), door="cli")
    ReportBuild(request=gaussian_request(), title="t", units=_units()).run()
    assert tests.conftest.CODE_LOADS[seen:] == []


def test_replay_and_longhand_export_load_no_code_beside_a_proposal_and_a_promoted_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replays: list[ReplayReport] = []

    def in_process(recipe: Recipe, store: ObjectStore) -> ReplayReport:
        done = replay_recipe(recipe, store)
        replays.append(done)
        return done

    monkeypatch.setattr(commit_module, "replay_fresh", in_process)
    seen = len(tests.conftest.CODE_LOADS)
    project = make_project(tmp_path)
    assert len(replays) == 1
    init_project(project.root)
    session = open_project(project.root, policy=PathPolicy.STRICT)
    step = ProposeCode(code=CODE, missing_kind="probe_reader")
    commit_step(
        step,
        approval=HumanApproval(preview_digest=None),
        project=session,
        gate=None,
        door="library",
    )
    proposal_id = hashlib.sha256(CODE.encode()).hexdigest()
    _write_promoted(session, promote_preview(session, proposal_id, "ran"), door="cli")
    assert (project.root / "procedures" / "ran.py").read_text() == CODE
    assert (project.root / ".spectrafit" / "proposals").is_dir()

    assert commit_result(project.prepared, project.workspace, project.ledger).stored
    assert len(replays) == 2
    target = content_hash(project.fit_raw.stored)
    for flavour in FLAVOURS:
        for form in FORMS:
            made = export(project, target, flavour=flavour, form=form, fit=project.fit_raw.result)
            assert made.text
    prepared = export(project, content_hash(project.prepared))
    written = write_longhand(prepared, project=ProjectRoot(root=project.root))
    assert (project.root / written.relative).is_file()
    ReportBuild(request=gaussian_request(), title="t", units=_units()).run()
    assert tests.conftest.CODE_LOADS[seen:] == []


TESTS: Final = Path(__file__).resolve().parent
MODES: Final = {
    "one process": ("-p", "no:xdist"),
    "two workers": ("-n", "2"),
    "serial pass": ("-m", "serial"),
}
"""The ways a run is started; the first has no pytest-xdist at all, the last has it unused."""

_LOADER: Final = """\
import contextlib
import os
import runpy
from pathlib import Path

import pytest

pytestmark = pytest.mark.serial


def load(name):
    runpy.run_path(str(Path(__file__).parent / "procedures" / f"{name}.py"))


"""

_CLEAN: Final = (
    _LOADER
    + """\
def test_passes():
    pass


def test_skips():
    pytest.skip("on purpose")


@pytest.mark.xfail(reason="on purpose")
def test_fails_as_expected():
    raise AssertionError


@pytest.mark.xfail(reason="on purpose")
def test_passes_unexpectedly():
    pass
"""
)

_IN_A_TEST: Final = (
    _LOADER
    + """\
@pytest.fixture
def before():
    load("setup")


@pytest.fixture
def after():
    yield
    load("teardown")


@pytest.fixture(scope="module")
def after_module():
    yield
    load("module_teardown")


@pytest.fixture(scope="session")
def after_session():
    yield
    load("session_teardown")


def test_body():
    load("body")


def test_setup(before):
    pass


def test_teardown(after):
    pass


def test_shared(after_module, after_session):
    pass


def test_swallowed():
    with contextlib.suppress(BaseException):
        load("swallowed")


def test_skipped():
    load("skipped")
    pytest.skip("hides nothing")


@pytest.mark.xfail(reason="hides nothing")
def test_xfailed():
    load("xfailed")
    raise AssertionError


@pytest.mark.xfail(reason="hides nothing")
def test_xpassed():
    load("xpassed")


def test_clean():
    pass
"""
)
"""One planted load per position, each of its own file; `test_clean` must stay green."""

_IN_A_RED_TEST: Final = (
    _LOADER
    + """\
def test_failed():
    load("failed")
    raise AssertionError("its own error")
"""
)

_NOT_UTF8: Final = (
    _LOADER
    + """\
def test_body():
    name = b"procedures/not_utf8_\\xff"
    (Path(__file__).parent / f"{os.fsdecode(name)}.py").write_text("x = 1")
    load("not_utf8_\\udcff")
"""
)
"""The planted module holds the escapes, so its own source is plain ASCII."""

_LONE_SURROGATE: Final = (
    _LOADER
    + """\
def test_failed():
    load("failed")
    raise AssertionError("its own error \\udcff")


def test_clean():
    pass
"""
)

_AT_IMPORT: Final = f'{_LOADER}load("at_import")\n\n\ndef test_clean():\n    pass\n'

_DYING_WORKER: Final = """\
import os

import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_sessionfinish():
    if "PYTEST_XDIST_WORKER" in os.environ:
        os._exit(0)
"""


def _internal_error(*, load: bool, passing: int) -> str:
    """Write a suite whose first test ends its pytest-xdist worker with an internal error.

    The worker cannot send the report of that test, since a property of it is a bare object.

    Args:
        load (bool): Whether that test also loads a planted file.
        passing (int): The number of further tests, which pass.

    Returns:
        str: The source of the test module.
    """
    first = 'load("body")' if load else "pass"
    rest = "".join(f"\n\ndef test_{index}():\n    pass\n" for index in range(passing))
    return (
        f"{_LOADER}def test_unsendable(record_property):\n"
        f'    {first}\n    record_property("p", object())\n{rest}'
    )


def _guarded_run(folder: Path, suite: str, *options: str) -> "subprocess.CompletedProcess[str]":
    """Run a planted suite under a copy of the real conftest in a pytest of its own.

    Args:
        folder (Path): An empty folder; the report is written to its ``junit.xml``.
        suite (str): The source of the only test module.
        *options (str): Further pytest arguments.

    Returns:
        subprocess.CompletedProcess[str]: The finished run with its output.
    """
    for name in ("conftest.py", "terminal-ratchet.toml"):
        shutil.copy(TESTS / name, folder)
    planted = folder / "procedures"
    planted.mkdir()
    for name in ("at_import", "failed", *IN_A_TEST):
        (planted / f"{name}.py").write_text("x = 1\n", encoding="utf-8")
    (folder / "pytest.ini").write_text(
        "[pytest]\nfilterwarnings = error\nmarkers =\n    serial\n    terminal_output\n",
        encoding="utf-8",
    )
    (folder / "test_planted.py").write_text(suite, encoding="utf-8")
    env = {name: value for name, value in os.environ.items() if not name.startswith("PYTEST_")}
    env["PYTHONPATH"] = os.pathsep.join([str(TESTS.parent / "src"), str(folder)])
    command = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--junitxml=junit.xml"]
    return subprocess.run(  # noqa: S603  fixed argv, no shell
        [*command, f"--basetemp={folder / 'base'}", *options, "test_planted.py"],
        cwd=folder,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _red_phases(folder: Path) -> dict[tuple[str, str], str]:
    """Read the red phases of a finished `_guarded_run`.

    Args:
        folder (Path): The folder of the run.

    Returns:
        dict[tuple[str, str], str]: The text of each red phase by the test's name and
            ``failure`` (the call) or ``error`` (setup and teardown).
    """
    tree = ET.parse(folder / "junit.xml")  # noqa: S314  written by our own child run
    return {
        (str(case.get("name")), entry.tag): entry.text or ""
        for case in tree.iter("testcase")
        for entry in case
        if entry.tag in {"failure", "error"}
    }


IN_A_TEST: Final = {
    "setup": ("test_setup", "error"),
    "teardown": ("test_teardown", "error"),
    "module_teardown": (None, "error"),
    "session_teardown": (None, "error"),
    "body": ("test_body", "failure"),
    "swallowed": ("test_swallowed", "failure"),
    "skipped": ("test_skipped", "failure"),
    "xfailed": ("test_xfailed", "failure"),
    "xpassed": ("test_xpassed", "failure"),
}
"""The planted file of each load in `_IN_A_TEST`: the test it turns red, and as what.

A shared fixture is torn down after the last test of its worker, whichever that is: None.
"""


@pytest.mark.structural
@pytest.mark.parametrize("mode", MODES)
def test_a_load_in_any_phase_fails_its_test_and_names_the_file(tmp_path: Path, mode: str) -> None:
    done = _guarded_run(tmp_path, _IN_A_TEST, *MODES[mode])
    assert done.returncode == pytest.ExitCode.TESTS_FAILED, done.stdout + done.stderr
    red = _red_phases(tmp_path)
    for name, (test, kind) in IN_A_TEST.items():
        naming = [key for key, text in red.items() if f"procedures/{name}.py" in text]
        assert [found for _, found in naming] == [kind], (name, done.stdout)
        assert test in {None, naming[0][0]}, (name, naming)
    assert ("test_clean", "failure") not in red


@pytest.mark.structural
def test_a_test_that_fails_by_itself_keeps_its_error_and_names_the_file(tmp_path: Path) -> None:
    done = _guarded_run(tmp_path, _IN_A_RED_TEST)
    assert done.returncode == pytest.ExitCode.TESTS_FAILED, done.stdout + done.stderr
    assert "its own error" in _red_phases(tmp_path)["test_failed", "failure"]
    assert "procedures/failed.py" in done.stdout


@pytest.mark.structural
@pytest.mark.parametrize("mode", MODES)
def test_a_load_at_the_import_of_a_test_module_fails_the_run(tmp_path: Path, mode: str) -> None:
    done = _guarded_run(tmp_path, _AT_IMPORT, *MODES[mode])
    assert done.returncode == pytest.ExitCode.TESTS_FAILED, done.stdout + done.stderr
    assert "procedures/at_import.py" in done.stderr
    assert _red_phases(tmp_path) == {}, "no test is blamed for it"


@pytest.mark.structural
def test_a_load_at_import_fails_a_run_that_selects_no_test(tmp_path: Path) -> None:
    done = _guarded_run(tmp_path, _AT_IMPORT, "-m", "not serial")
    assert done.returncode == pytest.ExitCode.TESTS_FAILED, done.stdout + done.stderr
    assert "procedures/at_import.py" in done.stderr


@pytest.mark.structural
def test_a_worker_that_dies_without_its_record_fails_the_run(tmp_path: Path) -> None:
    (tmp_path / "dying.py").write_text(_DYING_WORKER, encoding="utf-8")
    options = ("-n", "2", "--max-worker-restart=0", "-p", "dying")
    done = _guarded_run(tmp_path, _AT_IMPORT, *options)
    assert _red_phases(tmp_path) == {}, "every test had passed"
    assert done.returncode == pytest.ExitCode.TESTS_FAILED, done.stdout + done.stderr
    assert "ended without their record" in done.stderr


@pytest.mark.structural
@pytest.mark.parametrize(
    ("load", "passing"), [(True, 1), (False, 1), (False, 12)], ids=["load", "none", "none of 13"]
)
def test_an_internal_error_of_a_worker_fails_the_run(
    tmp_path: Path, *, load: bool, passing: int
) -> None:
    done = _guarded_run(tmp_path, _internal_error(load=load, passing=passing), "-n", "2")
    assert done.returncode != pytest.ExitCode.OK, done.stdout + done.stderr
    assert "ended without their record" in done.stderr


@pytest.mark.structural
def test_a_failure_with_a_lone_surrogate_reaches_the_controller(tmp_path: Path) -> None:
    done = _guarded_run(tmp_path, _LONE_SURROGATE, "-n", "2")
    assert done.returncode == pytest.ExitCode.TESTS_FAILED, done.stdout + done.stderr
    assert r"its own error \udcff" in _red_phases(tmp_path)["test_failed", "failure"]
    assert "procedures/failed.py" in done.stderr
    assert "ended without" not in done.stderr


@pytest.mark.structural
@pytest.mark.skipif(sys.platform != "linux", reason="other file systems refuse such a name")
@pytest.mark.parametrize("mode", ["one process", "two workers"])
def test_a_loaded_file_whose_name_is_not_utf8_is_named(tmp_path: Path, mode: str) -> None:
    done = _guarded_run(tmp_path, _NOT_UTF8, *MODES[mode])
    assert done.returncode == pytest.ExitCode.TESTS_FAILED, done.stdout + done.stderr
    assert r"procedures/not_utf8_\udcff.py" in _red_phases(tmp_path)["test_body", "failure"]
    assert "not_utf8_" in done.stderr
    assert "ended without" not in done.stderr


@pytest.mark.structural
def test_an_empty_selection_under_two_workers_is_still_no_tests(tmp_path: Path) -> None:
    done = _guarded_run(tmp_path, _CLEAN, "-n", "2", "-m", "not serial")
    assert done.returncode == pytest.ExitCode.NO_TESTS_COLLECTED, done.stdout + done.stderr


@pytest.mark.structural
@pytest.mark.parametrize("mode", MODES)
def test_a_clean_suite_stays_green(tmp_path: Path, mode: str) -> None:
    done = _guarded_run(tmp_path, _CLEAN, *MODES[mode])
    assert done.returncode == pytest.ExitCode.OK, done.stdout + done.stderr
    assert "1 passed, 1 skipped, 1 xfailed, 1 xpassed" in done.stdout
    assert "was loaded" not in done.stdout + done.stderr
