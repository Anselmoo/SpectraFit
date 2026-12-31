"""Shared pytest configuration.

mutmut runs every mutant in its own pytest session, and several
sessions may run at once. By default all sessions share one temp root (`pytest-of-<user>`) and each
session prunes the numbered directories it takes for dead, so parallel sessions delete each
other's directories. The cleanup warning then fails the session under `filterwarnings =
error`, and an equivalent mutant is reported as killed. Under mutmut each
session therefore gets its own base temp directory below the working directory (`mutants/`),
which is removed before every run.

The Hypothesis profiles for the reader fuzz tests are registered here; `default` stays Hypothesis'
own, so `poe test` keeps its time. `poe fuzz` selects a profile by name. A test marked ``fuzz`` that
runs longer than `FUZZ_TEST_LIMIT_S` ends the whole session with a non-zero exit code and a
traceback of every thread (`pytest_runtest_protocol`).

The random sf-ir trees live here too, one generator and session fixture for every IR test; a helper
module would break the copies of `tests/test_arch_templates.py`, which take this file alone.

No test may leave a byte on standard output or standard error unless it opts out
(`pytest_runtest_makereport`): library code never prints.

No test may import, compile or run a proposal or a promoted file. An audit hook
keeps the record `CODE_LOADS` of its process. A load during a phase of a test fails that phase
(`pytest_runtest_makereport`); a load outside them, as while a module is collected, fails the run
(`pytest_sessionfinish`). A pytest-xdist worker hands its record to the controller, whose exit
status alone counts (`pytest_testnodedown`). A worker that ends without doing so, by an internal
error or a crash, fails the run too: its record and perhaps a test report are lost.

Not seen are a load in a subprocess that a test starts and a load after the session finished.
Under ``-n`` pytest's own late warnings are lost too: an exception in a ``__del__`` at the end of
a worker fails a run in one process, but is raised after the worker has sent its result.

A test file that `[tool.mutmut]` leaves out because it never calls the library is watched for such
a call (`_library_watch`), so the list of these files stays true.

A test whose name can differ between machines or collections fails (`pytest_runtest_setup`).
Every shard of the suite collects on its own machine and computes the split from the node ids, so
all of them must see the same ids. A parameter computed at collection time by ``numpy`` or ``libm``
(``np.geomspace``, ``math.pow``) can differ in its last digits between CPUs (AVX2 against
AVX-512), and its ``repr`` then changes the id.

The criterion: no float in the parameter part of a node id has more than
`MAX_SIGNIFICANT_DIGITS` significant digits. A float that needs 13 to 17 digits to round-trip
is almost always the result of arithmetic; a float written in source rarely is. The few source
literals that do need them are listed in `LITERAL_LONG_FLOATS` by test function. A computed
parameter gets an explicit ``id=``/``ids=`` instead. A computed float whose ``repr`` is short on
this machine but long on another is out of reach.

Words the tests use:

- *door*: a way into the library: a notebook function, a CLI command, an MCP tool or a TOML recipe.
- *gate*, *coverage gate*: the measured bounds a release has to meet, `spectrafit.synthetic.gate`.
  It fits seeded synthetic spectra, the *gate cases* (``G1``, ``D1`` and so on), many times over
  and judges bias, coverage and warnings. The *main gate* is the ordinary test run.
- *plant*, *planted*: a fault, a step or a file that a test puts in place on purpose, to show that a
  check finds it.
- *external data*: files outside the project, listed in a manifest and read in place
  (`spectrafit.project.external_data`).
- *freeze*, *frozen*: a record or an exported artefact that is kept as it was written.
- *contract slot*: a step kind that a recipe can already name and that refuses to run.
"""

import contextlib
import faulthandler
import inspect
import itertools
import math
import os
import re
import sys
import tempfile
import tomllib
import uuid
from collections.abc import Generator, Iterator
from pathlib import Path
from types import CodeType
from typing import Final

import numpy as np
import pytest
from hypothesis import settings

import spectrafit
from spectrafit.model.ir.canonical import canonical
from spectrafit.model.ir.nodes import AxisNode, Node, ParamNode, apply, const
from spectrafit.project.external_data import locate_root
from spectrafit.project.session import ProjectSession, init_project, open_project
from spectrafit.steps.paths import PathPolicy

#: Directory, relative to the working directory, that holds one base temp dir per session.
SESSION_TEMP_ROOT = ".pytest-tmp"

#: Test files that run in the second, single-process pass of `poe test` instead of under
#: pytest-xdist: the HDF5 serial-read test and the fresh-process replay, whose `_pool_ran` check
#: measures CPU use of the worker threads and would read a loaded machine, not the pool, and the
#: ledger lock tests, whose writer processes make 2 x 200 fsync-bound appends that must each take
#: the lock within the ledger's 10 s timeout (a miss is `LedgerBusyError` and a count below 200);
#: under xdist the other workers' disk load would stretch those waits.
SERIAL_FILES = frozenset(
    {
        "test_ledger_lock.py",
        "test_read_hdf5_serial.py",
        "test_replay.py",
    }
)

CAPTURE_FIXTURES: Final = frozenset({"capsys", "capsysbinary", "capfd", "capfdbinary"})
"""A test that reads the output itself; pytest refuses two of these in one test."""

TERMINAL_MARKER: Final = "terminal_output"

TERMINAL_RATCHET: Final = tomllib.loads(
    Path(__file__).with_name("terminal-ratchet.toml").read_text(encoding="utf-8")
)
"""The tests not checked for output: a list that only shrinks (tests/test_library_silent.py)."""

TERMINAL_TESTS: Final = frozenset(str(name) for name in TERMINAL_RATCHET["tests"])
"""Single tests of otherwise checked files, as ``file::function`` without parameters."""

TERMINAL_FILES: Final = frozenset(str(name) for name in TERMINAL_RATCHET["files"])
"""Test files left out as a whole. Each of their tests gets `TERMINAL_MARKER`."""

# No deadline: a deadline is flaky on a shared runner and cannot stop a real hang; the limit
# `FUZZ_TEST_LIMIT_S` does.
settings.register_profile("fuzz-short", max_examples=500, deadline=None)
settings.register_profile("fuzz-long", max_examples=10_000, deadline=None)
# Under mutmut the code is instrumented and several sessions share one machine, so a
# Hypothesis deadline fails tests that pass in `poe test`. The same holds for the parallel pass of
# `poe test` (pytest-xdist): one worker per core, so a 200 ms deadline measures the load of the
# other workers. Both drop the deadline; the serial pass and plain `pytest` runs keep Hypothesis'
# default.
settings.register_profile("mutation", deadline=None)
if "MUTANT_UNDER_TEST" in os.environ or "PYTEST_XDIST_WORKER" in os.environ:
    settings.load_profile("mutation")


FUZZ_TEST_LIMIT_S: Final = {"fuzz-short": 1200.0, "fuzz-long": 7200.0}
"""Most seconds one fuzz test may run, per Hypothesis profile; see `pytest_runtest_protocol`."""

FUZZ_LIMIT_VARIABLE: Final = "SPECTRAFIT_FUZZ_TEST_LIMIT_S"
"""Environment variable that replaces the limit; the test of the guard sets a few seconds."""


def _fuzz_limit_s() -> float:
    """Give the limit of one fuzz test in this session.

    Returns:
        float: Seconds: `FUZZ_LIMIT_VARIABLE` if set, else the limit of the long profile when it
            is loaded and of the short one otherwise.
    """
    given = os.environ.get(FUZZ_LIMIT_VARIABLE)
    if given is not None:
        return float(given)
    long = settings().max_examples >= settings.get_profile("fuzz-long").max_examples
    return FUZZ_TEST_LIMIT_S["fuzz-long" if long else "fuzz-short"]


def _may_write(item: pytest.Item) -> bool:
    """Tell whether the output of a test is left unchecked.

    Args:
        item (pytest.Item): The test.

    Returns:
        bool: True for a `TERMINAL_MARKER` test and for one that requests a capture fixture.
    """
    requested = item.fixturenames if isinstance(item, pytest.Function) else ()
    marked = item.get_closest_marker(TERMINAL_MARKER) is not None
    return marked or bool(CAPTURE_FIXTURES & set(requested))


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    """Fail a test that writes to the terminal, loads proposal code or belies `[tool.mutmut]`.

    The rules: library code writes nothing to the terminal, no code of a proposal or a promoted
    file is loaded, and a test whose file `[tool.mutmut]` leaves out of the mutation runs calls
    no library function (`_library_watch`).

    Read is what pytest's descriptor capture holds for the setup and the call of a passed test,
    so a write to the descriptors counts too; `_may_write` names the tests left out, and under
    ``-s`` nothing is captured and nothing is checked. A `capfd` fixture around every test would
    be restarted for the teardown while a test still patches `tempfile.tempdir` or `os.open`,
    which breaks every later test of the worker.

    A code load is checked in all three phases and for every outcome (`_fail_for`);
    the teardown of a shared fixture belongs to the teardown of the last test before it.

    Args:
        item (pytest.Item): The test.
        call (pytest.CallInfo[None]): The phase.

    Yields:
        None: Once, while the report is made.

    Returns:
        pytest.TestReport: The report, failed if the test wrote or loaded such code.
    """
    del call
    report = yield
    written = report.capstdout + report.capstderr
    if report.when == "call" and report.passed and written and not _may_write(item):
        report.outcome = "failed"
        report.longrepr = (
            "the test wrote to the terminal; library code logs or returns a typed result:\n"
            f"{written[:2000]}"
        )
    loaded = "code of a proposal or a promoted file was loaded"
    _fail_for(item, report, CODE_LOADS, _LOADS_SEEN, loaded)
    reached = (
        "the test called the library, but [tool.mutmut] in pyproject.toml leaves its file out of "
        "the mutation runs as one that does not; remove the file there"
    )
    _fail_for(item, report, LIBRARY_STARTS, _STARTS_SEEN, reached)
    return report


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item: pytest.Item) -> Iterator[object]:
    """End the session when a fuzz test hangs, instead of waiting for a job timeout.

    For every test it first notes the length of `CODE_LOADS`, so that a load from before the test
    (the import of a test module) is not blamed on it. A test of `UNREACHING_FILES` runs under
    `_library_watch`.

    `faulthandler` counts in a C thread, so a loop that never gives back the interpreter lock is
    stopped too; it writes the traceback of every thread and calls ``_exit(1)``. The limit covers
    the test with its fixtures, not the sum over all tests.

    Args:
        item (pytest.Item): The test about to run; only one marked ``fuzz`` is timed.

    Yields:
        object: Control to the test.

    Returns:
        object: What the other hooks returned, unchanged.
    """
    item.stash[_LOADS_SEEN] = len(CODE_LOADS)
    if item.get_closest_marker("fuzz") is None:
        with _library_watch(item):
            return (yield)
    capture = item.config.pluginmanager.getplugin("capturemanager")
    with contextlib.nullcontext() if capture is None else capture.global_and_fixture_disabled():
        terminal = os.dup(2)
    try:
        faulthandler.dump_traceback_later(_fuzz_limit_s(), exit=True, file=terminal)
        return (yield)
    finally:
        faulthandler.cancel_dump_traceback_later()
        os.close(terminal)


CODE_LOADS: list[str] = []
"""Every import, compile or exec of a proposal or a promoted file in this process."""

_WATCHED_EVENTS: Final = {"compile": 1, "exec": 0, "import": 1, "runpy.run_path": 0}
"""The audited events and the position of the argument that names the file."""
_WATCHED_PARTS: Final = ("/procedures/", "/.spectrafit/proposals/")


_LOADS_SEEN: Final = pytest.StashKey[int]()
"""Per test: how many entries of `CODE_LOADS` are older than the phase that runs now."""

_WORKER_RECORD: Final = "spectrafit_code_loads"
"""Key of a worker's `CODE_LOADS` in ``config.workeroutput`` of pytest-xdist."""

_WORKERS_WITHOUT_RECORD: Final[list[str]] = []
"""In the controller: the workers that were started and have not handed over their record."""


def _sendable(value: object) -> object:
    """Escape what is not valid UTF-8 in every text of a value; valid text stays as it is.

    A lone surrogate, as in a file name that is not UTF-8, cannot be sent by pytest-xdist.

    Args:
        value (object): A text, or lists, tuples and dicts that may hold texts.

    Returns:
        object: The same structure; any other value unchanged.
    """
    if isinstance(value, str):
        return value.encode("utf-8", "backslashreplace").decode("utf-8")
    if isinstance(value, dict):
        return {_sendable(key): _sendable(entry) for key, entry in value.items()}
    if isinstance(value, list):
        return [_sendable(entry) for entry in value]
    if isinstance(value, tuple):
        return tuple(_sendable(entry) for entry in value)
    return value


@pytest.hookimpl(wrapper=True)
def pytest_report_to_serializable() -> Generator[None, object, object]:
    """Keep a report that holds a lone surrogate sendable from a worker to the controller.

    Without this the report ends its worker with an internal error, and a failed test is not
    counted (`_sendable`).

    Yields:
        None: Once, while pytest turns the report into plain data.

    Returns:
        object: The data with escaped texts.
    """
    return _sendable((yield))


def _watch_code_loads(event: str, arguments: tuple[object, ...]) -> None:
    """Record a load of proposal or promoted code; the audit hook of the whole suite.

    Only the argument that names the file is read. A name that is not valid UTF-8 is escaped,
    because the record travels from a pytest-xdist worker to the controller.

    Args:
        event (str): The audited event.
        arguments (tuple[object, ...]): Its arguments.
    """
    position = _WATCHED_EVENTS.get(event)
    if position is None or len(arguments) <= position:
        return
    named = arguments[position]
    text = getattr(named, "co_filename", named)
    if isinstance(text, str | bytes | os.PathLike):
        name = os.fsdecode(text)
        if any(part in name for part in _WATCHED_PARTS):
            CODE_LOADS.append(str(_sendable(f"{event} {name}")))


sys.addaudithook(_watch_code_loads)


REPO: Final = Path(__file__).resolve().parents[1]
REACHES_LIBRARY: Final = frozenset({"tests/test_fuzz_readers.py"})
"""The test files that `[tool.mutmut]` leaves out as a whole for their cost, though they call the
library. Every other file it leaves out as a whole must not (`_library_watch`)."""


def _mutation_selection(project: Path) -> tuple[str, ...]:
    """Read the pytest arguments that select the tests of the mutation runs.

    Args:
        project (Path): The ``pyproject.toml``. A small project that a test plants around a copy
            of this file may have none.

    Returns:
        tuple[str, ...]: ``pytest_add_cli_args_test_selection`` of ``[tool.mutmut]``, or nothing.
    """
    if not project.is_file():
        return ()
    tool = tomllib.loads(project.read_text(encoding="utf-8")).get("tool", {})
    arguments = tool.get("mutmut", {}).get("pytest_add_cli_args_test_selection", [])
    return tuple(str(argument) for argument in arguments)


_SELECTION: Final = tuple(itertools.pairwise(_mutation_selection(REPO / "pyproject.toml")))
UNREACHING_FILES: Final = (
    frozenset(name for option, name in _SELECTION if option == "--deselect" and "::" not in name)
    - REACHES_LIBRARY
)
"""The test files the mutation runs leave out because they reach no library code."""

UNSELECTED_MARKERS: Final = frozenset(
    marker
    for option, expression in _SELECTION
    if option == "-m"
    for marker in re.findall(r"not (\w+)", expression)
)
"""The markers the mutation runs deselect. A test with one is not watched: mutmut never runs it."""

LIBRARY_STARTS: list[str] = []
"""The library functions that started in this process while a test of `UNREACHING_FILES` ran."""

_STARTS_SEEN: Final = pytest.StashKey[int]()
"""Per test: how many entries of `LIBRARY_STARTS` are older than the phase that runs now."""

_LIBRARY: Final = f"{Path(spectrafit.__file__).resolve().parent}{os.sep}"
_WATCH_TOOL: Final = 4
"""The `sys.monitoring` tool id of the watch; coverage uses 1."""


def _note_library_start(code: CodeType, offset: int) -> object:
    """Record the start of a library function; the callback of `_library_watch`.

    Args:
        code (CodeType): The code that starts.
        offset (int): Position in it, not used.

    Returns:
        object: ``sys.monitoring.DISABLE`` for everything else, so other code reports once only.
    """
    del offset
    if not code.co_filename.startswith(_LIBRARY) or not code.co_flags & inspect.CO_OPTIMIZED:
        return sys.monitoring.DISABLE
    name = code.co_filename.removeprefix(_LIBRARY)
    LIBRARY_STARTS.append(f"{name}: {code.co_qualname}")
    return None


@contextlib.contextmanager
def _library_watch(item: pytest.Item) -> Generator[None]:
    """Record in `LIBRARY_STARTS` what a test of `UNREACHING_FILES` calls of the library.

    mutmut runs for a mutant only the tests that called its function, so a file without a call
    can kill no mutant and `[tool.mutmut]` leaves it out. This watch keeps that true: a test of
    such a file that does start a library function fails in the ordinary run (`_fail_for`). It is
    stricter than mutmut, which wraps most but not all functions. Bodies of modules and classes do
    not count, nor does an import while pytest collects.

    Not seen, by mutmut neither, is a call in a process that the test starts. Not seen is also
    a call of a test that this run skips or does not select. A test with a marker of
    `UNSELECTED_MARKERS` may call the library: mutmut would not run it anyway.

    Args:
        item (pytest.Item): The test about to run.

    Yields:
        None: While the test runs with its fixtures.
    """
    item.stash[_STARTS_SEEN] = len(LIBRARY_STARTS)
    watch = sys.monitoring
    path = item.path.relative_to(REPO).as_posix() if item.path.is_relative_to(REPO) else ""
    selected = not any(item.get_closest_marker(marker) for marker in UNSELECTED_MARKERS)
    if path not in UNREACHING_FILES or not selected or watch.get_tool(_WATCH_TOOL) is not None:
        yield
        return
    watch.use_tool_id(_WATCH_TOOL, "library starts")
    watch.register_callback(_WATCH_TOOL, watch.events.PY_START, _note_library_start)
    watch.set_events(_WATCH_TOOL, watch.events.PY_START)
    try:
        yield
    finally:
        watch.set_events(_WATCH_TOOL, watch.events.NO_EVENTS)
        watch.register_callback(_WATCH_TOOL, watch.events.PY_START, None)
        watch.free_tool_id(_WATCH_TOOL)


def _fail_for(
    item: pytest.Item,
    report: pytest.TestReport,
    record: list[str],
    seen: pytest.StashKey[int],
    title: str,
) -> None:
    """Fail the report of a phase in which a record grew, whatever its outcome was.

    An expected failure loses its ``wasxfail``, since pytest does not count a failed report that
    has one. A phase that failed by itself keeps its own error and gets the entries as a section.

    Args:
        item (pytest.Item): The test.
        report (pytest.TestReport): The report of the phase; changed in place.
        record (list[str]): `CODE_LOADS` or `LIBRARY_STARTS`.
        seen (pytest.StashKey[int]): Where the test keeps how much of it is older than the phase.
        title (str): What an entry means.
    """
    new = record[item.stash.get(seen, 0) :]
    item.stash[seen] = len(record)
    if not new:
        return
    entries = "\n".join(dict.fromkeys(new))
    if report.failed:
        report.sections.append((title, entries))
    else:
        report.outcome = "failed"
        report.longrepr = f"{title}:\n{entries}"
    if hasattr(report, "wasxfail"):
        del report.wasxfail


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node: object) -> None:
    """Note a pytest-xdist worker that is about to start; it owes its record.

    Args:
        node (object): The worker as the controller sees it, xdist's ``WorkerController``.
    """
    _WORKERS_WITHOUT_RECORD.append(str(node))


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node: object) -> None:
    """Take over the record of a pytest-xdist worker that ended.

    The controller ignores the exit status of a worker, so without this a load outside the
    phases of a test would be lost. A worker that died has no record and stays in
    `_WORKERS_WITHOUT_RECORD`. So does one with an internal error, for which pytest-xdist may end
    the run before it calls this hook. Without pytest-xdist the hook does not exist
    (``optionalhook``).

    Args:
        node (object): The worker as the controller sees it, xdist's ``WorkerController``.
    """
    output = getattr(node, "workeroutput", None)
    record = output.get(_WORKER_RECORD) if isinstance(output, dict) else None
    if isinstance(record, list) and str(node) in _WORKERS_WITHOUT_RECORD:
        _WORKERS_WITHOUT_RECORD.remove(str(node))
        CODE_LOADS.extend(str(load) for load in record)


@pytest.hookimpl(wrapper=True, trylast=True)
def pytest_sessionfinish(session: pytest.Session) -> Iterator[None]:
    """Fail the run if proposal code was loaded or a worker left no record.

    Without its record nothing shows that a worker loaded no such code, and a test that failed
    on it may be missing from the results.

    A worker only hands its record over; the controller, or a run without pytest-xdist, sets the
    status. "No tests collected" is replaced as well, so that an empty run cannot hide it.
    As the innermost wrapper it runs after the late fixture teardown of pytest's own hook and
    before pytest-xdist sends the worker's output.

    Args:
        session (pytest.Session): The session.

    Yields:
        None: Once, while the other plugins finish the session.
    """
    yield
    output = getattr(session.config, "workeroutput", None)
    if isinstance(output, dict):
        output[_WORKER_RECORD] = list(CODE_LOADS)
        return
    if not CODE_LOADS and not _WORKERS_WITHOUT_RECORD:
        return
    if session.exitstatus in {pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED}:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
    if CODE_LOADS:
        shown = list(dict.fromkeys(CODE_LOADS))[:5]
        sys.stderr.write(f"code of a proposal or a promoted file was loaded: {shown}\n")
    if _WORKERS_WITHOUT_RECORD:
        sys.stderr.write(
            "workers that ended without their record, by an internal error or a crash; "
            f"test results may be missing: {_WORKERS_WITHOUT_RECORD}\n"
        )


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    """Give a mutmut session its own base temp directory before the tmp_path factory exists.

    That directory lies inside the checkout, outside of which pytest puts it by default. So git
    looks for a repository only below it (`GIT_CEILING_DIRECTORIES`, inherited by every process a
    test starts): a test that calls git in its temporary folder gets the answer of a normal run,
    and not the commit and the changes of the checkout.

    Args:
        config: The pytest config of this session.
    """
    if "MUTANT_UNDER_TEST" not in os.environ or config.option.basetemp is not None:
        return
    root = Path.cwd() / SESSION_TEMP_ROOT
    root.mkdir(exist_ok=True)
    config.option.basetemp = tempfile.mkdtemp(prefix="session-", dir=root)
    os.environ["GIT_CEILING_DIRECTORIES"] = config.option.basetemp


MAX_SIGNIFICANT_DIGITS: Final = 12

_LITERAL_CASES: Final = (
    ("test_canonical_json.py", "test_number_vectors_of_rfc_8785_section_3_2_2_3"),
    ("test_canonical_json.py", "test_parse_json_rejects_number_literals_that_overflow_a_double"),
    ("test_coverage_gate.py", "test_wald_z_of_each_level_matches_scipy"),
    ("test_coverage_gate.py", "test_false_red_probability_of_a_calibrated_method"),
    ("test_coverage_gate.py", "test_signal_rate_false_red_at_a_true_rate_of_0_995"),
    (
        "test_replay_artefact_fits.py",
        "test_the_exporter_refuses_a_float_the_json_text_would_turn_into_an_integer",
    ),
    ("test_replay_artefact_fits.py", "test_the_exporter_accepts_floats_that_survive"),
    ("test_show_build.py", "test_log_limits_enclose_a_value_next_to_a_power_of_ten"),
    ("test_show_resolve.py", "test_log_limits_step_one_decade_not_two_when_float_log_rounds"),
    (
        "test_student_t_tail_underflow.py",
        "test_the_t_tail_of_an_ordinary_t_is_unchanged_and_matches_scipy",
    ),
    ("test_uncertainty_numerics.py", "test_cornish_fisher_is_the_published_series"),
    (
        "test_uncertainty_numerics.py",
        "test_a_tail_exactly_at_the_switch_is_read_on_the_complement_side",
    ),
)
"""The ``(file in tests/, test function)`` pairs whose long floats are source literals.

``GATE_LEVELS`` of ``test_wald_z_of_each_level_matches_scipy`` is a literal in ``src/``.
"""

LITERAL_LONG_FLOATS: Final = frozenset(f"tests/{file}::{test}" for file, test in _LITERAL_CASES)
"""`_LITERAL_CASES` as node id prefixes, ``tests/<file>::<test>``."""

_FLOAT: Final = re.compile(
    r"(?<![\w.])(?P<mantissa>\d+\.\d*|\.\d+|\d+(?=[eE]))(?:[eE][-+]?\d+)?(?![\w.])"
)
"""A decimal float: a mantissa with a point or an exponent, not part of a word or a version."""


def significant_digits(mantissa: str) -> int:
    """Count the significant digits of a decimal mantissa.

    Leading and trailing zeros do not count, so ``1000000000000.0`` has one and
    ``1.0000000000000002`` has seventeen.

    Args:
        mantissa (str): Digits with at most one decimal point, no sign and no exponent.

    Returns:
        int: The number of significant digits; ``0`` for a zero.
    """
    return len(mantissa.replace(".", "").strip("0"))


def long_floats(node_id: str) -> tuple[str, ...]:
    """Return the floats in the parameter part of a node id that need too many digits.

    Args:
        node_id (str): A pytest node id, ``path::name[params]`` or without parameters.

    Returns:
        tuple[str, ...]: Each float with more than `MAX_SIGNIFICANT_DIGITS` significant
            digits, in order; empty for an id without parameters.
    """
    _, bracket, params = node_id.rpartition("::")[2].partition("[")
    if not bracket:
        return ()
    return tuple(
        match.group(0)
        for match in _FLOAT.finditer(params)
        if significant_digits(match.group("mantissa")) > MAX_SIGNIFICANT_DIGITS
    )


def name_fault(node_id: str, *, ids_given: bool) -> str | None:
    """Say what is wrong with the name of a test.

    Args:
        node_id (str): A pytest node id, ``path::name[params]`` or without parameters.
        ids_given (bool): Whether a ``parametrize`` mark of the test has an ``ids`` argument.
            pytest keeps the made ids on that mark and escapes them again on the next collection,
            so an id with a backslash (from a non-ASCII or control character) grows by one each
            time. Mutmut lists the tests and runs them in one process; a changed id stops it.

    Returns:
        str | None: What to change, or ``None`` for a name that stays the same.
    """
    function, _, params = node_id.partition("[")
    if long_floats(node_id) and function not in LITERAL_LONG_FLOATS:
        return f"a float with more than {MAX_SIGNIFICANT_DIGITS} digits in the name: give an id="
    if ids_given and "\\" in params:
        return "the name changes when one process collects twice: give plain ASCII ids as a list"
    return None


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    """Fail a test whose name is not the same on every machine and in every collection.

    Each test is asked about its own name, so the fault shows in whatever part of the suite the
    test runs. A check over all names would see only those of the part it runs in itself.

    Args:
        item (pytest.Item): The test about to run.
    """
    given = any("ids" in mark.kwargs for mark in item.iter_markers("parametrize"))
    fault = name_fault(item.nodeid, ids_given=given)
    if fault is not None:
        pytest.fail(fault, pytrace=False)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Mark the tests of `SERIAL_FILES`, `TERMINAL_FILES` and `TERMINAL_TESTS`.

    A `serial` test runs in the second pass of `poe test`; a `TERMINAL_MARKER` test is not
    checked for output.

    Args:
        items: The collected tests; marked in place.
    """
    for item in items:
        if item.path.name in SERIAL_FILES:
            item.add_marker(pytest.mark.serial)
        function = f"{item.path.name}::{item.name.partition('[')[0]}"
        if item.path.name in TERMINAL_FILES or function in TERMINAL_TESTS:
            item.add_marker(TERMINAL_MARKER)


DEVELOPER_SETTINGS: Final = ("SPECTRAFIT_SHOW_COLOR", "SPECTRAFIT_PROJECT_LOG_LEVEL")
"""The variables of the two connected settings, which a developer may have set."""


@pytest.fixture(scope="session")
def _user_folders(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """Point the session at an empty user folder, for fixtures that outlive one test.

    Yields:
        Path: The folder that holds the user folders of the tests.
    """
    base = tmp_path_factory.mktemp("user-folders")
    with pytest.MonkeyPatch.context() as patch:
        _without_developer_settings(patch, base / "session")
        yield base


def _without_developer_settings(patch: pytest.MonkeyPatch, folder: Path) -> None:
    patch.setenv("SPECTRAFIT_HOME", str(folder))
    for name in DEVELOPER_SETTINGS:
        patch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _no_developer_settings(_user_folders: Path) -> Iterator[None]:
    """Give every test a user folder of its own that holds no settings file.

    A ``settings.toml`` of the developer would otherwise change colour and log level under test.
    A test of how the user folder is found removes ``SPECTRAFIT_HOME`` itself and sees the real
    rule. The folder is named and not made, as a user folder may not exist yet.

    Yields:
        None: While the test runs.
    """
    with pytest.MonkeyPatch.context() as patch:
        _without_developer_settings(patch, _user_folders / uuid.uuid4().hex)
        yield


@pytest.fixture
def data_root() -> Path:
    """Return the folder of the external data, or skip with the reason it is unavailable.

    The root comes from the environment, usually ``SPECTRAFIT_DATA_ROOT``; there is no default.
    Two root variables that differ are an error and no reason to skip.

    Returns:
        Path: The data root directory.
    """
    root = locate_root(os.environ)
    if root.path is None:
        pytest.skip(root.reason)
    return root.path


#: The seeds of the random sf-ir trees, 0-9999.
SF_IR_TREE_SEEDS: Final = range(10_000)

#: Depth of a random tree below its root.
SF_IR_TREE_DEPTH: Final = 5

_UNARY: Final = ("negative", "exp", "log", "sin", "cos", "sqrt", "abs", "sign", "erf")
_BINARY: Final = ("subtract", "divide", "pow")
_VARIADIC: Final = ("add", "multiply")
_COMPARISONS: Final = ("greater", "greater_equal")
_OPS: Final = (*_UNARY, *_BINARY, *_VARIADIC, *_VARIADIC, "where")
_PARAMETERS: Final = tuple(f"t{index}.{part}" for index in (1, 2) for part in ("a", "w", "k"))
#: Listed constants: small integers and halves, the inexact decimals 0.1, 0.2 and 0.3, both
#: zeros, the edges of the float range (1e-300 to 1e308, subnormals) and 1e17, where adding
#: 1 is inexact; so folds that round, overflow or underflow show up.
_CONSTANTS: Final = (
    *(0.0, -0.0, 1.0, -1.0, 2.0, 0.5, -0.5, 3.0, 10.0, 0.1, 0.2, 0.3, math.pi),
    *(1e17, -1e17, 1e-200, 1e200, 1e-300, 1e300, 1e308, -1e308, 5e-324, 2.5e-310),
)
_LEAF_SHARE: Final = 0.2


def sf_ir_random_tree(seed: int, depth: int = SF_IR_TREE_DEPTH) -> Node:
    """Build the random sf-ir tree of one seed, over the v0.1 algebra ops.

    A pure function of its seed: the same seed gives the same tree in every test and every
    unit. Trees are raw, as a door would build them: `subtract` appears, constants are
    not folded, signs are not pulled. Kernel leaves are left out: they have no string
    spelling, so the round trip of the string door cannot read them back; the golden file
    covers them.

    Args:
        seed (int): The seed.
        depth (int): Levels of ops at most below the root.

    Returns:
        Node: The raw tree.
    """
    return _tree(np.random.default_rng(seed), depth)


def _leaf(rng: np.random.Generator) -> Node:
    """Draw a leaf: the axis, a parameter, a listed constant or a random float.

    A random float is uniform in [-10, 10] or, as often, of magnitude 1e-300 to 1e300.

    Args:
        rng (np.random.Generator): The generator.

    Returns:
        Node: The leaf.
    """
    pick = rng.random()
    if pick < 0.25:
        return AxisNode(name="x")
    if pick < 0.55:
        return ParamNode(name=_PARAMETERS[rng.integers(len(_PARAMETERS))])
    if pick < 0.8:
        return const(_CONSTANTS[rng.integers(len(_CONSTANTS))])
    if pick < 0.9:
        return const(float(rng.uniform(-10.0, 10.0)))
    magnitude = 10.0 ** float(rng.uniform(-300.0, 300.0))
    return const(magnitude if rng.random() < 0.5 else -magnitude)


def _tree(rng: np.random.Generator, depth: int) -> Node:
    """Draw a subtree.

    Args:
        rng (np.random.Generator): The generator.
        depth (int): Levels of ops left.

    Returns:
        Node: The subtree.
    """
    if depth == 0 or rng.random() < _LEAF_SHARE:
        return _leaf(rng)
    op = _OPS[rng.integers(len(_OPS))]
    if op == "where":
        comparison = _COMPARISONS[rng.integers(len(_COMPARISONS))]
        condition = apply(comparison, _tree(rng, depth - 1), _tree(rng, depth - 1))
        return apply(op, condition, _tree(rng, depth - 1), _tree(rng, depth - 1))
    count = 1 if op in _UNARY else 2 if op in _BINARY else int(rng.integers(2, 5))
    return apply(op, *(_tree(rng, depth - 1) for _ in range(count)))


@pytest.fixture(scope="session")
def sf_ir_trees() -> tuple[Node, ...]:
    """Return the raw random sf-ir trees of seeds 0-9999, built once per session.

    Returns:
        tuple[Node, ...]: One tree per seed of `SF_IR_TREE_SEEDS`, in seed order.
    """
    return tuple(sf_ir_random_tree(seed) for seed in SF_IR_TREE_SEEDS)


@pytest.fixture(scope="session")
def sf_ir_canonical_trees(sf_ir_trees: tuple[Node, ...]) -> tuple[Node, ...]:
    """Return the canonical forms of `sf_ir_trees`, in the same order.

    Args:
        sf_ir_trees (tuple[Node, ...]): The raw trees.

    Returns:
        tuple[Node, ...]: The canonical trees.
    """
    return tuple(canonical(tree) for tree in sf_ir_trees)


@pytest.fixture
def mcp_project(tmp_path: Path) -> ProjectSession:
    """A fresh project bound as the MCP door binds it (`STRICT`).

    Args:
        tmp_path (Path): The test's folder; the project root is its ``project`` folder.

    Returns:
        ProjectSession: The bound session.
    """
    root = tmp_path / "project"
    root.mkdir()
    init_project(root)
    return open_project(root, policy=PathPolicy.STRICT)
