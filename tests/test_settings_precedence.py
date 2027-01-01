"""One precedence for effective settings in every door.

The order is: explicit argument, environment ``SPECTRAFIT_<UNIT>_<NAME>``, the project file
``spectrafit.toml``, the settings file of the user folder, the built-in default. Every expected
value, source and refusal below is written by hand, never taken from `DECLARATIONS`; the
SpecKey of the stored fit is compared between runs, and `tests/test_door_spec_identity.py`
holds the hand-computed key itself.
"""

import asyncio
import json
import os
import re
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from fastmcp import Client
from fastmcp.exceptions import MCPError
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import spectrafit as sf
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.fitting import LmSettings, TrfSettings
from spectrafit.mcp import build_server
from spectrafit.model.components import FitModel, GaussianPeak, LinearBackground, ParameterSpec
from spectrafit.project.session import PROJECT_ENV, init_project, open_project
from spectrafit.project.settings import (
    DECLARATIONS,
    SettingsError,
    SettingsReport,
    SettingValue,
    effective_settings,
)
from spectrafit.reading.columns import ColumnsOptions, TableFormat
from spectrafit.steps.paths import PathPolicy, ProjectPath

pytestmark = [pytest.mark.anyio]

LINE: Final = re.compile(
    r"^(?P<key>\S+) = (?P<value>.+)  \((?P<source>[\w-]+): (?P<where>.+?)\)"
    r"  \[(?P<state>in effect|no effect yet|fit step default)(?:: [^\]]+)?\](?:  -> .+)?$"
)
OPTIONS: Final = ColumnsOptions(
    table=TableFormat(delimiter=",", header_rows=1), axis_unit="eV", value_unit="a.u."
)
MODEL: Final = FitModel(
    components=(
        GaussianPeak(
            id="p1",
            amplitude=ParameterSpec(value=4.0),
            center=ParameterSpec(value=7109.5),
            sigma=ParameterSpec(value=1.0, min=0.01),
        ),
        LinearBackground(
            id="bg", slope=ParameterSpec(value=0.0), intercept=ParameterSpec(value=0.0)
        ),
    )
)
SCRATCH: Final = Path(os.environ.get("TMPDIR", tempfile.gettempdir()))
EXAMPLES: Final = 100


@pytest.fixture(autouse=True)
def user_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Clear every SPECTRAFIT variable and point the user folder at an empty temporary folder.

    Returns:
        Path: The user-level folder.
    """
    for name in [name for name in os.environ if name.startswith("SPECTRAFIT_")]:
        monkeypatch.delenv(name)
    home = tmp_path / "user-home"
    home.mkdir()
    monkeypatch.setenv("SPECTRAFIT_HOME", str(home))
    return home


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """An initialised project folder.

    Returns:
        Path: The folder.
    """
    folder = tmp_path / "project"
    folder.mkdir()
    init_project(folder)
    return folder


OLD: Final = 978_307_200_000_000_000
"""A modification time in 2001, in nanoseconds, so that a touch shows."""


def _snapshot(path: Path) -> tuple[bytes, int] | None:
    """Read a file's bytes and modification time; None when it does not exist.

    Args:
        path (Path): The file.

    Returns:
        tuple[bytes, int] | None: The bytes and ``st_mtime_ns``.
    """
    return (path.read_bytes(), path.stat().st_mtime_ns) if path.exists() else None


def _write_user(home: Path, text: str) -> None:
    (home / "settings.toml").write_text(text, encoding="utf-8")


def _write_project(root: Path, text: str) -> None:
    (root / "spectrafit.toml").write_text(text, encoding="utf-8")


def _cli(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str, str]:
    code = run_cli(app, ["config", "show", *args])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _from_lines(text: str) -> dict[str, tuple[SettingValue, str, str]]:
    """Parse the porcelain of ``sf config show``.

    Args:
        text (str): The standard output.

    Returns:
        dict[str, tuple[SettingValue, str, str]]: Each key with value, source and place.
    """
    found: dict[str, tuple[SettingValue, str, str]] = {}
    for line in text.splitlines():
        match = LINE.match(line)
        assert match is not None, line
        found[match["key"]] = (json.loads(match["value"]), match["source"], match["where"])
    return found


def _from_report(report: SettingsReport) -> dict[str, tuple[SettingValue, str, str]]:
    return {item.key: (item.value, item.source, item.where) for item in report.settings}


async def _mcp(root: Path | None) -> SettingsReport:
    session = None if root is None else open_project(root, policy=PathPolicy.STRICT)
    async with Client(build_server(project=session), mode="auto") as client:
        (content,) = await client.read_resource("spectrafit://project/settings")
    return SettingsReport.model_validate_json(str(getattr(content, "text", "")))


def test_one_setting_at_all_four_levels_resolves_in_the_five_orders(
    monkeypatch: pytest.MonkeyPatch, root: Path, user_folder: Path
) -> None:
    """``show.dpi`` is 111 (argument), 222 (environment), 333 (project file), 444 (user), 300.

    Peel the top level off one at a time: the five resolutions, each with its source.
    """
    _write_user(user_folder, "[show]\ndpi = 444\n")
    _write_project(root, "[show]\ndpi = 333\n")
    monkeypatch.setenv("SPECTRAFIT_SHOW_DPI", "222")

    def one(
        arguments: dict[str, SettingValue] | None, *, project: bool = True
    ) -> tuple[object, ...]:
        found = effective_settings(project_root=root if project else None, arguments=arguments).of(
            "show.dpi"
        )
        return (found.value, found.source, found.where)

    assert one({"show.dpi": 111}) == (111, "argument", "argument")
    assert one(None) == (222, "environment", "SPECTRAFIT_SHOW_DPI")
    monkeypatch.delenv("SPECTRAFIT_SHOW_DPI")
    assert one(None) == (333, "project-file", "spectrafit.toml [show]")
    assert one(None, project=False) == (444, "user-folder", "settings.toml [show]")
    (user_folder / "settings.toml").unlink()
    assert one(None, project=False) == (300, "default", "built-in default")


DECISION_TABLE: Final = [
    ("AEPU", (111, "argument")),
    ("AEP", (111, "argument")),
    ("AEU", (111, "argument")),
    ("AE", (111, "argument")),
    ("APU", (111, "argument")),
    ("AP", (111, "argument")),
    ("AU", (111, "argument")),
    ("A", (111, "argument")),
    ("EPU", (222, "environment")),
    ("EP", (222, "environment")),
    ("EU", (222, "environment")),
    ("E", (222, "environment")),
    ("PU", (333, "project-file")),
    ("P", (333, "project-file")),
    ("U", (444, "user-folder")),
    ("", (300, "default")),
]
"""All 16 combinations of the levels with the winner of each, written by hand.

The letters name the levels that hold a value: A argument 111, E environment 222, P project
file 333, U user file 444; the default is 300.
"""


@pytest.mark.parametrize(("levels", "winner"), DECISION_TABLE)
def test_the_decision_table_of_four_levels_picks_the_first_that_holds_a_value(
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    user_folder: Path,
    levels: str,
    winner: tuple[int, str],
) -> None:
    """Each of the 16 rows of `DECISION_TABLE` resolves to its hand-written winner."""
    if "U" in levels:
        _write_user(user_folder, "[show]\ndpi = 444\n")
    if "P" in levels:
        _write_project(root, "[show]\ndpi = 333\n")
    if "E" in levels:
        monkeypatch.setenv("SPECTRAFIT_SHOW_DPI", "222")
    arguments: dict[str, SettingValue] = {"show.dpi": 111} if "A" in levels else {}
    found = effective_settings(project_root=root, arguments=arguments).of("show.dpi")
    assert (found.value, found.source) == winner


@pytest.mark.parametrize(("dpi", "refused"), [(0, True), (1, False), (-1, True), (300, False)])
def test_the_minimum_of_a_setting_is_its_boundary(root: Path, dpi: int, *, refused: bool) -> None:
    _write_project(root, f"[show]\ndpi = {dpi}\n")
    if refused:
        with pytest.raises(SettingsError, match=r"show\.dpi is outside its range"):
            effective_settings(project_root=root)
    else:
        assert effective_settings(project_root=root).of("show.dpi").value == dpi


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[show]\ndpi = true\n", r"show\.dpi must be an int"),
        ("[show]\ndpi = 300.5\n", r"show\.dpi must be an int"),
        ("[show]\ndpi = '300'\n", r"show\.dpi must be an int"),
        ("[fit]\nprogress = 1\n", r"fit\.progress must be a bool"),
        ("[show]\ncolor = 'blue'\n", r"show\.color is outside its range"),
        ("[show]\nnope = 1\n", r"show\.nope is not a setting"),
        ("[cli]\ncolor = 'auto'\n", r"cli is not a table of a unit"),
        ("dpi = 3\n", r"dpi is not a table of a unit"),
        ("[show\n", r"spectrafit\.toml is not valid TOML"),
    ],
)
def test_a_bad_project_file_is_refused_with_a_typed_error(
    root: Path, text: str, message: str
) -> None:
    _write_project(root, text)
    with pytest.raises(SettingsError, match=message) as caught:
        effective_settings(project_root=root)
    assert caught.value.source == "spectrafit.toml"


@pytest.mark.parametrize(
    ("text", "value"),
    [("true", True), ("TRUE", True), ("1", True), ("false", False), ("0", False)],
)
def test_a_boolean_variable_reads_its_text(
    monkeypatch: pytest.MonkeyPatch, text: str, *, value: bool
) -> None:
    monkeypatch.setenv("SPECTRAFIT_FIT_PROGRESS", text)
    found = effective_settings().of("fit.progress")
    assert (found.value, found.source) == (value, "environment")


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("SPECTRAFIT_FIT_PROGRESS", "maybe"),
        ("SPECTRAFIT_SHOW_DPI", "3.5"),
        ("SPECTRAFIT_SHOW_DPI", "0"),
    ],
)
def test_a_bad_variable_is_refused_naming_it(
    monkeypatch: pytest.MonkeyPatch, name: str, text: str
) -> None:
    monkeypatch.setenv(name, text)
    with pytest.raises(SettingsError, match=name) as caught:
        effective_settings()
    assert caught.value.source == name


def test_the_environment_is_never_read_for_a_setting_that_changes_a_number(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``SPECTRAFIT_FIT_CONVERGENCE_TOLERANCE`` and its two siblings change nothing."""
    monkeypatch.setenv("SPECTRAFIT_FIT_CONVERGENCE_TOLERANCE", "0.5")
    monkeypatch.setenv("SPECTRAFIT_FIT_ITERATION_LIMIT", "3")
    monkeypatch.setenv("SPECTRAFIT_FIT_KIND", "lm")
    report = effective_settings()
    assert (
        report.of("fit.convergence_tolerance").value,
        report.of("fit.convergence_tolerance").source,
    ) == (
        1e-12,
        "default",
    )
    assert (report.of("fit.iteration_limit").value, report.of("fit.iteration_limit").source) == (
        200,
        "default",
    )
    assert (report.of("fit.kind").value, report.of("fit.kind").source) == ("trf", "default")


@pytest.mark.parametrize("solver", [TrfSettings(), LmSettings()])
def test_the_listed_fit_defaults_are_the_ones_a_fit_runs_with(
    solver: TrfSettings | LmSettings,
) -> None:
    """The listing repeats the solver settings' defaults by hand, so the two are compared."""
    report = effective_settings()
    assert report.of("fit.convergence_tolerance").value == solver.convergence_tolerance
    assert report.of("fit.iteration_limit").value == solver.iteration_limit


def test_an_explicit_argument_may_set_a_setting_that_changes_a_number() -> None:
    """The argument is the step's own field, which the spec stores."""
    found = effective_settings(arguments={"fit.convergence_tolerance": 1e-6}).of(
        "fit.convergence_tolerance"
    )
    assert (found.value, found.source) == (1e-6, "argument")


def test_an_unknown_argument_is_refused() -> None:
    with pytest.raises(SettingsError, match=r"show\.dpix is not a setting"):
        effective_settings(arguments={"show.dpix": 3})


def test_a_link_instead_of_the_project_file_is_refused(root: Path, tmp_path: Path) -> None:
    target = tmp_path / "elsewhere.toml"
    target.write_text("[show]\ndpi = 5\n", encoding="utf-8")
    (root / "spectrafit.toml").symlink_to(target)
    with pytest.raises(SettingsError, match=r"spectrafit\.toml cannot be opened"):
        effective_settings(project_root=root)


@pytest.mark.parametrize(("size", "refused"), [(1 << 20, False), ((1 << 20) + 1, True)])
def test_a_settings_file_over_one_mebibyte_is_refused_before_it_is_parsed(
    root: Path, size: int, *, refused: bool
) -> None:
    body = "[show]\ndpi = 7\n"
    (root / "spectrafit.toml").write_text(body + "#" * (size - len(body)), encoding="utf-8")
    if refused:
        with pytest.raises(SettingsError, match="larger than"):
            effective_settings(project_root=root)
    else:
        assert effective_settings(project_root=root).of("show.dpi").value == 7


SAMPLE: Final[dict[str, tuple[SettingValue, str, str]]] = {
    "show.dpi": (600, "environment", "SPECTRAFIT_SHOW_DPI"),
    "fit.progress": (True, "environment", "SPECTRAFIT_FIT_PROGRESS"),
    "show.figure_format": ("png", "project-file", "spectrafit.toml [show]"),
    "read.preview_rows": (7, "project-file", "spectrafit.toml [read]"),
    "report.language": ("de", "project-file", "spectrafit.toml [report]"),
    "show.color": ("never", "user-folder", "settings.toml [show]"),
    "report.author": ("A. Writer", "user-folder", "settings.toml [report]"),
    "project.log_level": ("debug", "user-folder", "settings.toml [project]"),
    "model.expression_style": ("unicode", "default", "built-in default"),
    "fit.iteration_limit": (200, "default", "built-in default"),
}


def _sampled_setup(monkeypatch: pytest.MonkeyPatch, root: Path, home: Path) -> None:
    monkeypatch.setenv("SPECTRAFIT_SHOW_DPI", "600")
    monkeypatch.setenv("SPECTRAFIT_FIT_PROGRESS", "true")
    _write_project(
        root,
        '[show]\nfigure_format = "png"\n\n[read]\npreview_rows = 7\n\n[report]\nlanguage = "de"\n',
    )
    _write_user(
        home,
        '[show]\ncolor = "never"\ndpi = 150\nfigure_format = "pdf"\n\n'
        '[report]\nauthor = "A. Writer"\nlanguage = "fr"\n\n[project]\nlog_level = "debug"\n',
    )


async def test_the_three_printouts_report_the_same_value_and_source_for_ten_settings(
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    user_folder: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A project-level value names `spectrafit.toml` and its table; each door matches by hand."""
    _sampled_setup(monkeypatch, root, user_folder)
    code, out, err = _cli(capsys, "--project", str(root))
    assert (code, err) == (codes.OK, "")
    on_cli = _from_lines(out)
    on_notebook = _from_report(sf.settings(project=sf.open_project(root)))
    on_mcp = _from_report(await _mcp(root))
    assert len(SAMPLE) == 10
    for key, expected in SAMPLE.items():
        assert on_cli[key] == on_notebook[key] == on_mcp[key] == expected, key
        kinds = {type(door[key][0]) for door in (on_cli, on_notebook, on_mcp)}
        assert kinds == {type(expected[0])}, key
    assert on_cli == on_notebook == on_mcp
    assert on_cli["show.figure_format"][2].startswith("spectrafit.toml [show")


async def test_the_cli_json_and_the_resource_are_the_same_report(
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    user_folder: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _sampled_setup(monkeypatch, root, user_folder)
    code, out, _ = _cli(capsys, "--project", str(root), "--json")
    assert code == codes.OK
    assert SettingsReport.model_validate_json(out) == await _mcp(root)


def test_an_explicit_argument_prints_the_same_in_the_cli_and_the_notebook(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_project(root, "[show]\ndpi = 333\n")
    code, out, _ = _cli(
        capsys,
        "--project",
        str(root),
        "--set",
        "show.dpi=111",
        "--set",
        "fit.convergence_tolerance=1e-6",
    )
    assert code == codes.OK
    on_notebook = _from_report(
        sf.settings(
            project=sf.open_project(root),
            arguments={"show.dpi": 111, "fit.convergence_tolerance": 1e-6},
        )
    )
    assert _from_lines(out) == on_notebook
    assert on_notebook["show.dpi"] == (111, "argument", "argument")
    assert on_notebook["fit.convergence_tolerance"] == (1e-6, "argument", "argument")


async def test_without_a_project_every_door_shows_the_other_four_levels(
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    user_folder: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _sampled_setup(monkeypatch, root, user_folder)
    code, out, _ = _cli(capsys)
    assert code == codes.OK
    on_cli = _from_lines(out)
    assert on_cli == _from_report(sf.settings()) == _from_report(await _mcp(None))
    assert on_cli["show.figure_format"] == ("pdf", "user-folder", "settings.toml [show]")
    assert on_cli["read.preview_rows"] == (20, "default", "built-in default")


def test_a_set_argument_without_an_equal_sign_is_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, _, err = _cli(capsys, "--set", "show.dpi")
    assert code == 78
    assert "an argument is written unit.name=value (argument)" in err


def _spec_key_of_a_stored_fit(base: Path, home: Path, user: str, project: str) -> str:
    """Make a project with the given settings files, fit one spectrum, commit it, read the key.

    Args:
        base (Path): An empty folder for the project.
        home (Path): The user-level folder.
        user (str): The text of the user file; empty for none.
        project (str): The text of the project file; empty for none.

    Returns:
        str: The SpecKey the run ledger recorded for the stored run.
    """
    folder = base / "project"
    folder.mkdir()
    x = np.linspace(7100.0, 7120.0, 201)
    y = 5.0 * np.exp(-0.5 * ((x - 7110.0) / 1.2) ** 2) + 0.01 * (x - 7100.0)
    y = y + np.random.default_rng(7).normal(0.0, 0.05, x.size)
    lines = ["energy,intensity", *(f"{a:.3f},{b:.6f}" for a, b in zip(x, y, strict=True))]
    (folder / "spectrum.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    init_project(folder)
    (home / "settings.toml").unlink(missing_ok=True)
    if user:
        _write_user(home, user)
    if project:
        _write_project(folder, project)
    session = sf.open_project(folder)
    signals = sf.read(
        path=ProjectPath.model_validate("spectrum.csv"), options=OPTIONS, project=session
    )
    result = sf.fit(source=signals.content_ids[0], model=MODEL, project=session)
    assert result.result_id is not None
    sf.commit(target=result.result_id, project=session)
    (run,) = sf.open_project(folder).runs.entries()
    assert run.status == "stored"
    assert run.spec_key is not None
    return run.spec_key


def _toml_value(value: SettingValue) -> str:
    return json.dumps(value)


_BASELINE: list[str] = []


def _baseline(scratch: Path, home: Path) -> str:
    """The SpecKey of the same fit with no settings file, computed once per test run.

    Args:
        scratch (Path): A folder to work in.
        home (Path): The user-level folder.

    Returns:
        str: The SpecKey.
    """
    if not _BASELINE:
        folder = scratch / "first"
        folder.mkdir()
        _BASELINE.append(_spec_key_of_a_stored_fit(folder, home, "", ""))
    return _BASELINE[0]


_FREE: Final = [decl for decl in DECLARATIONS if not decl.changes_number]


@st.composite
def _file_of(draw: st.DrawFn, keys: list[str]) -> dict[str, SettingValue]:
    """Draw valid values for a subset of keys, by hand-written ranges of each type.

    Args:
        draw (st.DrawFn): The Hypothesis draw function.
        keys (list[str]): The keys to give a value.

    Returns:
        dict[str, SettingValue]: One valid value per key.
    """
    chosen: dict[str, SettingValue] = {}
    for key in keys:
        decl = next(item for item in _FREE if item.key == key)
        if decl.kind == "bool":
            chosen[key] = draw(st.booleans())
        elif decl.kind == "int":
            chosen[key] = draw(st.integers(min_value=1, max_value=100_000))
        elif decl.choices:
            chosen[key] = draw(st.sampled_from(decl.choices))
        else:
            chosen[key] = draw(st.text(alphabet="abcdefg XYZ.-", max_size=12))
    return chosen


def _toml_of(values: dict[str, SettingValue]) -> str:
    tables: dict[str, list[str]] = {}
    for key, value in values.items():
        unit, name = key.split(".")
        tables.setdefault(unit, []).append(f"{name} = {_toml_value(value)}")
    return "".join(f"[{unit}]\n" + "\n".join(rows) + "\n\n" for unit, rows in tables.items())


@settings(
    max_examples=EXAMPLES,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
    derandomize=True,
)
@given(
    data=st.data(),
    keys=st.lists(st.sampled_from([decl.key for decl in _FREE]), min_size=1, unique=True),
    where=st.sampled_from(["user", "project", "both"]),
)
def test_changing_a_user_or_project_setting_changes_no_spec_key_over_100_examples(
    *,
    data: st.DataObject,
    keys: list[str],
    where: str,
    user_folder: Path,
    examples: list[int],
) -> None:
    """Either file or both, any subset, any valid value: the printout moves, the SpecKey not."""
    user = data.draw(_file_of(keys)) if where in {"user", "both"} else {}
    project = data.draw(_file_of(keys)) if where in {"project", "both"} else {}
    scratch = Path(tempfile.mkdtemp(dir=SCRATCH))
    try:
        plain = _baseline(scratch, user_folder)
        second = scratch / "second"
        second.mkdir()
        changed = _spec_key_of_a_stored_fit(second, user_folder, _toml_of(user), _toml_of(project))
        shown = effective_settings(project_root=second / "project")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
        (user_folder / "settings.toml").unlink(missing_ok=True)
    assert changed == plain
    for key in keys:
        winner = project.get(key, user.get(key))
        assert shown.of(key).value == winner
        assert shown.of(key).source == ("project-file" if key in project else "user-folder")
    examples.append(1)


@pytest.fixture(scope="module")
def examples() -> Iterator[list[int]]:
    """Count the examples that ran to the end, and require all `EXAMPLES` of them.

    Yields:
        list[int]: The list each finished example appends to.
    """
    ran: list[int] = []
    yield ran
    assert len(ran) == EXAMPLES


NUMBER_KEYS: Final = [
    ("fit", "kind", '"lm"'),
    ("fit", "iteration_limit", "5"),
    ("fit", "convergence_tolerance", "1e-6"),
]


@pytest.mark.parametrize("where", ["project", "user"])
async def test_a_key_that_changes_a_number_is_refused_naming_key_and_file_in_all_three_doors(
    root: Path,
    user_folder: Path,
    capsys: pytest.CaptureFixture[str],
    where: str,
) -> None:
    """Each of the three keys of ``[fit]``, in the project file and in the user file.

    The CLI exits 78, lists all 14 settings and prints one line on standard error, the notebook
    raises `SettingsError` with the key and the file name as attributes, MCP's resource read fails
    with the same line. An explicit argument for the same key does not lift the refusal.
    """
    file_name = "spectrafit.toml" if where == "project" else "settings.toml"
    for unit, name, literal in NUMBER_KEYS:
        text = f"[{unit}]\n{name} = {literal}\n"
        if where == "project":
            _write_project(root, text)
        else:
            _write_user(user_folder, text)
        key = f"{unit}.{name}"
        line = f"{key} changes a number, so it is part of the spec and not a setting ({file_name})"

        capsys.readouterr()
        watched = (root / "spectrafit.toml", user_folder / "settings.toml")
        os.utime(watched[0 if where == "project" else 1], ns=(OLD, OLD))
        before = [_snapshot(path) for path in watched]
        code, out, err = _cli(capsys, "--project", str(root))
        assert (code, len(out.splitlines())) == (78, 14), key
        assert _from_lines(out)[key][1] == "default", key
        assert line in err
        assert err.count("\n") == 1

        with pytest.raises(SettingsError) as caught:
            sf.settings(project=sf.open_project(root))
        assert (caught.value.key, caught.value.source) == (key, file_name)
        assert line in str(caught.value)

        with pytest.raises(SettingsError):
            sf.settings(
                project=sf.open_project(root),
                arguments={
                    key: 1 if name == "iteration_limit" else "trf" if name == "kind" else 1e-8
                },
            )

        with pytest.raises(MCPError, match=re.escape(line)):
            await _mcp(root)
        assert [_snapshot(path) for path in watched] == before


def test_spectrafit_toml_is_never_written_by_a_run_or_a_printout(
    root: Path, user_folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Bytes and ``st_mtime_ns`` of both files stay as they were after a stored fit and 3 printouts.

    The files carry a modification time of 2001, so a rewrite or a touch cannot hide behind
    the clock. A project without the file gets none.
    """
    (root / "spectrum.csv").write_text(
        "\n".join(
            ["energy,intensity"]
            + [
                f"{e:.3f},{5.0 * np.exp(-0.5 * ((e - 7110.0) / 1.2) ** 2) + 0.3:.6f}"
                for e in np.linspace(7100.0, 7120.0, 201)
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    _write_project(root, '[show]\ndpi = 333\nfigure_format = "png"\n')
    _write_user(user_folder, "[report]\nauthor = 'X'\n")
    watched = (root / "spectrafit.toml", user_folder / "settings.toml")
    for path in watched:
        os.utime(path, ns=(OLD, OLD))
    before = [(path.read_bytes(), path.stat().st_mtime_ns) for path in watched]

    session = sf.open_project(root)
    signals = sf.read(
        path=ProjectPath.model_validate("spectrum.csv"), options=OPTIONS, project=session
    )
    result = sf.fit(source=signals.content_ids[0], model=MODEL, project=session)
    assert result.result_id is not None
    sf.commit(target=result.result_id, project=session)
    assert [e.status for e in sf.open_project(root).runs.entries()] == ["stored"]
    sf.settings(project=session)
    assert _cli(capsys, "--project", str(root))[0] == codes.OK
    asyncio.run(_mcp(root))

    assert [(path.read_bytes(), path.stat().st_mtime_ns) for path in watched] == before
    assert sorted(path.name for path in root.iterdir()) == [
        ".spectrafit",
        "spectrafit.toml",
        "spectrum.csv",
    ]


def test_a_project_without_the_file_gets_none(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sf.settings(project=sf.open_project(root))
    assert _cli(capsys, "--project", str(root))[0] == codes.OK
    asyncio.run(_mcp(root))
    assert not (root / "spectrafit.toml").exists()
    assert sorted(path.name for path in root.iterdir()) == [".spectrafit"]
    assert PROJECT_ENV not in os.environ


def test_a_named_pipe_or_a_folder_in_place_of_the_project_file_is_refused_unread(
    root: Path,
) -> None:
    """A FIFO without a writer must not block, and a folder must not escape as an OSError."""
    os.mkfifo(root / "spectrafit.toml")
    with pytest.raises(SettingsError, match="not a regular file"):
        effective_settings(project_root=root)
    (root / "spectrafit.toml").unlink()
    (root / "spectrafit.toml").mkdir()
    with pytest.raises(SettingsError, match="not a regular file"):
        effective_settings(project_root=root)


@pytest.mark.parametrize(
    "text",
    ["[show]\ndpi = " + "9" * 4301 + "\n", "[show]\ndpi = " + "[" * 2000 + "1" + "]" * 2000 + "\n"],
    ids=["integer over the digit limit", "nesting over the recursion limit"],
)
def test_a_file_the_toml_reader_cannot_take_is_a_typed_refusal(root: Path, text: str) -> None:
    _write_project(root, text)
    with pytest.raises(SettingsError, match=r"spectrafit\.toml is not valid TOML"):
        effective_settings(project_root=root)


@pytest.mark.parametrize("value", [10**400, float("inf"), float("nan"), -1e-300])
def test_a_float_argument_that_is_not_finite_or_negative_is_refused(value: float) -> None:
    with pytest.raises(SettingsError, match=r"fit\.convergence_tolerance"):
        effective_settings(arguments={"fit.convergence_tolerance": value})


def test_a_variable_with_undecodable_bytes_is_refused_so_that_the_json_printout_works(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SPECTRAFIT_REPORT_AUTHOR", "caf\udce9")
    with pytest.raises(SettingsError, match="SPECTRAFIT_REPORT_AUTHOR"):
        effective_settings()


def test_a_key_with_a_line_break_cannot_make_the_error_two_lines(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, _, err = _cli(capsys, "--set", "bad\nkey=1")
    assert code == 78
    assert err.count("\n") == 1
