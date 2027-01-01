"""A minimal fit in ten lines, and the resolved spec on request.

The documented examples are the files of ``examples/minimal_fit/``: one TOML, one Python, and
the CSV both fit. Every test reads those files themselves, never a copy.

* Each example has at most 10 non-blank, non-comment lines and runs to a stored fit.
  The Python file runs as written in a fresh project folder. The TOML file is a recipe: it is
  read, written in the Python notation (``recipe_python``) and that text is run, as
  ``sf recipe export --to python`` does for a stored recipe. Each fit is committed, and a
  fresh session reads the run ledger: status ``stored``, the SpecKey a hash written out here
  by hand (RFC 8785 text, preimage ``spectrafit/spec/v1``), and the fitted centre equal to that
  of ``scipy.optimize.curve_fit`` on the CSV.
* ``sf model show <file> --resolved`` prints the spec with the defaults filled in. The
  text is compared with a text written out by hand, and the SpecKey of the printed text, of the
  minimal file and of the committed fit are one string.
"""

import ast
import hashlib
import io
import math
import os
import re
import runpy
import shutil
import subprocess
import sys
import tokenize
import tomllib
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from scipy.optimize import curve_fit

import spectrafit as sf
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.cli._adapter import show_model
from spectrafit.fitting.types import FitResult
from spectrafit.model.components import GaussianPeak, ParameterSpec, qualified
from spectrafit.project.hashing import NUMERICS_EPOCH
from spectrafit.project.recipe import Lineage, lineage_of
from spectrafit.project.recipe_views import (
    load_recipe_file,
    load_recipe_toml,
    recipe_python,
    recipe_toml,
)
from spectrafit.project.session import ProjectBindingError, ProjectSession, init_project
from spectrafit.project.tiers import ModelledResult
from spectrafit.reading.columns import ColumnsOptions
from spectrafit.steps.paths import ProjectPath

EXAMPLES: Final = Path(__file__).resolve().parent.parent / "examples" / "minimal_fit"
TOML_EXAMPLE: Final = EXAMPLES / "minimal_fit.toml"
PYTHON_EXAMPLE: Final = EXAMPLES / "minimal_fit.py"
CSV: Final = EXAMPLES / "spectrum.csv"
README: Final = EXAMPLES.parent.parent / "README.md"
LINE_LIMIT: Final = 10

PEAK: Final = GaussianPeak(
    id="p1",
    amplitude=ParameterSpec(value=4.0),
    center=ParameterSpec(value=7110.0),
    sigma=ParameterSpec(value=1.0),
)
"""The peak of both examples, to name its parameters without a string."""

RAW_ID: Final = "sha256:09c0fd81e2785499a82635ba6cb96a331ababa139f1bee8402cab5fcc7b9648e"
"""The content id of the stored raw signal both examples fit, written out by hand."""

OPTIONS: Final = ColumnsOptions(axis_unit="eV", value_unit="a.u.")

_PARAM: Final = "{{ value = {value}, vary = true }}"
RESOLVED: Final = (
    'version = 1\n\n[steps.fit]\nkind = "fit"\n'
    f'inputs = ["{RAW_ID}"]\n'
    'model = { components = [{ kind = "gaussian", id = "p1", '
    f"amplitude = {_PARAM.format(value='4.0')}, "
    f"center = {_PARAM.format(value='7110.0')}, "
    f"sigma = {_PARAM.format(value='1.0')} }}] }}\n"
    'settings = { kind = "trf", iteration_limit = 200, convergence_tolerance = 1e-12 }\n'
)
"""The resolved spec of the example, written out by hand: ``vary`` and the solver settings are
the defaults; ``min`` and ``max`` are unbounded (null), which TOML cannot write, so they are
left out (`spectrafit.project.recipe_views`)."""


def significant_lines(text: str, *, python: bool) -> int:
    """Count the lines that hold something besides blanks and comments.

    Args:
        text (str): The file's text.
        python (bool): True for Python, whose comments and docstrings are read with the tokenizer
            (a docstring is a line of code); False for TOML, where ``#`` starts a comment.

    Returns:
        int: Lines with at least one token that is no comment.
    """
    if not python:
        return sum(
            1 for line in text.splitlines() if line.strip() and not line.strip().startswith("#")
        )
    skipped = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT}
    rows: set[int] = set()
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type not in skipped and token.type != tokenize.ENDMARKER:
            rows.update(range(token.start[0], token.end[0] + 1))
    return len(rows)


@pytest.mark.parametrize(
    ("text", "expected", "python"),
    [
        ("a = 1\n\n# note\nb = 2\n", 2, True),
        ("a = 1  # note\n", 1, True),
        ('"""doc"""\nx = (\n    1,\n)\n', 4, True),
        ("a = 1\n\n# note\nb = 2\n", 2, False),
        ("  # indented note\nkey = 1\n", 1, False),
        ("", 0, False),
    ],
)
def test_the_line_counter_skips_blanks_and_comments_only(
    text: str, expected: int, *, python: bool
) -> None:
    """The counter the limit uses drops blank and comment lines and nothing else."""
    assert significant_lines(text, python=python) == expected


@pytest.mark.parametrize(
    ("example", "python"), [(TOML_EXAMPLE, False), (PYTHON_EXAMPLE, True)], ids=["toml", "python"]
)
def test_each_example_has_at_most_ten_lines(example: Path, *, python: bool) -> None:
    """Each documented example holds at most 10 lines and is no stub (at least 5)."""
    count = significant_lines(example.read_text(encoding="utf-8"), python=python)
    assert 5 <= count <= LINE_LIMIT


@pytest.mark.structural
def test_the_readme_gives_the_line_counts_of_the_examples() -> None:
    """The two numbers of README.md are the counts of the files by the rule of the limit."""
    text = " ".join(README.read_text(encoding="utf-8").split())
    stated = {
        name: int(count)
        for name, count in re.findall(r"`(minimal_fit\.(?:py|toml))` \((\d+) lines of", text)
    }
    assert stated == {
        example.name: significant_lines(example.read_text(encoding="utf-8"), python=python)
        for example, python in ((PYTHON_EXAMPLE, True), (TOML_EXAMPLE, False))
    }


@pytest.mark.structural
def test_the_python_example_is_formatted_code_of_one_fit() -> None:
    """The count is the formatted file's: no line is long, none is joined with a semicolon."""
    text = PYTHON_EXAMPLE.read_text(encoding="utf-8")
    assert max(len(line) for line in text.splitlines()) <= 100
    assert ";" not in text
    calls = [
        node.func.attr
        for node in ast.walk(ast.parse(text))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    ]
    assert [name for name in calls if name in {"read", "fit", "commit"}] == [
        "read",
        "fit",
        "commit",
    ]


def _root_digest(project: ProjectSession) -> str:
    return load_recipe_file(TOML_EXAMPLE, project.fetch).roots[0].result_digest


def _canonical_spec(root_digest: str) -> bytes:
    """Write the spec of the example fit out by hand, in the RFC 8785 form.

    Args:
        root_digest (str): The answer identity of the stored raw signal.

    Returns:
        bytes: The canonical text of ``{version, roots, steps}``.
    """
    free = '{{"max":null,"min":null,"value":{value},"vary":true}}'
    gaussian = (
        f'{{"amplitude":{free.format(value="4")},"center":{free.format(value="7110")},'
        f'"id":"p1","kind":"gaussian","sigma":{free.format(value="1")}}}'
    )
    settings_text = '{"convergence_tolerance":1e-12,"iteration_limit":200,"kind":"trf"}'
    binding = '{"field":"source","many":false,"nodes":[{"root":0}]}'
    parameters = f'{{"model":{{"components":[{gaussian}]}},"settings":{settings_text}}}'
    step = f'{{"inputs":[{binding}],"kind":"fit","parameters":{parameters}}}'
    return f'{{"roots":["{root_digest}"],"steps":[{step}],"version":1}}'.encode()


def _hand_key(root_digest: str) -> str:
    preimage = b"spectrafit/spec/v1\n" + str(NUMERICS_EPOCH).encode() + b"\n"
    return "sha256:" + hashlib.sha256(preimage + _canonical_spec(root_digest)).hexdigest()


def _fresh_project(base: Path, name: str, *, read: bool) -> Path:
    """Make a project folder holding the example CSV, and read the CSV into it if asked.

    Args:
        base (Path): The folder to create it in.
        name (str): The project folder's name.
        read (bool): True to store the raw signal, as the Python example does itself.

    Returns:
        Path: The project folder.
    """
    root = base / name
    root.mkdir()
    shutil.copy(CSV, root / CSV.name)
    init_project(root)
    if read:
        sf.read(
            path=ProjectPath.model_validate(CSV.name),
            options=OPTIONS,
            project=sf.open_project(root),
        )
    return root


def _ledger_key(root: Path) -> str:
    """Read the SpecKey of the one stored run in a fresh session.

    Args:
        root (Path): The project folder.

    Returns:
        str: The SpecKey the run ledger recorded.
    """
    (run,) = sf.open_project(root).runs.entries()
    assert run.status == "stored"
    assert run.spec_key is not None
    return run.spec_key


def _fitted_centre(root: Path) -> float:
    """Read the fitted centre of the stored result in a fresh session.

    Args:
        root (Path): The project folder.

    Returns:
        float: The value of ``p1.center`` of the one stored ``ModelledResult``.
    """
    session = sf.open_project(root)
    (entry,) = session.runs.entries()
    assert entry.content_id is not None
    result = session.fetch(entry.content_id)
    assert isinstance(result, ModelledResult)
    (centre,) = (p.value for p in result.parameters if p.name == qualified(PEAK, "center"))
    return centre


def _scipy_centre() -> float:
    """Fit the CSV with scipy, an oracle that shares no code with the product.

    Returns:
        float: The centre of a Gaussian of free height fitted to the CSV.
    """
    data = np.loadtxt(CSV, delimiter=",", skiprows=1)
    x, y = data[:, 0], data[:, 1]

    def gauss(x: np.ndarray, height: float, centre: float, sigma: float) -> np.ndarray:
        return height * np.exp(-0.5 * ((x - centre) / sigma) ** 2)

    best, _ = curve_fit(gauss, x, y, p0=[4.0, 7110.0, 1.0])
    return float(best[1])


def test_the_python_example_runs_to_a_stored_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Python file, run as written in a fresh project, ends in one stored run."""
    root = _fresh_project(tmp_path, "python", read=False)
    monkeypatch.chdir(root)
    runpy.run_path(str(PYTHON_EXAMPLE), run_name="__main__")
    session = sf.open_project(root)
    recipe = lineage_of(
        session.fetch(session.runs.entries()[0].content_id or ""), session.workspace
    )
    assert isinstance(recipe, Lineage)
    assert recipe.recipe.roots[0].content_id == RAW_ID
    assert _ledger_key(root) == _hand_key(recipe.recipe.roots[0].result_digest)
    assert math.isclose(_fitted_centre(root), _scipy_centre(), abs_tol=1e-3)


def test_the_toml_example_runs_to_a_stored_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The TOML file, read as a recipe and run in the Python notation, ends in one stored run."""
    root = _fresh_project(tmp_path, "toml", read=True)
    session = sf.open_project(root)
    recipe = load_recipe_file(TOML_EXAMPLE, session.fetch)
    assert recipe.roots[0].content_id == RAW_ID
    monkeypatch.chdir(root)
    names: dict[str, object] = {}
    exec(compile(recipe_python(recipe), "<recipe>", "exec"), names)  # noqa: S102  the view of our own recipe
    fit = names["fit"]
    assert isinstance(fit, FitResult)
    assert fit.result_id is not None
    sf.commit(target=fit.result_id, project=sf.open_project(root))
    key = _ledger_key(root)
    assert key == recipe.spec_key() == _hand_key(recipe.roots[0].result_digest)
    assert math.isclose(_fitted_centre(root), _scipy_centre(), abs_tol=1e-3)


def test_both_examples_are_one_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The two examples state the same spec: one SpecKey, the one written out by hand."""
    root = _fresh_project(tmp_path, "python", read=False)
    monkeypatch.chdir(root)
    runpy.run_path(str(PYTHON_EXAMPLE), run_name="__main__")
    other = _fresh_project(tmp_path, "toml", read=True)
    recipe = load_recipe_file(TOML_EXAMPLE, sf.open_project(other).fetch)
    assert _ledger_key(root) == recipe.spec_key()


def _show(
    capsys: pytest.CaptureFixture[str], root: Path, path: Path = TOML_EXAMPLE, *flags: str
) -> tuple[int, str, str]:
    code = run_cli(app, ["model", "show", str(path), *flags, "--project", str(root)])
    out = capsys.readouterr()
    return code, out.out, out.err


def test_the_resolved_spec_round_trips(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """`sf model show --resolved` prints every default; its text has the key of the file."""
    root = _fresh_project(tmp_path, "shown", read=True)
    code, printed, error = _show(capsys, root, TOML_EXAMPLE, "--resolved")
    assert (code, error) == (codes.OK, "")
    assert printed == RESOLVED
    assert printed != TOML_EXAMPLE.read_text(encoding="utf-8")
    fetch = sf.open_project(root).fetch
    minimal = load_recipe_file(TOML_EXAMPLE, fetch).spec_key()
    back = load_recipe_toml(printed, fetch).spec_key()
    assert isinstance(minimal, str)
    assert str(back) == str(minimal) == _hand_key(_root_digest(sf.open_project(root)))


def test_the_resolved_spec_names_every_default(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The printed TOML holds each parameter's ``vary`` and the three solver settings."""
    root = _fresh_project(tmp_path, "defaults", read=True)
    _, printed, _ = _show(capsys, root, TOML_EXAMPLE, "--resolved")
    step = tomllib.loads(printed)["steps"]["fit"]
    component = step["model"]["components"][0]
    assert [component[name]["vary"] for name in ("amplitude", "center", "sigma")] == [True] * 3
    assert step["settings"] == {
        "kind": "trf",
        "iteration_limit": 200,
        "convergence_tolerance": 1e-12,
    }


def test_a_changed_value_changes_the_printed_spec_and_its_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An edited value shows in the printed spec and moves the key; a spelled default does not."""
    root = _fresh_project(tmp_path, "edited", read=True)
    text = TOML_EXAMPLE.read_text(encoding="utf-8")
    edited = tmp_path / "edited.toml"
    edited.write_text(text.replace("value = 4.0", "value = 4.5"), encoding="utf-8")
    explicit = tmp_path / "explicit.toml"
    explicit.write_text(
        text.replace("value = 4.0 }", "value = 4.0, vary = true }"), encoding="utf-8"
    )
    fetch = sf.open_project(root).fetch
    base = load_recipe_file(TOML_EXAMPLE, fetch).spec_key()
    _, shown, _ = _show(capsys, root, edited, "--resolved")
    assert "amplitude = { value = 4.5, vary = true }" in shown
    assert load_recipe_toml(shown, fetch).spec_key() != base
    assert load_recipe_file(explicit, fetch).spec_key() == base


def test_without_resolved_the_file_is_printed_as_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`sf model show <file>` checks the file against the project and prints its own text."""
    root = _fresh_project(tmp_path, "plain", read=True)
    code, printed, _ = _show(capsys, root)
    assert code == codes.OK
    assert printed == TOML_EXAMPLE.read_text(encoding="utf-8")


def test_the_command_refuses_without_a_project_with_the_setup_code(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The raw signal is read from a project: none is bound, so the exit is the setup code."""
    monkeypatch.delenv("SPECTRAFIT_PROJECT", raising=False)
    code = run_cli(app, ["model", "show", str(TOML_EXAMPLE), "--resolved"])
    assert code == codes.SETUP
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("name", ["spec.json", "spec.yaml"])
def test_the_command_refuses_a_file_that_is_not_toml(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    """A human-written spec is TOML only: the other names are refused, naming TOML."""
    root = _fresh_project(tmp_path, "refused", read=True)
    path = tmp_path / name
    path.write_text(TOML_EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    code, printed, error = _show(capsys, root, path, "--resolved")
    assert code != codes.OK
    assert printed == ""
    assert "TOML" in error


@pytest.fixture(scope="module")
def stored_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One project with the example CSV stored, shared by the property test.

    Args:
        tmp_path_factory (pytest.TempPathFactory): Makes the folder.

    Returns:
        Path: The project folder.
    """
    return _fresh_project(tmp_path_factory.mktemp("prop"), "p", read=True)


_VALUES = st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False)


@st.composite
def _parameter(draw: st.DrawFn, *, positive: bool) -> str:
    """Draw one parameter as a minimal inline table: a value and some optional fields.

    Args:
        draw (st.DrawFn): The Hypothesis draw function.
        positive (bool): True when the value must exceed 0.1 (a width).

    Returns:
        str: The TOML text, for example ``{ value = 1.5, min = 0.5 }``.
    """
    value = draw(st.floats(min_value=0.1, max_value=1e3) if positive else _VALUES)
    fields = [f"value = {value!r}"]
    if draw(st.booleans()):
        fields.append(f"min = {value - draw(st.floats(min_value=0.01, max_value=50.0))!r}")
    if draw(st.booleans()):
        fields.append(f"max = {value + draw(st.floats(min_value=0.01, max_value=50.0))!r}")
    if draw(st.booleans()):
        fields.append(f"vary = {str(draw(st.booleans())).lower()}")
    return "{ " + ", ".join(fields) + " }"


@given(
    amplitude=_parameter(positive=False),
    centre=_parameter(positive=False),
    sigma=_parameter(positive=True),
)
@settings(
    max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
def test_resolving_keeps_the_spec_key_and_is_idempotent(
    stored_root: Path, amplitude: str, centre: str, sigma: str
) -> None:
    """For any minimal file the resolved text has its key, and resolving again changes nothing."""
    fetch = sf.open_project(stored_root).fetch
    minimal = (
        f'version = 1\n\n[steps.fit]\nkind = "fit"\ninputs = ["{RAW_ID}"]\n\n[steps.fit.model]\n'
        f'components = [{{ kind = "gaussian", id = "p1", amplitude = {amplitude}, '
        f"center = {centre}, sigma = {sigma} }}]\n"
    )
    resolved = recipe_toml(load_recipe_toml(minimal, fetch))
    assert (
        load_recipe_toml(resolved, fetch).spec_key() == load_recipe_toml(minimal, fetch).spec_key()
    )
    assert recipe_toml(load_recipe_toml(resolved, fetch)) == resolved
    assert len(re.findall(r"vary = (?:true|false)", resolved)) == 3


def test_without_resolved_the_spec_is_printed_as_it_was_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The default shows the file's own text, comments included; no default is filled in."""
    root = _fresh_project(tmp_path, "written", read=True)
    show_model(str(TOML_EXAMPLE), str(root))
    assert capsys.readouterr().out == TOML_EXAMPLE.read_text(encoding="utf-8")


def test_a_spec_with_non_ascii_text_is_shown_on_a_system_with_a_plain_c_locale(
    tmp_path: Path,
) -> None:
    """The file is read as UTF-8 whatever the locale says."""
    root = _fresh_project(tmp_path, "locale", read=True)
    spec = tmp_path / "spec.toml"
    spec.write_text("# energies in \u00b5eV\n" + TOML_EXAMPLE.read_text("utf-8"), encoding="utf-8")
    env = os.environ | {
        "LC_ALL": "C",
        "PYTHONUTF8": "0",
        "PYTHONCOERCECLOCALE": "0",
        "PYTHONIOENCODING": "utf-8",
    }
    code = "import sys; from spectrafit.cli import main; sys.exit(main())"
    command = [sys.executable, "-c", code, "model", "show", str(spec), "--project", str(root)]
    shown = subprocess.run(  # noqa: S603  # our own interpreter
        command, env=env, capture_output=True, check=False, timeout=120
    )
    assert shown.returncode == codes.OK, shown.stderr
    assert shown.stdout == spec.read_bytes()


def test_a_spec_without_a_bound_project_is_refused_with_the_way_to_bind_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SPECTRAFIT_PROJECT", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ProjectBindingError) as refused:
        show_model(str(TOML_EXAMPLE))
    assert "no project is bound" in refused.value.problem
    assert "--project" in refused.value.next_step
