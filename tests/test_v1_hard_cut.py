"""SpectraFit 2 reads no v1 config and has no v1 option.

The names are those of v1 SpectraFit 1.5.2 at commit 3ce44ddc, each with the line that defines it:
the command line in ``spectrafit/spectrafit.py`` (`get_args`) and the keys of the input file that
`extracted_from_command_line_runner` in the same file takes. Three things are checked: no option of
an `sf` command and no field of a step has a name of v1; no module of `src` holds one
as a name or a text; and a v1 input file is refused by every reader of a TOML file a user writes,
and the v1 call by the command line.

These tests cannot see a v1 option that came back under another name.
"""

import ast
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Final

import pytest
import typer.main
from pydantic import JsonValue, TypeAdapter, ValidationError
from typer.core import TyperGroup

from spectrafit.cli import app, main
from spectrafit.errors import SpectraFitError
from spectrafit.prep.union import load_step_toml
from spectrafit.project.external_data import load_manifest, load_target
from spectrafit.project.recipe_views import load_recipe_toml
from spectrafit.project.settings import PROJECT_FILE, USER_FILE, effective_settings
from spectrafit.schema import Document
from spectrafit.steps import registered_steps

SRC: Final = Path(__file__).resolve().parents[1] / "src" / "spectrafit"

V1_OPTIONS: Final[dict[str, int]] = {
    "infile": 50,
    "outfile": 53,
    "input": 60,
    "oversampling": 70,
    "energy_start": 77,
    "energy_stop": 84,
    "smooth": 91,
    "shift": 98,
    "column": 105,
    "separator": 117,
    "decimal": 125,
    "header": 133,
    "comment": 140,
    "global_": 148,
    "autopeak": 161,
    "noplot": 172,
}
"""Long option (``infile``: the argument) to its line in v1's ``spectrafit/spectrafit.py``. Left out
are ``--version`` (179) and ``--verbose`` (186), which every program may have."""
V1_FLAGS: Final = frozenset(
    {"-o", "-i", "-ov", "-e0", "-e1", "-s", "-sh", "-c", "-sep", "-dec", "-hd", "-cm", "-g"}
    | {"-auto", "-np", "-v", "-vb"}
)
"""The short form of each option, on the line above its long form."""
V1_CONFIG_KEYS: Final[dict[str, int]] = {
    "minimizer": 259,
    "optimizer": 264,
    "conf_interval": 277,
}
"""Key of a v1 input file to the line that reads it. Its other keys (``fitting``, ``settings``,
``parameters``, ``description``, ``report``, ``peaks``) are common words; `V1_CONFIG` has them."""
V1_ONLY: Final = frozenset(
    {"infile", "outfile", "oversampling", "energy_start", "energy_stop", "global_"}
    | {"autopeak", "noplot", *V1_CONFIG_KEYS}
)
"""The names that are no common word, so that no code of SpectraFit 2 needs them."""
V1_CONFIG: Final = """\
[settings]
column = [0, 1]
decimal = "."
energy_start = 0
energy_stop = 8
header = 0
infile = "data.csv"
outfile = "results"
oversampling = false
separator = ","
shift = 0
smooth = 0
verbose = 1
noplot = false

[fitting.description]
project_name = "Example"

[fitting.parameters.minimizer]
nan_policy = "propagate"
calc_covar = true

[fitting.parameters.optimizer]
max_nfev = 1000
method = "leastsq"

[fitting.peaks.1.pseudovoigt.amplitude]
max = 2
min = 0
vary = true
value = 1
"""
"""A v1 input file: the tables of v1's ``Examples/example_1.toml`` and its ``[settings]`` table."""
SHARED: Final[dict[tuple[str, str], str]] = {
    ("GeneralisedLogistic", "shift"): "the shift parameter of a line shape, not of the axis",
    ("TableFormat", "decimal"): "the decimal sign of a table; v1's --decimal means the same",
}
"""Model and field that share a word with v1, and what it means here."""
_SCHEMA: Final = TypeAdapter(dict[str, JsonValue])


def _options(command: object) -> Iterator[str]:
    """Name every option and argument of a command and of the commands below it.

    Args:
        command (object): The command or the group.

    Yields:
        str: ``--long`` and ``-s`` forms as typed, an argument by its name.
    """
    for parameter in getattr(command, "params", ()):
        yield from (str(name) for name in (*parameter.opts, *parameter.secondary_opts))
    if isinstance(command, TyperGroup):
        for below in command.commands.values():
            yield from _options(below)


def _properties(schema: JsonValue, model: str) -> Iterator[tuple[str, str]]:
    """Name every field of a JSON schema, at any depth.

    Args:
        schema (JsonValue): The schema or a part of it.
        model (str): The key under which the part stands: for a nested model, its class name.

    Yields:
        tuple[str, str]: The model and its field.
    """
    if isinstance(schema, dict):
        fields = schema.get("properties")
        if isinstance(fields, dict):
            yield from ((model, name) for name in fields)
        for key, part in schema.items():
            yield from _properties(part, key)
    elif isinstance(schema, list):
        for part in schema:
            yield from _properties(part, model)


def v1_names_in(source: str) -> set[str]:
    """Find the names only v1 has in the code of one module.

    Args:
        source (str): The module.

    Returns:
        set[str]: Those used as a variable, attribute, parameter, keyword, function, class or as
            a whole text, with or without the leading ``--``.
    """
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        for field in ("id", "attr", "arg", "name", "value"):
            value = getattr(node, field, None)
            if isinstance(value, str):
                found.add(value.removeprefix("--"))
    return found & V1_ONLY


def test_no_option_of_a_command_is_one_of_v1() -> None:
    options = set(_options(typer.main.get_command(app)))
    assert {"--project", "--yes", "--help"} & options, "the walk finds the options"
    assert options & V1_FLAGS == set()
    assert {name.lstrip("-").replace("-", "_") for name in options} & set(V1_OPTIONS) == set()


def test_no_step_has_a_v1_name_as_a_field_but_for_the_two_that_are_known() -> None:
    """No step has one of its own; below, two models share a common word with v1 (`SHARED`)."""
    names = {*V1_OPTIONS, *V1_CONFIG_KEYS}
    shared: set[tuple[str, str]] = set()
    for step in registered_steps():
        assert set(step.model_fields) & names == set(), step.kind
        fields = set(_properties(_SCHEMA.validate_python(step.model_json_schema()), step.kind))
        assert {(step.kind, name) for name in step.model_fields} <= fields
        shared |= {(model, name) for model, name in fields if name in names}
    assert shared == set(SHARED)


@pytest.mark.structural
def test_no_module_names_what_only_v1_has() -> None:
    modules = sorted(SRC.rglob("*.py"))
    assert len(modules) > 100
    found = {path.name: v1_names_in(path.read_text(encoding="utf-8")) for path in modules}
    assert {name: names for name, names in found.items() if names} == {}


@pytest.mark.structural
@pytest.mark.parametrize(
    ("source", "found"),
    [
        ('args["energy_start"]', {"energy_start"}),
        ("def read(infile: str) -> None: ...", {"infile"}),
        ("run(noplot=True)", {"noplot"}),
        ("args.autopeak", {"autopeak"}),
        ('option("--outfile")', {"outfile"}),
        ("class minimizer: ...", {"minimizer"}),
        ('"""A minimizer reads no infile."""', set()),
        ("smooth = header", set()),
    ],
)
def test_a_planted_v1_name_is_found(source: str, found: set[str]) -> None:
    assert v1_names_in(source) == found


def _file(tmp_path: Path) -> Path:
    path = tmp_path / "fitting_input.toml"
    path.write_text(V1_CONFIG, encoding="utf-8")
    return path


def _no_document(content_id: str) -> Document:
    pytest.fail(f"a v1 input file led to a look at {content_id}")


READERS: Final[dict[str, Callable[[Path], object]]] = {
    "recipe": lambda path: load_recipe_toml(path.read_text(encoding="utf-8"), _no_document),
    "prepare step": lambda path: load_step_toml(path.read_text(encoding="utf-8")),
    "data manifest": load_manifest,
    "data target": load_target,
}
"""Each reader of a TOML file a user writes; the settings have a test of their own."""


@pytest.mark.parametrize("reader", sorted(READERS))
def test_a_v1_input_file_is_refused_by_every_toml_reader(tmp_path: Path, reader: str) -> None:
    with pytest.raises((SpectraFitError, ValidationError)):
        READERS[reader](_file(tmp_path))


@pytest.mark.parametrize("level", ["project", "user"])
def test_a_v1_input_file_is_refused_as_a_settings_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, level: str
) -> None:
    home, project = tmp_path / "home", tmp_path / "project"
    home.mkdir()
    project.mkdir()
    monkeypatch.setattr("spectrafit.project.settings.user_home", lambda: home)
    assert effective_settings(project_root=project).settings
    place = {"project": project / PROJECT_FILE, "user": home / USER_FILE}[level]
    place.parent.mkdir(parents=True, exist_ok=True)
    place.write_text(V1_CONFIG, encoding="utf-8")
    with pytest.raises(SpectraFitError, match="settings is not a table of a unit"):
        effective_settings(project_root=project)


def test_the_v1_call_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = tmp_path / "data.csv"
    data.write_text("0,1\n1,2\n", encoding="utf-8")
    assert main([str(data), "-i", str(_file(tmp_path)), "-o", str(tmp_path / "out")]) == 64
    assert "No such" in capsys.readouterr().err
    assert sorted(path.name for path in tmp_path.iterdir()) == ["data.csv", "fitting_input.toml"]


FORMAT_READERS: Final[dict[str, str]] = {
    "prep/union.py": "tested above",
    "project/external_data.py": "tested above, manifest and target",
    "project/recipe_views.py": "tested above",
    "project/replay_artefact.py": "the data manifest, the model tested above",
    "project/settings.py": "tested above",
    "project/snapshots.py": "a uv.lock file",
}
"""Each module that parses TOML or YAML, and what it reads."""


def config_parsers(source: str) -> set[str]:
    """Find the TOML and YAML parsers a module imports.

    Args:
        source (str): The module.

    Returns:
        set[str]: The top-level names of the parsers.
    """
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names |= {alias.name.partition(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module is not None:
            names.add(node.module.partition(".")[0])
    return names & {"tomllib", "tomli", "toml", "tomlkit", "yaml", "ruamel"}


@pytest.mark.structural
def test_no_module_reads_toml_or_yaml_that_is_not_listed_here() -> None:
    """A new reader fails until it is listed, so that a v1 file is tried on it too."""
    found = {
        path.relative_to(SRC).as_posix(): config_parsers(path.read_text(encoding="utf-8"))
        for path in SRC.rglob("*.py")
    }
    assert {name for name, used in found.items() if used} == set(FORMAT_READERS)
    assert set().union(*found.values()) == {"tomllib"}, "v1 also read YAML files; 2.0 does not"


@pytest.mark.structural
@pytest.mark.parametrize(
    ("source", "found"),
    [
        ("import tomllib", {"tomllib"}),
        ("from yaml import safe_load", {"yaml"}),
        ("def f() -> None:\n    import ruamel.yaml", {"ruamel"}),
        ("from .toml import x", set()),
        ("import json", set()),
    ],
)
def test_a_planted_parser_is_found(source: str, found: set[str]) -> None:
    assert config_parsers(source) == found
