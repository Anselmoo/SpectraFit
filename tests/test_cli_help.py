"""Every `sf <group> --help` fits one screen of 24 x 80."""

import importlib
import json
import shlex
from typing import Final

import pytest
import typer
from pydantic import TypeAdapter
from pydantic_core import to_jsonable_python
from typer.testing import CliRunner

from spectrafit.cli import app
from spectrafit.cli._adapter import MOST_LISTED_COMMANDS, SCREEN_LINES, cli_from_entries
from spectrafit.cli._commands import CommandEntry
from spectrafit.cli._exit_codes import OK
from spectrafit.cli._manifest import MANIFEST
from spectrafit.model.components import FitModel
from spectrafit.prep.mask import MaskMethod
from spectrafit.reading.columns import ColumnsOptions
from spectrafit.steps import UNITS, Step

SCREEN_COLUMNS: Final = 80


def _groups() -> list[str]:
    """Name every command group of the application: the units and the alias groups.

    Returns:
        list[str]: The names, sorted.
    """
    commands = typer.main.get_group(app).commands
    return sorted(name for name, command in commands.items() if hasattr(command, "commands"))


def _help(application: typer.Typer, *args: str) -> str:
    """Render a help at 80 columns with Typer's test runner.

    Args:
        application (typer.Typer): The application.
        *args (str): The words before ``--help``.

    Returns:
        str: The help text.
    """
    result = CliRunner().invoke(application, [*args, "--help"], env={"COLUMNS": "80"})
    assert result.exit_code == OK, result.output
    return result.output


def _fits(text: str) -> tuple[int, int]:
    lines = text.rstrip("\n").splitlines()
    return len(lines), max(len(line) for line in lines)


def test_the_groups_are_the_units_and_the_alias_groups() -> None:
    assert _groups() == sorted({*UNITS, "recipe", "claim", "config"})


@pytest.mark.parametrize("group", _groups())
def test_every_group_help_fits_one_screen(group: str) -> None:
    lines, width = _fits(_help(app, group))
    assert lines <= SCREEN_LINES
    assert width <= SCREEN_COLUMNS


@pytest.mark.parametrize("group", _groups())
def test_every_group_help_names_every_command(group: str) -> None:
    words = _help(app, group).split()
    commands = typer.main.get_group(app).commands[group]
    for name in getattr(commands, "commands"):  # noqa: B009  a group, checked by `_groups`
        assert name in words


def _planted(count: int, *, extra_on_last: bool = False) -> typer.Typer:
    """Build an application whose `assess` group has `count` commands.

    Args:
        count (int): The number of commands.
        extra_on_last (bool): Mark the last one as needing the `hdf5` extra.

    Returns:
        typer.Typer: The application.
    """

    def never() -> type[Step]:
        pytest.fail("a help imports no step")

    entries = [
        CommandEntry(
            unit="assess",
            kind=f"planted_{index:02d}",
            command=f"planted-{index:02d}",
            summary="A planted command.",
            module="planted",
            class_name="Planted",
            options=(),
            view_only=True,
            requires_extra="hdf5" if extra_on_last and index == count - 1 else None,
        )
        for index in range(count)
    ]
    return cli_from_entries((entry, never) for entry in entries)


@pytest.mark.parametrize(
    ("count", "summaries"),
    [
        (MOST_LISTED_COMMANDS - 1, True),
        (MOST_LISTED_COMMANDS, True),
        (MOST_LISTED_COMMANDS + 1, False),
    ],
)
def test_a_group_lists_summaries_as_long_as_they_fit(count: int, *, summaries: bool) -> None:
    text = _help(_planted(count), "assess")
    assert ("A planted command." in text) is summaries
    assert _fits(text)[0] <= SCREEN_LINES
    assert f"planted-{count - 1:02d}" in text


def test_a_command_of_a_compact_list_keeps_its_extra_mark_and_its_help() -> None:
    application = _planted(MOST_LISTED_COMMANDS + 1, extra_on_last=True)
    last = f"planted-{MOST_LISTED_COMMANDS:02d}"
    assert f"{last} [needs the hdf5 extra]" in _help(application, "assess")
    assert "A planted command." in _help(application, "assess", last)


def test_the_longest_command_name_fits_its_column() -> None:
    assert max(len(entry.command) for entry in MANIFEST) < 24


@pytest.mark.parametrize(
    ("command", "option", "accepts"),
    [
        ("fit fit", "--model", TypeAdapter(FitModel)),
        ("fit joint", "--model", TypeAdapter(FitModel)),
        ("prepare mask", "--methods", TypeAdapter(tuple[MaskMethod, ...])),
        ("read read", "--options", TypeAdapter(ColumnsOptions)),
    ],
)
def test_the_json_example_of_an_option_can_be_copied_from_the_help(
    command: str, option: str, accepts: TypeAdapter[object]
) -> None:
    """What the help shows, line breaks included, is one shell word the field accepts."""
    shown = _help(app, *command.split())
    example = shown[shown.index(f"  {option} <str>") :].partition("Example: ")[2]
    (value,) = shlex.split(example[: example.index("'", 1) + 1])
    assert accepts.validate_json(value)


def test_the_help_of_report_verify_says_that_it_checks_no_report_folder() -> None:
    assert "not a report folder" in " ".join(_help(app, "report", "verify").split())


@pytest.mark.parametrize(
    ("command", "shown"),
    [
        ("report write-report", "--folder <str> text; default: report"),
        ("report write-report", "--title <str> text; optional"),
        ("fit fit", '"iteration_limit": 200'),
        ("report export-longhand", "--redacted <str> JSON, or @file; default: false"),
        ("prepare smooth", "--short-run <str> text; default: copy_unsmoothed"),
    ],
)
def test_the_help_names_the_default_of_an_option(command: str, shown: str) -> None:
    assert shown in " ".join(_help(app, *command.split()).split())


def test_every_default_in_the_help_is_the_one_the_step_takes() -> None:
    """The text of the table, read back as the command line reads it, gives the default again."""
    compared = 0
    for entry in MANIFEST:
        step_cls = getattr(importlib.import_module(entry.module), entry.class_name)
        for option in entry.options:
            field = step_cls.model_fields[option.field]
            if option.required:
                assert option.default == ""
                continue
            default = to_jsonable_python(field.get_default(call_default_factory=True))
            if option.default == "":
                assert default in (None, "", [])
                continue
            read = option.default if option.kind == "text" else json.loads(option.default)
            assert read == default
            compared += 1
    assert compared > 20
