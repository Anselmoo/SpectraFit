"""Every step is a command of its unit's group, its options are the step's fields.

The in-tree commands come from the generated manifest; `build_cli` makes the same commands for
any step classes, so a planted step is a command without a hand edit. An option is text when
the field's schema is a string (a type alias followed through ``$defs``), else JSON or
``@file``; the step model validates the result.
"""

import builtins
import io
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Annotated, ClassVar, Literal, assert_never, override

import pytest
import typer
from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints

from spectrafit.cli import _adapter, app, build_cli, main, run_cli
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli._adapter import _manifest_resolver, cli_from_entries
from spectrafit.cli._commands import (
    COMMAND_ALIASES,
    MAX_OPTION_FILE_BYTES,
    CommandEntry,
    OptionEntry,
    command_entry,
)
from spectrafit.cli._manifest import MANIFEST
from spectrafit.reading.columns import MAX_TABLE_BYTES
from spectrafit.steps import _REGISTRY, UNITS, Door, FetchDocument, Step, Unit, registered_steps
from spectrafit.steps.options import kind_of_schema

type Label = Annotated[str, StringConstraints(min_length=1)]


class _Inner(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    weight: float


class _Seen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str
    inner: _Inner
    count: int
    door: Door


class _Plant(Step):
    unit: ClassVar[Unit] = "model"
    kind: ClassVar[str] = "planted_command"
    summary: ClassVar[str] = "Echo the options."
    output_model: ClassVar[type[BaseModel]] = _Seen

    label: Label
    inner: _Inner
    count: int = Field(default=2, ge=1)

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _Seen:
        return _Seen(label=self.label, inner=self.inner, count=self.count, door=door)


def _run(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str, str]:
    code = run_cli(build_cli([_Plant]), ["model", "planted-command", *args])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_the_manifest_lists_every_registered_step() -> None:
    assert tuple(command_entry(step_cls) for step_cls in registered_steps()) == MANIFEST


def test_every_step_has_its_command_with_one_option_per_field(
    capsys: pytest.CaptureFixture[str],
) -> None:
    for step_cls in registered_steps():
        command = step_cls.kind.replace("_", "-")
        code = run_cli(app, [step_cls.unit, command, "--help"])
        out = capsys.readouterr().out
        assert code == codes.OK, step_cls.kind
        options = {
            line.split()[0].removeprefix("--").replace("-", "_")
            for line in out.splitlines()
            if line.startswith("  --")
        }
        own = {"json", "help", "yes", "project", "dry_run"}  # the door adds these
        if step_cls.kind == "fit":
            own.add("no_start_check")  # a choice of the door, no part of the stored step
        assert own - options <= {"yes", "project", "dry_run"}, step_cls.kind
        assert options - own == set(step_cls.model_fields), step_cls.kind
        assert "json" in options


def test_sf_lists_exactly_the_unit_groups_and_the_aliases(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert run_cli(app, ["--help"]) == codes.OK
    out = capsys.readouterr().out
    listed = [
        line.split()[0]
        for line in out.split("Commands:\n")[1].splitlines()
        if line.startswith("  ") and not line.startswith("   ")
    ]
    assert sorted(listed) == sorted({*UNITS, *COMMAND_ALIASES})
    assert set(COMMAND_ALIASES) == {
        "recipe",
        "claim",
        "verify",
        "watch",
        "worker",
        "mcp",
        "config",
    }


def test_every_step_alias_names_a_registered_step() -> None:
    kinds = {step_cls.kind for step_cls in registered_steps()}
    for word, aliases in COMMAND_ALIASES.items():
        if aliases is None:
            continue
        targets = [aliases] if isinstance(aliases, str) else list(aliases.values())
        assert set(targets) <= kinds, word


def test_sf_claim_list_is_the_list_claims_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert run_cli(app, ["claim", "list", "--help"]) == codes.OK
    assert "--json" in capsys.readouterr().out


def test_sf_worker_refuses_a_missing_manifest_with_bad_input_data(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SPECTRAFIT_RUN_MANIFEST", raising=False)
    previous = signal.getsignal(signal.SIGTERM)
    try:
        code = run_cli(app, ["worker"])
    finally:
        signal.signal(signal.SIGTERM, previous)
    captured = capsys.readouterr()
    assert (code, captured.out) == (codes.DATA, "")
    assert "SPECTRAFIT_RUN_MANIFEST" in captured.err
    assert captured.err.count("\n") == 1


@pytest.mark.parametrize("returned", [0, 78])
def test_sf_mcp_runs_the_server_module_and_passes_its_code_through(
    monkeypatch: pytest.MonkeyPatch, returned: int
) -> None:
    started: list[list[str]] = []

    def call(argv: list[str]) -> int:
        started.append(argv)
        return returned

    monkeypatch.setattr(subprocess, "call", call)
    code = run_cli(app, ["mcp", "--project", "somewhere", "--units", "fit,prep"])
    assert code == returned
    assert started == [
        [
            sys.executable,
            "-P",
            "-m",
            "spectrafit.mcp",
            "--project=somewhere",
            "--units=fit,prep",
        ]
    ]


def test_the_option_kinds_follow_the_schema() -> None:
    entry = command_entry(_Plant)
    assert entry.options == (
        OptionEntry(field="label", flag="--label", kind="text", required=True),
        OptionEntry(field="inner", flag="--inner", kind="json", required=True),
        OptionEntry(field="count", flag="--count", kind="json", required=False, default="2"),
    )
    assert (entry.unit, entry.command, entry.module, entry.class_name) == (
        "model",
        "planted-command",
        __name__,
        "_Plant",
    )


@pytest.mark.parametrize(
    ("schema", "definitions", "expected"),
    [
        ({"type": "string"}, None, "text"),
        ({"type": "integer"}, None, "json"),
        ({"$ref": "#/$defs/A"}, {"A": {"$ref": "#/$defs/B"}, "B": {"type": "string"}}, "text"),
        ({"$ref": "#/$defs/A"}, {"A": {"$ref": "#/$defs/A"}}, "json"),
        ({"$ref": "#/$defs/A"}, None, "json"),
        ({"$ref": "other.json#/A"}, {"A": {"type": "string"}}, "json"),
        (None, None, "json"),
    ],
    ids=["string", "integer", "alias-chain", "cycle", "no-defs", "remote-ref", "missing"],
)
def test_the_option_kind_of_a_schema(
    schema: dict[str, object] | None, definitions: dict[str, object] | None, expected: str
) -> None:
    assert (
        kind_of_schema(json.loads(json.dumps(schema)), json.loads(json.dumps(definitions)))
        == expected
    )


def test_a_new_step_is_a_command(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, out, err = _run(capsys, "--label", "123", "--inner", '{"weight": 1.5}', "--json")
    assert (code, err) == (codes.OK, "")
    assert _Seen.model_validate_json(out) == _Seen(
        label="123", inner=_Inner(weight=1.5), count=2, door="cli"
    )


def test_an_option_takes_its_json_from_a_file(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    path = tmp_path / "inner.json"
    path.write_text('{"weight": 0.25}', encoding="utf-8")
    code, out, _ = _run(capsys, "--label", "x", "--inner", f"@{path}", "--count", "3", "--json")
    assert code == codes.OK
    assert _Seen.model_validate_json(out).inner.weight == 0.25
    assert _Seen.model_validate_json(out).count == 3


type Unreadable = Literal["missing", "not-utf8"]


def _unreadable(tmp_path: Path, case: Unreadable) -> Path:
    """Return a path after ``@`` that cannot be read as UTF-8 text.

    Args:
        tmp_path (Path): A fresh folder.
        case (Unreadable): Which way the file cannot be read.

    Returns:
        Path: The path, named ``gone.json`` in every case.
    """
    path = tmp_path / "gone.json"
    match case:
        case "missing":
            pass
        case "not-utf8":
            path.write_bytes(b'{"weight": "\xff"}')
        case _:
            assert_never(case)
    return path


@pytest.mark.parametrize(
    ("case", "expected"),
    [("missing", codes.NOT_FOUND), ("not-utf8", codes.DATA)],
)
def test_a_json_file_that_is_missing_or_unreadable_exits_with_its_code_and_names_only_the_file(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, case: Unreadable, expected: int
) -> None:
    path = _unreadable(tmp_path, case)
    code, out, err = _run(capsys, "--label", "x", "--inner", f"@{path}")
    assert (code, out) == (expected, "")
    assert err == (
        "the file 'gone.json' of --inner cannot be read. "
        "Next step: name a readable UTF-8 JSON file after --inner @.\n"
    )
    assert str(tmp_path) not in err


type NotRegular = Literal["folder", "fifo", "device"]


def _not_regular(tmp_path: Path, case: NotRegular) -> Path:
    """Return a path after ``@`` that names something other than a regular file.

    Args:
        tmp_path (Path): A fresh folder.
        case (NotRegular): A folder, a named pipe with no writer, or the device that never ends.

    Returns:
        Path: The path.
    """
    match case:
        case "folder":
            path = tmp_path / "folder.json"
            path.mkdir()
            return path
        case "fifo":
            path = tmp_path / "pipe.json"
            os.mkfifo(path)
            return path
        case "device":
            return Path("/dev/zero")
        case _:
            assert_never(case)


@pytest.mark.parametrize("case", ["folder", "fifo", "device"])
def test_a_json_file_that_is_not_a_regular_file_is_refused_without_reading_it(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, case: NotRegular
) -> None:
    path = _not_regular(tmp_path, case)
    code, out, err = _run(capsys, "--label", "x", "--inner", f"@{path}")
    assert (code, out) == (codes.DATA, "")
    assert err == (
        f"the file '{path.name}' of --inner is not a regular file. "
        "Next step: name a regular JSON file after --inner @.\n"
    )


def test_a_json_file_over_the_size_cap_is_refused_without_reading_it(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    path = tmp_path / "huge.json"
    with path.open("wb") as stream:
        stream.truncate(MAX_OPTION_FILE_BYTES + 1)
    code, out, err = _run(capsys, "--label", "x", "--inner", f"@{path}")
    assert (code, out) == (codes.DATA, "")
    assert err == (
        "the file 'huge.json' of --inner is larger than 64 MiB. "
        "Next step: name a JSON file of at most 64 MiB after --inner @.\n"
    )


def test_a_json_file_that_grows_over_the_cap_while_it_is_read_is_refused(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "growing.json"
    with path.open("wb") as stream:
        stream.truncate(MAX_OPTION_FILE_BYTES + 1)
    real_fstat = os.fstat

    def before_it_grew(descriptor: int) -> os.stat_result:
        info = real_fstat(descriptor)
        fields = list(info[:10])
        fields[6] = 2
        return os.stat_result(fields)

    monkeypatch.setattr(os, "fstat", before_it_grew)
    code, out, err = _run(capsys, "--label", "x", "--inner", f"@{path}")
    assert (code, out) == (codes.DATA, "")
    assert err == (
        "the file 'growing.json' of --inner is larger than 64 MiB. "
        "Next step: name a JSON file of at most 64 MiB after --inner @.\n"
    )


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="root reads files without permission, and Windows has no such modes",
)
def test_a_json_file_without_read_permission_is_bad_input_data(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    path = tmp_path / "locked.json"
    path.write_text("{}", encoding="utf-8")
    path.chmod(0)
    code, out, err = _run(capsys, "--label", "x", "--inner", f"@{path}")
    assert (code, out) == (codes.DATA, "")
    assert err == (
        "the file 'locked.json' of --inner cannot be read. "
        "Next step: name a readable UTF-8 JSON file after --inner @.\n"
    )


def test_a_json_file_the_system_refuses_to_open_is_bad_input_data(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "refused.json"
    path.write_text("{}", encoding="utf-8")
    real_open = os.open

    def refuse(name: str, flags: int, mode: int = 0o777) -> int:
        if name == str(path):
            raise PermissionError(13, "Permission denied", name)
        return real_open(name, flags, mode)

    monkeypatch.setattr(os, "open", refuse)
    code, out, err = _run(capsys, "--label", "x", "--inner", f"@{path}")
    assert (code, out) == (codes.DATA, "")
    assert err == (
        "the file 'refused.json' of --inner cannot be read. "
        "Next step: name a readable UTF-8 JSON file after --inner @.\n"
    )


def test_a_json_file_at_the_size_cap_is_read(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    path = tmp_path / "padded.json"
    body = b'{"weight": 0.75}'
    path.write_bytes(body + b" " * (MAX_OPTION_FILE_BYTES - len(body)))
    code, out, _ = _run(capsys, "--label", "x", "--inner", f"@{path}", "--json")
    assert code == codes.OK
    assert _Seen.model_validate_json(out).inner.weight == 0.75


def test_the_option_file_cap_is_the_table_cap_of_the_read_unit() -> None:
    assert MAX_OPTION_FILE_BYTES == MAX_TABLE_BYTES


def test_a_json_file_is_read_as_utf_8_whatever_the_locale(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "inner.json"
    path.write_text('{"weight": 0.5}', encoding="utf-8")
    encodings: list[str | None] = []
    real_open = builtins.open

    def spy(file: int, *, encoding: str | None = None, closefd: bool = True) -> io.TextIOWrapper:
        encodings.append(encoding)
        return real_open(file, encoding=encoding, closefd=closefd)

    monkeypatch.setattr(_adapter, "open", spy, raising=False)
    code, _, _ = _run(capsys, "--label", "x", "--inner", f"@{path}")
    assert code == codes.OK
    assert encodings == ["utf-8"]


@pytest.mark.parametrize(
    ("args", "fragment"),
    [
        (("--label", "x", "--inner", "{weight"), "--inner is not JSON"),
        (("--label", "x", "--inner", '{"weight": "heavy"}'), "the input has 1 error: inner.weight"),
        (("--label", "", "--inner", '{"weight": 1}'), "the input has 1 error: label"),
        (
            ("--label", "x", "--inner", '{"weight": 1}', "--count", "0"),
            "the input has 1 error: count",
        ),
        (("--label", "x"), "the input has 1 error: inner: a value is required (add the field)"),
    ],
    ids=["bad-json", "bad-field", "empty-text", "bound", "missing-required"],
)
def test_bad_options_are_usage_errors(
    capsys: pytest.CaptureFixture[str], args: tuple[str, ...], fragment: str
) -> None:
    code, out, err = _run(capsys, *args)
    assert (code, out) == (codes.USAGE, "")
    assert err.startswith(("Usage error: ", "the input has "))
    assert fragment in err
    assert err.count("\n") == 1


def test_a_field_cannot_take_the_output_flag() -> None:
    with pytest.warns(UserWarning, match="shadows an attribute"):

        class _Clash(Step):
            unit: ClassVar[Unit] = "model"
            kind: ClassVar[str] = "clash"
            summary: ClassVar[str] = "Clash."
            output_model: ClassVar[type[BaseModel]] = _Seen

            json: int = 1  # ty: ignore[incompatible-attribute-override]  the planted clash

    with pytest.raises(ValueError, match="would be the door option --json"):
        command_entry(_Clash)


def test_a_stale_manifest_entry_is_an_internal_error(capsys: pytest.CaptureFixture[str]) -> None:
    real = command_entry(_Plant)
    stale = CommandEntry.model_validate({**real.model_dump(), "kind": "renamed"})
    cli = cli_from_entries([(stale, _manifest_resolver(stale))])
    code = run_cli(cli, ["model", "planted-command", "--label", "x", "--inner", "{}"])
    assert code == codes.INTERNAL
    assert capsys.readouterr().err.startswith("Internal error (TypeError).")


def test_a_manifest_entry_imports_its_step_when_it_runs(
    capsys: pytest.CaptureFixture[str],
) -> None:
    entry = command_entry(_Plant)
    cli = cli_from_entries([(entry, _manifest_resolver(entry))])
    args = ["model", "planted-command", "--label", "x", "--inner", '{"weight": 2}', "--json"]
    assert run_cli(cli, args) == codes.OK
    assert _Seen.model_validate_json(capsys.readouterr().out).door == "cli"


SF_HELP = """\
Usage: sf [OPTIONS] COMMAND [ARGS]...

  SpectraFit 2: spectrum fitting with verified numbers. One group per unit.

  From a data file to a report with its plot, in this order:
    sf project init, sf read read, sf fit fit, sf project commit,
    sf report write-report

Options:
  --debug    Show the traceback of a failure before its line.
  --version  Print the versions of SpectraFit and spectrafit-core.
  --help     Show this message and exit.

Commands:
  verify   Verify the generated signals of the bound project, not a...
  watch    Watch a folder of the bound project: each new file that stayed...
  worker   Run one shard of a batch.
  mcp      Serve the MCP server over stdio, as `python -m spectrafit.mcp`...
  read     The steps of the read unit.
  prepare  The steps of the prepare unit.
  model    The steps of the model unit.
  fit      The steps of the fit unit.
  assess   The steps of the assess unit.
  show     The steps of the show unit.
  report   The steps of the report unit.
  project  The steps of the project unit.
  recipe   The recipe commands.
  claim    The claim commands.
  config   The effective settings.
"""

BUILD_REPORT_HELP = """\
Usage: sf report build-report [OPTIONS]

  Build the report of a fit: values, sigmas, statistics, warnings and
  provenance, the same content from every door. Give one of: target, the id of
  a fit result; source, the id of a stored signal, with a model; or request,
  with the numbers themselves.

Options:
  --request <str>     JSON, or @file; optional
  --source <str>      JSON, or @file: the name or id of a stored signal;
                      optional
  --target <str>      JSON, or @file; optional
  --model <str>       JSON, or @file; optional
  --settings <str>    JSON, or @file; optional
  --title <str>       text  [required]
  --units <str>       JSON, or @file; optional
  --validation <str>  JSON, or @file; optional
  --json              print the output model as JSON
  --project <str>     the project folder; else SPECTRAFIT_PROJECT
  --help              Show this message and exit.
"""


@pytest.mark.parametrize(
    ("args", "expected"),
    [(["--help"], SF_HELP), (["report", "build-report", "--help"], BUILD_REPORT_HELP)],
    ids=["sf", "build-report"],
)
def test_the_help_text_is_plain_and_exact(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    args: list[str],
    expected: str,
) -> None:
    monkeypatch.setenv("COLUMNS", "80")
    assert main(args) == codes.OK
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == (expected, "")


def test_main_returns_the_exit_code(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == codes.USAGE
    assert capsys.readouterr().err.startswith("Usage: sf [OPTIONS]")
    assert main(["report", "build-report", "--title", "x"]) == codes.USAGE
    assert "give exactly one of request, source and target" in capsys.readouterr().err


def test_a_manifest_entry_naming_no_class_is_an_internal_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    real = command_entry(_Plant)
    gone = CommandEntry.model_validate({**real.model_dump(), "class_name": "_Gone"})
    cli = cli_from_entries([(gone, _manifest_resolver(gone))])
    code = run_cli(cli, ["model", "planted-command", "--label", "x", "--inner", "{}"])
    assert code == codes.INTERNAL
    assert capsys.readouterr().err.startswith("Internal error (TypeError).")


REPORT_HELP = """\
Usage: sf report [OPTIONS] COMMAND [ARGS]...

  The steps of the report unit.

Options:
  --help  Show this message and exit.

Commands:
  build-report        Build the report of a fit: values, sigmas,...
  close-report        Close the report of a committed fit of the bound...
  export-longhand     Export a committed result of the bound project as a...
  save-synthetic      Generate a seeded synthetic signal from its spec...
  simulate            Generate the seeded synthetic signal a spec...
  synthetic-scenario  Generate one seeded replicate of a coverage...
  verify              Verify the generated signals of the bound project,...
  write-report        Write the report of a stored fit with its plot into...
"""


def _fresh_app() -> typer.Typer:
    """Build the in-tree application inside the test, as the `sf` module does at import.

    Returns:
        typer.Typer: The application of the manifest's commands.
    """
    return cli_from_entries((entry, _manifest_resolver(entry)) for entry in MANIFEST)


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["--help"], SF_HELP),
        (["report", "--help"], REPORT_HELP),
        (["report", "build-report", "--help"], BUILD_REPORT_HELP),
    ],
    ids=["sf", "report", "build-report"],
)
def test_an_application_built_from_the_manifest_has_the_exact_help(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    args: list[str],
    expected: str,
) -> None:
    monkeypatch.setenv("COLUMNS", "80")
    assert run_cli(_fresh_app(), args) == codes.OK
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == (expected, "")


def test_sf_without_arguments_shows_its_help_on_standard_error(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("COLUMNS", "80")
    assert run_cli(_fresh_app(), []) == codes.USAGE
    captured = capsys.readouterr()
    assert (captured.out, captured.err.rstrip("\n")) == ("", SF_HELP.rstrip("\n"))


def test_run_cli_without_arguments_reads_the_command_line(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("COLUMNS", "80")
    monkeypatch.setattr("sys.argv", ["sf", "report", "--help"])
    assert run_cli(_fresh_app()) == codes.OK
    assert capsys.readouterr().out == REPORT_HELP


@pytest.mark.parametrize(
    ("value", "line"),
    [
        (
            "{weight",
            (
                "Usage error: Invalid value: --inner is not JSON: value: Invalid JSON: key must "
                "be a string at line 1 column 2\n"
            ),
        ),
        (
            '{"weight": "heavy"}',
            (
                "the input has 1 error: inner.weight: Input should be a valid number "
                "(write a value of the expected type). "
                "Next step: fix every path listed, then run it again.\n"
            ),
        ),
    ],
    ids=["bad-json", "bad-field"],
)
def test_a_usage_error_names_what_is_wrong_with_the_value(
    capsys: pytest.CaptureFixture[str], value: str, line: str
) -> None:
    code, out, err = _run(capsys, "--label", "x", "--inner", value)
    assert (code, out, err) == (codes.USAGE, "", line)


def test_a_stale_manifest_entry_names_the_class_and_the_kind() -> None:
    real = command_entry(_Plant)
    stale = CommandEntry.model_validate({**real.model_dump(), "kind": "renamed"})
    with pytest.raises(TypeError, match=rf"^_Plant in {__name__} is not the step renamed$"):
        _manifest_resolver(stale)()


def _drop_properties(schema: dict[str, JsonValue]) -> None:
    """Remove the properties of a JSON schema, as a hand-written schema may.

    Args:
        schema (dict[str, JsonValue]): The schema Pydantic made.
    """
    schema.pop("properties", None)


class _NoProperties(Step):
    model_config = ConfigDict(frozen=True, extra="forbid", json_schema_extra=_drop_properties)

    unit: ClassVar[Unit] = "model"
    kind: ClassVar[str] = "no_properties"
    summary: ClassVar[str] = "A step whose schema lists no properties."
    output_model: ClassVar[type[BaseModel]] = _Inner

    weight: float

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _Inner:
        return _Inner(weight=self.weight)


def test_a_schema_without_properties_gives_json_options() -> None:
    assert "properties" not in _NoProperties.model_json_schema()
    assert command_entry(_NoProperties).options == (
        OptionEntry(field="weight", flag="--weight", kind="json", required=True),
    )


def test_main_runs_a_registered_step_that_the_manifest_does_not_list(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(_REGISTRY, _Plant.kind, _Plant)
    assert _Plant.kind not in {entry.kind for entry in MANIFEST}
    args = ["model", "planted-command", "--label", "x", "--inner", '{"weight": 1}', "--json"]
    assert main(args) == codes.OK
    captured = capsys.readouterr()
    assert captured.err == ""
    assert _Seen.model_validate_json(captured.out) == _Seen(
        label="x", inner=_Inner(weight=1.0), count=2, door="cli"
    )


def test_main_still_refuses_a_command_that_no_step_registers(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["model", "no-such-command"]) == codes.USAGE
    captured = capsys.readouterr()
    assert (captured.out, captured.err.splitlines()[-1]) == (
        "",
        "Usage error: No such command 'no-such-command'.",
    )


def test_an_operation_step_says_in_its_output_line_that_nothing_was_stored(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert command_entry(_Plant).view_only is False
    code, out, err = _run(capsys, "--label", "x", "--inner", '{"weight": 1}')
    assert (code, err) == (codes.OK, "")
    assert out == (
        "model planted-command: dry run (_Seen), nothing was stored; add --json for the output\n"
    )


def test_the_manifest_carries_the_effect_of_each_step() -> None:
    effects = {entry.kind: entry.view_only for entry in MANIFEST}
    assert effects == {step_cls.kind: step_cls.view_only for step_cls in registered_steps()}
    assert effects["build_report"] is True


def test_main_reaches_a_run_time_command_named_without_options(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(_REGISTRY, _Plant.kind, _Plant)
    assert main(["model", "planted-command"]) == codes.USAGE
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "the input has 2 errors: label: a value is required" in captured.err


def test_a_run_time_step_is_a_command_behind_debug_too(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(_REGISTRY, _Plant.kind, _Plant)
    args = ["model", "planted-command", "--label", "x", "--inner", '{"weight": 2}', "--json"]
    assert main(["--debug", *args]) == codes.OK
    captured = capsys.readouterr()
    assert _Seen.model_validate_json(captured.out).label == "x"
    assert captured.err == ""
