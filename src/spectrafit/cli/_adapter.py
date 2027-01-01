"""The only module that imports Typer: the `sf` command line, generated from steps.

The door holds no logic. Each command is one registered step: its options are the step's fields plus
the door's own (`DOOR_FLAGS`), its body validates them into the step model, binds the project of
``--project`` (else `SPECTRAFIT_PROJECT`, else none) and reaches the step only through the library
runner of `spectrafit.project.operations` with ``door="cli"``, then writes the output, ``--json`` as
the output model's JSON; without it, one porcelain line, and for a fit or a report each parameter
and derived quantity with its sigma or the reason it has none. A view runs. A writing step (an
`operation` or `files` effect) runs its dry run; bound and without ``--dry-run`` it then commits as
origin ``human`` after a yes on a terminal or ``--yes``. Unbound and without ``--yes`` an
operation stays a dry run that stores nothing; a commit asked for with ``--yes`` refuses, and so
does a `files` step already at its dry run (78). `sf project init` and `sf project show` are the two
lifecycle commands that are no step. Errors become one line on standard error, no traceback, and an
exit code from the one table in `spectrafit.cli._exit_codes`. Typer runs with
``standalone_mode=False``, so this module, not Typer, decides every code.

The console script `sf` is `main`, which runs `app` through `run_cli`. The in-tree commands come
from the generated table `spectrafit.cli._manifest`, so `sf --help`
imports no unit module; a command imports its step's module only when it runs. `build_cli`
makes the same commands for any step classes at run time.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import os
import re
import shlex
import stat
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextvars import ContextVar
from io import TextIOWrapper
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Final

import typer
from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError
from typer import BadParameter
from typer._click.exceptions import NoArgsIsHelpError, UsageError

from spectrafit.cli._commands import (
    COMMAND_ALIASES,
    DRY_RUN_FLAG,
    FILE_PREFIX,
    JSON_OUTPUT_FLAG,
    MAX_OPTION_FILE_BYTES,
    NO_START_CHECK_FLAG,
    OPTION_EXAMPLES,
    PROJECT_FLAG,
    YES_FLAG,
    CommandEntry,
    OptionEntry,
    command_entry,
)
from spectrafit.cli._exit_codes import (
    ABORTED,
    DATA,
    INTERRUPTED,
    OK,
    USAGE,
    exit_code_of_class,
)
from spectrafit.cli._manifest import MANIFEST
from spectrafit.cli._theme import NAMED_ROOT, SETTINGS_ROOT, paint
from spectrafit.errors import (
    OutputWriteError,
    SpectraFitError,
    describe,
    raised_in_validation,
    shorten,
    spec_error,
    terminal_line,
    terminal_text,
    terminal_traceback,
    warnings_on_stderr,
)
from spectrafit.schema.strict_json import strict_json
from spectrafit.steps import UNITS, Step, TextView, VerdictView, registered_steps

if TYPE_CHECKING:
    from spectrafit.assess.audit import ConsistencyAudit, NoteKind
    from spectrafit.fitting.seed import SeedProposal
    from spectrafit.fitting.types import FitResult, JointFitResult
    from spectrafit.prep.mask import MaskReport
    from spectrafit.prep.merge import MergeReport
    from spectrafit.project.collection_steps import ProjectCollections
    from spectrafit.project.dataset_revisions import DatasetRevisions
    from spectrafit.project.document_index import DocumentSearch
    from spectrafit.project.labels import LabelledSignal
    from spectrafit.project.operations import CommitOutcome
    from spectrafit.project.session import ProjectSession
    from spectrafit.project.staleness import RunStates
    from spectrafit.project.tiers import PreparedSignal
    from spectrafit.project.watch import TickReport, WaitingFile
    from spectrafit.report.longhand.export import LonghandText
    from spectrafit.report.model import ReportWarning
    from spectrafit.steps.files import PlanWarning
    from spectrafit.steps.paths import PathPolicy

PROGRAM: Final = "sf"
"""The console script's name."""

type StepResolver = Callable[[], type[Step]]
"""Returns the step class of a command; called only when the command runs."""

type OptionValue = str | bool | None
"""What Typer passes for an option: the text of a field option, a switch such as ``--json``."""

_JSON_PARAMETER: Final = "json"
_PROJECT_PARAMETER: Final = "project"
_SOURCES_PARAMETER: Final = "sources"
_DRY_RUN_PARAMETER: Final = "dry_run"
_YES_PARAMETER: Final = "yes"
_NO_START_CHECK_PARAMETER: Final = "no_start_check"
_ID_RUN: Final = re.compile(r"(?=[0-9]*[a-f])[0-9a-f]{12,}|[0-9A-HJKMNP-TV-Z]{26}")
"""A digest, its start or a ULID, also inside a file name, where the plain output hides it."""
_HIDDEN: Final = "…"
"""What stands for an id in a file name."""
_FEWEST_COMPARED: Final = 2
"""The fewest runs between which an audit can find a break."""
_YES_ANSWERS: Final = frozenset({"y", "yes"})
"""The answers to the commit question that approve it; anything else declines."""


class ConfirmationNeededError(SpectraFitError):
    """A commit off a terminal was not approved ahead with ``--yes``."""


HELP_FLAG: Final = "--help"
"""The option that prints a command's or a group's help."""

SCREEN_LINES: Final = 24
"""The lines of one screen (24 x 80)."""
_LINES_BESIDE_THE_LIST: Final = 8
"""Lines of a group's help beside one line per command: usage, the group's text, the options
and the heading of the list, with the blank lines between them."""
MOST_LISTED_COMMANDS: Final = SCREEN_LINES - _LINES_BESIDE_THE_LIST
"""The most commands a group lists with one summary line each."""
_COLUMNS: Final = 3
"""Names per line of a compact command list."""
_COLUMN_WIDTH: Final = 24
"""Width of a column; wider than the longest command name, and three fit in 80 columns."""

_GROUP_AND_COMMAND: Final = 2
"""The arguments that name a command: its unit group and the command."""
_NO_BLOCK: Final = getattr(os, "O_NONBLOCK", 0)
"""Opens a named pipe without waiting for a writer, so it can be refused unread."""
_JSON: TypeAdapter[JsonValue] = TypeAdapter(JsonValue)

_JSON_STARTS: Final = ("{", "[", '"', FILE_PREFIX)
"""How a value begins that is meant as JSON or as a file, not as a plain text."""
_LONGEST_FILE_NAME: Final = 1024
"""The most characters of a value that is still taken for a file name."""

DEBUG_FLAG: Final = "--debug"
"""The option before the command that shows the traceback of a failure."""
_DEBUG: Final[ContextVar[bool]] = ContextVar("spectrafit_cli_debug", default=False)
"""Whether the run of this context was started with `DEBUG_FLAG`."""

DebugOption = Annotated[
    bool, typer.Option(DEBUG_FLAG, help="Show the traceback of a failure before its line.")
]

VERSION_FLAG: Final = "--version"
"""The option before the command that prints the versions and ends the run."""
_CORE_DISTRIBUTION: Final = "spectrafit-core"


def _send(text: str) -> None:
    """Send a text to standard output as it is; only text made safe for a terminal goes here.

    A pipe or a file gets UTF-8 with the line ends of the text on every system. Python would use
    the system's encoding and line ends there, which on Windows cannot hold every character. A
    terminal keeps its encoding, and a character it does not have is shown as its escape.

    Args:
        text (str): The text with its line ends.

    Raises:
        OutputWriteError: Standard output cannot be written.
    """
    try:
        if not isinstance(sys.stdout, TextIOWrapper):
            sys.stdout.write(text)
        elif _shows_on_a_terminal():
            encoding = sys.stdout.encoding
            sys.stdout.write(text.encode(encoding, "backslashreplace").decode(encoding))
        else:
            sys.stdout.flush()
            sys.stdout.buffer.write(text.encode("utf-8", sys.stdout.errors or "strict"))
        sys.stdout.flush()
    except OSError as error:
        problem = "the output cannot be written to standard output"
        raise OutputWriteError(problem, "check the pipe or the disk the output goes to") from error


def _write(*lines: str) -> None:
    """Write lines to standard output; no character of them can steer the terminal.

    Args:
        *lines (str): The lines, without line ends. A line feed inside one is shown as its escape,
            so a text of a data file cannot begin a line of its own.
    """
    _send("".join(f"{terminal_line(line)}\n" for line in lines))


def _write_document(text: str) -> None:
    """Write a document whose bytes count, such as a recipe or a script, to standard output.

    Args:
        text (str): The document, without its last line end. A pipe or a file gets it unchanged;
            a terminal gets `terminal_text` of it.
    """
    _send((terminal_text(text) if _shows_on_a_terminal() else text) + "\n")


def _write_json(text: str) -> None:
    """Write a JSON text to standard output.

    Args:
        text (str): The JSON text. A pipe or a file gets it unchanged; for a terminal, each
            character that is not printable becomes its JSON escape, which means the same.
    """
    if _shows_on_a_terminal():
        text = "".join(c if c == "\n" or c.isprintable() else json.dumps(c)[1:-1] for c in text)
    _send(text + "\n")


def _shows_on_a_terminal() -> bool:
    """Say whether standard output is a terminal.

    Returns:
        bool: False also for a closed stream.
    """
    try:
        return bool(sys.stdout.isatty())
    except ValueError:
        return False


def _tell(*lines: str) -> None:
    """Write lines to standard error; no character of them can steer the terminal.

    Args:
        *lines (str): The lines, without line ends, as `_write` takes them.
    """
    sys.stderr.write("".join(f"{terminal_line(line)}\n" for line in lines))


def _read_json_file(flag: str, name: str) -> str:
    """Read the JSON text of an ``@file`` option value.

    Args:
        flag (str): The option's flag, for the message.
        name (str): The file name after ``@``.

    Returns:
        str: The file's text.

    Raises:
        ProjectPathError: The file does not exist: a named input not found (exit 66).
        ReadError: The file exists but cannot be read as UTF-8 text, is not a regular file
            (a folder, a named pipe, a device) or is larger than `MAX_OPTION_FILE_BYTES`: a
            reading failure is bad input data (exit 65). A pipe or a device is never read.
    """
    from spectrafit.project.paths import ProjectPathError  # noqa: PLC0415  only when a file is named
    from spectrafit.reading import ReadError  # noqa: PLC0415  only when a file is named

    shown = f"the file {shorten(Path(name).name)} of {flag}"
    problem = f"{shown} cannot be read"
    next_step = f"name a readable UTF-8 JSON file after {flag} @"
    try:
        descriptor = os.open(name, os.O_RDONLY | _NO_BLOCK)
    except FileNotFoundError as error:
        raise ProjectPathError(problem, next_step) from error
    except OSError as error:
        raise ReadError(problem, next_step) from error
    try:
        info = os.fstat(descriptor)
        regular = stat.S_ISREG(info.st_mode)
        refusal = _option_file_refusal(shown, flag, regular=regular, size=info.st_size)
        text = "" if refusal is not None else _read_descriptor(descriptor)
    except (OSError, UnicodeDecodeError) as error:
        raise ReadError(problem, next_step) from error
    finally:
        os.close(descriptor)
    if refusal is None:
        refusal = _option_file_refusal(shown, flag, regular=True, size=len(text))
    if refusal is not None:
        raise ReadError(*refusal)
    return text


def _read_descriptor(descriptor: int) -> str:
    """Read the UTF-8 text of an open regular file, at most one character over the cap.

    Args:
        descriptor (int): The open file; it stays open.

    Returns:
        str: The text; longer than `MAX_OPTION_FILE_BYTES` only if the file grew after its
            size was checked.
    """
    with open(descriptor, encoding="utf-8", closefd=False) as stream:
        return stream.read(MAX_OPTION_FILE_BYTES + 1)


def _option_file_refusal(
    shown: str, flag: str, *, regular: bool, size: int
) -> tuple[str, str] | None:
    """Say why an ``@file`` is refused unread: not a regular file, or over the size cap.

    Args:
        shown (str): The file as the message names it.
        flag (str): The option.
        regular (bool): True for a regular file; a folder, a named pipe or a device is not.
        size (int): Its size in bytes, or the characters read.

    Returns:
        tuple[str, str] | None: The problem and the next step, or None if the file is taken.
    """
    if not regular:
        return f"{shown} is not a regular file", f"name a regular JSON file after {flag} @"
    if size > MAX_OPTION_FILE_BYTES:
        cap = f"{MAX_OPTION_FILE_BYTES // (1024 * 1024)} MiB"
        return f"{shown} is larger than {cap}", f"name a JSON file of at most {cap} after {flag} @"
    return None


def _json_value(flag: str, source: str | bytes) -> JsonValue:
    """Parse the JSON of one option.

    Args:
        flag (str): The option's flag, for the message.
        source (str | bytes): The JSON text.

    Returns:
        JsonValue: The parsed value.

    Raises:
        BadParameter: The JSON does not parse.
    """
    try:
        return _JSON.validate_json(source)
    except ValidationError as error:
        message = f"{flag} is not JSON: {describe(error)}"
        raise BadParameter(message) from error


def _looks_like_a_file_name(text: str) -> bool:
    """Say whether a value that is no JSON was probably meant as the name of a file.

    Nothing is opened: an existing file is only looked up.

    Args:
        text (str): What the user wrote.

    Returns:
        bool: True for the name of an existing file or a name that ends in ``.json``; False for a
            value that begins like JSON or ``@file``, or is longer than a file name.
    """
    if text.startswith(_JSON_STARTS) or len(text) > _LONGEST_FILE_NAME:
        return False
    return text.casefold().endswith(".json") or os.path.isfile(text)  # noqa: PTH113  Path.is_file raises for a text that can be no name


def _json_option(flag: str, text: str) -> JsonValue:
    """Parse the JSON of one option, given as text or as ``@file``.

    A file is read only after ``@``. A value that names a file without it is refused, and the
    message writes the option with ``@``.

    Args:
        flag (str): The option's flag, for the message.
        text (str): What the user wrote.

    Returns:
        JsonValue: The parsed value.

    Raises:
        BadParameter: The JSON does not parse.
    """
    source = _read_json_file(flag, text[1:]) if text.startswith(FILE_PREFIX) else text
    try:
        return _json_value(flag, source)
    except BadParameter as error:
        if not _looks_like_a_file_name(text):
            raise
        written = f"{flag} {shlex.quote(FILE_PREFIX + text)}"
        message = (
            f"{flag} is not JSON but looks like a file name; put {FILE_PREFIX} before the name "
            f"to read the file: {written}"
        )
        raise BadParameter(message) from error


def _model_option[ModelT: BaseModel](flag: str, model: type[ModelT], text: str) -> ModelT:
    """Read an option that holds one model as JSON.

    A value that does not validate raises a `SpecError` that lists every error with its path, as
    the options of a generated command do.

    Args:
        flag (str): The option's flag, for the message.
        model (type[ModelT]): The model.
        text (str): What the user wrote: JSON or ``@file``.

    Returns:
        ModelT: The validated model.
    """
    data = _json_option(flag, text)
    try:
        return model.model_validate_json(_JSON.dump_json(data))
    except ValidationError as error:
        report = spec_error(error, data)
        raise report from error


def _option_value(option: OptionEntry, text: str) -> JsonValue:
    """Turn the text of one option into the value of its field.

    Args:
        option (OptionEntry): The option.
        text (str): What the user wrote.

    Returns:
        JsonValue: The text itself for a text option, else the parsed JSON.

    Raises:
        BadParameter: The JSON does not parse. For a value that looks like a plain text the
            message says how to write one.
    """
    if option.kind == "text":
        return text
    try:
        return _json_option(option.flag, text)
    except BadParameter as error:
        if text.startswith(_JSON_STARTS) or _looks_like_a_file_name(text):
            raise
        message = f"{error.message}; a plain text is written with its quotes, such as '\"set1\"'"
        raise BadParameter(message) from error


def _step_input(
    entry: CommandEntry, step_cls: type[Step], values: Mapping[str, OptionValue]
) -> Step:
    """Validate the options of a command into its step model.

    An option that takes a stored signal may hold its name; the step gets the id
    (`_with_signal_ids`).
    Values that do not validate as the step model raise a `SpecError` that lists every error with
    its path (exit code `USAGE`). A single error that a validator raised as its own
    `SpectraFitError` (a non-ASCII expression, an expression over a limit) is raised as that
    error, so its text and exit code are those of the library at every door.

    Args:
        entry (CommandEntry): The command.
        step_cls (type[Step]): Its step class.
        values (Mapping[str, OptionValue]): The option values by field; None for an option
            not given, so the field keeps its default.

    Returns:
        Step: The validated step.
    """
    data: dict[str, JsonValue] = {}
    for option in entry.options:
        text = values.get(option.field)
        if isinstance(text, str):
            data[option.field] = _option_value(option, text)
    named = _named_signals(entry, step_cls, data)
    if not named:
        return _checked_step(step_cls, data, data)
    _checked_step(step_cls, _with_stand_ins(data, named), data)
    return _checked_step(step_cls, _with_signal_ids(data, named, values), data)


def _checked_step(
    step_cls: type[Step], data: Mapping[str, JsonValue], written: Mapping[str, JsonValue]
) -> Step:
    """Validate the input of a step; the errors show what the user wrote.

    Args:
        step_cls (type[Step]): The step class.
        data (Mapping[str, JsonValue]): The input by field.
        written (Mapping[str, JsonValue]): The input as the user wrote it, for the error.

    Returns:
        Step: The validated step.
    """
    try:
        return step_cls.model_validate_json(_JSON.dump_json(dict(data)))
    except ValidationError as error:
        own = raised_in_validation(error, SpectraFitError)
        if own is not None:
            raise own from error
        report = spec_error(error, dict(written))
        raise report from error


def _named_signals(
    entry: CommandEntry, step_cls: type[Step], data: Mapping[str, JsonValue]
) -> tuple[str, ...]:
    """List the options that hold the name of a stored signal where the step takes the id alone.

    Args:
        entry (CommandEntry): The command.
        step_cls (type[Step]): Its step class. A field of the type `SourceRef` takes a name itself.
        data (Mapping[str, JsonValue]): The option values by field, as the user wrote them.

    Returns:
        tuple[str, ...]: The fields.
    """
    from spectrafit.project.hashing import SourceRef  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.project.labels import holds_label  # noqa: PLC0415 -- `sf --help` imports no unit

    return tuple(
        option.field
        for option in entry.options
        if option.names_signal
        and step_cls.model_fields[option.field].annotation is not SourceRef
        and holds_label(data.get(option.field))
    )


def _with_stand_ins(data: Mapping[str, JsonValue], named: Sequence[str]) -> dict[str, JsonValue]:
    """Put an id made of the name itself in the place of each name, to check the other input first.

    So a mistake in the model is told before a name is looked up, as for a fit by name.

    Args:
        data (Mapping[str, JsonValue]): The option values by field, as the user wrote them.
        named (Sequence[str]): The fields that hold a name (`_named_signals`).

    Returns:
        dict[str, JsonValue]: The values, with a stand-in for each name.
    """
    from spectrafit.project.labels import holds_label  # noqa: PLC0415 -- `sf --help` imports no unit

    def stand_in(value: JsonValue) -> JsonValue:
        if isinstance(value, list):
            return [stand_in(item) for item in value]
        if isinstance(value, str) and holds_label(value):
            return f"sha256:{hashlib.sha256(value.encode()).hexdigest()}"
        return value

    return {**data, **{field: stand_in(data[field]) for field in named}}


def _with_signal_ids(
    data: Mapping[str, JsonValue], named: Sequence[str], values: Mapping[str, OptionValue]
) -> dict[str, JsonValue]:
    """Replace the names of stored signals in the options of a command by their ids.

    The project is bound here and says nothing: the run of the step binds it again.

    Args:
        data (Mapping[str, JsonValue]): The option values by field, as the user wrote them.
        named (Sequence[str]): The fields that hold a name (`_named_signals`).
        values (Mapping[str, OptionValue]): The option values, for ``--project``.

    Returns:
        dict[str, JsonValue]: The values, with an id for each name.
    """
    from spectrafit.project.labels import resolve_names  # noqa: PLC0415 -- `sf --help` imports no unit

    session = _bind(values.get(_PROJECT_PARAMETER), quiet=True)
    return {**data, **{field: resolve_names(data[field], session) for field in named}}


def _summary(entry: CommandEntry, output: BaseModel, operation_id: int | None) -> str:
    """Return the default porcelain line of a finished command: no hash.

    Args:
        entry (CommandEntry): The command.
        output (BaseModel): Its output.
        operation_id (int | None): The position of the Operation a commit appended; None
            when nothing was committed.

    Returns:
        str: One line naming the command and the output type; for a writing step it says
            whether the run was a dry run that stored nothing or which operation it committed.
            A fit is recorded as an operation; its result is stored only by a commit of its own.
    """
    from spectrafit.fitting.types import (  # noqa: PLC0415 -- `sf --help` imports no unit
        FitResult,
        JointFitResult,
    )

    name = type(output).__name__
    if entry.view_only:
        done = f"{paint('done', 'success', sys.stdout)} ({name})"
    elif operation_id is None:
        done = f"{paint('dry run', 'warning', sys.stdout)} ({name}), nothing was stored"
    elif isinstance(output, FitResult | JointFitResult):
        recorded = f"{paint('recorded', 'success', sys.stdout)} as operation {operation_id}"
        done = f"{recorded}, the result is not stored ({name})"
    else:
        done = f"{paint('committed', 'success', sys.stdout)} ({name}) as operation {operation_id}"
    return f"{entry.unit} {entry.command}: {done}; add {JSON_OUTPUT_FLAG} for the output"


def _next_lines(
    output: BaseModel, operation_id: int | None, values: Mapping[str, OptionValue]
) -> list[str]:
    """Name what to do next: fit a signal just stored, or store or show a result of a fit.

    The one signal of a file without a header line is named by its file, if no other stored signal
    is from such a file; any other read whose signals have no unique label says so and where their
    ids are.

    Args:
        output (BaseModel): The output of a command.
        operation_id (int | None): The position of the Operation the command appended; None
            when nothing was written.
        values (Mapping[str, OptionValue]): The option values, for ``--project``.

    Returns:
        list[str]: After a recorded fit, the command that stores its result, with its id. After the
            report folder is written, which file to open and how to get the steps as a script. After
            the commit of a fit's result, how to show it and, for a fit of one signal, how to write
            its report. Else one ``next: sf fit fit --source <label> --model …`` line per stored
            signal whose label is unique in the project, shell-quoted, then for a read one line for
            the signals without a name; empty for any other output.
    """
    from spectrafit.fitting.types import (  # noqa: PLC0415 -- `sf --help` imports no unit
        FitResult,
        JointFitResult,
    )
    from spectrafit.project.labels import file_name_of, unique_labels  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.project.operations import CommitOutcome  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.project.tiers import ModelledResult  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.show.result_step import is_newest_result  # noqa: PLC0415 -- `sf --help` imports no unit

    project = values.get(_PROJECT_PARAMETER)
    bound = f" {PROJECT_FLAG} {shlex.quote(project)}" if isinstance(project, str) else ""
    if isinstance(output, FitResult | JointFitResult) and operation_id is not None:
        return [f"next: sf project commit --target {output.result_id}{bound}"]
    if not isinstance(output, CommitOutcome) or output.status != "committed":
        return []
    if output.kind == "write_report" and output.planned is not None:
        page = next(file.path for file in output.planned.files if file.path.endswith(".html"))
        folder = project if isinstance(project, str) else ""
        return [
            f"next: open {shlex.quote(str(Path(folder, page)))} in a browser",
            f"the committed steps as a script: sf project session-export{bound} > session.sh",
        ]
    documents = () if output.planned is None else output.planned.documents
    session = _bind(values.get(_PROJECT_PARAMETER)) if documents else None
    if session is None:
        return []
    if output.kind == "commit" and is_newest_result(session, documents[-1]):
        lines = [f"next: sf show result{bound}"]
        stored = session.fetch(documents[-1])
        if isinstance(stored, ModelledResult) and not stored.spectra:
            lines.append(f"or: sf report write-report{bound}")
        return lines
    labels = unique_labels(session, documents)
    names = [labels[document] for document in documents if document in labels]
    unnamed = len(documents) - len(names)
    if unnamed and len(documents) == 1 and output.kind == "read":
        names = [file] if (file := file_name_of(session, documents[0])) is not None else []
        unnamed -= len(names)
    lines = [f"next: sf fit fit --source {shlex.quote(name)} --model …" for name in names]
    if unnamed and output.kind == "read":
        lines.append(
            f"{unnamed} of {len(documents)} stored signals have no unique label; the same "
            f"command with {JSON_OUTPUT_FLAG} lists their ids under planned.documents"
        )
    return lines


def _number_lines(output: BaseModel) -> list[str]:
    """Write the parameters, derived quantities and warnings of a fit or a report, one line each.

    The plain text a reader sees without ``--json``: each number with its
    sigma, or the reason of its `NoSigma`, next to it. The texts are the library's own: a
    report's rows as written, a fit's from `parameter_text` and `derived_text`; a derived sigma
    conditional on held parameters names them, as in the notebook view. A fit of data without a
    sigma shows the labelled robust (HC0) error after each parameter's sigma, and one line that
    says what it does not repair. Each parameter ends with how strongly it depends on
    the others (`dependency_text`), except in a report without that field. After the numbers come
    the warnings the report shows (`report_warnings` for a fit), T0 verdict reasons included, as
    ``<kind>: <message>``. A fit or report whose residuals were not tested for correlation says so
    before them, since no warning then does not mean that none was found. A fit's numbers are
    followed by its statistics (`_statistics_lines`). A joint fit leads with its noise model and its
    spectra (`spectrum_lines`). One line says how many other start values were tried
    (`_other_starts_lines`); a better start is the last warning. A fit names the profile intervals
    it stores after its numbers, and after its warnings the call that profiles the parameters its
    data do not determine or determine poorly.

    Args:
        output (BaseModel): The output of a command.

    Returns:
        list[str]: A ``parameters``, a ``derived`` and a ``warnings`` header, each followed by
            an indented ``<name>: <text>`` line per entry, a header without entries left out,
            the ``residual correlation: not tested`` line where it applies, a fit's
            ``profile intervals`` before the warnings and its ``next:`` line after them;
            the library's own lines for a `ClaimLedger`; a ``warnings`` header and one line per
            warning a dry run or commit of a read, a snapshot or a report carries;
            empty for every other output.
    """
    from spectrafit.assess.profile import ProfileNotes, fit_profile_notes  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.fitting.autocorrelation import untested_text  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.fitting.derived import derived_text  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.fitting.sigma_policy import (  # noqa: PLC0415 -- `sf --help` imports no unit
        ROBUST_NOTE,
    )
    from spectrafit.fitting.summary import (  # noqa: PLC0415 -- `sf --help` imports no unit
        spectrum_lines,
        with_component_names,
    )
    from spectrafit.fitting.types import (  # noqa: PLC0415 -- `sf --help` imports no unit
        FitResult,
        JointFitResult,
    )
    from spectrafit.project.claim_ledger import ClaimLedger  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.project.operations import CommitOutcome  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.report.build import report_warnings  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.report.model import Report  # noqa: PLC0415 -- `sf --help` imports no unit

    notes = ProfileNotes()
    head: list[str] = []
    if isinstance(output, ClaimLedger):
        return [*output.lines(), *output.warnings()]
    if isinstance(output, CommitOutcome):
        planned = output.planned
        return (
            []
            if planned is None
            else _warning_lines(
                (
                    *planned.warnings,
                    *planned.axis_warnings,
                    *planned.path_warnings,
                    *planned.figure_warnings,
                )
            )
        )
    if isinstance(output, Report):
        parameters = [(row.name, row.line) for row in output.parameters]
        robust = any(row.robust is not None for row in output.parameters)
        derived = [(row.name, row.text, row.conditional_on) for row in output.derived]
        warnings = output.warnings
        reason = output.residual_diagnostics.reason
        untested = [] if reason is None else [f"residual correlation: not tested ({reason})"]
    elif isinstance(output, FitResult | JointFitResult):
        robust = any(entry.robust is not None for entry in output.sigmas.parameters)
        parameters = _parameter_texts(output)
        derived = [(d.name, derived_text(d), d.conditional_on) for d in output.derived]
        warnings = report_warnings(output)
        if isinstance(output, JointFitResult):
            warnings = tuple(
                w.model_copy(update={"message": with_component_names(output, w.kind, w.message)})
                for w in warnings
            )
            head, untested = spectrum_lines(output)
        else:
            told = untested_text(output.residual_correlation)
            untested = [] if told is None else [f"residual correlation: {told}"]
            notes = fit_profile_notes(output)
    else:
        return []
    lines = head
    if parameters:
        lines += ["parameters", *(f"  {name}: {text}" for name, text in parameters)]
    if robust:
        lines.append(ROBUST_NOTE)
    if derived:
        lines.append("derived")
        lines += [f"  {name}: {_conditional(text, held)}" for name, text, held in derived]
    lines += [*untested, *notes.interval_lines, *_statistics_lines(output)]
    lines += _other_starts_lines(output)
    return [*lines, *_warning_lines(warnings), *notes.next_lines]


def _better_start_lines(output: BaseModel) -> list[str]:
    """Write the warning of a better start for standard error, as the JSON has no place for it.

    Args:
        output (BaseModel): The output of a command.

    Returns:
        list[str]: One line for a fit with a clearly better start; empty for every other output.
    """
    from spectrafit.fitting.types import BETTER_START_FOUND, FitResult  # noqa: PLC0415 -- `sf --help` imports no unit

    if not isinstance(output, FitResult):
        return []
    return [
        f"warning: {shown.kind}: {shown.message}"
        for shown in output.shown_warnings
        if shown.kind == BETTER_START_FOUND
    ]


def _other_starts_lines(output: BaseModel) -> list[str]:
    """Say how many other start values were tried and what came of it.

    Args:
        output (BaseModel): A fit or a report.

    Returns:
        list[str]: One line for a checked fit, for a joint fit, which is not checked, and for a
            report that holds the outcome; else empty.
    """
    from spectrafit.fitting.start_check import start_check_text  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.report.model import Report  # noqa: PLC0415 -- `sf --help` imports no unit

    told = output.other_starts if isinstance(output, Report) else start_check_text(output)
    return [] if told is None else [f"other starts: {told}"]


def _parameter_texts(fit: FitResult | JointFitResult) -> list[tuple[str, str]]:
    """Write each parameter of a fit with what is known of it.

    Args:
        fit (FitResult | JointFitResult): The fit.

    Returns:
        list[tuple[str, str]]: The name, and the value with its error, the robust error for data
            without a sigma, and how strongly the parameter depends on the others; after the
            intercept of a linear background its level at the middle of the data.
    """
    from spectrafit.fitting.background_level import levels_beside  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.fitting.dependency import (  # noqa: PLC0415 -- `sf --help` imports no unit
        dependency_text,
        parameter_dependencies,
        with_dependency,
    )
    from spectrafit.fitting.sigma_policy import (  # noqa: PLC0415 -- `sf --help` imports no unit
        parameter_text,
        robust_text,
        tied_parameters,
        with_robust,
    )

    units, tied = fit.parameter_units, tied_parameters(fit)
    depends, levels = parameter_dependencies(fit), levels_beside(fit)
    texts: list[tuple[str, str]] = []
    for p, entry in zip(fit.outcome.parameters, depends, strict=True):
        decided, unit, follows = fit.sigmas.of(p.name), units.get(p.name, ""), tied.get(p.name)
        text = parameter_text(p.value, decided, unit, tied_to=follows)
        beside = robust_text(p.value, decided.robust, unit, tied_to=follows)
        depending = dependency_text(entry, tied_to=follows)
        texts.append((p.name, with_dependency(with_robust(text, beside), depending)))
        texts += levels.get(p.name, [])
    return texts


def _statistics_lines(fit: BaseModel) -> list[str]:
    """Write the numbers that describe a fit as a whole, as the library names them.

    Args:
        fit (BaseModel): The output of a command.

    Returns:
        list[str]: `FitStatistics.lines` of the fit; empty for an output that is no fit.
    """
    from spectrafit.fitting.summary import fit_statistics  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.fitting.types import (  # noqa: PLC0415 -- `sf --help` imports no unit
        FitResult,
        JointFitResult,
    )

    if not isinstance(fit, FitResult | JointFitResult):
        return []
    return fit_statistics(fit).lines()


def _shown_lines(output: BaseModel) -> list[str]:
    """Write the numbers of an output; a stored result says first which one it is.

    Args:
        output (BaseModel): The output of a command.

    Returns:
        list[str]: `_number_lines` of the output; for a `StoredFit` its own `lines` and then
            `_number_lines` of its fit, so it reads as directly after that fit.
    """
    from spectrafit.show.result_step import StoredFit  # noqa: PLC0415 -- `sf --help` imports no unit

    if isinstance(output, StoredFit) and output.fit is not None:
        return [*output.lines(), *_number_lines(output.fit)]
    return _number_lines(output)


def _answer_lines(output: BaseModel, step: Step, values: Mapping[str, OptionValue]) -> list[str]:
    """Write what a command that shows no fit found, so that ``done`` is never the whole answer.

    A document is named by its place in the list and, where the project knows one, by its label
    and file, never by its content id.

    Args:
        output (BaseModel): The output of a command.
        step (Step): The step that made it; an audit names its runs by their place in ``runs``.
        values (Mapping[str, OptionValue]): The option values, for ``--project``.

    Returns:
        list[str]: The states, counts, labels, peaks, breaks or file names of the output; empty for
            an output with lines of its own (`_number_lines`) or without any.
    """
    from spectrafit.assess.audit import ConsistencyAudit  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.assess.audit_step import AuditConsistency  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.fitting.seed import SeedProposal  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.prep.base import ReportedPreview  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.project.collection_steps import ProjectCollections  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.project.dataset_revisions import DatasetRevisions  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.project.document_index import DocumentSearch  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.project.operations import CommitOutcome  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.project.staleness import RunStates  # noqa: PLC0415 -- `sf --help` imports no unit

    lines: list[str] = []
    match output:
        case CommitOutcome():
            lines = _file_lines(output)
        case ReportedPreview():
            lines = _preparation_lines(output.report, output.signal)
        case SeedProposal():
            lines = _peak_lines(output)
        case ConsistencyAudit() if isinstance(step, AuditConsistency):
            lines = _audit_lines(output, step.runs)
        case RunStates():
            lines = _state_lines(output, _signal_names(values))
        case DocumentSearch():
            lines = _document_lines(output, _signal_names(values))
        case DatasetRevisions():
            lines = _revision_lines(output, _signal_names(values))
        case ProjectCollections():
            lines = _collection_lines(output, _signal_names(values))
        case _:
            pass
    return lines


def _counted(count: int, noun: str) -> str:
    """Write a count with its noun.

    Args:
        count (int): The count.
        noun (str): The noun in the singular; its plural ends in ``s``.

    Returns:
        str: Such as ``1 point`` or ``5 points``.
    """
    return f"{count} {noun}{'' if count == 1 else 's'}"


def _places(places: Iterable[int], noun: str) -> str:
    """Name entries of a list by their places.

    Args:
        places (Iterable[int]): The places, from 1.
        noun (str): What they are, in the singular.

    Returns:
        str: Such as ``run 2`` or ``runs 1, 3``.
    """
    shown = [str(place) for place in places]
    return f"{noun}{'' if len(shown) == 1 else 's'} {', '.join(shown)}"


def _file_lines(outcome: CommitOutcome) -> list[str]:
    """Name the files a commit wrote or a dry run would write.

    A file named after a result holds the start of its content id; that part is shown as an
    ellipsis, and a last line says where the whole name is.

    Args:
        outcome (CommitOutcome): The dry run or the commit.

    Returns:
        list[str]: A header and one line per file with its size; empty where no file is planned.
    """
    files = () if outcome.planned is None else outcome.planned.files
    if not files:
        return []
    names = [_ID_RUN.sub(_HIDDEN, file.path) for file in files]
    lines = ["files written" if outcome.status == "committed" else "files it would write"]
    lines += [
        f"  {name} ({_counted(file.size, 'byte')})" for name, file in zip(names, files, strict=True)
    ]
    if any(name != file.path for name, file in zip(names, files, strict=True)):
        lines.append(f"{_HIDDEN} is the start of an id; {JSON_OUTPUT_FLAG} gives the whole name")
    return lines


def _preparation_lines(report: BaseModel, signal: PreparedSignal) -> list[str]:
    """Write the counts and the warnings of the report of a prepare step.

    Args:
        report (BaseModel): The report.
        signal (PreparedSignal): The prepared signal, for the range of its axis.

    Returns:
        list[str]: One line per fact, then the warnings; empty for a report of no known type.
    """
    from spectrafit.model.mossbauer import VelocityCalibration  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.prep.combine import CombineReport  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.prep.derivative import DerivativeReport  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.prep.despike import DespikeReport  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.prep.mask import MaskReport  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.prep.merge import MergeReport  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.prep.regrid import RegridReport  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.prep.smooth import SmoothReport  # noqa: PLC0415 -- `sf --help` imports no unit

    lines: list[str] = []
    match report:
        case MaskReport():
            lines = _mask_lines(report, signal)
        case DespikeReport():
            found = f"flagged: {report.n_flagged} of {_counted(report.n_total, 'point')}"
            masked = f"masked: {report.n_masked}, {report.n_already_masked} of them before"
            lines = [
                f"{found} by {report.method}",
                masked,
                *_below("warnings", [f"{w.code}: {w.message}" for w in report.warnings]),
            ]
        case SmoothReport():
            width = f"{report.equivalent_fwhm_points:.4g} points"
            in_units = f"{report.equivalent_fwhm:.4g} {report.axis_unit}"
            lines = [
                f"width (FWHM) of the equivalent Gaussian: {width}, {in_units}",
                _run_text("smoothed", report.n_segments, len(report.short_runs), "kernel"),
            ]
        case DerivativeReport():
            lines = [
                f"stencil: {report.stencil_points} points, values in {report.value_unit}",
                _run_text("differentiated", report.n_segments, len(report.short_runs), "stencil"),
            ]
        case MergeReport():
            lines = _merge_lines(report)
        case CombineReport():
            overlap = f"{report.overlap_lo:.8g} to {report.overlap_hi:.8g} {signal.axis_unit}"
            below = f"{report.n_below_floor} of them only below the ratio floor"
            lines = [f"overlap: {overlap}", f"masked: {report.n_masked}, {below}"]
        case RegridReport():
            lines = [
                f"points: {report.n_in} in, {report.n_out} out, {report.n_masked_out} masked",
                f"blocks with fewer points than the factor: {report.n_short_blocks}",
            ]
        case VelocityCalibration():
            lines = [
                f"resolved lines of the standard: {report.resolved_lines}",
                *_below("warnings", [f"{w.kind}: {w.message}" for w in report.warnings]),
            ]
        case _:
            pass
    return lines


def _below(header: str, entries: Sequence[str]) -> list[str]:
    """Write entries indented below a header.

    Args:
        header (str): The header.
        entries (Sequence[str]): The entries.

    Returns:
        list[str]: The header and the entries; empty without an entry.
    """
    return [header, *(f"  {entry}" for entry in entries)] if entries else []


def _run_text(done: str, runs: int, short: int, kernel: str) -> str:
    """Say how many runs of points a step worked on and how many were too short for it.

    Args:
        done (str): What was done to them.
        runs (int): Their number.
        short (int): The number of runs that were too short.
        kernel (str): What they were shorter than.

    Returns:
        str: One line.
    """
    return f"{done}: {_counted(runs, 'run')} of points; shorter than the {kernel}: {short}"


def _mask_lines(report: MaskReport, signal: PreparedSignal) -> list[str]:
    """Write how many points a mask excludes, by method, and name ranges that hit nothing.

    Args:
        report (MaskReport): The report.
        signal (PreparedSignal): The masked signal; its axis is that of the input.

    Returns:
        list[str]: The masked points, one line per method and, where a ``ranges`` entry flags no
            point, a sentence with the range of the axis: a slip of the unit looks like this. It
            counts these entries where another one flags a point.
    """
    masked = f"masked: {report.n_masked} of {_counted(report.n_total, 'point')}"
    lines = [f"{masked}, {report.n_already_masked} of them before"]
    lines += [f"  {name}: {_counted(count, 'point')} flagged" for name, count in report.by_method]
    flagged = [count for name, count in report.by_method if name == "ranges"]
    if 0 in flagged:
        empty = (
            f"{flagged.count(0)} of {len(flagged)} ranges entries" if any(flagged) else "the ranges"
        )
        low, high = float(signal.axis.min()), float(signal.axis.max())
        axis = f"{low:.8g} to {high:.8g} {signal.axis_unit}"
        lines.append(f"{empty} flag no point; the axis of the signal goes from {axis}")
    return lines


def _merge_lines(report: MergeReport) -> list[str]:
    """Write how the scans of a merge were combined.

    Args:
        report (MergeReport): The report.

    Returns:
        list[str]: The scans per point, the global Birge ratio, the flagged regions with their
            range, and the names of the warnings.
    """
    ratio = report.birge_global
    regions = [f"{region.x_lo:.8g} to {region.x_hi:.8g}" for region in report.flagged_regions]
    return [
        f"scans per point: {report.n_contrib_min} to {report.n_contrib_max}",
        f"Birge ratio: {'not available' if ratio is None else f'{ratio:.3g}'}",
        *_below("regions with a high Birge ratio", regions),
        *_below("warnings", report.warnings),
    ]


def _peak_lines(proposal: SeedProposal) -> list[str]:
    """Write the peaks a search found.

    Args:
        proposal (SeedProposal): The proposal.

    Returns:
        list[str]: The number of peaks with the threshold, one line per peak in the units of the
            signal, and the number of patches made from them.
    """
    found = proposal.peaks
    limits = f"threshold {found.threshold:.4g}, noise {found.noise.sigma:.4g}"
    lines = [f"peaks: {len(found.peaks)} ({limits}); start values, not results"]
    lines += [
        f"  {place}: center {peak.center:.7g}, height {peak.height:.4g}, sigma {peak.sigma:.4g}"
        for place, peak in enumerate(found.peaks, 1)
    ]
    return [*lines, f"patches for the model: {len(proposal.patches)}"]


_NOTE_TEXTS: Final[Mapping[NoteKind, str]] = MappingProxyType(
    {
        "not_recorded": "no value is recorded",
        "group_key_missing": "the metadata has no key",
        "not_a_fit": "no stored fit result of one signal, left out",
        "not_committed": "the fitted signal has no stored run of its own, left out",
    }
)
"""What each note of an audit says about its runs."""


def _audit_lines(audit: ConsistencyAudit, runs: Sequence[str]) -> list[str]:
    """Write the breaks and the notes of an audit; a run is its place in ``--runs``, from 1.

    Args:
        audit (ConsistencyAudit): The audit.
        runs (Sequence[str]): The content ids as ``--runs`` gave them.

    Returns:
        list[str]: How many runs were compared, the breaks and the notes. An audit that compared
            fewer than two runs says so, because it cannot find a break.
    """
    place = {run: number for number, run in reversed(list(enumerate(runs, 1)))}
    compared = len(audit.runs)
    lines = [f"runs compared: {compared} of {len(runs)}, numbered as in --runs"]
    breaks = [
        f"{found.kind}: changes from run {place[found.before]} to run {place[found.after]}"
        + (f", across {' and '.join(found.crosses)}" if found.crosses else "")
        for found in audit.breaks
    ]
    few = "breaks: none can be found, fewer than two runs were compared"
    lines += _below("breaks", breaks) or [few if compared < _FEWEST_COMPARED else "breaks: none"]
    notes = []
    for note in audit.notes:
        about = note.break_kind or note.grouping
        kind = note.kind if about is None else f"{note.kind} ({about})"
        named = _places((place[run] for run in note.runs), "run")
        notes.append(f"{kind}: {named}: {_NOTE_TEXTS[note.kind]}")
    return [*lines, *_below("notes", notes)]


def _state_lines(states: RunStates, names: Mapping[str, str]) -> list[str]:
    """Write the state of each run, in the order they were stored.

    Args:
        states (RunStates): The states.
        names (Mapping[str, str]): `_signal_names`.

    Returns:
        list[str]: The number of runs, then per run its state and the number of documents that
            explain it, those with a label by name, and in quotes what was said about it when it
            was stored.
    """
    from spectrafit.project.agent_words import quoted  # noqa: PLC0415 -- `sf --help` imports no unit

    lines = [f"runs: {len(states.runs)}"]
    for number, run in enumerate(states.runs, 1):
        text = (
            f"  {number}: {names[run.content_id]}, " if run.content_id in names else f"  {number}: "
        )
        text += run.state
        if run.because:
            text += f", because of {_members(run.because, names)}"
        if run.superseded_by is not None:
            text += ", superseded"
        if run.description is not None:
            text += f", description: {quoted(run.description)}"
        lines.append(text)
    return lines


def _members(ids: Sequence[str], names: Mapping[str, str]) -> str:
    """Count documents and name those that have a label.

    Args:
        ids (Sequence[str]): Their content ids.
        names (Mapping[str, str]): `_signal_names`.

    Returns:
        str: Such as ``3 documents: 'a' from a.csv, 2 without a label``.
    """
    known = [names[content_id] for content_id in ids if content_id in names]
    others = len(ids) - len(known)
    if known and others:
        known.append(f"{others} without a label")
    return ": ".join(filter(None, (_counted(len(ids), "document"), ", ".join(known))))


def _made_from(parents: Sequence[str], places: Mapping[str, int], names: Mapping[str, str]) -> str:
    """Name the documents one was made from.

    Args:
        parents (Sequence[str]): Their content ids.
        places (Mapping[str, int]): The place of each listed document, from 1.
        names (Mapping[str, str]): `_signal_names`.

    Returns:
        str: Each by its place in the list, else its label, else as not listed.
    """
    return ", ".join(
        f"document {places[parent]}"
        if parent in places
        else names.get(parent, "a document not listed")
        for parent in parents
    )


def _listed(
    documents: Sequence[tuple[str, str, Sequence[str]]], names: Mapping[str, str]
) -> list[str]:
    """Number documents and say what each is, its label and what it was made from.

    Args:
        documents (Sequence[tuple[str, str, Sequence[str]]]): Per document its content id, what
            it is, and the content ids of its parents.
        names (Mapping[str, str]): `_signal_names`.

    Returns:
        list[str]: One indented line per document.
    """
    places = {content_id: number for number, (content_id, _, _) in enumerate(documents, 1)}
    lines = []
    for number, (content_id, what, parents) in enumerate(documents, 1):
        text = f"  {number}: {what}"
        if content_id in names:
            text += f", {names[content_id]}"
        lines.append(text + (f", from {_made_from(parents, places, names)}" if parents else ""))
    return lines


def _document_lines(search: DocumentSearch, names: Mapping[str, str]) -> list[str]:
    """Write the documents a search found.

    Args:
        search (DocumentSearch): The search.
        names (Mapping[str, str]): `_signal_names`.

    Returns:
        list[str]: Their number, one line each, and the number of objects that cannot be read.
    """
    found = [
        (
            r.content_id,
            r.doc_type if r.operation is None else f"{r.doc_type} by {r.operation}",
            r.parents,
        )
        for r in search.documents
    ]
    lines = [f"documents: {len(found)}", *_listed(found, names)]
    if search.unreadable:
        unread = _counted(len(search.unreadable), "stored object")
        lines.append(f"not readable: {unread}; it is unknown whether they match")
    return lines


def _revision_lines(listing: DatasetRevisions, names: Mapping[str, str]) -> list[str]:
    """Write the revisions of a dataset.

    Args:
        listing (DatasetRevisions): The revisions.
        names (Mapping[str, str]): `_signal_names`.

    Returns:
        list[str]: Their number, one line each, and the log lines that may hide another one.
    """
    revisions = [(r.content_id, r.operation, r.parents) for r in listing.revisions]
    return [
        f"revisions: {len(revisions)}",
        *_listed(revisions, names),
        *_unread_lines(listing.unread_lines),
    ]


def _collection_lines(project: ProjectCollections, names: Mapping[str, str]) -> list[str]:
    """Write the collections of a project.

    Args:
        project (ProjectCollections): The collections.
        names (Mapping[str, str]): `_signal_names`.

    Returns:
        list[str]: Their number, one line each with its members, and the log lines left out.
    """
    return [
        f"collections: {len(project.collections)}",
        *(f"  {one.name}: {_members(one.members, names)}" for one in project.collections),
        *_unread_lines(project.unread_lines),
    ]


def _unread_lines(numbers: Sequence[int]) -> list[str]:
    """Name the operations of the log a listing could not use.

    Args:
        numbers (Sequence[int]): Their ``operation_id``.

    Returns:
        list[str]: One line; empty for none.
    """
    return [f"not accounted for: {_places(numbers, 'operation')} of the log"] if numbers else []


def _known_signals(values: Mapping[str, OptionValue]) -> tuple[LabelledSignal, ...]:
    """List the labelled signals of the project of a command.

    Args:
        values (Mapping[str, OptionValue]): The option values, for ``--project``.

    Returns:
        tuple[LabelledSignal, ...]: The signals; empty without a project or a readable label index,
            so a name never costs the user the answer.
    """
    from spectrafit.project.labels import labelled_signals  # noqa: PLC0415 -- `sf --help` imports no unit

    try:
        session = _bind(values.get(_PROJECT_PARAMETER))
        return () if session is None else labelled_signals(session)
    except (SpectraFitError, OSError):
        return ()


def _signal_names(values: Mapping[str, OptionValue]) -> dict[str, str]:
    """Name the labelled signals of the project of a command.

    Args:
        values (Mapping[str, OptionValue]): The option values, for ``--project``.

    Returns:
        dict[str, str]: ``'<label>' from <file>`` by content id.
    """
    return {signal.content_id: _signal_name(signal) for signal in _known_signals(values)}


def _signal_name(signal: LabelledSignal) -> str:
    """Name a signal by its label and its file.

    Args:
        signal (LabelledSignal): The signal.

    Returns:
        str: ``'<label>' from <file>``, safe for a terminal.
    """
    return f"'{terminal_line(signal.label)}' from {terminal_line(signal.path)}"


def _write_script(script: LonghandText) -> None:
    """Write a Longhand file to standard output and where to save it to standard error.

    A script finds its project one folder above its own; a notebook looks for its own file name.
    A name made from an id is not shown: a script then gets another one, since any will do, and a
    notebook needs ``--name``.

    Args:
        script (LonghandText): The export.
    """
    _write_document(script.text.removesuffix("\n"))
    name = script.file_name
    hidden = _ID_RUN.search(name) is not None
    if hidden and name.endswith(".py"):
        name = "longhand.py"
    elif hidden:
        _tell("the notebook looks for its own file name: export it with --name '\"<stem>\"'")
        name = "<stem>.ipynb"
    _tell(f"save it as {name} in a folder directly below the project root")


def _places_given(values: Mapping[str, OptionValue]) -> dict[str, str]:
    """Name the signals of a joint fit by their place in ``--sources``.

    Args:
        values (Mapping[str, OptionValue]): The option values.

    Returns:
        dict[str, str]: Such as ``signal 1 of --sources`` by content id; empty where the list is
            not written on the command line itself.
    """
    given = values.get(_SOURCES_PARAMETER)
    if not isinstance(given, str):
        return {}
    try:
        listed = _json_value(f"--{_SOURCES_PARAMETER}", given)
    except BadParameter:
        return {}
    if not isinstance(listed, list):
        return {}
    ids = [str(entry) for entry in listed]
    return {entry: f"signal {place} of --sources" for place, entry in enumerate(ids, start=1)}


def _with_labels(text: str, values: Mapping[str, OptionValue]) -> str:
    """Name each signal a text shows by its label and file, where the project knows them.

    Args:
        text (str): Lines for a reader.
        values (Mapping[str, OptionValue]): The option values, for ``--project``.

    Returns:
        str: The text; a signal without a label is named by its place in ``--sources``. The start
            of a content id stays where there is neither, so a name never costs the user the
            numbers.
    """
    from spectrafit.fitting.spectrum_names import (  # noqa: PLC0415 -- `sf --help` imports no unit
        names_a_signal,
        short_id,
        with_labels,
    )

    if not names_a_signal(text):
        return text
    named = {**_places_given(values), **_signal_names(values)}
    return with_labels(text, {short_id(ident): name for ident, name in named.items()})


def _warning_lines(
    warnings: Sequence[ReportWarning] | Sequence[PlanWarning],
) -> list[str]:
    """Write typed warnings below their header.

    Args:
        warnings (Sequence[ReportWarning] | Sequence[PlanWarning]): The warnings.

    Returns:
        list[str]: ``warnings``, then one indented ``<kind>: <message>`` line each; empty for none.
    """
    return ["warnings", *(f"  {w.kind}: {w.message}" for w in warnings)] if warnings else []


def _conditional(text: str, held: tuple[str, ...]) -> str:
    """Name the held parameters a derived sigma is conditional on after its text.

    Args:
        text (str): The quantity's text.
        held (tuple[str, ...]): The parameters its sigma is conditional on.

    Returns:
        str: The text, then ``(conditional on ...)`` if ``held`` is not empty.
    """
    return f"{text} (conditional on {', '.join(held)})" if held else text


def _switch(name: str, flag: str, help_text: str) -> inspect.Parameter:
    """Declare one door switch of a command, off unless given.

    Args:
        name (str): The parameter name.
        flag (str): The option.
        help_text (str): Its help.

    Returns:
        inspect.Parameter: A keyword-only parameter whose default is a Typer option.
    """
    return inspect.Parameter(
        name,
        inspect.Parameter.KEYWORD_ONLY,
        default=typer.Option(False, flag, help=help_text),  # noqa: FBT003  the switch is off unless given
        annotation=bool,
    )


def _door_parameters(entry: CommandEntry) -> list[inspect.Parameter]:
    """Declare the door collaborators of a command: never a step field.

    ``--project`` binds for every command; ``--dry-run`` and ``--yes`` belong to a writing
    step only, so a view refuses them as a usage error.

    Args:
        entry (CommandEntry): The command.

    Returns:
        list[inspect.Parameter]: ``--json``, ``--project`` and, for a writing step,
            ``--dry-run`` and ``--yes``; for a single fit also ``--no-start-check``.
    """
    parameters = [
        _switch(_JSON_PARAMETER, JSON_OUTPUT_FLAG, "print the output model as JSON"),
        inspect.Parameter(
            _PROJECT_PARAMETER,
            inspect.Parameter.KEYWORD_ONLY,
            default=typer.Option(
                None, PROJECT_FLAG, help="the project folder; else SPECTRAFIT_PROJECT"
            ),
            annotation=str | None,
        ),
    ]
    if not entry.view_only:
        parameters += [
            _switch(_DRY_RUN_PARAMETER, DRY_RUN_FLAG, "run the dry run only; write nothing"),
            _switch(_YES_PARAMETER, YES_FLAG, "approve the commit ahead, needed off a terminal"),
        ]
    if entry.repeats_starts:
        help_text = "do not repeat the fit from other start values to look for a better one"
        parameters.append(_switch(_NO_START_CHECK_PARAMETER, NO_START_CHECK_FLAG, help_text))
    return parameters


def _example(kind: str, field: str) -> str:
    # quoted for a POSIX shell, so the whole of it can be copied after the option
    example = OPTION_EXAMPLES.get((kind, field))
    return "" if example is None else f"  Example: {shlex.quote(example)}"


def _parameters(entry: CommandEntry) -> list[inspect.Parameter]:
    """Declare the Typer options of a command: one per field, then the door collaborators.

    No option is required to Typer: a missing required field is reported by the step model
    together with every other error, not alone by Click.

    Args:
        entry (CommandEntry): The command.

    Returns:
        list[inspect.Parameter]: Keyword-only parameters whose defaults are Typer options.
    """
    keyword = inspect.Parameter.KEYWORD_ONLY
    parameters = [
        inspect.Parameter(
            option.field,
            keyword,
            default=typer.Option(
                None,
                option.flag,
                help=("text" if option.kind == "text" else f"JSON, or {FILE_PREFIX}file")
                + (": the name or id of a stored signal" if option.names_signal else "")
                + (
                    "  [required]"
                    if option.required
                    else "; optional"
                    if not option.default
                    else f"; default: {option.default}"
                )
                + _example(entry.kind, option.field),
            ),
            annotation=str | None,
        )
        for option in entry.options
    ]
    return parameters + _door_parameters(entry)


_PROJECT_VARIABLE: Final = "SPECTRAFIT_PROJECT"
"""`spectrafit.project.session.PROJECT_ENV`, written here so that an error imports no session."""


def _named_project(args: Sequence[str]) -> Path | None:
    """Read which project folder a command line names, without binding or checking it.

    Only the colour of an error written before the binding reads it, so nothing is refused
    here: the binding does that, with its own error.

    Args:
        args (Sequence[str]): The arguments without the program name.

    Returns:
        Path | None: The folder of the last ``--project``, else of the variable if it is
            absolute; None if neither names one.
    """
    given: str | None = None
    for position, word in enumerate(args):
        if word == PROJECT_FLAG:
            given = next(iter(args[position + 1 :]), None)
        elif word.startswith(f"{PROJECT_FLAG}="):
            given = word.partition("=")[2]
    if given is None:
        variable = os.environ.get(_PROJECT_VARIABLE, "")
        given = variable if Path(variable).is_absolute() else None
    return None if given is None or given == "" or "\0" in given else Path(given)


def _apply_settings(root: Path | None, *, quiet: bool = False) -> None:
    """Let the settings of the bound project reach the colour and the log level, once per root.

    Args:
        root (Path | None): The project root; None for no project.
        quiet (bool): True if the command reports a refused settings file itself.
    """
    if SETTINGS_ROOT.get() == (root,):
        return
    from spectrafit.project.settings import (  # noqa: PLC0415 -- `sf --help` imports no unit
        apply_log_level,
    )

    SETTINGS_ROOT.set((root,))
    apply_log_level(root, quiet=quiet)


def _bind(
    value: OptionValue, *, policy: PathPolicy | None = None, quiet: bool = False
) -> ProjectSession | None:
    """Bind the project of a command: ``--project``, else `SPECTRAFIT_PROJECT`, else none.

    A relative ``--project`` is read once against the working folder (`binding_root`);
    the CLI binds under `PathPolicy.LOCATE`.

    Args:
        value (OptionValue): The ``--project`` text; None when not given.
        policy (PathPolicy | None): Another path policy, for a step whose paths are not the
            user's own; None is `LOCATE`.
        quiet (bool): See `_apply_settings`.

    Returns:
        ProjectSession | None: The bound project, or None for unbound.

    Raises:
        ProjectBindingError: ``--project`` is empty, or the folder cannot be bound (missing,
            not initialised, a link); the variable is empty or relative.
    """
    from spectrafit.project.session import (  # noqa: PLC0415 -- `sf --help` imports no unit
        ProjectBindingError,
        binding_root,
        open_project,
    )
    from spectrafit.steps.paths import PathPolicy  # noqa: PLC0415 -- `sf --help` imports no unit

    if value == "":
        problem = f"{PROJECT_FLAG} is empty"
        raise ProjectBindingError(problem, f"pass {PROJECT_FLAG} <folder> or leave it out")
    root = binding_root(Path(value) if isinstance(value, str) else None)
    session = None if root is None else open_project(root, policy=policy or PathPolicy.LOCATE)
    _apply_settings(root, quiet=quiet)
    return session


def _on_terminal() -> bool:
    """Tell whether a person can answer: standard input is a terminal.

    The question goes to standard error, so standard output may be a pipe or a file, as for
    ``--json > out.json`` typed at a terminal.

    Returns:
        bool: True when standard input is a terminal.
    """
    return sys.stdin.isatty() is True


def _approve(dry: CommitOutcome, step: Step, *, yes: bool) -> None:
    """Get the user's approval of a dry run: ``--yes``, or a yes to the question on a terminal.

    The question is the library's `own_question` of the dry run, written to standard error so
    that standard output keeps only the output.

    Args:
        dry (CommitOutcome): The dry run to approve.
        step (Step): The step the user gave, for its summary, proposal effect and description.
        yes (bool): ``--yes`` was given.

    Raises:
        ConfirmationNeededError: Off a terminal without ``--yes``; nothing is written.
        Abort: The user declined; nothing is written (exit 1).
    """
    from spectrafit.project.operations import own_question  # noqa: PLC0415 -- `sf --help` imports no unit

    if yes:
        return
    if not _on_terminal():
        problem = f"{step.kind} commits to the project and no terminal can confirm it"
        raise ConfirmationNeededError(
            problem, f"pass {YES_FLAG}, or {DRY_RUN_FLAG} to write nothing"
        )
    sys.stderr.write(terminal_text(own_question(dry, step)) + " [y/N] ")
    sys.stderr.flush()
    if sys.stdin.readline().strip().casefold() not in _YES_ANSWERS:
        raise typer.Abort


def _execute(
    step: Step,
    step_cls: type[Step],
    session: ProjectSession | None,
    values: Mapping[str, OptionValue],
) -> tuple[BaseModel, int | None]:
    """Run one command's step through the library runner: a view, a dry run or a commit.

    A view runs (`run_view_step`). A writing step first runs its dry run (`commit_step` with
    `DryRun`; an `operation` also runs as a view, so its output is shown); with
    ``--dry-run``, or unbound without ``--yes``, that is all. Otherwise it commits with
    `HumanApproval` carrying the digest of that dry run, after `_approve`.

    Args:
        step (Step): The validated step.
        step_cls (type[Step]): Its class.
        session (ProjectSession | None): The bound project; None is unbound.
        values (Mapping[str, OptionValue]): The option values, for ``--dry-run`` and ``--yes``.

    Returns:
        tuple[BaseModel, int | None]: The output to show (the step's output, or for a
            `files` step the dry run or the commit) and the committed Operation's position.
    """
    from spectrafit.project.agent_actions import resolve_action  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.project.approval import DryRun, HumanApproval  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.project.operations import commit_step, run_view_step  # noqa: PLC0415 -- `sf --help` imports no unit

    if step_cls.effect == "view":
        return run_view_step(step, step_cls.output_model, project=session, door="cli"), None
    step = resolve_action(step, session)  # once, so the commit is of the command it showed
    shown = None
    if step_cls.effect == "operation":
        shown = run_view_step(
            step,
            step_cls.output_model,
            project=session,
            door="cli",
            start_check=values.get(_NO_START_CHECK_PARAMETER) is not True,
        )
    dry = commit_step(step, approval=DryRun(), project=session, gate=None, door="cli")
    yes = values.get(_YES_PARAMETER) is True
    if values.get(_DRY_RUN_PARAMETER) is True or (session is None and not yes):
        return (dry if shown is None else shown), None
    _approve(dry, step, yes=yes)
    digest = None if dry.planned is None else dry.planned.preview_digest
    done = commit_step(
        step,
        approval=HumanApproval(preview_digest=digest, user_asked=not yes),
        project=session,
        gate=None,
        door="cli",
    )
    return (done if shown is None else shown), done.operation_id


def _run_guarded(
    step: Step, step_cls: type[Step], values: Mapping[str, OptionValue]
) -> tuple[BaseModel, int | None]:
    """Bind and run a step for the CLI, so that no exception reaches Typer's own handling.

    Typer turns an `EOFError` into an abort and exits 1 on a broken pipe by itself; any other
    exception of the binding or the step is therefore reported here, with the one line and the
    code `run_cli` gives every exception, and leaves as `typer.Exit`, whose code Typer passes on.

    Args:
        step (Step): The validated step.
        step_cls (type[Step]): Its class.
        values (Mapping[str, OptionValue]): The option values.

    Returns:
        tuple[BaseModel, int | None]: The output to show and the committed Operation's
            position, None when nothing was committed.

    Raises:
        Exit: The step's own exit, whose code passes through, or the exit with the code of
            any other exception, after its line on standard error.
        Abort: A prompt was declined or aborted (exit 1).
    """
    try:
        return _execute(step, step_cls, _bind(values.get(_PROJECT_PARAMETER)), values)
    except (typer.Exit, typer.Abort):
        raise
    except Exception as error:
        _report_error(error, values)
        raise typer.Exit(exit_code(error)) from error


def _command(entry: CommandEntry, resolve: StepResolver) -> Callable[..., None]:
    """Make the Typer callback of one command.

    Args:
        entry (CommandEntry): The command.
        resolve (StepResolver): Returns its step class when the command runs.

    Returns:
        Callable[..., None]: A function whose signature declares the options.
    """

    def command(**values: OptionValue) -> None:
        step_cls = resolve()
        step = _step_input(entry, step_cls, values)
        output, operation_id = _run_guarded(step, step_cls, values)
        from spectrafit.report.longhand.export import LonghandText  # noqa: PLC0415 -- `sf --help` imports no unit

        if values.get(_JSON_PARAMETER) is True:
            _write_json(strict_json(output))
            _tell(*_better_start_lines(output))
        elif isinstance(output, TextView | VerdictView):
            _write_document(output.text)
        elif isinstance(output, LonghandText):
            _write_script(output)
        else:
            _send(_summary(entry, output, operation_id) + "\n")
            lines = [
                *_shown_lines(output),
                *_answer_lines(output, step, values),
                *_next_lines(output, operation_id, values),
            ]
            if lines:
                shown = "\n".join(terminal_line(line) for line in lines)
                _write(*_with_labels(shown, values).split("\n"))
        if isinstance(output, VerdictView) and output.exit_code != OK:
            raise typer.Exit(output.exit_code)

    parameters = _parameters(entry)
    command.__signature__ = inspect.Signature(parameters)  # ty: ignore[missing-attribute]  Typer reads the declared signature
    command.__annotations__ = {parameter.name: parameter.annotation for parameter in parameters}
    command.__name__ = command.__qualname__ = entry.kind
    return command


def _imported(entry: CommandEntry) -> type[Step]:
    """Import the step class a manifest entry names.

    Args:
        entry (CommandEntry): The entry.

    Returns:
        type[Step]: The step class.

    Raises:
        TypeError: The name is not a step of that kind: the manifest is stale, a broken
            contract (exit code `INTERNAL`; `poe cli-manifest --check` catches it first).
    """
    found = getattr(importlib.import_module(entry.module), entry.class_name, None)
    if not (isinstance(found, type) and issubclass(found, Step) and found.kind == entry.kind):
        message = f"{entry.class_name} in {entry.module} is not the step {entry.kind}"
        raise TypeError(message)
    return found


PROMOTE_HELP: Final = (
    "Promote an agent code proposal into procedures/<stem>.py after you read it; needs a "
    "terminal and never takes --yes."
)


ProposalArgument = Annotated[str, typer.Argument(help="The 64 hex digits of the proposal.")]
StemOption = Annotated[str, typer.Option("--to", help="The stem of procedures/<stem>.py.")]
ProjectOption = Annotated[str | None, typer.Option("--project", help="The project folder.")]
AnswerOption = Annotated[bool, typer.Option("--yes", "-y", "--force", hidden=True)]


def promote_code(
    proposal_id: ProposalArgument,
    to: StemOption,
    project: ProjectOption = None,
    yes: AnswerOption = False,  # noqa: FBT002 -- Typer reads the flag from the default
) -> None:
    """Show a proposal at a terminal, ask, and promote it on yes (the CLI door).

    Args:
        proposal_id (ProposalArgument): The proposal.
        to (StemOption): The stem.
        project (ProjectOption): The project folder; else `SPECTRAFIT_PROJECT`.
        yes (AnswerOption): Any answer given ahead is refused (exit 77).

    Raises:
        PromoteRefusedError: No terminal, an answer given ahead, a decline, or a refused promote.
        ProjectBindingError: No project is given.
    """
    from spectrafit.project.promote import (  # noqa: PLC0415 -- `sf --help` imports no unit
        PromoteRefusedError,
        _write_promoted,
        promote_preview,
    )
    from spectrafit.project.session import (  # noqa: PLC0415 -- `sf --help` imports no unit
        ProjectBindingError,
        binding_root,
        open_project,
    )
    from spectrafit.steps.paths import PathPolicy  # noqa: PLC0415 -- `sf --help` imports no unit

    if project == "":
        problem = "--project is empty"
        raise ProjectBindingError(problem, "pass --project <folder>")
    if yes or not (sys.stdin.isatty() and sys.stdout.isatty()):
        problem = "promote-code needs a person at a terminal and takes no answer ahead"
        raise PromoteRefusedError(problem, "run it yourself in a terminal, without --yes")
    root = binding_root(None if project is None else Path(project))
    if root is None:
        problem = "promote-code needs a project"
        raise ProjectBindingError(problem, "pass --project <folder>")
    session = open_project(root, policy=PathPolicy.LOCATE)
    _apply_settings(root)
    preview = promote_preview(session, proposal_id, to)
    _send(terminal_text("\n".join(preview.numbered())) + "\n")
    _write(f"sha256 {preview.proposal_id}, {preview.size} bytes")
    _send(terminal_line(f"Promote it to {preview.target}? [y/N] "))
    if sys.stdin.readline().strip().casefold() not in {"y", "yes"}:
        problem = "the promote was declined"
        raise PromoteRefusedError(problem, "nothing was written")
    _write_promoted(session, preview, door="cli")
    _write(f"promoted {preview.target}")


ACCEPT_HELP: Final = (
    "Accept an open proposal of an agent and commit its step after you read it; needs a terminal "
    "and never takes --yes. Without an id it lists the open proposals."
)

ActionArgument = Annotated[
    int | None, typer.Argument(help="The proposal's operation id; leave it out to list them.")
]


def accept_action(
    proposal_id: ActionArgument = None,
    project: ProjectOption = None,
    yes: AnswerOption = False,  # noqa: FBT002 -- Typer reads the flag from the default
) -> None:
    """Show an agent's open proposal at a terminal, ask, and commit its step on yes.

    The second way to accept a proposal, for a client that cannot ask the user.
    The project is bound under the path policy of the MCP door, because the paths are the
    agent's. The Operation has origin `human`, names the proposal and says a user was asked.

    Args:
        proposal_id (ActionArgument): The proposal; None lists the open ones.
        project (ProjectOption): The project folder; else `SPECTRAFIT_PROJECT`.
        yes (AnswerOption): Any answer given ahead is refused (exit 77).

    Raises:
        ConfirmationNeededError: No terminal, or an answer given ahead; nothing is written.
        ProjectBindingError: No project is given.
        Abort: The user declined; the proposal stays open (exit 1).
    """
    from spectrafit.project.agent_actions import stored_proposals  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.project.agent_words import (  # noqa: PLC0415 -- `sf --help` imports no unit
        MARK,
        agent_words,
        shown,
    )
    from spectrafit.project.approval import DryRun, HumanApproval  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.project.operations import (  # noqa: PLC0415 -- `sf --help` imports no unit
        commit_step,
        consent_text,
        open_proposal,
        proposed_step,
    )
    from spectrafit.project.session import ProjectBindingError  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.steps.paths import PathPolicy  # noqa: PLC0415 -- `sf --help` imports no unit

    session = _bind(project, policy=PathPolicy.STRICT)
    if session is None:
        problem = "accept-action needs a project"
        raise ProjectBindingError(problem, f"pass {PROJECT_FLAG} <folder>")
    if proposal_id is None:
        found = stored_proposals(session.operations.entries())
        waiting = [stored for stored in found if stored.state == "open"]
        for stored in waiting:
            proposal = stored.proposal
            _write(f"{stored.proposal_id}  {proposal.action}  {MARK}{shown(proposal.rationale)}")
        if not waiting:
            _write("no open proposal")
        return
    if yes or not (sys.stdin.isatty() and sys.stdout.isatty()):
        problem = "accept-action needs a person at a terminal and takes no answer ahead"
        raise ConfirmationNeededError(problem, f"run it yourself in a terminal, without {YES_FLAG}")
    stored = open_proposal(session, proposal_id)
    step = proposed_step(stored)
    dry = commit_step(step, approval=DryRun(), project=session, gate=None, door="cli")
    dry = dry.model_copy(update={"proposal_id": proposal_id})
    words = agent_words(step, stored)
    question = consent_text(dry, type(step).summary, blob=type(step).blob, agent=words, full=True)
    _send(terminal_text(question) + " [y/N] ")
    if sys.stdin.readline().strip().casefold() not in _YES_ANSWERS:
        raise typer.Abort
    digest = None if dry.planned is None else dry.planned.preview_digest
    done = commit_step(
        step,
        approval=HumanApproval(preview_digest=digest, user_asked=True, accepts=proposal_id),
        project=session,
        gate=None,
        door="cli",
    )
    _write(f"committed {step.kind} as operation {done.operation_id}")


INIT_HELP: Final = "Make an existing folder a SpectraFit project: create its .spectrafit folder."
SHOW_HELP: Final = "Print the bound project folder and where the binding came from."

FolderArgument = Annotated[str, typer.Argument(help="The project folder; it must exist.")]


def init_project_command(path: FolderArgument) -> None:
    """Create the state folder of a project: ``sf project init <path>``.

    Args:
        path (FolderArgument): The folder; a relative one is read against the working folder.

    Raises:
        ProjectBindingError: The folder is missing, or its state folder would be the
            user-level folder or is a link (from `init_project`).
    """  # noqa: DOC502  # raised by init_project
    from spectrafit.project.session import (  # noqa: PLC0415 -- `sf --help` imports no unit
        STATE_FOLDER,
        init_project,
    )

    project = init_project(Path(path))
    options = shlex.quote(OPTION_EXAMPLES["read", "options"])
    _write(
        f"initialised the project {project.root}",
        f"the project lives in the hidden folder {STATE_FOLDER} there: your data, the results and "
        "how each was made; copy that folder along with your files",
        f"next: sf read read --path <file> --options {options} {PROJECT_FLAG} {shlex.quote(path)}",
    )


def show_project(project: ProjectOption = None) -> None:
    """Print the bound project and its source: ``sf project show``.

    Args:
        project (ProjectOption): The project folder; else `SPECTRAFIT_PROJECT`.

    Raises:
        ProjectBindingError: The folder or the variable cannot be bound (from `_bind`).
    """  # noqa: DOC502  # raised by _bind
    from spectrafit.project.session import PROJECT_ENV  # noqa: PLC0415 -- `sf --help` imports no unit

    session = _bind(project)
    if session is None:
        _write("no project is bound")
        return
    source = PROJECT_FLAG if project is not None else PROJECT_ENV
    _write(f"project {session.project.root} (from {source})")


MODEL_SHOW_HELP: Final = (
    "Print a spec file of the bound project: as written, or with --resolved every default "
    "filled in (the file is a recipe in TOML; its raw signals must be stored)."
)

SpecFileArgument = Annotated[str, typer.Argument(help="The TOML file that holds the spec.")]
ResolvedOption = Annotated[
    bool, typer.Option("--resolved", help="Fill in every default, as the spec is stored.")
]


def show_model(
    path: SpecFileArgument, project: ProjectOption = None, *, resolved: ResolvedOption = False
) -> None:
    """Print a spec file, with every default resolved on request: ``sf model show``.

    The file is a recipe in TOML notation; its reading and writing are those of
    `spectrafit.project.recipe_views`. Without ``--resolved`` the text is printed as written, after
    the file has been read; with it, the text is the recipe written again, so each field that
    the file left out and that has a default is there, and the SpecKey is the file's.

    Args:
        path (SpecFileArgument): The file; a relative one is read against the working folder.
        project (ProjectOption): The project folder; else `SPECTRAFIT_PROJECT`. It holds the
            raw signals the file's inputs name.
        resolved (ResolvedOption): Print the resolved spec instead of the file's own text.

    Raises:
        ProjectBindingError: No project is bound, or the folder cannot be bound.
        RecipeViewError: The file is no recipe, or a raw signal it names is not stored (from
            `load_recipe_file`).
        HumanFileFormatError: The file is not named ``.toml`` (from `load_recipe_file`).
    """  # noqa: DOC502  # the last two by load_recipe_file
    from spectrafit.project.recipe_views import (  # noqa: PLC0415 -- `sf --help` imports no unit
        load_recipe_file,
        recipe_toml,
    )
    from spectrafit.project.session import (  # noqa: PLC0415 -- `sf --help` imports no unit
        ProjectBindingError,
    )

    session = _bind(project)
    if session is None:
        problem = "a spec names stored raw signals, and no project is bound"
        raise ProjectBindingError(
            problem, f"pass {PROJECT_FLAG} <folder> or set SPECTRAFIT_PROJECT"
        )
    recipe = load_recipe_file(Path(path), session.fetch)
    text = recipe_toml(recipe) if resolved else Path(path).read_text(encoding="utf-8")
    _write_document(text.removesuffix("\n"))


CONFIG_HELP: Final = "Print every effective setting with its value and where the value came from."

SetOption = Annotated[
    list[str] | None,
    typer.Option("--set", help="An explicit value, unit.name=value; it wins over every file."),
]
JsonOption = Annotated[bool, typer.Option("--json", help="Print the report as JSON.")]


def show_settings(
    project: ProjectOption = None, set_: SetOption = None, *, json_output: JsonOption = False
) -> None:
    """Print the effective settings and their sources: ``sf config show``.

    Args:
        project (ProjectOption): The project folder; else `SPECTRAFIT_PROJECT`.
        set_ (SetOption): Explicit ``unit.name=value`` arguments, the first level of the order.
        json_output (JsonOption): Print the `SettingsReport` as JSON, as MCP returns it.

    Raises:
        Exit: A file, a variable or an argument is refused: every setting is printed with the
            value that applies, then one line per refused place, and the code of the first.
    """
    from spectrafit.project.settings import (  # noqa: PLC0415 -- `sf --help` imports no unit
        Refused,
        SettingsError,
        parse_argument,
        resolve_settings,
    )

    session = _bind(project, quiet=True)
    arguments: dict[str, bool | int | float | str] = {}
    refused: list[Refused] = []
    for text in set_ or ():
        try:
            arguments.update([parse_argument(text)])
        except SettingsError as error:
            refused.append(("the argument", error))
    report, others = resolve_settings(
        project_root=None if session is None else session.project.root, arguments=arguments
    )
    if json_output:
        _write_json(strict_json(report))
    else:
        _write(*report.lines())
    refused += others
    for place, error in refused:
        _report_error(SettingsError(f"{error.problem}; {place} is left out", error.next_step))
    if refused:
        raise typer.Exit(exit_code(refused[0][1]))


WATCH_HELP: Final = (
    "Watch a folder of the bound project: each new file that stayed unchanged for --stable-polls "
    "polls is read, fitted and stored once; a file whose hash the project already holds is "
    "skipped, whatever --options and --model it was fitted with. A file whose axis looks like the "
    "wrong column is not stored and waits for a watch with other --options; if one waits after "
    "--ticks polls, the exit code is 65. A stored fit's warnings go to "
    "standard error, as with `sf fit`. Stops after --ticks polls, else on Ctrl-C. `sf show result` "
    "shows the result stored last."
)

_NO_LABEL: Final = "SIGNAL_ID"
"""What stands for the id of a signal without a label in a command the watch names."""

_MOST_FITS_NAMED: Final = 3
"""Most signals of a waiting file the watch writes a fit command for."""

_MOST_FILES_NAMED: Final = 10
"""Most waiting files the last line of a watch names."""

WatchFolderOption = Annotated[
    str, typer.Option("--folder", help="The folder to watch, relative to the project.")
]
WatchPatternOption = Annotated[str, typer.Option("--pattern", help="File name glob.")]
WatchOptionsOption = Annotated[
    str, typer.Option("--options", help="The column options of the files, as JSON or @file.")
]
WatchModelOption = Annotated[
    str, typer.Option("--model", help="The model every signal is fitted with, as JSON or @file.")
]
WatchPollsOption = Annotated[
    int, typer.Option("--stable-polls", help="Polls a file must stay unchanged; at least 2.")
]
WatchIntervalOption = Annotated[
    float, typer.Option("--interval", help="Seconds between two polls.")
]
WatchTicksOption = Annotated[
    int | None, typer.Option("--ticks", help="Polls to make; without it, until Ctrl-C.")
]


def watch_command(  # noqa: PLR0913  # one parameter per option of the command
    folder: WatchFolderOption,
    options: WatchOptionsOption,
    model: WatchModelOption,
    *,
    project: ProjectOption = None,
    pattern: WatchPatternOption = "*",
    stable_polls: WatchPollsOption = 2,
    interval: WatchIntervalOption = 10.0,
    ticks: WatchTicksOption = None,
) -> None:
    """Watch a folder and fit what arrives: ``sf watch``.

    Args:
        folder (WatchFolderOption): The folder, relative to the project.
        options (WatchOptionsOption): `ColumnsOptions` as JSON or ``@file``.
        model (WatchModelOption): `FitModel` as JSON or ``@file``.
        project (ProjectOption): The project folder; else `SPECTRAFIT_PROJECT`.
        pattern (WatchPatternOption): File name glob.
        stable_polls (WatchPollsOption): Polls a file must stay unchanged.
        interval (WatchIntervalOption): Seconds between polls.
        ticks (WatchTicksOption): Polls to make; None runs until interrupted.

    Raises:
        ProjectBindingError: No project is bound, or the folder cannot be bound.
        Exit: With `DATA` when a file waits after the last poll.
    """
    from spectrafit.cli.watch import run_watch  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.fitting.start_check import SINGLE_FITS_ONLY  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.model.components import FitModel  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.project.session import (  # noqa: PLC0415 -- `sf --help` imports no unit
        ProjectBindingError,
    )
    from spectrafit.reading.columns import ColumnsOptions  # noqa: PLC0415 -- `sf --help` imports no unit

    session = _bind(project)
    if session is None:
        problem = "a folder is watched only inside a bound project"
        raise ProjectBindingError(
            problem, f"pass {PROJECT_FLAG} <folder> or set SPECTRAFIT_PROJECT"
        )

    by_hand = _by_hand(folder, options, model, project)
    waiting: tuple[str, ...] = ()
    told = False

    def show(report: TickReport) -> None:
        nonlocal waiting, told
        waiting = report.still_waiting
        _show_tick(report, by_hand)
        if report.submitted and not told:
            told = True
            _write(f"fits of this watch: {SINGLE_FITS_ONLY}")

    try:
        run_watch(
            session,
            folder,
            _model_option("--options", ColumnsOptions, options),
            _model_option("--model", FitModel, model),
            pattern=pattern,
            stable_polls=stable_polls,
            interval=interval,
            ticks=ticks,
            on_tick=show,
        )
    finally:
        if waiting:
            _tell(_waiting_at_the_end(waiting))
    if waiting:
        raise typer.Exit(DATA)


def _show_tick(report: TickReport, by_hand: Callable[[WaitingFile], tuple[str, ...]]) -> None:
    """Write what one tick of a watch did: decisions to standard output, the rest to the error.

    A file that waits has one entry in the tick that found it and none in the ticks after it.

    Args:
        report (TickReport): The tick.
        by_hand (Callable[[WaitingFile], tuple[str, ...]]): What to do about a file that waits.
    """
    for decision in report.decisions:
        if decision.path not in report.still_waiting:
            _write(f"{decision.action} {decision.path}: {decision.reason}")
    for held in report.waiting:
        _tell(f"waiting {held.path}: {held.reason}", *by_hand(held))
    for line in report.failed:
        _tell(f"failed {line.path}: {line.reason}")
    for part in report.failed_signals:
        _tell(f"failed {part.path}, signal {part.signal}: {part.reason}")
    for shown in report.warned_signals:
        _tell(f"warning {shown.path}, signal {shown.signal}: {shown.kind}: {shown.message}")


def _by_hand(
    folder: str, options: str, model: str, project: str | None
) -> Callable[[WaitingFile], tuple[str, ...]]:
    """Make the function that says what to do about a file that waits.

    The commands repeat the options of the watch as they were given, so an ``@file`` stays one.

    Args:
        folder (str): The watched folder.
        options (str): The column options, as given.
        model (str): The model, as given.
        project (str | None): The project, as given; None for one bound by the environment.

    Returns:
        Callable[[WaitingFile], tuple[str, ...]]: Gives the lines below the warning of a file:
            how to have the watch take it, then the read and one fit per signal, at most
            `_MOST_FITS_NAMED`, for a person who knows that the axis is right.
    """
    bound = "" if project is None else f" {PROJECT_FLAG} {shlex.quote(project)}"

    def lines(held: WaitingFile) -> tuple[str, ...]:
        path = shlex.quote(held.path if folder == "." else f"{folder}/{held.path}")
        read = f"  sf read read{bound} --path {path} --options {shlex.quote(options)}"
        fits = tuple(
            f"  sf fit fit{bound} --source {shlex.quote(label)} --model {shlex.quote(model)}"
            for label in (held.labels or (_NO_LABEL,))[:_MOST_FITS_NAMED]
        )
        after = ["Then store the result as the fit says."]
        if held.labels:
            after.append(
                "If another file of the project has a signal of the same name, give the id in "
                f"place of the name: the read shows it as content_id with {JSON_OUTPUT_FLAG}."
            )
        else:
            after.append(
                f"{_NO_LABEL} is the content_id that the read shows with {JSON_OUTPUT_FLAG}."
            )
        if len(held.labels) > _MOST_FITS_NAMED:
            after.append(
                f"The file has {len(held.labels)} signals; fit the others in the same way."
            )
        first = (
            "Nothing of this file is stored. If the warning is right, start the watch again with "
            "corrected --options. If the axis is right as it is, read and fit the file yourself:"
        )
        return (first, read, *fits, " ".join(after))

    return lines


def _waiting_at_the_end(paths: Sequence[str]) -> str:
    """Name the files that wait when a watch ends.

    Args:
        paths (Sequence[str]): The files, at least one.

    Returns:
        str: One line with the first files and the number of the others.
    """
    named = ", ".join(paths[:_MOST_FILES_NAMED])
    more = len(paths) - _MOST_FILES_NAMED
    others = f" and {more} more" if more > 0 else ""
    return f"waiting at the end: {named}{others}; nothing of what waits is stored or fitted"


WORKER_HELP: Final = (
    "Run one shard of a batch. It takes no argument: SPECTRAFIT_RUN_MANIFEST and the task "
    "number point it at its work. A refused manifest or shard exits 65."
)


def worker_command() -> None:
    """Run one shard of a batch, as ``python -I -m spectrafit.fitting._worker`` does: ``sf worker``.

    Raises:
        Exit: With `DATA` when the worker refuses its manifest or shard, after
            the worker's line on standard error.
    """
    from spectrafit.fitting import _worker  # noqa: PLC0415 -- `sf --help` imports no unit

    code, error = _worker.main((), os.environ, _worker.stop_on_sigterm())
    if code != OK:
        _tell(error.removesuffix("\n"))
        raise typer.Exit(DATA)


MCP_HELP: Final = "Serve the MCP server over stdio, as `python -m spectrafit.mcp` does."

UnitsOption = Annotated[
    list[str] | None,
    typer.Option("--units", help="Unit prefixes to serve, e.g. fit,prep; else SPECTRAFIT_UNITS."),
]


AgentCommitsOption = Annotated[
    bool,
    typer.Option(
        "--allow-agent-commits",
        help="Let an agent commit its own proposals where the client cannot ask you.",
    ),
]


OutputSchemasOption = Annotated[
    bool,
    typer.Option("--output-schemas", help="List the schema of each tool's results too."),
]


def mcp_command(
    project: ProjectOption = None,
    units: UnitsOption = None,
    allow_agent_commits: AgentCommitsOption = False,  # noqa: FBT002 -- Typer reads the flag from the default
    output_schemas: OutputSchemasOption = False,  # noqa: FBT002 -- Typer reads the flag from the default
) -> None:
    """Serve MCP over stdio: ``sf mcp``.

    The server is the other door, so this one starts it as its own process and imports nothing
    of it (the doors are independent layers). The process shares the standard streams; ``-P``
    keeps the working folder off its import path.

    Args:
        project (ProjectOption): The project folder; else `SPECTRAFIT_PROJECT`.
        units (UnitsOption): Each value one unit prefix or a comma-separated list.
        allow_agent_commits (AgentCommitsOption): Without it, a proposal waits for
            ``sf project accept-action`` at a client that cannot ask the user.
        output_schemas (OutputSchemasOption): Without it, the tool list leaves them out.

    Raises:
        Exit: With the server's code when it is not 0.
    """
    argv = [sys.executable, "-P", "-m", "spectrafit.mcp"]
    if project is not None:
        argv.append(f"--project={project}")
    argv += [f"--units={value}" for value in units or ()]
    if allow_agent_commits:
        argv.append("--allow-agent-commits")
    if output_schemas:
        argv.append("--output-schemas")
    code = subprocess.call(argv)  # noqa: S603  this interpreter and our own module, no shell
    if code != OK:
        raise typer.Exit(code)


def _help(entry: CommandEntry) -> str:
    """Give a command's help: its summary, led by the extra it needs.

    The mark leads, so the one-line listing of `sf <unit> --help` shows it before any cut.

    Args:
        entry (CommandEntry): The command.

    Returns:
        str: The summary, or ``[needs the <extra> extra] <summary>``.
    """
    if entry.requires_extra is None:
        return entry.summary
    return f"[needs the {entry.requires_extra} extra] {entry.summary}"


PROGRAM_HELP: Final = (
    "SpectraFit 2: spectrum fitting with verified numbers. One group per unit.\n\n"
    "\b\nFrom a data file to a report with its plot, in this order:\n"
    "  sf project init, sf read read, sf fit fit, sf project commit,\n"
    "  sf report write-report"
)
"""The text of ``sf --help``; the marked paragraph is not wrapped again."""


def _installed(distribution: str) -> str:
    """Name a distribution with its installed version, read without importing it.

    Args:
        distribution (str): The distribution name.

    Returns:
        str: ``<name> <version>``, or ``<name> is not installed``.
    """
    from importlib import metadata  # noqa: PLC0415  only `--version` reads the metadata

    try:
        return f"{distribution} {metadata.version(distribution)}"
    except metadata.PackageNotFoundError:
        return f"{distribution} is not installed"


def _show_versions(wanted: bool) -> None:  # noqa: FBT001 -- Typer passes the flag's value
    """Print the version of SpectraFit and of spectrafit-core, then end the run.

    Args:
        wanted (bool): Whether `VERSION_FLAG` was given.

    Raises:
        Exit: With `OK` after the two lines.
    """
    if wanted:
        _write(_installed("SpectraFit"), _installed(_CORE_DISTRIBUTION))
        raise typer.Exit


VersionOption = Annotated[
    bool,
    typer.Option(
        VERSION_FLAG,
        callback=_show_versions,
        is_eager=True,
        help="Print the versions of SpectraFit and spectrafit-core.",
    ),
]


def _root(*, debug: DebugOption = False, version: VersionOption = False) -> None:
    """Take the options that stand before the command.

    Args:
        debug (DebugOption): Show the traceback of a failure.
        version (VersionOption): Handled by `_show_versions` before this runs.
    """
    del version
    _DEBUG.set(debug)


def _name_listing(unit: str, commands: Sequence[tuple[str, str]]) -> str:
    r"""Write the compact command list of a unit group: names in columns, no summaries.

    A command that needs an optional extra keeps its mark on a line of its own.

    Args:
        unit (str): The group's name.
        commands (Sequence[tuple[str, str]]): Each command's name and help.

    Returns:
        str: A paragraph the help formatter does not rewrap (``\b``).
    """
    marked = {name: text.partition("]")[0] + "]" for name, text in commands if text.startswith("[")}
    plain = sorted(name for name, _ in commands if name not in marked)
    rows = [
        "".join(name.ljust(_COLUMN_WIDTH) for name in plain[start : start + _COLUMNS]).rstrip()
        for start in range(0, len(plain), _COLUMNS)
    ]
    rows += [f"{name} {mark}" for name, mark in sorted(marked.items())]
    listed = "\n".join(f"  {row}" for row in rows)
    hint = f"Run '{PROGRAM} {unit} COMMAND {HELP_FLAG}' for what a command does."
    return f"\b\nCommands:\n{listed}\n\n{hint}"


def _fit_one_screen(group: typer.Typer) -> None:
    """List a group compactly when one line per command would not fit a screen.

    A group of more than `MOST_LISTED_COMMANDS` commands hides them from the list and names
    them in columns after the options; each command runs and has its help as before.

    Args:
        group (typer.Typer): A unit group with every command added.
    """
    commands = group.registered_commands
    if len(commands) <= MOST_LISTED_COMMANDS:
        return
    for command in commands:
        command.hidden = True
    group.info.epilog = _name_listing(
        str(group.info.name), [(str(command.name), str(command.help)) for command in commands]
    )


def cli_from_entries(commands: Iterable[tuple[CommandEntry, StepResolver]]) -> typer.Typer:
    """Build the `sf` application from command entries: one group per unit, one command per step.

    Args:
        commands (Iterable[tuple[CommandEntry, StepResolver]]): Each command with the function
            that returns its step class.

    Returns:
        typer.Typer: The application; every unit group is present, also an empty one.
    """
    app = typer.Typer(
        name=PROGRAM,
        help=PROGRAM_HELP,
        no_args_is_help=True,
        add_completion=False,
        pretty_exceptions_enable=False,
        rich_markup_mode=None,
    )
    app.callback(help=PROGRAM_HELP)(_root)
    groups = {
        unit: typer.Typer(
            name=unit,
            help=f"The steps of the {unit} unit.",
            no_args_is_help=True,
            rich_markup_mode=None,
        )
        for unit in UNITS
    }
    listed = tuple(commands)
    for entry, resolve in listed:
        groups[entry.unit].command(name=entry.command, help=_help(entry))(_command(entry, resolve))
    groups["project"].command(name="promote-code", help=PROMOTE_HELP)(promote_code)
    groups["project"].command(name="accept-action", help=ACCEPT_HELP)(accept_action)
    groups["project"].command(name="init", help=INIT_HELP)(init_project_command)
    groups["project"].command(name="show", help=SHOW_HELP)(show_project)
    groups["model"].command(name="show", help=MODEL_SHOW_HELP)(show_model)
    for group in groups.values():
        _fit_one_screen(group)
        app.add_typer(group)
    _add_aliases(app, listed)
    return app


def _add_config(app: typer.Typer) -> None:
    """Add ``sf config show``.

    Args:
        app (typer.Typer): The application.
    """
    config = typer.Typer(
        name="config", help="The effective settings.", no_args_is_help=True, rich_markup_mode=None
    )
    config.command(name="show", help=CONFIG_HELP)(show_settings)
    app.add_typer(config)


def _add_watch(app: typer.Typer) -> None:
    """Add ``sf watch``.

    Args:
        app (typer.Typer): The application.
    """
    app.command(name="watch", help=WATCH_HELP)(watch_command)


def _add_worker(app: typer.Typer) -> None:
    """Add ``sf worker``, the worker of a batch.

    Args:
        app (typer.Typer): The application.
    """
    app.command(name="worker", help=WORKER_HELP)(worker_command)


def _add_mcp(app: typer.Typer) -> None:
    """Add ``sf mcp``, the MCP server over stdio.

    Args:
        app (typer.Typer): The application.
    """
    app.command(name="mcp", help=MCP_HELP)(mcp_command)


_OWN_COMMANDS: Final[Mapping[str, Callable[[typer.Typer], None]]] = MappingProxyType(
    {"watch": _add_watch, "worker": _add_worker, "mcp": _add_mcp, "config": _add_config}
)
"""The adder of each word of `COMMAND_ALIASES` that runs no step."""


def _add_aliases(app: typer.Typer, commands: Sequence[tuple[CommandEntry, StepResolver]]) -> None:
    """Add the words of `COMMAND_ALIASES`, listed in ``sf --help``.

    An alias runs the same command as its unit group's, built from the same entry; an alias
    whose kind is not among the commands is left out. A word that maps to a kind is the bare
    command ``sf <word>``; a word that maps to names is the group ``sf <word> <name>``; a word
    that maps to None is a command of the door itself.

    Args:
        app (typer.Typer): The application.
        commands (Sequence[tuple[CommandEntry, StepResolver]]): Every command.
    """
    by_kind = {entry.kind: (entry, resolve) for entry, resolve in commands}
    for word, aliases in COMMAND_ALIASES.items():
        if aliases is None:
            _OWN_COMMANDS[word](app)
            continue
        if isinstance(aliases, str):
            if aliases in by_kind:
                entry, resolve = by_kind[aliases]
                app.command(name=word, help=entry.summary)(_command(entry, resolve))
            continue
        group = typer.Typer(
            name=word, help=f"The {word} commands.", no_args_is_help=True, rich_markup_mode=None
        )
        for name, kind in aliases.items():
            if kind in by_kind:
                entry, resolve = by_kind[kind]
                group.command(name=name, help=entry.summary)(_command(entry, resolve))
        app.add_typer(group)


def build_cli(steps: Iterable[type[Step]]) -> typer.Typer:
    """Build the `sf` application for any step classes at run time.

    Args:
        steps (Iterable[type[Step]]): The step classes.

    Returns:
        typer.Typer: One command per step in its unit's group.
    """
    return cli_from_entries((command_entry(step_cls), _resolver(step_cls)) for step_cls in steps)


def _resolver(step_cls: type[Step]) -> StepResolver:
    """Return the resolver of a step class that is already imported.

    Args:
        step_cls (type[Step]): The class.

    Returns:
        StepResolver: Returns the class.
    """
    return lambda: step_cls


def _manifest_resolver(entry: CommandEntry) -> StepResolver:
    """Return the resolver that imports a manifest entry's step class when it runs.

    Args:
        entry (CommandEntry): The entry.

    Returns:
        StepResolver: Imports and checks the class.
    """
    return lambda: _imported(entry)


def _interrupted(error: BaseException) -> bool:
    """Tell whether an abort was caused by Ctrl-C.

    The vendored click raises its prompt's `Abort` ``from None``, so the KeyboardInterrupt
    is the context there and the cause elsewhere; both are read.

    Args:
        error (BaseException): The abort.

    Returns:
        bool: True if its cause, else its context, is a KeyboardInterrupt.
    """
    origin = error.__cause__ if error.__cause__ is not None else error.__context__
    return isinstance(origin, KeyboardInterrupt)


def exit_code(error: BaseException) -> int:
    """Map an exception that reached the door to its exit code.

    Args:
        error (BaseException): The exception.

    Returns:
        int: `USAGE` for a usage error, `INTERRUPTED` or `ABORTED` for an abort (by its
            cause), `INTERRUPTED` for Ctrl-C, the table entry of an own error, else
            `INTERNAL`.
    """
    match error:
        case UsageError():
            return USAGE
        case typer.Abort():
            return INTERRUPTED if _interrupted(error) else ABORTED
        case KeyboardInterrupt():
            return INTERRUPTED
        case _:
            return exit_code_of_class(type(error))


def _message(error: BaseException) -> str:
    """Return the one line standard error gets for an exception.

    Args:
        error (BaseException): The exception.

    Returns:
        str: ``str(error)`` of an own error unchanged; the help of a group called
            without a command; the usage text of a usage error; a fixed line for an abort;
            the class name only for anything else, so no path or value leaks.
    """
    match error:
        case SpectraFitError():
            return _for_stderr(str(error))
        case NoArgsIsHelpError():
            return error.format_message()
        case UsageError():
            return f"Usage error: {error.format_message()}"
        case typer.Abort() | KeyboardInterrupt():
            return "Aborted."
        case _:
            name = type(error).__name__
            return f"Internal error ({name}). Next step: report it with the command you ran."


def _for_stderr(text: str) -> str:
    """Fit a library message to the encoding of standard error.

    Only the arrow of the ASCII guard is replaced; an ASCII text is returned as it is, so no
    unit module is imported for it.

    Args:
        text (str): The message.

    Returns:
        str: The message, with ``->`` for the arrow where standard error cannot show it.
    """
    if text.isascii():
        return text
    from spectrafit.model.ascii_names import for_stream  # noqa: PLC0415 -- `sf --help` imports no unit

    return for_stream(text, sys.stderr.encoding or "utf-8")


def _report_error(error: BaseException, values: Mapping[str, OptionValue] | None = None) -> None:
    """Write what standard error gets for a failure: its line, after the traceback on request.

    Args:
        error (BaseException): The exception.
        values (Mapping[str, OptionValue] | None): The options of the command that failed, so a
            signal the line names gets its label; None outside a command.
    """
    if _DEBUG.get() and not isinstance(error, NoArgsIsHelpError):
        sys.stderr.write(terminal_traceback(error))
    line = _error_line(error)
    named = isinstance(error, SpectraFitError) and values is not None
    sys.stderr.write((_with_labels(line, values) if named else line) + "\n")


def _error_line(error: BaseException) -> str:
    """Return the line standard error gets for an exception, in the danger colour on a terminal.

    Args:
        error (BaseException): The exception.

    Returns:
        str: `_message` of the error, painted `danger` for standard error; the help of a group
            called without a command is not an error line and stays plain.
    """
    message = _message(error)
    if isinstance(error, NoArgsIsHelpError):
        return message
    lined = isinstance(error, SpectraFitError) and error.own_lines
    shown = terminal_text(message) if lined else terminal_line(message)
    return paint(shown, "danger", sys.stderr)


def run_cli(app: typer.Typer, args: Sequence[str] | None = None) -> int:
    """Run a Typer application without Typer's own exit handling and return the exit code.

    Args:
        app (typer.Typer): The application.
        args (Sequence[str] | None): The arguments; None reads ``sys.argv``.

    Returns:
        int: `OK`, the code of `typer.Exit` (``--help`` gives `OK`), or the code of the
            exception that ended the run; its message is one line on standard error.
    """
    command = typer.main.get_command(app)
    # Typer would read sys.argv itself and on Windows replace *, ~ and $NAME, also in quotes.
    given = list(sys.argv[1:] if args is None else args)
    debug = _DEBUG.set(False)
    settings_root = SETTINGS_ROOT.set(None)
    named_root = NAMED_ROOT.set(_named_project(given))
    try:
        returned = command.main(args=given, prog_name=PROGRAM, standalone_mode=False)
    except (Exception, KeyboardInterrupt) as error:  # noqa: BLE001  every exception gets a code
        _report_error(error)
        return exit_code(error)
    finally:
        _DEBUG.reset(debug)
        SETTINGS_ROOT.reset(settings_root)
        NAMED_ROOT.reset(named_root)
    return returned if isinstance(returned, int) else OK


app: typer.Typer = cli_from_entries((entry, _manifest_resolver(entry)) for entry in MANIFEST)
"""The `sf` application of the in-tree steps."""


def main(args: Sequence[str] | None = None) -> int:
    """Run `app` with the exit codes of the table; the console script `sf` names this function.

    A `typer.Typer` called directly runs in Typer's standalone mode, which sets its own codes
    (usage 2) and prints tracebacks, so the script runs `run_cli` instead; the class-shape rule
    forbids a Typer subclass with its own call. Warnings the library logs during the run reach
    standard error (`warnings_on_stderr`).

    Args:
        args (Sequence[str] | None): The arguments; None reads ``sys.argv``.

    Returns:
        int: The exit code.
    """
    with warnings_on_stderr():
        return run_cli(_application_for(sys.argv[1:] if args is None else args), args)


def _application_for(args: Sequence[str]) -> typer.Typer:
    """Choose the application for a command line: the cached one, or one with run-time steps.

    The cache `app` serves every command it lists, every help of the program and of a group
    (``sf <unit> --help``) and every usage error, without importing a unit module;
    such a help lists the cached commands only. Only a command of a unit group that the cache
    does not list builds the application again with the registered steps appended after the
    cache, so a step registered at run time (a plugin) is a command too.

    Args:
        args (Sequence[str]): The arguments without the program name.

    Returns:
        typer.Typer: `app`, or the application of the cache and the run-time steps.
    """
    cached = {(entry.unit, entry.command) for entry in MANIFEST}
    if list(args[:1]) == [DEBUG_FLAG]:
        args = args[1:]
    if len(args) < _GROUP_AND_COMMAND or args[0] not in UNITS or args[1].startswith("-"):
        return app
    if (args[0], args[1]) in cached:
        return app
    known = {entry.kind for entry in MANIFEST}
    run_time = [step_cls for step_cls in registered_steps() if step_cls.kind not in known]
    return cli_from_entries(
        [
            *((entry, _manifest_resolver(entry)) for entry in MANIFEST),
            *((command_entry(step_cls), _resolver(step_cls)) for step_cls in run_time),
        ]
    )
