"""Effective settings: one precedence for the library, the CLI, the notebook and MCP.

A setting is declared once in `DECLARATIONS`: its unit table (one of the eight activity units),
its name, its type and built-in default, and whether it can change a number. The value of a setting
is the first of these that holds one:

1. the explicit argument of the call;
2. the environment variable ``SPECTRAFIT_<UNIT>_<NAME>``;
3. the project file ``spectrafit.toml`` at the project root, the table of the unit;
4. the settings file of the user-level folder (`user_home`), same tables;
5. the built-in default.

A setting that can change a number (``changes_number``) is part of the stored spec:
only the explicit argument, which is the step's own field, and its built-in default give it a
value. The environment is never read for it, and a key of either file that names one is refused
with a `SettingsError` that names the key and the file, so no file or variable of the machine can
move a stored result. `resolve_settings` leaves a refused place out and keeps the others, for
the programs and the display; `effective_settings` raises. Both files are read-only here:
SpectraFit never writes them.

A variable that begins like that of a setting and that nothing reads is named in the report, never
with its value: it is probably misspelled.

`resolve_settings` is the one function; each door only renders its `SettingsReport`.
Each declaration carries its state (`SettingState`): a setting is read by the package, or nothing
reads it yet and the declaration says what is missing, or it is a default of the fit step. A
reader names its key as a text of its own, which a test compares with the states. The readers are
`apply_log_level` here and ``colour_enabled`` of the CLI.
The setting names, the user file name and the variable names are part of the file format.
"""

import json
import logging
import math
import os
import stat
import tomllib
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import ClassVar, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

from spectrafit.errors import KEPT, SpectraFitError, set_program_log_level
from spectrafit.project.home import user_home
from spectrafit.project.paths import ProjectPathError
from spectrafit.schema.io import checked_toml
from spectrafit.steps import UNITS, Unit

type SettingValue = bool | int | float | str
"""A setting value: the closed set of types a setting can have."""

type SettingKind = Literal["bool", "int", "float", "text"]
"""The type of a setting."""

type Level = Literal["argument", "environment", "project-file", "user-folder", "default"]
"""Where a value came from, in the order of precedence."""

type SettingState = Literal["in effect", "no effect yet", "fit step default"]
"""Whether a setting does something: see `SettingDeclaration.state`."""

_LOG: Final = logging.getLogger(__name__)

PROJECT_FILE: Final = "spectrafit.toml"
"""The project settings file, at the project root."""

USER_FILE: Final = "settings.toml"
"""The settings file inside the user-level folder."""

ENV_PREFIX: Final = "SPECTRAFIT_"
"""Prefix of the variable of every setting."""

OTHER_VARIABLES: Final = frozenset(
    {
        "SPECTRAFIT_DATA_ROOT",
        "SPECTRAFIT_HOME",
        "SPECTRAFIT_PROFILE",
        "SPECTRAFIT_PROJECT",
        "SPECTRAFIT_RUN_MANIFEST",
        "SPECTRAFIT_UNITS",
    }
)
"""The variables with this prefix that are no setting and that the package or its engine reads.

The engine reads ``SPECTRAFIT_PROFILE``, which switches its time report on.
"""

MAX_FILE_BYTES: Final = 1 << 20
"""Largest settings file read; a larger one is refused before it is parsed."""

_NO_FOLLOW: Final = getattr(os, "O_NOFOLLOW", 0)
_NO_BLOCK: Final = getattr(os, "O_NONBLOCK", 0)
"""Opens a named pipe without waiting for a writer, so that it is refused unread."""
_TRUE_TEXT: Final = frozenset({"1", "true"})
_FALSE_TEXT: Final = frozenset({"0", "false"})
MAX_INTEGER: Final = 2**53
"""Largest integer of a setting: every JSON reader keeps it exact, and it can always be printed."""

_SHOWN_KEY: Final = 80
"""Longest key a refusal quotes; a key with a control character is quoted escaped."""


class SettingsError(SpectraFitError, ValueError):
    """A setting or a settings file is refused.

    Raised for a key of a settings file that changes a number or is unknown, a value of the
    wrong type or outside its range, a file that is not TOML or too large, and an unknown
    argument. The message names the key and the file or variable, never a path.

    Attributes:
        key (str): The key, ``unit.name`` or the table; empty when no key is meant.
        source (str): The file name, variable or ``argument`` the key came from.
    """

    def __init__(self, problem: str, next_step: str, *, key: str = "", source: str = "") -> None:
        """Store the problem, the next step and what was refused.

        Args:
            problem (str): What went wrong.
            next_step (str): What the reader can do about it.
            key (str): The refused key.
            source (str): The file, variable or ``argument`` it came from.
        """
        super().__init__(problem, next_step)
        self.key: str = key
        self.source: str = source


class SettingDeclaration(BaseModel):
    """One setting a unit declares.

    Attributes:
        unit (Unit): The unit, and the table of both files.
        name (str): The name inside the table.
        kind (SettingKind): The type; ``float`` takes an integer, ``bool`` only a boolean.
        default (SettingValue): The built-in default, of that type.
        changes_number (bool): True if the value can change a stored number.
        choices (tuple[str, ...]): The admitted texts of a ``text`` setting; empty for any.
        minimum (int | float | None): The smallest admitted value of a number; None for none.
        summary (str): One line for a person.
        state (SettingState): ``in effect``: the package reads the value; ``no effect yet``:
            nothing reads it; ``fit step default``: the default of a field of the fit step,
            which files and variables cannot change.
        missing (str): For ``no effect yet``, one sentence on what is missing; else empty.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    unit: Unit
    name: str
    kind: SettingKind
    default: SettingValue
    changes_number: bool = False
    choices: tuple[str, ...] = ()
    minimum: int | float | None = None
    summary: str
    state: SettingState
    missing: str = ""

    @model_validator(mode="after")
    def _state_fits(self) -> Self:
        """Refuse a state that contradicts the rest of the declaration.

        Returns:
            Self: The declaration.

        Raises:
            ValueError: A sentence of what is missing without ``no effect yet`` or the other
                way round, or ``fit step default`` for a setting that changes no number or the
                other way round.
        """
        if bool(self.missing) != (self.state == "no effect yet"):
            message = f"{self.name}: missing is written for 'no effect yet' and only for it"
            raise ValueError(message)
        if self.changes_number != (self.state == "fit step default"):
            message = f"{self.name}: a fit step default is exactly a setting that changes a number"
            raise ValueError(message)
        return self

    @property
    def key(self) -> str:
        """The key ``unit.name``.

        Returns:
            str: The key.
        """
        return f"{self.unit}.{self.name}"

    @property
    def variable(self) -> str:
        """The environment variable of the setting.

        Returns:
            str: ``SPECTRAFIT_<UNIT>_<NAME>`` in capitals.
        """
        return f"{ENV_PREFIX}{self.unit}_{self.name}".upper()


def _text(  # noqa: PLR0913  # one parameter per field of a declaration
    unit: Unit,
    name: str,
    default: str,
    summary: str,
    choices: tuple[str, ...] = (),
    *,
    missing: str = "",
) -> SettingDeclaration:
    return SettingDeclaration(
        unit=unit,
        name=name,
        kind="text",
        default=default,
        choices=choices,
        summary=summary,
        state="no effect yet" if missing else "in effect",
        missing=missing,
    )


def _whole(
    unit: Unit, name: str, default: int, summary: str, *, missing: str = ""
) -> SettingDeclaration:
    return SettingDeclaration(
        unit=unit,
        name=name,
        kind="int",
        default=default,
        minimum=1,
        summary=summary,
        state="no effect yet" if missing else "in effect",
        missing=missing,
    )


DECLARATIONS: Final[tuple[SettingDeclaration, ...]] = (
    _whole(
        "read",
        "preview_rows",
        20,
        "Rows of a table a read prints as its preview.",
        missing="no read command prints rows of a table yet",
    ),
    _whole(
        "prepare",
        "preview_points",
        500,
        "Points a preview of a prepared signal draws.",
        missing="no command draws a preview of a prepared signal yet",
    ),
    _text(
        "model",
        "expression_style",
        "unicode",
        "How a model expression is written for a person.",
        ("ascii", "unicode"),
        missing="no output writes an expression in a chosen style yet",
    ),
    SettingDeclaration(
        unit="fit",
        name="progress",
        kind="bool",
        default=False,
        summary="Whether a long fit reports its progress.",
        state="no effect yet",
        missing="a fit reports no progress yet",
    ),
    SettingDeclaration(
        unit="fit",
        name="kind",
        kind="text",
        default="trf",
        changes_number=True,
        choices=("trf", "lm"),
        summary="The solver of a fit; a field of the fit step, so part of the spec.",
        state="fit step default",
    ),
    SettingDeclaration(
        unit="fit",
        name="iteration_limit",
        kind="int",
        default=200,
        changes_number=True,
        minimum=1,
        summary="The iteration limit of a fit; part of the spec.",
        state="fit step default",
    ),
    SettingDeclaration(
        unit="fit",
        name="convergence_tolerance",
        kind="float",
        default=1e-12,
        changes_number=True,
        minimum=0.0,
        summary="The convergence tolerance of a fit; part of the spec.",
        state="fit step default",
    ),
    _whole(
        "assess",
        "top_warnings",
        5,
        "Warnings an assessment lists before it counts the rest.",
        missing="every warning is listed; nothing shortens the list yet",
    ),
    _text(
        "show",
        "figure_format",
        "svg",
        "File format of a saved figure.",
        ("svg", "png", "pdf"),
        missing="no sf command saves a figure yet",
    ),
    _whole(
        "show",
        "dpi",
        300,
        "Dots per inch of a raster figure.",
        missing="no sf command saves a figure yet",
    ),
    _text(
        "show",
        "color",
        "auto",
        "Colour of terminal output, for sf only; NO_COLOR and a pipe are never coloured.",
        ("auto", "always", "never"),
    ),
    _text(
        "report",
        "language",
        "en",
        "Language of the prose of a report.",
        missing="reports are written in English only",
    ),
    _text(
        "report",
        "author",
        "",
        "Author named on a report.",
        missing="a report has no author field yet",
    ),
    _text(
        "project",
        "log_level",
        "warning",
        "Level of SpectraFit's own diagnostics in sf and the MCP server; no other logging.",
        ("debug", "info", "warning", "error"),
    ),
)
"""Every setting, in the order a printout lists them."""


class EffectiveSetting(BaseModel):
    """The value of one setting and where it came from.

    Attributes:
        key (str): ``unit.name``.
        value (SettingValue): The effective value.
        source (Level): The level that gave it.
        where (str): The place: ``argument``, the variable, the file with its table, or
            ``built-in default``.
        changes_number (bool): True if the setting is part of the spec.
        state (SettingState): Whether the setting does something.
        missing (str): For ``no effect yet``, what is missing; else empty.
        notice (str): Set when a file or a variable gives a value that does nothing; it names
            the file and table, or the variable. Else empty.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    key: str
    value: SettingValue
    source: Level
    where: str
    changes_number: bool
    state: SettingState
    missing: str
    notice: str

    def line(self) -> str:
        """Write the setting as one line: value, source and state, the same in every door.

        Returns:
            str: ``<key> = <value as JSON>  (<source>: <where>)  [<state>]``, with
                ``: <missing>`` inside the brackets and ``  -> <notice>`` after them where they
                are not empty.
        """
        state = f"{self.state}: {self.missing}" if self.missing else self.state
        notice = f"  -> {self.notice}" if self.notice else ""
        return (
            f"{self.key} = {json.dumps(self.value)}  ({self.source}: {self.where})"
            f"  [{state}]{notice}"
        )


class SettingsReport(BaseModel):
    """The effective settings, in declaration order.

    Attributes:
        settings (tuple[EffectiveSetting, ...]): One entry per declared setting.
        unknown_variables (tuple[str, ...]): The names of the environment variables that begin
            like that of a setting and that nothing reads, sorted; never a value.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    settings: tuple[EffectiveSetting, ...]
    unknown_variables: tuple[str, ...] = ()

    def lines(self) -> tuple[str, ...]:
        """Write the printout: one line per setting, then one per unknown variable.

        Returns:
            tuple[str, ...]: The `EffectiveSetting.line` of each setting; then the name of each
                variable that nothing reads.
        """
        unknown = (
            f"{name} is set, but SpectraFit reads no variable of this name"
            for name in self.unknown_variables
        )
        return (*(item.line() for item in self.settings), *unknown)

    def of(self, key: str) -> EffectiveSetting:
        """Return one setting by its key.

        Args:
            key (str): ``unit.name``.

        Returns:
            EffectiveSetting: The setting.

        Raises:
            SettingsError: No setting has this key.
        """
        for item in self.settings:
            if item.key == key:
                return item
        raise SettingsError(*_unknown(key, "argument"), key=key, source="argument")


def _unknown(key: str, source: str) -> tuple[str, str]:
    """Word the refusal of a key no unit declares.

    Args:
        key (str): The key.
        source (str): The file, variable or ``argument``.

    Returns:
        tuple[str, str]: The problem and the next step.
    """
    return f"{_shown(key)} is not a setting ({source})", "use a key of `sf config show`"


def _shown(name: str) -> str:
    """Write a name somebody gave as a part of one line.

    Args:
        name (str): The name.

    Returns:
        str: The name; quoted, escaped and cut to `_SHOWN_KEY` characters where it is longer or
            has a character that cannot be printed.
    """
    return name if name.isprintable() and len(name) <= _SHOWN_KEY else repr(name[:_SHOWN_KEY])


def _unknown_variables() -> tuple[str, ...]:
    """Find the environment variables that begin like that of a setting and that nothing reads.

    Capital and small letters count the same in the beginning only: where the system tells them
    apart, a variable in small letters is not read either.

    Returns:
        tuple[str, ...]: Their names as `_shown` writes them, sorted.
    """
    read = {decl.variable for decl in DECLARATIONS} | OTHER_VARIABLES
    names = (name for name in os.environ if name.upper().startswith(ENV_PREFIX))
    return tuple(_shown(name) for name in sorted(names) if name not in read)


def _finite(value: float) -> float | None:
    """Convert a number to a finite float.

    Args:
        value (float): An int or a float.

    Returns:
        float | None: The float; None for NaN, infinity or an int too large for a float.
    """
    try:
        converted = float(value)
    except OverflowError:
        return None
    return converted if math.isfinite(converted) else None


def _encodable(text: str) -> bool:
    """Tell whether a text can be written as UTF-8, which a JSON printout needs.

    Args:
        text (str): The text.

    Returns:
        bool: False for a text with a lone surrogate, such as undecodable bytes of a variable.
    """
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _checked(decl: SettingDeclaration, value: object, source: str, place: str = "") -> SettingValue:
    """Check a value against its declaration and return it in the declared type.

    Args:
        decl (SettingDeclaration): The setting.
        value (object): The value read from an argument or a file.
        source (str): The file, variable or ``argument``, kept on the refusal.
        place (str): How the refusal words the place; empty for the source.

    Returns:
        SettingValue: The value; an integer given for a ``float`` is returned as a float.

    Raises:
        SettingsError: The type is wrong, a number is not finite or below its minimum, an
            integer is above `MAX_INTEGER`, or a text is not one of the choices.
    """
    kind = decl.kind
    typed: SettingValue
    if (kind == "bool" and isinstance(value, bool)) or (
        kind == "int" and isinstance(value, int) and not isinstance(value, bool)
    ):
        typed = value
    elif (
        kind == "float"
        and isinstance(value, int | float)
        and not isinstance(value, bool)
        and (number := _finite(value)) is not None
    ):
        typed = number
    elif kind == "text" and isinstance(value, str) and _encodable(value):
        typed = value
    else:
        named = f"an {kind}" if kind == "int" else f"a {kind}"
        problem = f"{decl.key} must be {named} ({place or source})"
        raise SettingsError(problem, f"write {decl.key} as {named}", key=decl.key, source=source)
    below = (
        decl.minimum is not None
        and isinstance(typed, int | float)
        and not isinstance(typed, bool)
        and typed < decl.minimum
    )
    above = kind == "int" and isinstance(typed, int) and typed > MAX_INTEGER
    if below or above or (decl.choices and typed not in decl.choices):
        problem = f"{decl.key} is outside its range ({place or source})"
        next_step = _allowed(decl, above=above)
        raise SettingsError(problem, next_step, key=decl.key, source=source)
    return typed


def _allowed(decl: SettingDeclaration, *, above: bool) -> str:
    """Say which values a setting takes, for the refusal of one outside them.

    Args:
        decl (SettingDeclaration): A setting with a minimum or with choices.
        above (bool): True if the refused value is above `MAX_INTEGER`.

    Returns:
        str: The choices, the largest value for one above it, else the smallest.
    """
    if decl.choices:
        choices = ", ".join(repr(choice) for choice in decl.choices)
        return f"give {decl.key} one of {choices}"
    if above:
        return f"give {decl.key} a value of at most {MAX_INTEGER}"
    return f"give {decl.key} a value of at least {decl.minimum}"


def _from_text(decl: SettingDeclaration, text: str, source: str) -> SettingValue:
    """Read the text of a variable as the type of its setting.

    Args:
        decl (SettingDeclaration): The setting.
        text (str): The variable's value.
        source (str): The variable or ``argument``, for a refusal.

    Returns:
        SettingValue: The checked value.

    Raises:
        SettingsError: The text is not of the type or is out of range.
    """  # noqa: DOC502  # raised by _checked
    parsed: object = text
    lowered = text.strip().lower()
    try:
        if decl.kind == "bool":
            parsed = True if lowered in _TRUE_TEXT else False if lowered in _FALSE_TEXT else text
        elif decl.kind == "int":
            parsed = int(text)
        elif decl.kind == "float":
            parsed = float(text)
    except ValueError:
        parsed = text
    return _checked(decl, parsed, source)


def _read_file(path: Path, label: str) -> bytes | None:
    """Read a settings file without following a link and without writing.

    Args:
        path (Path): The file.
        label (str): Its name for a refusal.

    Returns:
        bytes | None: The content; None when the file does not exist.

    Raises:
        SettingsError: The file is a link or not a regular file, too large, or cannot be read.
    """
    try:
        descriptor = os.open(path, os.O_RDONLY | _NO_FOLLOW | _NO_BLOCK)
    except FileNotFoundError:
        return None
    except OSError as error:
        problem = f"{label} cannot be opened (a link or unreadable)"
        raise SettingsError(problem, f"make {label} a plain file", source=label) from error
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            problem = f"{label} is not a regular file"
            raise SettingsError(problem, f"make {label} a plain file", source=label)
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            data = handle.read(MAX_FILE_BYTES + 1)
    finally:
        os.close(descriptor)
    if len(data) > MAX_FILE_BYTES:
        problem = f"{label} is larger than {MAX_FILE_BYTES} bytes"
        raise SettingsError(problem, f"shorten {label}", source=label)
    return data


def _table_values(
    data: bytes, label: str, by_key: Mapping[str, SettingDeclaration]
) -> dict[str, SettingValue]:
    """Parse a settings file and check every key against the declarations.

    Args:
        data (bytes): The file's bytes.
        label (str): The file's name for a refusal.
        by_key (Mapping[str, SettingDeclaration]): The declarations by key.

    Returns:
        dict[str, SettingValue]: The checked values by ``unit.name``.

    Raises:
        SettingsError: The file is not TOML; a table or key is unknown; a key changes a
            number; a value is of the wrong type or out of range.
    """
    try:
        document = tomllib.loads(checked_toml(data.decode("utf-8")))
    except (ValueError, RecursionError) as error:
        problem = f"{label} is not valid TOML"
        raise SettingsError(problem, f"fix the syntax of {label}", source=label) from error
    values: dict[str, SettingValue] = {}
    for table, content in document.items():
        if table not in UNITS or not isinstance(content, dict):
            problem = f"{table} is not a table of a unit ({label})"
            raise SettingsError(
                problem, f"keep only the unit tables in {label}", key=table, source=label
            )
        for name, value in content.items():
            key = f"{table}.{name}"
            decl = by_key.get(key)
            if decl is None:
                raise SettingsError(*_unknown(key, label), key=key, source=label)
            if decl.changes_number:
                problem = (
                    f"{key} changes a number, so it is part of the spec and not a setting ({label})"
                )
                raise SettingsError(
                    problem,
                    f"remove {key} from {label} and set it in the step",
                    key=key,
                    source=label,
                )
            values[key] = _checked(decl, value, label, f"{label} [{table}]")
    return values


def _file_values(
    path: Path, label: str, by_key: Mapping[str, SettingDeclaration]
) -> dict[str, SettingValue]:
    data = _read_file(path, label)
    return {} if data is None else _table_values(data, label, by_key)


def _level(
    decl: SettingDeclaration,
    arguments: Mapping[str, SettingValue],
    variables: Mapping[str, SettingValue],
    project: Mapping[str, SettingValue],
    user: Mapping[str, SettingValue],
) -> EffectiveSetting:
    """Choose the value of one setting by the order of precedence.

    Args:
        decl (SettingDeclaration): The setting.
        arguments (Mapping[str, SettingValue]): The checked explicit arguments.
        variables (Mapping[str, SettingValue]): The checked values of the variables, by key.
        project (Mapping[str, SettingValue]): The checked values of the project file.
        user (Mapping[str, SettingValue]): The checked values of the user file.

    Returns:
        EffectiveSetting: The value with its source.
    """
    key = decl.key

    def made(value: SettingValue, source: Level, where: str) -> EffectiveSetting:
        notice = ""
        if decl.changes_number and decl.variable in os.environ:
            notice = f"{decl.variable} is set and ignored"
        elif decl.state == "no effect yet" and source not in {"argument", "default"}:
            notice = f"set by {where}, but it changes nothing"
        return EffectiveSetting(
            key=key,
            value=value,
            source=source,
            where=where,
            changes_number=decl.changes_number,
            state=decl.state,
            missing=decl.missing,
            notice=notice,
        )

    if key in arguments:
        return made(arguments[key], "argument", "argument")
    if key in variables:
        return made(variables[key], "environment", decl.variable)
    if key in project:
        return made(project[key], "project-file", f"{PROJECT_FILE} [{decl.unit}]")
    if key in user:
        return made(user[key], "user-folder", f"{USER_FILE} [{decl.unit}]")
    return made(decl.default, "default", "built-in default")


type Refused = tuple[str, SettingsError | ProjectPathError]
"""A place that was left out as a whole, ``argument``, a file or a variable, and why."""


def _left_in(
    refused: list[Refused], place: str, read: Callable[[], Mapping[str, SettingValue]]
) -> Mapping[str, SettingValue]:
    """Read one place; a refused one gives no value and is noted.

    Args:
        refused (list[Refused]): Where a refusal is appended.
        place (str): The name of the place.
        read (Callable[[], Mapping[str, SettingValue]]): Reads and checks its values.

    Returns:
        Mapping[str, SettingValue]: The values; empty for a refused place.
    """
    try:
        return read()
    except (SettingsError, ProjectPathError) as error:
        refused.append((place, error))
    except OSError:
        problem = f"{place} cannot be read"
        refused.append((place, SettingsError(problem, f"make {place} a readable file")))
    nothing: dict[str, SettingValue] = {}
    return nothing


def _argument_values(
    by_key: Mapping[str, SettingDeclaration], key: str, value: object
) -> Mapping[str, SettingValue]:
    if key not in by_key:
        raise SettingsError(*_unknown(key, "argument"), key=key, source="argument")
    return {key: _checked(by_key[key], value, "argument")}


def resolve_settings(
    *,
    project_root: Path | None = None,
    arguments: Mapping[str, SettingValue] | None = None,
) -> tuple[SettingsReport, tuple[Refused, ...]]:
    """Resolve every setting from the places that are not refused, and name the refused ones.

    An argument, each file and each variable is a place of its own. A refused place is left out
    as a whole; the others count in their usual order, so a wrong line of a shared project file
    cannot switch off what a person set elsewhere. Nothing is written or created. This function
    raises no refusal: `effective_settings` does.

    Args:
        project_root (Path | None): The project root holding `PROJECT_FILE`; None for no project.
        arguments (Mapping[str, SettingValue] | None): Explicit values by ``unit.name``.

    Returns:
        tuple[SettingsReport, tuple[Refused, ...]]: One entry per declared setting and the unknown
            variables; then the refused places in the order arguments, project file, user file,
            variables.
    """
    by_key = {decl.key: decl for decl in DECLARATIONS}
    refused: list[Refused] = []
    given: dict[str, SettingValue] = {}
    for key, value in (arguments or {}).items():
        given |= _left_in(refused, "the argument", partial(_argument_values, by_key, key, value))
    project: Mapping[str, SettingValue] = dict[str, SettingValue]()
    if project_root is not None:
        read = partial(_file_values, project_root / PROJECT_FILE, PROJECT_FILE, by_key)
        project = _left_in(refused, PROJECT_FILE, read)
    user = _left_in(
        refused, USER_FILE, lambda: _file_values(user_home() / USER_FILE, USER_FILE, by_key)
    )
    variables: dict[str, SettingValue] = {}
    for decl in DECLARATIONS:
        text = os.environ.get(decl.variable)
        if text is None or decl.changes_number or decl.key in given:
            continue
        read = partial(_variable_values, decl, text)
        variables |= _left_in(refused, decl.variable, read)
    settings = tuple(_level(decl, given, variables, project, user) for decl in DECLARATIONS)
    report = SettingsReport(settings=settings, unknown_variables=_unknown_variables())
    return report, tuple(refused)


def _variable_values(decl: SettingDeclaration, text: str) -> Mapping[str, SettingValue]:
    return {decl.key: _from_text(decl, text, decl.variable)}


def left_out_line(refused: tuple[Refused, ...]) -> str:
    """Say in one line which places were left out and why.

    Args:
        refused (tuple[Refused, ...]): At least one refused place.

    Returns:
        str: The places with their problems.
    """
    places = "; ".join(f"{place} ({error.problem})" for place, error in refused)
    return f"left out of the settings: {places}. The others apply; see `sf config show`."


def effective_settings(
    *,
    project_root: Path | None = None,
    arguments: Mapping[str, SettingValue] | None = None,
) -> SettingsReport:
    """Resolve every declared setting by the one precedence and say where each value came from.

    Both files are read and checked in full on every call, so a key that changes a number is
    refused whichever level would have won. Nothing is written or created. A user-level folder
    that `user_home` refuses raises its `ProjectPathError`.

    Args:
        project_root (Path | None): The project root holding `PROJECT_FILE`; None for no project.
        arguments (Mapping[str, SettingValue] | None): Explicit values by ``unit.name``.

    Returns:
        SettingsReport: One entry per declared setting, in declaration order, and the names of
            unknown variables.

    Raises:
        SettingsError: An argument is unknown or invalid, or a file or a variable is refused
            (see `SettingsError`); the first refusal in the order of `resolve_settings`.

    Examples:
        >>> report = effective_settings(arguments={"show.dpi": 600})
        >>> report.of("show.dpi").source
        'argument'
    """  # noqa: DOC502  # raised through resolve_settings
    report, refused = resolve_settings(project_root=project_root, arguments=arguments)
    if refused:
        raise refused[0][1]
    return report


def apply_log_level(project_root: Path | None, *, quiet: bool = False) -> str:
    """Give the running program the ``project.log_level`` in force for a project.

    Only the programs of the package hear it (`set_program_log_level`): a library user's own
    logging is not touched. A refused settings file or variable must not stop a command that
    does not ask about settings: it is left out, the other places count, and one warning names
    what was left out.

    Args:
        project_root (Path | None): The project root; None for no project.
        quiet (bool): True if the caller reports the refusal itself.

    Returns:
        str: The level in force.
    """
    report, refused = resolve_settings(project_root=project_root)
    if refused and not quiet:
        _LOG.warning("%s", left_out_line(refused), extra=KEPT)
    level = str(report.of("project.log_level").value)
    set_program_log_level(level)
    return level


def parse_argument(text: str) -> tuple[str, SettingValue]:
    """Read ``unit.name=value`` as an explicit argument of its declared type.

    Args:
        text (str): The text, for example ``show.dpi=600``.

    Returns:
        tuple[str, SettingValue]: The key and the checked value.

    Raises:
        SettingsError: There is no ``=``, the key is unknown or the value does not fit.
    """
    key, separator, value = text.partition("=")
    decl = next((item for item in DECLARATIONS if item.key == key), None)
    if separator == "":
        problem = "an argument is written unit.name=value (argument)"
        raise SettingsError(problem, "write for example show.dpi=300", key=key, source="argument")
    if decl is None:
        raise SettingsError(*_unknown(key, "argument"), key=key, source="argument")
    return key, _from_text(decl, value, "argument")


__all__ = [
    "DECLARATIONS",
    "MAX_INTEGER",
    "OTHER_VARIABLES",
    "PROJECT_FILE",
    "USER_FILE",
    "EffectiveSetting",
    "Refused",
    "SettingDeclaration",
    "SettingState",
    "SettingValue",
    "SettingsError",
    "SettingsReport",
    "apply_log_level",
    "effective_settings",
    "left_out_line",
    "parse_argument",
    "resolve_settings",
]
