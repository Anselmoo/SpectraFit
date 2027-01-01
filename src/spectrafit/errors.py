"""The error hierarchy: every error SpectraFit raises on purpose, and `describe`.

Every exception class SpectraFit defines is a `SpectraFitError`. A builtin exception raised
directly is a programming error; the MCP door does not translate it, so it stays masked.
`SchemaError`, `StoreError` and `LogError` live here, below `spectrafit.schema`, so that
the canonical JSON reader and `SchemaVer` can raise `SchemaError` without an import cycle;
other modules re-export them. `OutputWriteError` lives here because every door writes
output, and `warnings_on_stderr` because every program shows the library's warnings.
`terminal_line` and `terminal_text` make text of a file, a user or an agent safe to print.
"""

import difflib
import logging
import re
import traceback
import warnings
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from typing import ClassVar, Final, Self, TextIO, override

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic_core import ErrorDetails, InitErrorDetails

#: Most validation errors `describe` lists before it counts the rest.
_SHOWN_ERRORS = 3

_SHOWN_NAMES: Final = 3
"""Most names `close_names` lists."""

_ELLIPSIS = "\u2026"

_RESULT_MARK: Final = "carries_result"
KEPT: Final[Mapping[str, bool]] = {_RESULT_MARK: True}
"""The ``extra`` of a log call whose warning says something about a result or the stored data:
no log level of a program hides it."""

_PROGRAM_LEVEL: Final[ContextVar[Callable[[int], None] | None]] = ContextVar(
    "program_level", default=None
)
"""What sets the level of the handler `warnings_on_stderr` attached; None in a library user's
program."""


class SpectraFitError(Exception):
    """An expected failure that a user or agent can act on.

    The text is client-safe: it names no absolute path, carries no raw OS error text, no
    pydantic dump and no stored value beyond ids and doc types. It reads
    ``"<problem>. Next step: <next step>."``.

    Attributes:
        problem (str): What went wrong, without a trailing dot.
        next_step (str): What the reader can do about it, an imperative phrase without a
            trailing dot.
        own_lines (bool): Whether the class writes its problem in several lines. Such a class
            passes every text it did not write through `terminal_line`; the text of any other
            error is shown on one line.
    """

    own_lines: ClassVar[bool] = False

    def __init__(self, problem: str, next_step: str) -> None:
        """Store the problem and the next step, trailing dots and spaces stripped.

        Both are passed on as ``args``, so the default pickling round-trips.

        Args:
            problem (str): What went wrong.
            next_step (str): What the reader can do about it.
        """
        super().__init__(problem, next_step)
        self.problem: str = problem.rstrip(". ")
        self.next_step: str = next_step.rstrip(". ")

    @override
    def __str__(self) -> str:
        """Return ``"<problem>. Next step: <next step>."``.

        Returns:
            str: The client-safe message.
        """
        return f"{self.problem}. Next step: {self.next_step}."


class SchemaError(SpectraFitError, ValueError):
    """A document cannot be read or written under its schema.

    Messages name the document type and, where both are known, the stored version and
    the version of this code.
    """


class StoreError(SpectraFitError, RuntimeError):
    """The object store cannot serve or accept an object.

    The message names the content id, or the offending text when the id itself is
    malformed.
    """


class OutputWriteError(SpectraFitError, RuntimeError):
    """An output could not be written: a closed pipe, a full disk, a refused file.

    A door raises it when writing its result fails; the message names the output (standard
    output, or a file by its name) and never the raw OS error text.
    """


class LogError(SpectraFitError, ValueError):
    """The annotation log cannot be appended to or read.

    The message names the log by its file name and, for damage in a line, the 1-based
    line number; the cause is chained where there is one. This class is the read and content
    side (exit 65); `LogWriteError` is the write side.
    """


class LogWriteError(SpectraFitError, RuntimeError):
    """A log cannot be appended to because its place is refused: a link, a folder that is gone.

    Raised before any byte is written, so the log is left as it was. It sits beside `LogError`,
    not below it (a class is at most one level below its root); the command line
    exits with the I/O error code for it.
    """


def raised_in_validation[E: SpectraFitError](error: ValidationError, kind: type[E]) -> E | None:
    """Return the error of a kind that a validator raised, if it is the only error.

    Pydantic wraps an error a validator raises into a `ValidationError`; a door that must
    refuse with that error itself, under its own type and exit code, takes it back out.

    Args:
        error (ValidationError): The validation error.
        kind (type[E]): The error class to look for.

    Returns:
        E | None: The one error of that kind, or None.
    """
    details = error.errors()
    if len(details) != 1:
        return None
    found = details[0].get("ctx", {}).get("error")
    return found if isinstance(found, kind) else None


def describe(error: BaseException) -> str:
    """Give a one-line, client-safe cause of an error, to embed in a `SpectraFitError`.

    Args:
        error (BaseException): The caught error.

    Returns:
        str: For a pydantic `ValidationError`, ``"<loc>: <msg>"`` per error joined by
            ``"; "`` (at most three, then ``" (+N more)"``; an empty location reads
            ``value``); for an `OSError`, its ``strerror`` or else its class name; for a
            `SpectraFitError`, its problem; otherwise the first line of its text, or
            else its class name.
    """
    if isinstance(error, ValidationError):
        details = error.errors()  # only loc and msg are read: never the input
        shown = "; ".join(
            f"{location(detail['loc'])}: {detail['msg']}" for detail in details[:_SHOWN_ERRORS]
        )
        hidden = len(details) - _SHOWN_ERRORS
        return f"{shown} (+{hidden} more)" if hidden > 0 else shown
    if isinstance(error, OSError):
        return error.strerror or type(error).__name__
    if isinstance(error, SpectraFitError):
        return error.problem
    lines = str(error).splitlines()
    return lines[0] if lines and lines[0] else type(error).__name__


def location(loc: Sequence[int | str], limit: int = 80) -> str:
    """Give a pydantic error location as a dotted path, each key cut to a bounded length.

    A location can hold caller-supplied text: with ``extra="forbid"`` the unknown key itself
    is its last part, so a key is echoed only up to ``limit`` characters.

    Args:
        loc (Sequence[int | str]): The location parts, outermost first.
        limit (int): Most characters of a key that are shown.

    Returns:
        str: The parts joined by ``"."``, or ``"value"`` for an empty location; a longer key
            shows its first ``limit`` characters, then an ellipsis and
            ``" (<len(key)> characters)"``.
    """
    parts = [
        f"{part[:limit]}{_ELLIPSIS} ({len(part)} characters)"
        if isinstance(part, str) and len(part) > limit
        else str(part)
        for part in loc
    ]
    return ".".join(parts) or "value"


def shorten(text: str, limit: int = 80) -> str:
    """Give the repr of caller-supplied text, cut to a bounded length for a message.

    Error messages that echo an id, a version text, a pointer or a doc type use this, so a
    huge input never comes back in full.

    Args:
        text (str): The text to echo.
        limit (int): Most characters of the repr that are shown.

    Returns:
        str: ``repr(text)`` when it has at most ``limit`` characters; otherwise its first
            ``limit`` characters, then an ellipsis and ``" (<len(text)> characters)"``.
    """
    shown = repr(text)
    if len(shown) <= limit:
        return shown
    return f"{shown[:limit]}{_ELLIPSIS} ({len(text)} characters)"


def close_names(name: str, known: Collection[str], otherwise: str | None = None) -> str:
    """Give the next step for a name that is not known: the known names closest to it.

    Args:
        name (str): The name as the caller wrote it.
        known (Collection[str]): The names there are, in their order; at least one.
        otherwise (str | None): The next step where no name is close; None lists the first names.

    Returns:
        str: ``use one of ...`` with at most `_SHOWN_NAMES` close names, the closest first; without
            a close one ``otherwise``, or the first names there are and how many more.

    Examples:
        >>> close_names("amplitud", ("sigma", "amplitude"))
        "use 'amplitude'"
        >>> close_names("x", ("p1", "p2", "p3", "p4"))
        "use one of 'p1', 'p2', 'p3' (+1 more)"
    """
    close = difflib.get_close_matches(name, known, n=_SHOWN_NAMES)
    if not close and otherwise is not None:
        return otherwise
    names = close or list(known)[:_SHOWN_NAMES]
    shown = ", ".join(shorten(each) for each in names)
    if len(names) == 1:
        return f"use {shown}"
    hidden = 0 if close else len(known) - len(names)
    return f"use one of {shown}" + (f" (+{hidden} more)" if hidden else "")


def terminal_line(text: str) -> str:
    r"""Make a text of a file, a user or an agent safe to print on a terminal, on one line.

    Args:
        text (str): The text.

    Returns:
        str: The text with every character that is not printable (escape sequences, line breaks,
            direction marks) as its escape, so it can neither move the cursor nor hide a part
            nor begin a line of its own. A printable text comes back unchanged.

    Examples:
        >>> terminal_line("cts\x1b[2J")
        'cts\\x1b[2J'
    """
    if text.isprintable():
        return text
    return "".join(c if c.isprintable() else c.encode("unicode_escape").decode() for c in text)


def terminal_text(text: str) -> str:
    r"""Make a text of several lines safe to print on a terminal: `terminal_line` of each line.

    Args:
        text (str): The text; its line feeds and tabs stay, so only a text whose lines are its
            author's own, such as a file that is shown, belongs here.

    Returns:
        str: The safe text.

    Examples:
        >>> terminal_text("a\nb\x1b[2J")
        'a\nb\\x1b[2J'
    """
    return "".join(c if c in "\n\t" else terminal_line(c) for c in text)


_TRACEBACK_HEADERS: Final = frozenset(
    {
        "",
        "Traceback (most recent call last):",
        "The above exception was the direct cause of the following exception:",
        "During handling of the above exception, another exception occurred:",
    }
)
"""The whole lines Python writes around the stack of a traceback."""

_GROUP_MARGIN: Final = re.compile(r" *(\| |\+-|\+ )")
"""The margin Python draws beside the exceptions of a group; it marks a line as ``  | `` does."""


def terminal_traceback(error: BaseException) -> str:
    r"""Format the traceback of an exception so that no text in it can steer the terminal.

    Args:
        error (BaseException): The exception; one whose ``str`` fails is shown as Python shows it.

    Returns:
        str: The usual traceback as `terminal_text`. Every line that is not Python's own, such as
            the second line of a message or a note, begins with ``  | ``, so none can pass for a
            line of the program.

    Examples:
        >>> print(terminal_traceback(ValueError("a\nall passed\x1b[2J")), end="")
        ValueError: a
          | all passed\x1b[2J
    """
    formatted = traceback.TracebackException.from_exception(error)
    names: list[str] = []
    waiting: list[traceback.TracebackException | None] = [formatted]
    while waiting:
        found = waiting.pop()
        if found is not None:
            names.append(found.exc_type_str)
            waiting += [found.__cause__, found.__context__, *(found.exceptions or ())]
    lines: list[str] = []
    for part in formatted.format():
        first, *others = part.removesuffix("\n").split("\n")
        indent = "  " if first.startswith(('  File "', "  [Previous line repeated ")) else None
        named = first.startswith(tuple(names))
        lines.append(first if named else _marked(first, indent))
        lines += [_marked(line, indent) for line in others]
    return terminal_text("\n".join(lines) + "\n")


def _marked(line: str, indent: str | None) -> str:
    """Mark a line of a traceback unless it is one of Python's own.

    Args:
        line (str): The line.
        indent (str | None): How Python begins the lines of this part, if it is one of the stack.

    Returns:
        str: The line, after ``  | `` where someone else wrote it.
    """
    stack = indent is not None and line.startswith(indent)
    if stack or line in _TRACEBACK_HEADERS or _GROUP_MARGIN.match(line):
        return line
    return f"  | {line}"


def _terminal_record(record: logging.LogRecord) -> logging.LogRecord:
    """Return a copy of a log record that cannot steer the terminal, as a filter of a handler.

    Args:
        record (logging.LogRecord): The record; it stays as it is for every other handler.

    Returns:
        logging.LogRecord: The copy, with its message as one line and its traceback, if it has
            one, as safe text.
    """
    safe = copy(record)
    safe.msg, safe.args = terminal_line(record.getMessage()), ()
    if isinstance(record.exc_info, tuple) and record.exc_info[1] is not None:
        safe.exc_text = terminal_traceback(record.exc_info[1]).removesuffix("\n")
    if record.stack_info is not None:
        safe.stack_info = terminal_text(record.stack_info)
    return safe


def _program_level(logger: logging.Logger, handler: logging.Handler) -> Callable[[int], None]:
    """Let a handler of ``sf`` or the MCP server show warnings and above, until told otherwise.

    Args:
        logger (logging.Logger): The logger the handler is attached to.
        handler (logging.Handler): The handler.

    Returns:
        Callable[[int], None]: Sets the lowest level shown, a level of `logging`. A level below
            WARNING also lowers the logger, which would drop the record before any handler; a
            logger whose level someone set keeps it.
    """
    lowest = logging.WARNING
    own_level = logger.level

    def heard(record: logging.LogRecord) -> bool:
        return record.levelno >= lowest or getattr(record, _RESULT_MARK, False) is True

    def take(level: int) -> None:
        nonlocal lowest
        lowest = level
        handler.setLevel(min(level, logging.WARNING))
        if own_level == logging.NOTSET:
            logger.setLevel(level if level < logging.WARNING else logging.NOTSET)

    handler.setLevel(logging.WARNING)
    handler.addFilter(heard)
    return take


def set_program_log_level(level: str) -> None:
    """Set what a running program of the package shows; nothing for a library user.

    Args:
        level (str): ``debug``, ``info``, ``warning`` or ``error``. A warning logged with
            `KEPT`, and a Python warning, are shown at every level.
    """
    take = _PROGRAM_LEVEL.get()
    if take is not None:
        take(logging.getLevelNamesMapping()[level.upper()])


@contextmanager
def warnings_on_stderr() -> Generator[None]:
    """Show the warnings the library logs on standard error while a program of the package runs.

    The package gives its logger a `logging.NullHandler`, so a program that imports the library
    sees no log record it did not ask for. The programs of the package are no such
    guest: ``sf`` and the MCP server run inside this block. A record of level WARNING or above,
    or of the level `set_program_log_level` names, becomes one plain line, and so does a Python
    warning, such as one of a plotting library that
    names a character of a unit. Where the root or the package logger already has a handler that
    writes, the caller has set up `logging`, and nothing is added, so no line appears twice.

    Yields:
        None: While the handler is attached; it is taken away again, also after an exception.
    """
    logger = logging.getLogger("spectrafit")
    present = (*logging.getLogger().handlers, *logger.handlers)
    if any(not isinstance(handler, logging.NullHandler) for handler in present):
        yield
        return
    handler = logging.StreamHandler()  # standard error of this moment
    own_level = logger.level
    take = _program_level(logger, handler)
    handler.addFilter(_terminal_record)
    logger.addHandler(handler)
    token = _PROGRAM_LEVEL.set(take)
    shown = warnings.showwarning

    def show(  # noqa: PLR0913, PLR0917  # the signature of `warnings.showwarning`
        message: Warning | str,
        category: type[Warning],
        filename: str,
        lineno: int,
        file: TextIO | None = None,
        line: str | None = None,
    ) -> None:
        if file is None:
            logger.warning("%s: %s", category.__name__, message, extra=KEPT)
        else:
            shown(message, category, filename, lineno, file, line)

    warnings.showwarning = show  # ty: ignore[invalid-assignment]  # ty wants the very same function
    try:
        yield
    finally:
        warnings.showwarning = shown
        logger.removeHandler(handler)
        logger.setLevel(own_level)
        _PROGRAM_LEVEL.reset(token)


class NotYetAvailableError(SpectraFitError, NotImplementedError):
    """A feature whose contract exists and which this version cannot run.

    The step or option parses, validates and hashes like any other; running it raises this error,
    and a recipe that holds it stays valid. The message leaves ``planned`` and ``issue`` out.

    Attributes:
        feature (str): Stable name of the feature, e.g. a step kind.
        planned (str): Where and when it is planned, e.g. ``"a later release"``.
        issue (str): What the plan covers, in words.
    """

    def __init__(self, feature: str, planned: str, issue: str) -> None:
        """Name the feature, its plan and its issue.

        Args:
            feature (str): Stable name of the feature.
            planned (str): Where and when it is planned.
            issue (str): What the plan covers, in words.
        """
        self.feature: str = feature
        self.planned: str = planned
        self.issue: str = issue
        super().__init__(
            f"{feature} is not available in this version",
            "leave this step out; a recipe that holds it stays valid",
        )

    @override
    def __reduce__(self) -> tuple[type[Self], tuple[str, str, str]]:
        """Pickle by the three constructor arguments.

        Returns:
            tuple[type[Self], tuple[str, str, str]]: The class and its arguments.
        """
        return type(self), (self.feature, self.planned, self.issue)


class SpecProblem(BaseModel):
    """One error of a user document: where it is, what was expected, what to change.

    Attributes:
        path (str): The dotted path of the field, list positions in brackets, for example
            ``model.components[2].center.max``; ``value`` for the document itself.
        expected (str): What the field has to be, from the validator's own message. A message of
            pydantic's own types names no value; a message of a validator may name one.
        suggestion (str): What to change; never empty.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str
    expected: str
    suggestion: str = Field(min_length=1)

    def line(self) -> str:
        """Write the error as ``<path>: <expected> (<suggestion>)``.

        Returns:
            str: The one-line form used in the text of a `SpecError`.
        """
        return f"{self.path}: {self.expected} ({self.suggestion})"


class SpecError(SpectraFitError, ValueError):
    """A user document has errors; every one of them is reported, none is left for a later run.

    Every door raises it from the same pydantic `ValidationError` through `spec_error`, so the
    text is the same in the library, the notebook, the command line and MCP. It
    echoes no input, only the messages of the validators, which may name a value.

    Attributes:
        problems (tuple[SpecProblem, ...]): The errors in the order pydantic found them (field
            order of the document); at least one.
    """

    def __init__(self, problems: tuple[SpecProblem, ...]) -> None:
        """Build the message from the errors.

        Args:
            problems (tuple[SpecProblem, ...]): The errors; at least one.
        """
        self.problems: tuple[SpecProblem, ...] = problems
        count = len(problems)
        noun = "error" if count == 1 else "errors"
        body = "; ".join(problem.line() for problem in problems)
        super().__init__(
            f"the input has {count} {noun}: {body}", "fix every path listed, then run it again"
        )

    @override
    def __reduce__(self) -> tuple[type[Self], tuple[tuple[SpecProblem, ...]]]:
        """Pickle by the errors.

        Returns:
            tuple[type[Self], tuple[tuple[SpecProblem, ...]]]: The class and its arguments.
        """
        return type(self), (self.problems,)


#: Suggestion by pydantic error type, for the types whose fix does not depend on the field.
_SUGGESTIONS: Final[Mapping[str, str]] = {
    "missing": "add the field",
    "extra_forbidden": "remove the key or fix its spelling",
    "string_pattern_mismatch": "write a value that matches the pattern",
    "literal_error": "use one of the listed values",
    "enum": "use one of the listed values",
    "too_short": "add the missing items",
    "too_long": "remove the surplus items",
    "union_tag_invalid": "use one of the listed kinds",
    "no_option_of_the_solver": "remove the option or fix its spelling",
    "missing_argument": "pass the argument",
    "unexpected_keyword_argument": "remove the argument",
    "value_error": "change the value so the rule holds",
    "assertion_error": "change the value so the rule holds",
}

_BOUND_TYPES: Final = frozenset(
    {"greater_than", "greater_than_equal", "less_than", "less_than_equal", "finite_number"}
)

_VALUE_ERROR_PREFIX: Final = "Value error, "

_TAG_FIELD: Final = "kind"

#: The pattern of a content id (``sha256:`` and 64 hex digits).
_ID_PATTERN: Final = "^sha256:[0-9a-f]{64}$"

#: Fields that take the id of a stored signal, which the output of a read names.
_SIGNAL_FIELDS: Final = frozenset({"source", "sources", "other", "reference", "content_ids"})

_SIGNAL_ID_SUGGESTION: Final = (
    "give the sha256: id, not a label; the output of the read holds it and find_documents "
    "lists the ids"
)

#: Fields that take the id of a result, which no read names.
_RESULT_FIELDS: Final = frozenset({"target", "runs"})

_RESULT_ID_SUGGESTION: Final = (
    "give the sha256: id of the result, not a label; the output of the step that made it holds "
    "it (--json at the command line)"
)

_ID_SUGGESTION: Final = "give the sha256: id, not a label"


def _id_suggestion(loc: Sequence[int | str]) -> str:
    """Say where the id of a content-id field is found, by the name of the field.

    Args:
        loc (Sequence[int | str]): The location of the error; a list position after the field
            name is passed over.

    Returns:
        str: For a signal field the read and ``find_documents``; for a result field the step that
            made the result; for every other field only that an id is taken.
    """
    field = next((part for part in reversed(loc) if isinstance(part, str)), "")
    if field in _SIGNAL_FIELDS:
        return _SIGNAL_ID_SUGGESTION
    return _RESULT_ID_SUGGESTION if field in _RESULT_FIELDS else _ID_SUGGESTION


def _named_suggestion(detail: ErrorDetails) -> str | None:
    """Give the suggestion of an error whose fix depends on more than its type.

    A missing union tag names the discriminator field; a text that is no content id where one
    is taken says what id the field takes and, for a signal or a result, where it is found; a
    fit model given by the object that only builds one
    says which method builds it. The value given is never written.

    Args:
        detail (ErrorDetails): One entry of ``ValidationError.errors()``, with its input.

    Returns:
        str | None: A non-empty imperative phrase; None for every other error.
    """
    kind = detail["type"]
    if kind == "union_tag_not_found":
        return f"add the {_discriminator(detail)} field"
    if kind == "string_pattern_mismatch" and detail.get("ctx", {}).get("pattern") == _ID_PATTERN:
        return _id_suggestion(detail["loc"])
    if kind == "model_type" and callable(getattr(type(detail.get("input")), "fit_model", None)):
        return "call .fit_model()"
    return None


def _suggestion(detail: ErrorDetails) -> str:
    """Say what to change for one pydantic error.

    Args:
        detail (ErrorDetails): One entry of ``ValidationError.errors()``, with its input.

    Returns:
        str: A non-empty imperative phrase.
    """
    named = _named_suggestion(detail)
    if named is not None:
        return named
    kind = detail["type"]
    if kind in _SUGGESTIONS:
        return _SUGGESTIONS[kind]
    if kind in _BOUND_TYPES:
        return "choose a value inside the allowed range"
    if kind.endswith(("_type", "_parsing")):
        return "write a value of the expected type"
    return "correct the value at this path"


#: What a field is, by pydantic type, where the words depend on whether the input was JSON
#: (command line, MCP) or Python (notebook); one wording for both keeps every door's text equal.
_SHAPES: Final[Mapping[str, str]] = {
    "missing": "a value is required",
    "extra_forbidden": "no such field in this document",
    "dict_type": "Input should be an object",
    "model_type": "Input should be an object",
    "model_attributes_type": "Input should be an object",
    "list_type": "Input should be a list",
    "tuple_type": "Input should be a list",
}


def _discriminator(detail: ErrorDetails) -> str:
    """Name the discriminator field of a union error.

    Args:
        detail (ErrorDetails): An entry of kind ``union_tag_invalid`` or ``union_tag_not_found``.

    Returns:
        str: The field name, without pydantic's quotes; ``kind`` if the entry names none.
    """
    context = detail.get("ctx", {})
    return str(context.get("discriminator", _TAG_FIELD)).strip("'")


def _expected(detail: ErrorDetails) -> str:
    """Say what the field has to be, without the value that was given.

    Args:
        detail (ErrorDetails): One entry of ``ValidationError.errors()``.

    Returns:
        str: The validator's message with ``Value error, `` dropped; a missing field says a
            value is required and an unknown key says the field does not exist. A parsing
            message loses its tail (``, unable to parse string as a number``) and a container
            type one wording for JSON and Python input, so every door words the same error
            the same way. A wrong union tag lists the allowed tags and not the tag given.
    """
    kind = detail["type"]
    context = detail.get("ctx", {})
    if kind == "union_tag_invalid":
        return f"{_discriminator(detail)} must be one of {context.get('expected_tags', '')}"
    if kind == "union_tag_not_found":
        return f"{_discriminator(detail)} is required"
    if kind in _SHAPES:
        return _SHAPES[kind]
    if kind.endswith("_parsing"):
        return detail["msg"].split(",")[0]
    return detail["msg"].removeprefix(_VALUE_ERROR_PREFIX)


def document_child(node: object, part: int | str) -> object:
    """Step into a document by one location part; a missing child is None.

    Args:
        node (object): A mapping, a sequence or a model instance.
        part (int | str): A key, a position or a field name.

    Returns:
        object: The child, or None where the document has none.
    """
    if isinstance(node, Mapping):
        return node.get(part)
    if isinstance(node, Sequence) and not isinstance(node, str) and isinstance(part, int):
        return node[part] if -len(node) <= part < len(node) else None
    return getattr(node, part, None) if isinstance(part, str) else None


def _is_tag(node: object, part: int | str) -> bool:
    """Tell whether a location part is the tag of a discriminated union, not a field.

    Pydantic puts the tag of the chosen member into the location (``components.0.gaussian``,
    ``method.moving_average.window``). The tag is the value of the discriminator field of the
    document, whatever its name; so a part is a tag if it is no key of the document level but
    equals one of its text values, or if it is a key whose value is no container, so that the
    location could not go on inside it. The caller never asks for the last part.

    Args:
        node (object): The document level the part is looked up in.
        part (int | str): The location part.

    Returns:
        bool: True if ``part`` is a union tag.
    """
    if not isinstance(part, str):
        return False
    if isinstance(node, Mapping):
        if part not in node:
            return any(value == part for value in node.values() if isinstance(value, str))
        return not isinstance(node[part], Mapping | list | tuple)
    return not hasattr(node, part) and bool(getattr(node, _TAG_FIELD, None) == part)


def _printable(key: str) -> str:
    """Escape what would break a one-line report out of a key: newlines and control codes.

    Args:
        key (str): A key of the document.

    Returns:
        str: The key; unchanged when printable, else its escaped form.
    """
    return key if key.isprintable() else ascii(key)[1:-1]


def _walk(loc: Sequence[int | str], document: object) -> tuple[list[int | str], object]:
    """Follow a location through the input, leaving the union tags out.

    Args:
        loc (Sequence[int | str]): The location parts, outermost first.
        document (object): The input that was validated; None leaves every part in.

    Returns:
        tuple[list[int | str], object]: The parts that are fields, keys or positions, and the
            part of the input the location ends at (None where the input has none there).
    """
    parts: list[int | str] = []
    node = document
    for number, part in enumerate(loc):
        if number < len(loc) - 1 and document is not None and _is_tag(node, part):
            continue
        node = document_child(node, part)
        parts.append(part)
    return parts, node


def spec_path(loc: Sequence[int | str], document: object = None, limit: int = 80) -> str:
    """Write a pydantic error location as the path a person types.

    Args:
        loc (Sequence[int | str]): The location parts, outermost first.
        document (object): The input that was validated, to recognise union tags and leave them
            out; None leaves every part in.
        limit (int): Most characters of a key that are shown.

    Returns:
        str: Keys joined by ``"."``, list positions as ``[i]``, for example
            ``model.components[2].center.max``; ``value`` for an empty location. A key is
            shown up to ``limit`` characters, control characters escaped.
    """
    text = ""
    for part in _walk(loc, document)[0]:
        if isinstance(part, int):
            text += f"[{part}]"
        else:
            shown = location([_printable(part)], limit)
            text += f".{shown}" if text else shown
    return text or "value"


def replaced_errors(
    error: ValidationError, details: Sequence[ErrorDetails | InitErrorDetails]
) -> ValidationError:
    """Build a validation error like another one that lists other details.

    Args:
        error (ValidationError): The error whose title is kept.
        details (Sequence[ErrorDetails | InitErrorDetails]): What the new error lists, in order:
            entries of ``error.errors()`` of pydantic's own types, and new ones.

    Returns:
        ValidationError: The new error; a validator that raises it reports each detail at its
            own place in the document.
    """
    return ValidationError.from_exception_data(
        error.title,
        [
            InitErrorDetails(
                type=detail["type"],
                loc=detail.get("loc", ()),
                input=detail["input"],
                ctx=detail.get("ctx", {}),
            )
            for detail in details
        ],
    )


def _inside(loc: Sequence[int | str], argument: str | None) -> tuple[int | str, ...]:
    """Cut the name of the call argument off the front of a location.

    A location that is the argument alone (it is missing or has the wrong type) keeps its name.

    Args:
        loc (Sequence[int | str]): The location.
        argument (str | None): The argument name; None cuts nothing.

    Returns:
        tuple[int | str, ...]: The location inside the document.
    """
    if argument is not None and len(loc) > 1 and loc[0] == argument:
        return tuple(loc[1:])
    return tuple(loc)


def spec_error(
    error: ValidationError, document: object = None, argument: str | None = None
) -> SpecError:
    """Turn the pydantic error of a user document into the one `SpecError` of all doors.

    A list that pydantic calls "too short" only because its items failed is left out: the
    errors of the items say it better.

    Args:
        error (ValidationError): The error, with all its details.
        document (object): The input that was validated; None leaves union tags in the paths.
        argument (str | None): Name of the call argument that holds the document, such as the MCP
            argument ``step``; a location that starts with it loses that part.

    Returns:
        SpecError: One problem per remaining detail, in pydantic's order.
    """
    details = [(_inside(detail["loc"], argument), detail) for detail in error.errors()]
    kept = [
        (loc, detail)
        for loc, detail in details
        if not _only_a_symptom(loc, detail, details, document)
    ]
    problems = tuple(
        SpecProblem(
            path=_problem_path(loc, detail, document),
            expected=_expected(detail),
            suggestion=_suggestion(detail),
        )
        for loc, detail in kept
    )
    return SpecError(problems)


def _problem_path(loc: Sequence[int | str], detail: ErrorDetails, document: object) -> str:
    """Write the path of one error; a wrong union tag points at the discriminator field.

    Args:
        loc (Sequence[int | str]): The location inside the document.
        detail (ErrorDetails): The error.
        document (object): The input that was validated.

    Returns:
        str: The path.
    """
    if detail["type"] in {"union_tag_invalid", "union_tag_not_found"}:
        return spec_path((*loc, _discriminator(detail)), document)
    return spec_path(loc, document)


def _only_a_symptom(
    loc: tuple[int | str, ...],
    detail: ErrorDetails,
    details: Sequence[tuple[tuple[int | str, ...], ErrorDetails]],
    document: object,
) -> bool:
    """Tell whether an error is only the shadow of the errors below it.

    A list is reported "too short" by pydantic when its items failed, as it counts the valid
    ones. It is a symptom if the input itself had enough items; with too few items it is an
    error of its own, and with no input to count, an error that has errors below it is taken
    as a symptom.

    Args:
        loc (tuple[int | str, ...]): The location of the error.
        detail (ErrorDetails): The error.
        details (Sequence[tuple[tuple[int | str, ...], ErrorDetails]]): All errors.
        document (object): The input that was validated.

    Returns:
        bool: True if the error is left out of the report.
    """
    if detail["type"] != "too_short" or not loc:
        return False
    below = any(other != loc and other[: len(loc)] == loc for other, _ in details)
    needed = detail.get("ctx", {}).get("min_length")
    items = _walk(loc, document)[1]
    if document is None or not isinstance(needed, int) or not isinstance(items, list | tuple):
        return below
    return below and len(items) >= needed
