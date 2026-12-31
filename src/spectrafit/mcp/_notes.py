"""The text the MCP door sends next to a fit: warnings, values and profile intervals.

The JSON of a fit holds its profile, open intervals and bound flags included, but an output above
the inline budget is replaced by a summary, and no field of a fit names the call for a missing
profile. `fit_note` says both, in the words of the other doors. The stored warnings
leave out what `FitResult.shown_warnings` adds for a person: an engine that did not converge, a
width that ended at or below zero and the reasons of the T0 verdict, so `warning_note`
names those. The summary holds no parameter and no id that can be committed, so `values_note` gives
both. No number is computed here.
"""

from collections.abc import Collection, Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Final

from pydantic import BaseModel, JsonValue

from spectrafit.assess.profile import fit_profile_notes, profile_notes
from spectrafit.fitting.sigma_policy import parameter_text, tied_parameters
from spectrafit.fitting.start_check import start_check_text
from spectrafit.fitting.types import (
    BETTER_START_FOUND,
    FitResult,
    JointFitResult,
    ShownWarning,
)
from spectrafit.report.model import Report
from spectrafit.show.result_step import StoredFit

MAX_NOTE_CHARS: Final = 4_096
"""Longest note in characters; a longer one ends at a whole line and says so."""

_FIT_FIELDS: Final[frozenset[str]] = frozenset(
    {"request", "outcome", "stationarity", "uncertainty", "sigmas", "parameter_units", "warnings"}
)
"""The fields that tell the JSON of a fit from every other output."""

_WARNINGS_HEAD: Final = "more warnings of this fit, not in its list of warnings:"


_OUTPUTS: Final[ContextVar[list[BaseModel] | None]] = ContextVar("tool_outputs", default=None)
"""Where the outputs of the running `outputs_kept` block are kept."""


@contextmanager
def outputs_kept() -> Generator[list[BaseModel]]:
    """Keep what the tool called in this block made, before it becomes JSON.

    The outcome of the repeats from other start values is no field of an output, so its JSON does
    not have it and `start_check_note` reads it from here.

    Yields:
        list[BaseModel]: The outputs so far; those of a thread started with a copy of this context
            too.
    """
    kept: list[BaseModel] = []
    token = _OUTPUTS.set(kept)
    try:
        yield kept
    finally:
        _OUTPUTS.reset(token)


def keep_output(output: BaseModel) -> None:
    """Keep the output of a tool for the notes beside it.

    Args:
        output (BaseModel): The output; outside an `outputs_kept` block it is passed over.
    """
    kept = _OUTPUTS.get()
    if kept is not None:
        kept.append(output)


def start_check_note(output: BaseModel) -> str | None:
    """Write the note on other start values.

    Args:
        output (BaseModel): The output of a step.

    Returns:
        str | None: The warning with its better start values for a fit that has one, else one line;
            at most `MAX_NOTE_CHARS` characters. None for an output without the check.
    """
    if isinstance(output, StoredFit) and output.fit is not None:
        output = output.fit
    check = output.start_check if isinstance(output, FitResult) else None
    better = None if check is None else check.better
    if better is not None:
        note = f"warning: {BETTER_START_FOUND}: {better.text}"
        return note if len(note) <= MAX_NOTE_CHARS else f"{note[: MAX_NOTE_CHARS - 1]}…"
    told = output.other_starts if isinstance(output, Report) else start_check_text(output)
    return None if told is None else f"other starts: {told}"


def fit_note(fit: FitResult | JointFitResult) -> str | None:
    """Write the note of a fit.

    Args:
        fit (FitResult | JointFitResult): The fit a tool result carries, as `fit_of` reads it.

    Returns:
        str | None: The next step, then the profile intervals, at most `MAX_NOTE_CHARS`
            characters; None for a fit with nothing to say.
    """
    notes = (
        fit_profile_notes(fit)
        if isinstance(fit, FitResult)
        else profile_notes(fit.uncertainty, (), fit.parameter_units, fit.warnings)
    )
    return _cut((*notes.next_lines, *notes.interval_lines))


def fit_of(tree: dict[str, JsonValue]) -> FitResult | JointFitResult | None:
    """Read the fit back from a tool result.

    Args:
        tree (dict[str, JsonValue]): The structured content of a tool result.

    Returns:
        FitResult | JointFitResult | None: The fit of one spectrum or of several; None for an
            output that is no fit.
    """
    if not tree.keys() >= _FIT_FIELDS:
        return None
    return (JointFitResult if "spectra" in tree else FitResult).model_validate(tree)


def warning_note(shown: Sequence[ShownWarning], stored: Collection[str]) -> str | None:
    """List the warnings a person is shown whose kind is not among the stored warnings.

    No kind is ever left out: where the note would be longer than `MAX_NOTE_CHARS`, the lines share
    that length evenly and each longer one is cut at its end.

    Args:
        shown (Sequence[ShownWarning]): The ``shown_warnings`` of a fit.
        stored (Collection[str]): The kinds of its stored ``warnings``, which the answer lists.

    Returns:
        str | None: A heading and one line per warning with its kind and message; None where the
            answer lists every kind already.
    """
    lines = [f"  {w.kind}: {w.message}" for w in shown if w.kind not in stored]
    if not lines:
        return None
    note = "\n".join((_WARNINGS_HEAD, *lines))
    if len(note) <= MAX_NOTE_CHARS:
        return note
    room = (MAX_NOTE_CHARS - len(_WARNINGS_HEAD)) // len(lines) - 1
    cut = (line if len(line) <= room else f"{line[: room - 1]}…" for line in lines)
    return "\n".join((_WARNINGS_HEAD, *cut))


def values_note(fit: FitResult | JointFitResult) -> str | None:
    """Give the values of a fit whose answer is only a summary.

    The success flag and the id come first, so a fit with many parameters loses only lines of
    parameters. The id is the one ``project_commit`` takes; the ``content_id`` of the summary names
    its pages and cannot be committed.

    Args:
        fit (FitResult | JointFitResult): The fit.

    Returns:
        str | None: Whether the engine succeeded, the ``result_id`` and each parameter with its
            unit and error as `parameter_text` writes it, at most `MAX_NOTE_CHARS` characters.
    """
    identity = (
        "none, this fit cannot be stored"
        if fit.result_id is None
        else f"{fit.result_id} (the target of project_commit; content_id names only the pages)"
    )
    units, tied = fit.parameter_units, tied_parameters(fit)
    texts = (
        (
            p.name,
            parameter_text(
                p.value,
                fit.sigmas.of(p.name),
                units.get(p.name, ""),
                tied_to=tied.get(p.name),
            ),
        )
        for p in fit.outcome.parameters
    )
    values = (f"    {name}: {text}" for name, text in texts)
    return _cut(
        (
            "values of this fit:",
            f"  success: {str(fit.outcome.success).lower()}",
            f"  result_id: {identity}",
            "  parameters:",
            *values,
        )
    )


def noise_note(tree: dict[str, JsonValue]) -> str | None:
    """Say which noise model a joint fit used, for the summary that replaces a large one.

    Args:
        tree (dict[str, JsonValue]): The structured content of a tool result.

    Returns:
        str | None: One sentence; None for any other output and for the fit of one spectrum.
    """
    noise = tree.get("noise_model")
    if not tree.keys() >= _FIT_FIELDS or not isinstance(noise, str):
        return None
    return f"The noise model of this joint fit is {noise}."


def _cut(lines: tuple[str, ...]) -> str | None:
    """Join lines up to `MAX_NOTE_CHARS` characters.

    Args:
        lines (tuple[str, ...]): The lines.

    Returns:
        str | None: The text; where lines are left out, the last one counts them. None for no line.
    """
    if not lines:
        return None
    text = "\n".join(lines)
    kept = len(lines)
    while kept and len(text) > MAX_NOTE_CHARS:
        kept -= 1
        text = "\n".join((*lines[:kept], f"... {len(lines) - kept} more lines in the output"))
    return text
