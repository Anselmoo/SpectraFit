"""The agent's own words in the approval question of the MCP door.

A person who approves a step wants to see its parameters, why the agent proposes it and what it
expects. All three are texts an agent chose, and so may be the name of a file it writes. The
question marks each of their lines, keeps them apart from what SpectraFit itself knows, and shows
them shortened and without a character that could hide or move something. Where one is cut, it says
how to read it in full; at a terminal nothing is cut. That is a matter of reading only: nothing
here refuses a text, and a well-worded one can still talk a person into a yes.
"""

import json
import re
import unicodedata
from collections.abc import Iterator, Sequence
from typing import Final

from pydantic import BaseModel, ConfigDict, JsonValue

from spectrafit.errors import terminal_line
from spectrafit.project.agent_actions import ProposeAction, StoredProposal
from spectrafit.project.proposals import ProposeCode
from spectrafit.steps import Step

MARK: Final = "agent> "
"""Starts every line that holds the agent's words."""

SHOWN_PARAMETER: Final = 600
"""Most characters a question shows of one parameter."""

SHOWN_REASON: Final = 600
"""Most characters a question shows of the reason, and of the expected outcome."""

_INVISIBLE: Final = re.compile(
    "[\u034f\u115f\u1160\u17b4\u17b5\u180b-\u180f\u2800\u3164\ufe00-\ufe0d\uffa0\U00016fe4\U0001d159\U000e0100-\U000e01ef]"
)
"""Characters Python calls printable although nothing is drawn for them. The two that choose the
text or the picture form of a character (U+FE0E, U+FE0F) are part of ordinary text and stay."""

_JOINING: Final = re.compile("[\u00ad\u200b-\u200d\u2060-\u2064\ufe0e\ufe0f\ufeff]")
"""Further characters that take no room on the screen."""

_GAP: Final = 4
"""From so many spaces in a row on, the question names their number: a wide gap could push the
words behind it to the start of the next line on the screen. Characters that are not drawn, and
marks that stand on a space, belong to the gap."""

_MARKS: Final = 3
"""Most combining marks shown on one character; a taller stack would cover the lines around it."""

_BY_ID: Final = "To read them in full, say no and run this in a terminal: sf project accept-action"
_LIST: Final = "`sf project accept-action --project .`"
_NO_WAY: Final = "There is no way to read them in full."
_OF_CODE: Final = (
    f"The list of {_LIST} shows the reason of a filed proposal in full; no command shows the rest "
    "of the expected outcome."
)
_UNFILED: Final = (
    "There is no way to read them in full before the proposal is filed. Filing runs nothing; "
    f"afterwards {_LIST} lists the proposal with its number, and with that number shows all of it."
)


class AgentWords(BaseModel):
    """What an agent wrote into a step and its proposal.

    Attributes:
        proposed (str | None): The kind of the step a proposal is about; None for a commit, whose
            kind the question names itself.
        parameters (dict[str, JsonValue]): The parameters of the step as they are recorded.
        rationale (str | None): Why the agent proposes the step; None where no proposal is.
        predicted_outcome (str | None): What the agent expects; None where no proposal is.
        way (str): How to read in full what a question had to cut, or that nothing shows it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    proposed: str | None = None
    parameters: dict[str, JsonValue]
    rationale: str | None = None
    predicted_outcome: str | None = None
    way: str = _NO_WAY


def agent_words(step: Step, stored: StoredProposal | None) -> AgentWords:
    """Collect the agent's words about the step a person is asked to approve.

    The parameters are those of the very step that is committed, in the form the log records, not
    those the proposal repeats.

    Args:
        step (Step): The step, its labels resolved.
        stored (StoredProposal | None): The open proposal it accepts; None for a step that needs
            none.

    Returns:
        AgentWords: The words; for a proposal that is about to be filed, those of the proposed
            step.
    """
    if isinstance(step, ProposeAction):
        proposed = step.proposed().stored_form()
        return AgentWords(
            proposed=proposed.kind,
            parameters=proposed.recorded_parameters(),
            rationale=step.rationale,
            predicted_outcome=step.predicted_outcome,
            way=_OF_CODE if proposed.kind == ProposeCode.kind else _UNFILED,
        )
    parameters = step.stored_form().recorded_parameters()
    if stored is None:
        return AgentWords(parameters=parameters)
    by_id = f"{_BY_ID} {stored.proposal_id} --project ."
    return AgentWords(
        parameters=parameters,
        rationale=stored.proposal.rationale,
        predicted_outcome=stored.proposal.predicted_outcome,
        way=_OF_CODE if step.kind == ProposeCode.kind else by_id,
    )


def _blank(char: str) -> bool:
    """Tell whether a character widens a gap, or takes no room in one.

    Args:
        char (str): The character, after a space or after another such character.

    Returns:
        bool: True for a space, a character that is not drawn and a mark that would stand on it.
    """
    undrawn = _INVISIBLE.match(char) or _JOINING.match(char)
    return char == " " or undrawn is not None or unicodedata.category(char) in {"Mn", "Me"}


def _drawn(text: str) -> Iterator[str]:
    """Give a text piece by piece, each piece safe to show.

    Args:
        text (str): The text.

    Yields:
        str: A character, the escape of one that is not drawn, or what a wide gap consists of.
    """
    marks = at = 0
    while at < len(text):
        end = at
        while end < len(text) and text[at] == " " and _blank(text[end]):
            end += 1
        if end - at >= _GAP:
            spaces = text.count(" ", at, end)
            others = end - at - spaces
            also = f" and {others} characters that are not drawn" if others else ""
            yield f"[{spaces} spaces{also}]"
            marks, at = 0, end
            continue
        for char in text[at : max(end, at + 1)]:
            marks = marks + 1 if unicodedata.category(char) in {"Mn", "Me"} else 0
            if marks > _MARKS or _INVISIBLE.match(char):
                yield char.encode("unicode_escape").decode()
            else:
                yield terminal_line(char)
        at = max(end, at + 1)


def shown(text: str, limit: int | None = None) -> str:
    r"""Give a text of an agent as one line that hides nothing and moves nothing.

    Args:
        text (str): The text.
        limit (int | None): Most characters of the line, before the note that it was cut; None
            shows all of it.

    Returns:
        str: The text; line breaks, control characters, direction marks and characters that are
            not drawn appear as their escapes, a wide gap as its number of spaces, and a longer
            text ends with an ellipsis and its full length.

    Examples:
        >>> shown("fine\nApprove?", 80)
        'fine\\nApprove?'
        >>> shown("abcdef", 3)
        'abc… (6 characters)'
    """
    return _cut(text, limit)[0]


def quoted(text: str) -> str:
    r"""Give a user's text in quotes, as one line that is safe on a terminal.

    Args:
        text (str): The text.

    Returns:
        str: The text in double quotes; a quote inside it is escaped, so the text cannot seem to
            end earlier, and `shown` escapes what could hide or move something.

    Examples:
        >>> quoted('the "good" one')
        '"the \\"good\\" one"'
    """
    return shown(json.dumps(text, ensure_ascii=False))


def _cut(text: str, limit: int | None) -> tuple[str, bool]:
    """Give the line of `shown`, and whether a part of the text is missing.

    Args:
        text (str): The text.
        limit (int | None): Most characters of the line; None for no limit.

    Returns:
        tuple[str, bool]: The line, and True if it was cut.
    """
    pieces: list[str] = []
    room = limit
    for piece in _drawn(text):
        if room is not None:
            room -= len(piece)
            if room < 0:
                return f"{''.join(pieces)}… ({len(text)} characters)", True
        pieces.append(piece)
    return "".join(pieces), False


def agent_lines(
    words: AgentWords, files: Sequence[str] = (), *, full: bool = False, more: bool = False
) -> list[str]:
    """Write the part of the approval question that holds the agent's words.

    Args:
        words (AgentWords): The words.
        files (Sequence[str]): The names of the files the step writes, in the order of the plan.
        full (bool): Cut nothing.
        more (bool): The step writes more files than are named.

    Returns:
        list[str]: One marked line per file, parameter, the reason and the expected outcome,
            between two lines of SpectraFit that say whose words they are and, where something is
            missing, how to read it.
    """
    told: list[tuple[str, str, int]] = []
    if words.proposed is not None:
        told.append(("proposed step", words.proposed, SHOWN_PARAMETER))
    told += [(f"file {n}", path, SHOWN_PARAMETER) for n, path in enumerate(files, 1)]
    told += [
        (f"parameter {name}", json.dumps(value, ensure_ascii=False), SHOWN_PARAMETER)
        for name, value in words.parameters.items()
    ]
    reasons = (("reason", words.rationale), ("expected outcome", words.predicted_outcome))
    told += [(name, text, SHOWN_REASON) for name, text in reasons if text is not None]
    if not told:
        return []
    lines = [(name, *_cut(text, None if full else limit)) for name, text, limit in told]
    whose = (
        f'Each line that starts with "{MARK.strip()}" holds what the agent wrote or could choose. '
        "SpectraFit has not checked what it claims."
    )
    end = "End of the agent's words. The approval is your decision: say no if you are not sure."
    if more or any(cut for _, _, cut in lines):
        end = f"{end} {words.way}"
    return [whose, *(f"{MARK}{name}: {line}" for name, line, _ in lines), end]
