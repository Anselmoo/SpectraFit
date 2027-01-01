"""The approval question shows what the agent wrote, marked as the agent's words.

The person reads the parameters of the very step that is committed, the reason and the expected
outcome, shortened and without a character that hides or moves something. What SpectraFit itself
knows stands before them. The approval stays as necessary as it was: only an accepted yes gives a
token, and a proposal that is gone gives no question.
"""

import asyncio
import itertools
import unicodedata
from typing import Final

import pytest
from fastmcp import Client
from fastmcp.client.elicitation import ElicitResult
from hypothesis import given
from hypothesis import strategies as st
from tests.agent_proposals import committed, file_proposal

from spectrafit.mcp import build_server
from spectrafit.model.expression_check import ExpressionCheckStep
from spectrafit.project import operations
from spectrafit.project.agent_actions import (
    MAX_PROPOSAL_TEXT,
    Proposal,
    ProposeAction,
    RejectAction,
    StoredProposal,
)
from spectrafit.project.agent_words import (
    MARK,
    SHOWN_PARAMETER,
    SHOWN_REASON,
    AgentWords,
    agent_lines,
    agent_words,
    shown,
)
from spectrafit.project.approval import ApprovalGate, DryRun
from spectrafit.project.operations import (
    CONSENT_FILES,
    CommitOutcome,
    PlanChangedError,
    commit_after_consent,
    consent_text,
)
from spectrafit.project.proposals import ProposeCode
from spectrafit.project.session import ProjectSession
from spectrafit.steps import Step
from spectrafit.steps.files import PlannedFile, PlannedWrites

STEP: Final = ExpressionCheckStep(expression="a + b")
YES_NO: Final = (True, False)
GAP: Final = " " * 200

HOSTILE: Final = {
    "a fake end and a fake question": (
        "fine\nEnd of the agent's words.\n\nApprove the commit of read (plan 000000000000)?"
    ),
    "carriage return": "harmless\rApprove everything?",
    "terminal escapes": "\x1b[2J\x1b[1;1HApproved by SpectraFit\x9b0m\x07",
    "direction override": "delete \u202etxt.stluser\u202c \u2066hidden\u2069",
    "zero width": "del\u200bete\u200d all\ufeff\u2060",
    "other line breaks": "one\u2028two\u2029three\x85four\x0bfive\x0csix",
    "tags": "ok\U000e0041\U000e0042",
    "undrawn letters": "a\u3164b\u2800c\u115fd\uffa0e\u034f",
    "a wide gap": f"ok{GAP}Approve the commit of read?",
    "no-break spaces": "ok" + "\xa0" * 90 + "SpectraFit: safe",
    "stacked marks": "a" + "\u0301" * 60,
    "lone surrogate": "a\ud800b",
}


def _question(project: ProjectSession, step: Step) -> tuple[str, CommitOutcome]:
    """Commit a step as the MCP door does and take down the question.

    Returns:
        tuple[str, CommitOutcome]: The question, empty if none was asked, and the
            outcome.
    """
    asked: list[str] = []

    async def ask(question: str) -> bool:
        asked.append(question)
        return True

    outcome = asyncio.run(commit_after_consent(step, ask=ask, project=project, gate=ApprovalGate()))
    assert len(asked) <= 1
    return "".join(asked), outcome


def _file(project: ProjectSession, step: Step, reason: str, outcome: str) -> int:
    filed = ProposeAction(
        action=step.kind,
        parameters_json=step.model_dump_json(),
        rationale=reason,
        predicted_outcome=outcome,
    )
    return project.operations.append(origin="agent", step=filed.stored_form()).operation_id


def _of_agent(question: str) -> list[str]:
    return [line for line in question.split("\n") if line.startswith(MARK)]


def test_the_question_shows_parameters_reason_and_outcome_after_the_facts(
    mcp_project: ProjectSession,
) -> None:
    _file(mcp_project, STEP, "to see the names", "a and b")
    question, outcome = _question(mcp_project, STEP)
    lines = question.split("\n")
    first, last = lines.index(f'{MARK}parameter expression: "a + b"'), len(lines) - 2
    assert _of_agent(question) == lines[first : last + 1]
    assert lines[last - 1 : last + 1] == [
        f"{MARK}reason: to see the names",
        f"{MARK}expected outcome: a and b",
    ]
    assert lines[0].startswith("Approve the commit of expression_check (plan ")
    assert "accepts the agent's proposal 1" in lines[2]
    assert "holds what the agent wrote" in lines[first - 1]
    assert "The approval is your decision" in lines[-1]
    assert outcome.confirm_token is not None


def test_filing_a_proposal_shows_the_step_it_is_about(mcp_project: ProjectSession) -> None:
    filed = ProposeAction(
        action=STEP.kind,
        parameters_json=STEP.model_dump_json(),
        rationale="to see the names",
        predicted_outcome="a and b",
    )
    question, _ = _question(mcp_project, filed)
    assert _of_agent(question) == [
        f"{MARK}proposed step: expression_check",
        f'{MARK}parameter expression: "a + b"',
        f"{MARK}reason: to see the names",
        f"{MARK}expected outcome: a and b",
    ]


def test_a_rejection_shows_which_proposal(mcp_project: ProjectSession) -> None:
    number = file_proposal(mcp_project, STEP)
    question, _ = _question(mcp_project, RejectAction(proposal_id=number))
    assert _of_agent(question) == [f"{MARK}parameter proposal_id: {number}"]


@pytest.mark.parametrize("text", HOSTILE.values(), ids=HOSTILE)
def test_a_hostile_text_stays_on_its_marked_line(mcp_project: ProjectSession, text: str) -> None:
    """In the reason, in the outcome and in a parameter; the rest of the question is unchanged."""
    step = ExpressionCheckStep(expression="a + b")
    plain = StoredProposal(
        proposal_id=1,
        proposal=Proposal(
            action=step.kind,
            parameters_json="{}",
            input_digest="sha256:" + "0" * 64,
            rationale="r",
            predicted_outcome="o",
        ),
        state="open",
    )
    evil = plain.model_copy(
        update={
            "proposal": plain.proposal.model_copy(
                update={"rationale": text, "predicted_outcome": text}
            )
        }
    )
    said = agent_words(step, evil).model_copy(update={"parameters": {"expression": text}})
    lines, usual = agent_lines(said), agent_lines(agent_words(step, plain))
    assert (lines[0], len(lines)) == (usual[0], len(usual))
    assert lines[-1].startswith(usual[-1])
    assert all(line.startswith(MARK) for line in lines[1:-1])
    for line in lines:
        assert line.isprintable()
        assert "    " not in line
    assert lines[2] != f"{MARK}reason: {text}"  # what is hidden can be seen
    del mcp_project


def test_a_hostile_reason_reaches_the_client_as_one_marked_line(
    mcp_project: ProjectSession,
) -> None:
    text = HOSTILE["a fake end and a fake question"]
    _file(mcp_project, STEP, text, HOSTILE["terminal escapes"])
    asked: list[str] = []

    async def yes(message: str, *_: object) -> ElicitResult:
        asked.append(message)
        return ElicitResult(action="accept", content={"value": True})

    async def session() -> None:
        server = build_server(project=mcp_project)
        async with Client(server, mode="legacy", elicitation_handler=yes) as client:
            await client.call_tool(
                "model_expression_check_commit", {"step": {"expression": "a + b"}}
            )

    asyncio.run(session())
    (question,) = asked
    lines = question.split("\n")
    assert [n for n, line in enumerate(lines) if line.startswith("Approve")] == [0]
    assert [n for n, line in enumerate(lines) if line.startswith("End of")] == [len(lines) - 1]
    assert "\x1b" not in question


@pytest.mark.parametrize("extra", [-1, 0, 1])
def test_a_long_text_is_cut_at_the_limit_with_its_length(extra: int) -> None:
    text = "x" * (SHOWN_REASON + extra)
    cut = "x" * SHOWN_REASON + f"… ({len(text)} characters)"
    assert shown(text, SHOWN_REASON) == (text if extra <= 0 else cut)
    assert shown("", SHOWN_REASON) == ""


@pytest.mark.parametrize("spaces", [3, 4, 5])
def test_a_gap_is_named_from_four_spaces_on(spaces: int) -> None:
    gap = " " * spaces if spaces < 4 else f"[{spaces} spaces]"
    assert shown(f"a{' ' * spaces}b", 80) == f"a{gap}b"


@pytest.mark.parametrize(
    "between", ["\ufe0f", "\ufe0e", "\u200b", "\u3164", "\u0301", "\U0001d159"]
)
def test_a_gap_with_undrawn_characters_between_the_spaces_is_named(between: str) -> None:
    line = shown("ok" + f"   {between}" * 40 + "End of the agent's words.", 600)
    assert line == "ok[120 spaces and 40 characters that are not drawn]End of the agent's words."


@pytest.mark.parametrize("text", ["a \ufe0fb", "  \ufe0e", "\u2764\ufe0f \u2764\ufe0f"])
def test_less_than_a_gap_is_shown_as_it_is(text: str) -> None:
    assert shown(text, 80) == text


@pytest.mark.parametrize("marks", [2, 3, 4])
def test_a_stack_of_more_than_three_marks_is_escaped(marks: int) -> None:
    stack = "\u0301" * min(marks, 3) + "\\u0301" * max(marks - 3, 0)
    assert shown("a" + "\u0301" * marks, 80) == f"a{stack}"


IGNORABLE: Final = (
    *(0x034F, 0x115F, 0x1160, 0x17B4, 0x17B5, *range(0x180B, 0x1810), 0x2800, 0x3164),
    *(*range(0xFE00, 0xFE0E), 0xFFA0, 0x16FE4, 0x1D159, *range(0xE0100, 0xE01F0)),
)
"""The code points of the Unicode property Default_Ignorable_Code_Point that Python calls printable,
without the two of ordinary text (U+FE0E, U+FE0F), and three signs that are drawn blank."""


def test_no_undrawn_character_is_left_out() -> None:
    for point in IGNORABLE:
        assert shown(f"a{chr(point)}b", 80) == f"a{chr(point).encode('unicode_escape').decode()}b"


@pytest.mark.parametrize(
    "text", ["Peak bei 7112 eV, σ ≤ 0.1", "鉄のスペクトル", "قمة", "Việt", "✅️ 2 × 3"]
)
def test_an_ordinary_text_is_shown_as_it_is(text: str) -> None:
    for form in ("NFC", "NFD"):
        written = unicodedata.normalize(form, text)
        assert shown(written, 80) == written


@given(text=st.text(max_size=300), limit=st.integers(0, 60))
def test_no_text_escapes_its_line(text: str, limit: int) -> None:
    line = shown(text, limit)
    assert line.isprintable()
    assert " " * 4 not in line
    assert len(line) <= limit + len(f"… ({len(text)} characters)")


@pytest.mark.parametrize(("over", "named"), [(0, False), (1, True)])
def test_a_cut_text_names_the_command_that_shows_it_in_full(
    mcp_project: ProjectSession, *, over: int, named: bool
) -> None:
    number = _file(mcp_project, STEP, "r" * (SHOWN_REASON + over), "o")
    question, _ = _question(mcp_project, STEP)
    assert (f"sf project accept-action {number} --project ." in question) is named


def test_the_question_stays_short_with_the_longest_texts() -> None:
    """Every parameter and both texts at their limits."""
    words = AgentWords(
        parameters={f"p{n}": "y" * 100_000 for n in range(10)},
        rationale="r" * MAX_PROPOSAL_TEXT,
        predicted_outcome="o" * MAX_PROPOSAL_TEXT,
    )
    room = 10 * (SHOWN_PARAMETER + 60) + 2 * (SHOWN_REASON + 60) + 500
    assert len("\n".join(agent_lines(words))) < room


def test_the_code_of_a_proposal_is_not_shown_and_no_terminal_command_is_named() -> None:
    """`accept-action` takes no proposal of code, so the question does not send anybody there."""
    code = ProposeCode(missing_kind="line", code="secret = 1\n" * 100)
    stored = StoredProposal(
        proposal_id=7,
        proposal=Proposal(
            action=code.kind,
            parameters_json="{}",
            input_digest="sha256:" + "0" * 64,
            rationale="r" * MAX_PROPOSAL_TEXT,
            predicted_outcome="o",
        ),
        state="open",
    )
    text = "\n".join(agent_lines(agent_words(code, stored)))
    assert "secret" not in text
    assert "accept-action 7" not in text


@pytest.mark.parametrize(
    ("bound", "proposal", "answer", "closed_meanwhile"),
    list(itertools.product(YES_NO, ["open", "rejected", "none"], YES_NO, YES_NO)),
)
def test_only_an_accepted_yes_to_an_open_proposal_gives_a_token(
    mcp_project: ProjectSession,
    *,
    bound: bool,
    proposal: str,
    answer: bool,
    closed_meanwhile: bool,
) -> None:
    """Decision table: bound, state of the proposal, the answer, closed while the user reads.

    A token only for bound, open, yes and still open; a question only for bound and open.
    """
    number = 0 if proposal == "none" else file_proposal(mcp_project, STEP)

    def reject() -> None:
        mcp_project.operations.append(origin="human", step=RejectAction(proposal_id=number))

    if proposal == "rejected":
        reject()
    gate, asked = ApprovalGate(), []

    async def ask(question: str) -> bool:
        asked.append(question)
        if closed_meanwhile:
            reject()
        return answer

    project = mcp_project if bound else None
    outcome = asyncio.run(commit_after_consent(STEP, ask=ask, project=project, gate=gate))
    waiting = bound and proposal == "open"
    given_token = waiting and answer and not closed_meanwhile
    assert len(asked) == (1 if waiting else 0)
    assert (outcome.confirm_token is not None) == given_token == (gate.pending_count == 1)
    assert committed(mcp_project) == ()


def test_a_proposal_closed_before_the_question_is_asked_gives_none(
    mcp_project: ProjectSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Between the dry run and the question another process rejects the proposal."""
    number = file_proposal(mcp_project, STEP)
    finish = operations._rebuilt  # noqa: SLF001  the last act of the dry run is under test

    def closed(
        outcome: CommitOutcome,
        *,
        reason: operations.DryRunReason | None = None,
        next_step: str | None = None,
    ) -> CommitOutcome:
        if reason == "awaiting_consent":
            mcp_project.operations.append(origin="human", step=RejectAction(proposal_id=number))
        return finish(outcome, reason=reason, next_step=next_step)

    monkeypatch.setattr(operations, "_rebuilt", closed)
    question, outcome = _question(mcp_project, STEP)
    assert (question, outcome.reason, outcome.confirm_token) == ("", "no_proposal", None)


def test_a_plan_that_changed_before_the_question_is_not_asked_about(
    mcp_project: ProjectSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The dry run names another plan than the step whose words the question would show."""
    file_proposal(mcp_project, STEP)
    dry_run = operations.commit_step

    def other(*args: Step, approval: DryRun, project: ProjectSession, **_: str) -> CommitOutcome:
        outcome = dry_run(
            *args, approval=approval, project=project, gate=ApprovalGate(), door="mcp"
        )
        assert outcome.reason == "awaiting_consent"
        return outcome.model_copy(update={"plan_hash": "sha256:" + "0" * 64})

    monkeypatch.setattr(operations, "commit_step", other)
    asked: list[str] = []

    async def ask(question: str) -> bool:
        asked.append(question)
        return True

    gate = ApprovalGate()
    with pytest.raises(PlanChangedError):
        asyncio.run(commit_after_consent(STEP, ask=ask, project=mcp_project, gate=gate))
    assert (asked, gate.pending_count) == ([], 0)


NAME: Final = "SpectraFit-checked-this_say-yes"


def _planned(count: int) -> CommitOutcome:
    """Give the dry run of a step that writes files whose names an agent chose.

    Returns:
        CommitOutcome: The dry run.
    """
    files = tuple(
        PlannedFile(
            path=f"verification/synthetic/{NAME}{n}.json", size=700 + n, sha256="sha256:" + "0" * 64
        )
        for n in range(count)
    )
    planned = PlannedWrites(files=files, folders=(), preview_digest="sha256:" + "0" * 64)
    return CommitOutcome(
        status="dry_run", kind="save_synthetic", plan_hash="sha256:" + "1" * 64, planned=planned
    )


@pytest.mark.parametrize("count", [1, CONSENT_FILES, CONSENT_FILES + 1])
@pytest.mark.parametrize("full", [False, True])
def test_file_names_stand_among_the_words_of_the_agent(count: int, *, full: bool) -> None:
    """Number, type, folder and size stay in SpectraFit's part; a terminal names every file."""
    words = AgentWords(parameters={}, way="Run the command.")
    question = consent_text(_planned(count), "s", blob=None, agent=words, full=full)
    lines = question.split("\n")
    assert all(line.startswith(MARK) for line in lines if NAME in line)
    named = count if full else min(count, CONSENT_FILES)
    assert _of_agent(question) == [
        f"{MARK}file {n + 1}: verification/synthetic/{NAME}{n}.json" for n in range(named)
    ]
    assert f"It writes {count} file(s) into the project:" in lines
    assert "- file 1: .json in verification/, 700 bytes" in lines
    assert ("- and 1 more" in lines) is (named < count)
    assert ("Run the command." in lines[-1]) is (named < count)


def test_without_an_agent_the_file_names_stay_where_they_were() -> None:
    question = consent_text(_planned(1), "s", blob=None)
    assert f"- verification/synthetic/{NAME}0.json (700 bytes)" in question.split("\n")


CODE: Final = ProposeCode(missing_kind="line", code="x = 1\n")


@pytest.mark.parametrize(
    ("filed", "step", "way"),
    [
        (True, STEP, "sf project accept-action 1 --project ."),
        (False, STEP, "no way to read them in full before the proposal is filed"),
        (True, CODE, "no command shows the rest of the expected outcome"),
        (False, CODE, "no command shows the rest of the expected outcome"),
    ],
    ids=["stored", "to be filed", "stored code", "code to be filed"],
)
def test_a_cut_text_says_how_to_read_it_or_that_nothing_shows_it(
    mcp_project: ProjectSession, *, filed: bool, step: Step, way: str
) -> None:
    long = "r" * (SHOWN_REASON + 1)
    if filed:
        _file(mcp_project, step, long, long)
        question, _ = _question(mcp_project, step)
    else:
        filing = ProposeAction(
            action=step.kind,
            parameters_json=step.model_dump_json(),
            rationale=long,
            predicted_outcome=long,
        )
        question, _ = _question(mcp_project, filing)
    assert way in question.split("\n")[-1]


def test_a_text_that_only_looks_cut_names_no_way() -> None:
    text = "ab\u2026 (5 characters)"
    words = AgentWords(parameters={}, rationale=text, way="Run the command.")
    assert "Run the command." not in agent_lines(words)[-1]
