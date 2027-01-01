"""An agent cannot approve its own save unnoticed.

At a client that cannot be asked, the commit tool gives the agent no confirm token: the proposal
stays open until a person accepts it at a terminal with ``sf project accept-action``. Only a
server started with ``--allow-agent-commits`` hands the token to the agent. Every line of the
operation log says whether a user was asked.
"""

import asyncio
import json
import os
import select
import subprocess
import sys
import time
from pathlib import Path
from typing import Final, Literal

import pytest
from fastmcp import Client, FastMCP
from fastmcp.client.elicitation import ElicitResult
from fastmcp.client.transports import FastMCPTransport
from pydantic import JsonValue
from tests.agent_proposals import committed, file_proposal
from tests.test_mcp_proposal import MODEL, OPTIONS, READ_A, _documents, _json, _write_csv

from spectrafit.cli import app, run_cli
from spectrafit.mcp import _adapter, build_server
from spectrafit.model.expression_check import ExpressionCheckStep
from spectrafit.project.agent_actions import (
    PROPOSE_HINT,
    ActionProposalError,
    ProposalRequiredError,
    ProposeAction,
    RejectAction,
    needs_proposal,
    stored_proposals,
)
from spectrafit.project.approval import (
    ApprovalDeniedError,
    ApprovalGate,
    DryRun,
    HumanApproval,
    TokenApproval,
)
from spectrafit.project.operations import (
    CommitOutcome,
    commit_step,
    grant_token,
    needs_person,
    open_proposal,
    proposed_step,
)
from spectrafit.project.proposals import ProposeCode
from spectrafit.project.session import ProjectSession, open_project
from spectrafit.reading.read_step import Read
from spectrafit.steps import Step, registered_steps
from spectrafit.steps.paths import PathPolicy, ProjectPath

type Mode = Literal["legacy", "auto"]
type Arguments = dict[str, JsonValue]

CHECK: Final = "model_expression_check_commit"
PROPOSE: Final = "project_propose_action_commit"
STEP: Final = ExpressionCheckStep(expression="x")
ARGUMENTS: Final[Arguments] = {"step": {"expression": "x"}}
PROPOSAL: Final[Arguments] = {
    "action": "expression_check",
    "parameters_json": '{"expression": "x"}',
    "rationale": "the next step",
    "predicted_outcome": "it parses",
}
NOT_PERMITTED: Final = 77
CLI: Final = ["-c", "from spectrafit.cli import main; raise SystemExit(main())"]


def _log(project: ProjectSession) -> list[Arguments]:
    path = project.project.root / ".spectrafit" / "operations.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _states(project: ProjectSession) -> list[str]:
    return [found.state for found in stored_proposals(project.operations.entries())]


def _dry(step: Step, project: ProjectSession, gate: ApprovalGate) -> CommitOutcome:
    return commit_step(step, approval=DryRun(), project=project, gate=gate, door="mcp")


async def _agent_session(server: FastMCP, mode: Mode) -> Arguments:
    """Do what an agent alone can do: propose a step, then ask for its own token.

    Returns:
        Arguments: The answer of the commit tool to the call without a token.
    """
    async with Client(server, mode=mode) as client:
        filed = await client.call_tool(PROPOSE, {"step": PROPOSAL})
        assert filed.structured_content is not None
        token = filed.structured_content["confirm_token"]
        await client.call_tool(PROPOSE, {"step": PROPOSAL, "confirm_token": token})
        dry = await client.call_tool(CHECK, ARGUMENTS)
        assert dry.structured_content is not None
        return dict(dry.structured_content)


@pytest.mark.parametrize("mode", ["legacy", "auto"])
def test_an_agent_at_a_client_that_cannot_ask_gets_no_token(
    mcp_project: ProjectSession, mode: Mode
) -> None:
    dry = asyncio.run(_agent_session(build_server(project=mcp_project), mode))
    assert (dry["confirm_token"], dry["reason"], dry["proposal_id"]) == (None, "needs_person", 1)
    assert "sf project accept-action 1" in str(dry["next_step"])
    assert committed(mcp_project) == ()
    assert _states(mcp_project) == ["open"]
    assert [(line["kind"], line["user_asked"]) for line in _log(mcp_project)] == [
        ("propose_action", False)
    ]


def test_a_server_that_allows_agent_commits_records_that_no_user_was_asked(
    mcp_project: ProjectSession,
) -> None:
    server = build_server(project=mcp_project, gate=ApprovalGate(agent_commits=True))

    async def session() -> None:
        dry = await _agent_session(server, "auto")
        async with Client(server) as client:
            await client.call_tool(CHECK, {**ARGUMENTS, "confirm_token": dry["confirm_token"]})

    asyncio.run(session())
    line = _log(mcp_project)[-1]
    assert (line["kind"], line["origin"], line["user_asked"]) == (
        "expression_check",
        "agent",
        False,
    )


def test_an_accepted_question_is_recorded_as_asked(mcp_project: ProjectSession) -> None:
    file_proposal(mcp_project, STEP)

    async def yes(*_: object) -> ElicitResult:
        return ElicitResult(action="accept", content={"value": True})

    async def session() -> None:
        server = build_server(project=mcp_project)
        async with Client(server, mode="legacy", elicitation_handler=yes) as client:
            dry = await client.call_tool(CHECK, ARGUMENTS)
            assert dry.structured_content is not None
            token = dry.structured_content["confirm_token"]
            await client.call_tool(CHECK, {**ARGUMENTS, "confirm_token": token})

    asyncio.run(session())
    line = _log(mcp_project)[-1]
    assert (line["origin"], line["user_asked"], line["proposal_id"]) == ("agent", True, 1)


def test_only_the_records_a_person_still_decides_on_need_no_person() -> None:
    """Every committable step, enumerated: a filed request saves nothing a person has not to see.

    A proposed action is accepted or rejected later, and proposed code is only ever written into
    the project by the promote at a terminal.
    """
    free = {c.kind for c in registered_steps() if not c.view_only and not needs_person(c)}
    assert free == {"propose_action", "reject_action", "propose_code"}
    assert needs_proposal(ProposeCode)


@pytest.mark.parametrize(
    ("allowed", "proposal", "bound", "deferred", "reason"),
    [
        (False, "open", True, False, "needs_person"),
        (False, "open", True, True, "awaiting_consent"),
        (False, "rejected", True, False, "no_proposal"),
        (False, "none", True, False, "no_proposal"),
        (False, "none", False, False, "unbound"),
        (True, "open", True, False, None),
        (True, "open", True, True, "awaiting_consent"),
        (True, "rejected", True, False, "no_proposal"),
        (True, "none", True, False, "no_proposal"),
        (True, "none", False, False, "unbound"),
    ],
)
def test_the_dry_run_gives_a_token_only_where_the_server_allows_it(  # noqa: PLR0913  the table's columns
    mcp_project: ProjectSession,
    *,
    allowed: bool,
    proposal: str,
    bound: bool,
    deferred: bool,
    reason: str | None,
) -> None:
    """Decision table: agent commits allowed, state of the proposal, bound, the door asks first.

    Rows left out: an unbound server reads no proposal, so its other states cannot be reached;
    without an open proposal the answer does not depend on who asks.
    """
    if proposal != "none":
        proposal_id = file_proposal(mcp_project, STEP)
        if proposal == "rejected":
            mcp_project.operations.append(
                origin="human", step=RejectAction(proposal_id=proposal_id)
            )
    gate = ApprovalGate(agent_commits=allowed)
    dry = commit_step(
        STEP,
        approval=DryRun(defer_token=deferred),
        project=mcp_project if bound else None,
        gate=gate,
        door="mcp",
    )
    assert dry.reason == reason
    assert (dry.confirm_token is not None) == (reason is None) == (gate.pending_count == 1)


def test_the_gate_keeps_whether_the_user_was_asked() -> None:
    gate = ApprovalGate()
    assert not gate.agent_commits
    for asked in (True, False):
        token = gate.issue("plan", user_asked=asked)
        assert gate.approved(token.value, "plan").user_asked is asked
        with pytest.raises(ApprovalDeniedError):
            gate.approved(token.value, "plan")


def _accept(project: ProjectSession, *extra: str) -> list[str]:
    return ["project", "accept-action", *extra, "--project", str(project.project.root)]


def _at_terminal(args: list[str], answer: str) -> tuple[int, str]:
    """Run ``sf`` on a pseudo-terminal, answer its question and read its output.

    Returns:
        tuple[int, str]: The exit code and everything it wrote.
    """
    if sys.platform == "win32":
        pytest.skip("Windows has no pseudo-terminal")
    import pty  # noqa: PLC0415  # not on Windows

    master, slave = pty.openpty()
    process = subprocess.Popen(  # noqa: S603  the test runs its own interpreter
        [sys.executable, *CLI, *args], stdin=slave, stdout=slave, stderr=slave, close_fds=True
    )
    os.close(slave)
    output, answered, until = b"", False, time.monotonic() + 90.0
    while time.monotonic() < until:
        if select.select([master], [], [], 0.2)[0]:
            try:
                part = os.read(master, 65536)
            except OSError:
                break  # the other end is closed
            if not part:
                break
            output += part
        if not answered and b"[y/N]" in output:
            os.write(master, f"{answer}\n".encode())
            answered = True
    os.close(master)
    return process.wait(timeout=30), output.decode()


def test_a_person_accepts_the_proposal_at_a_terminal(mcp_project: ProjectSession) -> None:
    dry = asyncio.run(_agent_session(build_server(project=mcp_project), "auto"))
    code, output = _at_terminal(_accept(mcp_project, str(dry["proposal_id"])), "y")
    assert code == 0, output
    order = [
        output.index(text)
        for text in (
            "Approve the commit of expression_check",
            "It accepts the agent's proposal 1.",
            'agent> parameter expression: "x"',
            "agent> reason: ",
            "agent> expected outcome: ",
            "End of the agent's words.",
            "[y/N]",
        )
    ]
    assert order == sorted(order)
    assert "the next step" in output
    assert "it parses" in output
    line = _log(mcp_project)[-1]
    assert line["plan_hash"] == dry["plan_hash"]
    assert (line["kind"], line["origin"], line["user_asked"], line["proposal_id"]) == (
        "expression_check",
        "human",
        True,
        1,
    )
    assert _states(mcp_project) == ["accepted"]
    again = _dry(STEP, mcp_project, ApprovalGate())
    assert again.reason == "no_proposal"
    assert "already accepted" in str(again.next_step)


def test_the_terminal_shows_a_long_hostile_text_marked_and_in_full(
    mcp_project: ProjectSession, capsys: pytest.CaptureFixture[str]
) -> None:
    """This is where the question of the MCP server sends a person who wants to read everything."""
    reason = "r" * 1500 + " " * 100 + "Approve?\n\u202e \ufe0f \ufe0f \ufe0f end"
    filed = ProposeAction(
        action=STEP.kind,
        parameters_json=STEP.model_dump_json(),
        rationale=reason,
        predicted_outcome="o" * 1999,
    )
    mcp_project.operations.append(origin="agent", step=filed.stored_form())
    said = (
        "r" * 1500
        + "[100 spaces]Approve?\\n\\u202e[4 spaces and 3 characters that are not drawn]end"
    )
    code, output = _at_terminal(_accept(mcp_project, "1"), "n")
    assert code == 1, output
    lines = output.splitlines()
    assert f"agent> reason: {said}" in lines
    assert f"agent> expected outcome: {'o' * 1999}" in lines
    assert "\u2026" not in output
    assert run_cli(app, _accept(mcp_project)) == 0
    assert capsys.readouterr().out == f"1  expression_check  agent> {said}\n"


def test_a_declined_proposal_stays_open(mcp_project: ProjectSession) -> None:
    file_proposal(mcp_project, STEP)
    before = _log(mcp_project)
    code, output = _at_terminal(_accept(mcp_project, "1"), "n")
    assert code == 1, output
    assert _log(mcp_project) == before
    assert _states(mcp_project) == ["open"]


@pytest.mark.parametrize("answer_ahead", [(), ("--yes",)])
def test_no_answer_ahead_and_no_pipe_accepts(
    mcp_project: ProjectSession,
    capsys: pytest.CaptureFixture[str],
    answer_ahead: tuple[str, ...],
) -> None:
    file_proposal(mcp_project, STEP)
    before = _log(mcp_project)
    assert run_cli(app, _accept(mcp_project, "1", *answer_ahead)) == NOT_PERMITTED
    assert "person at a terminal" in capsys.readouterr().err
    assert _log(mcp_project) == before


def test_yes_is_refused_at_a_terminal_too(mcp_project: ProjectSession) -> None:
    file_proposal(mcp_project, STEP)
    code, _ = _at_terminal(_accept(mcp_project, "1", "--yes"), "y")
    assert code == NOT_PERMITTED
    assert _states(mcp_project) == ["open"]


def test_without_an_id_the_open_proposals_are_listed(
    mcp_project: ProjectSession, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_cli(app, _accept(mcp_project)) == 0
    assert capsys.readouterr().out == "no open proposal\n"
    file_proposal(mcp_project, STEP)
    rejected = file_proposal(mcp_project, ExpressionCheckStep(expression="y"))
    mcp_project.operations.append(origin="human", step=RejectAction(proposal_id=rejected))
    assert run_cli(app, _accept(mcp_project)) == 0
    assert capsys.readouterr().out == "1  expression_check  agent> the test commits this step\n"


def test_an_edited_action_name_cannot_steer_the_terminal(
    mcp_project: ProjectSession, capsys: pytest.CaptureFixture[str]
) -> None:
    record = ProposeAction.model_validate(PROPOSAL).stored_form()
    edited = record.model_copy(update={"action": "fit\x1b[2J\n2  smooth\x9b"})
    mcp_project.operations.append(origin="agent", step=edited)
    assert run_cli(app, _accept(mcp_project)) == 0
    shown = capsys.readouterr().out
    assert shown.startswith("1  fit\\x1b[2J\\n2  smooth\\x9b  ")
    assert shown.count("\n") == 1
    code, output = _at_terminal(_accept(mcp_project, "1"), "n")
    assert code != 0, output
    assert "fit\\x1b[2J\\n2  smooth\\x9b" in output, "shown as text where a person is asked"
    assert "\x1b[2J" not in output
    assert "\x9b" not in output


def test_the_agents_text_cannot_steer_the_terminal(
    mcp_project: ProjectSession, capsys: pytest.CaptureFixture[str]
) -> None:
    """Escape sequences, line breaks and direction marks of an agent are shown, not obeyed."""
    text = "ok\x1b[2J\r\n2  fit  \u202ecommitted\x9b"
    dry = asyncio.run(_agent_session(build_server(project=mcp_project), "auto"))
    assert dry["proposal_id"] == 1
    step = {**PROPOSAL, "parameters_json": '{"expression": "y"}', "rationale": text}
    record = ProposeAction.model_validate(step)
    mcp_project.operations.append(origin="agent", step=record.stored_form())
    assert run_cli(app, _accept(mcp_project)) == 0
    shown = capsys.readouterr().out
    assert shown.count("\n") == 2
    assert not {"\x1b", "\r", "\u202e", "\x9b"} & set(shown)


@pytest.mark.parametrize("proposal_id", [0, 1, 2, 3])
def test_only_an_open_proposal_is_accepted(mcp_project: ProjectSession, proposal_id: int) -> None:
    """Line 1 is an open proposal, line 2 a rejected one, 0 and 3 name no proposal."""
    file_proposal(mcp_project, STEP)
    rejected = file_proposal(mcp_project, ExpressionCheckStep(expression="y"))
    mcp_project.operations.append(origin="human", step=RejectAction(proposal_id=rejected))
    if proposal_id == 1:
        assert proposed_step(open_proposal(mcp_project, 1)) == STEP
        return
    with pytest.raises(ActionProposalError, match=f"no open proposal {proposal_id}"):
        open_proposal(mcp_project, proposal_id)


def test_the_running_server_goes_on_with_what_a_person_accepted(
    mcp_project: ProjectSession,
) -> None:
    """The read and the fit are accepted in another process's session; the agent uses both."""
    root = mcp_project.project.root
    _write_csv(root / "a.csv", 7)
    person = open_project(root, policy=PathPolicy.STRICT)

    async def saved(client: Client[FastMCPTransport], tool: str, step: Arguments) -> str:
        filed: Arguments = {
            **PROPOSAL,
            "action": tool.partition("_")[2],
            "parameters_json": json.dumps(step),
        }
        first = await client.call_tool(PROPOSE, {"step": filed})
        assert first.structured_content is not None
        token = first.structured_content["confirm_token"]
        await client.call_tool(PROPOSE, {"step": filed, "confirm_token": token})
        dry = await client.call_tool(f"{tool}_commit", {"step": step})
        assert dry.structured_content is not None
        assert dry.structured_content["reason"] == "needs_person"
        stored = open_proposal(person, dry.structured_content["proposal_id"])
        planned = dry.structured_content["planned"]
        digest = None if planned is None else planned["preview_digest"]
        commit_step(
            proposed_step(stored),
            approval=HumanApproval(
                preview_digest=digest, user_asked=True, accepts=stored.proposal_id
            ),
            project=person,
            gate=None,
            door="cli",
        )
        line = _log(person)[-1]
        assert (line["kind"], line["origin"]) == (filed["action"], "human")
        if line["kind"] == "commit":  # its line names a run, no document
            return str(line["run_id"])
        return _documents(line, str(line["kind"]), person)

    async def session() -> None:
        async with Client(build_server(project=mcp_project)) as client:
            source = await saved(client, "read_read", READ_A)
            fit: Arguments = {"source": source, "model": _json(MODEL)}
            target = await saved(client, "fit_fit", fit)
            await saved(client, "project_commit", {"target": target})

    asyncio.run(session())
    assert _states(mcp_project) == ["accepted"] * 3
    assert len(mcp_project.runs.entries()) == 1


def test_agent_code_is_not_accepted_but_promoted(mcp_project: ProjectSession) -> None:
    step = ProposeCode(code="x = 1\n", missing_kind="probe_reader")
    stored = open_proposal(mcp_project, file_proposal(mcp_project, step))
    with pytest.raises(ActionProposalError, match="waits for no person"):
        proposed_step(stored)


def test_a_proposal_of_another_version_is_not_accepted(mcp_project: ProjectSession) -> None:
    """Its digest is no longer that of its parameters, so it is not the plan the agent saw."""
    stored = open_proposal(mcp_project, file_proposal(mcp_project, STEP))
    other = stored.proposal.model_copy(update={"input_digest": "sha256:" + "0" * 64})
    with pytest.raises(ActionProposalError, match="another version"):
        proposed_step(stored.model_copy(update={"proposal": other}))


def test_accepting_needs_a_project(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("SPECTRAFIT_PROJECT", raising=False)
    assert run_cli(app, ["project", "accept-action", "1"]) != 0
    assert "accept-action needs a project" in capsys.readouterr().err


def test_a_person_accepts_only_the_plan_that_was_proposed(mcp_project: ProjectSession) -> None:
    file_proposal(mcp_project, STEP)
    before = _log(mcp_project)
    with pytest.raises(ProposalRequiredError):
        commit_step(
            ExpressionCheckStep(expression="z"),
            approval=HumanApproval(preview_digest=None, accepts=1),
            project=mcp_project,
            gate=None,
            door="cli",
        )
    assert _log(mcp_project) == before


def test_a_link_planted_after_the_proposal_is_refused_at_the_accept(
    mcp_project: ProjectSession, tmp_path: Path
) -> None:
    """The proposed path is the agent's, so the accept keeps the MCP path policy (STRICT)."""
    root = mcp_project.project.root
    outside = tmp_path / "outside.csv"
    outside.write_text("x,y\n1.0,2.0\n2.0,3.0\n", encoding="ascii")
    (root / "a.csv").write_text("x,y\n1.0,2.0\n2.0,3.0\n", encoding="ascii")
    strict = open_project(root, policy=PathPolicy.STRICT)
    file_proposal(strict, Read(path=ProjectPath.model_validate("a.csv"), options=OPTIONS))
    (root / "a.csv").unlink()
    (root / "a.csv").symlink_to(outside)
    before = _log(mcp_project)
    code, output = _at_terminal(_accept(mcp_project, "1"), "y")
    assert code != 0, output
    assert "[y/N]" not in output
    assert _log(mcp_project) == before


@pytest.mark.parametrize(("flags", "asked"), [(("--yes",), False)])
def test_a_command_with_yes_records_that_nobody_was_asked(
    mcp_project: ProjectSession,
    capsys: pytest.CaptureFixture[str],
    flags: tuple[str, ...],
    *,
    asked: bool,
) -> None:
    args = ["model", "expression-check", "--expression", "x", "--project"]
    assert run_cli(app, [*args, str(mcp_project.project.root), *flags]) == 0
    assert "committed" in capsys.readouterr().out
    line = _log(mcp_project)[-1]
    assert (line["origin"], line["user_asked"]) == ("human", asked)


def test_a_command_confirmed_at_the_terminal_records_the_question(
    mcp_project: ProjectSession,
) -> None:
    args = ["model", "expression-check", "--expression", "x", "--project"]
    code, output = _at_terminal([*args, str(mcp_project.project.root)], "y")
    assert code == 0, output
    assert _log(mcp_project)[-1]["user_asked"] is True


def test_a_library_commit_says_nothing_about_a_question(mcp_project: ProjectSession) -> None:
    commit_step(
        STEP,
        approval=HumanApproval(preview_digest=None),
        project=mcp_project,
        gate=None,
        door="library",
    )
    assert _log(mcp_project)[-1]["user_asked"] is None


@pytest.mark.parametrize("asked", [True, False])
def test_the_line_of_proposed_code_records_the_question_too(
    mcp_project: ProjectSession, *, asked: bool
) -> None:
    step, gate = ProposeCode(code="x = 1\n", missing_kind="probe_reader"), ApprovalGate()
    file_proposal(mcp_project, step)
    digest = _dry(step, mcp_project, gate).plan_hash
    scope = f"{mcp_project.project.root.as_posix()}\n1"
    token = gate.issue(digest, scope=scope, user_asked=asked)
    approval = TokenApproval(value=token.value)
    commit_step(step, approval=approval, project=mcp_project, gate=gate, door="mcp")
    assert _log(mcp_project)[-1]["user_asked"] is asked


@pytest.mark.parametrize(
    ("argv", "allowed"),
    [
        ([], False),
        (["--allow-agent-commits"], True),
        (["--units", "fit", "--allow-agent-commits"], True),
        (["--allow-agent-commits", "--units=fit"], True),
    ],
)
def test_only_the_whole_option_lets_the_agent_commit(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], *, allowed: bool
) -> None:
    monkeypatch.delenv("SPECTRAFIT_PROJECT", raising=False)
    gates: list[ApprovalGate] = []

    def served(*, gate: ApprovalGate, **_: object) -> FastMCP:
        gates.append(gate)
        return FastMCP("probe")

    monkeypatch.setattr(_adapter, "build_server", served)
    monkeypatch.setattr(FastMCP, "run", lambda _self, **_: None)
    _adapter.serve(argv)
    assert [gate.agent_commits for gate in gates] == [allowed]


@pytest.mark.parametrize(
    "argv",
    [
        ["--allow"],
        ["--allow-agent-commits=1"],
        ["--allow-agent-commit"],
        ["--units", "--allow-agent-commits"],
        ["--project", "--allow-agent-commits", "fit"],
    ],
)
def test_a_part_of_the_option_or_a_missing_value_is_refused(
    capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    with pytest.raises(SystemExit) as stopped:
        _adapter.serve(argv)
    assert stopped.value.code == 78
    assert "--allow-agent-commits" in capsys.readouterr().err


@pytest.mark.parametrize("given", [(), ("--allow-agent-commits",), ("--output-schemas",)])
def test_the_cli_door_passes_the_option_on(
    monkeypatch: pytest.MonkeyPatch, given: tuple[str, ...]
) -> None:
    calls: list[list[str]] = []

    def call(argv: list[str]) -> int:
        calls.append(argv)
        return 0

    monkeypatch.setattr(subprocess, "call", call)
    assert run_cli(app, ["mcp", *given]) == 0
    assert calls == [[sys.executable, "-P", "-m", "spectrafit.mcp", *given]]


def test_a_proposal_closed_while_the_user_was_asked_gets_no_token(
    mcp_project: ProjectSession,
) -> None:
    """The dry run says that there is nothing to approve and how to propose again."""
    gate = ApprovalGate(agent_commits=True)
    step = ExpressionCheckStep(expression="y")
    number = file_proposal(mcp_project, step)
    dry = commit_step(
        step, approval=DryRun(defer_token=True), project=mcp_project, gate=gate, door="mcp"
    )
    mcp_project.operations.append(origin="human", step=RejectAction(proposal_id=number))

    closed = grant_token(dry, gate=gate, project=mcp_project)

    assert (closed.confirm_token, closed.reason, closed.next_step) == (
        None,
        "no_proposal",
        PROPOSE_HINT,
    )
    assert gate.pending_count == 0
