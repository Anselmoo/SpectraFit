"""The library runner every door calls: views, dry runs and commits of steps.

A door reaches a step only through `run_view_step`, `plan_step_writes` or `commit_step`. Each
first runs `resolve_step_paths`, so every `ProjectPath` is checked under the bound session's
policy before the step runs, then calls `Step.run` with the session's fetch and the door.

`commit_step` takes one of three approvals: `DryRun` plans and, at MCP with
a gate, issues a confirm token bound to the plan hash and the preview digest; `TokenApproval`
(MCP only) redeems that token; `HumanApproval` (CLI, notebook, library) is the user's own act.
The origin of the Operation follows from the approval, never from an argument.

A `TokenApproval` is an agent's commit and accepts a stored proposal: a dry run at MCP
issues its token only for a plan with an open `Proposal`, the token is bound to that proposal,
and the Operation names it. The token goes to the agent only after the user said yes at the
client (`commit_after_consent`). At a client that cannot ask, the proposal stays open until a
person accepts it at a terminal (`HumanApproval.accepts`), unless the server was started to
allow agent commits (`ApprovalGate.agent_commits`). `commit_step` is the only place a proposal
is accepted, and every line records whether a user was asked.

Every commit takes the working copy before its step runs, and its one Operation records it, so
`spectrafit.project.undo` can put it back.
"""

import contextlib
import errno
import hashlib
import os
import time
from collections.abc import Awaitable, Callable, Generator
from pathlib import Path, PurePosixPath
from typing import Final, Literal, Self, assert_never

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from spectrafit.errors import SpectraFitError, terminal_line
from spectrafit.project.agent_actions import (
    PROPOSE_HINT,
    ActionProposalError,
    ProposalRequiredError,
    ProposeAction,
    StoredProposal,
    log_check,
    needs_proposal,
    proposal_of,
    resolve_action,
    stored_proposals,
)
from spectrafit.project.agent_words import AgentWords, agent_lines, agent_words, quoted
from spectrafit.project.annotations import qc_check
from spectrafit.project.approval import (
    ApprovalDeniedError,
    ApprovalGate,
    Approved,
    DryRun,
    HumanApproval,
    Reason,
    TokenApproval,
)
from spectrafit.project.claim_ledger import claim_check
from spectrafit.project.collection_steps import move_check
from spectrafit.project.commit import broken_lineage, commit_result
from spectrafit.project.commit_step import (
    Candidate,
    CommitCandidate,
    ProjectCommit,
    broken_at,
    hold_inputs,
)
from spectrafit.project.document_index import refresh_index
from spectrafit.project.hashing import ContentHash, content_hash, plan_hash
from spectrafit.project.identities import RunId
from spectrafit.project.labels import record_labels
from spectrafit.project.ledger import RunEntry
from spectrafit.project.operation_log import (
    LogCheck,
    Operation,
    Origin,
    recording_question,
    write_before_append,
)
from spectrafit.project.paths import ProjectPathError, is_real_folder, undo_created
from spectrafit.project.proposals import (
    PROPOSALS,
    DiscardProposal,
    PromoteRefusedError,
    ProposeCode,
    check_proposal_step,
    commit_proposal_step,
)
from spectrafit.project.recipe import LineageError, held_documents, input_ids
from spectrafit.project.replay_step import RebuiltRun, ReplayPlan, batch_check
from spectrafit.project.session import (
    STATE_FOLDER,
    ProjectBindingError,
    ProjectSession,
    resolve_step_paths,
)
from spectrafit.project.staleness import birth_check, stored_runs
from spectrafit.project.tiers import (
    DerivedTable,
    ModelledResult,
    PreparedSignal,
    RawSignal,
    _check_path,
)
from spectrafit.project.undo import Undo, restoring
from spectrafit.project.working_copy import WORKING_FOLDERS, WorkingCopy
from spectrafit.schema import Document, canonical_json, parse_json
from spectrafit.steps import Blob, Door, Step, registered_steps, run_step
from spectrafit.steps.files import (
    MAX_PLANNED_FILES,
    MAX_PLANNED_PLACES,
    AxisWarning,
    FileContents,
    PathInTextWarning,
    PlannedFile,
    PlannedSignal,
    PlannedWrites,
    PlanWarning,
    PlotLeftOutWarning,
    ReadWarning,
    _is_empty,
    path_warning,
)

__all__ = [
    "OUTPUT_FOLDERS",
    "Ask",
    "CommitOutcome",
    "DryRunReason",
    "Operation",
    "Origin",
    "PlanChangedError",
    "ReadSignals",
    "ViewOnlyStepError",
    "commit_after_consent",
    "commit_step",
    "consent_text",
    "declined",
    "grant_token",
    "needs_person",
    "open_proposal",
    "own_question",
    "plan_step_writes",
    "planned_commit",
    "planned_documents",
    "proposed_step",
    "run_view_step",
]

OUTPUT_FOLDERS: Final = frozenset({"external", "verification"})
"""The fixed top-level project folders a `files` step may write into.

``procedures/`` is not one of them: only the human promote writes there."""

_HUMAN_ONLY_FOLDER: Final = "procedures"
"""The folder below which no step plans a file; the promote writes there itself."""

_PROJECT_FOLDERS: Final = OUTPUT_FOLDERS | {*WORKING_FOLDERS, _HUMAN_ONLY_FOLDER, "longhand"}
"""The folders with a meaning in a project: no step takes one as a folder of its own."""

RENEW_SECONDS: Final = 600.0
"""How old a stored document must be before a commit that names it renews its file time."""

_FOLDER_AND_NAME: Final = 2
"""A planned file names at least its output folder and its own name."""

_FOLDER_NAME: Final = "give one new folder name directly below the project folder, such as report"

_CREATE_FLAGS: Final = (
    os.O_WRONLY
    | os.O_CREAT
    | os.O_EXCL
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
    | getattr(os, "O_BINARY", 0)
)

type DryRunReason = Literal[
    "awaiting_consent", "declined", "needs_person", "no_proposal", "unbound"
]
"""Why a dry run at MCP carries no token.

`awaiting_consent`: the door deferred the token to ask the user first (`DryRun.defer_token`);
`declined`: the user declined, cancelled or the elicitation failed; `needs_person`: this client
cannot ask the user, so a person accepts the open proposal at a terminal; `no_proposal`: no open
proposal of this plan is stored, which an agent's commit needs; `unbound`: no project is
bound, so a commit could not persist.
"""


class ReadSignals(BaseModel):
    """What the read door's `run` returns: the store-writing `files` output.

    Its commit puts `signals` into the object store and appends one Operation; its dry run
    plans their content ids. The other store-writing output is `ProjectCommit`'s
    `CommitCandidate`.

    Attributes:
        content_ids (tuple[ContentHash, ...]): One id per signal, in signal order; the
            ``source`` the next steps take.
        signals (tuple[RawSignal, ...]): The signals, at least one.
        labels (tuple[str, ...]): The label of each signal, in signal order: its column's
            header cell, or ``column_<n>`` where that cell is no label; empty when the
            file has no header. A commit records them in the project's label index; they are
            no part of any signal.
        columns (tuple[int, ...]): The 1-based file column of each labelled signal, in signal
            order; empty exactly when ``labels`` is.
        warnings (tuple[ReadWarning, ...]): Set only when the file type was detected and a table
            of columns could also be another format; never when the type or a table
            format was given. They change no signal, content id or stored step.
        axis_warnings (tuple[AxisWarning, ...]): Says that the axis looks like the wrong column;
            empty, and left out of the JSON, otherwise. It changes as little.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    content_ids: tuple[ContentHash, ...] = Field(min_length=1)
    signals: tuple[RawSignal, ...] = Field(min_length=1)
    labels: tuple[str, ...] = ()
    columns: tuple[int, ...] = ()
    warnings: tuple[ReadWarning, ...] = ()
    axis_warnings: tuple[AxisWarning, ...] = Field(default=(), exclude_if=_is_empty)

    @model_validator(mode="after")
    def _labels_match(self) -> Self:
        """Refuse labels that cannot be paired one to one with columns and signals.

        Returns:
            Self: The output, unchanged.

        Raises:
            ValueError: ``labels`` and ``columns`` differ in length, or ``labels`` is neither
                empty nor as long as ``signals``.
        """
        if len(self.labels) != len(self.columns):
            message = f"{len(self.labels)} labels for {len(self.columns)} columns"
            raise ValueError(message)
        if self.labels and len(self.labels) != len(self.signals):
            message = f"{len(self.labels)} labels for {len(self.signals)} signals"
            raise ValueError(message)
        return self


class ViewOnlyStepError(SpectraFitError, TypeError):
    """A view-only step was passed to `commit_step`: it writes nothing, so it has no commit."""


class PlanChangedError(SpectraFitError):
    """The planned writes of a commit differ from the ones its approval was given for.

    Raised before any write when the recomputed `preview_digest` of a `files` step differs
    from the digest the dry run showed; a new dry run may help.
    """


class CommitOutcome(BaseModel):
    """Result of a commit call.

    Attributes:
        status (Literal['dry_run', 'committed']): Whether anything was written.
        kind (str): Step kind.
        plan_hash (str): Hash of the plan; the token is bound to it.
        confirm_token (str | None): Token to pass to commit; set on a dry run with a token only.
        expires_in_seconds (float | None): Token lifetime; set with the token only.
        operation_id (int | None): Id of the written operation; set on a commit only.
        planned (PlannedWrites | None): The files a `files` step would write; None otherwise.
        reason (DryRunReason | None): Why a dry run at MCP carries no token, if it carries none.
        next_step (str | None): What to do next when the dry run carries no token.
        proposal_id (int | None): The open proposal an MCP dry run found for this plan, or the
            one the commit accepted; None at every other door.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["dry_run", "committed"]
    kind: str
    plan_hash: str
    confirm_token: str | None = None
    expires_in_seconds: float | None = None
    operation_id: int | None = None
    planned: PlannedWrites | None = None
    reason: DryRunReason | None = None
    next_step: str | None = None
    proposal_id: int | None = None


class _Act(BaseModel):
    """Who commits, and which proposal the commit accepts.

    Attributes:
        origin (Origin): The door's origin, derived from the approval.
        proposal_id (int | None): The proposal the commit accepts.
        working_copy (WorkingCopy | None): The working copy before the step ran; the commit sets
            it, so every append records it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    origin: Origin
    proposal_id: int | None = None
    working_copy: WorkingCopy | None = None


_HUMAN: Final = _Act(origin="human")


def _accepting(origin: Origin, proposal_id: int | None) -> _Act:
    # the one place that builds an accepting act: a redeemed token or a person at a terminal
    return _Act(origin=origin, proposal_id=proposal_id)


type Approval = DryRun | TokenApproval | HumanApproval
"""The three ways a door asks for a commit."""

type Ask = Callable[[str], Awaitable[bool]]
"""Ask the user one consent question; True only for an accepted yes."""

_BIND: Final = "start the server with --project <folder> to commit; nothing was written"
_ASK: Final = "the door asks the user to approve this plan before it issues a token"
ACCEPT_COMMAND: Final = "sf project accept-action"
"""The command with which a person accepts an agent's proposal at a terminal."""

_HUMAN_ACT: Final = "a human promotes a proposal with `sf project promote-code` in a terminal"


def run_view_step[O: BaseModel](
    step: Step,
    output: type[O],
    *,
    project: ProjectSession | None,
    door: Door,
    start_check: bool = False,
) -> O:
    """Run a step as a view: resolve its paths, then run it with the session's fetch.

    The library runner: a door reaches a view only through this function, so every `ProjectPath` of
    the step is checked under the bound session's policy before the step runs
    (`resolve_step_paths`). Unbound, a step without a path runs with no fetch, and a step with one
    is refused before it runs.

    Args:
        step (Step): The step as the client gave it.
        output (type[O]): The step class's `output_model`.
        project (ProjectSession | None): The bound project; None is unbound.
        door (Door): The door that called; passed on to `Step.run`.
        start_check (bool): Whether a single fit is repeated from other start values after the run
            (`Step.repeated`). What the session keeps for a commit is the output without it.

    Returns:
        O: The step's output, checked by `run_step`.
    """
    step = resolve_action(step, project)
    resolved = _admitted(step, project)
    if project is None:
        made = run_step(resolved, output, None, door=door)
    else:
        _hold(project, step, door)
        made = run_step(resolved, output, project.fetch, door=door)
        _keep(project, step, made)
    return step.repeated(made) if start_check else made


def _run_notebook_step[O: BaseModel](
    step: Step, output: type[O], *, project: ProjectSession | None
) -> O:
    """Run a step from the notebook door and return the output of the run that counts.

    A view, and an `operation` with no project bound, run once through `run_view_step`. A
    writing step commits with `HumanApproval` and no preview and runs once: the
    output returned is the output of the committed run, so every id it names is the id that
    was stored or kept in the session. A `files` step with no project
    bound is refused before it runs.

    Args:
        step (Step): The step as the notebook user gave it.
        output (type[O]): The step class's `output_model`.
        project (ProjectSession | None): The bound project; None is unbound.

    Returns:
        O: The output of the step's one run.

    Raises:
        ProjectBindingError: A `files` step with no project bound.
        PromoteRefusedError: The step is the promote record, which no door commits.
    """
    effect = type(step).effect
    if effect == "view" or (effect == "operation" and project is None):
        return run_view_step(step, output, project=project, door="notebook")
    if project is None:
        problem = f"the step {step.kind} writes files and no project is bound"
        raise ProjectBindingError(problem, "open a project with sf.open_project")
    if not type(step).committable:
        problem = f"no door commits {step.kind}"
        raise PromoteRefusedError(problem, _HUMAN_ACT)
    step = resolve_action(step, project)
    _, made = _commit(
        step,
        output,
        plan_hash(step.stored_form()),
        project,
        "notebook",
        effect=effect,
        expected=None,
        act=_HUMAN,
        check=effect == "operation",
    )
    return made


def plan_step_writes(step: Step, *, project: ProjectSession | None, door: Door) -> PlannedWrites:
    """Plan the files of a `files` step without writing: the view of such a step.

    Args:
        step (Step): A step whose effect is `files`.
        project (ProjectSession | None): The bound project; a `files` step needs one.
        door (Door): The door that called.

    Returns:
        PlannedWrites: Path, size and sha256 of each file, the folders and the digest.

    Raises:
        TypeError: The step's effect is not `files` (a wiring fault).
        ProjectBindingError: No project is bound.
        LineageError: A commit's result has a broken lineage; it is reported here, before
            any token or write, while the commit itself records the attempt.
    """
    if type(step).effect != "files":
        message = f"the step {step.kind} does not write files"
        raise TypeError(message)
    if project is None:
        problem = f"the step {step.kind} writes files and no project is bound"
        raise ProjectBindingError(problem, "pass --project, or open a project with sf.open_project")
    resolved = _admitted(step, project)
    _hold(project, step, door)
    contents = run_step(resolved, type(step).output_model, project.fetch, door=door)
    if isinstance(contents, CommitCandidate) and contents.broken is not None:
        problem = f"the lineage of the result is broken: {contents.broken}"
        otherwise = "commit a result made by steps from stored raw signals"
        candidate = contents.candidate()
        stopped = broken_at(candidate) or contents.target
        next_step = _lineage_next_step(stopped, candidate, otherwise)
        raise LineageError(problem, next_step)
    return _planned_any(project, contents)


def _admitted(step: Step, project: ProjectSession | None) -> Step:
    """Check every path of a step, and of the step a `ProposeAction` holds.

    Args:
        step (Step): The step.
        project (ProjectSession | None): The bound project; None is unbound.

    Returns:
        Step: The step with its paths resolved.
    """
    if isinstance(step, ProposeAction) and project is not None:
        resolve_step_paths(step.proposed(), project=project)
    return resolve_step_paths(step, project=project)


def _hold(project: ProjectSession, step: Step, door: Door) -> None:
    # the commit of a result finds its own target and says in its plan that it was rebuilt
    if not isinstance(step, ProjectCommit):
        hold_inputs(project, step, door=door)


def _bound(step: Step, project: ProjectSession | None) -> ProjectSession:
    if project is None:
        problem = f"the step {step.kind} commits and no project is bound, so nothing would persist"
        raise ProjectBindingError(problem, "start the server with --project, or pass --project")
    return project


def _token_gate(gate: ApprovalGate | None, door: Door) -> ApprovalGate:
    if gate is None or door != "mcp":
        message = "a TokenApproval needs the MCP door and its gate"
        raise TypeError(message)
    return gate


def commit_step(
    step: Step,
    *,
    approval: Approval,
    project: ProjectSession | None,
    gate: ApprovalGate | None,
    door: Door,
) -> CommitOutcome:
    """Dry-run a step, or commit it with an approval.

    Args:
        step (Step): The step as the client gave it.
        approval (Approval): `DryRun`, `TokenApproval` (MCP) or `HumanApproval` (other doors).
        project (ProjectSession | None): The bound project; None is unbound and never commits.
        gate (ApprovalGate | None): The MCP server's gate; None at every other door, whose dry
            runs issue no token.
        door (Door): The door that called; passed on to `Step.run`.

    Returns:
        CommitOutcome: The dry run (with a token where one is issued) or the written operation.

    Raises:
        ViewOnlyStepError: The step is a view; nothing is issued or written.
        TypeError: The approval does not fit the door or the gate (a wiring fault).
        ProjectBindingError: A commit, or a `files` dry run, with no project bound.
        ApprovalDeniedError: The token is refused, or a CLI `files` commit has no preview digest.
        PlanChangedError: The recomputed plan differs from the approved one.
        ProposalRequiredError: A token commit of a plan without an open proposal, or a person's
            commit that accepts a proposal that is closed or of another plan.
        PromoteRefusedError: The step is the promote record, which no door commits.
    """  # noqa: DOC502  # raised by the helpers of the commit
    effect = type(step).effect
    step = resolve_action(step, project)
    if effect == "view":
        problem = f"the step {step.kind} is view-only and writes nothing"
        raise ViewOnlyStepError(problem, "call its view tool, or commit a step that writes")
    if not type(step).committable:
        problem = f"no door commits {step.kind}"
        raise PromoteRefusedError(problem, _HUMAN_ACT)
    digest = plan_hash(step.stored_form())
    match approval:
        case DryRun():
            return _dry_run(step, digest, approval=approval, project=project, gate=gate, door=door)
        case TokenApproval(value=value):
            token_gate = _token_gate(gate, door)
            bound = _bound(step, project)  # (0): refused before the token is touched
            proposal = _proposal_for(step, digest, bound)
            approved = _redeemed(token_gate, value, step, digest, bound, proposal)
            _require_recorded_inputs(step, bound)
            with recording_question(approved.user_asked):
                outcome, _ = _commit(
                    step,
                    type(step).output_model,
                    digest,
                    bound,
                    door,
                    effect=effect,
                    expected=approved.preview_digest,
                    act=_accepting("agent", None if proposal is None else proposal.proposal_id),
                )
            return outcome
        case HumanApproval(preview_digest=given, user_asked=asked, accepts=accepts):
            if door == "mcp":
                message = "the MCP door cannot pass a HumanApproval"
                raise TypeError(message)
            bound = _bound(step, project)
            if effect == "files" and given is None and door == "cli":
                raise ApprovalDeniedError(Reason.PREVIEW_MISSING)
            check = effect == "operation" or given is not None
            with recording_question(asked):
                outcome, _ = _commit(
                    step,
                    type(step).output_model,
                    digest,
                    bound,
                    door,
                    effect=effect,
                    expected=given,
                    act=_accepting("human", accepts),
                    check=check,
                )
            return outcome
        case _:
            assert_never(approval)


def needs_person(step_cls: type[Step]) -> bool:
    """Tell whether an agent's commit of a step waits for a person where no user can be asked.

    Every step that needs a proposal does, except `ProposeCode`. That one, like the proposal and
    the rejection themselves, only files a request a person still decides on: the code is never
    run and reaches the project only by the promote at a terminal, and the proposal
    does not hold its text, so there would be nothing for a person to accept.

    Args:
        step_cls (type[Step]): A step class that writes.

    Returns:
        bool: True if a person must accept it.
    """
    return needs_proposal(step_cls) and step_cls.kind != ProposeCode.kind


def open_proposal(project: ProjectSession, proposal_id: int) -> StoredProposal:
    """Find an open proposal by its id, for a person who decides on it.

    Args:
        project (ProjectSession): The bound project.
        proposal_id (int): The operation id of the proposal's line.

    Returns:
        StoredProposal: The proposal.

    Raises:
        ActionProposalError: The log holds no open proposal with that id.
    """
    for stored in stored_proposals(project.operations.entries()):
        if stored.proposal_id == proposal_id and stored.state == "open":
            return stored
    problem = f"there is no open proposal {proposal_id}"
    raise ActionProposalError(problem, f"run `{ACCEPT_COMMAND}` without an id to list them")


def proposed_step(stored: StoredProposal) -> Step:
    """Build the step a stored proposal names, exactly as it was proposed.

    Args:
        stored (StoredProposal): The proposal.

    Returns:
        Step: The step; its plan hash is the proposal's input digest.

    Raises:
        ActionProposalError: The step waits for no person, or its digest is another one now
            (another version computes it differently), so it is not the plan that was proposed.
    """
    proposal = stored.proposal
    if proposal.action == ProposeCode.kind:
        problem = f"proposal {stored.proposal_id} files agent code and waits for no person"
        raise ActionProposalError(problem, _HUMAN_ACT)
    read = ProposeAction(
        action=proposal.action,
        parameters_json=proposal.parameters_json,
        rationale=proposal.rationale,
        predicted_outcome=proposal.predicted_outcome,
    ).proposed()
    step = read.as_recorded(parse_json(proposal.parameters_json.encode())) or read
    if plan_hash(step.stored_form()) != proposal.input_digest:
        problem = f"proposal {stored.proposal_id} was made by another version of SpectraFit"
        raise ActionProposalError(problem, "reject it and have the agent propose the step again")
    return step


def _proposal_for(step: Step, digest: str, project: ProjectSession) -> StoredProposal | None:
    """Find the proposal an agent's commit of a step would accept.

    Args:
        step (Step): The step, its labels resolved.
        digest (str): Its plan hash.
        project (ProjectSession): The bound project.

    Returns:
        StoredProposal | None: The newest proposal of the plan in any state; None if there is
            none or the step needs none.
    """
    if not needs_proposal(type(step)):
        return None
    return proposal_of(project.operations.entries(), digest)


def _require_recorded_inputs(step: Step, project: ProjectSession) -> None:
    """Refuse an agent's commit on a document that only an unrecorded preview made.

    A view keeps what it made in the session, so a step can read it there, but no Operation says
    how it was made: the commit would not trace to a proposal, and the CLI could not repeat it.
    A log with a line of format 1 or 2, which names no results, cannot tell and refuses nothing.

    Args:
        step (Step): The step, its labels resolved.
        project (ProjectSession): The bound project.

    Raises:
        LineageError: An input the session holds is neither stored nor made by a recorded step.
    """
    held = project.workspace.documents
    inputs = [i for i in input_ids(step) if i in held and not project.store.contains(i)]
    if not inputs:
        return
    entries = project.operations.entries()
    if not all(line.records_results for line in entries):
        return
    recorded = {made for line in entries for made in line.result_ids}
    for content_id in inputs:
        if content_id not in recorded:
            problem = f"the input {content_id} was made by a preview that no operation records"
            raise LineageError(problem, "propose and commit the step that made it, then this one")


def _redeemed(  # noqa: PLR0913, PLR0917 -- the token and what it is bound to
    gate: ApprovalGate,
    value: str,
    step: Step,
    digest: str,
    project: ProjectSession,
    proposal: StoredProposal | None,
) -> Approved:
    """Redeem a token for a plan and its proposal; the token is spent on every path.

    A proposal that was closed since the token was issued is refused by the rule of `log_check`
    at the start of the commit, before the step runs.

    Args:
        gate (ApprovalGate): The server's gate.
        value (str): The token the client sent.
        step (Step): The step.
        digest (str): Its plan hash.
        project (ProjectSession): The bound project.
        proposal (StoredProposal | None): The newest proposal of the plan.

    Returns:
        Approved: The preview digest, and whether a user was asked, recorded with the token.

    Raises:
        ProposalRequiredError: The step needs a proposal and the plan has none.
    """
    if proposal is None and needs_proposal(type(step)):
        with contextlib.suppress(ApprovalDeniedError):
            gate.redeem(value, digest, scope=_scope(project, None))
        raise ProposalRequiredError(step.kind)
    named = None if proposal is None else proposal.proposal_id
    return gate.approved(value, digest, scope=_scope(project, named))


def _dry_run(  # noqa: PLR0913 -- the keyword collaborators of commit_step
    step: Step,
    digest: str,
    *,
    approval: DryRun,
    project: ProjectSession | None,
    gate: ApprovalGate | None,
    door: Door,
) -> CommitOutcome:
    if project is not None:
        check = _rule(step, project, accepts=None)
        if check is not None:
            check(project.operations.entries())
    planned = None
    if type(step).effect == "files":
        planned = plan_step_writes(step, project=project, door=door)
        planned = planned.in_brief() if door == "mcp" else planned
    else:
        _admitted(step, project)
        _check_blob(step, project)
    outcome = CommitOutcome(status="dry_run", kind=step.kind, plan_hash=digest, planned=planned)
    if gate is None:
        return outcome
    if project is None:
        return _rebuilt(outcome, reason="unbound", next_step=_BIND)
    if needs_proposal(type(step)):
        proposal = _proposal_for(step, digest, project)
        if proposal is None or proposal.state != "open":
            return _rebuilt(outcome, reason="no_proposal", next_step=_propose_first(proposal))
        _require_recorded_inputs(step, project)
        outcome = outcome.model_copy(update={"proposal_id": proposal.proposal_id})
    if approval.defer_token:
        return _rebuilt(outcome, reason="awaiting_consent", next_step=_ASK)
    if needs_person(type(step)) and not gate.agent_commits:
        return _rebuilt(outcome, reason="needs_person", next_step=_ask_a_person(outcome))
    return _issued(outcome, gate, project, user_asked=False)


def _propose_first(newest: StoredProposal | None) -> str:
    if newest is None or newest.state != "accepted":
        return PROPOSE_HINT
    return (
        f"proposal {newest.proposal_id} of this step was already accepted and committed; go on "
        f"with its result, or to commit it once more {PROPOSE_HINT}"
    )


def _ask_a_person(outcome: CommitOutcome) -> str:
    return (
        "this client cannot ask the user, so nothing was written and proposal "
        f"{outcome.proposal_id} stays open; ask the user to accept it in a terminal, in the "
        f"project folder: {ACCEPT_COMMAND} {outcome.proposal_id} --project ."
    )


async def commit_after_consent(
    step: Step, *, ask: Ask, project: ProjectSession | None, gate: ApprovalGate
) -> CommitOutcome:
    """Dry-run a step at MCP and issue its token only if the user accepts.

    The consent flow of a door that can ask the user: a dry run with the token deferred, the
    question of `consent_text` with the agent's words about the very step the token is for, then
    `grant_token` on an accepted yes and `declined` otherwise. A dry run that is not awaiting
    consent (unbound, or a plan without an open proposal) is returned as it is, and nothing is
    asked; nor is anything if the proposal was closed since, or if the project changed so that
    the step names another plan now, which is a `PlanChangedError`.

    Args:
        step (Step): The step as the client gave it.
        ask (Ask): Asks the user; the door maps a decline, a cancel or a failure to False.
        project (ProjectSession | None): The bound project.
        gate (ApprovalGate): The server's gate.

    Returns:
        CommitOutcome: The dry run, with a token only after an accepted yes.
    """
    step = resolve_action(step, project)
    outcome = commit_step(
        step, approval=DryRun(defer_token=True), project=project, gate=gate, door="mcp"
    )
    if outcome.reason != "awaiting_consent":
        return outcome
    bound = _bound(step, project)
    if plan_hash(step.stored_form()) != outcome.plan_hash:
        changed = _changed(step)
        raise changed
    stored = _proposal_for(step, outcome.plan_hash, bound)
    named = None if stored is None or stored.state != "open" else stored.proposal_id
    if named != outcome.proposal_id:
        return _rebuilt(outcome, reason="no_proposal", next_step=_propose_first(stored))
    words = agent_words(step, stored)
    if await ask(consent_text(outcome, type(step).summary, blob=type(step).blob, agent=words)):
        return grant_token(outcome, gate=gate, project=bound)
    return declined(outcome)


def _rebuilt(
    outcome: CommitOutcome,
    *,
    reason: DryRunReason | None = None,
    next_step: str | None = None,
) -> CommitOutcome:
    data = outcome.model_dump()
    data.update(reason=reason, next_step=next_step)
    return CommitOutcome.model_validate(data)


def _scope(project: ProjectSession, proposal_id: int | None) -> str:
    # a token is bound to the project root and the proposal it accepts: one gate never carries a
    # plan to another project, nor the approval of one proposal to a later one of the same plan
    root = project.project.root.as_posix()
    return root if proposal_id is None else f"{root}\n{proposal_id}"


def _issued(
    outcome: CommitOutcome, gate: ApprovalGate, project: ProjectSession, *, user_asked: bool
) -> CommitOutcome:
    preview = None if outcome.planned is None else outcome.planned.preview_digest
    scope = _scope(project, outcome.proposal_id)
    token = gate.issue(outcome.plan_hash, preview, scope=scope, user_asked=user_asked)
    data = outcome.model_dump()
    data.update(
        confirm_token=token.value,
        expires_in_seconds=token.expires_in_seconds,
        reason=None,
        next_step=None,
    )
    return CommitOutcome.model_validate(data)


def grant_token(
    outcome: CommitOutcome, *, gate: ApprovalGate, project: ProjectSession
) -> CommitOutcome:
    """Issue the confirm token of a deferred dry run once the user accepted it at MCP.

    The MCP door calls it only after the user accepted the elicited consent. The token binds the
    plan hash and the preview digest of that dry run.

    Args:
        outcome (CommitOutcome): A dry run from `commit_step` with `DryRun(defer_token=True)`.
        gate (ApprovalGate): The server's gate.
        project (ProjectSession): The bound project; the token is bound to its root.

    Returns:
        CommitOutcome: The same dry run with the token and its lifetime; with reason
            `no_proposal` and no token if its proposal was closed while the user was asked.

    Raises:
        ValueError: The outcome is not a deferred dry run (reason `awaiting_consent`).
    """
    if outcome.status != "dry_run" or outcome.reason != "awaiting_consent":
        message = "a token is granted only for a dry run that awaits consent"
        raise ValueError(message)
    if outcome.proposal_id is not None:
        found = proposal_of(project.operations.entries(), outcome.plan_hash)
        if found is None or found.state != "open" or found.proposal_id != outcome.proposal_id:
            return _rebuilt(outcome, reason="no_proposal", next_step=PROPOSE_HINT)
    return _issued(outcome, gate, project, user_asked=True)


CONSENT_FILES: Final = 20
"""Most planned files a consent text lists by name."""

_KEPT_COPY: Final = (
    "It also keeps a copy of datasets/*.toml and claims/*.toml as they are now in "
    f"{STATE_FOLDER}/, for an undo."
)


def consent_text(
    outcome: CommitOutcome,
    summary: str,
    *,
    blob: Blob | None,
    agent: AgentWords | None = None,
    full: bool = False,
) -> str:
    """Write the approval question of a deferred dry run, from the server's own plan.

    The text holds the step kind and summary, the first 12 hex digits of the plan hash and,
    for a `files` step, each planned path with its size and each warning of the plan,
    written from its kind and formats only. The agent's own words, where the door gives them,
    follow it in lines that are marked as such (`agent_lines`). The names of the files are then
    among them, because an agent chooses the name of a snapshot or of a synthetic signal; this
    part keeps their number, folder, type and size.

    Args:
        outcome (CommitOutcome): A dry run from `commit_step` with `DryRun(defer_token=True)`.
        summary (str): The step class's summary.
        blob (Blob | None): What the commit also does to raw files: a propose writes one file
            and a discard removes one, both under ``.spectrafit/proposals/``; an undo writes
            the working copy back.
        agent (AgentWords | None): What the agent wrote; None where a person gave the step.
        full (bool): Cut nothing, for a terminal, where a person reads what a client cut.

    Returns:
        str: The question for the user.
    """
    plan = outcome.plan_hash.removeprefix("sha256:")[:12]
    names: list[str] = []
    listed = MAX_PLANNED_FILES if full else CONSENT_FILES
    lines = [f"Approve {_what_is_approved(outcome.kind)} (plan {plan})?", summary]
    if outcome.proposal_id is not None:
        lines.append(f"It accepts the agent's proposal {outcome.proposal_id}.")
    if outcome.planned is None:
        lines.append(_operation_effect(blob))
    else:
        files = outcome.planned.files
        if files:
            lines.append(f"It writes {len(files)} file(s) into the project:")
        if agent is None:
            lines += [f"- {terminal_line(f.path)} ({f.size} bytes)" for f in files[:listed]]
        else:
            lines += [_file_facts(n, item) for n, item in enumerate(files[:listed], 1)]
            names = [item.path for item in files[:listed]]
        if len(files) > listed:
            lines.append(f"- and {len(files) - listed} more")
        planned = outcome.planned
        if planned.documents:
            count = len(planned.documents)
            lines.append(
                f"It stores {count} document(s) in the project store, counting those already there."
            )
        warned = (
            *planned.warnings,
            *planned.axis_warnings,
            *planned.path_warnings,
            *planned.figure_warnings,
        )
        lines += [_warning_question(w) for w in warned]
    lines.append(_KEPT_COPY)
    if agent is not None:
        more = outcome.planned is not None and len(outcome.planned.files) > listed
        lines += agent_lines(agent, names, full=full, more=more)
    return "\n".join(lines)


def own_question(outcome: CommitOutcome, step: Step) -> str:
    """Write the approval question for the person who gave the step.

    It is `consent_text`; the description of a result that is stored stands in quotes below its
    first line. An agent's description never comes here: it is one of the agent's own words,
    which `agent_lines` marks.

    Args:
        outcome (CommitOutcome): The dry run of the step.
        step (Step): The step, as the person gave it.

    Returns:
        str: The question for the person.
    """
    question = consent_text(outcome, step.summary, blob=step.blob)
    if not isinstance(step, ProjectCommit) or step.description is None:
        return question
    first, rest = question.split("\n", 1)
    return f"{first}\nDescription: {quoted(step.description)}\n{rest}"


def _what_is_approved(kind: str) -> str:
    """Name what a yes to the approval question does.

    Args:
        kind (str): The step kind.

    Returns:
        str: The words after ``Approve``. Storing a result is said in plain words, with what is
            stored beside it: the raw signals and the steps the result was made from.
    """
    if kind == "commit":
        return "storing this result in the project, with the data and steps it was made from"
    return f"the commit of {kind}"


def _file_facts(number: int, item: PlannedFile) -> str:
    """Say what a planned file is, without its name, which an agent may have chosen.

    Args:
        number (int): Its number in the plan, which the line of its name repeats.
        item (PlannedFile): The file.

    Returns:
        str: The line: its type, the output folder it goes to and its size.
    """
    path = PurePosixPath(item.path)
    kind = terminal_line(path.suffix) or "a file"
    return f"- file {number}: {kind} in {terminal_line(path.parts[0])}/, {item.size} bytes"


def _warning_question(warning: PlanWarning) -> str:
    """Write the line of a planned warning in the approval question, from typed values only.

    Args:
        warning (PlanWarning): The warning of the plan.

    Returns:
        str: For a read, its kind and formats, or the numbers of the columns without their
            headers, which a file may word as it likes; for a report without its plot, the broken
            rules; for a snapshot, its kind, the count and
            the lines of the snapshot files that hold such a text, at most `CONSENT_FILES` of
            them. No field name and no text: a key of a document is a user's own word.
    """
    if isinstance(warning, ReadWarning):
        return (
            f"Warning ({warning.kind}): the file could also be {', '.join(warning.also)}; give "
            'file_type to choose, file_type="columns" confirms the table.'
        )
    if isinstance(warning, PlotLeftOutWarning):
        rules = ", ".join(warning.rules)
        return (
            f"Warning ({warning.kind}): the report has no plot, because of the figure rule {rules}."
        )
    if isinstance(warning, AxisWarning):
        line = "column" if warning.orientation == "columns" else "row"
        others = [f"{line} {n + 1} (axis_index {n})" for n in warning.candidates]
        others += [f"{warning.more} more"] if warning.more else []
        return (
            f"Warning ({warning.kind}): {line} {warning.axis_index + 1} (axis_index "
            f"{warning.axis_index}) was read as the axis, but its numbers go up and down, while "
            f"{', '.join(others)} {'runs' if len(others) == 1 else 'run'} in one direction."
        )
    lines = list(dict.fromkeys(f"{p.file} line {p.line}" for p in warning.places))
    named = ", ".join(lines[:CONSENT_FILES])
    if len(lines) > CONSENT_FILES:
        named += f" and {len(lines) - CONSENT_FILES} more"
    if warning.count > len(warning.places):
        named += "; not every place is listed"
    return (
        f"Warning ({warning.kind}): {warning.count} field(s) of user-written text hold an "
        f"absolute path ({named}); the snapshot takes the text unchanged."
    )


def declined(outcome: CommitOutcome) -> CommitOutcome:
    """Mark a deferred dry run whose consent was declined, cancelled or failed: no token.

    Args:
        outcome (CommitOutcome): A dry run from `commit_step` with `DryRun(defer_token=True)`.

    Returns:
        CommitOutcome: The dry run with reason `declined` and the next step.

    Raises:
        ValueError: The outcome is not a deferred dry run.
    """
    if outcome.status != "dry_run" or outcome.reason != "awaiting_consent":
        message = "only a dry run that awaits consent can be declined"
        raise ValueError(message)
    next_step = "nothing was written; run the dry run again to ask for approval once more"
    return _rebuilt(outcome, reason="declined", next_step=next_step)


def _operation_effect(blob: Blob | None) -> str:
    match blob:
        case None:
            return "It appends one operation to the project log and writes no other file."
        case "add":
            return (
                "It appends one operation to the project log and writes one proposal file under "
                f"{STATE_FOLDER}/{PROPOSALS}/; it writes no other file."
            )
        case "remove":
            return (
                "It appends one operation to the project log and removes one proposal file under "
                f"{STATE_FOLDER}/{PROPOSALS}/; it writes no other file."
            )
        case "restore":
            return (
                "It overwrites and removes files datasets/*.toml and claims/*.toml to match the "
                "recorded state and appends one operation to the project log."
            )
        case _:
            assert_never(blob)


def _proposal_step(step: Step) -> ProposeCode | DiscardProposal | None:
    blob = type(step).blob
    match blob:
        case None | "restore":
            return None
        case "add":
            return ProposeCode.model_validate(step.model_dump())
        case "remove":
            return DiscardProposal.model_validate(step.model_dump())
        case _:
            assert_never(blob)


def _check_blob(step: Step, project: ProjectSession | None) -> None:
    proposal = _proposal_step(step)
    if proposal is not None and project is not None:
        check_proposal_step(project, proposal)


def _rule(step: Step, project: ProjectSession, *, accepts: int | None) -> LogCheck | None:
    """Give every rule the log must keep for a commit; checked before the step and at the append.

    Args:
        step (Step): The step, its labels resolved.
        project (ProjectSession): The bound project.
        accepts (int | None): The proposal an agent's commit accepts; None otherwise.

    Returns:
        LogCheck | None: The rules of the proposals, of stale inputs, of a replay, of claims and
            of QC decisions.
    """
    rule = birth_check(project, step, log_check(step, accepts=accepts))
    return qc_check(step, claim_check(project, step, batch_check(project, step, rule)))


def _commit[O: BaseModel](  # noqa: PLR0913 -- the commit's collaborators, keyword-checked
    step: Step,
    output: type[O],
    digest: str,
    project: ProjectSession,
    door: Door,
    *,
    effect: Literal["operation", "files"],
    expected: str | None,
    act: _Act,
    check: bool = True,
) -> tuple[CommitOutcome, O]:
    rule = _rule(step, project, accepts=act.proposal_id)
    if rule is not None:
        rule(project.operations.entries())
    act = act.model_copy(update={"working_copy": project.take_working_copy()})
    _renew_inputs(project, step)
    resolved = _admitted(step, project)
    _hold(project, step, door)
    match effect:
        case "operation":
            if check and expected is not None:
                raise _changed(step)
            made = run_step(resolved, output, project.fetch, door=door)
            entry = _record_operation(project, step, _result_ids(made), act=act, rule=rule)
            _keep(project, step, made)
            planned = None
        case "files":
            made = run_step(resolved, output, project.fetch, door=door)
            planned = _planned_any(project, made)
            if check and planned.preview_digest != expected:
                raise _changed(step)
            if isinstance(made, ReadSignals):
                entry = _store_and_record(project, made, step=step, act=act)
                _keep(project, step, made)
                refresh_index(project)
            elif isinstance(made, CommitCandidate):
                entry = _commit_and_record(project, made, step=step, act=act, rule=rule)
                refresh_index(project)
            elif isinstance(made, ReplayPlan):
                entry = _commit_and_record(
                    project, made.commit, step=step, act=act, rule=rule, batch=made.batch
                )
                refresh_index(project)
            else:
                entry = _write_and_record(
                    project, _file_contents(step, made), planned, step=step, act=act
                )
        case _:
            assert_never(effect)
    outcome = CommitOutcome(
        status="committed",
        kind=step.kind,
        plan_hash=digest,
        operation_id=entry.operation_id,
        planned=planned.in_brief() if planned is not None and door == "mcp" else planned,
        proposal_id=entry.proposal_id,
    )
    return outcome, made


def _renew_inputs(project: ProjectSession, step: Step) -> None:
    """Make the stored documents a step names young again, before its line names them.

    A cleanup leaves young documents alone, so one that runs at the same moment does not take a
    document this commit is about to name (`spectrafit.project.gc`). A document younger than
    `RENEW_SECONDS` stays as it is, so the project index is not renewed with every commit.

    Args:
        project (ProjectSession): The bound session.
        step (Step): The step, its labels resolved.
    """
    before = time.time() - RENEW_SECONDS
    renewed = False
    for content_id in input_ids(step):
        with contextlib.suppress(FileNotFoundError):
            if project.store.object_path(content_id).stat().st_mtime < before:
                renewed |= project.store.renew(content_id)
    if renewed:
        refresh_index(project)


def _record_operation(
    project: ProjectSession,
    step: Step,
    result_ids: tuple[ContentHash, ...],
    *,
    act: _Act,
    rule: LogCheck | None,
) -> Operation:
    """Append the Operation of an `operation` step, with the raw files its `blob` names.

    Args:
        project (ProjectSession): The bound session.
        step (Step): The step as the client gave it.
        result_ids (tuple[ContentHash, ...]): The documents it made.
        act (_Act): Who committed, the proposal it accepts and the working copy it found.
        rule (LogCheck | None): The rule of the append.

    Returns:
        Operation: The appended Operation.
    """
    proposal = _proposal_step(step)
    if proposal is not None:
        return commit_proposal_step(
            project,
            proposal,
            origin=act.origin,
            accepts=act.proposal_id,
            working_copy=act.working_copy,
        )
    found = act.working_copy or project.take_working_copy()
    rule = move_check(step, rule)
    restored = (
        restoring(project, step, found, rule)
        if isinstance(step, Undo)
        else contextlib.nullcontext(rule)
    )
    with restored as check:
        return project.operations.recording(found).append(
            origin=act.origin,
            step=step.stored_form(),
            result_ids=result_ids,
            proposal_id=act.proposal_id,
            check=check,
        )


def _commit_and_record(  # noqa: PLR0913 -- the commit's collaborators, keyword-checked
    project: ProjectSession,
    plan: CommitCandidate,
    *,
    step: Step,
    act: _Act,
    rule: LogCheck | None,
    batch: tuple[RebuiltRun, ...] = (),
) -> Operation:
    """Store a result through `commit_result`, then append the Operation that names its run.

    The one call of `commit_result`: the lineage is replayed in a
    fresh process and the result stored only if the bytes match. A refused attempt keeps its
    `RunEntry` and the raw signals stored before the replay, appends no Operation and raises.
    The stored `RunEntry` is the commit point, so nothing is undone after it; a failed
    Operation append re-raises its own error, its problem prefixed with the stored run, so
    every door's message names the run (`_record_run`). An agent's result is stored
    under the append lock, so a proposal rejected during the replay leaves no result.

    The lineage of a replay's last run holds its whole batch, so one call stores every rebuilt run.
    Each one that takes the place of a stored run gets its own entry in the run ledger.

    Args:
        project (ProjectSession): The bound session.
        plan (CommitCandidate): The step's output, carrying the candidate.
        step (Step): The step as the client gave it.
        act (_Act): Who committed, and the proposal it accepts.
        rule (LogCheck | None): The rule of the append.
        batch (tuple[RebuiltRun, ...]): The runs a `Replay` rebuilt, inputs first; the Operation
            names the new ones.

    Returns:
        Operation: The appended Operation, with the run's id.

    Raises:
        LineageError: The result was not stored: its lineage is broken or it did not replay.
    """
    candidate = plan.candidate()
    appended: list[Operation] = []

    def storing(run_id: RunId, store: Callable[[], None]) -> None:
        line = _Run(run_id=run_id, result_ids=tuple(run.new for run in batch))
        appended.append(_record_run(project, step, act, line, store, rule))

    stored = stored_runs(project) if batch else ()
    entry = commit_result(
        candidate.document,
        candidate.workspace,
        project.runs,
        storing=storing,
        upstream=tuple(dict.fromkeys(run.new for run in batch[:-1] if run.old in stored)),
    )
    if not entry.stored:
        kind = "BrokenLineage: " if broken_lineage(entry) else ""
        problem = f"the result {plan.target} was not stored ({entry.status}): {kind}{entry.reason}"
        raise LineageError(problem, _refused_next_step(entry, candidate))
    project.replace_workspace(candidate.workspace)
    return appended[0]


def _refused_next_step(entry: RunEntry, candidate: Candidate) -> str:
    """Say what to do about a result that was not stored.

    Args:
        entry (RunEntry): The ledger entry of the refused attempt.
        candidate (Candidate): The result and the workspace that resolves its lineage.

    Returns:
        str: For a broken lineage the next step of `_lineage_next_step`; else to run the step
            again.
    """
    again = "run the step again; report it if it repeats"
    if entry.status != "broken_lineage" or entry.content_id is None:
        return again
    return _lineage_next_step(entry.content_id, candidate, again)


def _lineage_next_step(content_id: str, candidate: Candidate, otherwise: str) -> str:
    """Say what to do about a result whose lineage cannot be followed, in every door.

    Two causes cannot be helped by any step: the commit names a raw signal, which its read
    stored already, or the document the lineage stops at was made by an operation that no step
    of a project is, such as ``rixs_cut``.

    Args:
        content_id (str): Id of the document the lineage was to be walked from, or stopped at.
        candidate (Candidate): The result and the workspace that resolves its lineage.
        otherwise (str): The next step for every other cause.

    Returns:
        str: The next step.
    """
    held = candidate.workspace.with_document(candidate.document)
    try:
        stopped = held.fetch(content_id)
    except LineageError:
        return otherwise
    if isinstance(stopped, RawSignal):
        return "the read already stored a raw signal; commit takes the result id of a fit"
    if isinstance(stopped, PreparedSignal | ModelledResult | DerivedTable) and (
        stopped.operation.name not in {step.kind for step in registered_steps()}
    ):
        return (
            "such a spectrum cannot be stored in a project yet, as no step of a project "
            "makes it; the result stays usable in Python"
        )
    return otherwise


class _Run(BaseModel):
    """What the Operation of a stored result names.

    Attributes:
        run_id (RunId): The run of the result.
        result_ids (tuple[ContentHash, ...]): The runs a replay rebuilt; empty for a plain commit,
            whose result another line records.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: RunId
    result_ids: tuple[ContentHash, ...] = ()


def _record_run(  # noqa: PLR0913, PLR0917 -- the facts of one line and its rule
    project: ProjectSession,
    step: Step,
    act: _Act,
    run: _Run,
    store: Callable[[], None],
    rule: LogCheck | None,
) -> Operation:
    """Store a replayed result and append the Operation that names its run.

    An agent's commit and a replay store under the append lock, after the rule. A human's commit
    of one result stores before it waits for the lock, because its run entry is the commit point:
    the rule is checked right before the store and again at the append.

    Args:
        project (ProjectSession): The bound session.
        step (Step): The step as the client gave it.
        act (_Act): Who committed, and the proposal it accepts.
        run (_Run): The run's id and the runs a replay rebuilt.
        store (Callable[[], None]): Writes the result and its ``stored`` run entry.
        rule (LogCheck | None): The rule of the append; nothing is stored if it refuses.

    Returns:
        Operation: The appended Operation.

    Raises:
        SpectraFitError: The append failed; if the result was stored before, the message names
            the stored run.
    """
    done: list[str] = []

    def write() -> None:
        store()
        done.append(f"the result is stored as run {run.run_id}; its Operation was not recorded")

    locked = act.proposal_id is not None or bool(run.result_ids)
    if not locked:
        if rule is not None:
            rule(project.operations.entries())
        write()
    check = write_before_append(rule, write) if locked else rule
    try:
        return project.operations.recording(act.working_copy).append(
            origin=act.origin,
            step=step,
            run_id=run.run_id,
            result_ids=run.result_ids,
            proposal_id=act.proposal_id,
            check=check,
        )
    except SpectraFitError as error:
        error.problem = ": ".join([*done, error.problem])
        raise
    except BaseException as error:
        for stored in done:
            error.add_note(stored)
        raise


def _made(output: BaseModel) -> tuple[Document, ...]:
    if isinstance(output, ReadSignals):
        return output.signals
    return held_documents(output)


def _result_ids(output: BaseModel) -> tuple[ContentHash, ...]:
    """Name the documents an operation step made, for its Operation.

    Args:
        output (BaseModel): What the step returned.

    Returns:
        tuple[ContentHash, ...]: The content id of each document its output holds, in order,
            each once.
    """
    return tuple(dict.fromkeys(content_hash(doc) for doc in _made(output)))


def _keep(project: ProjectSession, step: Step, output: BaseModel) -> None:
    """Keep a step run and the documents its output holds in the session.

    Args:
        project (ProjectSession): The bound session.
        step (Step): The step as the client gave it.
        output (BaseModel): What it returned.
    """
    made = _made(output)
    if made:
        project.replace_workspace(project.workspace.with_step(step, made))


def _file_contents(step: Step, output: BaseModel) -> FileContents:
    if isinstance(output, FileContents):
        return output
    message = f"the files step {step.kind} returned {type(output).__name__}"
    raise TypeError(message)


def _planned_any(project: ProjectSession, output: BaseModel) -> PlannedWrites:
    """Plan a `files` step's output: files to write, or documents to store.

    Args:
        project (ProjectSession): The bound session.
        output (BaseModel): The step's output, `FileContents`, `ReadSignals`,
            `CommitCandidate` or `ReplayPlan`.

    Returns:
        PlannedWrites: The plan and its digest.

    Raises:
        TypeError: The output is none of them (a wiring fault).
    """
    if isinstance(output, ReadSignals):
        return planned_documents(output)
    if isinstance(output, CommitCandidate):
        return planned_commit(output)
    if isinstance(output, ReplayPlan):
        return planned_commit(output.commit)
    if isinstance(output, FileContents):
        return _planned(project, output)
    message = f"a files step returned {type(output).__name__}, which plans no write"
    raise TypeError(message)


def planned_documents(output: ReadSignals) -> PlannedWrites:
    """Plan the documents a store-writing `files` step puts into the object store.

    Args:
        output (ReadSignals): The step's output.

    Returns:
        PlannedWrites: No files or folders; the content ids in put order, each once, the
            digest over them, and the step's warnings and what each signal is, which the digest
            leaves out.
    """
    ids = tuple(dict.fromkeys(content_hash(doc) for doc in output.signals))
    body: dict[str, JsonValue] = {"files": [], "folders": [], "documents": list(ids)}
    preview = "sha256:" + hashlib.sha256(canonical_json(body)).hexdigest()
    labels = output.labels or (None,) * len(output.signals)
    return PlannedWrites(
        files=(),
        folders=(),
        documents=ids,
        preview_digest=preview,
        warnings=output.warnings,
        axis_warnings=output.axis_warnings,
        signals=tuple(
            PlannedSignal(
                content_id=content_id,
                label=label,
                axis_unit=signal.axis_unit,
                value_unit=signal.value_unit,
                n_points=signal.axis.size,
            )
            for content_id, label, signal in zip(
                output.content_ids, labels, output.signals, strict=True
            )
        ),
    )


def planned_commit(output: CommitCandidate) -> PlannedWrites:
    """Plan a commit of a result: the content ids on its lineage, no file.

    The digest covers the ids and the lineage (its SpecKey, or why it is broken) only; the
    bytes the fresh replay makes are not known before the commit.

    Args:
        output (CommitCandidate): The commit step's output.

    Returns:
        PlannedWrites: No files or folders; the content ids and the digest over them and the
            lineage.
    """
    lineage: JsonValue = output.spec_key if output.broken is None else output.broken
    body: dict[str, JsonValue] = {
        "files": [],
        "folders": [],
        "documents": list(output.documents),
        "lineage": lineage,
    }
    preview = "sha256:" + hashlib.sha256(canonical_json(body)).hexdigest()
    return PlannedWrites(files=(), folders=(), documents=output.documents, preview_digest=preview)


def _store_and_record(
    project: ProjectSession, contents: ReadSignals, *, step: Step, act: _Act
) -> Operation:
    """Put the documents into the store, append the Operation, then index the labels.

    An object this commit created is removed again if the append fails, so a refused or
    interrupted commit leaves neither; an object that was stored before, or that another commit
    stored meanwhile, is kept. The other way round is not covered for a human's commit: if
    another commit finds an object this one created and is recorded before this append fails,
    the object is removed. An agent's commit puts its objects under the append lock.
    `ObjectStore.put` says which files are new and checks an object it finds, so a damaged one, or
    one of another version that reads as another signal, refuses the commit instead of standing
    for the signal just read.

    The labels are indexed after the append and outside its undo, so the objects of a committed
    read are never removed: `record_labels` logs an index it cannot read or write and returns.

    Args:
        project (ProjectSession): The bound session.
        contents (ReadSignals): The step's output.
        step (Step): The step as the client gave it.
        act (_Act): Who committed, and the proposal it accepts.

    Returns:
        Operation: The appended Operation.
    """
    store = project.store
    created: list[Path] = []

    def write() -> None:
        for content_id, doc in zip(contents.content_ids, contents.signals, strict=True):
            store.renew(content_id)
            store.put(doc, created=created)

    try:
        check = write_before_append(log_check(step, accepts=act.proposal_id), write)
        entry = project.operations.recording(act.working_copy).append(
            origin=act.origin,
            step=step,
            proposal_id=act.proposal_id,
            check=check,
        )
    except BaseException:
        undo_created(project.project, created, ())
        raise
    record_labels(
        project,
        contents.content_ids,
        tuple(zip(contents.labels, contents.columns, strict=True)),
        contents.signals,
    )
    return entry


def _changed(step: Step) -> PlanChangedError:
    problem = f"the plan of {step.kind} changed since its dry run"
    return PlanChangedError(problem, "run the dry run again and approve the new plan")


def _file_sha256(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _own_folder(project: ProjectSession, name: str) -> str:
    """Check the folder a step makes for its files: one plain name, new or empty.

    Args:
        project (ProjectSession): The bound session.
        name (str): The folder, as the user named it.

    Returns:
        str: The same name.

    Raises:
        ProjectPathError: The name is no single portable folder name, is hidden, is one the
            project uses itself, or belongs to a file or to a folder that is not empty.
    """
    try:
        _check_path(name)
    except ValueError as error:
        raise ProjectPathError(str(error), _FOLDER_NAME) from None
    if "/" in name or name.startswith("."):
        problem = f"{name} is no folder directly below the project folder, or it is hidden"
        raise ProjectPathError(problem, _FOLDER_NAME)
    if name.casefold() in _PROJECT_FOLDERS:
        problem = f"the project keeps files of its own in the folder {name}"
        raise ProjectPathError(problem, _FOLDER_NAME)
    if not is_real_folder(project.project, PurePosixPath(name)):
        problem = f"the folder {name} is a symbolic link"
        raise ProjectPathError(problem, _FOLDER_NAME)
    folder = project.project.root / name
    with _writing(name):
        taken = folder.exists() and (not folder.is_dir() or any(folder.iterdir()))
    if taken:
        problem = f"{name} already exists and is not an empty folder, so nothing was written"
        raise ProjectPathError(
            problem, f"choose another folder name, such as {name}-2, or move {name} away first"
        )
    return name


def _target(project: ProjectSession, path: str, own_folder: str | None = None) -> PurePosixPath:
    try:
        _check_path(path)
    except ValueError as error:
        raise ProjectPathError(str(error), "plan files under a fixed project folder") from None
    relative = PurePosixPath(path)
    if relative.parts and relative.parts[0].casefold() == _HUMAN_ONLY_FOLDER:
        problem = f"the planned file {path} is below {_HUMAN_ONLY_FOLDER}/, where no step writes"
        next_step = "a human promotes code there with `sf project promote-code`"
        raise ProjectPathError(problem, next_step)
    allowed = OUTPUT_FOLDERS if own_folder is None else {own_folder}
    if len(relative.parts) < _FOLDER_AND_NAME or relative.parts[0] not in allowed:
        folders = ", ".join(sorted(allowed))
        problem = f"the planned file {path} is not inside one of the folders {folders}"
        raise ProjectPathError(problem, "plan files under a fixed project folder")
    if not is_real_folder(project.project, relative.parent):
        problem = f"a folder on the way to {path} is a symbolic link or leaves the project"
        raise ProjectPathError(problem, "replace the link with a real folder")
    if os.path.lexists(project.project.root / relative):
        problem = f"the planned file {path} already exists and is never overwritten"
        raise ProjectPathError(problem, "choose another name")
    return relative


def _planned(project: ProjectSession, contents: FileContents) -> PlannedWrites:
    files: list[PlannedFile] = []
    folders: list[str] = []
    seen: set[str] = set()
    own = None if contents.own_folder is None else _own_folder(project, contents.own_folder)
    for item in contents.files:
        relative = _target(project, item.path, own)
        if item.path in seen:
            problem = f"the planned file {item.path} is planned twice"
            raise ProjectPathError(problem, "plan each file once")
        seen.add(item.path)
        for parent in reversed(relative.parents[:-1]):
            name = parent.as_posix()
            if name not in folders and not (project.project.root / parent).is_dir():
                folders.append(name)
        files.append(
            PlannedFile(path=item.path, size=len(item.data), sha256=_file_sha256(item.data))
        )
    body: dict[str, JsonValue] = {
        "files": [{"path": f.path, "size": f.size, "sha256": f.sha256} for f in files],
        "folders": list(folders),
    }
    preview = "sha256:" + hashlib.sha256(canonical_json(body)).hexdigest()
    return PlannedWrites(
        files=tuple(files),
        folders=tuple(folders),
        preview_digest=preview,
        path_warnings=tuple(
            path_warning(w.places, listed=MAX_PLANNED_PLACES)
            for w in contents.warnings
            if isinstance(w, PathInTextWarning)
        ),
        figure_warnings=tuple(w for w in contents.warnings if isinstance(w, PlotLeftOutWarning)),
    )


@contextlib.contextmanager
def _writing(name: str) -> Generator[None]:
    """Say which file or folder a step may not write, in place of a bare error of the system.

    Args:
        name (str): The file or folder, relative to the project folder.

    Yields:
        None: While the block opens, makes or lists it.

    Raises:
        ProjectPathError: The user may not write there, or the disk is mounted read-only.
        OSError: Any other error of the system, unchanged.
    """
    try:
        yield
    except OSError as error:
        if error.errno not in {errno.EACCES, errno.EPERM, errno.EROFS}:
            raise
        problem = f"{name} cannot be written, because this user has no permission to write there"
        next_step = "change the permissions of the folder, or work in a copy of the project"
        raise ProjectPathError(problem, next_step) from error


def _make_folder(project: ProjectSession, name: str, made: list[Path]) -> None:
    if not is_real_folder(project.project, PurePosixPath(name)):
        problem = f"the folder {name} became a symbolic link"
        raise ProjectPathError(problem, "replace the link with a real folder")
    folder = project.project.root / name
    with _writing(name):
        folder.mkdir()
    made.append(folder)


def _create(target: Path, data: bytes, made: list[Path]) -> None:
    try:
        with _writing(target.name):
            descriptor = os.open(target, _CREATE_FLAGS, 0o644)
    except FileExistsError:
        problem = f"{target.name} appeared after the dry run and is never overwritten"
        raise ProjectPathError(problem, "run the dry run again") from None
    made.append(target)  # before the first byte, so a failed write is undone too
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(descriptor, view) :]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_and_record(
    project: ProjectSession,
    contents: FileContents,
    planned: PlannedWrites,
    *,
    step: Step,
    act: _Act,
) -> Operation:
    root = project.project.root
    made_files: list[Path] = []
    made_folders: list[Path] = []

    def write() -> None:
        for name in planned.folders:
            _make_folder(project, name, made_folders)
        for item in contents.files:
            _create(root / item.path, item.data, made_files)
        step.check_written(tuple(root / item.path for item in contents.files))

    try:
        check = write_before_append(log_check(step, accepts=act.proposal_id), write)
        return project.operations.recording(act.working_copy).append_files(
            origin=act.origin,
            step=step,
            files=planned.files,
            proposal_id=act.proposal_id,
            check=check,
        )
    except BaseException:
        undo_created(project.project, made_files, made_folders)
        raise
