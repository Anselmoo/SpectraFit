"""Agent actions as typed proposals in the operation log.

An agent files every writing step as a `Proposal` before it commits it: the step (its kind and
its canonical parameters), the input digest, a rationale and a predicted outcome. The record is
the line of `ProposeAction` in the operation log and its id is that line's `operation_id`, so no
second store exists. A proposal is in one of three states, read from the log alone:

- ``open``: no later line closes it;
- ``accepted``: an agent's commit with a confirm token, or a person's `sf project accept-action`,
  names it (`Operation.proposal_id`); the commit's plan hash equals the proposal's input digest;
- ``rejected``: a `RejectAction` names it; nothing is run or stored.

`spectrafit.project.operations.commit_step` is the only acceptance, with a confirm token or with
`HumanApproval.accepts`.
It finds the proposal by the plan hash of the step it is given, so the commit tools keep their
two arguments; a plan has at most one open proposal. `log_check` states the rules
once; a commit applies them before it runs and again under the append lock of the log.

Agent code proposals (`spectrafit.project.proposals`) are another record: the bytes of a program
that only a human promotes. Storing one is an agent action like any other and is proposed too.
"""

from typing import Annotated, ClassVar, Final, Literal, Self, override

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
)

from spectrafit.errors import LogError, SpectraFitError, shorten, spec_error
from spectrafit.project.claim_ledger import SelectClaim, named_selection
from spectrafit.project.hashing import ContentHash, plan_hash
from spectrafit.project.labels import resolve_step_labels
from spectrafit.project.operation_log import RECORD_KINDS, LogCheck, Operation
from spectrafit.project.replay_step import Replay, named_replay
from spectrafit.project.session import ProjectSession
from spectrafit.project.undo import Undo, named_undo
from spectrafit.schema import canonical_json
from spectrafit.steps import (
    UNIT_PREFIX,
    Door,
    FetchDocument,
    Step,
    Unit,
    register_step,
    registered_steps,
)
from spectrafit.steps.options import argument_problem

MAX_PROPOSAL_TEXT: Final = 2_000
"""Most characters of a rationale or a predicted outcome."""

PROPOSE_TOOL: Final = "project_propose_action_commit"
"""The MCP tool that files a proposal; refusals name it as the next step."""

PROPOSE_HINT: Final = (
    f"propose it with {PROPOSE_TOOL}, a tool of the unit project, which --units must include "
    "(give the step, a rationale and a predicted outcome), then run the dry run again"
)
"""What an agent does before it can commit a step."""

type ProposalText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_PROPOSAL_TEXT)
]
"""A rationale or a predicted outcome: text that is not only spaces."""

type ProposalState = Literal["open", "accepted", "rejected"]
"""Whether a proposal waits for a decision, or which one it got."""

_SHOWN_KIND: Final = 64


class ActionProposalError(SpectraFitError):
    """A proposal or a rejection is refused: no such writing step, or no open proposal."""


class ProposalRequiredError(SpectraFitError):
    """An agent's commit names no open stored proposal for its step and parameters.

    Attributes:
        kind (str): The step kind of the refused commit.
    """

    def __init__(self, kind: str) -> None:
        """Write the problem of one step kind; the next step names `PROPOSE_TOOL`.

        Args:
            kind (str): The step kind of the refused commit.
        """
        self.kind: str = kind
        problem = f"no open proposal is stored for this {kind} and its parameters"
        super().__init__(problem, PROPOSE_HINT)

    @override
    def __reduce__(self) -> tuple[type[Self], tuple[str]]:
        """Pickle by the kind, the only constructor argument.

        Returns:
            tuple[type[Self], tuple[str]]: The class and its arguments.
        """
        return type(self), (self.kind,)


class ActionPlan(BaseModel):
    """What a proposal would do once accepted.

    Attributes:
        action (str): The step kind.
        input_digest (ContentHash): The plan hash its commit must have.
        next_step (str): How it is accepted or rejected.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    action: str
    input_digest: ContentHash
    next_step: str


class Proposal(Step):
    """The stored record of one proposed agent action, the form the operation log keeps.

    Attributes:
        unit (ClassVar[Unit]): Project.
        kind (ClassVar[str]): ``propose_action``.
        summary (ClassVar[str]): The record's description.
        output_model (ClassVar[type[BaseModel]]): `ActionPlan`.
        action (str): The kind of the proposed step.
        parameters_json (str): RFC 8785 canonical JSON of its parameters with their defaults,
            as the Operation of its commit records them.
        input_digest (ContentHash): The plan hash of the proposed step.
        rationale (ProposalText): Why the agent proposes it.
        predicted_outcome (ProposalText): What the agent expects it to give.
    """

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "propose_action"
    summary: ClassVar[str] = "The record of one proposed agent action."
    output_model: ClassVar[type[BaseModel]] = ActionPlan

    action: str
    parameters_json: str
    input_digest: ContentHash
    rationale: ProposalText
    predicted_outcome: ProposalText

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> ActionPlan:
        """Describe the proposal.

        Args:
            fetch (FetchDocument | None): Unused.
            door (Door): Unused.

        Returns:
            ActionPlan: The action, its digest and how it is decided.
        """
        del fetch, door
        unit = _writing_step(self.action).unit
        tool = f"{UNIT_PREFIX[unit]}_{self.action}_commit"
        next_step = (
            f"commit this proposal, then call {tool} with the same parameters; "
            "or reject it with project_reject_action_commit"
        )
        return ActionPlan(action=self.action, input_digest=self.input_digest, next_step=next_step)


@register_step
class ProposeAction(Step):
    """Propose one writing step; the agent's commit of that step accepts the proposal.

    Attributes:
        unit (ClassVar[Unit]): Project.
        kind (ClassVar[str]): ``propose_action``.
        summary (ClassVar[str]): The tool description.
        output_model (ClassVar[type[BaseModel]]): `ActionPlan`.
        action (str): The kind of the step, such as ``fit`` or ``smooth``.
        parameters_json (str): Its parameters as one JSON object in a text.
        rationale (ProposalText): Why this step is proposed.
        predicted_outcome (ProposalText): What it is expected to give.
    """

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "propose_action"
    summary: ClassVar[str] = (
        "Propose one writing step with its rationale and predicted outcome before its commit. "
        "The proposal is recorded in the project; an agent's commit of any step needs an open "
        "proposal of exactly that step and its parameters."
    )
    output_model: ClassVar[type[BaseModel]] = ActionPlan

    action: str = Field(description="The kind of the proposed step, such as fit or smooth.")
    parameters_json: str = Field(
        description="The parameters of the step as a JSON object, the same as its commit gets."
    )
    rationale: ProposalText = Field(description="Why this step is proposed.")
    predicted_outcome: ProposalText = Field(description="What the step is expected to give.")

    def proposed(self) -> Step:
        """Build the proposed step from its kind and parameters.

        Parameters that do not validate raise a `SpecError` that lists every path.

        Returns:
            Step: The step, validated by its own model.

        Raises:
            ActionProposalError: A text of the step fits in no command-line argument, so the
                CLI could not repeat it (`argument_problem`).
        """
        step_cls = _writing_step(self.action)
        try:
            step = step_cls.model_validate_json(self.parameters_json)
        except ValidationError as error:
            report = spec_error(error)
            raise report from error
        problem = argument_problem(step)
        if problem is not None:
            raise ActionProposalError(problem, "shorten the text or remove the character")
        return step

    @override
    def stored_form(self) -> Proposal:
        """Give the record the operation log keeps.

        The proposed step enters in its own stored form, so the code of a code proposal is in
        neither the log nor the digest.

        Returns:
            Proposal: The proposed step with its input digest.
        """
        stored = self.proposed().stored_form()
        return Proposal(
            action=stored.kind,
            parameters_json=canonical_json(stored.model_dump(mode="json")).decode(),
            input_digest=plan_hash(stored),
            rationale=self.rationale,
            predicted_outcome=self.predicted_outcome,
        )

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> ActionPlan:
        """Check the proposed step and name its digest; write nothing, run nothing.

        Args:
            fetch (FetchDocument | None): Unused.
            door (Door): Unused.

        Returns:
            ActionPlan: The action, its digest and how it is decided.
        """
        return self.stored_form().run(fetch, door=door)


class RejectPlan(BaseModel):
    """The proposal a rejection closes.

    Attributes:
        proposal_id (int): Its id.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    proposal_id: int


@register_step
class RejectAction(Step):
    """Reject an open proposal: one Operation records it; nothing is run and nothing stored.

    Attributes:
        unit (ClassVar[Unit]): Project.
        kind (ClassVar[str]): ``reject_action``.
        summary (ClassVar[str]): The tool description.
        output_model (ClassVar[type[BaseModel]]): `RejectPlan`.
        proposal_id (int): The proposal, named by the operation id its commit returned.
    """

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "reject_action"
    summary: ClassVar[str] = (
        "Reject an open proposal of an agent action. The rejection is recorded, the proposed "
        "step is not run and its commit is refused."
    )
    output_model: ClassVar[type[BaseModel]] = RejectPlan

    proposal_id: int = Field(ge=1, description="The operation id of the stored proposal.")

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> RejectPlan:
        """Name the proposal; write nothing.

        Args:
            fetch (FetchDocument | None): Unused.
            door (Door): Unused.

        Returns:
            RejectPlan: The id.
        """
        del fetch, door
        return RejectPlan(proposal_id=self.proposal_id)


class StoredProposal(BaseModel):
    """A proposal as the log holds it, with its state.

    Attributes:
        proposal_id (int): The `operation_id` of its line.
        proposal (Proposal): The record.
        state (ProposalState): Open, accepted or rejected.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    proposal_id: int
    proposal: Proposal
    state: ProposalState


def _writing_step(kind: str) -> type[Step]:
    """Find the registered step an agent may propose.

    Args:
        kind (str): The step kind.

    Returns:
        type[Step]: Its class.

    Raises:
        ActionProposalError: No registered step has the kind, it writes nothing, no door
            commits it, or it is itself the record of a proposal.
    """
    step_cls = next((cls for cls in registered_steps() if cls.kind == kind), None)
    if step_cls is None:
        problem = f"no step of kind {shorten(kind, _SHOWN_KIND)} is installed"
        raise ActionProposalError(problem, _kind_hint(kind))
    if not _proposable_step(step_cls):
        problem = f"the step {kind} is not proposed"
        raise ActionProposalError(problem, "call it directly; propose a step that writes")
    return step_cls


def _proposable_step(step_cls: type[Step]) -> bool:
    """Tell whether an agent can propose a step: it writes and a door commits it.

    Args:
        step_cls (type[Step]): The step class.

    Returns:
        bool: False for a view, for a step no door commits and for the two record steps.
    """
    return not step_cls.view_only and step_cls.committable and needs_proposal(step_cls)


def _kind_hint(word: str) -> str:
    """Say what to pass instead of a word that is no step kind.

    Args:
        word (str): The word given as the kind.

    Returns:
        str: The kind behind the word, if it is the tool name of a step that can be proposed;
            else every kind that can be proposed, sorted.
    """
    steps = tuple(cls for cls in registered_steps() if _proposable_step(cls))
    for cls in steps:
        tool = f"{UNIT_PREFIX[cls.unit]}_{cls.kind}"
        if word in (tool, f"{tool}_commit"):
            return f"'{word}' is a tool name; name its kind, '{cls.kind}'"
    return f"name one of these kinds: {', '.join(sorted(cls.kind for cls in steps))}"


def needs_proposal(step_cls: type[Step]) -> bool:
    """Tell whether an agent's commit of a step needs a stored proposal.

    Every step does except the two that make the record itself, `ProposeAction` and
    `RejectAction`: a proposal of a proposal would never end.

    Args:
        step_cls (type[Step]): The step class.

    Returns:
        bool: False only for the two steps of the record.

    Examples:
        >>> needs_proposal(ProposeAction), needs_proposal(RejectAction)
        (False, False)
    """
    return step_cls.kind not in RECORD_KINDS


def resolve_action(step: Step, project: ProjectSession | None) -> Step:
    """Resolve the labels of a step, or complete an undo, a replay or a selection, also proposed.

    The proposed step is resolved as its commit will be, so both have one plan hash.

    Args:
        step (Step): The step as the client gave it.
        project (ProjectSession | None): The bound project; None is unbound.

    Returns:
        Step: The step whose ``source`` is a content id, the undo that names its command, the
            replay that names its batch, or the selection of claims that holds its verdict; any
            other step unchanged.
    """
    if not isinstance(step, ProposeAction):
        return _resolved(step, project)
    proposed = _resolved(step.proposed(), project)
    resolved = canonical_json(proposed.model_dump(mode="json")).decode()
    return step.model_copy(update={"parameters_json": resolved})


def _resolved(step: Step, project: ProjectSession | None) -> Step:
    if isinstance(step, Undo) and project is not None:
        return named_undo(step, project)
    if isinstance(step, Replay) and project is not None:
        return named_replay(step, project)
    if isinstance(step, SelectClaim) and project is not None:
        return named_selection(step, project)
    return resolve_step_labels(step, project)


def _record[S: Step](step_cls: type[S], entry: Operation) -> S:
    """Read the step a proposal line or a rejection line records.

    Args:
        step_cls (type[S]): `Proposal` or `RejectAction`.
        entry (Operation): The line.

    Returns:
        S: The recorded step.

    Raises:
        LogError: The line's parameters are not those of the step.
    """
    try:
        return step_cls.model_validate_json(entry.parameters_json)
    except ValidationError as error:
        problem = f"operation log line {entry.operation_id} holds no valid {entry.kind}"
        raise LogError(problem, "restore the log from version control") from error


def stored_proposals(entries: tuple[Operation, ...]) -> tuple[StoredProposal, ...]:
    """Read every proposal of a log with its state, in file order.

    Args:
        entries (tuple[Operation, ...]): The lines of the operation log.

    Returns:
        tuple[StoredProposal, ...]: The proposals, oldest first. `_record` raises `LogError`
            for a line whose parameters are no proposal or rejection.
    """
    states: dict[int, ProposalState] = {}
    for entry in entries:
        if entry.proposal_id is not None:
            states[entry.proposal_id] = "accepted"
        elif entry.kind == RejectAction.kind:
            rejected = _record(RejectAction, entry).proposal_id
            states[rejected] = "rejected"
    return tuple(
        StoredProposal(
            proposal_id=entry.operation_id,
            proposal=_record(Proposal, entry),
            state=states.get(entry.operation_id, "open"),
        )
        for entry in entries
        if entry.kind == Proposal.kind
    )


def proposal_of(entries: tuple[Operation, ...], input_digest: str) -> StoredProposal | None:
    """Find the newest proposal of a plan; the open one, if the plan has one.

    Args:
        entries (tuple[Operation, ...]): The lines of the operation log.
        input_digest (str): The plan hash of the step.

    Returns:
        StoredProposal | None: The proposal in any state; None if the plan was never proposed.
    """
    for stored in reversed(stored_proposals(entries)):
        if stored.proposal.input_digest == input_digest:
            return stored
    return None


def log_check(step: Step, *, accepts: int | None) -> LogCheck | None:
    """Give the rule an append must keep with respect to the proposals of the log.

    Args:
        step (Step): The step to commit, its labels resolved.
        accepts (int | None): The proposal an agent's commit accepts; None otherwise.

    Returns:
        LogCheck | None: Raises to refuse: an accepted proposal must still be open and have the
            step's plan hash, a rejected one must be open, and a plan has at most one open
            proposal. None for a step no proposal rule touches.
    """
    if isinstance(step, RejectAction):
        return _rejectable(step.proposal_id)
    if isinstance(step, ProposeAction):
        return _proposable(step.stored_form().input_digest)
    if accepts is not None:
        return _acceptable(accepts, plan_hash(step.stored_form()), step.kind)
    return None


def _rejectable(proposal_id: int) -> LogCheck:
    def check(entries: tuple[Operation, ...]) -> None:
        for stored in stored_proposals(entries):
            if stored.proposal_id == proposal_id and stored.state == "open":
                return
        problem = f"there is no open proposal {proposal_id}"
        raise ActionProposalError(problem, "pass the operation id of an open proposal")

    return check


def _proposable(input_digest: str) -> LogCheck:
    def check(entries: tuple[Operation, ...]) -> None:
        found = proposal_of(entries, input_digest)
        if found is not None and found.state == "open":
            problem = f"proposal {found.proposal_id} of the same step is still open"
            raise ActionProposalError(problem, "commit that step, or reject the proposal first")

    return check


def _acceptable(proposal_id: int, input_digest: str, kind: str) -> LogCheck:
    def check(entries: tuple[Operation, ...]) -> None:
        found = proposal_of(entries, input_digest)
        if found is None or found.proposal_id != proposal_id or found.state != "open":
            raise ProposalRequiredError(kind)

    return check
