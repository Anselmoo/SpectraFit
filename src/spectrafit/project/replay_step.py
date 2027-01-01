"""Replay a stale run: rebuild it and every stale run upstream of it in one batch.

`Replay` names one run. Its closure is every stale document between that run and current inputs
(`Lineages.stale_closure`). The batch runs the recorded step of each one again, inputs first, with
the newest document in the place of every superseded input and with all other parameters, start
values included, as they were recorded. A ``seeded_from`` stays as it is too: start values are no
input, so a replay never waits for a seed and leaves its drift visible.

One commit stores the batch. The lineage of the last rebuilt run holds all the others, so it is
replayed once in a fresh process and stored only if every step makes the same bytes; one
Operation then names the old and the new runs, pair by pair. The old runs stay in the store.
"""

from collections.abc import Iterable, Mapping
from typing import ClassVar, override

from pydantic import BaseModel, ConfigDict, Field

from spectrafit.project.commit_step import (
    Candidate,
    CommitCandidate,
    hold_inputs,
    plan_commit,
    rebuilt_step,
)
from spectrafit.project.document_index import bound_session
from spectrafit.project.hashing import ContentHash, content_hash, plan_hash
from spectrafit.project.operation_log import LogCheck, Operation
from spectrafit.project.recipe import (
    LineageError,
    SkippedLine,
    Workspace,
    document_of,
    input_fields,
)
from spectrafit.project.session import ProjectSession, resolve_step_paths
from spectrafit.project.staleness import (
    REPLAY_KIND,
    Lineages,
    Supersede,
    lineages,
    makers_in,
)
from spectrafit.project.tiers import DerivedTable, ModelledResult, PreparedSignal
from spectrafit.schema import Document
from spectrafit.steps import Door, Effect, FetchDocument, Step, Unit, register_step, run_step


class RebuiltRun(BaseModel):
    """One run of a batch.

    Attributes:
        kind (str): The step that made it, and made it again.
        old (ContentHash): The stale run.
        new (ContentHash): The run in its place.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str
    old: ContentHash
    new: ContentHash


class ReplayPlan(BaseModel):
    """What a replay rebuilds.

    Attributes:
        batch (tuple[RebuiltRun, ...]): The rebuilt runs, each after the ones it was made from;
            the last one takes the place of the run that was named.
        commit (CommitCandidate): The result the commit stores, with its lineage.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    batch: tuple[RebuiltRun, ...] = Field(min_length=1)
    commit: CommitCandidate


@register_step
class Replay(Step):
    """Rebuild a stale run and every stale run it was made from, and store them.

    Attributes:
        target (ContentHash): The stale run.
        replaces (tuple[ContentHash, ...]): The stale runs the batch rebuilds, inputs first. Left
            out, they are looked up; the recorded step always names them, so an approval is for
            exactly this batch.
    """

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = REPLAY_KIND
    summary: ClassVar[str] = (
        "Rebuild a stale run and every stale run it was made from, in one batch, inputs first. "
        "Each step runs again on the documents that superseded its inputs. The new runs are stored "
        "once they replay in a fresh process; the old ones stay."
    )
    output_model: ClassVar[type[BaseModel]] = ReplayPlan
    effect: ClassVar[Effect] = "files"

    target: ContentHash
    replaces: tuple[ContentHash, ...] = ()

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> ReplayPlan:
        """Run the steps of the batch again; write nothing.

        Args:
            fetch (FetchDocument | None): The bound session's fetch; it names the project.
            door (Door): The door that called; passed on to each step.

        Returns:
            ReplayPlan: The new runs, carrying the candidate for the runner.

        Raises:
            LineageError: The run is not stale, or a step of the batch is no longer known.
        """
        project = bound_session(fetch, "a run is replayed")
        entries = project.operations.entries()
        found = lineages(project, (self.target,), entries).traced()
        replaces = _closure(found, self)
        workspace, rebuilt = _rebuild(project, found, replaces, door)
        last = rebuilt[-1].new
        plan = plan_commit(
            Candidate(
                content_id=last,
                document=workspace.fetch(last),
                workspace=workspace,
                rebuilt=True,
            )
        )
        if plan.broken is not None:
            problem = f"the lineage of {last} is broken: {plan.broken}"
            raise LineageError(problem, "replay a run made by steps from stored raw signals")
        return ReplayPlan(batch=rebuilt, commit=plan)


def _closure(found: Lineages, step: Replay) -> tuple[str, ...]:
    """Give the batch of a replay, as it is named or as the log gives it now.

    Args:
        found (Lineages): The lineage of the target.
        step (Replay): The replay.

    Returns:
        tuple[str, ...]: The stale runs, inputs first.

    Raises:
        LineageError: There is nothing to rebuild, or the step names another batch.
    """
    closure = found.stale_closure(step.target)
    if not closure:
        newest = found.newest(step.target)
        problem = f"{newest} is {found.state(newest).state}, so there is nothing to rebuild"
        raise LineageError(problem, "replay a run that sf project run-states shows as stale")
    if step.replaces not in {(), closure}:
        problem = f"the stale runs upstream of {step.target} are not the ones this replay names"
        raise LineageError(problem, "run the replay again without naming them")
    return closure


def named_replay(step: Replay, project: ProjectSession) -> Replay:
    """Give the replay with the runs it rebuilds, so its plan hash and its line name them.

    It refuses nothing: a replay with nothing to rebuild is refused when it runs, so a door first
    checks the approval it was given.

    Args:
        step (Replay): The replay as given.
        project (ProjectSession): The bound project.

    Returns:
        Replay: The step with its batch; a step that names one already is kept.
    """
    if step.replaces:
        return step
    found = lineages(project, (step.target,), project.operations.entries())
    return step.model_copy(update={"replaces": found.stale_closure(step.target)})


def batch_check(project: ProjectSession, step: Step, rule: LogCheck | None) -> LogCheck | None:
    """Add to the rule of an append that nothing was superseded while a replay ran.

    Otherwise the batch could rest on inputs that are no longer the newest ones, and be stale as
    soon as it is stored.

    Args:
        project (ProjectSession): The bound project, read as it is before the replay runs.
        step (Step): The step to commit.
        rule (LogCheck | None): The rule the append has already.

    Returns:
        LogCheck | None: Both rules for a `Replay`; the given one for every other step.
    """
    if not isinstance(step, Replay):
        return rule
    before = _replacements(project.operations.entries())

    def check(entries: tuple[Operation, ...]) -> None:
        if rule is not None:
            rule(entries)
        found = lineages(project, (step.target,), entries).traced()
        if _replacements(entries) != before or _closure(found, step) != step.replaces:
            problem = "a document was superseded while the replay ran"
            raise LineageError(problem, "run the replay again")

    return check


def _replacements(entries: tuple[Operation, ...]) -> tuple[int, ...]:
    """Name the lines that replaced a document, so one that was taken back again counts too.

    Args:
        entries (tuple[Operation, ...]): The lines of the operation log.

    Returns:
        tuple[int, ...]: Their operation ids.
    """
    kinds = {Supersede.kind, REPLAY_KIND}
    return tuple(line.operation_id for line in entries if line.kind in kinds)


def _rebuild(
    project: ProjectSession, found: Lineages, replaces: tuple[str, ...], door: Door
) -> tuple[Workspace, tuple[RebuiltRun, ...]]:
    """Run the recorded step of each stale run again on the newest inputs.

    Two runs that differed only in a replaced input become one step, which runs once.

    Args:
        project (ProjectSession): The bound project; documents another process made are rebuilt
            into its session first.
        found (Lineages): The lineage of the runs.
        replaces (tuple[str, ...]): The stale runs, inputs first.
        door (Door): The door that called.

    Returns:
        tuple[Workspace, tuple[RebuiltRun, ...]]: The session's workspace with the new runs, and
            the pairs of old and new runs in the same order.

    Raises:
        LineageError: A step makes a document that another one superseded; which of the two the
            user wants in this place is not the replay's to choose.
    """
    makers = makers_in(project.operations.entries())
    new_ids: dict[str, str] = {}
    made: dict[str, tuple[Step, Document]] = {}
    pairs: list[RebuiltRun] = []
    for old in replaces:
        step = _on_newest(_recorded(project, old, makers), found, new_ids)
        digest = plan_hash(step)
        if digest not in made:
            hold_inputs(project, step, door=door)
            workspace = _with(project.workspace, made.values())
            resolved = resolve_step_paths(step, project=project)
            output = run_step(resolved, type(step).output_model, workspace.fetch, door=door)
            made[digest] = (step, document_of(output))
        new = content_hash(made[digest][1])
        newest = found.newest(new)
        if newest not in {new, old}:
            problem = f"the replay of {old} makes {new}, which {newest} superseded"
            raise LineageError(problem, f"supersede {old} by {newest}, then replay again")
        new_ids[old] = new
        pairs.append(RebuiltRun(kind=step.kind, old=old, new=new))
    return _with(project.workspace, made.values()), tuple(pairs)


def _with(workspace: Workspace, made: Iterable[tuple[Step, Document]]) -> Workspace:
    for step, document in made:
        workspace = workspace.with_step(step, (document,))
    return workspace


def _on_newest(step: Step, found: Lineages, new_ids: Mapping[str, str]) -> Step:
    """Give a recorded step its newest inputs; every other parameter stays.

    Args:
        step (Step): The recorded step.
        found (Lineages): What superseded its inputs.
        new_ids (Mapping[str, str]): The runs of the batch that are rebuilt already.

    Returns:
        Step: The step to run, validated again.
    """

    def newest(content_id: str) -> str:
        last = found.newest(content_id)
        return new_ids.get(last, last)

    given = step.model_dump(mode="json")
    for name, many in input_fields(type(step)).items():
        value = getattr(step, name)
        given[name] = [newest(i) for i in value] if many else newest(value)
    return type(step).model_validate(given)


def _recorded(project: ProjectSession, content_id: str, makers: Mapping[str, Operation]) -> Step:
    """Find the step that made a document: in the operation log, else kept beside the store.

    Args:
        project (ProjectSession): The bound project.
        content_id (str): The document.
        makers (Mapping[str, Operation]): The line that made each recorded document.

    Returns:
        Step: The step as it was recorded.

    Raises:
        LineageError: The step is not known, or this release cannot read it.
    """
    line = makers.get(content_id)
    if line is not None:
        step = rebuilt_step(line)
        if isinstance(step, SkippedLine):
            problem = f"the step that made {content_id} cannot run again: {step.text()}"
            raise LineageError(problem, "run it by hand on the current inputs")
        return step
    document = project.fetch(content_id)
    kept = None
    if isinstance(document, PreparedSignal | ModelledResult | DerivedTable):
        kept = project.workspace.step(document.operation.digest)
    if kept is None:
        problem = f"no step that made {content_id} was recorded or kept"
        raise LineageError(problem, "run it by hand on the current inputs")
    return kept
