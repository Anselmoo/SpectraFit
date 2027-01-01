"""Read-only summaries of a bound project for the doors.

Each function reads one collaborator of a `ProjectSession` and returns a bounded summary: the
newest `RECENT` entries and the total count. Nothing here writes, creates a folder or follows a
link; a missing ledger reads as empty. The object store holds the documents and the kept steps;
they are counted apart here, and a plan is a kept step.
"""

import re
import stat
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from spectrafit.project.hashing import ContentHash
from spectrafit.project.identities import Digest, RunId
from spectrafit.project.ledger import RunStatus
from spectrafit.project.operation_log import Origin
from spectrafit.project.proposals import ID_PATTERN, blob_path, open_proposals
from spectrafit.project.session import ProjectSession
from spectrafit.project.store import ObjectStore
from spectrafit.steps import STEP_NAME_PATTERN

_DIGEST: Final = r"^sha256:[0-9a-f]{64}$"

RECENT: Final = 100
"""Most entries a summary lists; the newest ones, oldest first."""


class ProjectStatus(BaseModel):
    """The bound project at a glance.

    Attributes:
        root_name (str): The name of the project folder (never the full path).
        policy (str): How the door admits paths (`strict` at MCP).
        stored_objects (int): Documents in the object store, kept steps left out.
        stored_plans (int): Steps the object store keeps.
        runs (int): Entries in the run ledger.
        stored_runs (int): Runs whose status is `stored`.
        operations (int): Committed operations.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    root_name: str
    policy: str
    stored_objects: int
    stored_plans: int
    runs: int
    stored_runs: int
    operations: int


class RunRow(BaseModel):
    """One run of the ledger, with no free text: its reason and flag messages stay out.

    Attributes:
        run_id (RunId): The run.
        status (RunStatus): Stored, or why not.
        spec_key (Digest | None): SpecKey of the recipe.
        result_digest (Digest | None): ResultDigest of the candidate.
        content_id (ContentHash | None): Content id of the candidate.
        flags (tuple[str, ...]): The codes of its flags.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: RunId
    status: RunStatus
    spec_key: Digest | None = None
    result_digest: Digest | None = None
    content_id: ContentHash | None = None
    flags: tuple[str, ...] = ()


class RunSummary(BaseModel):
    """The newest runs of the ledger.

    Attributes:
        total (int): All entries.
        entries (tuple[RunRow, ...]): The newest `RECENT`, oldest first.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    total: int
    entries: tuple[RunRow, ...]


class OperationRow(BaseModel):
    """One committed operation, without its parameters.

    Attributes:
        operation_id (int): Its position in the log.
        origin (Origin): Which door committed it.
        kind (str): The step kind.
        plan_hash (str): The operation digest.
        proposal_id (int | None): The operation that holds the proposal an agent's commit
            accepted; None otherwise.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    operation_id: int
    origin: Origin
    kind: str = Field(pattern=STEP_NAME_PATTERN, max_length=64)
    plan_hash: str = Field(pattern=_DIGEST)
    proposal_id: int | None = None


class OperationSummary(BaseModel):
    """The newest operations of the log.

    Attributes:
        total (int): All operations.
        entries (tuple[OperationRow, ...]): The newest `RECENT` of SpectraFit's own form.
        foreign (int): Operations among the newest whose kind or digest has another form;
            counted, never echoed.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    total: int
    entries: tuple[OperationRow, ...]
    foreign: int = 0


class ProposalRow(BaseModel):
    """One open agent code proposal, without its text.

    Attributes:
        proposal_id (str): The sha256 of its bytes.
        size (int): Its size in bytes.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    proposal_id: str = Field(pattern=ID_PATTERN)
    size: int


class ProposalSummary(BaseModel):
    """The open proposals, by id and size only; never their text.

    Attributes:
        total (int): All open proposals.
        entries (tuple[ProposalRow, ...]): The first `RECENT` by id.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    total: int
    entries: tuple[ProposalRow, ...]


def proposal_summary(project: ProjectSession) -> ProposalSummary:
    """List the open proposals by id and size.

    Args:
        project (ProjectSession): The bound project.

    Returns:
        ProposalSummary: The count and the rows.
    """
    ids = open_proposals(project)
    rows = tuple(
        ProposalRow(proposal_id=pid, size=blob_path(project, pid).lstat().st_size)
        for pid in ids[:RECENT]
    )
    return ProposalSummary(total=len(ids), entries=rows)


class PlanSummary(BaseModel):
    """The plans of the project: the steps its object store keeps.

    Attributes:
        total (int): All plans.
        digests (tuple[str, ...]): The newest `RECENT` plan digests, sorted.
        foreign (int): Entries of the store's folders that are not of the store's own form.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    total: int
    digests: tuple[str, ...]
    foreign: int = 0


_SHARD: Final = re.compile(r"[0-9a-f]{2}")
"""The name of a folder of objects: the first two digits of their ids."""
_OBJECTS: Final = re.compile("objects")
"""The name of the one folder in the root of the store."""


def _entries(folder: Path) -> list[Path]:
    """List a folder.

    Args:
        folder (Path): The folder.

    Returns:
        list[Path]: Its entries; none if it is not there, as in a project that stored nothing.
    """
    try:
        return list(folder.iterdir())
    except FileNotFoundError:
        return []


def _split(folder: Path, name: re.Pattern[str]) -> tuple[list[Path], int]:
    """Tell the real folders of the store's own form in a folder from everything else.

    Args:
        folder (Path): The folder.
        name (re.Pattern[str]): The names of the store's own form.

    Returns:
        tuple[list[Path], int]: Those folders, no link among them, and the count of the rest.
    """
    paths = _entries(folder)
    folders = [p for p in paths if name.fullmatch(p.name) and stat.S_ISDIR(p.lstat().st_mode)]
    return folders, len(paths) - len(folders)


def _foreign_entries(store: ObjectStore) -> int:
    """Count what stands in the folders of the store and is not of its own form.

    Args:
        store (ObjectStore): The store.

    Returns:
        int: Each entry of another form once, where it stands; what a folder of another name
            holds is not looked at.
    """
    objects = {store.object_path(content_id).name for content_id in store.ids()}
    roots, count = _split(store.root, _OBJECTS)
    for root in roots:
        shards, others = _split(root, _SHARD)
        count += others
        count += sum(
            1
            for shard in shards
            for path in _entries(shard)
            if path.name not in objects or not path.name.startswith(shard.name)
        )
    return count


def plan_summary(project: ProjectSession) -> PlanSummary:
    """List the digests of the kept steps.

    A digest comes from a file name of the store's own form (`ObjectStore.ids`) alone; every
    entry of another form is counted in `foreign` and never named.

    Args:
        project (ProjectSession): The bound project.

    Returns:
        PlanSummary: The count, the digests and the count of foreign entries.
    """
    digests = project.plans.digests()
    foreign = _foreign_entries(project.store)
    return PlanSummary(total=len(digests), digests=digests[-RECENT:], foreign=foreign)


def run_summary(project: ProjectSession) -> RunSummary:
    """List the newest entries of the run ledger.

    Args:
        project (ProjectSession): The bound project.

    Returns:
        RunSummary: The count and the newest entries.
    """
    entries = project.runs.entries()
    rows = tuple(
        RunRow(
            run_id=e.run_id,
            status=e.status,
            spec_key=e.spec_key,
            result_digest=e.result_digest,
            content_id=e.content_id,
            flags=tuple(flag.code for flag in e.flags),
        )
        for e in entries[-RECENT:]
    )
    return RunSummary(total=len(entries), entries=rows)


def operation_summary(project: ProjectSession) -> OperationSummary:
    """List the newest committed operations, without their parameters.

    Args:
        project (ProjectSession): The bound project.

    Returns:
        OperationSummary: The count and the newest rows.
    """
    entries = project.operations.entries()
    newest = entries[-RECENT:]
    rows = tuple(
        OperationRow(
            operation_id=e.operation_id,
            origin=e.origin,
            kind=e.kind,
            plan_hash=e.plan_hash,
            proposal_id=e.proposal_id,
        )
        for e in newest
        if own_kind(e.kind) and re.fullmatch(_DIGEST, e.plan_hash) is not None
    )
    return OperationSummary(total=len(entries), entries=rows, foreign=len(newest) - len(rows))


def own_kind(kind: str) -> bool:
    """Tell whether a recorded kind has the form of a Step kind.

    Args:
        kind (str): The kind as the ledger holds it.

    Returns:
        bool: True for a Step kind; any other text is never echoed to a client.
    """
    return len(kind) <= 64 and re.fullmatch(STEP_NAME_PATTERN, kind) is not None  # noqa: PLR2004 -- the StepName bound


def project_status(project: ProjectSession) -> ProjectStatus:
    """Summarise the bound project.

    Args:
        project (ProjectSession): The bound project.

    Returns:
        ProjectStatus: Counts of objects, plans, runs and operations.
    """
    steps = frozenset(project.plans.digests())
    runs = project.runs.entries()
    return ProjectStatus(
        root_name=project.project.root.name,
        policy=str(project.policy),
        stored_objects=sum(1 for i in project.store.ids() if i not in steps),
        stored_plans=len(steps),
        runs=len(runs),
        stored_runs=sum(1 for entry in runs if entry.stored),
        operations=len(project.operations.entries()),
    )
