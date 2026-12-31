"""Collections: a named list of documents that changes only when the user changes it.

A collection holds content ids, never "the newest one". A step that makes a new revision of a
member therefore changes nothing in the collection; `MoveMember` is the explicit act that lets a
member stand for another revision.

A collection has no file of its own. `NewCollection` and `MoveMember` are operations, so each
commit is one line of the operation log, and `project_collections` reads the collections back from
those lines in order. Every earlier state stays in the log, and an agent changes a collection only
through a proposal, like everything else.
"""

from collections.abc import Iterable
from typing import Annotated, ClassVar, Final, override

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
)

from spectrafit.errors import SpectraFitError
from spectrafit.project.dataset_revisions import dataset_revisions
from spectrafit.project.document_index import bound_session
from spectrafit.project.hashing import ContentHash
from spectrafit.project.operation_log import LogCheck, Operation
from spectrafit.project.paths import StoredStep
from spectrafit.project.session import ProjectSession
from spectrafit.project.tiers import PreparedSignal, RawSignal
from spectrafit.steps import Door, Effect, FetchDocument, Step, Unit, register_step

type CollectionName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")]
"""The name of a collection or a snapshot: a letter or digit, then up to 63 letters, digits,
``_`` or ``-``, so it is a portable file name."""

MAX_MEMBERS: Final = 1000
"""Most members of a collection, and most documents of a snapshot."""

_LIST: Final = "list the collections with sf project list-collections"


class CollectionError(SpectraFitError, ValueError):
    """A collection does not exist, or a change of it makes no sense; nothing was recorded."""


class Collection(BaseModel):
    """A named list of documents.

    Attributes:
        name (CollectionName): Its name.
        members (tuple[ContentHash, ...]): The content ids, each once, in the user's order.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: CollectionName
    members: tuple[ContentHash, ...]


class ProjectCollections(BaseModel):
    """The collections of a project.

    Attributes:
        collections (tuple[Collection, ...]): The collections, in the order they were first made.
        unread_lines (tuple[int, ...]): The ``operation_id`` of each log line that should change
            a collection and does not: its parameters are damaged, or it moves a member the
            collection does not hold at that point. Empty for a log nobody edited.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    collections: tuple[Collection, ...]
    unread_lines: tuple[int, ...] = ()

    def named(self, name: str) -> Collection:
        """Give the collection of a name.

        Args:
            name (str): The name.

        Returns:
            Collection: The collection as it is now.

        Raises:
            CollectionError: There is none.
        """
        for collection in self.collections:
            if collection.name == name:
                return collection
        problem = f"the project has no collection {name!r}"
        raise CollectionError(problem, _LIST)


def require_distinct(ids: tuple[str, ...]) -> tuple[str, ...]:
    """Refuse a list that names a document twice.

    Args:
        ids (tuple[str, ...]): The content ids.

    Returns:
        tuple[str, ...]: The same ids.

    Raises:
        ValueError: An id is repeated.

    Examples:
        >>> require_distinct(("a", "b"))
        ('a', 'b')
        >>> require_distinct(("a", "a"))
        Traceback (most recent call last):
        ...
        ValueError: the document a is named twice
    """
    seen: set[str] = set()
    for content_id in ids:
        if content_id in seen:
            message = f"the document {content_id} is named twice"
            raise ValueError(message)
        seen.add(content_id)
    return ids


def moved(collection: Collection, member: str, to: str) -> Collection:
    """Put another document at the place of a member; every other member keeps its place.

    Args:
        collection (Collection): The collection.
        member (str): The content id it holds now.
        to (str): The content id it holds afterwards.

    Returns:
        Collection: The changed collection; the given one is left as it is.

    Raises:
        CollectionError: ``member`` is no member, or ``to`` is one already.

    Examples:
        >>> a, b, c = ("sha256:" + letter * 64 for letter in "abc")
        >>> moved(Collection(name="fig-2", members=(a, b)), a, c).members == (c, b)
        True
    """
    if member not in collection.members:
        problem = f"{member} is no member of the collection {collection.name!r}"
        raise CollectionError(problem, _LIST)
    if to in collection.members:
        problem = f"{to} is already a member of the collection {collection.name!r}"
        raise CollectionError(
            problem, "name another revision, or make the collection new without it"
        )
    members = tuple(to if held == member else held for held in collection.members)
    return Collection(name=collection.name, members=members)


def require_known(project: ProjectSession, ids: Iterable[str]) -> None:
    """Refuse an id that is no document the project could give back to another process.

    A kept step is an object of the store too, but it is no document.

    Args:
        project (ProjectSession): The bound project.
        ids (Iterable[str]): The content ids.

    Raises:
        CollectionError: An id is neither stored nor recorded by a line of the operation log,
            such as the product of a preview, or it is the digest of a kept step.
    """
    store = project.store
    missing = [
        content_id
        for content_id in ids
        if not store.contains(content_id) or store.stored_type(content_id) == StoredStep.DOC_TYPE
    ]
    if not missing:
        return
    recorded = {made for line in project.operations.entries() for made in line.result_ids}
    for content_id in missing:
        if content_id not in recorded:
            problem = f"{content_id} is neither stored in the project nor made by a recorded step"
            raise CollectionError(problem, "commit the step that makes it, then name it again")


def _one_dataset(project: ProjectSession, member: str, to: str) -> bool:
    """Tell whether two signals are revisions of one dataset.

    A stored signal that no line of the log made is in the listing of its own dataset only when
    the listing starts from it, so both are asked.

    Args:
        project (ProjectSession): The bound project.
        member (str): The content id of one signal.
        to (str): The content id of the other.

    Returns:
        bool: True if the listing of one names the other.
    """
    return any(
        other in {revision.content_id for revision in dataset_revisions(project, one).revisions}
        for one, other in ((member, to), (to, member))
    )


def _require_same_kind(project: ProjectSession, member: str, to: str) -> None:
    """Refuse a move to something that cannot be a later state of the member.

    Args:
        project (ProjectSession): The bound project.
        member (str): The content id of the member.
        to (str): The content id it would move to.

    Raises:
        CollectionError: The member is a signal and ``to`` is no revision of its dataset, or it
            is another document and ``to`` has another type.
    """
    old, new = project.fetch(member), project.fetch(to)
    if isinstance(old, RawSignal | PreparedSignal):
        if isinstance(new, RawSignal | PreparedSignal) and _one_dataset(project, member, to):
            return
        problem = f"{to} is no revision of the dataset of {member}"
    elif type(new) is type(old):
        return
    else:
        problem = f"{to} is a {type(new).DOC_TYPE}, not a {type(old).DOC_TYPE}"
    raise CollectionError(problem, "to change what it holds, make the collection new")


@register_step
class NewCollection(Step):
    """Name a list of documents; a name that exists gets the new list instead of its old one.

    Attributes:
        name (CollectionName): The collection's name.
        members (tuple[ContentHash, ...]): The content ids it holds, each once; each is stored in
            the project or made by a recorded step.
    """

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "new_collection"
    summary: ClassVar[str] = (
        "Name a list of documents of the bound project by their content ids. A later revision of "
        "a member never enters the collection by itself; using the same name again "
        "replaces the list."
    )
    output_model: ClassVar[type[BaseModel]] = Collection
    effect: ClassVar[Effect] = "operation"

    name: CollectionName
    members: tuple[ContentHash, ...] = Field(min_length=1, max_length=MAX_MEMBERS)

    @field_validator("members")
    @classmethod
    def _distinct(cls, members: tuple[str, ...]) -> tuple[str, ...]:
        return require_distinct(members)

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> Collection:
        """Check the members and give the collection as the commit will record it.

        Args:
            fetch (FetchDocument | None): The bound session's fetch; it names the project.
            door (Door): Unused: the collection is the same from every door.

        Returns:
            Collection: The collection.
        """
        require_known(bound_session(fetch, "documents are collected"), self.members)
        return Collection(name=self.name, members=self.members)


@register_step
class MoveMember(Step):
    """Let a member of a collection stand for another revision of the same dataset.

    Attributes:
        collection (CollectionName): The collection's name.
        member (ContentHash): The content id it holds now.
        to (ContentHash): The content id it holds afterwards, at the same place: another revision
            of the member's dataset; for a document that is no signal, one of the same type.
    """

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "move_member"
    summary: ClassVar[str] = (
        "Move one member of a collection to another revision of its dataset; every other member "
        "stays as it is."
    )
    output_model: ClassVar[type[BaseModel]] = Collection
    effect: ClassVar[Effect] = "operation"

    collection: CollectionName
    member: ContentHash
    to: ContentHash

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> Collection:
        """Check the move and give the collection as it will be after the commit.

        Args:
            fetch (FetchDocument | None): The bound session's fetch; it names the project.
            door (Door): Unused: the collection is the same from every door.

        Returns:
            Collection: The changed collection.
        """
        project = bound_session(fetch, "a member is moved")
        changed = moved(project_collections(project).named(self.collection), self.member, self.to)
        require_known(project, (self.to,))
        _require_same_kind(project, self.member, self.to)
        return changed


def _after(line: Operation, held: dict[str, Collection]) -> Collection:
    """Give the collection a line of the log leaves behind.

    Args:
        line (Operation): A `NewCollection` or a `MoveMember` line.
        held (dict[str, Collection]): The collections before it, by name.

    Returns:
        Collection: The collection after it.

    Raises:
        CollectionError: The line moves a member that is not there.
        ValidationError: The line's parameters are not those of its step.
    """  # noqa: DOC502  # ValidationError is raised by pydantic
    if line.kind == NewCollection.kind:
        made = NewCollection.model_validate_json(line.parameters_json)
        return Collection(name=made.name, members=made.members)
    move = MoveMember.model_validate_json(line.parameters_json)
    now = ProjectCollections(collections=tuple(held.values())).named(move.collection)
    return moved(now, move.member, move.to)


def _collections_after(lines: Iterable[Operation]) -> ProjectCollections:
    """Apply the lines of a log in order.

    Args:
        lines (Iterable[Operation]): The log.

    Returns:
        ProjectCollections: The collections afterwards, and the lines that could not be used.
    """
    held: dict[str, Collection] = {}
    unread: list[int] = []
    for line in lines:
        if line.kind not in {NewCollection.kind, MoveMember.kind}:
            continue
        try:
            after = _after(line, held)
        except (CollectionError, ValidationError):
            unread.append(line.operation_id)
        else:
            held[after.name] = after
    return ProjectCollections(collections=tuple(held.values()), unread_lines=tuple(unread))


def project_collections(project: ProjectSession) -> ProjectCollections:
    """Read the collections of a project from its operation log.

    Args:
        project (ProjectSession): The bound project.

    Returns:
        ProjectCollections: The collections as they are now, and the lines that could not be used.
    """
    return _collections_after(project.operations.entries())


def move_check(step: Step, rule: LogCheck | None) -> LogCheck | None:
    """Add to the rule of an append that a move must still fit the collection.

    Two processes may move one member at the same moment. The check runs under the append lock, so
    the later one is refused instead of being recorded without an effect.

    Args:
        step (Step): The step to commit.
        rule (LogCheck | None): The rule the append has already.

    Returns:
        LogCheck | None: Both rules for a `MoveMember`; the given one for every other step.
    """
    if not isinstance(step, MoveMember):
        return rule

    def check(entries: tuple[Operation, ...]) -> None:
        if rule is not None:
            rule(entries)
        moved(_collections_after(entries).named(step.collection), step.member, step.to)

    return check


@register_step
class ListCollections(Step):
    """List the collections of the bound project; a view, it writes nothing."""

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "list_collections"
    summary: ClassVar[str] = (
        "List the collections of the bound project, each with the content ids it holds."
    )
    output_model: ClassVar[type[BaseModel]] = ProjectCollections
    effect: ClassVar[Effect] = "view"

    @override
    def run(
        self, fetch: FetchDocument | None = None, *, door: Door = "library"
    ) -> ProjectCollections:
        """Read the collections from the operation log of the bound project.

        Args:
            fetch (FetchDocument | None): The bound session's fetch; it names the project.
            door (Door): Unused: the list is the same from every door.

        Returns:
            ProjectCollections: The collections.
        """
        return project_collections(bound_session(fetch, "collections are listed"))
