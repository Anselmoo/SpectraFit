"""Lineage on the object: from a document back to stored raw signals, as a recipe.

A derived document names its parents by content id and its producing step by operation
digest (`plan_hash`). `lineage_of` walks those links back to `RawSignal` roots (replay starts
at the stored, hash-verified RawSignal) and returns a `Recipe`: the roots and an ordered step
list whose inputs are named by graph position, never by content id (as in
`spectrafit.project.step_list`). A link that cannot be followed is `BrokenLineage`: a document whose
step is unknown, whose parents differ from
its step's inputs, or which no step produced.

A `Workspace` is where a session keeps what it ran: every step by its digest, every
document it made by content id, over an optional object store. A `PlanStore` reads and writes the
steps that the same object store keeps, each one checked against its digest when read.
`convert_plans` brings the step files of a project of an older layout into the store.

Names: a step's name lives only in the step list, never in a
session, a kept step or a file of its own. `lineage_of` names no step; `RecipeStep.name`
carries a name between a step list and its recipe (`recipe_of`, `step_list_of`), outside the
SpecKey. A list rebuilt from a lineage takes its names from the committed list
(`spectrafit.project.replay_artefact.step_list_of`, ``names_from``).
"""

import errno
import re
import typing
from collections.abc import Callable
from pathlib import Path
from typing import ClassVar, Final, Literal, Self, override

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from spectrafit.errors import SpectraFitError, StoreError, describe
from spectrafit.project.hashing import (
    ContentHash,
    SourceRef,
    content_hash,
    known_epochs,
    plan_hash,
    recorded_plan_hash,
)
from spectrafit.project.identities import Digest, result_digest, spec_key
from spectrafit.project.paths import StoredStep
from spectrafit.project.refs import RefStore
from spectrafit.project.registry import REGISTRY, STATE_REGISTRY
from spectrafit.project.store import ObjectStore
from spectrafit.project.tiers import (
    DerivedTable,
    ModelledResult,
    PreparedSignal,
    RawSignal,
    renamed_solver_options,
)
from spectrafit.schema import Document, SchemaError, canonical_json, parse_json
from spectrafit.schema.io import MAX_LOG_BYTES, read_capped
from spectrafit.steps import Step, StepName, registered_steps

_ACCESS: Final = "check that you may read the project folder, then try again"
_RESTORE_PROJECT: Final = "restore the project from a backup"
RECIPE_VERSION: Final[int] = 1
"""Version of the recipe layout below; a change of layout bumps it."""

_PLAN_FILE: Final = re.compile(r"([0-9a-f]{64})\.json")
"""The name of a step file in ``plans``, where an older layout kept the steps."""


type SkipReason = Literal[
    "unknown_kind",
    "not_an_operation",
    "makes_no_document",
    "parameters_invalid",
    "plan_hash_differs",
    "plan_hash_head",
    "input_not_held",
    "same_step",
    "re_run_raised",
    "id_differs",
]
"""Why the rebuild did not take an operation-log line."""


class SkippedLine(BaseModel):
    """One operation-log line the rebuild did not take, and why.

    Attributes:
        operation_id (int): The line's 1-based position in the log.
        kind (str): The step kind the line records.
        reason (SkipReason): The class of the skip.
        why (str): The reason in words, with the detail of this line.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    operation_id: int = Field(ge=1)
    kind: str
    reason: SkipReason
    why: str

    def text(self) -> str:
        """Say which line was skipped and why, as the refusal and the log show it.

        Returns:
            str: ``line <id> (<kind>): <why>``.
        """
        return f"line {self.operation_id} ({self.kind}): {self.why}"


type _ReducedLineage = tuple[
    Callable[[str, str, tuple[SkippedLine, ...]], "LineageError"],
    tuple[str, str, tuple[SkippedLine, ...]],
]
"""What `LineageError.__reduce__` gives pickle: the rebuild function and its arguments."""


class LineageError(SpectraFitError, LookupError):
    """A document or step cannot be found, or a stored step does not match its digest.

    A commit whose target no recorded step re-runs to is refused with this error;
    its text names the skipped lines and `skipped` carries them typed, so a caller reads the
    reason of each skip without parsing the text. Every other lineage failure has no skips.

    Attributes:
        skipped (tuple[SkippedLine, ...]): Every operation-log line a refused rebuild visited
            and did not take, the newest first; empty for any other lineage failure and for a
            rebuild that visited no line.
    """

    def __init__(
        self, problem: str, next_step: str, *, skipped: tuple[SkippedLine, ...] = ()
    ) -> None:
        """Store the problem, the next step and the skipped lines.

        Args:
            problem (str): What went wrong.
            next_step (str): What the reader can do about it.
            skipped (tuple[SkippedLine, ...]): The lines a refused rebuild did not take.
        """
        super().__init__(problem, next_step)
        self.skipped: tuple[SkippedLine, ...] = skipped

    @override
    def __reduce__(self) -> _ReducedLineage:
        """Pickle by the text as passed and the skipped lines.

        Returns:
            _ReducedLineage: `_lineage_error` with the problem, next step and skips.
        """
        problem, next_step = (str(part) for part in self.args)
        return _lineage_error, (problem, next_step, self.skipped)


def _lineage_error(problem: str, next_step: str, skipped: tuple[SkippedLine, ...]) -> LineageError:
    return LineageError(problem, next_step, skipped=skipped)


class RootRef(BaseModel):
    """An input that is the n-th root of the recipe.

    Attributes:
        root (int): Index into `Recipe.roots`.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    root: int = Field(ge=0)


class StepRef(BaseModel):
    """An input that is the output of the n-th step of the recipe.

    Attributes:
        step (int): Index into `Recipe.steps`, smaller than the reading step's own.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    step: int = Field(ge=0)


type NodeRef = RootRef | StepRef
"""A graph position: a root or an earlier step."""


class Binding(BaseModel):
    """The inputs one step parameter names.

    Attributes:
        field (str): Name of the step parameter that holds content ids.
        nodes (tuple[NodeRef, ...]): The inputs, in parameter order.
        many (bool): True for a tuple parameter, False for a single content id.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    field: str = Field(min_length=1)
    nodes: tuple[NodeRef, ...] = Field(min_length=1)
    many: bool


class RecipeStep(BaseModel):
    """One step of a recipe.

    Attributes:
        kind (str): Registered step kind.
        parameters (dict[str, JsonValue]): Every parameter with its default, without the
            fields that hold content ids. A step kept before its kind gained a field has the
            parameters of its record, so its SpecKey stays.
        inputs (tuple[Binding, ...]): The content-id fields, by graph position.
        name (StepName | None): The step's name as the step list holds it; None from a
            lineage. Outside the SpecKey (`Recipe.spec`).
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    kind: str = Field(min_length=1)
    parameters: dict[str, JsonValue]
    inputs: tuple[Binding, ...]
    name: StepName | None = None


class RecipeRoot(BaseModel):
    """A stored raw signal the recipe starts from.

    Attributes:
        content_id (ContentHash): Where the store keeps it; the store checks it on read.
        result_digest (Digest): Its answer identity; the SpecKey uses this, not the id.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    content_id: ContentHash
    result_digest: Digest


class Recipe(BaseModel):
    """How to rebuild a document from stored raw signals.

    Attributes:
        version (Literal[1]): Recipe layout version.
        roots (tuple[RecipeRoot, ...]): The raw signals, in first-use order.
        steps (tuple[RecipeStep, ...]): Steps in run order; the last one makes the result.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    version: Literal[1] = 1
    roots: tuple[RecipeRoot, ...] = Field(min_length=1)
    steps: tuple[RecipeStep, ...] = Field(min_length=1)

    def spec(self) -> dict[str, JsonValue]:
        """The fully elaborated spec: roots by answer, steps with every parameter.

        Returns:
            dict[str, JsonValue]: What `spec_key` hashes; it names no content id and no step
                name, so a rename keeps the SpecKey.
        """
        return {
            "version": self.version,
            "roots": [root.result_digest for root in self.roots],
            "steps": [step.model_dump(mode="json", exclude={"name"}) for step in self.steps],
        }

    def spec_key(self) -> Digest:
        """The SpecKey of this recipe.

        Returns:
            Digest: Same recipe, same key, whatever the package version.
        """
        return spec_key(self.spec())


class BrokenLineage(BaseModel):
    """Why a document cannot be rebuilt from stored raw signals.

    Attributes:
        content_id (ContentHash): The document where the walk stopped.
        reason (str): What is missing or does not match, in words; no hash.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    content_id: ContentHash
    reason: str = Field(min_length=1)


def _is_content_hash(annotation: object) -> bool:
    return annotation is ContentHash or annotation is SourceRef


def input_fields(step_cls: type[Step]) -> dict[str, bool]:
    """Name the parameters of a step that hold content ids of its inputs.

    Args:
        step_cls (type[Step]): The step class.

    Returns:
        dict[str, bool]: Field name to True for a tuple of ids, False for a single id.
    """
    found: dict[str, bool] = {}
    for name, info in step_cls.model_fields.items():
        annotation = info.annotation
        if _is_content_hash(annotation):
            found[name] = False
        elif typing.get_origin(annotation) is tuple and typing.get_args(annotation) == (
            ContentHash,
            Ellipsis,
        ):
            found[name] = True
    return found


def _as_ids(value: str | tuple[str, ...]) -> tuple[str, ...]:
    return (value,) if isinstance(value, str) else value


def input_ids(step: Step) -> tuple[str, ...]:
    """List the content ids a step reads, in field order.

    Args:
        step (Step): The step.

    Returns:
        tuple[str, ...]: The ids; a tuple field contributes all of its ids in order.
    """
    ids: list[str] = []
    for name in input_fields(type(step)):
        ids.extend(_as_ids(getattr(step, name)))
    return tuple(ids)


def step_class(kind: str) -> type[Step]:
    """Find a registered step class by kind.

    Args:
        kind (str): The step kind.

    Returns:
        type[Step]: The class.

    Raises:
        LineageError: If no step of that kind is registered.
    """
    for step_cls in registered_steps():
        if step_cls.kind == kind:
            return step_cls
    problem = f"no step of kind {kind!r} is installed"
    raise LineageError(problem, "install the package that provides it")


def under_current_names(parameters: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Give recorded parameters of a step the present names of the step.

    Only the solver options were ever renamed. Both records of a step, the kept one and its line
    in the operation log, are read through here.

    Args:
        parameters (dict[str, JsonValue]): The parameters as recorded; not changed.

    Returns:
        dict[str, JsonValue]: The same values under the present names; the argument itself where
            no old name is found.
    """
    renamed = renamed_solver_options(parameters.get("settings"))
    return parameters if renamed is None else {**parameters, "settings": renamed}


def held_documents(output: BaseModel) -> tuple[Document, ...]:
    """List the documents a step's output holds: itself, or its document fields.

    Args:
        output (BaseModel): What `Step.run` returned.

    Returns:
        tuple[Document, ...]: The output if it is a document, else each field value that is
            one, in field order; empty for an output that holds none (a view's result).
    """
    if isinstance(output, Document):
        return (output,)
    return tuple(
        value
        for name in type(output).model_fields
        if isinstance(value := getattr(output, name), Document)
    )


def document_of(output: BaseModel) -> Document:
    """Take the document a step made out of the step's output.

    Args:
        output (BaseModel): What `Step.run` returned.

    Returns:
        Document: The output itself if it is a document, else its one document field.

    Raises:
        LineageError: If the output holds no document or more than one.
    """
    found = held_documents(output)
    if len(found) != 1:
        problem = f"the output of type {type(output).__name__} holds {len(found)} documents"
        raise LineageError(problem, "run a step that makes exactly one document")
    return found[0]


class PlanStore(BaseModel):
    """The steps an object store keeps, by operation digest.

    A step is one object of the store, a `StoredStep`. This class turns a `Step` into
    one and back; the store writes it, checks it and lists it.

    Attributes:
        root (Path): Root of the object store.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    root: Path

    @property
    def store(self) -> ObjectStore:
        """The object store that holds the steps.

        Returns:
            ObjectStore: The store at `root`.
        """
        return ObjectStore(root=self.root)

    def put(self, step: Step) -> str:
        """Keep a step; one that is kept already is only renewed, so no cleanup takes it.

        Args:
            step (Step): The step.

        Returns:
            str: Its operation digest.
        """
        kept = StoredStep(
            epoch=known_epochs()[-1], kind=step.kind, parameters=step.recorded_parameters()
        )
        self.store.renew(kept.digest())
        return self.store.put(kept, STATE_REGISTRY)

    def digests(self) -> tuple[str, ...]:
        """List the operation digest of every kept step, sorted; no step is read.

        Returns:
            tuple[str, ...]: The digests.
        """
        store = self.store
        return tuple(i for i in store.ids() if store.stored_type(i) == StoredStep.DOC_TYPE)

    def get(self, digest: str) -> Step | None:
        """Read a kept step.

        A step kept with the old names of the solver options is checked as it was written and read
        under the present names, so its own `plan_hash` is another one.

        The digest is checked over the parameters as recorded, and the step read from them is tied
        to them (`Step.as_recorded`). An optional field the step gained since holds its default and
        stays out of the step's plan hash, so the step keeps its digest and makes the same
        documents. A step is refused if a recorded value reads as another one, or if a gained
        field says that its absence means something else than its present default.

        Args:
            digest (str): The operation digest.

        Returns:
            Step | None: The step, or None if none is kept under that digest.

        Raises:
            LineageError: If the kept object is damaged or cannot be read, its parameters are
                not valid for the present step or mean another step there, or it was kept under
                another numerics epoch: this version would calculate something else.
        """
        kept = self.kept(digest)
        if kept is None:
            return None
        name = self.store.object_path(digest).name
        parameters = under_current_names(kept.parameters)
        try:
            step = step_class(kept.kind).model_validate(parameters)
        except ValueError as error:
            problem = f"the kept step {name} is not a valid step"
            raise LineageError(problem, "run the step again with this version") from error
        now = known_epochs()[-1]
        if kept.epoch != now:
            when = "an earlier" if kept.epoch < now else "a later"
            problem = (
                f"the kept step {name} was made with {when} calculation "
                f"(numerics epoch {kept.epoch}, now {now})"
            )
            raise LineageError(
                problem,
                "run the step again to repeat it with this version; what is stored stays readable",
            )
        recorded = step.as_recorded(parameters)
        if recorded is None:
            problem = f"the kept step {name} reads as another step in this version"
            raise LineageError(problem, "run the step again with this version")
        return recorded

    def kept(self, digest: str) -> StoredStep | None:
        """Read the object of a step, checked against the digest but not against this version.

        It also reads a step of another numerics epoch, which `get` refuses to run.

        Args:
            digest (str): The operation digest.

        Returns:
            StoredStep | None: The object; None if there is none, or the id is one of a document
                that is no step.

        Raises:
            LineageError: If the object cannot be read or does not hash to the digest.
        """
        store = self.store
        if not store.contains(digest):
            return None
        name = store.object_path(digest).name
        try:
            if store.stored_type(digest) not in {None, StoredStep.DOC_TYPE}:
                store.envelope(digest)  # a damaged step can end like an object of another type
                return None
            return store.get(StoredStep, digest, STATE_REGISTRY).document
        except (StoreError, SchemaError) as error:
            cause = error.__cause__
            if isinstance(cause, OSError):
                problem = f"the kept step {name} cannot be read ({describe(cause)})"
                raise LineageError(problem, _next_step_of(cause, _RESTORE_PROJECT)) from error
            problem = f"the kept step {name} does not match its digest"
            raise LineageError(problem, "delete the file; the step must be run again") from error


def _next_step_of(error: OSError, damaged: str) -> str:
    """Say what to do about a step that could not be read; it may still be a good one.

    Args:
        error (OSError): Why the read failed.
        damaged (str): What to do if the file itself is at fault.

    Returns:
        str: ``damaged`` for a file over the cap, else to look at the access.
    """
    return damaged if error.errno == errno.EFBIG else _ACCESS


class _PlanFile(BaseModel):
    """A step file of a project of an older layout, format 1.

    Attributes:
        format (Literal[1]): The format of the file.
        kind (str): The step kind, not empty.
        parameters (dict[str, JsonValue]): The parameters as written.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    format: Literal[1]
    kind: str = Field(min_length=1)
    parameters: dict[str, JsonValue]


def _step_named(name: str, read: _PlanFile) -> StoredStep | None:
    """Find the numerics epoch under which a step hashes to the name of its file.

    The canonical JSON of the parameters is written once, whatever the number of epochs, so a
    large file costs one writing and one hash per epoch.

    Args:
        name (str): The 64 hex digits the file is named after.
        read (_PlanFile): What the file holds.

    Returns:
        StoredStep | None: The step, or None if it has another digest under every known epoch.

    Raises:
        UnicodeEncodeError: If the kind is no valid Unicode.
        SchemaError: If a parameter cannot be written as canonical JSON, such as a string with a
            lone surrogate.
    """  # noqa: DOC502  # raised by canonical_json and recorded_plan_hash
    text = canonical_json(read.parameters).decode()
    for epoch in reversed(known_epochs()):
        if recorded_plan_hash(read.kind, text, epoch) == f"sha256:{name}":
            return StoredStep(epoch=epoch, kind=read.kind, parameters=read.parameters)
    return None


def _plan_file(path: Path) -> StoredStep:
    """Read a step file of a project of an older layout as the step the store keeps.

    The file did not say its numerics epoch; it is the one under which the step hashes to the
    file's name.

    Args:
        path (Path): The file.

    Returns:
        StoredStep: The step.

    Raises:
        LineageError: If the file is a link or no regular file, or cannot be read, holds no step of
            format 1, or does not match its name under any epoch.
    """
    next_step = f"restore {path.name} from a backup or move it out of the folder, then init again"
    try:
        if path.is_symlink():
            problem = f"the step file {path.name} is a symbolic link"
            raise LineageError(problem, next_step)
        if not path.is_file():
            problem = f"the step file {path.name} is no regular file"
            raise LineageError(problem, next_step)
        read = _PlanFile.model_validate(parse_json(read_capped(path, MAX_LOG_BYTES)))
        step = _step_named(path.stem, read)
    except OSError as error:
        problem = f"the step file {path.name} cannot be read ({describe(error)})"
        raise LineageError(problem, _next_step_of(error, next_step)) from error
    except ValueError as error:
        problem = f"the step file {path.name} cannot be read as a step"
        raise LineageError(problem, next_step) from error
    if step is None:
        problem = f"the step file {path.name} does not match its digest"
        raise LineageError(problem, next_step)
    return step


def convert_plans(folder: Path, plans: PlanStore) -> tuple[str, ...]:
    """Bring the step files of a project of an older layout into its object store.

    Every file is read and checked before the first one is stored, so a damaged one leaves the
    store as it was. No file of the folder is changed or removed. A step that is stored already
    is left alone, so the call can be repeated.

    Args:
        folder (Path): The ``plans`` folder; it may be missing. A file of another name is no step.
        plans (PlanStore): Where the steps go.

    Returns:
        tuple[str, ...]: The digests of the steps the folder holds, sorted.

    Raises:
        LineageError: If a step file cannot be converted; it names the file.
    """  # noqa: DOC502  # raised by _plan_file
    if not folder.is_dir():
        return ()
    files = sorted(path for path in folder.iterdir() if _PLAN_FILE.fullmatch(path.name))
    steps = [_plan_file(path) for path in files]
    return tuple([plans.store.put(step, STATE_REGISTRY) for step in steps])


class Workspace(BaseModel):
    """What a session ran and made, as a value: a new run gives a new workspace.

    Lineage travels with the documents; the workspace only resolves the links: a content
    id to a document (made in the session, or kept in the store) and an operation digest
    to a step (run in the session, or kept in the store). It holds no state of its
    own: `with_document` and `run` return a new workspace.

    Attributes:
        store (ObjectStore | None): Kept documents; None for a session without one.
        plans (PlanStore | None): The kept steps of the store; None for a session without one.
        refs (RefStore | None): Where a commit keeps the verdict ref of each merge it stores;
            None for a session without one.
        documents (dict[str, Document]): Documents made in the session, by content id.
        steps (dict[str, Step]): Steps run in the session, by operation digest.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    store: ObjectStore | None = None
    plans: PlanStore | None = None
    refs: RefStore | None = None
    documents: dict[str, Document] = Field(default_factory=dict)
    steps: dict[str, Step] = Field(default_factory=dict)

    def with_document(self, doc: Document) -> Self:
        """Hold a document made outside a step, such as a raw signal just read.

        Args:
            doc (Document): The document.

        Returns:
            Self: A workspace that also holds it.
        """
        return self.model_copy(update={"documents": {**self.documents, content_hash(doc): doc}})

    def run(self, step: Step) -> tuple[Self, BaseModel]:
        """Run a step on documents this workspace can resolve.

        Args:
            step (Step): The step.

        Returns:
            tuple[Self, BaseModel]: A workspace that also holds the step and the
                document it made, and the step's output as `Step.run` returns it.
        """
        output = step.run(self.fetch)
        return self.with_step(step, (document_of(output),)), output

    def with_step(self, step: Step, made: tuple[Document, ...]) -> Self:
        """Hold a step run elsewhere and the documents it made.

        The library runner calls it after each step run of a bound session, so a document a
        step made can be the input of the next step in the same session.

        Args:
            step (Step): The step as the client gave it; kept under its `plan_hash`.
            made (tuple[Document, ...]): The documents its output holds; may be empty.

        Returns:
            Self: A workspace that also holds the step and the documents.
        """
        kept = {content_hash(doc): doc for doc in made}
        return self.model_copy(
            update={
                "documents": {**self.documents, **kept},
                "steps": {**self.steps, plan_hash(step): step},
            }
        )

    def fetch(self, content_id: str) -> Document:
        """Resolve a content id: made in the session first, then the store.

        Args:
            content_id (str): The id.

        Returns:
            Document: The document; `stored_id` of a stored one is ``content_id``, also where a
                migration changed its body.

        Raises:
            LineageError: If neither holds it.
        """
        held = self.documents.get(content_id)
        if held is not None:
            return held
        if self.store is not None and self.store.contains(content_id):
            return self.store.fetch(content_id, REGISTRY)
        problem = "a document this result depends on is neither in the session nor stored"
        next_step = (
            "read the input file into this project, or commit the read or step that made the "
            "document"
        )
        raise LineageError(problem, next_step)

    def step(self, digest: str) -> Step | None:
        """Resolve an operation digest to the step that has it.

        Args:
            digest (str): The operation digest.

        Returns:
            Step | None: The step, or None if it was neither run here nor kept.
        """
        held = self.steps.get(digest)
        if held is not None or self.plans is None:
            return held
        return self.plans.get(digest)

    def epoch_of(self, doc: Document) -> int | None:
        """Name the numerics epoch a document was made at.

        The document names its operation by digest only; the epoch is in the step kept under it.
        A step run in this session is a present one.

        Args:
            doc (Document): The document.

        Returns:
            int | None: The epoch; None for a document no step made and for one whose step is
                neither held nor kept.
        """
        if not isinstance(doc, PreparedSignal | ModelledResult | DerivedTable):
            return None
        digest = doc.operation.digest
        if digest in self.steps:
            return known_epochs()[-1]
        kept = None if self.plans is None else self.plans.kept(digest)
        return None if kept is None else kept.epoch


class Lineage(BaseModel):
    """A recipe and the content id of every document it passes through.

    Attributes:
        recipe (Recipe): How to rebuild the result.
        step_outputs (tuple[ContentHash, ...]): Content id of each step's output, in step
            order, as the session holds them; replay must make the same ids.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    recipe: Recipe
    step_outputs: tuple[ContentHash, ...]


def _producing_step(node_id: str, doc: Document, workspace: Workspace) -> Step | BrokenLineage:
    if not isinstance(doc, PreparedSignal | ModelledResult | DerivedTable):
        reason = f"a {type(doc).DOC_TYPE} names no operation"
        return BrokenLineage(content_id=node_id, reason=reason)
    step = workspace.step(doc.operation.digest)
    if step is None:
        reason = f"no step {doc.operation.name} with this operation was run or kept"
        return BrokenLineage(content_id=node_id, reason=reason)
    if input_ids(step) != doc.parents:
        reason = f"the parents differ from the inputs of its step {step.kind}"
        return BrokenLineage(content_id=node_id, reason=reason)
    return step


class _Graph(BaseModel):
    """The recipe being built by one walk; local to `lineage_of`, never shared.

    Frozen like every model; the walk appends to its containers, it never rebinds them.

    Attributes:
        roots (list[RecipeRoot]): Raw signals met so far, in the order met.
        steps (list[RecipeStep]): Steps met so far, parents first.
        outputs (list[str]): Content id each step made, by step position.
        nodes (dict[str, NodeRef]): Graph position of each content id already visited.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    roots: list[RecipeRoot] = Field(default_factory=list)
    steps: list[RecipeStep] = Field(default_factory=list)
    outputs: list[str] = Field(default_factory=list)
    nodes: dict[str, NodeRef] = Field(default_factory=dict)


def _bindings(
    step: Step, workspace: Workspace, graph: _Graph
) -> tuple[Binding, ...] | BrokenLineage:
    bindings: list[Binding] = []
    for name, many in input_fields(type(step)).items():
        refs: list[NodeRef] = []
        for parent in _as_ids(getattr(step, name)):
            try:
                parent_doc = workspace.fetch(parent)
            except LineageError as error:
                return BrokenLineage(content_id=parent, reason=error.problem)
            found = _visit(parent, parent_doc, workspace, graph)
            if isinstance(found, BrokenLineage):
                return found
            refs.append(found)
        bindings.append(Binding(field=name, nodes=tuple(refs), many=many))
    return tuple(bindings)


def _visit(
    node_id: str, doc: Document, workspace: Workspace, graph: _Graph
) -> NodeRef | BrokenLineage:
    known = graph.nodes.get(node_id)
    if known is not None:
        return known
    if isinstance(doc, RawSignal):
        graph.roots.append(RecipeRoot(content_id=node_id, result_digest=result_digest(doc)))
        node: NodeRef = RootRef(root=len(graph.roots) - 1)
    else:
        step = _producing_step(node_id, doc, workspace)
        if isinstance(step, BrokenLineage):
            return step
        bindings = _bindings(step, workspace, graph)
        if isinstance(bindings, BrokenLineage):
            return bindings
        inputs = input_fields(type(step))
        parameters = {k: v for k, v in step.recorded_parameters().items() if k not in inputs}
        graph.steps.append(RecipeStep(kind=step.kind, parameters=parameters, inputs=bindings))
        graph.outputs.append(node_id)
        node = StepRef(step=len(graph.steps) - 1)
    graph.nodes[node_id] = node
    return node


def lineage_of(doc: Document, workspace: Workspace) -> Lineage | BrokenLineage:
    """Walk a document's lineage back to stored raw signals, each node once, parents first.

    Args:
        doc (Document): The result; a raw signal has no steps and is refused here.
        workspace (Workspace): Resolves content ids and operation digests.

    Returns:
        Lineage | BrokenLineage: The recipe, or where and why the walk stopped.
    """
    content_id = content_hash(doc)
    if isinstance(doc, RawSignal):
        return BrokenLineage(content_id=content_id, reason="a raw signal has no steps to replay")
    graph = _Graph()
    found = _visit(content_id, doc, workspace, graph)
    if isinstance(found, BrokenLineage):
        return found
    recipe = Recipe(roots=tuple(graph.roots), steps=tuple(graph.steps))
    return Lineage(recipe=recipe, step_outputs=tuple(graph.outputs))


def documents_on_path(lineage: Lineage, workspace: Workspace) -> tuple[Document, ...]:
    """The step outputs of a lineage, in step order, as the workspace holds them.

    Args:
        lineage (Lineage): A lineage from `lineage_of`.
        workspace (Workspace): The same workspace.

    Returns:
        tuple[Document, ...]: One document per step.
    """
    return tuple(workspace.fetch(cid) for cid in lineage.step_outputs)
