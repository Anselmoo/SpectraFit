"""Replay a recipe from stored raw signals, here or in a fresh process.

`replay_recipe` rebuilds every step of a recipe from the hash-verified raw signals in the
store and reports the content id of each step output and the ResultDigest of the last one.
`replay_fresh` runs the same in a new Python process (``python -I -m
spectrafit.project._replay``), so nothing the session holds in memory can leak into the
answer: a result counts as reproducible only if the fresh process makes the same bytes.

A document keeps the id it was stored under when a later version reads it through a migration.
A replay therefore names a stored raw signal, and a step output that is the document
a stored one now reads as, by the stored id: the next step reads the same input as before and
its output has the same parents and operation digest.
"""

import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from spectrafit.errors import SpectraFitError
from spectrafit.project.hashing import ContentHash, content_hash, known_under, stored_id
from spectrafit.project.identities import Digest, result_digest
from spectrafit.project.recipe import (
    LineageError,
    NodeRef,
    Recipe,
    RecipeStep,
    RootRef,
    document_of,
    step_class,
)
from spectrafit.project.registry import REGISTRY
from spectrafit.project.store import ObjectStore
from spectrafit.schema import Document
from spectrafit.schema.io import MAX_OBJECT_BYTES

REPLAY_TIMEOUT_SECONDS: Final[float] = 600.0
"""Longest a fresh-process replay may run before it counts as failed."""

_SPECTRAFIT_ERROR_EXIT: Final[int] = 2


class ReplayRequest(BaseModel):
    """What the fresh process reads on standard input.

    Attributes:
        store_root (Path): Root of the object store holding the raw signals.
        recipe (Recipe): The recipe to replay.
        step_outputs (tuple[ContentHash, ...]): As ``recorded`` of `replay_recipe`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    store_root: Path
    recipe: Recipe
    step_outputs: tuple[ContentHash, ...] = ()


class ReplayReport(BaseModel):
    """What a replay made.

    Attributes:
        step_outputs (tuple[ContentHash, ...]): Content id of each step output, in order; the
            recorded id where the project stores that document under an older version's id.
        result_digest (Digest): ResultDigest of the last step's output.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    step_outputs: tuple[ContentHash, ...] = Field(min_length=1)
    result_digest: Digest


class ReplayFailure(BaseModel):
    """Why a replay made no result.

    Attributes:
        reason (str): What failed, in words.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    reason: str = Field(min_length=1)


def replay_recipe(recipe: Recipe, store: ObjectStore, recorded: Sequence[str] = ()) -> ReplayReport:
    """Rebuild a recipe's result from the raw signals in the store.

    A root's answer in the recipe is that of the stored body, or that of the document this
    code reads from it: a recipe written before a migration was registered names the first, one
    walked since then the second.

    Args:
        recipe (Recipe): The recipe.
        store (ObjectStore): Holds every root; each read is hash-checked by the store.
        recorded (Sequence[str]): The id each step output is recorded under, in step order, or
            empty. An output keeps its recorded id if the store reads that id as the same
            document; any other record is not used, so the report shows the difference.

    Returns:
        ReplayReport: The step outputs and the ResultDigest.

    Raises:
        LineageError: If a root's answer differs from the recipe's, a step reads an
            input the recipe does not provide, a step reads a root or step position that does
            not exist before it, or a step makes the bytes of its recorded id and the store
            now reads that id as another document.
    """
    roots: list[tuple[str, Document]] = []
    for root in recipe.roots:
        doc = store.fetch(root.content_id, REGISTRY)
        answers = (result_digest(doc), store.stored_answer(root.content_id))
        if root.result_digest not in answers:
            problem = "a stored raw signal does not give the answer the recipe names"
            raise LineageError(problem, "check the store; the raw signal was replaced")
        roots.append((root.content_id, doc))

    def recorded_id(position: int, made_id: str) -> str:
        known = recorded[position] if position < len(recorded) else made_id
        if position >= len(recorded) or not store.contains(known):
            return made_id
        if _reads_as(store, known, made_id):
            return known
        if known == made_id:
            step = f"step {position + 1} ({recipe.steps[position].kind})"
            problem = f"{step} makes a document whose stored object now reads as another one"
            raise LineageError(problem, "run the steps after it again on the stored document")
        return made_id

    made = run_recipe_steps(recipe.steps, roots, recorded_id)
    return ReplayReport(
        step_outputs=tuple(content_id for content_id, _ in made),
        result_digest=result_digest(made[-1][1]),
    )


def _reads_as(store: ObjectStore, stored: str, made_id: str) -> bool:
    """Tell whether an object reads, at this code's schema, as a document just made.

    Args:
        store (ObjectStore): The store.
        stored (str): The id the object is recorded under; the store holds it.
        made_id (str): The content hash of the document just made.

    Returns:
        bool: True if the document read from it hashes to ``made_id`` and is whole: not one of
            a newer version with fields this code does not know.
    """
    read = store.fetch(stored, REGISTRY)
    return content_hash(read) == made_id and stored_id(read) == stored


def run_recipe_steps(
    steps: Sequence[RecipeStep],
    roots: Sequence[tuple[str, Document]],
    recorded_id: Callable[[int, str], str] | None = None,
) -> tuple[tuple[str, Document], ...]:
    """Run the steps of a recipe on given root documents, in order.

    The one step loop of a replay: `replay_recipe` feeds it roots read from the store and the
    replay of a step list (`spectrafit.project.replay_artefact`) feeds it roots read from raw
    files. A root is known by the id the caller gives it, which is what the steps' input
    fields name. A parameter the recipe does not name is one the step gained since: it holds its
    default and stays out of the operation digest (`Step.as_recorded`).

    Args:
        steps (Sequence[RecipeStep]): The steps, parents first.
        roots (Sequence[tuple[str, Document]]): Content id and document of each root, by
            root position.
        recorded_id (Callable[[int, str], str] | None): Gives the id to know a step's output
            by, from the step's position and the output's content hash; None keeps the hash.

    Returns:
        tuple[tuple[str, Document], ...]: Content id and document of what each step made, in
            step order.

    Raises:
        LineageError: If a step reads an input the roots and earlier steps do not provide, or
            a root or step position that does not exist before it.
    """  # noqa: DOC502  # raised in the nested fetch and position functions
    made: dict[str, Document] = dict(roots)
    root_ids = [content_id for content_id, _ in roots]

    def fetch(content_id: str) -> Document:
        found = made.get(content_id)
        if found is None:
            problem = "a step read a document its recipe does not provide"
            raise LineageError(problem, "rebuild the recipe from the result's lineage")
        return found

    outputs: list[str] = []
    documents: list[tuple[str, Document]] = []

    def position(node: NodeRef) -> str:
        known, index = (root_ids, node.root) if isinstance(node, RootRef) else (outputs, node.step)
        if index >= len(known):
            problem = "a step reads a graph position the recipe has not made yet"
            raise LineageError(problem, "rebuild the recipe from the result's lineage")
        return known[index]

    for recipe_step in steps:
        parameters = dict(recipe_step.parameters)
        for binding in recipe_step.inputs:
            ids = tuple(position(node) for node in binding.nodes)
            parameters[binding.field] = list(ids) if binding.many else ids[0]
        read = step_class(recipe_step.kind).model_validate(parameters)
        step = read.as_recorded(parameters) or read
        document = document_of(step.run(fetch))
        content_id = content_hash(document)
        if recorded_id is not None:
            content_id = recorded_id(len(outputs), content_id)
            document = known_under(document, content_id)
        made[content_id] = document
        outputs.append(content_id)
        documents.append((content_id, document))
    return tuple(documents)


def replay_fresh(
    recipe: Recipe,
    store: ObjectStore,
    timeout: float = REPLAY_TIMEOUT_SECONDS,
    recorded: tuple[ContentHash, ...] = (),
) -> ReplayReport | ReplayFailure:
    """Replay a recipe in a new Python process.

    Args:
        recipe (Recipe): The recipe.
        store (ObjectStore): The store the new process reads the raw signals from.
        timeout (float): Seconds before the replay counts as failed.
        recorded (tuple[ContentHash, ...]): As in `replay_recipe`; the new process checks each
            against the store.

    Returns:
        ReplayReport | ReplayFailure: What the new process made, or why it made nothing.
    """
    request = ReplayRequest(store_root=store.root, recipe=recipe, step_outputs=recorded)
    try:
        finished = subprocess.run(  # our own interpreter and module, no shell
            [sys.executable, "-I", "-m", "spectrafit.project._replay"],
            input=request.model_dump_json().encode(),
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return ReplayFailure(reason=f"the replay took longer than {timeout:g} s")
    if finished.returncode != 0:
        lines = finished.stderr.decode("utf-8", "replace").strip().splitlines()
        said = lines[-1] if finished.returncode == _SPECTRAFIT_ERROR_EXIT and lines else ""
        return ReplayFailure(
            reason=f"the replay process failed with exit code {finished.returncode}"
            + (f": {said}" if said else "")
        )
    try:
        return ReplayReport.model_validate_json(finished.stdout)
    except ValidationError:
        # Anything printed to standard output (a library in the child, say) is not a report:
        # a typed failure, so the commit still writes its ledger entry.
        return ReplayFailure(reason="the replay process wrote no valid report")


def main(stdin: bytes) -> tuple[int, str, str]:
    """Run one replay request; the body of ``python -m spectrafit.project._replay``.

    Args:
        stdin (bytes): A `ReplayRequest` as JSON, at most `MAX_OBJECT_BYTES`.

    Returns:
        tuple[int, str, str]: Exit code, standard output and standard error text.
    """
    if len(stdin) > MAX_OBJECT_BYTES:
        return _SPECTRAFIT_ERROR_EXIT, "", f"the request is larger than {MAX_OBJECT_BYTES} bytes"
    request = ReplayRequest.model_validate_json(stdin)
    try:
        store = ObjectStore(root=Path(request.store_root))
        report = replay_recipe(request.recipe, store, request.step_outputs)
    except SpectraFitError as error:
        return _SPECTRAFIT_ERROR_EXIT, "", str(error)
    return 0, report.model_dump_json(), ""
