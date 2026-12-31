"""Prep recipes of a technique module: PrepSteps with inputs by position (slot 3).

A `PrepRecipe` is written before any data exists, so it can name no content id. Its steps are
the `StepEntry`s of the replay step list: a kind, its parameters, and its inputs by graph
position, ``raw`` for a signal the user read and ``step`` for the output of an earlier step of
the recipe. `bind_step` turns one entry into the typed PrepStep of the prepare unit once the
content ids are known; a door then runs that step like any other, so a recipe adds no way to
prepare data that the prepare unit does not have.
"""

from collections.abc import Mapping
from typing import Final, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, model_validator

from spectrafit.errors import SpectraFitError, describe
from spectrafit.prep.union import PREP_STEP, PrepStepSpec
from spectrafit.project.hashing import ContentHash
from spectrafit.project.recipe import input_fields
from spectrafit.project.step_list import StepBinding, StepEntry, StepNode

UNBOUND: Final[ContentHash] = "sha256:" + "0" * 64
"""Stands in the ``source`` of a PrepStep passed to `chain`, which replaces it by a position."""


class RecipeInputError(SpectraFitError, ValueError):
    """A step of a recipe was bound without the content id of an input it reads."""


def _with_inputs(entry: StepEntry, ids: Mapping[StepNode, ContentHash]) -> PrepStepSpec:
    """Validate an entry as a PrepStep whose inputs are the given content ids.

    Args:
        entry (StepEntry): The entry.
        ids (Mapping[StepNode, ContentHash]): The content id of every position it names.

    Returns:
        PrepStepSpec: The typed step.

    Raises:
        ValidationError: If the parameters do not fit the PrepStep.
    """  # noqa: DOC502  # raised by the adapter
    values: dict[str, JsonValue] = {**entry.parameters, "step": entry.kind}
    for binding in entry.inputs:
        bound: list[JsonValue] = [ids[node] for node in binding.nodes]
        values[binding.field] = bound if binding.many else bound[0]
    return PREP_STEP.validate_python(values)


def _stand_ins(entry: StepEntry) -> dict[StepNode, ContentHash]:
    """Give each input position of an entry its own stand-in content id.

    Args:
        entry (StepEntry): The entry.

    Returns:
        dict[StepNode, ContentHash]: Distinct well-formed ids.
    """
    nodes = dict.fromkeys(node for binding in entry.inputs for node in binding.nodes)
    return {node: f"sha256:{number:064x}" for number, node in enumerate(nodes, start=1)}


def _entry_problem(number: int, entry: StepEntry) -> str | None:
    """Find why one entry of a recipe is no PrepStep that reads raw signals or earlier steps.

    Args:
        number (int): Its position in the recipe, from 0.
        entry (StepEntry): The entry.

    Returns:
        str | None: The problem, or None.
    """
    ids = _stand_ins(entry)
    for binding in entry.inputs:
        if not binding.many and len(binding.nodes) != 1:
            count = f"{len(binding.nodes)} signals to {binding.field}"
            return f"step {number} ({entry.kind}) binds {count}, which reads one"
    if any(node.origin == "step" and node.index >= number for node in ids):
        return f"step {number} ({entry.kind}) reads a step that does not come before it"
    try:
        step = _with_inputs(entry, ids)
    except ValidationError as error:
        return f"step {number} ({entry.kind}) is no PrepStep: {describe(error)}"
    fields = input_fields(type(step))
    if [(binding.field, binding.many) for binding in entry.inputs] != list(fields.items()):
        return f"step {number} ({entry.kind}) must bind {', '.join(fields)} by position"
    if entry.parameters != step.model_dump(mode="json", exclude=set(fields)):
        return f"step {number} ({entry.kind}) must write out every parameter with its default"
    return None


class PrepRecipe(BaseModel):
    """A named chain or graph of PrepSteps, without data.

    Attributes:
        name (str): Lower-case ASCII letters, digits and ``_``, starting with a letter.
        summary (str): One sentence for a listing.
        steps (tuple[StepEntry, ...]): The steps in order; the output of the last one is the
            prepared signal.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    summary: str = Field(min_length=1, max_length=500)
    steps: tuple[StepEntry, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _every_step_is_a_prep_step(self) -> Self:
        """Require PrepSteps in canonical form whose inputs are raw signals or earlier steps.

        Returns:
            Self: The unchanged recipe.

        Raises:
            ValueError: If an entry is no such step.
        """
        for number, entry in enumerate(self.steps):
            problem = _entry_problem(number, entry)
            if problem is not None:
                message = f"recipe {self.name}: {problem}"
                raise ValueError(message)
        return self

    @property
    def raw_inputs(self) -> int:
        """The number of raw signals the recipe reads: one more than the highest position.

        Returns:
            int: 0 when no step reads a raw signal.
        """
        read = [
            node.index
            for entry in self.steps
            for binding in entry.inputs
            for node in binding.nodes
            if node.origin == "raw"
        ]
        return max(read, default=-1) + 1


def chain(*steps: PrepStepSpec) -> tuple[StepEntry, ...]:
    """Write typed PrepSteps of one input each as the entries of a linear recipe.

    The first step reads raw signal 0, every further one the output of the step before it.
    Whatever ``source`` a step holds is replaced by that position; write `UNBOUND` there.

    Args:
        *steps (PrepStepSpec): The steps in order.

    Returns:
        tuple[StepEntry, ...]: One entry per step.

    Raises:
        RecipeInputError: If a step reads more than one signal.
    """
    entries: list[StepEntry] = []
    for number, step in enumerate(steps):
        fields = input_fields(type(step))
        if list(fields.values()) != [False]:
            problem = f"{step.kind} reads more than one signal, a chain step reads one"
            raise RecipeInputError(problem, "write its StepEntry with one StepNode per input")
        node = (
            StepNode(origin="raw", index=0)
            if number == 0
            else StepNode(origin="step", index=number - 1)
        )
        (field,) = fields
        entries.append(
            StepEntry(
                kind=step.kind,
                parameters=step.model_dump(mode="json", exclude={field}),
                inputs=(StepBinding(field=field, many=False, nodes=(node,)),),
            )
        )
    return tuple(entries)


def bind_step(
    entry: StepEntry, raw: tuple[ContentHash, ...], made: tuple[ContentHash, ...]
) -> PrepStepSpec:
    """Give the typed PrepStep of a recipe entry, reading the signals at its positions.

    Args:
        entry (StepEntry): One entry of `PrepRecipe.steps`.
        raw (tuple[ContentHash, ...]): Content ids of the raw signals, in recipe order.
        made (tuple[ContentHash, ...]): Content ids of the outputs of the earlier steps.

    Returns:
        PrepStepSpec: The step, ready for ``run`` or for the door function of its kind.

    Raises:
        RecipeInputError: If a position the entry reads has no content id yet.
    """
    ids: dict[StepNode, ContentHash] = {}
    for node in _stand_ins(entry):
        known = raw if node.origin == "raw" else made
        if node.index >= len(known):
            problem = f"{entry.kind} reads {node.origin} signal {node.index}, {len(known)} given"
            raise RecipeInputError(problem, "pass the content id of every signal it reads")
        ids[node] = known[node.index]
    return _with_inputs(entry, ids)
