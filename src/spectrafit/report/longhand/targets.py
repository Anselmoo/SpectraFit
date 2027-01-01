"""Which stored documents a Longhand file can export, and which steps it can write.

A ledger target is a stored document of one of the `TARGET_KINDS`: a raw signal, a prepared
signal or a fit result (`modelled_result`). Every other document type of the project registry
is a typed exclusion with its reason (`EXCLUDED_TYPES`); the completeness test of
``tests/test_longhand_emitter.py`` fails for a registered type that is neither.

A preparation step is written by the `api` flavour as its step class, imported from its own
module and run with `run_step`; the `standalone` flavour writes no step and refuses every
recipe that has one: `step_rule` names the rule or the refusal of every registered
step kind.
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, Literal, assert_never

from pydantic import BaseModel, ConfigDict, Field

from spectrafit.report.longhand.ir import Flavour
from spectrafit.steps import Step

type TargetKind = Literal["raw_signal", "prepared_signal", "modelled_result"]
"""The document types a Longhand file exports."""

TARGET_KINDS: Final[tuple[TargetKind, ...]] = ("raw_signal", "prepared_signal", "modelled_result")
"""Every target kind, in tier order."""

EXCLUDED_TYPES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "derived_table": "no step produces a derived table, so it has no lineage to write",
        "annotation": "a log document, not a result",
        "retraction": "a log document, not a result",
        "signal_map": "no step produces a map, so it has no lineage to write; export a cut of it",
        "replay_step_list": "a replay artefact of a result, not a result",
    }
)
"""Registered document types that are no Longhand target, each with the reason."""


def target_kind(doc_type: str) -> TargetKind | None:
    """Tell the target kind of a document type.

    Args:
        doc_type (str): A registered document type.

    Returns:
        TargetKind | None: The kind, or None for a type that is no target.
    """
    for kind in TARGET_KINDS:
        if kind == doc_type:
            return kind
    return None


class StepRule(BaseModel):
    """How the `api` flavour writes a step: its class from its own module.

    Attributes:
        rule (Literal['step_class']): Discriminator.
        module (str): The module that defines the class.
        class_name (str): The class name.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule: Literal["step_class"] = "step_class"
    module: str = Field(min_length=1)
    class_name: str = Field(min_length=1)


class StepRefusal(BaseModel):
    """Why a flavour writes no step of a kind.

    Attributes:
        rule (Literal['refused']): Discriminator.
        reason (str): One English sentence.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule: Literal["refused"] = "refused"
    reason: str = Field(min_length=1)


STANDALONE_STEP_REFUSAL: Final[str] = (
    "the standalone flavour has no NumPy rendition of preparation steps; export the api "
    "flavour, or fit the raw signal"
)
"""The reason a standalone export refuses a recipe with a preparation step."""


def step_rule(step_class: type[Step], flavour: Flavour) -> StepRule | StepRefusal:
    """Give the rule by which a flavour writes a step, or why it does not.

    Args:
        step_class (type[Step]): A registered step class.
        flavour (Flavour): ``api`` or ``standalone``.

    Returns:
        StepRule | StepRefusal: The class to import, or the refusal.
    """
    match flavour:
        case "api":
            if "<" in step_class.__qualname__ or "." in step_class.__qualname__:
                return StepRefusal(reason="the step class is not defined at module level")
            return StepRule(module=step_class.__module__, class_name=step_class.__qualname__)
        case "standalone":
            return StepRefusal(reason=STANDALONE_STEP_REFUSAL)
        case _:
            assert_never(flavour)
