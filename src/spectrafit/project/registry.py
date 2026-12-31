"""The registries of what a project folder holds.

`REGISTRY` has the documents a user works with. `STATE_REGISTRY` has the two types of the project
folder itself: they are stored and versioned like documents, but no door lists them
and no reader of a document takes them for one. `STORED_TYPES` has both, for the schema check.
"""

from typing import Final

from spectrafit.project.annotations import Annotation, Retraction
from spectrafit.project.maps import SignalMap
from spectrafit.project.paths import ProjectManifest, StoredStep
from spectrafit.project.step_list import ReplayStepList
from spectrafit.project.tiers import (
    MODELLED_RESULT_CHAIN,
    DerivedTable,
    ModelledResult,
    PreparedSignal,
    RawSignal,
)
from spectrafit.schema import Registry


def _build() -> Registry:
    """Register the tier documents, the log documents, the replay step list and the map.

    Returns:
        Registry: A registry holding raw_signal, prepared_signal, modelled_result,
            derived_table, annotation, retraction, replay_step_list and signal_map.
    """
    registry = Registry()
    for model in (
        RawSignal,
        PreparedSignal,
        DerivedTable,
        Annotation,
        Retraction,
        ReplayStepList,
        SignalMap,
    ):
        registry.register(model)
    registry.register(ModelledResult, chain=MODELLED_RESULT_CHAIN)
    return registry


REGISTRY: Final[Registry] = _build()
"""Every project document type this code can read and write."""


def _build_state() -> Registry:
    """Register the kept step and the project manifest.

    Returns:
        Registry: A registry holding step and project_manifest.
    """
    registry = Registry()
    registry.register(StoredStep)
    registry.register(ProjectManifest)
    return registry


STATE_REGISTRY: Final[Registry] = _build_state()
"""The types of the project folder itself: the kept step and the manifest."""


def _build_stored() -> Registry:
    """Join the two registries, migrations included.

    Returns:
        Registry: Every type of `REGISTRY` and `STATE_REGISTRY`.
    """
    registry = Registry()
    for part in (REGISTRY, STATE_REGISTRY):
        for model in part.types():
            registry.register(model, chain=part.migration_chain(model.DOC_TYPE))
    return registry


STORED_TYPES: Final[Registry] = _build_stored()
"""Every type a project stores; each has a committed JSON Schema."""
