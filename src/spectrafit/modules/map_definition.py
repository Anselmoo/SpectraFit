"""Record how a map, a cut or a reduction was made: its operation, and the parameters as text.

An operation digest tells two operations apart, but not what either did. So the parameters stand
in the metadata of the document as canonical JSON with every default:

- ``map_definition``: how the map was made that the document is or comes from;
- ``cut_definition``: which cut through a map gave the spectrum;
- ``reduction_definition``: which sum or mean over a map gave the spectrum.

A map read from a table has ``read_definition`` in the same way, without an operation: the
options of the reader (`spectrafit.reading.detector_map`).

The text is the one the digest is taken from. The digest also covers the name of the operation and
the numerics epoch of the release, and neither is in the text: the name stands in ``operation``, and
``recorded_plan_hash(operation.name, text, epoch)`` gives ``operation.digest``.

Later steps carry the items on, and each stays true, since it names what it describes. Only an
operation that writes an item replaces the one it finds under that key.
"""

from pydantic import BaseModel

from spectrafit.modules.image_common import FROZEN
from spectrafit.project.hashing import recorded_plan_hash
from spectrafit.project.metadata import MAP_DEFINITION, Metadata, MetaItem
from spectrafit.project.tiers import OperationRef
from spectrafit.schema import canonical_json


class DerivedBy(BaseModel):
    """What a derived document says about its making.

    Attributes:
        operation (OperationRef): Name and digest of the operation.
        metadata (Metadata): Items and notes of the source, with the definition.
    """

    model_config = FROZEN

    operation: OperationRef
    metadata: Metadata


def derived_by(
    kind: str, parameters: BaseModel, metadata: Metadata, key: str = MAP_DEFINITION
) -> DerivedBy:
    """Name an operation and write its parameters into the metadata of its result.

    A new kind needs its row in ``tools.step_parameters.DEFINITIONS``, which keeps the parameters
    readable once maps are stored.

    Args:
        kind (str): Name of the operation.
        parameters (BaseModel): Everything that fixes the result beside the first parent.
        metadata (Metadata): What the result takes over from its source.
        key (str): `MAP_DEFINITION`, or the key of a cut or a reduction.

    Returns:
        DerivedBy: The operation, and the metadata with this definition. It replaces an earlier one
            under the same key, also one a merge marked as differing.
    """
    text = canonical_json(parameters.model_dump(mode="json")).decode()
    kept = metadata.without(key)
    item = MetaItem(key=key, value=text, source="reader_derived")
    return DerivedBy(
        operation=OperationRef(name=kind, digest=recorded_plan_hash(kind, text)),
        metadata=Metadata.of(items=(*kept.items, item), notes=kept.notes),
    )
