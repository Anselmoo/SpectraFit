"""Physical reference values with unit, zero point, sign convention and source.

`reference_value` gives one record by its id and `REFERENCE_VALUES` all of them. `records` holds
the types and explains the sign, `moessbauer` the values for 57Fe of a national laboratory,
`literature` the one value from other literature. ``source_class`` of a record says which it is.
No fit reads this package.
"""

from spectrafit.model.reference_values.literature import BLACHOWSKI_2016
from spectrafit.model.reference_values.lookup import (
    REFERENCE_VALUES,
    UnknownReferenceValueError,
    reference_value,
)
from spectrafit.model.reference_values.moessbauer import NBS_260_13
from spectrafit.model.reference_values.records import (
    Atom,
    Derived,
    HostMatrix,
    NoReferenceSigma,
    Printed,
    ReferenceSigma,
    ReferenceSource,
    ReferenceValue,
    SignReversed,
    StatedTemperature,
    TemperatureNotStated,
)

__all__ = [
    "BLACHOWSKI_2016",
    "NBS_260_13",
    "REFERENCE_VALUES",
    "Atom",
    "Derived",
    "HostMatrix",
    "NoReferenceSigma",
    "Printed",
    "ReferenceSigma",
    "ReferenceSource",
    "ReferenceValue",
    "SignReversed",
    "StatedTemperature",
    "TemperatureNotStated",
    "UnknownReferenceValueError",
    "reference_value",
]
