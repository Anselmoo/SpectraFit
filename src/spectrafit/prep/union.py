"""The closed PrepStep union and reading a step from TOML.

The union holds every PrepStep the 2.0 schema knows, including contract slots that are not
registered (ChirpCorrect, SubtractBackground). Its discriminator is the ``step`` field, which
equals the step class's `kind`.
"""

import tomllib
from typing import Annotated, Final

from pydantic import Field, TypeAdapter

from spectrafit.prep.background_slot import SubtractBackground
from spectrafit.prep.combine import Combine
from spectrafit.prep.derivative import Derivative
from spectrafit.prep.despike import Despike
from spectrafit.prep.mask import Mask
from spectrafit.prep.merge import Merge
from spectrafit.prep.regrid import Regrid
from spectrafit.prep.smooth import Smooth
from spectrafit.prep.time import ChirpCorrect, ShiftT0
from spectrafit.prep.velocity import CalibrateVelocity
from spectrafit.schema.io import MAX_TOML_BYTES, checked_toml

type PrepStepSpec = Annotated[
    CalibrateVelocity
    | ChirpCorrect
    | Combine
    | Derivative
    | Despike
    | Mask
    | Merge
    | Regrid
    | ShiftT0
    | Smooth
    | SubtractBackground,
    Field(discriminator="step"),
]
"""Any PrepStep of the 2.0 schema."""

PREP_STEP: Final[TypeAdapter[PrepStepSpec]] = TypeAdapter(PrepStepSpec)
"""Validates a PrepStep from Python objects or JSON."""


def load_step_toml(text: str) -> PrepStepSpec:
    """Read one PrepStep from a TOML document.

    Args:
        text (str): TOML with a ``step`` key naming the kind and the step's parameters.

    Returns:
        PrepStepSpec: The validated step.

    Raises:
        TOMLDecodeError: The text is longer than `MAX_TOML_BYTES`, is not TOML, or holds an integer,
            a nesting or a dotted key beyond the limits of the parser or of `checked_toml`.
        ValidationError: The parameters do not fit any PrepStep.
    """  # noqa: DOC501, DOC502  # ``__new__`` makes a TOMLDecodeError; the parser raises ValidationError
    if len(text) > MAX_TOML_BYTES:
        message = f"the text is longer than {MAX_TOML_BYTES} characters"
        # from Python 3.14 on ``__init__`` asks for the text and a place in it; there is none here
        raise tomllib.TOMLDecodeError.__new__(tomllib.TOMLDecodeError, message)
    try:
        table = tomllib.loads(checked_toml(text))
    except tomllib.TOMLDecodeError:
        raise
    except (ValueError, RecursionError) as error:
        message = f"a value is beyond the limits of the parser: {error}"
        raise tomllib.TOMLDecodeError.__new__(tomllib.TOMLDecodeError, message) from error
    return PREP_STEP.validate_python(table)
