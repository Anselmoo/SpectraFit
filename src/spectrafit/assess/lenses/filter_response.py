"""Filter response: the magnitude |H(f)| of every linear filtering step of a recipe.

A filtering prep step is linear and shift-invariant inside its runs, so it has a transfer
function. `LinearResponse` holds it in one of the three forms scipy's response functions take:
FIR taps ``b``, an IIR pair ``b``/``a``, or second-order sections. `filter_response` evaluates
``|H(e^{j omega})|`` on the grid of scipy.signal.freqz with ``worN=512``:
``omega_k = pi k / 512`` for ``k = 0..511``, from 0 up to but without Nyquist, i.e.
``k / 1024`` cycles per sample; with the axis step of the filtered signal the grid is also
given in axis frequency, ``fs = 1 / step``. The polynomial ``sum_k c_k z^-k`` is evaluated at
``z = exp(j omega)`` directly (numpy's ``polyval``); scipy is a test oracle only.

`filter_responses` walks the steps of a recipe in order and returns one `FilterResponse` per
step that filters; a recipe without one gives none. The smoothers of the prepare unit (moving
average, Savitzky-Golay, Gaussian kernel) are FIR filters: their interior kernel is the
transfer function, centred, so zero-phase. Their edge rows (the kernel cut and renormalised, or
the end polynomial) are not shift-invariant and have no transfer function; the section says
so. The cross spectral density is not here: it is a residual diagnostic only
(`spectrafit.assess.lenses.residual_spectrum`).
"""

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Annotated, ClassVar, Final, Literal, assert_never

import numpy as np
import numpy.typing as npt
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, TypeAdapter

from spectrafit.assess.lenses.residual_spectrum import FrequencyUnit, frequency_unit
from spectrafit.prep.smooth import Smoother, linear_response
from spectrafit.project.recipe import RecipeStep
from spectrafit.project.tiers import PreparedSignal
from spectrafit.schema.document import Document
from spectrafit.signal import AxisError, check_uniform

type Vector = npt.NDArray[np.float64]
"""A 1-D float64 array."""

FREQUENCY_POINTS: Final = 512
"""Points of the response grid: scipy.signal.freqz's default ``worN``, Nyquist excluded."""

_FROZEN: Final = ConfigDict(frozen=True, extra="forbid")
_SMOOTHER: Final[TypeAdapter[Smoother]] = TypeAdapter(Smoother)


def _finite(values: tuple[float, ...]) -> tuple[float, ...]:
    """Require finite coefficients.

    Args:
        values (tuple[float, ...]): The coefficients.

    Returns:
        tuple[float, ...]: The same coefficients.

    Raises:
        ValueError: If one is NaN or infinite.
    """
    if not all(math.isfinite(value) for value in values):
        message = "filter coefficients must be finite"
        raise ValueError(message)
    return values


def _leading(values: tuple[float, ...]) -> tuple[float, ...]:
    """Require a leading denominator coefficient that is not negligible next to the others.

    Args:
        values (tuple[float, ...]): Denominator coefficients ``a``, finite.

    Returns:
        tuple[float, ...]: The same coefficients.

    Raises:
        ValueError: If ``|a[0]|`` is at most the double epsilon times ``max |a|``: the filter
            then has no causal normalised form.
    """
    scale = max(abs(value) for value in values)
    if not abs(values[0]) > np.finfo(np.float64).eps * scale:
        message = "the leading denominator coefficient must not vanish"
        raise ValueError(message)
    return values


type Coefficients = Annotated[tuple[float, ...], Field(min_length=1), AfterValidator(_finite)]
"""Finite polynomial coefficients in powers of ``z^-1``, at least one."""

type Denominator = Annotated[Coefficients, AfterValidator(_leading)]
"""Denominator coefficients whose leading one does not vanish."""

type Section = tuple[float, float, float, float, float, float]
"""One second-order section ``(b0, b1, b2, a0, a1, a2)``, scipy's ``sos`` row."""


def _sections(sections: tuple[Section, ...]) -> tuple[Section, ...]:
    """Require finite sections, each with a leading denominator coefficient that does not vanish.

    Args:
        sections (tuple[Section, ...]): The sections.

    Returns:
        tuple[Section, ...]: The same sections.
    """
    for section in sections:
        _finite(section)
        _leading(section[3:])
    return sections


type Sections = Annotated[tuple[Section, ...], Field(min_length=1), AfterValidator(_sections)]
"""Finite second-order sections, at least one, each with a leading ``a0`` that does not vanish."""


class FirResponse(BaseModel):
    """A finite impulse response: ``H(z) = sum_k b_k z^-k``.

    Attributes:
        form (Literal['fir']): Tag of the `LinearResponse` union.
        b (Coefficients): The taps, first tap first.
    """

    model_config = _FROZEN

    form: Literal["fir"] = "fir"
    b: Coefficients


class IirResponse(BaseModel):
    """An infinite impulse response: ``H(z) = B(z) / A(z)``.

    Attributes:
        form (Literal['iir']): Tag of the `LinearResponse` union.
        b (Coefficients): Numerator coefficients.
        a (Denominator): Denominator coefficients; ``a[0]`` does not vanish.
    """

    model_config = _FROZEN

    form: Literal["iir"] = "iir"
    b: Coefficients
    a: Denominator


class SosResponse(BaseModel):
    """A cascade of second-order sections: the product of each section's ``B / A``.

    Attributes:
        form (Literal['sos']): Tag of the `LinearResponse` union.
        sections (Sections): The sections, scipy's ``sos`` rows, at least one.
    """

    model_config = _FROZEN

    form: Literal["sos"] = "sos"
    sections: Sections


type LinearResponse = Annotated[
    FirResponse | IirResponse | SosResponse, Field(discriminator="form")
]
"""The transfer function of a linear, shift-invariant filtering step."""


def response_grid() -> Vector:
    """Return the angular frequencies of the response grid.

    Returns:
        Vector: ``pi k / 512`` for ``k = 0..511``; Nyquist (``pi``) is not on the grid.
    """
    return np.pi * np.arange(FREQUENCY_POINTS) / FREQUENCY_POINTS


def _polynomial(
    coefficients: Sequence[float], z_inverse: npt.NDArray[np.complex128]
) -> npt.NDArray[np.complex128]:
    """Evaluate ``sum_k c_k z^-k``.

    Args:
        coefficients (Sequence[float]): ``c_0, c_1, ...``.
        z_inverse (npt.NDArray[np.complex128]): ``exp(-j omega)`` on the grid.

    Returns:
        npt.NDArray[np.complex128]: The polynomial at each grid point.
    """
    return np.asarray(
        np.polynomial.polynomial.polyval(z_inverse, np.asarray(coefficients, dtype=np.float64)),
        dtype=np.complex128,
    )


def magnitude(response: FirResponse | IirResponse | SosResponse) -> Vector:
    """Return ``|H(e^{j omega})|`` on the response grid.

    Args:
        response (FirResponse | IirResponse | SosResponse): The transfer function.

    Returns:
        Vector: 512 magnitudes, DC first.
    """
    z_inverse = np.exp(-1j * response_grid())
    match response:
        case FirResponse():
            h = _polynomial(response.b, z_inverse)
        case IirResponse():
            h = _polynomial(response.b, z_inverse) / _polynomial(response.a, z_inverse)
        case SosResponse():
            h = np.ones(FREQUENCY_POINTS, dtype=np.complex128)
            for section in response.sections:
                h = h * (_polynomial(section[:3], z_inverse) / _polynomial(section[3:], z_inverse))
        case _:
            assert_never(response)
    return np.abs(h)


class FilterResponse(BaseModel):
    """The |H(f)| section of one filtering step of a recipe.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        position (int): Index of the step in the recipe's steps, from 0.
        step_kind (str): The registered kind of the step, such as ``smooth``.
        method (str): The step's filter, such as ``savitzky_golay``.
        response (LinearResponse): The transfer function.
        zero_phase (bool): The kernel is applied centred, so the phase is zero.
        interior_only (bool): The response holds inside each run only; the edge rows are not
            shift-invariant and have none.
        cycles_per_sample (tuple[float, ...]): The grid, ``k / 1024`` for ``k = 0..511``.
        magnitude (tuple[float, ...]): ``|H|`` at each grid point.
        step (float | None): Axis step of the filtered signal; None when it is not known or not
            uniform.
        frequency (tuple[float, ...]): The grid in axis frequency, ``cycles_per_sample / step``;
            empty without a step.
        frequency_unit (FrequencyUnit): One over the axis unit, or `NoUnit`.
    """

    METHOD_ID: ClassVar[str] = "frequency-response-magnitude"

    model_config = _FROZEN

    position: int = Field(ge=0)
    step_kind: str = Field(min_length=1)
    method: str = Field(min_length=1)
    response: LinearResponse
    zero_phase: bool
    interior_only: bool
    cycles_per_sample: tuple[float, ...] = Field(
        min_length=FREQUENCY_POINTS, max_length=FREQUENCY_POINTS
    )
    magnitude: tuple[float, ...] = Field(min_length=FREQUENCY_POINTS, max_length=FREQUENCY_POINTS)
    step: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    frequency: tuple[float, ...] = ()
    frequency_unit: FrequencyUnit


class FilterSource(BaseModel):
    """Which step a response comes from, and how it is applied.

    Attributes:
        position (int): Index of the step in the recipe.
        step_kind (str): The step's registered kind.
        method (str): The step's filter.
        zero_phase (bool): Applied centred.
        interior_only (bool): The response holds inside each run only.
    """

    model_config = _FROZEN

    position: int = Field(ge=0)
    step_kind: str = Field(min_length=1)
    method: str = Field(min_length=1)
    zero_phase: bool
    interior_only: bool


def filter_response(
    response: FirResponse | IirResponse | SosResponse,
    *,
    source: FilterSource,
    step: float | None = None,
    axis_unit: str | None = None,
) -> FilterResponse:
    """Evaluate one transfer function on the response grid.

    Args:
        response (FirResponse | IirResponse | SosResponse): The transfer function.
        source (FilterSource): The step it belongs to.
        step (float | None): Axis step of the filtered signal, above zero; None for none.
        axis_unit (str | None): Unit of that axis; None or empty gives `NoUnit`.

    Returns:
        FilterResponse: The magnitudes on the grid, and the grid in axis frequency with a step.
    """
    cycles = response_grid() / (2.0 * np.pi)
    return FilterResponse(
        position=source.position,
        step_kind=source.step_kind,
        method=source.method,
        response=response,
        zero_phase=source.zero_phase,
        interior_only=source.interior_only,
        cycles_per_sample=tuple(float(c) for c in cycles),
        magnitude=tuple(float(m) for m in magnitude(response)),
        step=step,
        frequency=() if step is None else tuple(float(c / step) for c in cycles),
        frequency_unit=frequency_unit(axis_unit),
    )


def _smooth_response(step: RecipeStep) -> tuple[FirResponse, str]:
    """Return the interior kernel of a `Smooth` step as FIR taps.

    Args:
        step (RecipeStep): A step of kind ``smooth``.

    Returns:
        tuple[FirResponse, str]: The taps and the smoother's method name.
    """
    method = _SMOOTHER.validate_python(step.parameters["method"])
    return FirResponse(b=linear_response(method)), method.method


_LINEAR_STEPS: Final[Mapping[str, Callable[[RecipeStep], tuple[FirResponse, str]]]] = {
    "smooth": _smooth_response,
}
"""The step kinds that filter linearly, each with the reader of its transfer function."""


def _axis(document: Document | None) -> tuple[float | None, str | None]:
    """Read the step and unit of a filtered signal's axis.

    Args:
        document (Document | None): The step's output; None when it is not given.

    Returns:
        tuple[float | None, str | None]: The mean step of a uniform axis and the axis unit;
            None for what is not known.
    """
    if not isinstance(document, PreparedSignal):
        return None, None
    try:
        test = check_uniform(np.asarray(document.axis, dtype=np.float64), "the filtered axis")
    except AxisError:
        return None, document.axis_unit
    return (abs(test.mean_step) if test.uniform else None), document.axis_unit


def filter_responses(
    steps: Sequence[RecipeStep], outputs: Sequence[Document] = ()
) -> tuple[FilterResponse, ...]:
    """Return the |H(f)| section of every filtering step of a recipe, in step order.

    Args:
        steps (Sequence[RecipeStep]): The recipe's steps, as `lineage_of` gives them.
        outputs (Sequence[Document]): The step outputs in the same order
            (`documents_on_path`); they give each filter's axis step and unit. Empty gives
            responses on the normalised grid only.

    Returns:
        tuple[FilterResponse, ...]: One section per filtering step; empty for a recipe without one.
    """
    sections: list[FilterResponse] = []
    for position, step in enumerate(steps):
        reader = _LINEAR_STEPS.get(step.kind)
        if reader is None:
            continue
        response, method = reader(step)
        sample_step, unit = _axis(outputs[position] if position < len(outputs) else None)
        source = FilterSource(
            position=position,
            step_kind=step.kind,
            method=method,
            zero_phase=True,
            interior_only=True,
        )
        sections.append(filter_response(response, source=source, step=sample_step, axis_unit=unit))
    return tuple(sections)
