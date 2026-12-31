"""An evenly sampled axis keeps its default width bounds and its fitted values bit for bit.

The default lower bound of a width counts in the finest step of an uneven axis. On an even axis that
must be the plain median step, also where rounding makes the steps differ. The
oracle is that plain rule, written here again: every width states ``min`` as 0.1 median steps, so
the request sets none itself. The fits compared are the same model with open widths and with those.
"""

from itertools import pairwise
from statistics import median
from typing import Final, get_args

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given
from hypothesis import strategies as st

from spectrafit.fitting import (
    FitData,
    FitRequest,
    LmSettings,
    TrfSettings,
    default_engine,
    fit_spectrum,
)
from spectrafit.model.components import (
    ComponentModel,
    FitModel,
    GaussianPeak,
    LogNormalPeak,
    LorentzianPeak,
    ParameterSpec,
    component_parameters,
    parameter_specs,
    qualified,
    width_rules,
)

type Vector = npt.NDArray[np.float64]


def _vector(values: npt.NDArray[np.floating]) -> Vector:
    return np.asarray(values, dtype=np.float64)


NOISE: Final = 0.01
CENTER: Final = 5.0

EVEN_AXES: Final[dict[str, Vector]] = {
    "exact": _vector(0.25 * np.arange(41.0)),
    "linspace": _vector(np.linspace(0.0, 10.0, 48)),
    "added-up": _vector(np.cumsum(np.full(48, 0.2))),
    "file-of-two-decimals": _vector(np.round(np.arange(41) * 0.2437, 2)),
    "falling": _vector(np.linspace(10.0, 0.0, 48)),
}
"""Even axes from 0 to about 10; the steps of all but the first differ by rounding."""


def _with_width(kind: type[ComponentModel]) -> bool:
    return bool(width_rules(_component(kind)))


def _component(
    kind: type[ComponentModel], *, center: float = CENTER, width: float = 1.0
) -> ComponentModel:
    """Build a component with open widths, a free amplitude and every other parameter fixed.

    A free shape parameter would leave the domain of some shapes in a fit, bound or no bound.

    Args:
        kind (type[ComponentModel]): The line shape.
        center (float): The position; the shape parameters are 1.
        width (float): The value of every width, on the axis.

    Returns:
        ComponentModel: The component, with id ``p``.
    """
    names = [n for n, field in kind.model_fields.items() if field.annotation is ParameterSpec]
    one = kind.model_validate({"id": "p", **{name: {"value": 1.0} for name in names}})
    relative = center if kind is LogNormalPeak else 1.0
    widths = {rule.parameter: width / relative for rule in width_rules(one)}
    values = {"center": center} | widths
    specs = {
        name: {"value": values.get(name, 1.0), "vary": name in widths or name == "amplitude"}
        for name in names
    }
    return kind.model_validate({"id": "p", **specs})


KINDS: Final = [
    pytest.param(kind, id=str(kind.model_fields["kind"].default))
    for kind in get_args(ComponentModel.__value__)
    if _with_width(kind)
]
"""Every line shape with a width."""


def _median_step(x: Vector) -> float:
    positions = sorted(set(x.tolist()))
    return float(median([right - left for left, right in pairwise(positions)]))


def _stated(component: ComponentModel, step: float) -> ComponentModel:
    """State the bounds of the rule before on every width.

    Args:
        component (ComponentModel): The component with open widths.
        step (float): The median step.

    Returns:
        ComponentModel: The component with each ``min`` at the value whose FWHM is 0.1 steps, or 0
            where a width of zero is a line of its own.
    """
    specs = dict(component_parameters(component))
    lows = {
        rule.parameter: 0.0
        if rule.zero_is_a_limit
        else 0.1
        * step
        / (rule.fwhm * (1.0 if rule.relative_to is None else specs[rule.relative_to].value))
        for rule in width_rules(component)
    }
    return component.model_copy(
        update={name: specs[name].model_copy(update={"min": low}) for name, low in lows.items()}
    )


def _data(x: Vector, y: Vector) -> FitData:
    return FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=(NOISE,) * x.size,
        axis_unit="1",
        value_unit="1",
    )


def _on_a_point(x: Vector) -> float:
    """Return the point of the axis nearest to `CENTER`."""
    return float(x[np.argmin(np.abs(x - CENTER))])


def _line(kind: type[ComponentModel], x: Vector) -> Vector:
    """Draw a line of the kind that the axis resolves, with noise.

    Args:
        kind (type[ComponentModel]): The line shape.
        x (Vector): The axis.

    Returns:
        Vector: The values.
    """
    model = FitModel(components=(_component(kind, center=_on_a_point(x), width=0.8),))
    values = {name: spec.value for name, spec in parameter_specs(model)}
    curve = default_engine().evaluate(model, _data(x, np.zeros_like(x)), values)
    noisy = curve + np.random.default_rng(5).normal(scale=NOISE, size=x.size)
    return _vector(noisy)


def _spike(x: Vector) -> Vector:
    """Draw one high point and zero elsewhere, a line narrower than any axis here resolves.

    Args:
        x (Vector): The axis.

    Returns:
        Vector: The values.
    """
    return np.where(x == _on_a_point(x), 1.0, 0.0)


@pytest.mark.parametrize("axis", EVEN_AXES)
@pytest.mark.parametrize("kind", KINDS)
def test_an_even_axis_keeps_the_bound_and_the_fit_of_every_line_shape(
    kind: type[ComponentModel], axis: str
) -> None:
    """Both solvers, a line the axis resolves and one it does not: the bits of the median rule."""
    x = EVEN_AXES[axis]
    component = _component(kind, center=_on_a_point(x))
    before = FitModel(components=(_stated(component, _median_step(x)),))
    for y in (_line(kind, x), _spike(x)):
        for settings in (TrfSettings(), LmSettings()):
            data = _data(x, y)
            now = FitRequest(model=FitModel(components=(component,)), data=data, settings=settings)
            stated = FitRequest(model=before, data=data, settings=settings)
            assert stated.model == before
            assert now.model == before
            assert fit_spectrum(now).outcome == fit_spectrum(stated).outcome


@pytest.mark.parametrize("axis", EVEN_AXES)
def test_the_spike_ends_at_the_bound_so_the_fit_reads_its_last_bit(axis: str) -> None:
    """The comparison above would say little if no fit ever met its bound."""
    x = EVEN_AXES[axis]
    peak = _component(LorentzianPeak, center=_on_a_point(x))
    model, width = FitModel(components=(peak,)), qualified(peak, "sigma")
    outcome = fit_spectrum(FitRequest(model=model, data=_data(x, _spike(x)))).outcome
    assert [bound.name for bound in outcome.at_bound] == [width]
    fitted = {parameter.name: parameter.value for parameter in outcome.parameters}
    assert fitted[width] == 0.1 * _median_step(x) / 2.0


@given(
    low=st.integers(-10_000, 10_000),
    step=st.floats(1.0, 50.0),
    count=st.integers(2, 80),
    decimals=st.integers(0, 6),
)
def test_an_axis_rounded_in_a_file_keeps_the_median(
    low: int, step: float, count: int, decimals: int
) -> None:
    """Down to a step of one unit of the last decimal, where neighbouring steps differ twofold."""
    x = _vector(np.round((low + step * np.arange(count)) / 10.0**decimals, decimals))
    model = FitModel(components=(_component(GaussianPeak, width=1e6),))
    request = FitRequest(model=model, data=_data(x, np.zeros_like(x)))
    before = _stated(model.components[0], _median_step(x))
    assert request.model.components == (before,)
