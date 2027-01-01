r"""The feature scale of a parameter: the change over which its curve changes.

A central difference with step :math:`h` has a relative truncation error of about
:math:`(h / L)^2` and a relative rounding error of about :math:`\epsilon L / h`, with :math:`L`
the feature scale. The size of the parameter says nothing about :math:`L`: a peak at 7112 with
width 0.1 has the scale 0.1 for its position, wherever it lies. Each component class states the
scale of each of its parameters in ``FEATURE_SCALES``, built from the functions of this module;
`spectrafit.fitting.difference_steps` takes its difference steps from them.

The scales are the ones spectrafit-core 0.2.0a1 states for its kernels (``Model::feature_scales``,
`crates/spectrafit-models` in spectrafit-core), written here again so that the Jacobian of
SpectraFit 2 stays independent of the engine. They differ from core's in five places,
where the parameters alone do not give the scale and the axis or the whole curve does:

- a parameter the curve is linear in has no truncation error at any step, so its scale is the
  height of the whole curve over the change per unit of the parameter (`linear_scale`); a peak
  whose height is nearly 0 on a large background would otherwise change the curve by less than
  rounding;
- a rate that multiplies ``x`` in an exponent has at least the scale ``1 / |x|`` at the far end
  of the axis (`rate_scale`), since a rate near 0 would otherwise move the curve by less than
  rounding; so have the terms of a cubic denominator (`cubic_denominator_scale`);
- the rate of a generalised logistic has the scale ``1 / |x|`` at the edge (`edge_rate_scale`),
  since an edge far from ``x = 0`` moves by ``x`` times the change of its rate;
- the Gaussian width of a true Voigt profile much narrower than its Lorentzian width has a scale
  above its own size (`voigt_sigma_scale`);
- the offset of a power law has the distance of the axis from its pole (`pole_distance`), and the
  terms of a linear denominator are measured at the ends of the axis (`denominator_scale`).

Known limits. A scale is the one of an ordinary curve that the axis samples. A rational function
whose denominator comes close to 0 inside the axis changes over less than its stated scales, and a
nonlinear parameter of a component whose height is below about 1e-6 of the whole curve has a column
near the rounding of the difference.

The vertex of a parabola, for which core states one unit of ``x``, has the distance to the far end
of the axis (`vertex_scale`): a central difference by it is exact at any step. A parameter whose
curve has no length of its own has the entry None: the onset of a power law above a gap.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Final, Self

from pydantic import BaseModel, ConfigDict, Field

type Cells = Mapping[str, float]
"""The value of every parameter of one component by its unqualified name."""

_VOIGT_SIGMA_CAP: Final = 1e4
"""The scale of a Voigt ``sigma`` in units of ``sigma``, at most.

The largest relative step, ``eps^(1/3)`` = 6e-6, then moves ``sigma`` by 6 %, so it stays on its
side of 0, where the profile is undefined.
"""


class Extent(BaseModel):
    """The part of the axis and of the value that a model covers.

    Attributes:
        low (float): The smallest ``x``.
        high (float): The largest ``x``.
        height (float): The largest ``|value|`` of the whole model on the axis, every component
            included; 0 for a curve that is 0.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    low: float = Field(allow_inf_nan=False)
    high: float = Field(allow_inf_nan=False)
    height: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)

    @classmethod
    def of(cls, x: Sequence[float], curve: Sequence[float] = ()) -> Self:
        """Give the extent of a curve.

        Args:
            x (Sequence[float]): The points, at least one.
            curve (Sequence[float]): The model at the points.

        Returns:
            Self: The ends and the height.

        Examples:
            >>> Extent.of((3.0, -1.0, 2.0), (0.0, -5.0, 1.0))
            Extent(low=-1.0, high=3.0, height=5.0)
        """
        return cls(low=min(x), high=max(x), height=max((abs(v) for v in curve), default=0.0))

    @property
    def span(self) -> float:
        """Give the length of the extent.

        Returns:
            float: ``high - low``; 0 for one point.
        """
        return self.high - self.low

    @property
    def farthest(self) -> float:
        """Give the largest ``|x|`` between the ends.

        Returns:
            float: The distance of the far end from ``x = 0``.
        """
        return max(abs(self.low), abs(self.high))

    @property
    def inverse(self) -> float:
        """Give ``1 / |x|`` at the far end, the change of a rate that moves ``rate x`` by 1.

        Returns:
            float: 0 on an axis that is only ``x = 0``, where no rate can be seen.
        """
        return 0.0 if self.farthest == 0.0 else 1.0 / self.farthest


type FeatureScale = Callable[[Cells, Extent], float]
"""The scale of one parameter from the values of its component and the axis; at least 0.

Infinity means that the curve does not change with the parameter at these values, 0 that the scale
does not exist there.
"""


def _inverse(value: float) -> float:
    """Give ``1 / |value|``.

    Args:
        value (float): Any number.

    Returns:
        float: Infinity for 0.
    """
    return math.inf if value == 0.0 else 1.0 / abs(value)


def constant_scale(length: float) -> FeatureScale:
    """State a scale that does not depend on the values, e.g. 1 for the argument of a sigmoid.

    Args:
        length (float): The scale.

    Returns:
        FeatureScale: The scale.
    """
    return lambda _cells, _extent: length


def size_scale(name: str) -> FeatureScale:
    """State the size of a parameter that is an exponent or a time; 1 where it is 0.

    Args:
        name (str): The parameter.

    Returns:
        FeatureScale: ``|value|``.

    Examples:
        >>> size_scale("beta")({"beta": -3.0}, Extent(low=0.0, high=1.0))
        3.0
    """
    return lambda cells, _extent: abs(cells[name]) or 1.0


def unit_reach(_cells: Cells, _extent: Extent) -> float:
    """Give the change per unit of a height, a plateau or an offset.

    Args:
        _cells (Cells): Not read.
        _extent (Extent): Not read.

    Returns:
        float: 1.
    """
    return 1.0


def linear_scale(name: str, reach: FeatureScale = unit_reach) -> FeatureScale:
    """State the scale of a parameter the curve is linear in.

    Args:
        name (str): The parameter.
        reach (FeatureScale): The largest change of the curve per unit of the parameter; 0 or
            infinity where it is not known.

    Returns:
        FeatureScale: The change of the parameter that moves the curve by the height of the whole
            model, or its own size when that is larger; 1 where both are 0.

    Examples:
        >>> on_background = Extent(low=0.0, high=1.0, height=1e4)
        >>> linear_scale("amplitude")({"amplitude": 1e-9}, on_background)
        10000.0
        >>> linear_scale("amplitude")({"amplitude": 0.0}, Extent(low=0.0, high=1.0))
        1.0
    """

    def scale(cells: Cells, extent: Extent) -> float:
        per_unit = reach(cells, extent)
        whole = extent.height / per_unit if 0.0 < per_unit < math.inf else 0.0
        return max(abs(cells[name]), whole) or 1.0

    return scale


def _power(base: float, exponent: float) -> float:
    """Give ``base**exponent`` without an exception.

    Args:
        base (float): Any number.
        exponent (float): Any number.

    Returns:
        float: 0 for a base that is not positive, infinity on overflow.
    """
    if base <= 0.0:
        return 0.0
    try:
        return math.pow(base, exponent)
    except OverflowError:
        return math.inf


def axis_power_reach(power: int) -> FeatureScale:
    """Give the change per unit of the coefficient of ``x**power``.

    Args:
        power (int): 0 or more: at the far end; negative: at the lower end, for a curve that is
            defined on a positive axis only.

    Returns:
        FeatureScale: ``max |x|**power``.
    """
    if power >= 0:
        return lambda _cells, extent: _power(extent.farthest, power) if power else 1.0
    return lambda _cells, extent: _power(extent.low, power)


def bowl_reach(cells: Cells, extent: Extent) -> float:
    """Give the change per unit of the curvature in ``amplitude (x - center)**2 + offset``.

    Args:
        cells (Cells): ``center``.
        extent (Extent): The axis.

    Returns:
        float: The square of the distance from the vertex to the farther end.
    """
    away = max(abs(extent.low - cells["center"]), abs(extent.high - cells["center"]))
    return _power(away, 2.0)


def vertex_scale(cells: Cells, extent: Extent) -> float:
    """State the scale of the vertex position of a parabola.

    Args:
        cells (Cells): ``amplitude`` and ``center``.
        extent (Extent): The axis.

    Returns:
        float: The distance from the vertex to the farther end; infinity without curvature.
    """
    if cells["amplitude"] == 0.0:
        return math.inf
    return max(abs(extent.low - cells["center"]), abs(extent.high - cells["center"]))


def onset_reach(cells: Cells, extent: Extent) -> float:
    """Give the change per unit of the scale of ``(x - e_gap)**exponent``.

    Args:
        cells (Cells): ``e_gap`` and ``exponent``.
        extent (Extent): The axis.

    Returns:
        float: Its value at the upper end.
    """
    return _power(extent.high - cells["e_gap"], cells["exponent"])


def power_law_reach(cells: Cells, extent: Extent) -> float:
    """Give the change per unit of the scale of ``(offset + x)**(-1 / shape)``.

    Args:
        cells (Cells): ``offset`` and ``shape``.
        extent (Extent): The axis.

    Returns:
        float: The larger of its values at the two ends.
    """
    if cells["shape"] == 0.0:
        return 0.0
    ends = (extent.low + cells["offset"], extent.high + cells["offset"])
    return max(_power(end, -1.0 / cells["shape"]) for end in ends)


def modified_area_reach(cells: Cells, _extent: Extent) -> float:
    """Give the height per unit of area of an exponentially modified Gaussian, about.

    Args:
        cells (Cells): ``sigma`` and ``gamma``.
        _extent (Extent): Not read.

    Returns:
        float: The height of the narrower of its limits, ``gamma / 2`` or a Gaussian's.
    """
    return min(abs(cells["gamma"]) / 2.0, _inverse(cells["sigma"] * math.sqrt(2.0 * math.pi)))


def resonance_reach(cells: Cells, _extent: Extent) -> float:
    """Give the height per unit of the scale of a Fano resonance.

    Args:
        cells (Cells): ``q``.
        _extent (Extent): Not read.

    Returns:
        float: ``1 + q**2``.
    """
    return 1.0 + cells["q"] * cells["q"]


def oscillator_reach(cells: Cells, _extent: Extent) -> float:
    """Give the height per unit of the scale of an oscillator band.

    Args:
        cells (Cells): ``sigma`` and ``center``.
        _extent (Extent): Not read.

    Returns:
        float: ``1 / (sigma center)**2``.
    """
    damping = cells["sigma"] * cells["center"]
    return _inverse(damping * damping)


def width_scale(*names: str) -> FeatureScale:
    """State the narrowest of some widths: a position, a width.

    Args:
        *names (str): The widths.

    Returns:
        FeatureScale: ``min |width|``.

    Examples:
        >>> width_scale("sigma")({"center": 7112.0, "sigma": 0.1}, Extent(low=0.0, high=1.0))
        0.1
    """
    return lambda cells, _extent: min(abs(cells[name]) for name in names)


def total_width_scale(*names: str) -> FeatureScale:
    """State the sum of some widths: the position of a convolution.

    Args:
        *names (str): The widths.

    Returns:
        FeatureScale: ``sum |width|``.
    """
    return lambda cells, _extent: sum(abs(cells[name]) for name in names)


def voigt_sigma_scale(cells: Cells, _extent: Extent) -> float:
    """State the scale of the Gaussian width of a Voigt profile, `_VOIGT_SIGMA_CAP` of it at most.

    Args:
        cells (Cells): ``sigma`` and ``gamma``.
        _extent (Extent): Not read.

    Returns:
        float: The whole width; less where ``sigma`` is so small that a step would cross 0.
    """
    sigma, gamma = abs(cells["sigma"]), abs(cells["gamma"])
    return min(sigma + gamma, _VOIGT_SIGMA_CAP * sigma)


def narrowed_scale(width: str, factor: str) -> FeatureScale:
    """State a width that a pure number narrows: ``width / (1 + |factor|)``.

    Args:
        width (str): The width, e.g. of the Gaussian of a skewed peak.
        factor (str): How many times narrower its edge is.

    Returns:
        FeatureScale: The narrower width.
    """
    return lambda cells, _extent: abs(cells[width]) / (1.0 + abs(cells[factor]))


def asymmetric_center_scale(cells: Cells, _extent: Extent) -> float:
    """State the scale of the centre of a Gaussian times a logistic of steepness ``k``.

    Args:
        cells (Cells): ``sigma`` and ``k``.
        _extent (Extent): Not read.

    Returns:
        float: ``sigma / (1 + |k| sigma)``: the logistic is ``1 / |k|`` wide.
    """
    sigma = abs(cells["sigma"])
    return sigma / (1.0 + abs(cells["k"]) * sigma)


def inverse_scale(name: str) -> FeatureScale:
    """State the inverse of a width: a steepness per axis unit.

    Args:
        name (str): The width.

    Returns:
        FeatureScale: ``1 / |width|``.
    """
    return lambda cells, _extent: _inverse(cells[name])


def modified_rate_scale(cells: Cells, extent: Extent) -> float:
    """State the scale of the rate of an exponentially modified Gaussian.

    Args:
        cells (Cells): ``gamma``, ``center`` and ``sigma``.
        extent (Extent): The axis.

    Returns:
        float: ``|gamma|``, or the inverse of the length the decay is seen over when that is
            larger: the distance from ``center`` to the farther end plus ``sigma``. A longer decay
            is linear in its rate.
    """
    away = max(abs(extent.low - cells["center"]), abs(extent.high - cells["center"]))
    seen = away + abs(cells["sigma"])
    return max(abs(cells["gamma"]), 0.0 if seen == 0.0 else 1.0 / seen)


def raised_scale(name: str) -> FeatureScale:
    """State the scale of an asymmetry ``q`` that is added to a reduced position.

    Args:
        name (str): The asymmetry.

    Returns:
        FeatureScale: ``1 + |q|``.
    """
    return lambda cells, _extent: 1.0 + abs(cells[name])


def log_center_scale(cells: Cells, _extent: Extent) -> float:
    """State the scale of the centre of a peak that is ``sigma`` wide in ``ln x``.

    Args:
        cells (Cells): ``center`` and ``sigma``.
        _extent (Extent): Not read.

    Returns:
        float: ``|center| min(|sigma|, 1)``, at most ``|center|``, which must keep its sign.
    """
    return abs(cells["center"]) * min(abs(cells["sigma"]), 1.0)


def oscillator_scale(cells: Cells, _extent: Extent) -> float:
    """State the width of an oscillator band.

    Args:
        cells (Cells): ``sigma`` and ``center``.
        _extent (Extent): Not read.

    Returns:
        float: The damping ``|sigma|``; ``|center|`` without damping.
    """
    return abs(cells["sigma"]) or abs(cells["center"])


def rate_scale(name: str) -> FeatureScale:
    """State the scale of a rate that multiplies ``x``, as in ``exp(-rate x)``.

    The curve is seen where ``rate x`` is of order 1, or at the far end of the axis when that lies
    beyond it.

    Args:
        name (str): The rate.

    Returns:
        FeatureScale: ``max(|rate|, 1 / max |x|)``; ``|rate|`` on an axis that is only ``x = 0``.

    Examples:
        >>> rate_scale("rate")({"rate": 1e-9}, Extent(low=0.0, high=50.0))
        0.02
    """

    def scale(cells: Cells, extent: Extent) -> float:
        rate = abs(cells[name])
        return max(rate, extent.inverse)

    return scale


def edge_rate_scale(cells: Cells, extent: Extent) -> float:
    """State the scale of the rate in the exponent ``shift - rate x``.

    Args:
        cells (Cells): ``rate`` and ``shift``.
        extent (Extent): The axis.

    Returns:
        float: ``1 / |x|`` at the edge ``x = shift / rate``, or at the far end of the axis when
            the edge lies beyond it.
    """
    at_edge = abs(cells["rate"]) / max(1.0, abs(cells["shift"]))
    return max(at_edge, extent.inverse)


def pole_distance(cells: Cells, extent: Extent) -> float:
    """State the scale of the origin of ``(offset + x)**(-1 / shape)``.

    Args:
        cells (Cells): ``offset`` and ``shape``.
        extent (Extent): The axis.

    Returns:
        float: The distance of the axis from the pole, ``|offset + min x|``, divided by the
            exponent ``1 / |shape|`` when that is above 1.
    """
    return abs(cells["offset"] + extent.low) * min(1.0, abs(cells["shape"]))


def relaxation_scale(cells: Cells, _extent: Extent) -> float:
    """State the scale of the time in ``exp(-(x / tau)**beta)``.

    Args:
        cells (Cells): ``tau`` and ``beta``.
        _extent (Extent): Not read.

    Returns:
        float: ``|tau|``, divided by ``|beta|`` when that is above 1.
    """
    return abs(cells["tau"]) / max(1.0, abs(cells["beta"]))


def denominator_scale(term: str) -> FeatureScale:
    """State the scale of a term of the denominator ``D(x) = lin_const + lin_slope x``.

    Args:
        term (str): ``lin_const`` or ``lin_slope``.

    Returns:
        FeatureScale: The change of the term that moves ``D`` by its own size where that is
            easiest: the smaller of ``|D|`` (of ``|D / x|``) at the two ends of the axis.
    """

    def scale(cells: Cells, extent: Extent) -> float:
        constant, slope = cells["lin_const"], cells["lin_slope"]
        lengths = [
            abs(constant + slope * end) if term == "lin_const" else abs(constant / end + slope)
            for end in (extent.low, extent.high)
            if term == "lin_const" or end != 0.0
        ]
        return min(lengths, default=math.inf)

    return scale


def _mgh09_length(cells: Cells) -> float:
    """Give the ``x`` over which ``x**2 + den_lin x + den_const`` changes.

    Args:
        cells (Cells): ``den_lin`` and ``den_const``.

    Returns:
        float: ``|den_lin| + sqrt(|den_const|)``; 1 when both are 0.
    """
    return abs(cells["den_lin"]) + math.sqrt(abs(cells["den_const"])) or 1.0


def mgh09_scale(term: str) -> FeatureScale:
    """State the scale of a term of the Kowalik-Osborne rational.

    Args:
        term (str): ``num_lin``, ``den_lin`` or ``den_const``.

    Returns:
        FeatureScale: `_mgh09_length` for ``den_lin``, with ``|num_lin|`` added for that term; the
            size of ``den_const``, or the length squared where it is 0.
    """

    def scale(cells: Cells, _extent: Extent) -> float:
        length = _mgh09_length(cells)
        if term == "num_lin":
            return abs(cells["num_lin"]) + length
        return length if term == "den_lin" else abs(cells["den_const"]) or length * length

    return scale


def cubic_denominator_scale(power: int) -> FeatureScale:
    """State the scale of ``b_k`` in ``1 + b1 x + b2 x**2 + b3 x**3``.

    Args:
        power (int): ``k``, 1 to 3.

    Returns:
        FeatureScale: ``r**k`` with ``r = max |b_k|**(1/k)``, the inverse of the ``x`` over which
            the denominator changes, or ``1 / max |x|`` when that is larger.
    """

    def scale(cells: Cells, extent: Extent) -> float:
        inverse = max(
            abs(cells["b1"]),
            math.sqrt(abs(cells["b2"])),
            math.cbrt(abs(cells["b3"])),
            extent.inverse,
        )
        return math.prod([inverse or 1.0] * power)

    return scale
