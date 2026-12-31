r"""NumPy references of core's kinetic kernels ``kinetic_species`` and ``kinetic_ode``.

Both are the signal $S(t) = \sum_i A_i n_i(t)$ of species that react by mass action,

$$ \frac{dn}{dt} = \sum_r (\nu^\mathrm{out}_r - \nu^\mathrm{in}_r) \, k_r \prod_{i \in r} n_i
   + p \, \varphi(t) , $$

where $p$ holds the populations at time zero. Without an instrument response the source $\varphi$
is absent and $n(0) = p$. For first-order reactions behind a Gaussian response of the width
$\sigma$, $\varphi$ is that Gaussian and $n(-\infty) = 0$: the convolution of $e^{K t} p$ with the
Gaussian solves exactly this equation.

The right-hand side is polynomial in $n$, so the Taylor coefficients of the solution follow from
each other by products of power series, and the solution is summed step by step from series of the
order `TAYLOR_ORDER`. Each step is so short that its last terms are below `TAYLOR_CUT` of
the solution, less than the rounding. No matrix is diagonalised and no tolerance is chosen: equal
rates, loops and reactions of a higher order are no special cases. The method is explicit, so its
cost grows with the fastest rate times the length of the axis.

Core solves ``kinetic_species`` by the eigenvalues of $K$ and ``kinetic_ode`` by an implicit
solver with the tolerances ``rtol`` and ``atol`` of its node, which the references do not have.
"""

import math
from typing import Final, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, model_validator

from spectrafit.report.longhand.references import Vector

KINETIC_KINDS: Final[tuple[str, ...]] = ("kinetic_species", "kinetic_ode")
"""The kernels whose reference is a function of this module, ``<kind>_reference``."""

TAYLOR_ORDER: Final[int] = 30
"""The order of the power series of one step."""

TAYLOR_CUT: Final[float] = 1e-17
"""The size of the last terms of a step, relative to the solution."""

SOURCE_START: Final[float] = -37.0
"""Where the integration behind a response starts, in units of its width: the Gaussian is 1e-298
of its height there. The populations before it are given as 0."""


class Reaction(BaseModel):
    """One reaction by mass action.

    Attributes:
        reactants (tuple[NonNegativeInt, ...]): The species it takes, counted from 0; one that takes
            part twice is there twice.
        products (tuple[NonNegativeInt, ...]): The species it gives; empty if they leave the scheme.
        rate (float): Its rate constant.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    reactants: tuple[NonNegativeInt, ...] = Field(min_length=1, max_length=3)
    products: tuple[NonNegativeInt, ...] = Field(max_length=3)
    rate: float


class KineticScheme(BaseModel):
    """Species, their signals and the reactions between them.

    Attributes:
        amplitudes (tuple[float, ...]): Core's ``amplitude_<i>``, the signal per population.
        populations (tuple[float, ...]): Core's ``population_<i>``, the populations at time zero.
        reactions (tuple[Reaction, ...]): The reactions.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    amplitudes: tuple[float, ...] = Field(min_length=1)
    populations: tuple[float, ...]
    reactions: tuple[Reaction, ...]

    @model_validator(mode="after")
    def _species_agree(self) -> Self:
        """Refuse a scheme whose parts do not name the same species.

        Returns:
            Self: The scheme.

        Raises:
            ValueError: The amplitudes and populations differ in number, or a reaction names a
                species that is not there.
        """
        count = len(self.amplitudes)
        named = {i for r in self.reactions for i in (*r.reactants, *r.products)}
        if len(self.populations) != count or any(i >= count for i in named):
            problem = "the amplitudes, populations and reactions do not name the same species"
            raise ValueError(problem)
        return self

    def changes(self) -> Vector:
        """Return how many of each species one run of each reaction adds.

        Returns:
            Vector: One row per species and one column per reaction.
        """
        table = np.zeros((len(self.amplitudes), len(self.reactions)))
        for column, reaction in enumerate(self.reactions):
            for species in reaction.reactants:
                table[species, column] -= 1.0
            for species in reaction.products:
                table[species, column] += 1.0
        return table


def _speed_term(series: Vector, reaction: Reaction) -> float:
    """Return the last known Taylor coefficient of the speed of a reaction.

    Args:
        series (Vector): The known coefficients of the populations, one row per order.
        reaction (Reaction): The reaction.

    Returns:
        float: The coefficient of the highest order in ``series``.
    """
    product = series[:, reaction.reactants[0]]
    for species in reaction.reactants[1:]:
        product = np.convolve(product, series[:, species])[: len(series)]
    return reaction.rate * float(product[-1])


def _gaussian_series(v: float) -> Vector:
    r"""Return the Taylor coefficients of the Gaussian $\varphi$ of area and width 1 at $v$.

    $\varphi' = -v \varphi$ gives $(k + 1) \varphi_{k+1} = -(v \varphi_k + \varphi_{k-1})$.

    Args:
        v (float): The position.

    Returns:
        Vector: `TAYLOR_ORDER` coefficients.
    """
    series = np.zeros(TAYLOR_ORDER)
    series[0] = math.exp(-0.5 * v * v) / math.sqrt(2.0 * math.pi)
    series[1] = -v * series[0]
    for k in range(1, TAYLOR_ORDER - 1):
        series[k + 1] = -(v * series[k] + series[k - 1]) / (k + 1)
    return series


def _solution_series(scheme: KineticScheme, start: Vector, source: Vector) -> Vector:
    """Return the Taylor coefficients of the populations at the start of a step.

    Args:
        scheme (KineticScheme): The scheme.
        start (Vector): The populations there.
        source (Vector): The Taylor coefficients of the source, `TAYLOR_ORDER` of them.

    Returns:
        Vector: One row per order from 0 to `TAYLOR_ORDER`, one column per species.
    """
    changes = scheme.changes()
    fed = np.multiply.outer(source, np.asarray(scheme.populations))
    series = np.zeros((TAYLOR_ORDER + 1, start.size))
    series[0] = start
    for k in range(TAYLOR_ORDER):
        speeds = np.array([_speed_term(series[: k + 1], r) for r in scheme.reactions])
        series[k + 1] = (changes @ speeds + fed[k]) / (k + 1)
    return series


def _step_length(series: Vector, size: float) -> float:
    """Return the distance at which the last two terms of a series are `TAYLOR_CUT` of a size.

    Args:
        series (Vector): The Taylor coefficients of the populations.
        size (float): The size of the solution.

    Returns:
        float: The distance, infinite for a solution that does not change.
    """
    length = math.inf
    for order in (TAYLOR_ORDER - 1, TAYLOR_ORDER):
        term = float(np.max(np.abs(series[order])))
        if term > 0.0:
            length = min(length, math.pow(TAYLOR_CUT * size / term, 1.0 / order))
    return length


def _summed(series: Vector, distances: Vector) -> Vector:
    """Sum a power series at some distances from its centre.

    Args:
        series (Vector): One row of coefficients per order.
        distances (Vector): The distances.

    Returns:
        Vector: One row per distance, one column per species.
    """
    total = np.zeros((distances.size, series.shape[1]))
    for row in series[::-1]:
        total = total * distances[:, np.newaxis] + row
    return total


def _populations(scheme: KineticScheme, times: Vector, *, response: bool) -> Vector:
    """Integrate the rate equations of a scheme.

    Args:
        scheme (KineticScheme): The scheme, its rates per unit of ``times``.
        times (Vector): The times in ascending order.
        response (bool): Whether a Gaussian of the width 1 feeds the populations. Otherwise they
            start with their first values at 0.

    Returns:
        Vector: One row per time, one column per species; 0 before the start.

    Raises:
        ValueError: The populations have no finite values up to the last time.
    """
    result = np.zeros((times.size, len(scheme.populations)))
    first = np.asarray(scheme.populations, dtype=np.float64)
    now, state = (SOURCE_START, np.zeros_like(first)) if response else (0.0, first)
    done = int(np.count_nonzero(times < now))
    while done < times.size:
        source = _gaussian_series(now) if response else np.zeros(TAYLOR_ORDER)
        series = _solution_series(scheme, state, source)
        size = max(np.max(np.abs(state)), source[0] * np.max(np.abs(first)))
        after = min(now + _step_length(series, float(size)), float(times[-1]))
        if after <= now < times[-1]:
            problem = "the populations have no finite values up to the last time"
            raise ValueError(problem)
        until = int(np.count_nonzero(times <= after))
        result[done:until] = _summed(series, times[done:until] - now)
        state = _summed(series, np.array([after - now]))[0]
        now, done = after, until
    return result


def _signal(x: Vector, scheme: KineticScheme, *, center: float, sigma: float) -> Vector:
    """Evaluate the signal of a scheme at points in any order.

    Behind a response the time is counted in units of its width, so the rates are multiplied by it.

    Args:
        x (Vector): The axis.
        scheme (KineticScheme): The scheme.
        center (float): Time zero.
        sigma (float): The width of the response, 0 for none.

    Returns:
        Vector: The signal at ``x``.
    """
    width = abs(sigma) if sigma != 0.0 else 1.0
    scaled = tuple(r.model_copy(update={"rate": r.rate * width}) for r in scheme.reactions)
    times = (x - center) / width
    order = np.argsort(times, kind="stable")
    populations = _populations(
        scheme.model_copy(update={"reactions": scaled}), times[order], response=sigma != 0.0
    )
    signal = np.zeros(x.size)
    signal[order] = populations @ np.asarray(scheme.amplitudes)
    return signal


def kinetic_species_reference(
    x: Vector, scheme: KineticScheme, *, center: float, sigma: float
) -> Vector:
    r"""Evaluate core's ``kinetic_species``, first-order kinetics behind a Gaussian response.

    $$ S(x) = \sum_i A_i \, (n_i \otimes N_\sigma)(x - c), \quad
       \frac{dn}{dt} = K n, \quad n(0) = p . $$

    Args:
        x (Vector): The axis, in any order.
        scheme (KineticScheme): The scheme; every reaction is a step of one species, to another one
            or out of the scheme.
        center (float): $c$, time zero.
        sigma (float): $\sigma$, the standard deviation of the response. At 0 the signal is
            $\sum_i A_i p_i$ at $c$ and 0 before it.

    Returns:
        Vector: The signal at ``x``.

    Raises:
        ValueError: A reaction is no step of one species.
    """
    if any(len(r.reactants) != 1 or len(r.products) > 1 for r in scheme.reactions):
        problem = "a reaction of a first-order scheme is a step of one species"
        raise ValueError(problem)
    return _signal(x, scheme, center=center, sigma=sigma)


def kinetic_ode_reference(x: Vector, scheme: KineticScheme, *, center: float) -> Vector:
    r"""Evaluate core's ``kinetic_ode``, species that react with each other in any order.

    $S(x) = \sum_i A_i n_i(x - c)$ for $x \ge c$, else 0. A population that grows to infinity before
    the last point is refused with a ``ValueError``, as core refuses it.

    Args:
        x (Vector): The axis, in any order.
        scheme (KineticScheme): The scheme.
        center (float): $c$, time zero, where the signal is $\sum_i A_i p_i$.

    Returns:
        Vector: The signal at ``x``.
    """
    return _signal(x, scheme, center=center, sigma=0.0)
