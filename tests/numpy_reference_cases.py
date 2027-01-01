"""Parameter sets that compare the function references with the core kernels.

`CASES` holds at least three sets per kernel that has a reference as a NumPy function and that the
installed core can evaluate: a typical one, a narrow or steep one and one on an edge of the domain,
where the textbook formula divides by 0, overflows or changes its form. Each is compared on
`GRID_POINTS` points or more, twenty widths to each side of the centre, or on the whole domain of
a kernel without a width and a twentieth beyond it.
"""

from collections.abc import Callable
from functools import partial

import numpy as np
import numpy.typing as npt
import spectrafit_core
from pydantic import BaseModel, ConfigDict
from spectrafit_core import (
    FitGraph,
    MeasurementData,
    ModelNodeSpec,
    ModelType,
    Parameter,
    ReferenceTable,
)

from spectrafit.report.longhand.kinetic_references import (
    KineticScheme,
    Reaction,
    kinetic_species_reference,
)
from spectrafit.report.longhand.references import BACKGROUND_SPAN, GRID_POINTS, PEAK_HALF_WIDTH
from spectrafit.report.longhand.unexposed_references import (
    POLY2D_ORDERS,
    bspline_reference,
    chebyshev_reference,
    exp_conv_exp_reference,
    exp_conv_exp_step_reference,
    exp_gaussian_left_reference,
    exp_gaussian_step_reference,
    gaussian2d_corr_reference,
    irf_exp_reference,
    pci_approx_reference,
    poly2d_reference,
    reference_reference,
    sinusoid_reference,
)

type Vector = npt.NDArray[np.float64]
type Points = tuple[tuple[float, float], ...]


class Case(BaseModel):
    """One parameter set of a kernel and its reference.

    Attributes:
        kind (str): The core wire string of the kernel.
        values (dict[str, float]): Core's parameter values.
        x (Vector): The points, one axis or one row of coordinates per point.
        reference (Callable[[Vector], Vector]): The reference at these parameters.
        table (Points | None): The points of a measured curve, for ``reference`` only.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    kind: str
    values: dict[str, float]
    x: Vector
    reference: Callable[[Vector], Vector]
    table: Points | None = None


def core_kernel(
    kind: str, values: dict[str, float], x: Vector, table: Points | None = None
) -> Vector:
    """Evaluate a kernel of core that no SpectraFit component builds.

    Args:
        kind (str): The core wire string of the kernel.
        values (dict[str, float]): Its parameter values.
        x (Vector): The axis.
        table (Points | None): The points of a measured curve, which goes on outside them.

    Returns:
        Vector: One value per point.
    """
    parameters = {name: Parameter(value=value) for name, value in values.items()}
    curve = None
    if table is not None:
        positions, heights = zip(*table, strict=True)
        curve = ReferenceTable(x=list(positions), y=list(heights), extrapolate=True)
    node = ModelNodeSpec(id="k", model_type=ModelType(kind), parameters=parameters, table=curve)
    graph = FitGraph(nodes=[node], schema_version="0.1" if table is None else "0.2")
    data = MeasurementData(x=x.tolist(), y=[0.0] * x.size, sigma=None)
    given = {f"k.{name}": value for name, value in values.items()}
    curves = spectrafit_core.evaluate_components(graph, given, data)
    return np.asarray(curves["k"], dtype=np.float64)


def core_points(kind: str, values: dict[str, float], points: Vector) -> Vector:
    """Evaluate a core kernel on several axes: a fit with every parameter held.

    Core's ``evaluate`` takes one axis only; a fit takes any number.

    Args:
        kind (str): The core wire string of the kernel.
        values (dict[str, float]): Its parameter values.
        points (Vector): One row of coordinates per point.

    Returns:
        Vector: One value per point.
    """
    node = ModelNodeSpec(
        id="k",
        model_type=ModelType(kind),
        parameters={name: Parameter(value=v, vary=False) for name, v in values.items()},
    )
    data = MeasurementData(x=points.tolist(), y=[0.0] * len(points))
    return np.asarray(spectrafit_core.fit(FitGraph(nodes=[node]), [data]).best_fit)


def core_curve(case: Case) -> Vector:
    """Evaluate the core kernel of a case at its points.

    Args:
        case (Case): The case.

    Returns:
        Vector: One value per point.
    """
    if case.x.ndim == 1:
        return core_kernel(case.kind, case.values, case.x, case.table)
    return core_points(case.kind, case.values, case.x)


def _around(center: float, width: float) -> Vector:
    half = PEAK_HALF_WIDTH * width
    return np.linspace(center - half, center + half, GRID_POINTS)


def _beyond(domain: tuple[float, float], count: int = GRID_POINTS) -> Vector:
    margin = 0.05 * (domain[1] - domain[0])
    return np.linspace(domain[0] - margin, domain[1] + margin, count)


def _plane(x: Vector, y: Vector) -> Vector:
    return np.stack([axis.ravel() for axis in np.meshgrid(x, y, indexing="ij")], axis=1)


TAILS = ((1.0, 0.0, 1.0, 1.0), (250.0, 7120.0, 2.5, 0.2), (-3.0, -4.0, 0.05, 800.0))
"""``amplitude, center, sigma, gamma``. In the third the bare exponential overflows."""

LONG_TAIL = (2.0, 0.5, 0.7, 0.01)
"""A tail 143 times as long as the width, where the two terms of the step cancel."""


def _tail_cases() -> list[Case]:
    cases: list[Case] = []
    for amplitude, center, sigma, gamma in (*TAILS, LONG_TAIL):
        values = {"amplitude": amplitude, "center": center, "sigma": sigma, "gamma": gamma}
        x = _around(center, sigma + 1.0 / gamma)
        left = partial(exp_gaussian_left_reference, **values)
        step = partial(exp_gaussian_step_reference, **values)
        cases.append(Case(kind="exp_gaussian_left", values=values, x=x, reference=left))
        cases.append(Case(kind="exp_gaussian_step", values=values, x=x, reference=step))
    responses = (
        (1.0, 0.0, 1.0, 1.0),
        (250.0, 7120.0, 2.5, 0.05),
        (-3.0, -4.0, 0.05, 30.0),
        (2.0, 0.5, 0.0, 1.3),
    )
    for amplitude, center, sigma, tau in responses:
        values = {"amplitude": amplitude, "center": center, "sigma": sigma, "tau": tau}
        decay = partial(irf_exp_reference, **values)
        cases.append(
            Case(kind="irf_exp", values=values, x=_around(center, sigma + tau), reference=decay)
        )
    return cases


RATES = (
    (1.0, 0.0, 1.0, 0.5),
    (250.0, 7120.0, 0.2, 40.0),
    (-3.0, -4.0, 0.8, 0.8),
    (2.0, 0.5, 0.8, 0.8000008),
    (1.0, 0.0, -0.4, 1.0),
)
"""``amplitude, center, lam1, lam2``: apart, far apart, equal, almost equal, and one that grows."""


def _rate_cases() -> list[Case]:
    cases: list[Case] = []
    for amplitude, center, lam1, lam2 in RATES:
        values = {"amplitude": amplitude, "center": center, "lam1": lam1, "lam2": lam2}
        x = _around(center, 1.0 / min(abs(lam1), abs(lam2)))
        peak = partial(exp_conv_exp_reference, **values)
        step = partial(exp_conv_exp_step_reference, **values)
        cases.append(Case(kind="exp_conv_exp", values=values, x=x, reference=peak))
        cases.append(Case(kind="exp_conv_exp_step", values=values, x=x, reference=step))
    return cases


def _line_cases() -> list[Case]:
    cases: list[Case] = []
    for amplitude, omega, phase in ((1.0, 1.0, 0.0), (250.0, 12.5, 0.4), (-3.0, 0.05, -1.1)):
        values = {"amplitude": amplitude, "omega": omega, "phase": phase}
        x = np.linspace(*BACKGROUND_SPAN, GRID_POINTS)
        wave = partial(sinusoid_reference, **values)
        cases.append(Case(kind="sinusoid", values=values, x=x, reference=wave))
    lines = (
        (1.0, 0.0, 1.0, 0.8),
        (250.0, 7120.0, 2.5, -0.1),
        (-3.0, -4.0, 0.05, 0.0),
        (2.0, 1.0, 0.3, 300.0),
    )
    for amplitude, center, sigma, asymmetry in lines:
        values = {
            "amplitude": amplitude,
            "center": center,
            "sigma": sigma,
            "asymmetry": asymmetry,
        }
        line = partial(pci_approx_reference, **values)
        x = _around(center, sigma * (1.0 + abs(asymmetry)))
        cases.append(Case(kind="pci_approx", values=values, x=x, reference=line))
    return cases


ALTERNATING = tuple((-1.0) ** k * 3.0 / (k + 1) for k in range(26))
SERIES = (
    ((1.0, 0.5, -0.25), (-1.0, 1.0)),
    ((250.0, -90.0, 40.0, 12.0, -7.0, 3.0, -1.5, 0.6, -0.3, 0.1, -0.05), (7100.0, 7250.0)),
    (ALTERNATING, (-3e-3, 2e-3)),
)
"""Chebyshev series of 3, 11 and 26 terms, the second far from 0."""

SPLINES = (
    (
        (1.0, 2.0, 0.5, -1.0, 3.0, 2.0, 1.0, 0.0, -2.0, 0.5, 1.5, 2.0, 1.0, 0.5),
        tuple(float(t) for t in range(12)),
    ),
    ((250.0, -90.0, 40.0, 12.0, -70.0, 3.0, 150.0, 60.0), (-2.0, -1.9, 0.3, 1.0, 1.7, 5.0)),
    ((-3.0, 1.0, 2.0, -0.5), (7100.0, 7250.0)),
)
"""Equal knots, uneven knots, and the fewest knots, far from 0."""

GAUSSIAN_TABLE: Points = tuple((0.5 * i, float(np.exp(-0.125 * i * i))) for i in range(-20, 21))
UNEVEN_TABLE: Points = (
    (-2.0, 0.0),
    (-1.5, 1.0),
    (-0.2, -1.0),
    (0.0, 4.0),
    (0.1, 4.0),
    (2.0, 0.5),
    (7.0, 0.6),
)
RISING_TABLE: Points = ((0.0, 0.0), (0.3, 1.0), (2.0, 1.5), (2.1, 4.0), (5.0, 4.2))
TABLES = (
    (1.0, 0.0, GAUSSIAN_TABLE),
    (250.0, 7100.0, UNEVEN_TABLE),
    (-3.0, 0.3, ((0.0, 2.0), (1.0, -1.0))),
    (2.0, -0.7, RISING_TABLE),
)
"""``amplitude, shift, table``: a smooth peak, uneven points with turns and a flat part, two points,
and uneven points that only rise, where the lengths of the intervals weight the inner slopes."""


def _basis_cases() -> list[Case]:
    cases: list[Case] = []
    for coefficients, domain in SERIES:
        values = {f"c{i}": c for i, c in enumerate(coefficients)}
        values |= {"x_min": domain[0], "x_max": domain[1]}
        series = partial(chebyshev_reference, coefficients=coefficients, domain=domain)
        cases.append(Case(kind="chebyshev", values=values, x=_beyond(domain), reference=series))
    for coefficients, knots in SPLINES:
        values = {f"c{i}": c for i, c in enumerate(coefficients)}
        values |= {f"t{i}": t for i, t in enumerate(knots)}
        spline = partial(bspline_reference, coefficients=coefficients, knots=knots)
        x = _beyond((knots[0], knots[-1]))
        cases.append(Case(kind="bspline", values=values, x=x, reference=spline))
    for amplitude, shift, table in TABLES:
        values = {"amplitude": amplitude, "shift": shift}
        curve = partial(reference_reference, amplitude=amplitude, shift=shift, table=table)
        x = _beyond((table[0][0], table[-1][0])) + shift
        cases.append(Case(kind="reference", values=values, x=x, reference=curve, table=table))
    return cases


PLANE_POINTS = 32
"""Points along each axis of a plane, so that a grid holds at least `GRID_POINTS` points."""

SURFACES = (
    ((1.0, 0.5, -0.25, 0.3, 0.2, -0.1, 0.05, 0.04, 0.03, 0.02), (-1.0, 1.0), (-1.0, 1.0)),
    (
        (250.0, -90.0, 40.0, 12.0, -7.0, 3.0, -1.5, 0.6, -0.3, 0.1),
        (7100.0, 7250.0),
        (6390.0, 6410.0),
    ),
    ((0.0,) * 6 + (-3.0, 3.0, -3.0, 3.0), (-3e-3, 2e-3), (0.0, 1e4)),
)
"""A square, a rectangle far from 0, and the highest order alone on a very uneven rectangle."""

TILTED = (
    (1.0, (0.0, 0.0), (1.0, 1.0), 0.5),
    (250.0, (7120.0, 6400.0), (2.5, 0.4), -0.95),
    (-3.0, (-4.0, 0.5), (0.05, -30.0), 0.999),
)
"""``amplitude, centers, sigmas, rho``; the third is almost a line and has a negative width."""


def _plane_cases() -> list[Case]:
    cases: list[Case] = []
    for amplitude, centers, sigmas, rho in TILTED:
        values = {
            "amplitude": amplitude,
            "center_x": centers[0],
            "center_y": centers[1],
            "sigma_x": sigmas[0],
            "sigma_y": sigmas[1],
            "rho": rho,
        }
        half = [PEAK_HALF_WIDTH * abs(sigma) for sigma in sigmas]
        x, y = (np.linspace(c - h, c + h, PLANE_POINTS) for c, h in zip(centers, half, strict=True))
        points = np.concatenate([_plane(x, y), np.asarray([centers])])
        peak = partial(
            gaussian2d_corr_reference, amplitude=amplitude, centers=centers, sigmas=sigmas, rho=rho
        )
        cases.append(Case(kind="gaussian2d_corr", values=values, x=points, reference=peak))
    for coefficients, domain_x, domain_y in SURFACES:
        names = [f"c_{i}_{j}" for i, j in POLY2D_ORDERS]
        values = dict(zip(names, coefficients, strict=True))
        values |= {"x_min": domain_x[0], "x_max": domain_x[1]}
        values |= {"y_min": domain_y[0], "y_max": domain_y[1]}
        surface = partial(
            poly2d_reference, coefficients=coefficients, domain_x=domain_x, domain_y=domain_y
        )
        points = _plane(_beyond(domain_x, PLANE_POINTS), _beyond(domain_y, PLANE_POINTS))
        cases.append(Case(kind="poly2d", values=values, x=points, reference=surface))
    return cases


def step_of(source: int, target: int | None, rate: float) -> Reaction:
    """Build a step of one species.

    Args:
        source (int): The species it takes.
        target (int | None): The one it gives, None out of the scheme.
        rate (float): Its rate.

    Returns:
        Reaction: The step.
    """
    products = () if target is None else (target,)
    return Reaction(reactants=(source,), products=products, rate=rate)


def species_values(scheme: KineticScheme, *, center: float, sigma: float) -> dict[str, float]:
    """Name the parameters of a first-order scheme as core's ``kinetic_species`` does.

    Args:
        scheme (KineticScheme): The scheme.
        center (float): Time zero.
        sigma (float): The width of the response.

    Returns:
        dict[str, float]: Core's parameter values.
    """
    values = {f"amplitude_{i}": a for i, a in enumerate(scheme.amplitudes)}
    values |= {f"population_{i}": p for i, p in enumerate(scheme.populations)}
    for reaction in scheme.reactions:
        species = (*reaction.reactants, *reaction.products)
        values["k_" + "_".join(str(i) for i in species)] = reaction.rate
    return values | {"center": center, "sigma": sigma}


SCHEMES = (
    (
        KineticScheme(
            amplitudes=(1.0, 0.4),
            populations=(1.0, 0.0),
            reactions=(step_of(0, 1, 1.0), step_of(1, None, 0.3)),
        ),
        0.0,
        0.5,
    ),
    (
        KineticScheme(
            amplitudes=(250.0, -100.0, 175.0),
            populations=(1.0, 0.0, 0.0),
            reactions=(step_of(0, 1, 40.0), step_of(1, 2, 0.5), step_of(2, None, 0.05)),
        ),
        100.0,
        0.02,
    ),
    (
        KineticScheme(
            amplitudes=(-3.0, 1.0),
            populations=(0.7, 0.3),
            reactions=(step_of(0, 1, 3.0), step_of(1, 0, 1.0), step_of(1, None, 0.2)),
        ),
        -4.0,
        0.0,
    ),
    (
        KineticScheme(
            amplitudes=(1.0, 2.0, -1.0),
            populations=(1.0, 0.0, 0.0),
            reactions=(
                step_of(0, 1, 0.6),
                step_of(0, 2, 0.2),
                step_of(1, None, 0.1),
                step_of(2, None, 0.1),
            ),
        ),
        0.0,
        0.1,
    ),
)
"""``scheme, center, sigma``: a chain, a steep chain, a loop without a response, equal rates."""


def _scheme_cases() -> list[Case]:
    cases: list[Case] = []
    for scheme, center, sigma in SCHEMES:
        curve = partial(kinetic_species_reference, scheme=scheme, center=center, sigma=sigma)
        slowest = min(reaction.rate for reaction in scheme.reactions)
        cases.append(
            Case(
                kind="kinetic_species",
                values=species_values(scheme, center=center, sigma=sigma),
                x=_around(center, sigma + 1.0 / slowest),
                reference=curve,
            )
        )
    return cases


CASES: tuple[Case, ...] = (
    *_tail_cases(),
    *_rate_cases(),
    *_line_cases(),
    *_basis_cases(),
    *_plane_cases(),
    *_scheme_cases(),
)
"""Every parameter set of a function reference that is compared with the installed core."""
