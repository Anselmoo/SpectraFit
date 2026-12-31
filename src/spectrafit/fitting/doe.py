"""Designed start values: a full factorial enumeration and a Sobol multistart.

Both designs vary the start values of a fit, never the model: a design point reaches a fit only
as typed `SetStart` patches, so the bounds and the vary flag of the template stay.

`enumerate_design` runs every combination of the levels of some `StartFactor` declarations once,
in `itertools.product` order (the first factor changes slowest); `enumeration_digest` names the
enumeration by the SpecKey of its canonical JSON, so two processes can show that they built the
same runs in the same order, and `point_starts` turns one run into patches for a template.

`sobol_points` draws ``n_starts`` points of a scrambled (or plain) Sobol sequence in a
`StartBox` with `scipy.stats.qmc.Sobol` and scales them with `scipy.stats.qmc.scale`; the seed
is a SpectraFit-side field of the declaration and is passed as
``rng=numpy.random.default_rng(seed)``, so the points are those of scipy at the locked version
(the method id is ``sobol-multistart``). scipy is the optional extra ``spectrafit[doe]``: it is
imported only when points are drawn, and without it `ScipyExtraMissingError` says what to install.
`sobol_starts` turns the points into `SetStart` patches for one template. It does not choose the
best of the starts.
"""

import itertools
import math
from collections.abc import Sequence
from typing import Annotated, Final, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, model_validator

from spectrafit.errors import SpectraFitError
from spectrafit.fitting.design import DesignError
from spectrafit.fitting.seed import SetStart
from spectrafit.model.components import FitModel, ParameterSpec, component_parameters
from spectrafit.project.identities import Digest, spec_key

__all__ = [
    "MAX_FACTOR_LEVELS",
    "MAX_RUNS",
    "MAX_SOBOL_DIMENSIONS",
    "MAX_SOBOL_STARTS",
    "METHOD_ID",
    "DesignPoint",
    "FactorLevel",
    "ScipyExtraMissingError",
    "SobolMultistart",
    "StartBox",
    "StartFactor",
    "enumerate_design",
    "enumeration_digest",
    "point_starts",
    "sobol_points",
    "sobol_starts",
]

METHOD_ID: Final = "sobol-multistart"

MAX_FACTOR_LEVELS: Final = 64
"""Most levels of one factor."""

MAX_RUNS: Final = 4096
"""Most runs of one enumeration: the product of the level counts."""

MAX_SOBOL_DIMENSIONS: Final = 64
"""Most parameters of one Sobol box; scipy itself goes to 21201."""

MAX_SOBOL_STARTS: Final = 4096
"""Most points of one Sobol multistart (a power of two, ``2**12``)."""

_CHECKED = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")
"""Frozen models: a `model_copy` that skipped validation is revalidated only when the instance is
placed in another model; a function that takes it directly (such as `sobol_points`) sees it
unchecked."""

type Level = Annotated[float, Field(strict=True, allow_inf_nan=False)]
"""One start value of a factor: a finite float (an int is taken as a float, a bool is not)."""

type Name = Annotated[str, Field(min_length=1)]
"""A component id or an unqualified parameter name."""


class ScipyExtraMissingError(SpectraFitError, ImportError):
    """The optional ``doe`` extra (scipy) is not installed, so no Sobol points can be drawn."""


class StartFactor(BaseModel):
    """The start values one parameter takes in an enumeration.

    Attributes:
        component (Name): Id of the component.
        parameter (Name): Unqualified name of the parameter.
        levels (tuple[Level, ...]): The start values, finite and distinct, in the order the
            runs take them; 1 to `MAX_FACTOR_LEVELS`.

    Examples:
        >>> StartFactor(component="g", parameter="center", levels=(10.0, 20.0)).levels
        (10.0, 20.0)
    """

    model_config = _CHECKED

    component: Name
    parameter: Name
    levels: tuple[Level, ...] = Field(min_length=1, max_length=MAX_FACTOR_LEVELS)

    @model_validator(mode="after")
    def _distinct_levels(self) -> Self:
        """Refuse a level given twice.

        Returns:
            Self: The unchanged factor.

        Raises:
            ValueError: If two levels are equal.
        """
        if len(set(self.levels)) != len(self.levels):
            message = f"the levels of parameter {self.parameter} of {self.component} repeat a value"
            raise ValueError(message)
        return self


class FactorLevel(BaseModel):
    """The start value one parameter takes in one run.

    Attributes:
        component (Name): Id of the component.
        parameter (Name): Unqualified name of the parameter.
        value (Level): The start value.
    """

    model_config = _CHECKED

    component: Name
    parameter: Name
    value: Level


class DesignPoint(BaseModel):
    """One run of an enumeration.

    Attributes:
        index (NonNegativeInt): Position of the run, 0 for the first.
        levels (tuple[FactorLevel, ...]): One level per factor, in factor order.
    """

    model_config = _CHECKED

    index: NonNegativeInt
    levels: tuple[FactorLevel, ...] = Field(min_length=1)


def enumerate_design(factors: Sequence[StartFactor]) -> tuple[DesignPoint, ...]:
    """Enumerate every combination of the factor levels once, in a fixed order.

    The order is that of `itertools.product` over the factors as given: the last factor
    changes fastest. The run count is the product of the level counts.

    Args:
        factors (Sequence[StartFactor]): The factors, each parameter at most once.

    Returns:
        tuple[DesignPoint, ...]: The runs, ``index`` counting from 0.

    Raises:
        DesignError: If there is no factor, a parameter has two factors, or the runs would
            exceed `MAX_RUNS`.

    Examples:
        >>> points = enumerate_design(
        ...     (
        ...         StartFactor(component="g", parameter="center", levels=(1.0, 2.0)),
        ...         StartFactor(component="g", parameter="sigma", levels=(0.5, 1.0, 2.0)),
        ...     )
        ... )
        >>> len(points), [level.value for level in points[1].levels]
        (6, [1.0, 1.0])
    """
    if not factors:
        problem = "the enumeration has no factor"
        raise DesignError(problem, "declare at least one StartFactor")
    keys = [(factor.component, factor.parameter) for factor in factors]
    repeated = sorted({key for key in keys if keys.count(key) > 1})
    if repeated:
        problem = "a parameter has more than one factor: " + ", ".join(
            f"{parameter} of {component}" for component, parameter in repeated
        )
        raise DesignError(problem, "join the levels of one parameter into one factor")
    runs = math.prod(len(factor.levels) for factor in factors)
    if runs > MAX_RUNS:
        problem = f"the enumeration has {runs} runs, more than {MAX_RUNS}"
        raise DesignError(problem, "use fewer factors or levels, or a Sobol multistart")
    return tuple(
        DesignPoint(
            index=index,
            levels=tuple(
                FactorLevel(component=factor.component, parameter=factor.parameter, value=value)
                for factor, value in zip(factors, values, strict=True)
            ),
        )
        for index, values in enumerate(itertools.product(*(factor.levels for factor in factors)))
    )


def enumeration_digest(points: Sequence[DesignPoint]) -> Digest:
    """Name an enumeration by the SpecKey of its canonical JSON.

    Args:
        points (Sequence[DesignPoint]): The runs, in their order.

    Returns:
        Digest: The SpecKey; equal for equal runs in equal order, in any process.
    """
    return spec_key([point.model_dump(mode="json") for point in points])


def point_starts(point: DesignPoint, model: FitModel) -> tuple[SetStart, ...]:
    """Turn one run of an enumeration into start-value patches for one template.

    Every level must name a varying parameter of the model and lie inside its bounds, else
    `DesignError`; each patch keeps the template's bounds and vary flag.

    Args:
        point (DesignPoint): The run.
        model (FitModel): The template the starts are for.

    Returns:
        tuple[SetStart, ...]: One patch per level, in factor order.
    """
    return tuple(
        _set_start(
            _template_spec(model, level.component, level.parameter, level.value, level.value),
            level.component,
            level.parameter,
            level.value,
        )
        for level in point.levels
    )


class StartBox(BaseModel):
    """The range one parameter's start value is drawn from.

    Attributes:
        component (Name): Id of the component.
        parameter (Name): Unqualified name of the parameter.
        low (float): Lower end, finite.
        high (float): Upper end, finite and above ``low``.
    """

    model_config = _CHECKED

    component: Name
    parameter: Name
    low: float = Field(allow_inf_nan=False)
    high: float = Field(allow_inf_nan=False)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        """Require ``low < high``.

        Returns:
            Self: The unchanged box side.

        Raises:
            ValueError: If ``low`` is not below ``high``.
        """
        if not self.low < self.high:
            message = f"low {self.low} must be below high {self.high}"
            raise ValueError(message)
        return self


class SobolMultistart(BaseModel):
    """A declared Sobol multistart: the box, the point count, the seed and the scrambling.

    The seed is part of the declaration, so the points replay from it.

    Attributes:
        box (tuple[StartBox, ...]): One side per parameter, each parameter once; 1 to
            `MAX_SOBOL_DIMENSIONS`.
        n_starts (int): Number of points, a power of two from 1 to `MAX_SOBOL_STARTS` (Sobol
            points keep their balance only in powers of two).
        seed (NonNegativeInt): Seed of the scrambling, ``numpy.random.default_rng(seed)``.
        scramble (bool): Whether the sequence is scrambled (the scipy default).
    """

    model_config = _CHECKED

    box: tuple[StartBox, ...] = Field(min_length=1, max_length=MAX_SOBOL_DIMENSIONS)
    n_starts: int = Field(ge=1, le=MAX_SOBOL_STARTS)
    seed: NonNegativeInt
    scramble: bool = True

    @model_validator(mode="after")
    def _check(self) -> Self:
        """Require a power-of-two point count and each parameter once in the box.

        Returns:
            Self: The unchanged declaration.

        Raises:
            ValueError: If ``n_starts`` is not a power of two or a parameter repeats.
        """
        if self.n_starts & (self.n_starts - 1):
            message = f"n_starts {self.n_starts} is not a power of two"
            raise ValueError(message)
        names = [(side.component, side.parameter) for side in self.box]
        if len(set(names)) != len(names):
            message = "a parameter appears more than once in the box"
            raise ValueError(message)
        return self


def sobol_points(plan: SobolMultistart) -> tuple[tuple[float, ...], ...]:
    """Draw the Sobol points of a multistart, scaled into its box.

    The points are ``qmc.scale(qmc.Sobol(d, scramble=..., rng=default_rng(seed))
    .random_base2(m), low, high)`` with ``2**m == n_starts``: exactly scipy's.

    Args:
        plan (SobolMultistart): The declaration.

    Returns:
        tuple[tuple[float, ...], ...]: ``n_starts`` points, one value per box side in box order.

    Raises:
        ScipyExtraMissingError: If scipy (the ``doe`` extra) is not installed.

    Examples:
        >>> plan = SobolMultistart(
        ...     box=(StartBox(component="g", parameter="center", low=0.0, high=4.0),),
        ...     n_starts=4,
        ...     seed=0,
        ...     scramble=False,
        ... )
        >>> sobol_points(plan)
        ((0.0,), (2.0,), (3.0,), (1.0,))
    """
    try:
        from scipy.stats import qmc  # noqa: PLC0415  # optional extra, see the module docstring
    except ImportError as error:
        problem = "a Sobol multistart needs scipy, which the optional extra provides"
        raise ScipyExtraMissingError(problem, "pip install 'spectrafit[doe]'") from error
    engine = qmc.Sobol(len(plan.box), scramble=plan.scramble, rng=np.random.default_rng(plan.seed))
    unit = engine.random_base2(plan.n_starts.bit_length() - 1)
    scaled = qmc.scale(unit, [side.low for side in plan.box], [side.high for side in plan.box])
    return tuple(tuple(float(value) for value in row) for row in scaled)


def sobol_starts(plan: SobolMultistart, model: FitModel) -> tuple[tuple[SetStart, ...], ...]:
    """Turn the Sobol points of a multistart into start-value patches for one template.

    Every box side must name a varying parameter of the model and lie inside its bounds, else
    `DesignError`; each patch keeps the template's bounds and vary flag. Without
    scipy (the ``doe`` extra) `sobol_points` raises `ScipyExtraMissingError`.

    Args:
        plan (SobolMultistart): The declaration.
        model (FitModel): The template the starts are for.

    Returns:
        tuple[tuple[SetStart, ...], ...]: One tuple of patches per point, one patch per box
            side in box order.
    """
    specs = tuple(
        _template_spec(model, side.component, side.parameter, side.low, side.high)
        for side in plan.box
    )
    return tuple(
        tuple(
            _set_start(spec, side.component, side.parameter, value)
            for side, spec, value in zip(plan.box, specs, point, strict=True)
        )
        for point in sobol_points(plan)
    )


def _set_start(spec: ParameterSpec, component: str, parameter: str, value: float) -> SetStart:
    """Build the patch that gives one parameter a new start value and keeps the rest.

    Args:
        spec (ParameterSpec): The template's spec of the parameter.
        component (str): Id of the component.
        parameter (str): Unqualified name of the parameter.
        value (float): The new start value, inside the spec's bounds.

    Returns:
        SetStart: The patch; its spec is validated anew.
    """
    new_spec = ParameterSpec(value=value, min=spec.min, max=spec.max, vary=spec.vary)
    return SetStart(component=component, parameter=parameter, spec=new_spec)


def _template_spec(
    model: FitModel, component_id: str, parameter: str, low: float, high: float
) -> ParameterSpec:
    """Find the template spec a design draws for, and check that ``[low, high]`` fits it.

    Args:
        model (FitModel): The template.
        component_id (str): Id of the component.
        parameter (str): Unqualified name of the parameter.
        low (float): Lowest start value the design gives it.
        high (float): Highest start value the design gives it.

    Returns:
        ParameterSpec: The template's spec of that parameter.

    Raises:
        DesignError: If the component or parameter is unknown, the parameter is fixed, or the
            range reaches outside the bounds.
    """
    component = next((c for c in model.components if c.id == component_id), None)
    if component is None:
        problem = f"the template has no component {component_id}"
        raise DesignError(problem, "name a component id of the template in the design")
    spec = dict(component_parameters(component)).get(parameter)
    if spec is None:
        problem = f"component {component_id} has no parameter {parameter}"
        raise DesignError(
            problem, "use one of " + ", ".join(n for n, _ in component_parameters(component))
        )
    if not spec.vary:
        problem = f"parameter {parameter} of {component_id} is fixed"
        raise DesignError(problem, "design starts for varying parameters only")
    lower = -math.inf if spec.min is None else spec.min
    upper = math.inf if spec.max is None else spec.max
    if low < lower or high > upper:
        problem = (
            f"the range [{low}, {high}] of {parameter} of {component_id} "
            f"reaches outside [{lower}, {upper}]"
        )
        raise DesignError(problem, "keep the design inside the template bounds")
    return spec
