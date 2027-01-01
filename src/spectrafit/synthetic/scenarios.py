"""The scenarios G1 to G8, the peak suite, drift series and XPS doublets.

Every scenario is a fixed `SyntheticSpec` without its seed; `scenario` adds the seed of one
replicate, derived from ``(base_seed, scenario number, replicate)`` with
``numpy.random.SeedSequence``, so replicates are independent streams and each is regenerated
from its spec alone. The truth model carries the bounds a fit of the scenario should use.

A `DriftSeries` turns one scenario into ``n_items`` signals in which one named parameter moves
linearly from ``start`` to ``stop``; item ``k`` draws its noise from the stream
``2000 + <scenario number>`` of `replicate_seed` with replicate ``k``, a stream no other part
of the package uses (G1 to G8, the ladder and the gate cases use streams below 200; the gate's
start draws use 1000 to 1200). An `XpsDoublet` is a spin-orbit pair of Gaussians on a constant
background.
The truth of either is the parameter values of the model of each signal; see `XpsDoublet` for
how splitting and area ratio are read from it.

| ID | Scenario | Stresses |
|---|---|---|
| G1 | Gaussian on a constant, S/N 100 | baseline |
| G2 | Gaussian and Lorentzian 0.75 FWHM apart | correlation |
| G3 | main peak and a 3 % shoulder, amplitude >= 0 | bound, small peak |
| G4 | width 0.6 against the lower bound 0.5 | active bound |
| G5 | Poisson, at most 17 counts per bin | noise misspecification |
| G6 | variance 0.25 + 0.05 f | heteroscedastic noise |
| G7 | AR(1) noise, rho 0.5, on the G1 curve | correlated noise |
| G8 | four Gaussians, twelve parameters | dimension |

G2 is a Gaussian and a Lorentzian.
"""

import math
from collections.abc import Sequence
from typing import Final, Literal, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, model_validator

from spectrafit.fitting import Engine
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LorentzianPeak,
    ParameterSpec,
    ParamRef,
    component_by_id,
    component_parameters,
    parameter_specs,
    qualified,
)
from spectrafit.synthetic.generate import SyntheticError, generate
from spectrafit.synthetic.spec import (
    SEED_MAX,
    AR1Noise,
    AxisGrid,
    FiniteFloat,
    GaussianNoise,
    HeteroNoise,
    Noise,
    PoissonNoise,
    SyntheticSignal,
    SyntheticSpec,
)

type ScenarioName = Literal["G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8"]
"""A coverage-gate scenario: G1 to G8."""

BASE_SEED: Final = 20261107
"""Default base seed of the scenario replicates."""

GAUSS_FWHM: Final = 2.0 * np.sqrt(2.0 * np.log(2.0))
"""FWHM of a Gaussian per unit ``sigma``."""

_AXIS: Final = AxisGrid(lo=0.0, hi=100.0, n=401, unit="eV")
_FINE_AXIS: Final = AxisGrid(lo=40.0, hi=60.0, n=81, unit="eV")
_AMPLITUDE_MIN: Final = 0.0
_WIDTH_MIN: Final = 0.1


def _gaussian(
    cid: str, amplitude: float, center: float, sigma: float, *, sigma_min: float = _WIDTH_MIN
) -> GaussianPeak:
    """Build a Gaussian with amplitude >= 0 and a lower width bound.

    Args:
        cid (str): Component id.
        amplitude (float): True amplitude.
        center (float): True centre.
        sigma (float): True width.
        sigma_min (float): Lower bound of the width.

    Returns:
        GaussianPeak: The peak with its true values and bounds.
    """
    return GaussianPeak(
        id=cid,
        amplitude=ParameterSpec(value=amplitude, min=_AMPLITUDE_MIN),
        center=ParameterSpec(value=center),
        sigma=ParameterSpec(value=sigma, min=sigma_min),
    )


def _constant(c: float) -> ConstantBackground:
    """Build a free constant background.

    Args:
        c (float): True level.

    Returns:
        ConstantBackground: The background with id ``bg``.
    """
    return ConstantBackground(id="bg", c=ParameterSpec(value=c))


_G1_MODEL: Final = FitModel(components=(_constant(10.0), _gaussian("g", 100.0, 50.0, 4.0)))
_G2_SEPARATION: Final = 0.75 * GAUSS_FWHM * 3.0

_SCENARIOS: Final[dict[ScenarioName, tuple[AxisGrid, FitModel, Noise]]] = {
    "G1": (_AXIS, _G1_MODEL, GaussianNoise(sigma=1.0)),
    "G2": (
        _AXIS,
        FitModel(
            components=(
                _constant(5.0),
                _gaussian("g", 80.0, 47.0, 3.0),
                LorentzianPeak(
                    id="l",
                    amplitude=ParameterSpec(value=60.0, min=_AMPLITUDE_MIN),
                    center=ParameterSpec(value=47.0 + _G2_SEPARATION),
                    sigma=ParameterSpec(value=3.5, min=_WIDTH_MIN),
                ),
            )
        ),
        GaussianNoise(sigma=1.0),
    ),
    "G3": (
        _AXIS,
        FitModel(
            components=(
                _constant(10.0),
                _gaussian("main", 100.0, 50.0, 4.0),
                _gaussian("shoulder", 3.0, 58.0, 3.0),
            )
        ),
        GaussianNoise(sigma=0.5),
    ),
    "G4": (
        _FINE_AXIS,
        FitModel(components=(_constant(5.0), _gaussian("g", 50.0, 50.0, 0.6, sigma_min=0.5))),
        GaussianNoise(sigma=1.0),
    ),
    "G5": (
        _AXIS,
        FitModel(components=(_constant(2.0), _gaussian("g", 15.0, 50.0, 4.0))),
        PoissonNoise(scale=1.0),
    ),
    "G6": (_AXIS, _G1_MODEL, HeteroNoise(a=0.25, b=0.05)),
    "G7": (_AXIS, _G1_MODEL, AR1Noise(sigma=1.0, rho=0.5)),
    "G8": (
        _AXIS,
        FitModel(
            components=(
                _gaussian("p1", 60.0, 30.0, 3.0),
                _gaussian("p2", 100.0, 42.0, 4.0),
                _gaussian("p3", 80.0, 55.0, 3.5),
                _gaussian("p4", 70.0, 70.0, 4.0),
            )
        ),
        GaussianNoise(sigma=1.0),
    ),
}

SCENARIO_NAMES: Final[tuple[ScenarioName, ...]] = tuple(_SCENARIOS)
"""G1 to G8 in order."""


def replicate_seed(base_seed: int, stream: int, replicate: int) -> int:
    """Derive the uint32 seed of one replicate of one stream.

    Each argument must lie in ``[0, SEED_MAX]``: ``SeedSequence`` reduces larger entries to
    32-bit words, so two different triples could otherwise give the same seed.

    Args:
        base_seed (int): The base seed, 0 to ``SEED_MAX``.
        stream (int): Which stream: the scenario number, or a ladder rung; 0 to ``SEED_MAX``.
        replicate (int): The replicate, 0 to ``SEED_MAX``.

    Returns:
        int: A seed in ``[0, 2**32 - 1]``.

    Raises:
        SyntheticError: An argument is outside ``[0, SEED_MAX]``.

    Examples:
        >>> replicate_seed(1, 1, 0) == replicate_seed(1, 1, 0) != replicate_seed(1, 1, 1)
        True
    """
    for name, value in (("base_seed", base_seed), ("stream", stream), ("replicate", replicate)):
        if not 0 <= value <= SEED_MAX:
            problem = f"{name} {value} is outside 0 to {SEED_MAX}"
            raise SyntheticError(problem, f"pass a {name} from 0 to {SEED_MAX}")
    state = np.random.SeedSequence([base_seed, stream, replicate]).generate_state(1, np.uint32)
    return int(state[0])


def scenario_spec(
    name: ScenarioName, /, *, replicate: int, base_seed: int = BASE_SEED
) -> SyntheticSpec:
    """Return the spec of one replicate of a scenario.

    Args:
        name (ScenarioName): The scenario.
        replicate (int): The replicate number, not negative.
        base_seed (int): The base seed, not negative.

    Returns:
        SyntheticSpec: The scenario with the replicate's seed.
    """
    axis, model, noise = _SCENARIOS[name]
    seed = replicate_seed(base_seed, SCENARIO_NAMES.index(name) + 1, replicate)
    return SyntheticSpec(axis=axis, model=model, noise=noise, seed=seed, value_unit="a.u.")


def scenario(
    name: ScenarioName,
    /,
    *,
    replicate: int,
    base_seed: int = BASE_SEED,
    engine: Engine | None = None,
) -> SyntheticSignal:
    """Generate one replicate of a scenario.

    Args:
        name (ScenarioName): The scenario.
        replicate (int): The replicate number, not negative.
        base_seed (int): The base seed, not negative.
        engine (Engine | None): Evaluates the clean curve; None uses spectrafit-core.

    Returns:
        SyntheticSignal: The replicate with its truth.
    """
    return generate(scenario_spec(name, replicate=replicate, base_seed=base_seed), engine=engine)


class PeakSuite(BaseModel):
    """A row of Gaussian peaks on a zero baseline.

    Peaks sit ``min_separation_fwhm`` FWHM apart, the first and last three FWHM from the
    axis ends; the axis step is a tenth of the FWHM. The noise is Gaussian with
    ``sigma = max(heights) / snr``.

    Attributes:
        n_peaks (int): Number of peaks, at least one.
        snr (PositiveFloat): Signal-to-noise ratio of the highest peak.
        min_separation_fwhm (PositiveFloat): Distance between neighbouring centres in FWHM.
        heights (tuple[PositiveFloat, ...] | None): One height per peak; 100 each by default.
        width (PositiveFloat): Gaussian ``sigma`` of every peak.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    n_peaks: int = Field(ge=1)
    snr: PositiveFloat = Field(allow_inf_nan=False)
    min_separation_fwhm: PositiveFloat = Field(default=2.0, allow_inf_nan=False)
    heights: tuple[PositiveFloat, ...] | None = None
    width: PositiveFloat = Field(default=2.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _one_height_per_peak(self) -> Self:
        """Require one height per peak when heights are given.

        Returns:
            Self: The unchanged suite.

        Raises:
            ValueError: The number of heights differs from ``n_peaks``.
        """
        if self.heights is not None and len(self.heights) != self.n_peaks:
            message = f"{len(self.heights)} heights for {self.n_peaks} peaks"
            raise ValueError(message)
        return self


def peak_suite_spec(suite: PeakSuite, /, *, seed: int) -> SyntheticSpec:
    """Return the spec of a peak suite.

    Args:
        suite (PeakSuite): Number, heights, width and spacing of the peaks, and the S/N.
        seed (int): Seed of the noise.

    Returns:
        SyntheticSpec: The suite.
    """
    tall = suite.heights if suite.heights is not None else (100.0,) * suite.n_peaks
    fwhm = GAUSS_FWHM * suite.width
    first = 3.0 * fwhm
    spacing = suite.min_separation_fwhm * fwhm
    hi = first + spacing * (suite.n_peaks - 1) + 3.0 * fwhm
    peaks = tuple(
        _gaussian(f"p{k + 1}", height, first + k * spacing, suite.width)
        for k, height in enumerate(tall)
    )
    return SyntheticSpec(
        axis=AxisGrid(lo=0.0, hi=hi, n=math.ceil(hi / (fwhm / 10.0)) + 1, unit="eV"),
        model=FitModel(components=peaks),
        noise=GaussianNoise(sigma=max(tall) / suite.snr),
        seed=seed,
        value_unit="a.u.",
    )


def peak_suite(suite: PeakSuite, /, *, seed: int, engine: Engine | None = None) -> SyntheticSignal:
    """Generate a peak suite.

    Args:
        suite (PeakSuite): The suite.
        seed (int): Seed of the noise.
        engine (Engine | None): Evaluates the clean curve; None uses spectrafit-core.

    Returns:
        SyntheticSignal: The suite with its truth.
    """
    return generate(peak_suite_spec(suite, seed=seed), engine=engine)


DRIFT_STREAM: Final = 2000
"""Stream offset of drift series: scenario number ``s`` uses the stream ``DRIFT_STREAM + s``."""

_DOUBLET_BACKGROUND: Final = 5.0
_DOUBLET_MARGIN_SIGMA: Final = 8.0
_DOUBLET_POINTS_PER_SIGMA: Final = 8.0
_DOUBLET_SIGMA_MIN_FRACTION: Final = 0.1


class DriftSeries(BaseModel):
    """One scenario repeated ``n_items`` times with one parameter drifting linearly.

    Item ``k`` has the scenario's model with ``parameter`` set to
    ``start + k * (stop - start) / (n_items - 1)``; the first item has exactly ``start`` and the
    last exactly ``stop``. Every other value, the bounds, the axis and the noise model are the
    scenario's own, so the truth of item ``k`` differs from the scenario's in that one value.

    Attributes:
        scenario (ScenarioName): The scenario whose model, axis and noise every item uses.
        parameter (ParamRef): The drifting parameter; its component must be in the scenario.
        start (FiniteFloat): Its true value in the first item.
        stop (FiniteFloat): Its true value in the last item.
        n_items (int): Number of items, at least two.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario: ScenarioName
    parameter: ParamRef
    start: FiniteFloat
    stop: FiniteFloat
    n_items: int = Field(ge=2)


def _qualified_name(model: FitModel, ref: ParamRef) -> str:
    """Check a reference against a model and return the qualified name of its parameter.

    Args:
        model (FitModel): The model.
        ref (ParamRef): The reference.

    Returns:
        str: ``<component id>.<parameter>``.

    Raises:
        SyntheticError: The component has another kind than the reference says.
    """  # the unknown id and parameter errors are raised by the lookups
    component = component_by_id(model, ref.id)
    name = qualified(component, ref.param)
    if component.kind != ref.kind:
        problem = f"component {component.id} is a {component.kind}, not a {ref.kind}"
        raise SyntheticError(problem, "give the reference of the component's own kind")
    return name


def _with_value(model: FitModel, name: str, value: float) -> FitModel:
    """Return the model with one parameter's value replaced; bounds and vary flag are kept.

    Args:
        model (FitModel): The model.
        name (str): Qualified name of the parameter, which must exist.
        value (float): Its new value, inside its bounds.

    Returns:
        FitModel: The model with the new value and the ties of ``model``, validated again.
    """
    components = []
    for component in model.components:
        update = {
            parameter: spec.model_copy(update={"value": value})
            for parameter, spec in component_parameters(component)
            if qualified(component, parameter) == name
        }
        components.append(component.model_copy(update=update))
    return FitModel(components=tuple(components), ties=model.ties)


def _refuse_values_outside_bounds(model: FitModel, name: str, values: Sequence[float]) -> None:
    """Refuse a drift that leaves the bounds of its parameter.

    Args:
        model (FitModel): The scenario's model.
        name (str): Qualified name of the drifting parameter.
        values (Sequence[float]): The value of every item, in order.

    Raises:
        SyntheticError: Some value lies outside ``[min, max]``; the first such item is named.
    """
    spec = dict(parameter_specs(model))[name]
    lower = -math.inf if spec.min is None else spec.min
    upper = math.inf if spec.max is None else spec.max
    for item, value in enumerate(values):
        if not lower <= value <= upper:
            problem = (
                f"the drift gives {name} = {value} at item {item}, "
                f"outside its bounds [{spec.min}, {spec.max}]"
            )
            raise SyntheticError(problem, "keep start and stop inside the bounds of the parameter")


def drift_series_specs(
    series: DriftSeries, /, *, base_seed: int = BASE_SEED
) -> tuple[SyntheticSpec, ...]:
    """Return the specs of a drift series, one per item.

    Item ``k`` is seeded with ``replicate_seed(base_seed, DRIFT_STREAM + s, k)`` where ``s`` is
    the number of the scenario (G1 is 1), so items are independent noise streams and no item
    shares a seed with a plain replicate of a scenario.

    Args:
        series (DriftSeries): The scenario, the drifting parameter and the drift.
        base_seed (int): The base seed, not negative.

    Returns:
        tuple[SyntheticSpec, ...]: ``n_items`` specs in item order.

    Raises:
        SyntheticError: The drift leaves the bounds of the parameter.

    Examples:
        >>> from spectrafit.model.components import ParamRef, get
        >>> specs = drift_series_specs(
        ...     DriftSeries(
        ...         scenario="G1",
        ...         parameter=ParamRef(kind="gaussian", id="g", param="center"),
        ...         start=50.0,
        ...         stop=51.0,
        ...         n_items=3,
        ...     )
        ... )
        >>> [get(spec.model, "g", GaussianPeak).center.value for spec in specs]
        [50.0, 50.5, 51.0]
    """  # noqa: DOC502  # SyntheticError is raised by the helpers
    axis, model, noise = _SCENARIOS[series.scenario]
    name = _qualified_name(model, series.parameter)
    values = [float(v) for v in np.linspace(series.start, series.stop, series.n_items)]
    _refuse_values_outside_bounds(model, name, values)
    stream = DRIFT_STREAM + SCENARIO_NAMES.index(series.scenario) + 1
    return tuple(
        SyntheticSpec(
            axis=axis,
            model=_with_value(model, name, value),
            noise=noise,
            seed=replicate_seed(base_seed, stream, item),
            value_unit="a.u.",
        )
        for item, value in enumerate(values)
    )


def drift_series(
    series: DriftSeries, /, *, base_seed: int = BASE_SEED, engine: Engine | None = None
) -> tuple[SyntheticSignal, ...]:
    """Generate a drift series; each signal carries the truth of its own item.

    Args:
        series (DriftSeries): The scenario, the drifting parameter and the drift.
        base_seed (int): The base seed, not negative.
        engine (Engine | None): Evaluates the clean curves; None uses spectrafit-core.

    Returns:
        tuple[SyntheticSignal, ...]: ``n_items`` signals in item order.
    """
    return tuple(
        generate(spec, engine=engine) for spec in drift_series_specs(series, base_seed=base_seed)
    )


class XpsDoublet(BaseModel):
    """A spin-orbit doublet of two Gaussians on a constant background of 5.

    The component ``main`` sits at ``main_center`` with height ``main_height``; ``partner``
    sits ``splitting`` above it and has the same width. Peak area is
    ``amplitude * sigma * sqrt(2 pi)`` (the amplitude is the height), so with equal widths
    ``area_ratio = area(main) / area(partner)`` is ``amplitude(main) / amplitude(partner)``.
    The truth of the generated signal is the parameter values of its model, so both numbers
    are read from it:

    - splitting = ``partner.center - main.center``;
    - area ratio = ``(main.amplitude * main.sigma) / (partner.amplitude * partner.sigma)``.

    The axis runs from eight widths below ``main`` to eight widths above ``partner`` in steps
    of at most an eighth of a width, in eV. Both peaks are Gaussians.

    Attributes:
        splitting (PositiveFloat): Distance ``partner.center - main.center``, in eV.
        area_ratio (PositiveFloat): Area of ``main`` over the area of ``partner``.
        main_center (FiniteFloat): Centre of ``main``, in eV.
        main_height (PositiveFloat): Height of ``main``.
        width (PositiveFloat): Gaussian ``sigma`` of both peaks, in eV.
        noise_sigma (PositiveFloat): SD of the Gaussian noise.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    splitting: PositiveFloat = Field(allow_inf_nan=False)
    area_ratio: PositiveFloat = Field(allow_inf_nan=False)
    main_center: FiniteFloat = 50.0
    main_height: PositiveFloat = Field(default=100.0, allow_inf_nan=False)
    width: PositiveFloat = Field(default=0.8, allow_inf_nan=False)
    noise_sigma: PositiveFloat = Field(default=1.0, allow_inf_nan=False)


def xps_doublet_spec(doublet: XpsDoublet, /, *, seed: int) -> SyntheticSpec:
    """Return the spec of an XPS doublet.

    Args:
        doublet (XpsDoublet): Splitting, area ratio, position, height, width and noise.
        seed (int): Seed of the noise.

    Returns:
        SyntheticSpec: Components ``bg``, ``main`` and ``partner`` in this order.
    """
    margin = _DOUBLET_MARGIN_SIGMA * doublet.width
    lo = doublet.main_center - margin
    hi = doublet.main_center + doublet.splitting + margin
    n = math.ceil((hi - lo) / (doublet.width / _DOUBLET_POINTS_PER_SIGMA)) + 1
    sigma_min = _DOUBLET_SIGMA_MIN_FRACTION * doublet.width
    return SyntheticSpec(
        axis=AxisGrid(lo=lo, hi=hi, n=n, unit="eV"),
        model=FitModel(
            components=(
                _constant(_DOUBLET_BACKGROUND),
                _gaussian(
                    "main",
                    doublet.main_height,
                    doublet.main_center,
                    doublet.width,
                    sigma_min=sigma_min,
                ),
                _gaussian(
                    "partner",
                    doublet.main_height / doublet.area_ratio,
                    doublet.main_center + doublet.splitting,
                    doublet.width,
                    sigma_min=sigma_min,
                ),
            )
        ),
        noise=GaussianNoise(sigma=doublet.noise_sigma),
        seed=seed,
        value_unit="a.u.",
    )


def xps_doublet(
    doublet: XpsDoublet, /, *, seed: int, engine: Engine | None = None
) -> SyntheticSignal:
    """Generate an XPS doublet.

    Args:
        doublet (XpsDoublet): Splitting, area ratio, position, height, width and noise.
        seed (int): Seed of the noise.
        engine (Engine | None): Evaluates the clean curve; None uses spectrafit-core.

    Returns:
        SyntheticSignal: The doublet with its truth.
    """
    return generate(xps_doublet_spec(doublet, seed=seed), engine=engine)
