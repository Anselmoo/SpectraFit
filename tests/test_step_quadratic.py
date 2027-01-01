"""The arctangent step and the quadratic background through the whole fit path.

The kernels are checked against a NumPy oracle, a noise-free and a noisy recovery of
a step on a pre-edge peak and a parabolic background are fitted, the amplitude
exclusion of the stationarity check is exercised on a step held at its bound,
and background variants are built around the step.

The ``ArctanStep`` is a "peak" component: `BackgroundVariants` keeps peaks and replaces
backgrounds, so as a background the edge would vanish from every variant fit.
"""

import numpy as np
import numpy.typing as npt
import pytest
from pydantic import ValidationError
from tests.model_results import every_kind
from tests.oracle.engine_scipy import (
    arctan_step,
    model_jacobian,
    model_values,
    quadratic,
)

from spectrafit.fitting import FitData, FitRequest, FitResult, fit_spectrum, values_of
from spectrafit.fitting._core import _MODEL_TYPES, CoreEngine, to_graph
from spectrafit.model.background import BackgroundVariant, BackgroundVariants, variant_models
from spectrafit.model.components import (
    ArctanStep,
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LinearBackground,
    ParameterSpec,
    QuadraticBackground,
    parameter_names,
    parameter_specs,
    qualified,
)
from spectrafit.synthetic import (
    AxisGrid,
    GaussianNoise,
    SyntheticSpec,
    evaluate_truth,
    generate,
    truth_of,
)
from spectrafit.synthetic.template import with_values

type Vector = npt.NDArray[np.float64]

GRID = AxisGrid(lo=0.0, hi=20.0, n=401, unit="eV")
X = np.linspace(GRID.lo, GRID.hi, GRID.n)
NOISE_SIGMA = 0.015  # edge height 3: S/N 200
NOISE_SEED = 20261117


def truth_model() -> FitModel:
    """Build the truth: a pre-edge peak, an edge and a bowl-shaped background.

    The bowl's vertex lies inside the data and its curvature is clearly not zero; the edge is
    6 units away from the peak.

    Returns:
        FitModel: Components ``pre``, ``edge`` and ``bowl``.
    """
    return FitModel(
        components=(
            GaussianPeak(
                id="pre",
                amplitude=ParameterSpec(value=1.0, min=0.0),
                center=ParameterSpec(value=6.0),
                sigma=ParameterSpec(value=0.8, min=0.05),
            ),
            ArctanStep(
                id="edge",
                amplitude=ParameterSpec(value=3.0),
                center=ParameterSpec(value=12.0),
                sigma=ParameterSpec(value=0.6, min=0.01),
            ),
            QuadraticBackground(
                id="bowl",
                amplitude=ParameterSpec(value=0.02),
                center=ParameterSpec(value=10.0),
                offset=ParameterSpec(value=0.5),
            ),
        )
    )


def perturbed(model: FitModel) -> FitModel:
    """Move every start value 10 % up or down, alternately.

    Args:
        model (FitModel): The truth.

    Returns:
        FitModel: The same model with shifted start values; bounds are kept.
    """
    values = {
        name: spec.value * (1.1 if index % 2 == 0 else 0.9)
        for index, (name, spec) in enumerate(parameter_specs(model))
    }
    return with_values(model, values)


def fitted(model: FitModel, data: FitData) -> FitResult:
    """Fit a model to data with spectrafit-core.

    Args:
        model (FitModel): The model with start values.
        data (FitData): The spectrum.

    Returns:
        FitResult: The result.
    """
    return fit_spectrum(FitRequest(model=model, data=data))


ORACLE_GRID = np.concatenate([np.linspace(-1000.0, 1000.0, 801), np.linspace(-3.0, 3.0, 601)])


@pytest.mark.parametrize(
    ("amplitude", "center", "sigma"),
    [(2.0, 0.3, 0.7), (-1.5, -2.0, 0.05), (1e3, 1.0, 250.0)],
)
def test_the_arctan_step_kernel_equals_the_numpy_oracle(
    amplitude: float, center: float, sigma: float
) -> None:
    spec = ParameterSpec(value=1.0)
    step = ArctanStep(id="s", amplitude=spec, center=spec, sigma=spec)
    values = {
        qualified(step, "amplitude"): amplitude,
        qualified(step, "center"): center,
        qualified(step, "sigma"): sigma,
    }
    data = FitData(
        x=tuple(ORACLE_GRID.tolist()), y=(0.0,) * ORACLE_GRID.size, axis_unit="1", value_unit="1"
    )
    core = CoreEngine().evaluate(FitModel(components=(step,)), data, values)
    np.testing.assert_allclose(core, arctan_step(ORACLE_GRID, amplitude, center, sigma), rtol=1e-12)


@pytest.mark.parametrize(
    ("amplitude", "center", "offset"),
    [(2.0, 1.0, 0.5), (-0.03, -20.0, 7.0), (1e-6, 5.0, -1e3)],
)
def test_the_quadratic_kernel_equals_the_numpy_oracle(
    amplitude: float, center: float, offset: float
) -> None:
    spec = ParameterSpec(value=1.0)
    bowl = QuadraticBackground(id="q", amplitude=spec, center=spec, offset=spec)
    values = {
        qualified(bowl, "amplitude"): amplitude,
        qualified(bowl, "center"): center,
        qualified(bowl, "offset"): offset,
    }
    data = FitData(
        x=tuple(ORACLE_GRID.tolist()), y=(0.0,) * ORACLE_GRID.size, axis_unit="1", value_unit="1"
    )
    core = CoreEngine().evaluate(FitModel(components=(bowl,)), data, values)
    np.testing.assert_allclose(core, quadratic(ORACLE_GRID, amplitude, center, offset), rtol=1e-12)


def test_the_numpy_oracle_reproduces_a_hand_computed_quadratic() -> None:
    np.testing.assert_allclose(
        quadratic(np.array([0.0, 1.0, 2.0, 3.0]), 2.0, 1.0, 0.5), [2.5, 0.5, 2.5, 8.5]
    )


def test_the_oracle_jacobian_of_the_step_and_the_bowl_equals_central_differences() -> None:
    truth = truth_model()
    names = parameter_names(truth)
    values = {name: spec.value for name, spec in parameter_specs(truth)}
    analytic = model_jacobian(truth, X, values, names)
    for column, name in enumerate(names):
        h = 1e-6 * max(abs(values[name]), 1.0)
        up = model_values(truth, X, {**values, name: values[name] + h})
        down = model_values(truth, X, {**values, name: values[name] - h})
        np.testing.assert_allclose(
            analytic[:, column], (up - down) / (2.0 * h), rtol=1e-6, atol=1e-8, err_msg=name
        )


def test_every_component_kind_maps_to_a_core_model_type() -> None:
    components = every_kind()
    assert {c.kind for c in components} == set(_MODEL_TYPES)
    nodes = {node.id: node.model_type for node in to_graph(FitModel(components=components)).nodes}
    assert nodes["edge"] == _MODEL_TYPES["arctan_step"]
    assert nodes["q"] == _MODEL_TYPES["quadratic"]


def test_a_noise_free_step_on_a_peak_and_a_bowl_is_recovered_to_one_part_in_a_million() -> None:
    truth = truth_model()
    clean = evaluate_truth(truth, X, CoreEngine())
    data = FitData(
        x=tuple(X.tolist()),
        y=tuple(clean.tolist()),
        sigma=(0.01,) * X.size,
        axis_unit="1",
        value_unit="1",
    )
    result = fitted(perturbed(truth), data)
    assert result.stationarity.passed
    assert result.warnings == ()
    expected = {t.name: t.value for t in truth_of(truth)}
    got = {p.name: p.value for p in result.outcome.parameters}
    assert got.keys() == expected.keys()
    for name, value in expected.items():
        assert got[name] == pytest.approx(value, rel=1e-6), name


def test_a_noisy_step_is_recovered_within_three_standard_errors() -> None:
    """S/N 200, one fixed seed that was not changed after the first run."""
    truth = truth_model()
    signal = generate(
        SyntheticSpec(
            axis=GRID,
            model=truth,
            noise=GaussianNoise(sigma=NOISE_SIGMA),
            seed=NOISE_SEED,
            value_unit="a.u.",
        )
    )
    data = FitData(
        x=signal.axis, y=signal.values, sigma=signal.sigma, axis_unit="1", value_unit="1"
    )
    result = fitted(perturbed(truth), data)
    assert result.stationarity.passed
    expected = {t.name: t.value for t in signal.truth}
    varied = [p for p in result.outcome.parameters if p.vary]
    assert len(varied) == len(expected)
    for p in varied:
        assert p.engine_sigma is not None
        assert abs(p.value - expected[p.name]) <= 3.0 * p.engine_sigma, p.name


def test_the_typed_views_read_the_fitted_step_and_bowl() -> None:
    truth = truth_model()
    clean = evaluate_truth(truth, X, CoreEngine())
    data = FitData(
        x=tuple(X.tolist()),
        y=tuple(clean.tolist()),
        sigma=(0.01,) * X.size,
        axis_unit="1",
        value_unit="1",
    )
    result = fitted(perturbed(truth), data)
    edge, bowl = truth.components[1], truth.components[2]
    assert isinstance(edge, ArctanStep)
    assert isinstance(bowl, QuadraticBackground)
    assert values_of(result, edge).center.value == pytest.approx(12.0, rel=1e-6)
    assert values_of(result, bowl).amplitude.value == pytest.approx(0.02, rel=1e-6)


def step_on_constant(amplitude: float, seed: int) -> FitData:
    """Simulate a constant level 2 with a step of the given height at 10.

    Args:
        amplitude (float): Height of the step; negative for a descending one.
        seed (int): Seed of the noise.

    Returns:
        FitData: 201 points on [0, 20] with Gaussian noise of SD 0.02.
    """
    truth = FitModel(
        components=(
            ArctanStep(
                id="edge",
                amplitude=ParameterSpec(value=amplitude),
                center=ParameterSpec(value=10.0),
                sigma=ParameterSpec(value=0.5),
            ),
            ConstantBackground(id="c", c=ParameterSpec(value=2.0)),
        )
    )
    signal = generate(
        SyntheticSpec(
            axis=AxisGrid(lo=0.0, hi=20.0, n=201, unit="eV"),
            model=truth,
            noise=GaussianNoise(sigma=0.02),
            seed=seed,
            value_unit="a.u.",
        )
    )
    return FitData(
        x=signal.axis, y=signal.values, sigma=signal.sigma, axis_unit="1", value_unit="1"
    )


def step_start_model(amplitude: ParameterSpec) -> tuple[ArctanStep, FitModel]:
    """Build a step and a constant, with a given amplitude spec.

    Args:
        amplitude (ParameterSpec): Start value and bounds of the step height.

    Returns:
        tuple[ArctanStep, FitModel]: The step and the model that holds it.
    """
    edge = ArctanStep(
        id="edge",
        amplitude=amplitude,
        center=ParameterSpec(value=10.0, min=0.0, max=20.0),
        sigma=ParameterSpec(value=1.0, min=0.05),
    )
    return edge, FitModel(components=(edge, ConstantBackground(id="c", c=ParameterSpec(value=1.5))))


@pytest.mark.parametrize("seed", [11, 12, 13])
def test_a_step_held_at_the_amplitude_bound_zero_excludes_its_centre_and_width(seed: int) -> None:
    """A rising-only step fitted to a small descending one is pushed onto 0, i.e. absent."""
    edge, model = step_start_model(ParameterSpec(value=0.5, min=0.0))
    result = fitted(model, step_on_constant(-0.05, seed))
    check = result.stationarity
    assert [a.name for a in check.active] == [qualified(edge, "amplitude")]
    assert check.excluded == (qualified(edge, "center"), qualified(edge, "sigma"))
    assert check.held == (qualified(edge, "amplitude"),)


def test_a_free_step_is_not_excluded() -> None:
    _, model = step_start_model(ParameterSpec(value=0.5))
    check = fitted(model, step_on_constant(-0.5, 11)).stationarity
    assert check.excluded == ()
    assert check.passed


def flat_with_a_peak(seed: int) -> FitData:
    """Simulate a peak on a constant level 0.5: a bowl of curvature 0 fits it.

    Args:
        seed (int): Seed of the noise.

    Returns:
        FitData: 201 points on [0, 20] with Gaussian noise of SD 0.02.
    """
    truth = FitModel(
        components=(
            GaussianPeak(
                id="g",
                amplitude=ParameterSpec(value=1.0),
                center=ParameterSpec(value=6.0),
                sigma=ParameterSpec(value=0.8),
            ),
            QuadraticBackground(
                id="bowl",
                amplitude=ParameterSpec(value=0.0),
                center=ParameterSpec(value=10.0),
                offset=ParameterSpec(value=0.5),
            ),
        )
    )
    signal = generate(
        SyntheticSpec(
            axis=AxisGrid(lo=0.0, hi=20.0, n=201, unit="eV"),
            model=truth,
            noise=GaussianNoise(sigma=0.02),
            seed=seed,
            value_unit="a.u.",
        )
    )
    return FitData(
        x=signal.axis, y=signal.values, sigma=signal.sigma, axis_unit="1", value_unit="1"
    )


def bowl_start_model(curvature: float) -> tuple[QuadraticBackground, FitModel]:
    """Build a peak on a bowl with a free vertex and the given start curvature.

    Args:
        curvature (float): Start value of the curvature.

    Returns:
        tuple[QuadraticBackground, FitModel]: The bowl and the model that holds it.
    """
    bowl = QuadraticBackground(
        id="bowl",
        amplitude=ParameterSpec(value=curvature),
        center=ParameterSpec(value=8.0),
        offset=ParameterSpec(value=0.4),
    )
    peak = GaussianPeak(
        id="g",
        amplitude=ParameterSpec(value=1.2),
        center=ParameterSpec(value=6.2),
        sigma=ParameterSpec(value=0.9, min=0.05),
    )
    return bowl, FitModel(components=(peak, bowl))


def test_a_bowl_of_curvature_near_zero_leaves_its_centre_unidentified_and_unexcluded() -> None:
    """Pins the verdicts and the vertex's standard error where the data show no curvature.

    ``QuadraticBackground.AMPLITUDE`` is None, so the amplitude exclusion never applies to
    ``center``: with the curvature at (or near) 0 the vertex position has no effect on the model,
    yet it stays in the Gauss-Newton Jacobian, and the vertex has a standard error larger than the
    20 units of the data range. Such a fit carries the verdict reason ``vertex_undefined``.

    From the curvature 1e-3 the fit stops (``converged_ftol``) with the curvature just below 0 and
    the vertex near -860, 0.018 in χ² above the optimum, which the start 0 reaches. Core says
    ``success=False`` there and the SpectraFit 2 check warns, so the two verdicts agree. Which
    side of curvature 0 a fit ends on may depend on the platform, so only what holds on either
    side is asserted: no exclusion, agreeing verdicts, no silent non-stationary stop, and the
    large standard error at a stationary one. Away from a minimum core gives no standard error.
    """
    data = flat_with_a_peak(12)
    span = 20.0
    for curvature in (1e-3, 0.0):
        bowl, model = bowl_start_model(curvature)
        result = fitted(model, data)
        assert result.outcome.success is result.stationarity.passed
        assert result.outcome.success or result.warnings
        assert result.stationarity.excluded == ()
        stderr = values_of(result, bowl).center.engine_sigma
        if curvature == 0.0:
            assert result.outcome.success
        if not result.outcome.success:
            assert stderr is None
            continue
        assert stderr is not None
        assert stderr > span


def test_background_variants_keep_the_step_and_swap_a_line_for_a_bowl() -> None:
    spec = ParameterSpec(value=1.0)
    edge = ArctanStep(id="edge", amplitude=spec, center=spec, sigma=spec)
    peak = GaussianPeak(id="pre", amplitude=spec, center=spec, sigma=spec)
    design = BackgroundVariants(
        base=FitModel(components=(peak, edge)),
        variants=(
            BackgroundVariant(
                name="line", components=(LinearBackground(id="bg", slope=spec, intercept=spec),)
            ),
            BackgroundVariant(
                name="bowl",
                components=(
                    QuadraticBackground(id="bg", amplitude=spec, center=spec, offset=spec),
                ),
            ),
        ),
    )
    line, bowl = variant_models(design)
    for model in (line, bowl):
        assert edge in model.components
        assert peak in model.components
    assert [c.kind for c in line.components] == ["gaussian", "arctan_step", "linear"]
    assert [c.kind for c in bowl.components] == ["gaussian", "arctan_step", "quadratic"]


def test_a_step_is_no_background_variant() -> None:
    spec = ParameterSpec(value=1.0)
    with pytest.raises(ValidationError):
        BackgroundVariant.model_validate(
            {
                "name": "edge",
                "components": [
                    {
                        "kind": "arctan_step",
                        "id": "e",
                        "amplitude": spec,
                        "center": spec,
                        "sigma": spec,
                    }
                ],
            }
        )
