"""A model with all four component kinds and a fit result for it, for the typed-reference tests."""

from tests.uncertainty_fixtures import uncertainty_for

from spectrafit.fitting.sigma_policy import parameter_sigmas
from spectrafit.fitting.types import (
    EngineInfo,
    EngineOutcome,
    FitData,
    FitRequest,
    FitResult,
    FittedParameter,
    StationarityCheck,
)
from spectrafit.model.components import (
    ArctanStep,
    AsymmetricBand,
    BreitWignerFano,
    CauchyDispersion,
    ComponentModel,
    ConstantBackground,
    DoniachSunjicPeak,
    DoubleExponentialDecay,
    ErfcStep,
    ExpGaussianPeak,
    ExpOverLinear,
    FanoResonance,
    FitModel,
    GaussianPeak,
    GeneralisedLogistic,
    HarmonicOscillatorBand,
    KwwDecay,
    LinearBackground,
    LogNormalPeak,
    LorentzianPeak,
    Mgh09Rational,
    MoffatPeak,
    ParameterSpec,
    Pearson7Peak,
    PowerLawBackground,
    PowerSaturation,
    PseudoVoigtPeak,
    QuadraticBackground,
    RationalCubic,
    SaturatingExponential,
    SkewedGaussianPeak,
    SplitGaussianPeak,
    SplitPearson7Peak,
    StudentsTPeak,
    TanhStep,
    TaucEdge,
    TrueVoigtPeak,
    parameter_specs,
)


def four_kinds(
    start: float = 1.0,
) -> tuple[GaussianPeak, LorentzianPeak, LinearBackground, ConstantBackground]:
    """Build one component of each kind, every parameter starting at ``start``.

    Args:
        start (float): The start value of every parameter.

    Returns:
        tuple[GaussianPeak, LorentzianPeak, LinearBackground, ConstantBackground]: Ids
            ``pre1``, ``lor``, ``bg`` and ``c0``.
    """
    spec = ParameterSpec(value=start)
    return (
        GaussianPeak(id="pre1", amplitude=spec, center=spec, sigma=spec),
        LorentzianPeak(id="lor", amplitude=spec, center=spec, sigma=spec),
        LinearBackground(id="bg", slope=spec, intercept=spec),
        ConstantBackground(id="c0", c=spec),
    )


def six_kinds(
    start: float = 1.0,
) -> tuple[
    GaussianPeak,
    LorentzianPeak,
    LinearBackground,
    ConstantBackground,
    ArctanStep,
    QuadraticBackground,
]:
    """Build one component of each kind: the four of `four_kinds` and an edge and a parabola.

    Args:
        start (float): The start value of every parameter.

    Returns:
        tuple[GaussianPeak, LorentzianPeak, LinearBackground, ConstantBackground, ArctanStep,
            QuadraticBackground]: Ids ``pre1``, ``lor``, ``bg``, ``c0``, ``edge`` and ``q``.
    """
    spec = ParameterSpec(value=start)
    pre1, lor, bg, c0 = four_kinds(start)
    return (
        pre1,
        lor,
        bg,
        c0,
        ArctanStep(id="edge", amplitude=spec, center=spec, sigma=spec),
        QuadraticBackground(id="q", amplitude=spec, center=spec, offset=spec),
    )


def every_kind(start: float = 1.0) -> tuple[ComponentModel, ...]:
    """Build one component of every kind: the six of `six_kinds` and the core kinds added since.

    Args:
        start (float): The start value of every parameter.

    Returns:
        tuple[ComponentModel, ...]: The six of `six_kinds`, then ids ``erfc``, ``pv``, ``tv``,
            ``tanh``, ``richards``, ``tauc``, ``dexp``, ``kww``, ``eol`` and ``plaw``, then the
            core peaks ``p7``, ``sp7``, ``mo``, ``st``, ``ln``, ``sg``, ``sk``, ``emg``, the
            NIST test functions ``mgh``, ``rc``, ``ps`` and ``se``, and the resonances ``fano``,
            ``bwf``, ``ds``, ``osc``, ``band`` and ``n``.
    """
    spec = ParameterSpec(value=start)
    return (
        *six_kinds(start),
        ErfcStep(id="erfc", amplitude=spec, center=spec, sigma=spec),
        PseudoVoigtPeak(id="pv", amplitude=spec, center=spec, sigma=spec, fraction=spec),
        TrueVoigtPeak(id="tv", amplitude=spec, center=spec, sigma=spec, gamma=spec),
        TanhStep(id="tanh", amplitude=spec, center=spec, sigma=spec),
        GeneralisedLogistic(id="richards", amplitude=spec, shift=spec, rate=spec, shape=spec),
        TaucEdge(id="tauc", amplitude=spec, e_gap=spec, exponent=spec),
        DoubleExponentialDecay(id="dexp", A1=spec, lam1=spec, A2=spec, lam2=spec),
        KwwDecay(id="kww", amplitude=spec, tau=spec, beta=spec),
        ExpOverLinear(id="eol", rate=spec, lin_const=spec, lin_slope=spec),
        PowerLawBackground(id="plaw", amplitude=spec, offset=spec, shape=spec),
        Pearson7Peak(id="p7", amplitude=spec, center=spec, sigma=spec, m=spec),
        SplitPearson7Peak(
            id="sp7", amplitude=spec, center=spec, sigma_l=spec, sigma_r=spec, m_l=spec, m_r=spec
        ),
        MoffatPeak(id="mo", amplitude=spec, center=spec, sigma=spec, beta=spec),
        StudentsTPeak(id="st", amplitude=spec, center=spec, sigma=spec, nu=spec),
        LogNormalPeak(id="ln", amplitude=spec, center=spec, sigma=spec),
        SplitGaussianPeak(id="sg", amplitude=spec, center=spec, sigma_l=spec, sigma_r=spec),
        SkewedGaussianPeak(id="sk", amplitude=spec, center=spec, sigma=spec, gamma=spec),
        ExpGaussianPeak(id="emg", amplitude=spec, center=spec, sigma=spec, gamma=spec),
        Mgh09Rational(id="mgh", amplitude=spec, num_lin=spec, den_lin=spec, den_const=spec),
        RationalCubic(id="rc", a0=spec, a1=spec, a2=spec, a3=spec, b1=spec, b2=spec, b3=spec),
        PowerSaturation(id="ps", amplitude=spec, rate=spec),
        SaturatingExponential(id="se", amplitude=spec, rate=spec),
        FanoResonance(id="fano", amplitude=spec, center=spec, gamma=spec, q=spec),
        BreitWignerFano(id="bwf", amplitude=spec, center=spec, sigma=spec, q=spec),
        DoniachSunjicPeak(id="ds", amplitude=spec, center=spec, sigma=spec, gamma=spec),
        HarmonicOscillatorBand(id="osc", amplitude=spec, center=spec, sigma=spec),
        AsymmetricBand(id="band", amplitude=spec, center=spec, sigma=spec, k=spec),
        CauchyDispersion(id="n", a=spec, b=spec, c=spec),
    )


def six_kind_model(start: float = 1.0) -> FitModel:
    """Build the model of `six_kinds`.

    Args:
        start (float): The start value of every parameter.

    Returns:
        FitModel: Six components.
    """
    return FitModel(components=six_kinds(start))


def four_kind_model(start: float = 1.0) -> FitModel:
    """Build the model of `four_kinds`.

    Args:
        start (float): The start value of every parameter.

    Returns:
        FitModel: Four components.
    """
    return FitModel(components=four_kinds(start))


def fitted_cells(model: FitModel) -> tuple[FittedParameter, ...]:
    """Build the fitted cell of every parameter: its start value plus 0.5, in model order.

    Args:
        model (FitModel): The model that was "fitted".

    Returns:
        tuple[FittedParameter, ...]: One cell per parameter.
    """
    return tuple(
        FittedParameter(name=name, value=spec.value + 0.5, engine_sigma=0.1, vary=spec.vary)
        for name, spec in parameter_specs(model)
    )


def _stub_outcome(parameters: tuple[FittedParameter, ...]) -> EngineOutcome:
    """Build the outcome of a stub engine that lists the given cells, whatever they are.

    Args:
        parameters (tuple[FittedParameter, ...]): The cells the outcome lists.

    Returns:
        EngineOutcome: A successful outcome.
    """
    return EngineOutcome(
        engine=EngineInfo(name="stub", version="0"),
        success=True,
        message="stub",
        parameters=parameters,
        rss=1.0,
        dof=1,
        n_iterations=1,
    )


def result_with(model: FitModel, parameters: tuple[FittedParameter, ...]) -> FitResult:
    """Build a result of a model whose outcome lists the given cells, whatever they are.

    The result is built whole for the model's own cells, with a real T0 result, and
    the outcome is then swapped by ``model_copy``, which skips validation: the one way to get a
    result that lists a cell twice, misses one or names one the model lacks, which
    `values_of` must still refuse. The swapped outcome gets its own sigma policy where
    its names are unique; one that lists a name twice has no policy (`ParameterSigmas` refuses
    a repeated name), so it keeps the whole result's, and `values_of` meets the repeat itself
    instead of the helper failing on it first.

    Args:
        model (FitModel): The model that was "fitted".
        parameters (tuple[FittedParameter, ...]): The cells the outcome lists.

    Returns:
        FitResult: A passed stationarity check and no warnings.
    """
    check = StationarityCheck(
        chi2=1.0,
        dof=1,
        decrease_kind="delta_chi2",
        predicted_decrease=0.0,
        gn_rel=0.0,
        realised_decrease=0.0,
        tau=1e-6,
        passed=True,
    )
    request = FitRequest(
        model=model,
        data=FitData(x=(0.0, 1.0, 2.0), y=(1.0, 2.0, 3.0), axis_unit="1", value_unit="1"),
    )
    own = _stub_outcome(fitted_cells(model))
    uncertainty = uncertainty_for(request, own)
    result = FitResult(
        request=request,
        outcome=own,
        stationarity=check,
        uncertainty=uncertainty,
        sigmas=parameter_sigmas(own, uncertainty),
    )
    if parameters == own.parameters:
        return result
    other = _stub_outcome(parameters)
    names = [cell.name for cell in parameters]
    if len(set(names)) != len(names):
        return result.model_copy(update={"outcome": other})
    return result.model_copy(
        update={"outcome": other, "sigmas": parameter_sigmas(other, uncertainty)}
    )


def result_for(model: FitModel) -> FitResult:
    """Build a result whose fitted value of every parameter is its start value plus 0.5.

    Args:
        model (FitModel): The model that was "fitted".

    Returns:
        FitResult: A passed stationarity check and no warnings.
    """
    return result_with(model, fitted_cells(model))
