"""Hypothesis strategies and fixed examples of the uncertainty contract.

Shared by the contract tests here and by the tests of the packages that carry an
`UncertaintyResult` or an `IntervalEstimate` inside their own results. Every strategy builds a
valid value constructively (no filtering): floats are bounded so that ``estimate +- offset``
never overflows, a covariance is mirrored so that it is exactly symmetric, and a Sigma method is
drawn from the one that the result's method allows. The parameter names are bare names.
"""

from typing import Final, Literal, cast, get_args

from hypothesis import strategies as st

from spectrafit.project.uncertainty import (
    CHI2_1_95,
    CHI2_Z_LIMIT,
    GATE_LEVELS,
    BootstrapDiagnostics,
    CorrelatedNoiseDiagnostics,
    Covariance,
    CovarianceScaling,
    Diagnostics,
    Interval,
    IntervalEstimate,
    NoCovariance,
    NoCovarianceReason,
    NoSigma,
    NoSigmaReason,
    OpenInterval,
    ParameterInterval,
    ParameterUncertainty,
    PositiveCheck,
    ProfileDiagnostics,
    ProfileTrace,
    Sigma,
    T0Diagnostics,
    Uncertainty,
    UncertaintyMethod,
    UncertaintyResult,
    Verdict,
    VerdictReason,
    interval_threshold,
    quantile_family,
)

type _SigmaMethodOf = Literal[
    "t0_covariance_absolute",
    "t0_covariance_scaled",
    "profile_likelihood",
    "correlated_noise_covariance",
    "parametric_bootstrap",
    "residual_bootstrap",
    "block_bootstrap",
]

NAMES: Final = ("amplitude", "center", "width", "offset", "slope")
BOUND: Final = 1e6
"""Largest magnitude of a drawn float."""

METHODS: Final = cast("tuple[UncertaintyMethod, ...]", get_args(UncertaintyMethod.__value__))
NO_SIGMA_REASONS: Final = cast("tuple[NoSigmaReason, ...]", get_args(NoSigmaReason.__value__))
NO_COVARIANCE_REASONS: Final = cast(
    "tuple[NoCovarianceReason, ...]", get_args(NoCovarianceReason.__value__)
)
VERDICT_REASONS: Final = cast("tuple[VerdictReason, ...]", get_args(VerdictReason.__value__))
_DERIVED_REASONS: Final = frozenset(
    {
        "chi2_inconsistent_with_sigma",
        "component_not_significant",
        "component_not_required",
        "bootstrap_refit_failed",
    }
)
"""Reasons that follow from the diagnostics, so a drawn result never carries them freely."""
_FREE_REASONS: Final = tuple(r for r in VERDICT_REASONS if r not in _DERIVED_REASONS)
"""Reasons a drawn result may carry freely."""
SCALINGS: Final = cast("tuple[CovarianceScaling, ...]", get_args(CovarianceScaling.__value__))

_FLOATS: Final = st.floats(min_value=-BOUND, max_value=BOUND, allow_nan=False, allow_infinity=False)
_POSITIVE: Final = st.floats(min_value=1e-6, max_value=BOUND, allow_nan=False, allow_infinity=False)
_OFFSET: Final = st.floats(min_value=0.0, max_value=BOUND, allow_nan=False, allow_infinity=False)
_LEVELS: Final = st.floats(min_value=1e-6, max_value=1 - 1e-6, allow_nan=False)


def sigma_method_of(method: UncertaintyMethod, scaling: CovarianceScaling) -> _SigmaMethodOf:
    """Return the one Sigma method that a result of ``method`` and ``scaling`` allows.

    Args:
        method (UncertaintyMethod): The method of the result.
        scaling (CovarianceScaling): The scaling of a T0 covariance; unused for T1.

    Returns:
        _SigmaMethodOf: The T0 method of the scaling for T0, else the one of the method.
    """
    match method:
        case "t0_covariance":
            return "t0_covariance_absolute" if scaling == "absolute" else "t0_covariance_scaled"
        case "t1_profile_likelihood":
            return "profile_likelihood"
        case "t0_correlated_noise":
            return "correlated_noise_covariance"
        case "t2b_parametric_bootstrap":
            return "parametric_bootstrap"
        case "t2b_residual_bootstrap":
            return "residual_bootstrap"
        case "t2b_block_bootstrap":
            return "block_bootstrap"


@st.composite
def covariances(draw: st.DrawFn, names: tuple[str, ...]) -> Covariance:
    """Draw a symmetric covariance of the given names, with gaps mirrored.

    Args:
        draw (st.DrawFn): Hypothesis draw function.
        names (tuple[str, ...]): The names, unique, at least one.

    Returns:
        Covariance: A valid covariance.
    """
    size = len(names)
    rows: list[list[float | None]] = [[None] * size for _ in range(size)]
    for i in range(size):
        rows[i][i] = draw(st.one_of(st.none(), _OFFSET))
        for j in range(i + 1, size):
            entry = draw(st.one_of(st.none(), _FLOATS))
            rows[i][j] = entry
            rows[j][i] = entry
    return Covariance(names=names, matrix=tuple(tuple(row) for row in rows))


@st.composite
def no_covariances(draw: st.DrawFn, *, t1: bool = False) -> NoCovariance:
    """Draw a NoCovariance; ``not_a_covariance_method`` only for ``t1``.

    Args:
        draw (st.DrawFn): Hypothesis draw function.
        t1 (bool): True for the covariance field of a T1 result.

    Returns:
        NoCovariance: With a reason of the closed set.
    """
    if t1:
        return NoCovariance(reason="not_a_covariance_method")
    reasons = tuple(r for r in NO_COVARIANCE_REASONS if r != "not_a_covariance_method")
    return NoCovariance(reason=draw(st.sampled_from(reasons)))


@st.composite
def intervals_of(draw: st.DrawFn, estimate: float) -> tuple[Interval, ...]:
    """Draw intervals around an estimate: none, the gate levels, or random levels.

    Args:
        draw (st.DrawFn): Hypothesis draw function.
        estimate (float): The estimate every interval contains.

    Returns:
        tuple[Interval, ...]: Strictly ascending levels.
    """
    levels = draw(
        st.one_of(
            st.just(()),
            st.just(GATE_LEVELS),
            st.lists(_LEVELS, max_size=3, unique=True).map(lambda xs: tuple(sorted(xs))),
        )
    )
    out: list[Interval] = []
    for level in levels:
        below, above = draw(_OFFSET), draw(_OFFSET)
        out.append(
            Interval(
                level=level,
                lower=estimate - below,
                upper=estimate + above,
                lower_at_bound=draw(st.booleans()),
                upper_at_bound=draw(st.booleans()),
            )
        )
    return tuple(out)


@st.composite
def uncertainties(draw: st.DrawFn, sigma_method: _SigmaMethodOf) -> Uncertainty:
    """Draw a Sigma of the given method or a NoSigma of any reason.

    Args:
        draw (st.DrawFn): Hypothesis draw function.
        sigma_method (_SigmaMethodOf): The method a Sigma carries.

    Returns:
        Uncertainty: Either branch of the union.
    """
    if draw(st.booleans()):
        return Sigma(value=draw(_POSITIVE), method=sigma_method)
    return NoSigma(reason=draw(st.sampled_from(NO_SIGMA_REASONS)))


@st.composite
def profile_traces(draw: st.DrawFn, name: str) -> ProfileTrace:
    """Draw a profile trace with strictly ascending values.

    Args:
        draw (st.DrawFn): Hypothesis draw function.
        name (str): The parameter the trace belongs to.

    Returns:
        ProfileTrace: One to six points.
    """
    values = sorted(draw(st.lists(_FLOATS, min_size=1, max_size=6, unique=True)))
    delta = draw(st.lists(_OFFSET, min_size=len(values), max_size=len(values)))
    return ProfileTrace(name=name, values=tuple(values), delta_chi2=tuple(delta))


@st.composite
def t0_diagnostics(
    draw: st.DrawFn, names: tuple[str, ...], scaling: CovarianceScaling
) -> T0Diagnostics:
    """Draw T0 diagnostics with the given scaling.

    Args:
        draw (st.DrawFn): Hypothesis draw function.
        names (tuple[str, ...]): Names the sandwich covariance may carry.
        scaling (CovarianceScaling): The scaling of the covariance.

    Returns:
        T0Diagnostics: A valid value.
    """
    sandwich = draw(st.one_of(covariances(names), no_covariances()))
    return T0Diagnostics(
        scaling=scaling,
        scaling_rule=draw(st.sampled_from(("absolute_with_sigma_scaled_without", "explicit"))),
        quantile=quantile_family(scaling),
        chi2=draw(st.one_of(st.none(), _OFFSET)),
        s2=draw(st.one_of(st.none(), _OFFSET)),
        chi2_z=draw(st.one_of(st.none(), _FLOATS)),
        dof=draw(st.integers(min_value=-5, max_value=10_000)),
        rank=draw(st.integers(min_value=0, max_value=len(NAMES))),
        condition_number=draw(
            st.one_of(st.none(), st.floats(min_value=1.0, max_value=BOUND, allow_nan=False))
        ),
        rcond=draw(_POSITIVE),
        condition_limit=draw(st.floats(min_value=1.0 + 1e-6, max_value=BOUND, allow_nan=False)),
        sandwich=sandwich,
        at_bound=draw(st.sampled_from(((), names[:1]))),
        excluded=draw(st.sampled_from(((), names[-1:]))),
    )


@st.composite
def profile_diagnostics(draw: st.DrawFn, names: tuple[str, ...]) -> ProfileDiagnostics:
    """Draw T1 diagnostics with a trace for a subset of the names.

    Args:
        draw (st.DrawFn): Hypothesis draw function.
        names (tuple[str, ...]): Names a trace may belong to.

    Returns:
        ProfileDiagnostics: A valid value.
    """
    scaling: CovarianceScaling = draw(st.sampled_from(SCALINGS))
    quantile = quantile_family(scaling)
    dof = draw(st.integers(min_value=-2, max_value=10_000))
    traceless = quantile == "student_t" and dof < 1
    traced = (
        []
        if traceless
        else draw(st.lists(st.sampled_from(names), unique=True, max_size=len(names)))
    )
    least = CHI2_1_95 if traceless else interval_threshold(GATE_LEVELS[1], quantile, dof)
    refits = draw(st.integers(min_value=0, max_value=1000))
    return ProfileDiagnostics(
        scaling=scaling,
        quantile=quantile,
        dof=dof,
        max_threshold=draw(
            st.floats(min_value=least, max_value=max(BOUND, 2 * least), allow_nan=False)
        ),
        traces=tuple([draw(profile_traces(name)) for name in traced]),
        n_refits=refits,
        n_failed_refits=draw(st.integers(min_value=0, max_value=refits)),
    )


@st.composite
def correlated_diagnostics(
    draw: st.DrawFn, names: tuple[str, ...], scaling: CovarianceScaling
) -> CorrelatedNoiseDiagnostics:
    """Draw the diagnostics of a covariance for correlated noise.

    Args:
        draw (st.DrawFn): Hypothesis draw function.
        names (tuple[str, ...]): Names that may be held at a bound.
        scaling (CovarianceScaling): The scaling of the covariance.

    Returns:
        CorrelatedNoiseDiagnostics: A valid value, with none to four correlations.
    """
    correlation = st.floats(min_value=-1.0, max_value=1.0, allow_nan=False)
    return CorrelatedNoiseDiagnostics(
        scaling=scaling,
        quantile=quantile_family(scaling),
        dof=draw(st.integers(min_value=-5, max_value=10_000)),
        estimator=draw(st.sampled_from(("autoregressive", "kernel"))),
        autocorrelation=tuple(draw(st.lists(correlation, max_size=4))),
        at_bound=draw(st.sampled_from(((), names[:1]))),
    )


@st.composite
def bootstrap_diagnostics(
    draw: st.DrawFn, method: UncertaintyMethod, scaling: CovarianceScaling
) -> BootstrapDiagnostics:
    """Draw the diagnostics of one of the three bootstraps.

    Args:
        draw (st.DrawFn): Hypothesis draw function.
        method (UncertaintyMethod): The bootstrap.
        scaling (CovarianceScaling): Where the size of its noise comes from.

    Returns:
        BootstrapDiagnostics: A valid value for the method, two resamples left at least.
    """
    count = draw(st.integers(min_value=2, max_value=10_000))
    block = st.integers(min_value=2, max_value=100)
    return BootstrapDiagnostics(
        scaling=scaling,
        dof=draw(st.integers(min_value=-5, max_value=10_000)),
        n_resamples=count,
        n_failed_resamples=draw(st.integers(min_value=0, max_value=count - 2)),
        seed=draw(st.integers(min_value=0, max_value=2**53 - 1)),
        rescaled=method != "t2b_parametric_bootstrap" and draw(st.booleans()),
        interval_method=draw(st.sampled_from(("percentile", "basic"))),
        block_length=draw(block) if method == "t2b_block_bootstrap" else None,
    )


def _diagnostics_of(
    draw: st.DrawFn, method: UncertaintyMethod, names: tuple[str, ...], scaling: CovarianceScaling
) -> Diagnostics:
    """Draw the diagnostics that fit a method.

    Args:
        draw (st.DrawFn): Hypothesis draw function.
        method (UncertaintyMethod): The method.
        names (tuple[str, ...]): The parameter names.
        scaling (CovarianceScaling): The scaling; a profile draws its own.

    Returns:
        Diagnostics: A valid value.
    """
    match method:
        case "t0_covariance":
            return draw(t0_diagnostics(names, scaling))
        case "t1_profile_likelihood":
            return draw(profile_diagnostics(names))
        case "t0_correlated_noise":
            return draw(correlated_diagnostics(names, scaling))
        case _:
            return draw(bootstrap_diagnostics(method, scaling))


def _open_intervals(
    draw: st.DrawFn, estimate: float, closed: tuple[Interval, ...]
) -> tuple[OpenInterval, ...]:
    """Draw one-sided intervals at levels that have no closed one.

    Args:
        draw (st.DrawFn): Hypothesis draw function.
        estimate (float): The estimate every interval contains.
        closed (tuple[Interval, ...]): The closed intervals of the parameter.

    Returns:
        tuple[OpenInterval, ...]: None to two intervals, levels strictly ascending.
    """
    taken = {interval.level for interval in closed}
    levels = sorted(set(draw(st.lists(_LEVELS, max_size=2))) - taken)
    out: list[OpenInterval] = []
    for level in levels:
        offset, at_bound = draw(_OFFSET), draw(st.booleans())
        out.append(
            OpenInterval(level=level, lower=estimate - offset, at_bound=at_bound)
            if draw(st.booleans())
            else OpenInterval(level=level, upper=estimate + offset, at_bound=at_bound)
        )
    return tuple(out)


@st.composite
def uncertainty_results(draw: st.DrawFn) -> UncertaintyResult:
    """Draw a valid UncertaintyResult of any method.

    Covers every method; a Covariance and every NoCovarianceReason; every NoSigmaReason; Sigma with
    the method its result allows; intervals present and absent; finite floats only.

    Args:
        draw (st.DrawFn): Hypothesis draw function.

    Returns:
        UncertaintyResult: A valid value.
    """
    method = draw(st.sampled_from(METHODS))
    scaling = draw(st.sampled_from(SCALINGS))
    sigma_method = sigma_method_of(method, scaling)
    names = tuple(draw(st.lists(st.sampled_from(NAMES), min_size=1, max_size=4, unique=True)))
    diagnostics = _diagnostics_of(draw, method, names, scaling)
    held = (
        tuple(sorted(set(diagnostics.at_bound)))
        if isinstance(diagnostics, T0Diagnostics | CorrelatedNoiseDiagnostics)
        else ()
    )
    parameters: list[ParameterUncertainty] = []
    for name in names:
        estimate = draw(_FLOATS)
        sigma = NoSigma(reason="at_bound") if name in held else draw(uncertainties(sigma_method))
        closed = draw(intervals_of(estimate))
        profiled = method == "t1_profile_likelihood"
        parameters.append(
            ParameterUncertainty(
                name=name,
                estimate=estimate,
                sigma=sigma,
                intervals=closed,
                conditional_on=held if isinstance(sigma, Sigma) else (),
                open_intervals=_open_intervals(draw, estimate, closed) if profiled else (),
            )
        )
    with_sigma = tuple(p.name for p in parameters if isinstance(p.sigma, Sigma))
    extra: set[VerdictReason] = set()
    if method == "t1_profile_likelihood":
        covariance: Covariance | NoCovariance = draw(no_covariances(t1=True))
    elif with_sigma and draw(st.booleans()):
        covariance = draw(covariances(with_sigma))
    else:
        covariance = draw(no_covariances())
        extra.add(draw(st.sampled_from(("no_covariance", "rank_deficient"))))
    if isinstance(diagnostics, BootstrapDiagnostics) and diagnostics.n_failed_resamples:
        extra.add("bootstrap_refit_failed")
    reasons = draw(st.lists(st.sampled_from(_FREE_REASONS), max_size=3))
    passed: tuple[PositiveCheck, ...] = ()
    if (
        isinstance(diagnostics, T0Diagnostics)
        and diagnostics.scaling == "absolute"
        and diagnostics.chi2_z is not None
    ):
        if abs(diagnostics.chi2_z) > CHI2_Z_LIMIT:
            extra.add("chi2_inconsistent_with_sigma")
        else:
            passed = ("chi2_consistent_with_sigma",)
    return UncertaintyResult(
        method=method,
        parameters=tuple(parameters),
        covariance=covariance,
        diagnostics=diagnostics,
        verdict=Verdict.of([*reasons, *extra], passed),
    )


@st.composite
def parameter_intervals(draw: st.DrawFn, name: str) -> ParameterInterval:
    """Draw one parameter row of an IntervalEstimate, with or without edges.

    Args:
        draw (st.DrawFn): Hypothesis draw function.
        name (str): The parameter name.

    Returns:
        ParameterInterval: Both edges or none, around the estimate.
    """
    estimate = draw(_FLOATS)
    sigma = draw(st.one_of(st.none(), _POSITIVE))
    if draw(st.booleans()):
        return ParameterInterval(name=name, estimate=estimate, sigma=sigma, lower=None, upper=None)
    return ParameterInterval(
        name=name,
        estimate=estimate,
        sigma=sigma,
        lower=estimate - draw(_OFFSET),
        upper=estimate + draw(_OFFSET),
        lower_at_bound=draw(st.booleans()),
        upper_at_bound=draw(st.booleans()),
    )


@st.composite
def interval_estimates(draw: st.DrawFn) -> IntervalEstimate:
    """Draw a valid IntervalEstimate, with a covariance or None.

    Args:
        draw (st.DrawFn): Hypothesis draw function.

    Returns:
        IntervalEstimate: A valid value.
    """
    names = tuple(draw(st.lists(st.sampled_from(NAMES), min_size=1, max_size=4, unique=True)))
    return IntervalEstimate(
        method=draw(st.sampled_from(METHODS)),
        level=draw(_LEVELS),
        parameters=tuple([draw(parameter_intervals(name)) for name in names]),
        covariance=draw(st.one_of(st.none(), covariances(names))),
    )


def example_t0() -> UncertaintyResult:
    """Return a fixed, defensible T0 result with absolute covariance scaling.

    Returns:
        UncertaintyResult: Three parameters, a covariance, Wald intervals at the gate levels
            for the amplitude, and an empty verdict.
    """
    names = ("amplitude", "center", "width")
    covariance = Covariance(
        names=names,
        matrix=((0.04, 0.002, -0.001), (0.002, 0.01, 0.0), (-0.001, 0.0, 0.0225)),
    )
    return UncertaintyResult(
        method="t0_covariance",
        parameters=(
            ParameterUncertainty(
                name="amplitude",
                estimate=10.0,
                sigma=Sigma(value=0.2, method="t0_covariance_absolute"),
                intervals=(
                    Interval(level=GATE_LEVELS[0], lower=9.8, upper=10.2),
                    Interval(level=GATE_LEVELS[1], lower=9.6080072, upper=10.3919928),
                ),
            ),
            ParameterUncertainty(
                name="center",
                estimate=5.0,
                sigma=Sigma(value=0.1, method="t0_covariance_absolute"),
            ),
            ParameterUncertainty(
                name="width",
                estimate=1.5,
                sigma=Sigma(value=0.15, method="t0_covariance_absolute"),
            ),
        ),
        covariance=covariance,
        diagnostics=T0Diagnostics(
            scaling="absolute",
            scaling_rule="absolute_with_sigma_scaled_without",
            quantile="normal",
            chi2=48.2,
            s2=None,
            chi2_z=0.3,
            dof=45,
            rank=3,
            condition_number=12.5,
            rcond=1e-12,
            condition_limit=1e8,
            sandwich=covariance,
        ),
        verdict=Verdict.of((), ("chi2_consistent_with_sigma",)),
    )


def example_t1() -> UncertaintyResult:
    """Return a fixed T1 result with a warning verdict.

    The amplitude has only a trace (its interval is interpolated), the center has stored
    intervals at the gate levels and a trace, and the width profile did not close.

    Returns:
        UncertaintyResult: Three parameters, ``not_a_covariance_method`` and a warning.
    """
    amplitude = ProfileTrace(
        name="amplitude",
        values=(9.0, 9.5, 10.0, 10.5, 11.0),
        delta_chi2=(4.0, 1.0, 0.0, 1.0, 4.0),
    )
    center = ProfileTrace(
        name="center", values=(4.0, 4.5, 5.0, 5.5, 6.0), delta_chi2=(4.0, 1.0, 0.0, 1.0, 4.0)
    )
    return UncertaintyResult(
        method="t1_profile_likelihood",
        parameters=(
            ParameterUncertainty(
                name="amplitude",
                estimate=10.0,
                sigma=Sigma(value=0.5, method="profile_likelihood"),
            ),
            ParameterUncertainty(
                name="center",
                estimate=5.0,
                sigma=Sigma(value=0.5, method="profile_likelihood"),
                intervals=(
                    Interval(level=GATE_LEVELS[0], lower=4.5, upper=5.5),
                    Interval(level=GATE_LEVELS[1], lower=4.0264, upper=5.9736, upper_at_bound=True),
                ),
            ),
            ParameterUncertainty(
                name="width", estimate=1.5, sigma=NoSigma(reason="profile_not_closed")
            ),
        ),
        covariance=NoCovariance(reason="not_a_covariance_method"),
        diagnostics=ProfileDiagnostics(
            scaling="absolute",
            quantile="normal",
            dof=40,
            max_threshold=9.0,
            traces=(amplitude, center),
            n_refits=40,
            n_failed_refits=2,
        ),
        verdict=Verdict.of(("profile_not_closed", "profile_refit_failed")),
    )
