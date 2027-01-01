"""The cases of the coverage gate: data, truth, bounds and starts.

Cases and regimes:

| Case | Regime | Components | Stream |
|---|---|---|---|
| G1 to G8 | bands, G3 and G7 warn | the scenarios of `spectrafit.synthetic.scenarios` | 1 to 8 |
| E1 | bands | linear background, arctan step, Gaussian pre-edge | 9 |
| Q1 | bands | quadratic bowl (vertex inside the axis), Lorentzian | 10 |
| T1 | bands | E1 curve fitted as a "measured" template; Gaussian noise H / 55 | 11 |
| E2 | bands | linear background, rising erfc edge (amplitude -100), Gaussian pre-edge | 12 |
| V1 | bands | pseudo-Voigt (Lorentzian fraction 0.4), constant background | 13 |
| V2 | bands | true Voigt (sigma 2, gamma 1.5), constant background | 14 |
| S1 | bands | E1 with a tanh edge (sigma 2) in place of the arctangent edge | 40 |
| S2 | bands | generalised logistic (shape 1.5) on a constant, axis [-50, 50] | 41 |
| S3 | bands | Tauc edge (gap 4, exponent 2) on a constant, axis [0, 10] | 42 |
| X1 | bands | double-exponential decay (100, 0.15; 40, 0.03), constant background | 50 |
| X2 | bands | KWW decay (100, tau 20, beta 0.6), constant background | 51 |
| X3 | bands | power-law background (2000, offset 10, shape 1), Gaussian peak | 52 |
| X4 | bands | exponential over a line (0.03, 0.01, 0.001), constant background | 53 |
| P1 | bands | Pearson VII (HWHM 3, m 2), constant background | 20 |
| P2 | bands | split Pearson VII (HWHM 2.5 / 4, m 1.5 / 3), constant background | 21 |
| P3 | bands | Moffat (sigma 4, beta 1.5), constant background | 22 |
| P4 | bands | Student's t (sigma 3, nu 2), constant background | 23 |
| P5 | bands | log-normal (centre 50, ln-width 0.08), constant background | 24 |
| P6 | bands | split Gaussian (sigma 2.5 / 5), constant background | 25 |
| P7 | bands | skewed Gaussian (60 at the centre, sigma 5, skew 3), constant background | 26 |
| P8 | bands | exp. modified Gaussian (area 700, sigma 2, rate 0.4), constant background | 27 |
| N1 | bands | MGH09 rational (amplitude 100), axis [0, 20] | 60 |
| N2 | bands | rational quadratic over quadratic (a3 = b3 = 0 fixed), axis [0, 20] | 61 |
| N3 | bands | power saturation (rate 0.3) on a constant, axis [0, 20] | 62 |
| N4 | bands | saturating exponential (rate 0.3) on a constant, axis [0, 20] | 63 |
| R1 | bands | Fano resonance (continuum 20, gamma 3, q 2), no background | 30 |
| R2 | bands | Breit-Wigner-Fano (continuum 20, sigma 6, q -2), no background | 31 |
| R3 | bands | Doniach-Sunjic (sigma 2, gamma 0.15), constant background | 32 |
| R4 | bands | damped oscillator band (centre 50, sigma 6), constant background | 33 |
| R5 | bands | asymmetric band (sigma 4, k 0.5), constant background | 34 |
| R6 | bands | Cauchy dispersion on 400 to 1000 nm, Gaussian noise 1e-4 | 35 |
| L1 | bands | G1 data and starts of its own, fitted with the solver ``lm`` | 15 |
| M1 | bands | template ``alpha_iron_sextet`` on [-8, 8] mm/s, noise 900 | 70 |
| M2 | bands | template ``cu_k_alpha`` on [8000, 8080] eV, level 10, noise 5 | 71 |
| M3 | bands | template ``cu_k_edge`` on [8940, 9040] eV, noise 0.005 | 72 |
| M4 | bands | template ``fe57_doublet`` on [-4, 4] mm/s, noise 500 | 73 |
| M5 | bands | template ``rixs_loss_cut`` on [-1, 4] eV, noise 1 | 74 |
| M6 | bands | template ``ti_2p_oxide`` on [450, 475] eV, noise 0.01 | 75 |
| H1 | bands | G5 (Poisson counts) on 1601 points, for the HC0 error | 76 |
| H2 | bands | G6 (variance grows with the signal) on 1601 points, for the HC0 error | 77 |
| D1 | warn | two Gaussians at one centre | 101 |
| D2 | warn | G1 plus a Gaussian at x = 300 on [0, 100] | 102 |
| D3 | warn | quadratic with curvature 0 plus a Gaussian | 103 |
| D4 | warn | G1 data, ``max_iterations = 1``, start +-20 % | 104 |
| D5 | warn | G1 data whose stated sigma is half the true one (absolute row only) | 105 |
| D6 | warn | G1 plus a Gaussian a hundredth of the noise high, amplitude bounded at 0 | 106 |
| D7 | warn | two Gaussians 0.8 apart, each of width 4 | 107 |
| D8 | warn | the G1 curve on a clock axis, [0, 100] after 1e13 | 108 |
| D9 | warn | saturating exponential (rate 8) seen from x = 1 on; profile row only | 109 |

G3 and G7 keep their scenarios and streams and are judged as cases that must warn: the shoulder of
G3 is too weak and the noise of G7 is correlated, so no Wald interval of independent noise can meet
the bands there. Their band figures are still reported, as diagnostics (`GateCase.reports_bands`).

Starts come from the stream ``1000 + stream`` of `replicate_seed` (see `StartRule`): one
normal ``z`` per free parameter in model order; a fixed parameter (only N2 has any) keeps its
truth. Amplitudes, widths and background parameters start at ``truth * (1 + 0.05 z)``; the
centre of a peak at ``truth + 0.1 sigma z`` with its own true width; every start is clipped
into its bounds. D4 starts every parameter, centres too, at ``truth * (1 + 0.20 z)`` (a +-20 %
start); its `StartRule` records that as a centre scale. A quadratic vertex is a background
parameter, so it follows the relative rule. The width that scales a centre's draw is
`centre_width`: ``sigma`` of a peak, step or resonance, ``gamma`` of a Fano resonance, the mean
of the two side widths of a split peak, and ``center * sigma`` for a log-normal, whose
``sigma`` is a width in ``ln x``; the asymmetry parameter of a resonance follows the relative
rule. The S/N of a component's parameters is its amplitude over the noise at its centre for the
kinds of `CENTRED_KINDS`; the exponentially modified Gaussian, whose amplitude is an area, and
the resonances take the case's S/N. Import the names from `spectrafit.synthetic.gate`.
"""

import math
from functools import cache
from typing import Final, Literal, Self, assert_never

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, TypeAdapter, model_validator

from spectrafit.errors import SpectraFitError
from spectrafit.fitting import FitData, FitRequest, FitSettings
from spectrafit.fitting.types import DEFAULT_CONVERGENCE_TOLERANCE, Solver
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
    component_parameters,
    free_parameter_names,
)
from spectrafit.model.templates.library import resolve_template
from spectrafit.synthetic.generate import generate, truth_of
from spectrafit.synthetic.scenarios import (
    BASE_SEED,
    SCENARIO_NAMES,
    replicate_seed,
    scenario_spec,
)
from spectrafit.synthetic.spec import (
    AxisGrid,
    GaussianNoise,
    Noise,
    ParameterTruth,
    SyntheticSignal,
    SyntheticSpec,
)
from spectrafit.synthetic.template import fit_template, peak_part

type SignalKind = Literal[
    "non_stationary_endpoint",
    "engine_not_converged",
    "no_covariance",
    "no_sigma",
    "ill_conditioned",
    "rank_deficient",
    "parameter_at_bound",
    "chi2_inconsistent_with_sigma",
    "profile_not_closed",
    "profile_refit_failed",
    "component_not_significant",
    "component_not_required",
    "stationarity_not_checked",
    "vertex_undefined",
    "bootstrap_refit_failed",
    "derivative_unresolved",
    "correlated_residuals",
    "shifted_estimates",
    "stopped_on_plateau",
    "parameter_poorly_determined",
]
"""A warning or typed reason a method gives: its own reason names plus the gate's.

Every T0 verdict reason (``VerdictReason``) is a kind of the same name, and
``correlated_residuals`` is the warning about correlated residuals and ``stopped_on_plateau`` the
one about a fit that stopped where a free parameter no longer changes the curve.
``parameter_poorly_determined`` is the engine's: 100 fits per row of each bands case gave
none, so it hides no silent wrong minimum there.
The findings of the identifiability lint are no kinds: they are predictions,
and ``likely_correlated`` stands on every fit of T1, which is
well-conditioned, so counting it would call each wrong minimum there signalled."""

type Scaling = Literal["absolute", "scaled"]
"""Whether the fit gets the true per-point sigma (absolute) or none (scaled covariance)."""

type Regime = Literal["bands", "warn"]
"""A case is judged against the coverage bands or against warning-firing."""

type CaseName = Literal[
    "G1",
    "G2",
    "G3",
    "G4",
    "G5",
    "G6",
    "G7",
    "G8",
    "E1",
    "Q1",
    "T1",
    "E2",
    "V1",
    "V2",
    "S1",
    "S2",
    "S3",
    "X1",
    "X2",
    "X3",
    "X4",
    "P1",
    "P2",
    "P3",
    "P4",
    "P5",
    "P6",
    "P7",
    "P8",
    "N1",
    "N2",
    "N3",
    "N4",
    "R1",
    "R2",
    "R3",
    "R4",
    "R5",
    "R6",
    "L1",
    "M1",
    "M2",
    "M3",
    "M4",
    "M5",
    "M6",
    "H1",
    "H2",
    "D1",
    "D2",
    "D3",
    "D4",
    "D5",
    "D6",
    "D7",
    "D8",
    "D9",
]
"""A gate case."""


CENTRED_KINDS: Final = (
    GaussianPeak,
    LorentzianPeak,
    ArctanStep,
    ErfcStep,
    PseudoVoigtPeak,
    TrueVoigtPeak,
    TanhStep,
    Pearson7Peak,
    SplitPearson7Peak,
    MoffatPeak,
    StudentsTPeak,
    LogNormalPeak,
    SplitGaussianPeak,
    SkewedGaussianPeak,
)
"""Component classes with a ``center`` at which ``amplitude`` is the value: the S/N of their
parameters is ``|amplitude|`` over the noise there."""


_SIGMA_WIDTH_KINDS: Final = (
    GaussianPeak,
    LorentzianPeak,
    ArctanStep,
    ErfcStep,
    PseudoVoigtPeak,
    TrueVoigtPeak,
    Pearson7Peak,
    MoffatPeak,
    StudentsTPeak,
    SkewedGaussianPeak,
    ExpGaussianPeak,
    TanhStep,
    BreitWignerFano,
    DoniachSunjicPeak,
    HarmonicOscillatorBand,
    AsymmetricBand,
)
"""Component classes whose ``sigma`` is an axis width."""


def centre_width(component: ComponentModel) -> float | None:
    """Give the true axis width that scales the start draw of a component's centre.

    Args:
        component (ComponentModel): A component of a truth model.

    Returns:
        float | None: ``sigma`` of a peak, step or resonance (an exponentially modified
            Gaussian's Gaussian part included), ``gamma`` of a Fano resonance, the mean of
            ``sigma_l`` and ``sigma_r`` of a split peak, ``center * sigma`` of a log-normal (its
            width in ``ln x`` taken to the axis at the centre); None for a background and the
            Cauchy dispersion curve.
    """
    if isinstance(component, SplitPearson7Peak | SplitGaussianPeak):
        return (component.sigma_l.value + component.sigma_r.value) / 2.0
    if isinstance(component, LogNormalPeak):
        return component.center.value * component.sigma.value
    if isinstance(component, FanoResonance):
        return component.gamma.value
    if isinstance(component, _SIGMA_WIDTH_KINDS):
        return component.sigma.value
    return None


_START_REL: Final = 0.05
_CENTRE_REL: Final = 0.1
_START_STREAM: Final = 1000
_E1_REPLICATE_OF_T1: Final = 0
_T1_SNR: Final = 55.0


_SETTINGS: Final[TypeAdapter[FitSettings]] = TypeAdapter(FitSettings)


class GateError(SpectraFitError, ValueError):
    """The gate cannot run as asked: an argument or a method row is not valid."""


class StartRule(BaseModel):
    """How a case draws the start of each replicate and what the solver is given.

    One standard normal ``z`` is drawn per free parameter in model order from the stream
    ``stream`` of `replicate_seed`; a fixed parameter keeps its true value and draws nothing.
    An amplitude, width or background parameter starts at ``truth * (1 + rel_scale * z)``; the
    centre of a peak at ``truth + center_scale * centre_width(component) * z``. A quadratic
    vertex is a background parameter. Components draw independently of each other.

    Attributes:
        stream (int): The stream passed to `replicate_seed` for the start draws.
        rel_scale (float): Relative spread of amplitudes, widths and background parameters.
        center_scale (float): Spread of a peak centre in units of the component's true width.
        clip_to_bounds (bool): Clip every start into its bounds.
        max_iterations (int): Solver iteration limit.
        tolerance (float): Solver tolerance; the default every fit ships with, so
            the gate judges the numbers a user gets.
        solver (Solver): Solver name.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    stream: int = Field(ge=1)
    rel_scale: float = Field(default=_START_REL, ge=0.0, allow_inf_nan=False)
    center_scale: float = Field(default=_CENTRE_REL, ge=0.0, allow_inf_nan=False)
    clip_to_bounds: bool = True
    max_iterations: int = Field(default=200, ge=1)
    tolerance: float = Field(default=DEFAULT_CONVERGENCE_TOLERANCE, ge=0.0, allow_inf_nan=False)
    solver: Solver = "trf"


class SignalFloor(BaseModel):
    """A signal kind that a warn row must show at least often enough.

    The criterion passes when ``count(kind) >= floor_count``, where ``floor_count`` is the
    largest ``k`` with ``P(X < k) <= alpha`` for ``X ~ Binomial(n_judged, reference_rate)``.
    Unchanged behaviour then fails with probability at most ``alpha`` at any ``n_judged``,
    and a mutant that drives the kind to 0 fails whenever ``floor_count >= 1``.

    Attributes:
        kind (SignalKind): The signal.
        reference_rate (float): The rate measured at the reference run; in (0, 1].
        alpha (float): Tolerated false-red probability; in (0, 1).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: SignalKind
    reference_rate: float = Field(gt=0.0, le=1.0)
    alpha: float = Field(default=1e-4, gt=0.0, lt=1.0)


def floor_count(n: int, rate: float, alpha: float) -> int:
    """Return the largest ``k`` with ``P(X < k) <= alpha`` for ``X ~ Binomial(n, rate)``.

    The probabilities are summed exactly from log-gamma terms; nothing needs scipy.

    Args:
        n (int): Number of judged replicates, not negative.
        rate (float): Reference rate, in (0, 1].
        alpha (float): Tolerated probability of falling below the floor.

    Returns:
        int: The floor, from 0 to ``n``; 0 when ``n`` is too small to judge the kind.
    """
    if n <= 0:
        return 0
    if rate >= 1.0:
        return n
    log_p, log_q = math.log(rate), math.log1p(-rate)
    log_n = math.lgamma(n + 1)
    below = 0.0
    for k in range(1, n + 1):
        j = k - 1
        below += math.exp(
            log_n - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * log_p + (n - j) * log_q
        )
        if below > alpha:
            return j
    return n


class GateCase(BaseModel):
    """One case.

    Attributes:
        name (CaseName): The case id.
        regime (Regime): Bands or warn.
        stream (int): Seed stream of its data.
        scaled_applicable (bool): The noise is homoscedastic, so the scaled row is meaningful.
        snr (PositiveFloat): S/N of the largest peak; the relative-bias limit needs above 50.
        conditional_dchi2 (float | None): Judge only replicates whose endpoint chi2 exceeds
            the reference chi2 by more than this; None judges all.
        signal_floors (tuple[SignalFloor, ...]): Per-kind floors of a warn row.
        start (StartRule): How starts are drawn and what the solver is given.
        reports_bands (bool): A warn case whose band figures are reported as diagnostics, and
            whose silent wrong minima still decide (G3, G7).
        stated_sigma (PositiveFloat): The sigma the fit is given over the true one; only D5
            states a wrong one.
        template (str | None): The shipped template whose model the case fits.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: CaseName
    regime: Regime
    stream: int = Field(ge=1)
    scaled_applicable: bool
    snr: PositiveFloat = Field(allow_inf_nan=False)
    conditional_dchi2: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    signal_floors: tuple[SignalFloor, ...] = ()
    start: StartRule
    reports_bands: bool = False
    stated_sigma: PositiveFloat = Field(default=1.0, allow_inf_nan=False)
    template: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _warn_only(self) -> Self:
        """Allow floors, a condition, reported bands and a wrong sigma on warn rows only.

        Returns:
            Self: The unchanged case.

        Raises:
            ValueError: A bands case carries what belongs to warn rows.
        """
        if self.regime == "bands" and (self.signal_floors or self.conditional_dchi2 is not None):
            message = f"{self.name} is a bands case: floors and a condition belong to warn rows"
            raise ValueError(message)
        if self.regime == "bands" and (self.reports_bands or self.stated_sigma != 1.0):
            message = f"{self.name} is a bands case: it judges its bands with the true sigma"
            raise ValueError(message)
        return self


_D1_FLOORS: Final = (
    SignalFloor(kind="non_stationary_endpoint", reference_rate=7 / 500),
    SignalFloor(kind="engine_not_converged", reference_rate=3 / 500),
    SignalFloor(kind="no_sigma", reference_rate=9 / 500),
    SignalFloor(kind="rank_deficient", reference_rate=1 / 500),
    SignalFloor(kind="parameter_at_bound", reference_rate=8 / 500),
    SignalFloor(kind="component_not_significant", reference_rate=401 / 500),
    SignalFloor(kind="component_not_required", reference_rate=0.998),
)
"""Reference rates of the warn floors (this and the D2 to D4 tuples): count over judged replicates.

Measured at N = 500; where the absolute and the scaled row differ, the lower rate is taken. D4
judges the 338 replicates with a chi2 excess above 1, the others all 500. The rates are regression
guards of the signals and are measured again when the method rows or the signals they read change.

The rate 0.998 is a chosen benchmark, not a measured share: a rate of 1 allows no miss at any N. The
rate of ``vertex_undefined`` on D3 stays below 1 for the same reason, since a flat bowl passes the
99.9 % test in one fit of a thousand by construction. A small rate can round to a count of 0 at
N = 500 (`floor_count`) and then only records what was measured.
"""
_D2_FLOORS: Final = (
    SignalFloor(kind="no_sigma", reference_rate=1.0),
    SignalFloor(kind="rank_deficient", reference_rate=1.0),
    SignalFloor(kind="component_not_required", reference_rate=1.0),
    SignalFloor(kind="stopped_on_plateau", reference_rate=0.998),
)
_D3_FLOORS: Final = (
    SignalFloor(kind="non_stationary_endpoint", reference_rate=31 / 500),
    SignalFloor(kind="engine_not_converged", reference_rate=35 / 500),
    SignalFloor(kind="vertex_undefined", reference_rate=499 / 500),
    SignalFloor(kind="parameter_poorly_determined", reference_rate=0.998),
)
_D4_FLOORS: Final = (
    SignalFloor(kind="non_stationary_endpoint", reference_rate=338 / 338),
    SignalFloor(kind="engine_not_converged", reference_rate=338 / 338),
    SignalFloor(kind="component_not_required", reference_rate=91 / 338),
)
_G3_FLOORS: Final = (SignalFloor(kind="shifted_estimates", reference_rate=0.998),)
"""G3's floor: a chosen benchmark, since a rate of 1 allows no miss at any N.

All 2000 fits of both rows carried the warning at base seed 20261107 (linux-x86_64)."""
_G7_FLOORS: Final = (SignalFloor(kind="correlated_residuals", reference_rate=0.998),)
"""G7's floor: a chosen benchmark, since a rate of 1 allows no miss at any N.

The lag-1 autocorrelation 0.5 lies ten standard errors from 0 on 401 points, so the true rate is
nearly 1; 100 of 100 fits carried the warning (both rows, linux-x86_64)."""
_D5_FLOORS: Final = (SignalFloor(kind="chi2_inconsistent_with_sigma", reference_rate=1.0),)
"""The floors of D5 to D7 are benchmarks chosen from 150 fits (D5) and 300 fits (D6, D7) per row
(linux-x86_64).

A sigma stated at half its value puts chi2 near four times the degrees of freedom, so D5 warns
always (150 of 150). The others lie about three standard errors below the measured share, because
so few fits do not fix a rate: D6 ``parameter_at_bound`` 37, ``component_not_required`` 300; D7
``ill_conditioned`` 56."""
_D6_FLOORS: Final = (
    SignalFloor(kind="parameter_at_bound", reference_rate=0.06),
    SignalFloor(kind="component_not_required", reference_rate=0.99),
)
_D7_FLOORS: Final = (SignalFloor(kind="ill_conditioned", reference_rate=0.1),)
_D8_FLOORS: Final = (
    SignalFloor(kind="no_covariance", reference_rate=498 / 500),
    SignalFloor(kind="stationarity_not_checked", reference_rate=0.998),
    SignalFloor(kind="derivative_unresolved", reference_rate=0.998),
)
_D9_FLOORS: Final = (
    SignalFloor(kind="profile_not_closed", reference_rate=483 / 500),
    SignalFloor(kind="profile_refit_failed", reference_rate=286 / 500),
)
"""The floors of D8 and D9, measured at N = 500 on linux-x86_64.

Each is the lowest count over base seeds 20261107 and 20271107. D8, both rows: ``no_covariance``
499 and 498; ``stationarity_not_checked`` and ``derivative_unresolved`` 500 of 500 in all four
runs, so they get the benchmark 0.998. D9: ``profile_not_closed`` 491 and 483, where the
rest drew noise that bends the first points and so closes the interval; ``profile_refit_failed``
295 and 286. The second seed was run on the absolute row only for D9."""
_D4_START: Final = StartRule(
    stream=_START_STREAM + 104, rel_scale=0.2, center_scale=2.5, max_iterations=1
)
"""D4 starts each parameter at ``truth * (1 + 0.2 z)``: centre scale 2.5 for its Gaussian."""


def _bands(  # noqa: PLR0913  # one keyword per field a bands case can set
    name: CaseName,
    stream: int,
    snr: float,
    *,
    scaled: bool = True,
    solver: Solver = "trf",
    template: str | None = None,
) -> GateCase:
    """Build a bands case.

    Args:
        name (CaseName): The case id.
        stream (int): Its data stream.
        snr (float): S/N of the largest peak.
        scaled (bool): Whether the scaled row applies.
        solver (Solver): The solver of its fits.
        template (str | None): The shipped template it fits.

    Returns:
        GateCase: The case.
    """
    return GateCase(
        name=name,
        regime="bands",
        stream=stream,
        scaled_applicable=scaled,
        snr=snr,
        start=StartRule(stream=_START_STREAM + stream, solver=solver),
        template=template,
    )


def _must_warn(
    name: CaseName, stream: int, snr: float, floors: tuple[SignalFloor, ...] = ()
) -> GateCase:
    """Build a scenario that must warn and still reports its band figures (G3, G7).

    Args:
        name (CaseName): The case id.
        stream (int): Its data stream.
        snr (float): S/N of the largest peak.
        floors (tuple[SignalFloor, ...]): Per-kind floors.

    Returns:
        GateCase: The case.
    """
    return GateCase(
        name=name,
        regime="warn",
        stream=stream,
        scaled_applicable=True,
        snr=snr,
        signal_floors=floors,
        start=StartRule(stream=_START_STREAM + stream),
        reports_bands=True,
    )


def _warn(
    name: CaseName,
    stream: int,
    *,
    dchi2: float | None = None,
    floors: tuple[SignalFloor, ...] = (),
    start: StartRule | None = None,
) -> GateCase:
    """Build a warn case on S/N 100 data.

    Args:
        name (CaseName): The case id.
        stream (int): Its data stream.
        dchi2 (float | None): The conditional chi2 excess, or None.
        floors (tuple[SignalFloor, ...]): Per-kind floors.
        start (StartRule | None): The start rule; None for the defaults.

    Returns:
        GateCase: The case.
    """
    return GateCase(
        name=name,
        regime="warn",
        start=start if start is not None else StartRule(stream=_START_STREAM + stream),
        stream=stream,
        scaled_applicable=True,
        snr=100.0,
        conditional_dchi2=dchi2,
        signal_floors=floors,
    )


CASES: Final[tuple[GateCase, ...]] = (
    _bands("G1", 1, 100.0),
    _bands("G2", 2, 80.0),
    _must_warn("G3", 3, 200.0, _G3_FLOORS),
    _bands("G4", 4, 50.0),
    _bands("G5", 5, 4.0, scaled=False),
    _bands("G6", 6, 42.0, scaled=False),
    _must_warn("G7", 7, 100.0, _G7_FLOORS),
    _bands("G8", 8, 100.0),
    _bands("E1", 9, 100.0),
    _bands("Q1", 10, 80.0),
    _bands("T1", 11, _T1_SNR),
    _bands("E2", 12, 100.0),
    _bands("V1", 13, 100.0),
    _bands("V2", 14, 100.0),
    _bands("S1", 40, 100.0),
    _bands("S2", 41, 100.0),
    _bands("S3", 42, 100.0),
    _bands("X1", 50, 140.0),
    _bands("X2", 51, 100.0),
    _bands("X3", 52, 100.0),
    _bands("X4", 53, 100.0),
    _bands("P1", 20, 100.0),
    _bands("P2", 21, 100.0),
    _bands("P3", 22, 100.0),
    _bands("P4", 23, 100.0),
    _bands("P5", 24, 100.0),
    _bands("P6", 25, 100.0),
    _bands("P7", 26, 98.9),
    _bands("P8", 27, 101.7),
    _bands("N1", 60, 100.0),
    _bands("N2", 61, 100.0),
    _bands("N3", 62, 100.0),
    _bands("N4", 63, 100.0),
    _bands("R1", 30, 100.0),
    _bands("R2", 31, 100.0),
    _bands("R3", 32, 100.0),
    _bands("R4", 33, 100.0),
    _bands("R5", 34, 100.0),
    _bands("R6", 35, 100.0),
    _bands("L1", 15, 100.0, solver="lm"),
    _bands("M1", 70, 100.0, template="alpha_iron_sextet"),
    _bands("M2", 71, 100.0, template="cu_k_alpha"),
    _bands("M3", 72, 100.0, template="cu_k_edge"),
    _bands("M4", 73, 100.0, template="fe57_doublet"),
    _bands("M5", 74, 100.0, template="rixs_loss_cut"),
    _bands("M6", 75, 100.0, template="ti_2p_oxide"),
    _bands("H1", 76, 4.0, scaled=False),
    _bands("H2", 77, 42.0, scaled=False),
    _warn("D1", 101, floors=_D1_FLOORS),
    _warn("D2", 102, floors=_D2_FLOORS),
    _warn("D3", 103, floors=_D3_FLOORS),
    _warn("D4", 104, dchi2=1.0, floors=_D4_FLOORS, start=_D4_START),
    GateCase(
        name="D5",
        regime="warn",
        stream=105,
        scaled_applicable=False,
        snr=100.0,
        signal_floors=_D5_FLOORS,
        start=StartRule(stream=_START_STREAM + 105),
        stated_sigma=0.5,
    ),
    _warn("D6", 106, floors=_D6_FLOORS),
    _warn("D7", 107, floors=_D7_FLOORS),
    _warn("D8", 108, floors=_D8_FLOORS),
    _warn("D9", 109, floors=_D9_FLOORS),
)
"""Every case of the gate, in report order."""

_CASE_BY_NAME: Final[dict[CaseName, GateCase]] = {c.name: c for c in CASES}


def _peak[P: (GaussianPeak, LorentzianPeak)](
    kind: type[P], cid: str, amplitude: float, center: float, sigma: float
) -> P:
    """Build a peak with amplitude >= 0 and a width bound of 0.1.

    Args:
        kind (type[P]): `GaussianPeak` or `LorentzianPeak`.
        cid (str): Component id.
        amplitude (float): True amplitude.
        center (float): True centre.
        sigma (float): True width.

    Returns:
        P: The peak.
    """
    return kind(
        id=cid,
        amplitude=ParameterSpec(value=amplitude, min=0.0),
        center=ParameterSpec(value=center),
        sigma=ParameterSpec(value=sigma, min=0.1),
    )


type CaseInputs = tuple[AxisGrid, FitModel, Noise]
"""Axis, truth model with bounds, and noise of a case."""


@cache
def _template_model() -> FitModel:
    """Return theta*: the E1 curve of replicate 0 fitted as a "measured" spectrum.

    Always built from `BASE_SEED`, so the template is one fixed model for every run.

    Returns:
        FitModel: The E1 model with the fitted values.
    """
    model = _case_inputs("E1")[1]
    signal = generate(case_spec("E1", _E1_REPLICATE_OF_T1, base_seed=BASE_SEED))
    return fit_template(np.asarray(signal.axis), np.asarray(signal.values), model)


@cache
def _t1_noise() -> Noise:
    """Return the Gaussian noise of T1: ``H / 55``, H the height of the template's peaks.

    The edge is not a peak, so H is the pre-edge peak alone. S/N 55 puts the
    peak clearly above the strict relative-bias threshold of 50; at exactly 50 the rule would hang
    on the last bits of H.

    Returns:
        Noise: ``GaussianNoise(sigma = H / 55)``.
    """
    axis, _, _ = _case_inputs("E1")
    peaks = peak_part(_template_model())
    clean = generate(
        SyntheticSpec(
            axis=axis, model=peaks, noise=GaussianNoise(sigma=1.0), seed=0, value_unit="a.u."
        )
    )
    return GaussianNoise(sigma=float(np.abs(clean.clean).max()) / _T1_SNR)


type CorePeakCase = Literal["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"]
"""A case that brings one of the core peak kinds."""

type ResonanceCase = Literal["R1", "R2", "R3", "R4", "R5", "R6"]
"""A case that brings one of the resonance kinds."""

type DegenerateCase = Literal["D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8", "D9"]
"""A case built so that its fits must warn."""

type TemplateCase = Literal["M1", "M2", "M3", "M4", "M5", "M6"]
"""A case that fits one of the shipped templates."""

type LineShapeCase = (
    Literal["E2", "V1", "V2", "S1", "S2", "S3", "X1", "X2", "X3", "X4", "N1", "N2", "N3", "N4"]
    | CorePeakCase
    | ResonanceCase
)
"""A case that brings a line shape of core's kernels: an edge, a Voigt shape, a decay, a core peak
kind, a NIST StRD test function or a resonance."""


def _shape(value: float, low: float) -> ParameterSpec:
    """Build a shape or width parameter bounded from below.

    Args:
        value (float): True value.
        low (float): Lower bound.

    Returns:
        ParameterSpec: The spec.
    """
    return ParameterSpec(value=value, min=low)


def _core_peak(case: CorePeakCase) -> ComponentModel:
    """Return the one peak of a case that brings a core peak kind, centre 50, on the G1 axis.

    Each peak is about 100 high on the constant background of G1 (noise 1), wide against the
    axis step (0.25) and narrow against the axis, with shape parameters in the regime where
    the data fix them: heavy but finite tails (Pearson VII, Moffat, Student's t), sides
    differing by a factor 1.6 to 2 (split kinds), a skew of 3 and a tail of 1.25 Gaussian
    widths. Amplitudes are bounded at 0, widths at 0.1 (log-width 0.001), tail exponents at
    the integrable limit 0.5 (Student's t at 0.1), the tail rate at 0.

    Args:
        case (CorePeakCase): The case.

    Returns:
        ComponentModel: The peak with its true values and bounds.
    """
    height = ParameterSpec(value=100.0, min=0.0)
    centre = ParameterSpec(value=50.0)
    peak: ComponentModel
    match case:
        case "P1":
            peak = Pearson7Peak(
                id="p7", amplitude=height, center=centre, sigma=_shape(3.0, 0.1), m=_shape(2.0, 0.5)
            )
        case "P2":
            peak = SplitPearson7Peak(
                id="sp7",
                amplitude=height,
                center=centre,
                sigma_l=_shape(2.5, 0.1),
                sigma_r=_shape(4.0, 0.1),
                m_l=_shape(1.5, 0.5),
                m_r=_shape(3.0, 0.5),
            )
        case "P3":
            peak = MoffatPeak(
                id="mo",
                amplitude=height,
                center=centre,
                sigma=_shape(4.0, 0.1),
                beta=_shape(1.5, 0.5),
            )
        case "P4":
            peak = StudentsTPeak(
                id="st",
                amplitude=height,
                center=centre,
                sigma=_shape(3.0, 0.1),
                nu=_shape(2.0, 0.1),
            )
        case "P5":
            peak = LogNormalPeak(
                id="ln", amplitude=height, center=centre, sigma=_shape(0.08, 0.001)
            )
        case "P6":
            peak = SplitGaussianPeak(
                id="sg",
                amplitude=height,
                center=centre,
                sigma_l=_shape(2.5, 0.1),
                sigma_r=_shape(5.0, 0.1),
            )
        case "P7":
            peak = SkewedGaussianPeak(
                id="sk",
                amplitude=ParameterSpec(value=60.0, min=0.0),
                center=centre,
                sigma=_shape(5.0, 0.1),
                gamma=ParameterSpec(value=3.0),
            )
        case "P8":
            peak = ExpGaussianPeak(
                id="emg",
                amplitude=ParameterSpec(value=700.0, min=0.0),
                center=centre,
                sigma=_shape(2.0, 0.1),
                gamma=_shape(0.4, 0.0),
            )
        case _:
            assert_never(case)
    return peak


def _line_shape_model(case: Literal["E2", "V1", "V2"] | CorePeakCase) -> FitModel:
    """Return the truth model of a case with an erfc edge, a Voigt shape or a core peak kind.

    E2 is E1 with the arctangent edge replaced by an erfc edge of the same rise: an erfc step
    falls from its amplitude to 0, so the edge is an amplitude of -100 on a linear background
    whose intercept is 100 higher. V1 and V2 put one pseudo-Voigt or true Voigt peak of height
    100 on the constant background of G1; P1 to P8 put the peak of `_core_peak` there.

    Args:
        case (Literal['E2', 'V1', 'V2'] | CorePeakCase): The case.

    Returns:
        FitModel: The model with its true values and bounds.
    """
    match case:
        case "E2":
            components: tuple[ComponentModel, ...] = (
                LinearBackground(
                    id="bg", slope=ParameterSpec(value=0.1), intercept=ParameterSpec(value=105.0)
                ),
                ErfcStep(
                    id="edge",
                    amplitude=ParameterSpec(value=-100.0),
                    center=ParameterSpec(value=50.0),
                    sigma=ParameterSpec(value=2.0, min=0.1),
                ),
                _peak(GaussianPeak, "pre", 60.0, 30.0, 1.5),
            )
        case "V1":
            components = (
                _constant(),
                PseudoVoigtPeak(
                    id="pv",
                    amplitude=ParameterSpec(value=100.0, min=0.0),
                    center=ParameterSpec(value=50.0),
                    sigma=ParameterSpec(value=3.0, min=0.1),
                    fraction=ParameterSpec(value=0.4, min=0.0, max=1.0),
                ),
            )
        case "V2":
            components = (
                _constant(),
                TrueVoigtPeak(
                    id="v",
                    amplitude=ParameterSpec(value=100.0, min=0.0),
                    center=ParameterSpec(value=50.0),
                    sigma=ParameterSpec(value=2.0, min=0.1),
                    gamma=ParameterSpec(value=1.5, min=0.0),
                ),
            )
        case "P1" | "P2" | "P3" | "P4" | "P5" | "P6" | "P7" | "P8":
            components = (_constant(), _core_peak(case))
        case _:
            assert_never(case)
    return FitModel(components=components)


def _decay_model(case: Literal["X1", "X2", "X3", "X4"]) -> FitModel:
    """Return the truth model of a case that brings a decay or power-law kind of core.

    The time origin of a decay is the first axis point, so its height there is its S/N on
    unit noise: 140 for X1 (``A1 + A2``), 100 for X2. The truths were fixed from the
    linearised covariance of the oracle Jacobian before any gate run: every relative standard
    deviation lies below 0.1 (the largest: the X2 constant 0.097, the X1 slow rate 0.051, the
    X4 rate 0.037).
    X1 rates 0.15 and 0.03 are five apart, so the two terms are identified (largest
    correlation 0.95); a constant of 5 sits under both decays. X3 puts the G1 Gaussian on an
    ``offset + x`` power law falling from 200 to 18 over the axis; the bounds keep every
    start inside the kernel's domain (``offset + x > 0``, ``shape`` away from 0). X4 is the
    Chwirut form scaled to the axis: 100 at the origin, 0.45 at its end, on a constant of 5;
    ``lin_const > 0`` and ``lin_slope >= 0`` keep the root of the denominator off the axis.

    Args:
        case (Literal['X1', 'X2', 'X3', 'X4']): The case.

    Returns:
        FitModel: The model with its true values and bounds.
    """
    match case:
        case "X1":
            components: tuple[ComponentModel, ...] = (
                ConstantBackground(id="bg", c=ParameterSpec(value=5.0)),
                DoubleExponentialDecay(
                    id="decay",
                    A1=ParameterSpec(value=100.0, min=0.0),
                    lam1=ParameterSpec(value=0.15, min=1e-3),
                    A2=ParameterSpec(value=40.0, min=0.0),
                    lam2=ParameterSpec(value=0.03, min=1e-3),
                ),
            )
        case "X2":
            components = (
                ConstantBackground(id="bg", c=ParameterSpec(value=5.0)),
                KwwDecay(
                    id="kww",
                    amplitude=ParameterSpec(value=100.0, min=0.0),
                    tau=ParameterSpec(value=20.0, min=0.1),
                    beta=ParameterSpec(value=0.6, min=0.05, max=1.0),
                ),
            )
        case "X3":
            components = (
                PowerLawBackground(
                    id="bg",
                    amplitude=ParameterSpec(value=2000.0),
                    offset=ParameterSpec(value=10.0, min=0.5),
                    shape=ParameterSpec(value=1.0, min=0.05),
                ),
                _peak(GaussianPeak, "g", 100.0, 50.0, 4.0),
            )
        case "X4":
            components = (
                ConstantBackground(id="bg", c=ParameterSpec(value=5.0)),
                ExpOverLinear(
                    id="eol",
                    rate=ParameterSpec(value=0.03),
                    lin_const=ParameterSpec(value=0.01, min=1e-4),
                    lin_slope=ParameterSpec(value=0.001, min=0.0),
                ),
            )
        case _:
            assert_never(case)
    return FitModel(components=components)


def _resonance_model(case: Literal["R1", "R2", "R3", "R4", "R5"]) -> FitModel:
    """Return the truth model of a case that brings a resonance or infrared kind of core.

    Each line is about 100 high (at its centre or its maximum) on noise of SD 1, so S/N 100.
    R1 and R2 are one Fano and one Breit-Wigner-Fano line without a background, since the
    amplitude of either is its own continuum level (20); ``q`` 2 and -2 put the maximum on
    either side of the centre. R3 to R5 put a Doniach-Sunjic line (value ``100 cos(0.075 pi)``
    at its centre, heavy tail below), a damped oscillator band (amplitude
    ``100 (sigma centre)**2``, so 100 at its resonance) and an asymmetric band (100 at its
    centre) on the constant background of G1.

    Args:
        case (Literal['R1', 'R2', 'R3', 'R4', 'R5']): The case.

    Returns:
        FitModel: The model with its true values and bounds.
    """
    match case:
        case "R1":
            components: tuple[ComponentModel, ...] = (
                FanoResonance(
                    id="fano",
                    amplitude=ParameterSpec(value=20.0, min=0.0),
                    center=ParameterSpec(value=50.0),
                    gamma=ParameterSpec(value=3.0, min=0.1),
                    q=ParameterSpec(value=2.0),
                ),
            )
        case "R2":
            components = (
                BreitWignerFano(
                    id="bwf",
                    amplitude=ParameterSpec(value=20.0, min=0.0),
                    center=ParameterSpec(value=50.0),
                    sigma=ParameterSpec(value=6.0, min=0.1),
                    q=ParameterSpec(value=-2.0),
                ),
            )
        case "R3":
            components = (
                _constant(),
                DoniachSunjicPeak(
                    id="ds",
                    amplitude=ParameterSpec(value=100.0, min=0.0),
                    center=ParameterSpec(value=50.0),
                    sigma=ParameterSpec(value=2.0, min=0.1),
                    gamma=ParameterSpec(value=0.15, min=0.0, max=1.0),
                ),
            )
        case "R4":
            components = (
                _constant(),
                HarmonicOscillatorBand(
                    id="osc",
                    amplitude=ParameterSpec(value=100.0 * (6.0 * 50.0) ** 2, min=0.0),
                    center=ParameterSpec(value=50.0),
                    sigma=ParameterSpec(value=6.0, min=0.1),
                ),
            )
        case "R5":
            components = (
                _constant(),
                AsymmetricBand(
                    id="band",
                    amplitude=ParameterSpec(value=200.0, min=0.0),
                    center=ParameterSpec(value=50.0),
                    sigma=ParameterSpec(value=4.0, min=0.1),
                    k=ParameterSpec(value=0.5),
                ),
            )
        case _:
            assert_never(case)
    return FitModel(components=components)


def _resonance_inputs(case: ResonanceCase) -> CaseInputs:
    """Return axis, truth model and noise of a resonance case.

    Every case but R6 is on the G1 axis with Gaussian noise of SD 1. R6, a Cauchy dispersion
    curve, needs a positive wavelength axis: 301 points on [400, 1000] nm with ``a = 1.5``,
    ``b = 4e3 nm^2`` and ``c = 1e8 nm^4``, a refractive index of a glass, under Gaussian noise
    of SD 1e-4; the curve falls by about 0.025, 250 noise SDs, across the axis. The case S/N is
    set to 100 like the other single-line cases, above the relative-bias threshold of 50.

    Args:
        case (ResonanceCase): The case.

    Returns:
        CaseInputs: The axis, the model with its true values and bounds, and the noise.
    """
    match case:
        case "R1" | "R2" | "R3" | "R4" | "R5":
            return _g1_axis(), _resonance_model(case), GaussianNoise(sigma=1.0)
        case "R6":
            curve = CauchyDispersion(
                id="n",
                a=ParameterSpec(value=1.5),
                b=ParameterSpec(value=4.0e3),
                c=ParameterSpec(value=1.0e8),
            )
            axis = AxisGrid(lo=400.0, hi=1000.0, n=301, unit="nm")
            return axis, FitModel(components=(curve,)), GaussianNoise(sigma=1.0e-4)
        case _:
            assert_never(case)


@cache
def _case_inputs(case: CaseName) -> CaseInputs:  # noqa: PLR0911  # one return per case
    """Return axis, truth model and noise of a case.

    Args:
        case (CaseName): The case.

    Returns:
        CaseInputs: The axis, the model with its true values and bounds, and the noise.
    """
    match case:
        case "G1" | "G2" | "G3" | "G4" | "G5" | "G6" | "G7" | "G8":
            spec = scenario_spec(case, replicate=0)
            return spec.axis, spec.model, spec.noise
        case "E1":
            model = FitModel(
                components=(
                    LinearBackground(
                        id="bg",
                        slope=ParameterSpec(value=0.1),
                        intercept=ParameterSpec(value=5.0),
                    ),
                    ArctanStep(
                        id="edge",
                        amplitude=ParameterSpec(value=100.0),
                        center=ParameterSpec(value=50.0),
                        sigma=ParameterSpec(value=2.0, min=0.1),
                    ),
                    _peak(GaussianPeak, "pre", 60.0, 30.0, 1.5),
                )
            )
            return _g1_axis(), model, GaussianNoise(sigma=1.0)
        case "Q1":
            model = FitModel(
                components=(
                    QuadraticBackground(
                        id="bowl",
                        amplitude=ParameterSpec(value=0.01),
                        center=ParameterSpec(value=40.0),
                        offset=ParameterSpec(value=5.0),
                    ),
                    _peak(LorentzianPeak, "l", 80.0, 60.0, 3.0),
                )
            )
            return _g1_axis(), model, GaussianNoise(sigma=1.0)
        case "T1":
            return _g1_axis(), _template_model(), _t1_noise()
        case (
            "E2"
            | "V1"
            | "V2"
            | "S1"
            | "S2"
            | "S3"
            | "X1"
            | "X2"
            | "X3"
            | "X4"
            | "P1"
            | "P2"
            | "P3"
            | "P4"
            | "P5"
            | "P6"
            | "P7"
            | "P8"
            | "N1"
            | "N2"
            | "N3"
            | "N4"
            | "R1"
            | "R2"
            | "R3"
            | "R4"
            | "R5"
            | "R6"
        ):
            return _line_shape_inputs(case)
        case "L1":
            return _case_inputs("G1")
        case "H1" | "H2":
            _, model, noise = _case_inputs("G5" if case == "H1" else "G6")
            return AxisGrid(lo=0.0, hi=100.0, n=1601, unit="eV"), model, noise
        case "D1" | "D2" | "D3" | "D4" | "D5" | "D6" | "D7" | "D8" | "D9":
            return _degenerate_inputs(case)
        case "M1" | "M2" | "M3" | "M4" | "M5" | "M6":
            return _template_inputs(case)
        case _:
            assert_never(case)


def _degenerate_inputs(case: DegenerateCase) -> CaseInputs:
    """Return axis, truth model and noise of a case built so that its fits must warn.

    Args:
        case (DegenerateCase): The case.

    Returns:
        CaseInputs: The axis, the model with its true values and bounds, and the noise.
    """
    match case:
        case "D1":
            model = FitModel(
                components=(
                    _constant(),
                    _peak(GaussianPeak, "a", 50.0, 50.0, 4.0),
                    _peak(GaussianPeak, "b", 50.0, 50.0, 4.0),
                )
            )
            return _g1_axis(), model, GaussianNoise(sigma=1.0)
        case "D2":
            axis, g1, noise = _case_inputs("G1")
            far = _peak(GaussianPeak, "far", 50.0, 300.0, 4.0)
            return axis, FitModel(components=(*g1.components, far)), noise
        case "D3":
            model = FitModel(
                components=(
                    QuadraticBackground(
                        id="bowl",
                        amplitude=ParameterSpec(value=0.0),
                        center=ParameterSpec(value=50.0),
                        offset=ParameterSpec(value=10.0),
                    ),
                    _peak(GaussianPeak, "g", 100.0, 60.0, 4.0),
                )
            )
            return _g1_axis(), model, GaussianNoise(sigma=1.0)
        case "D4" | "D5":
            return _case_inputs("G1")
        case "D6":
            axis, g1, noise = _case_inputs("G1")
            absent = _peak(GaussianPeak, "absent", 0.01, 70.0, 4.0)
            return axis, FitModel(components=(*g1.components, absent)), noise
        case "D7" | "D8" | "D9":
            return _unresolved_inputs(case)
        case _:
            assert_never(case)


def _unresolved_inputs(case: Literal["D7", "D8", "D9"]) -> CaseInputs:
    """Return axis, truth model and noise of a case whose data do not resolve a parameter.

    D8 is a peak of width 3 on an axis that counts from a distant zero, as time stamps do. At 1e13
    neighbouring floating-point numbers lie 0.002 apart, a hundred times the difference step of the
    centre, so no derivative by the centre exists. D9 looks at a rise that is over before the first
    point: at x = 1 it lacks 0.03 of a noise of 1, so any faster rate fits as well and a profile
    of the rate has no upper end.

    Args:
        case (Literal['D7', 'D8', 'D9']): The case.

    Returns:
        CaseInputs: The axis, the model with its true values and bounds, and the noise.
    """
    match case:
        case "D7":
            pair = (
                _constant(),
                _peak(GaussianPeak, "a", 50.0, 49.6, 4.0),
                _peak(GaussianPeak, "b", 50.0, 50.4, 4.0),
            )
            return _g1_axis(), FitModel(components=pair), GaussianNoise(sigma=1.0)
        case "D8":
            clock = AxisGrid(lo=1e13, hi=1e13 + 100.0, n=401, unit="s")
            peak = _peak(GaussianPeak, "g", 100.0, 1e13 + 50.0, 3.0)
            return clock, FitModel(components=(_constant(), peak)), GaussianNoise(sigma=1.0)
        case "D9":
            late = SaturatingExponential(
                id="k",
                amplitude=ParameterSpec(value=100.0),
                rate=ParameterSpec(value=8.0, min=0.01),
            )
            seen = AxisGrid(lo=1.0, hi=20.0, n=41, unit="s")
            return seen, FitModel(components=(late,)), GaussianNoise(sigma=1.0)
        case _:
            assert_never(case)


def _template_inputs(case: TemplateCase) -> CaseInputs:
    """Return axis, truth model and noise of a case that fits a shipped template.

    The template's own values are the truth, with its bounds and ties; the axis spans its lines
    with 401 points, and the noise is a hundredth of its largest line. Only M2's
    level differs: the template's 1 lies three standard errors from 0, so the 1 % bound on its
    relative bias would fail by chance in 15 % of the seeds at N = 2000; 10 can be judged.

    Args:
        case (TemplateCase): The case.

    Returns:
        CaseInputs: The axis, the model with its true values, bounds and ties, and the noise.
    """
    match case:
        case "M1":
            name, lo, hi, unit, sigma = "alpha_iron_sextet", -8.0, 8.0, "mm/s", 900.0
        case "M2":
            name, lo, hi, unit, sigma = "cu_k_alpha", 8000.0, 8080.0, "eV", 5.0
        case "M3":
            name, lo, hi, unit, sigma = "cu_k_edge", 8940.0, 9040.0, "eV", 0.005
        case "M4":
            name, lo, hi, unit, sigma = "fe57_doublet", -4.0, 4.0, "mm/s", 500.0
        case "M5":
            name, lo, hi, unit, sigma = "rixs_loss_cut", -1.0, 4.0, "eV", 1.0
        case "M6":
            name, lo, hi, unit, sigma = "ti_2p_oxide", 450.0, 475.0, "eV", 0.01
        case _:
            assert_never(case)
    axis = AxisGrid(lo=lo, hi=hi, n=401, unit=unit)
    model = resolve_template(name).model
    if case == "M2":
        *lines, level = model.components
        raised = level.model_copy(update={"c": ParameterSpec(value=10.0)})
        model = FitModel(components=(*lines, raised), ties=model.ties)
    return axis, model, GaussianNoise(sigma=sigma)


def _line_shape_inputs(case: LineShapeCase) -> CaseInputs:
    """Return axis, truth model and noise of a case that brings a line shape of core's kernels.

    Args:
        case (LineShapeCase): The case.

    Returns:
        CaseInputs: The axis, the model with its true values and bounds, and the noise.
    """
    match case:
        case "E2" | "V1" | "V2" | "P1" | "P2" | "P3" | "P4" | "P5" | "P6" | "P7" | "P8":
            return _g1_axis(), _line_shape_model(case), GaussianNoise(sigma=1.0)
        case "S1" | "S2" | "S3":
            return _edge_kind_inputs(case)
        case "X1" | "X2" | "X3" | "X4":
            return _g1_axis(), _decay_model(case), GaussianNoise(sigma=1.0)
        case "N1" | "N2" | "N3" | "N4":
            return _nist_kind_inputs(case)
        case "R1" | "R2" | "R3" | "R4" | "R5" | "R6":
            return _resonance_inputs(case)
        case _:
            assert_never(case)


def _edge_kind_inputs(case: Literal["S1", "S2", "S3"]) -> CaseInputs:
    """Return axis, truth model and noise of a case that brings a tanh, Richards or Tauc edge.

    Chosen from conditioning, all with Gaussian noise of SD 1 and an edge of
    height about 100 (S/N 100). S1 is E1 with the arctangent edge replaced by a tanh edge of the
    same rise and width parameter. S2 puts a generalised logistic of height 100, ``shift`` 1,
    ``rate`` 0.25 (width about 4) and ``shape`` 1.5 (asymmetric) on a constant of 10, on an
    axis around 0 so that the half-way point (x of about 1.6) is near ``x = 0`` and ``shift`` is
    not collinear with ``rate``; ``shape`` and ``rate`` are bounded away from 0. S3 puts a Tauc
    edge with gap 4 and exponent 2 (an allowed indirect gap, whose derivative by the gap is
    continuous) and amplitude 3, rising to 108 at the end of [0, 10], on a constant of 10.

    Args:
        case (Literal['S1', 'S2', 'S3']): The case.

    Returns:
        CaseInputs: The axis, the model with its true values and bounds, and the noise.
    """
    noise = GaussianNoise(sigma=1.0)
    match case:
        case "S1":
            components: tuple[ComponentModel, ...] = (
                LinearBackground(
                    id="bg", slope=ParameterSpec(value=0.1), intercept=ParameterSpec(value=5.0)
                ),
                TanhStep(
                    id="edge",
                    amplitude=ParameterSpec(value=100.0),
                    center=ParameterSpec(value=50.0),
                    sigma=ParameterSpec(value=2.0, min=0.1),
                ),
                _peak(GaussianPeak, "pre", 60.0, 30.0, 1.5),
            )
            return _g1_axis(), FitModel(components=components), noise
        case "S2":
            richards = GeneralisedLogistic(
                id="edge",
                amplitude=ParameterSpec(value=100.0),
                shift=ParameterSpec(value=1.0),
                rate=ParameterSpec(value=0.25, min=0.01),
                shape=ParameterSpec(value=1.5, min=0.1),
            )
            axis = AxisGrid(lo=-50.0, hi=50.0, n=401, unit="eV")
            return axis, FitModel(components=(_constant(), richards)), noise
        case "S3":
            edge = TaucEdge(
                id="edge",
                amplitude=ParameterSpec(value=3.0, min=0.0),
                e_gap=ParameterSpec(value=4.0),
                exponent=ParameterSpec(value=2.0, min=0.1),
            )
            axis = AxisGrid(lo=0.0, hi=10.0, n=401, unit="eV")
            return axis, FitModel(components=(_constant(), edge)), noise
        case _:
            assert_never(case)


def _nist_kind_inputs(case: Literal["N1", "N2", "N3", "N4"]) -> CaseInputs:
    """Return axis, truth model and noise of a case that brings a NIST StRD test function.

    Chosen from conditioning (the linearised relative standard errors at the
    truth, Gaussian noise of SD 1, are at most 1.2 % for N1, 3.4 % for N2 and 3 % for N3 and
    N4), all on 401 points of [0, 20]. N1 is the MGH09 rational alone, amplitude 100,
    ``num_lin`` 2, ``den_lin`` -2, ``den_const`` 4: the denominator has no real root (its
    minimum is 3 at ``x = 1``) and the curve rises from 0 over about 200 to its limit 100. N2
    is quadratic over quadratic, ``a0`` 10, ``a1`` 50, ``a2`` 5, ``b1`` -0.1, ``b2`` 0.05, with
    ``a3`` and ``b3`` fixed at 0 (the full cubic over cubic is ill-conditioned on any short
    axis); the denominator stays above 0.95. N3 and N4 put a saturation of plateau 100 and
    rate 0.3 on the constant of G1; the rate is bounded below by 0.01.

    Args:
        case (Literal['N1', 'N2', 'N3', 'N4']): The case.

    Returns:
        CaseInputs: The axis, the model with its true values and bounds, and the noise.
    """
    axis = AxisGrid(lo=0.0, hi=20.0, n=401, unit="eV")
    noise = GaussianNoise(sigma=1.0)
    rate = ParameterSpec(value=0.3, min=0.01)
    match case:
        case "N1":
            component: ComponentModel = Mgh09Rational(
                id="k",
                amplitude=ParameterSpec(value=100.0),
                num_lin=ParameterSpec(value=2.0),
                den_lin=ParameterSpec(value=-2.0),
                den_const=ParameterSpec(value=4.0),
            )
            return axis, FitModel(components=(component,)), noise
        case "N2":
            zero = ParameterSpec(value=0.0, vary=False)
            component = RationalCubic(
                id="k",
                a0=ParameterSpec(value=10.0),
                a1=ParameterSpec(value=50.0),
                a2=ParameterSpec(value=5.0),
                a3=zero,
                b1=ParameterSpec(value=-0.1),
                b2=ParameterSpec(value=0.05),
                b3=zero,
            )
            return axis, FitModel(components=(component,)), noise
        case "N3":
            component = PowerSaturation(id="k", amplitude=ParameterSpec(value=100.0), rate=rate)
            return axis, FitModel(components=(_constant(), component)), noise
        case "N4":
            component = SaturatingExponential(
                id="k", amplitude=ParameterSpec(value=100.0), rate=rate
            )
            return axis, FitModel(components=(_constant(), component)), noise
        case _:
            assert_never(case)


def _g1_axis() -> AxisGrid:
    """Return the axis of G1: 401 points on [0, 100].

    Returns:
        AxisGrid: The axis shared by the new cases.
    """
    return scenario_spec("G1", replicate=0).axis


def _constant() -> ConstantBackground:
    """Build the constant background of G1, level 10.

    Returns:
        ConstantBackground: The background with id ``bg``.
    """
    return ConstantBackground(id="bg", c=ParameterSpec(value=10.0))


def case_spec(case: CaseName, replicate: int, *, base_seed: int = BASE_SEED) -> SyntheticSpec:
    """Return the seeded spec of one replicate of a case.

    G1 to G8 are `scenario_spec` unchanged; the other cases draw from their own stream.

    Args:
        case (CaseName): The case.
        replicate (int): The replicate number, not negative.
        base_seed (int): The base seed.

    Returns:
        SyntheticSpec: The spec; generating it gives the data with its recorded truth.
    """
    for name in SCENARIO_NAMES:
        if name == case:
            return scenario_spec(name, replicate=replicate, base_seed=base_seed)
    axis, model, noise = _case_inputs(case)
    seed = replicate_seed(base_seed, _CASE_BY_NAME[case].stream, replicate)
    return SyntheticSpec(axis=axis, model=model, noise=noise, seed=seed, value_unit="a.u.")


def case_truth(case: CaseName) -> tuple[ParameterTruth, ...]:
    """Return the true values of the free parameters of a case, in model order.

    The truth of T1 is theta*, fitted once from the E1 curve of replicate 0 at `BASE_SEED`. A
    fixed parameter (N2's ``a3`` and ``b3``) has no estimate and no interval, so it is left out.

    Args:
        case (CaseName): The case.

    Returns:
        tuple[ParameterTruth, ...]: One per free parameter.
    """
    model = _case_inputs(case)[1]
    free = set(free_parameter_names(model))
    return tuple(truth for truth in truth_of(model) if truth.name in free)


def _start_model(case: CaseName, replicate: int, base_seed: int) -> FitModel:
    """Return the truth model with the replicate's start values, clipped into the bounds.

    Args:
        case (CaseName): The case.
        replicate (int): The replicate.
        base_seed (int): The base seed.

    Returns:
        FitModel: Same components, bounds and ties, new start values.
    """
    model = _case_inputs(case)[1]
    rule = _CASE_BY_NAME[case].start
    rng = np.random.Generator(np.random.PCG64(replicate_seed(base_seed, rule.stream, replicate)))
    components: list[ComponentModel] = []
    for component in model.components:
        update: dict[str, ParameterSpec] = {}
        width = centre_width(component)
        for name, spec in component_parameters(component):
            if not spec.vary:
                continue
            z = float(rng.standard_normal())
            if name == "center" and width is not None:
                value = spec.value + rule.center_scale * width * z
            else:
                value = spec.value * (1.0 + rule.rel_scale * z)
            if rule.clip_to_bounds:
                if spec.min is not None:
                    value = max(value, spec.min)
                if spec.max is not None:
                    value = min(value, spec.max)
            update[name] = spec.model_copy(update={"value": value})
        components.append(component.model_copy(update=update))
    return FitModel(components=tuple(components), ties=model.ties)


def _request(
    signal: SyntheticSignal,
    model: FitModel,
    scaling: Scaling,
    settings: FitSettings,
    stated_sigma: float = 1.0,
) -> FitRequest:
    """Build the fit request of one replicate and row.

    Args:
        signal (SyntheticSignal): The data.
        model (FitModel): The model with its start values.
        scaling (Scaling): Absolute gives the true sigma, scaled none.
        settings (FitSettings): Solver settings.
        stated_sigma (float): The sigma given over the true one; the absolute row only.

    Returns:
        FitRequest: The request.
    """
    stated = signal.sigma if stated_sigma == 1.0 else tuple(stated_sigma * s for s in signal.sigma)
    data = FitData(
        x=signal.axis,
        y=signal.values,
        sigma=stated if scaling == "absolute" else None,
        axis_unit="1",
        value_unit="1",
    )
    return FitRequest(model=model, data=data, settings=settings)


def case_request(
    case: CaseName, replicate: int, scaling: Scaling, *, base_seed: int = BASE_SEED
) -> FitRequest:
    """Return the fit request of one replicate: data, start and settings.

    The data are `generate` of `case_spec`; the start follows the module's start rule; the
    sigma is the true per-point sigma (absolute) or None (scaled). D4 sets
    ``max_iterations = 1``.

    Args:
        case (CaseName): The case.
        replicate (int): The replicate.
        scaling (Scaling): Absolute or scaled.
        base_seed (int): The base seed.

    Returns:
        FitRequest: The request.
    """
    signal = generate(case_spec(case, replicate, base_seed=base_seed))
    start = _start_model(case, replicate, base_seed)
    return _request(signal, start, scaling, _settings(case), _CASE_BY_NAME[case].stated_sigma)


def _settings(case: CaseName) -> FitSettings:
    """Return the solver settings of a case.

    Args:
        case (CaseName): The case.

    Returns:
        FitSettings: The solver, iteration limit and tolerance of the case's start rule.
    """
    rule = _CASE_BY_NAME[case].start
    return _SETTINGS.validate_python(
        {
            "kind": rule.solver,
            "iteration_limit": rule.max_iterations,
            "convergence_tolerance": rule.tolerance,
        }
    )
