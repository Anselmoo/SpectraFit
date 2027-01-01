"""The coverage gate as code: band maths, counting rules, signals and planted mutants.

Tested here: the limits on recovery and coverage, the gate itself (a mutant that disables a warning
must fail it) and the coverage test. The measured rates count only from a run with
N = 2000. The checks for gaps in the gate and for planted faults are shared with
tests of other files.

The tests never build a `FitResult` by hand. Every result comes from
`fit_spectrum`, either inside `run_gate` or through an injected `fit` function that returns
real fits of prepared data.

Oracles. ``scipy.stats`` (scipy 1.18.1, BSD-3-Clause) supplies the binomial and normal
distributions. ``statistics.NormalDist`` (CPython stdlib, PSF licence) supplies the one-sigma
level. ``fractions.Fraction`` gives the exact decimal band ends. The per-replicate counts that
the gate reports are recomputed here from the same `FitResult` objects: the Wald interval
``estimate -+ z sigma`` with ``z = norm.ppf(1/2 + level/2)`` and ``sigma = sqrt(diag cov)``.
v1 SpectraFit is never an oracle, and neither is a commercial tool.

Exact-binomial false-red table. For a perfectly calibrated method, the covering count of one
parameter is ``Binomial(N, p0)``. A false red is a count outside the integer band
``[ceil(lo N), floor(hi N)]``. ``P = cdf(a - 1) + sf(b)``:

| N | level p0 | band (counts) | P(below) | P(above) | P(false red) |
|---|---|---|---|---|---|
| 60 | 0.682689 | 39..43 | 0.24466 | 0.24353 | 0.48819 |
| 60 | 0.95 | 56..58 | 0.18034 | 0.19155 | 0.37189 |
| 500 | 0.682689 | 320..365 | 0.018724 | 0.0093977 | 0.028122 |
| 500 | 0.95 | 465..485 | 0.019643 | 0.010812 | 0.030455 |
| 2000 | 0.682689 | 1280..1460 | 2.2230e-5 | 1.7905e-6 | 2.4020e-5 |
| 2000 | 0.95 | 1860..1940 | 4.0531e-5 | 4.0324e-6 | 4.4564e-5 |

The exact values confirm the normal approximation (0.028, 0.031, 2.4e-5; about 4e-5 for the
95 % row at N = 2000). The warn criterion
needs a signal rate of at least 0.99, that is ``ceil(0.99 N)`` signalled replicates. A true
rate of 0.995 fails it with probability 0.2597 at N = 60, 0.041603 at N = 500 and 0.0015420 at
N = 2000. A true rate of 1.0 never fails it.

Counting rules under test:

- coverage over all N; a missing interval does not cover; a replicate whose fit raised is a
  non-covering trial;
- bias, SD_emp, relative bias and pull SD over the replicates that produced an estimate, with
  ``n`` saying how many;
- relative bias only where the case S/N is above 50 and the truth is not 0;
- a raise is counted in `RaisedCount` and fails ``no_exception``; it is never skipped;
- the D4 signal rate is conditional on ``chi2_endpoint - chi2_reference > 1``. The reference
  is the same data refitted with default settings from the truth. Per-kind floors are counted
  over the same judged replicates;
- a floor passes when ``count >= floor_count``. ``floor_count`` is the
  largest ``k`` with ``P(X < k) <= alpha`` for ``X ~ Binomial(n_judged, reference_rate)``
  (alpha 1e-4). It is checked against ``scipy.stats.binom`` on a grid of n and rates and on
  every floor a run reports;
- a wrong minimum is an endpoint with ``chi2_end - chi2_truth > 1``, both
  weighted by the true per-point sigma, also on scaled rows. Wrong minima stay in the deciding
  band figures over all N. Diagnostic figures over the other replicates sit beside them and
  never decide the verdict. ``wrong_minimum_signal_rate`` (at least 0.99 signalled) exists only
  where a wrong minimum occurred. The start rule recorded in `GateResult.cases` regenerates
  every request. Here chi2 is recomputed with the numpy kernels of
  ``tests/oracle/engine_scipy.py``, not with the engine.

At-bound intervals. An interval that ends at a bound stays in the band figure with its real cover
status and is also counted in `AtBoundCount`. T0-current never clips, so its rows count zero of
them; the rule is shown on intervals planted at a bound (`_at_bound`).

Stationarity. Planted mutants (a) and (b) attack the stationarity check,
which this file treats as follows. It is the bounds-aware projected
Gauss-Newton step: the predicted decrease ``||J p||^2`` (Δχ² with sigma, Δχ²/s² without) is
compared with the tolerance ``tau = 1e-3`` (``TAU_DEFAULT``). The check passes
when the predicted decrease is at most tau; otherwise the fit carries exactly one
``non_stationary_endpoint`` warning.

Planted mutants (monkeypatch only; no mutation tool is run):

- (a) ``_gauss_newton`` predicts zero decrease. Expected: the D4 ``signal_kind_floor`` for
  ``non_stationary_endpoint`` fails while the union signal rate still passes. The union alone
  does not make the warning load-bearing; the per-kind floor does.
- (b) tau is raised until the check never fails: ``fit_spectrum``'s keyword default is set to
  ``sys.float_info.max``. That disables the warning on both rows.
- (b') tau times 1e6 (tau = 1e3). It only weakens the warning. Measured at N = 60 with 41 judged
  replicates: on the scaled row none remain; on the absolute row 38 remain. The scaled decrease is
  ``ΔRSS / s^2`` with ``s^2 = RSS/dof``, and on an unconverged fit that ``s^2`` is large. The D4
  floor is every judged replicate (reference rate 1, floor 41), so both rows fail it; with a rate of
  0.7219 (floor 18) only the scaled row would.
- (h) Every fit counts as converged. Expected: the D4 ``signal_kind_floor`` for
  ``engine_not_converged`` fails on both rows. The D1 floor of this kind binds at 0 at N = 500,
  so D4 is what guards it.
- (c) The fit raises. ``no_exception`` fails. This shows that a raise is never skipped; it is
  NOT the evidence that a disabled warning fails the gate.
- (d) The gate reads no engine warning and no T0 verdict reason: ``_ENGINE_SIGNALS`` is
  emptied and ``_verdict_signals`` returns nothing (the verdict names ``rank_deficient``
  too). Expected: the D2 ``signal_kind_floor`` for ``rank_deficient`` fails on both
  rows while the union rate and the ``no_sigma`` floor still pass.
- (d') Only ``_ENGINE_SIGNALS`` is emptied. The D2 floor passes: the T0 verdict's
  ``rank_deficient`` reaches the report, so the user is still warned.
- (e) ``_verdict_signals`` returns nothing. Expected: the D1 ``signal_kind_floor`` for
  ``component_not_significant`` fails on both rows.

Seeds and tolerance class. Every gate run uses the default base seed
(``BASE_SEED`` = 20261107) and the fixed per-case streams. The oracle recomputes on the same
results in the same process, so counts are compared exactly (the bitwise class within one
platform class). Floors and bands are thresholds and hold across classes. Band maths and the
binomial table are platform-independent arithmetic, compared to 1e-12 absolute or 1e-9
relative.
"""

import math
import re
import statistics
import sys
from collections.abc import Mapping, Sequence
from fractions import Fraction
from statistics import NormalDist
from types import MappingProxyType
from typing import Final, Literal, get_args

import numpy as np
import numpy.typing as npt
import pytest
from pydantic import BaseModel, ConfigDict
from scipy.stats import binom, norm
from tests.oracle.engine_scipy import model_values

from spectrafit.fitting import (
    FitData,
    FitRequest,
    FitResult,
    LmSettings,
    TrfSettings,
    fit_spectrum,
    stationarity,
)
from spectrafit.fitting import run as run_module
from spectrafit.fitting import t0 as t0_module
from spectrafit.fitting.engine import Engine, Vector, default_engine
from spectrafit.fitting.linearisation import TAU_DEFAULT
from spectrafit.fitting.types import (
    EngineInfo,
    EngineOutcome,
    EngineWarning,
    EngineWarningKind,
)
from spectrafit.model.components import (
    ArctanStep,
    AsymmetricBand,
    BreitWignerFano,
    ComponentModel,
    DoniachSunjicPeak,
    ErfcStep,
    ExpGaussianPeak,
    FanoResonance,
    FitModel,
    GaussianPeak,
    HarmonicOscillatorBand,
    LogNormalPeak,
    LorentzianPeak,
    MoffatPeak,
    ParameterSpec,
    Pearson7Peak,
    PseudoVoigtPeak,
    SkewedGaussianPeak,
    SplitGaussianPeak,
    SplitPearson7Peak,
    StudentsTPeak,
    TanhStep,
    TrueVoigtPeak,
    component_parameters,
    free_parameter_names,
    parameter_specs,
    qualified,
)
from spectrafit.project.uncertainty import Covariance, UndefinedVertex
from spectrafit.report.build import report_warnings
from spectrafit.synthetic import (
    BASE_SEED,
    SCENARIO_NAMES,
    ScenarioName,
    SyntheticSignal,
    generate,
    replicate_seed,
    scenario_spec,
    truth_of,
)
from spectrafit.synthetic import gate as gate_module
from spectrafit.synthetic.gate import (
    CASES,
    GATE_LEVELS,
    METHOD_T0_CURRENT,
    CaseName,
    Criterion,
    CriterionResult,
    GateCase,
    GateIntervalEstimate,
    GateResult,
    IntervalEstimateLike,
    MethodOutput,
    MethodRow,
    ParameterIntervalLike,
    Scaling,
    SignalKind,
    StartRule,
    case_request,
    case_spec,
    case_truth,
    completeness_gaps,
    coverage_count_band,
    run_gate,
    t0_current,
)
from spectrafit.synthetic.gate_cases import floor_count

type Level = Literal["coverage_68", "coverage_95"]
type Matrix = npt.NDArray[np.float64]

ABSOLUTE: Final = MethodRow(method_id=METHOD_T0_CURRENT, scaling="absolute")
SCALED: Final = MethodRow(method_id=METHOD_T0_CURRENT, scaling="scaled")
ROWS: Final = (ABSOLUTE, SCALED)
LEVEL_CRITERIA: Final[tuple[Level, Level]] = ("coverage_68", "coverage_95")
BANDS: Final[Mapping[Level, tuple[str, str]]] = {
    "coverage_68": ("0.64", "0.73"),
    "coverage_95": ("0.93", "0.97"),
}
N_COUNTING: Final = 8
N_D4: Final = 60
N_D2: Final = 20
N_D3: Final = 20
DCHI2_CONDITION: Final = 1.0
FAR_CENTRE: Final = 300.0
DIP_CENTRE: Final = 85.0
DIP_DEPTH: Final = 10.0
N_PRESSED: Final = 10
N_VERDICT: Final = 20
N_D1_PLANT: Final = 60

STREAMS: Final[Mapping[CaseName, int]] = {
    "G1": 1,
    "G2": 2,
    "G3": 3,
    "G4": 4,
    "G5": 5,
    "G6": 6,
    "G7": 7,
    "G8": 8,
    "E1": 9,
    "Q1": 10,
    "T1": 11,
    "E2": 12,
    "V1": 13,
    "V2": 14,
    "S1": 40,
    "S2": 41,
    "S3": 42,
    "X1": 50,
    "X2": 51,
    "X3": 52,
    "X4": 53,
    "P1": 20,
    "P2": 21,
    "P3": 22,
    "P4": 23,
    "P5": 24,
    "P6": 25,
    "P7": 26,
    "P8": 27,
    "N1": 60,
    "N2": 61,
    "N3": 62,
    "N4": 63,
    "R1": 30,
    "R2": 31,
    "R3": 32,
    "R4": 33,
    "R5": 34,
    "R6": 35,
    "L1": 15,
    "M1": 70,
    "M2": 71,
    "M3": 72,
    "M4": 73,
    "M5": 74,
    "M6": 75,
    "H1": 76,
    "H2": 77,
    "D1": 101,
    "D2": 102,
    "D3": 103,
    "D4": 104,
    "D5": 105,
    "D6": 106,
    "D7": 107,
    "D8": 108,
    "D9": 109,
}
START_STREAM_OFFSET: Final = 1000


class OracleParameter(BaseModel):
    """What the gate must report for one parameter, recomputed from the same fits.

    Attributes:
        covering (tuple[int, int]): Covering counts at the two gate levels, over all N.
        n_estimates (int): Replicates with an estimate (fit did not raise).
        bias_ok (bool): ``|mean(est - truth)| <= 0.1 SD_emp`` (ddof = 1).
        relative_ok (bool): ``|mean(est - truth) / truth| <= 0.01``.
        n_pull (int): Replicates with a sigma.
        pull_sd (float | None): SD of ``(est - truth) / sigma`` (ddof = 1); None below 2.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    covering: tuple[int, int]
    n_estimates: int
    bias_ok: bool
    relative_ok: bool
    n_pull: int
    pull_sd: float | None


def _z(level: float) -> float:
    """Return the two-sided normal quantile of a level from scipy.

    Args:
        level (float): Central probability.

    Returns:
        float: ``norm.ppf(1/2 + level/2)``.
    """
    return float(norm.ppf(0.5 + level / 2.0))


def _band(n: int, level: Level) -> tuple[int, int]:
    """Return the integer band of a coverage criterion from the decimal bounds.

    Args:
        n (int): Replicates.
        level (Level): Which coverage criterion.

    Returns:
        tuple[int, int]: ``ceil(lo n)`` and ``floor(hi n)`` in exact arithmetic.
    """
    lo, hi = BANDS[level]
    return math.ceil(Fraction(lo) * n), math.floor(Fraction(hi) * n)


def _sigmas(result: FitResult) -> dict[str, float | None]:
    """Return sqrt of the covariance diagonal of each free parameter, None where missing.

    Args:
        result (FitResult): A fit.

    Returns:
        dict[str, float | None]: Free parameters in model order.
    """
    covariance = result.outcome.covariance
    out: dict[str, float | None] = {}
    for name in free_parameter_names(result.request.model):
        entry = None
        if covariance is not None and name in covariance.names:
            index = covariance.names.index(name)
            entry = covariance.matrix[index][index]
        out[name] = math.sqrt(entry) if entry is not None and entry > 0.0 else None
    return out


def _expected_signals(result: FitResult) -> tuple[SignalKind, ...]:
    """Return the T0-current signals of a fit, mapped here from the fit's fields.

    The three engine warnings that withhold or mark a standard error are signals of the same name,
    and so is ``parameter_poorly_determined``, which withholds none;
    ``no_dof``, ``noise_scale_uncertain`` and ``other`` are no signals. Every T0 verdict reason is
    one. This list is written out here, not read from the gate.

    Args:
        result (FitResult): A fit.

    Returns:
        tuple[SignalKind, ...]: Sorted, unique.
    """
    kinds: set[SignalKind] = set()
    if any(w.kind == "non_stationary_endpoint" for w in result.warnings):
        kinds.add("non_stationary_endpoint")
    if not result.outcome.success:
        kinds.add("engine_not_converged")
    if result.outcome.covariance is None:
        kinds.add("no_covariance")
    if any(sigma is None for sigma in _sigmas(result).values()):
        kinds.add("no_sigma")
    for warning in result.outcome.warnings:
        kind = warning.kind
        if kind in {
            "rank_deficient",
            "ill_conditioned",
            "parameter_at_bound",
            "parameter_poorly_determined",
        }:
            kinds.add(kind)
    if any(w.kind == "correlated_residuals" for w in result.warnings):
        kinds.add("correlated_residuals")
    if any(w.kind == "stopped_on_plateau" for w in result.warnings):
        kinds.add("stopped_on_plateau")
    kinds.update(result.uncertainty.verdict.reasons)
    return tuple(sorted(kinds))


def _oracle(
    results: Sequence[FitResult | None], truth: Mapping[str, float]
) -> dict[str, OracleParameter]:
    """Recompute the per-parameter figures the gate reports for one row and case.

    Args:
        results (Sequence[FitResult | None]): One per replicate; None where the fit raised.
        truth (Mapping[str, float]): True value per free parameter.

    Returns:
        dict[str, OracleParameter]: Per parameter.
    """
    out: dict[str, OracleParameter] = {}
    for name, true in truth.items():
        covering = [0, 0]
        errors: list[float] = []
        pulls: list[float] = []
        for result in results:
            if result is None:
                continue
            estimate = {p.name: p.value for p in result.outcome.parameters}[name]
            sigma = _sigmas(result)[name]
            errors.append(estimate - true)
            if sigma is None:
                continue
            pulls.append((estimate - true) / sigma)
            for k, level in enumerate(GATE_LEVELS):
                half = _z(level) * sigma
                covering[k] += estimate - half <= true <= estimate + half
        bias = statistics.fmean(errors)
        out[name] = OracleParameter(
            covering=(covering[0], covering[1]),
            n_estimates=len(errors),
            bias_ok=abs(bias) <= 0.1 * statistics.stdev(errors),
            relative_ok=true != 0.0 and abs(bias / true) <= 0.01,
            n_pull=len(pulls),
            pull_sd=statistics.stdev(pulls) if len(pulls) >= 2 else None,
        )
    return out


def _matching(
    gate: GateResult,
    row: MethodRow,
    case: CaseName,
    criterion: Criterion,
    *,
    diagnostic: bool = False,
) -> list[CriterionResult]:
    """Return every result of one criterion for one row and case, deciding or diagnostic.

    Args:
        gate (GateResult): A gate run.
        row (MethodRow): The method row.
        case (CaseName): The case.
        criterion (Criterion): The criterion.
        diagnostic (bool): Select the diagnostic figures over the non-wrong-minimum
            replicates instead of the deciding ones over all replicates.

    Returns:
        list[CriterionResult]: In gate order.
    """
    return [
        c
        for c in gate.criteria
        if c.method_row == row.key
        and c.case == case
        and c.criterion == criterion
        and c.diagnostic == diagnostic
    ]


def _by_parameter(
    gate: GateResult,
    row: MethodRow,
    case: CaseName,
    criterion: Criterion,
    *,
    diagnostic: bool = False,
) -> dict[str, CriterionResult]:
    """Return the gate's results of one criterion for one row and case, by parameter.

    Args:
        gate (GateResult): A gate run.
        row (MethodRow): The method row.
        case (CaseName): The case.
        criterion (Criterion): A criterion other than ``signal_kind_floor``.
        diagnostic (bool): Select the diagnostic figures instead of the deciding ones.

    Returns:
        dict[str, CriterionResult]: Keyed by parameter (``*`` for case-level criteria).
    """
    found = _matching(gate, row, case, criterion, diagnostic=diagnostic)
    by_name = {c.parameter: c for c in found}
    assert len(by_name) == len(found), f"duplicate {criterion} rows for {row.key} {case}"
    return by_name


def _floors(gate: GateResult, row: MethodRow, case: CaseName) -> dict[SignalKind, CriterionResult]:
    """Return the gate's ``signal_kind_floor`` results for one row and case, by kind.

    Args:
        gate (GateResult): A gate run.
        row (MethodRow): The method row.
        case (CaseName): The case.

    Returns:
        dict[SignalKind, CriterionResult]: Keyed by signal kind.
    """
    out: dict[SignalKind, CriterionResult] = {}
    for c in _matching(gate, row, case, "signal_kind_floor"):
        assert c.kind is not None
        assert c.kind not in out
        out[c.kind] = c
    return out


def _single(
    gate: GateResult, row: MethodRow, case: CaseName, criterion: Criterion
) -> CriterionResult:
    """Return the one case-level result of a criterion.

    Args:
        gate (GateResult): A gate run.
        row (MethodRow): The method row.
        case (CaseName): The case.
        criterion (Criterion): A case-level criterion.

    Returns:
        CriterionResult: The result with parameter ``*``.
    """
    found = _by_parameter(gate, row, case, criterion)
    assert set(found) == {"*"}, found
    return found["*"]


def _raised(gate: GateResult, row: MethodRow, case: CaseName) -> tuple[int, tuple[str, ...]]:
    """Return the raised count and exception type names of one row and case.

    Args:
        gate (GateResult): A gate run.
        row (MethodRow): The method row.
        case (CaseName): The case.

    Returns:
        tuple[int, tuple[str, ...]]: Count (0 when no entry) and type names.
    """
    found = [r for r in gate.raised if r.method_row == row.key and r.case == case]
    assert len(found) <= 1
    return (found[0].count, found[0].exception_types) if found else (0, ())


def _truth(case: CaseName) -> dict[str, float]:
    """Return the gate's truth of a case as a mapping.

    Args:
        case (CaseName): The case.

    Returns:
        dict[str, float]: Free parameter to true value, model order.
    """
    return {t.name: t.value for t in case_truth(case)}


def _replicates(case: CaseName, scaling: Scaling, n: int) -> dict[tuple[float, ...], int]:
    """Map each replicate's data values to its index, to recognise a request inside a fit.

    Args:
        case (CaseName): The case.
        scaling (Scaling): The row's scaling.
        n (int): Replicates.

    Returns:
        dict[tuple[float, ...], int]: ``request.data.y`` to replicate.
    """
    index = {case_request(case, r, scaling).data.y: r for r in range(n)}
    assert len(index) == n
    return index


def _far_peak(request: FitRequest) -> FitRequest:
    """Return the request with every Gaussian's centre start moved off the axis.

    A peak that starts at x = 300 on the axis [0, 100] has a zero Jacobian column. The engine then
    returns a covariance whose rows of that peak are empty and names them in a ``rank_deficient``
    warning: a real fit without intervals for the peak's parameters.

    Args:
        request (FitRequest): The gate's request.

    Returns:
        FitRequest: Same data, settings and bounds; centre starts at `FAR_CENTRE`.
    """
    components = tuple(
        c.model_copy(update={"center": ParameterSpec(value=FAR_CENTRE)})
        if isinstance(c, GaussianPeak)
        else c
        for c in request.model.components
    )
    return request.model_copy(update={"model": FitModel(components=components)})


def _pressed_onto_bound(request: FitRequest) -> FitRequest:
    """Return the request with a dip in the data and an absent peak there, started on 0.

    A Gaussian ``a`` of width 3 at `DIP_CENTRE`, far from the case's peak, with its amplitude
    started on its bound 0; the data lose a Gaussian of depth `DIP_DEPTH` (ten noise sigmas)
    there. The unconstrained amplitude would be negative, so the fit's minimum holds it on 0, and
    with it on 0 the data do not determine its centre and width. Core cuts
    bound-crossing steps, so no D4 endpoint ends on a bound; this source does, because
    the bound is active at the minimum itself, not reached by a clipped step.

    Args:
        request (FitRequest): A G1 request of the gate.

    Returns:
        FitRequest: Same settings; one more component and the dipped data.
    """
    absent = GaussianPeak(
        id="a",
        amplitude=ParameterSpec(value=0.0, min=0.0),
        center=ParameterSpec(value=DIP_CENTRE),
        sigma=ParameterSpec(value=3.0, min=0.1),
    )
    x = np.asarray(request.data.x, dtype=np.float64)
    dip = DIP_DEPTH * np.exp(-0.5 * ((x - DIP_CENTRE) / 3.0) ** 2)
    y = np.asarray(request.data.y, dtype=np.float64) - dip
    return request.model_copy(
        update={
            "model": FitModel(components=(*request.model.components, absent)),
            "data": request.data.model_copy(update={"y": tuple(y.tolist())}),
        }
    )


class _PlantedEngine:
    """The default engine, with its covariance dropped or extra warnings appended on request.

    No covariance at all is the engine state ``no_covariance`` names; core does not
    reach it for a rank-deficient fit, so the tests plant it here. The extra warnings stand for
    the kinds no gate case reaches (``ill_conditioned``, ``no_dof``). Everything else in the
    outcome is the wrapped engine's.
    """

    def __init__(
        self, *, drop_covariance: bool = False, extra: tuple[EngineWarning, ...] = ()
    ) -> None:
        """Wrap the default engine.

        Args:
            drop_covariance (bool): Return every outcome with ``covariance`` None.
            extra (tuple[EngineWarning, ...]): Warnings appended after the engine's own.
        """
        self._inner: Engine = default_engine()
        self._drop_covariance = drop_covariance
        self._extra = extra

    @property
    def info(self) -> EngineInfo:
        """Name and version of the wrapped engine.

        Returns:
            EngineInfo: The wrapped engine's.
        """
        return self._inner.info

    def evaluate(self, model: FitModel, data: FitData, values: Mapping[str, float]) -> Vector:
        """Evaluate with the wrapped engine.

        Args:
            model (FitModel): The model.
            data (FitData): The abscissa.
            values (Mapping[str, float]): A value for every qualified parameter name.

        Returns:
            Vector: The wrapped engine's model values.
        """
        return self._inner.evaluate(model, data, values)

    def solve(self, request: FitRequest) -> EngineOutcome:
        """Fit with the wrapped engine and apply the plant.

        Args:
            request (FitRequest): Model, data and settings.

        Returns:
            EngineOutcome: The wrapped engine's, without covariance or with the extra warnings
                if so planted.
        """
        outcome = self._inner.solve(request)
        covariance = None if self._drop_covariance else outcome.covariance
        return outcome.model_copy(
            update={"covariance": covariance, "warnings": outcome.warnings + self._extra}
        )


def _fit_without_covariance(request: FitRequest) -> FitResult:
    """Fit a request through `fit_spectrum` with an engine that gives no covariance.

    Args:
        request (FitRequest): The request.

    Returns:
        FitResult: A real fit whose outcome has no covariance.
    """
    return fit_spectrum(request, engine=_PlantedEngine(drop_covariance=True))


def _d4_oracle(scaling: Scaling) -> tuple[int, int, dict[SignalKind, int]]:
    """Recompute D4's conditional figures: judged, signalled among judged, per-kind counts.

    A replicate is judged when its endpoint RSS exceeds the RSS of a default-settings refit of
    the same data from the truth by more than 1.

    Args:
        scaling (Scaling): The row's scaling.

    Returns:
        tuple[int, int, dict[SignalKind, int]]: Judged, signalled, per kind among judged.
    """
    judged = signalled = 0
    kinds: dict[SignalKind, int] = {}
    for r in range(N_D4):
        request = case_request("D4", r, scaling)
        result = fit_spectrum(request)
        reference = fit_spectrum(FitRequest(model=case_spec("D4", r).model, data=request.data))
        if result.outcome.rss - reference.outcome.rss <= DCHI2_CONDITION:
            continue
        judged += 1
        signals = _expected_signals(result)
        signalled += bool(signals)
        for kind in signals:
            kinds[kind] = kinds.get(kind, 0) + 1
    return judged, signalled, kinds


@pytest.fixture(scope="module")
def d4_gate() -> GateResult:
    """Run the gate on D4 at N = 60, both rows, default seed.

    Returns:
        GateResult: The run.
    """
    return run_gate(N_D4, cases=("D4",))


def test_first_gate_level_is_one_sigma() -> None:
    one_sigma = NormalDist().cdf(1.0) - NormalDist().cdf(-1.0)
    assert len(GATE_LEVELS) == 2
    assert GATE_LEVELS[0] == pytest.approx(one_sigma, abs=1e-12)
    assert GATE_LEVELS[0] == pytest.approx(float(norm.cdf(1.0) - norm.cdf(-1.0)), abs=1e-12)
    assert GATE_LEVELS[1] == 0.95


@pytest.mark.parametrize("level", GATE_LEVELS)
def test_wald_z_of_each_level_matches_scipy(level: float) -> None:
    z = NormalDist().inv_cdf(0.5 + level / 2.0)
    assert z == pytest.approx(_z(level), abs=1e-12)


def test_wald_z_values() -> None:
    assert _z(GATE_LEVELS[0]) == pytest.approx(1.0, abs=1e-12)
    assert _z(GATE_LEVELS[1]) == pytest.approx(1.959963984540054, abs=1e-12)


@pytest.mark.parametrize(
    ("n", "level", "expected"),
    [
        (60, "coverage_68", (39, 43)),
        (60, "coverage_95", (56, 58)),
        (500, "coverage_68", (320, 365)),
        (500, "coverage_95", (465, 485)),
        (2000, "coverage_68", (1280, 1460)),
        (2000, "coverage_95", (1860, 1940)),
    ],
)
def test_coverage_count_band_matches_exact_arithmetic(
    n: int, level: Level, expected: tuple[int, int]
) -> None:
    lo, hi = BANDS[level]
    assert _band(n, level) == expected
    assert coverage_count_band(n, float(lo), float(hi)) == expected


@pytest.mark.parametrize(
    ("n", "index", "expected"),
    [
        (60, 0, 0.488187820280656),
        (60, 1, 0.3718884309280036),
        (500, 0, 0.028121725384550385),
        (500, 1, 0.030455346817320095),
        (2000, 0, 2.4020341020255095e-05),
        (2000, 1, 4.4563857982402064e-05),
    ],
)
def test_false_red_probability_of_a_calibrated_method(n: int, index: int, expected: float) -> None:
    level = LEVEL_CRITERIA[index]
    lo, hi = BANDS[level]
    first, last = coverage_count_band(n, float(lo), float(hi))
    p0 = GATE_LEVELS[index]
    false_red = float(binom.cdf(first - 1, n, p0) + binom.sf(last, n, p0))
    assert false_red == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(
    ("n", "expected"),
    [(60, 0.25973904230329553), (500, 0.04160282036792778), (2000, 0.0015419897502486782)],
)
def test_signal_rate_false_red_at_a_true_rate_of_0_995(n: int, expected: float) -> None:
    needed = math.ceil(Fraction("0.99") * n)
    assert float(binom.cdf(needed - 1, n, 0.995)) == pytest.approx(expected, rel=1e-9)
    assert float(binom.cdf(needed - 1, n, 1.0)) == 0.0


def test_case_table_is_the_fixed_one() -> None:
    by_name: dict[CaseName, GateCase] = {c.name: c for c in CASES}
    assert tuple(by_name) == tuple(STREAMS)
    for name, case in by_name.items():
        assert case.stream == STREAMS[name]
        assert case.regime == ("warn" if name.startswith("D") or name in {"G3", "G7"} else "bands")
        assert case.reports_bands == (name in {"G3", "G7"})
        assert case.conditional_dchi2 == (DCHI2_CONDITION if name == "D4" else None)
        assert bool(case.signal_floors) == (case.regime == "warn"), name
    assert {n for n, c in by_name.items() if not c.scaled_applicable} == {
        "G5",
        "G6",
        "H1",
        "H2",
        "D5",
    }
    assert {f.kind for f in by_name["D4"].signal_floors} >= {"non_stationary_endpoint"}
    assert {f.kind for f in by_name["D2"].signal_floors} >= {"rank_deficient", "no_sigma"}
    floors = {(c.name, f.kind) for c in CASES for f in c.signal_floors}
    assert {name for name, kind in floors if kind == "no_covariance"} == {"D8"}
    assert {name for name, kind in floors if kind == "shifted_estimates"} == {"G3"}
    assert by_name["G1"].snr > 50.0
    assert by_name["G5"].snr < 50.0


@pytest.mark.parametrize("name", SCENARIO_NAMES)
def test_g_cases_reuse_the_scenario_seeds_and_truth(name: ScenarioName) -> None:
    for r in (0, 3):
        assert case_spec(name, r) == scenario_spec(name, replicate=r)
    model = scenario_spec(name, replicate=0).model
    free = set(free_parameter_names(model))
    assert case_truth(name) == tuple(t for t in truth_of(model) if t.name in free)


def test_new_cases_draw_from_their_own_streams() -> None:
    for case in CASES:
        if case.name in SCENARIO_NAMES:
            continue
        for r in (0, 7):
            assert case_spec(case.name, r).seed == replicate_seed(BASE_SEED, case.stream, r)


def test_case_request_carries_the_true_sigma_or_none() -> None:
    signal = generate(case_spec("G1", 2))
    absolute = case_request("G1", 2, "absolute")
    scaled = case_request("G1", 2, "scaled")
    assert absolute.data.y == scaled.data.y == signal.values
    assert absolute.data.x == signal.axis
    assert absolute.data.sigma == signal.sigma
    assert scaled.data.sigma is None
    assert free_parameter_names(absolute.model) == tuple(_truth("G1"))
    assert case_request("D4", 0, "absolute").settings.iteration_limit == 1


def test_t0_current_gives_wald_intervals_on_a_g1_fit() -> None:
    signal = generate(scenario_spec("G1", replicate=0))
    data = FitData(
        x=signal.axis, y=signal.values, sigma=signal.sigma, axis_unit="1", value_unit="1"
    )
    result = fit_spectrum(FitRequest(model=signal.spec.model, data=data))
    assert result.outcome.success
    assert result.warnings == ()
    assert result.outcome.covariance is not None
    output = t0_current(result)
    assert output.signals == ()
    assert tuple(e.level for e in output.estimates) == GATE_LEVELS
    sigmas = _sigmas(result)
    values = {p.name: p.value for p in result.outcome.parameters}
    for estimate in output.estimates:
        assert estimate.method == METHOD_T0_CURRENT == "t0_current"
        assert tuple(p.name for p in estimate.parameters) == free_parameter_names(
            result.request.model
        )
        z = _z(estimate.level)
        for p in estimate.parameters:
            sigma = sigmas[p.name]
            assert sigma is not None
            assert p.estimate == values[p.name]
            assert p.sigma == pytest.approx(sigma, rel=1e-12)
            assert p.lower == pytest.approx(values[p.name] - z * sigma, rel=1e-12, abs=1e-12)
            assert p.upper == pytest.approx(values[p.name] + z * sigma, rel=1e-12, abs=1e-12)
            assert not p.lower_at_bound
            assert not p.upper_at_bound


def _empty_rows(result: FitResult) -> tuple[str, ...]:
    """Return the covariance names whose row holds no entry at all.

    Args:
        result (FitResult): A fit with a covariance.

    Returns:
        tuple[str, ...]: In covariance order.
    """
    covariance = result.outcome.covariance
    assert covariance is not None
    return tuple(
        name
        for name, row in zip(covariance.names, covariance.matrix, strict=True)
        if all(v is None for v in row)
    )


def _parameters_of(model: FitModel, component_id: str) -> tuple[str, ...]:
    """Return the qualified parameter names of one component of a model.

    Args:
        model (FitModel): The model.
        component_id (str): The component's id.

    Returns:
        tuple[str, ...]: In declaration order; empty if no component has that id.
    """
    return tuple(
        qualified(c, name)
        for c in model.components
        if c.id == component_id
        for name, _ in component_parameters(c)
    )


def _warned(result: FitResult, kind: str) -> tuple[str, ...]:
    """Return the parameters the engine's warnings of one kind name, in warning order.

    Args:
        result (FitResult): A fit.
        kind (str): The engine warning kind.

    Returns:
        tuple[str, ...]: The named parameters; empty if no such warning.
    """
    return tuple(n for w in result.outcome.warnings if w.kind == kind for n in w.parameters)


@pytest.mark.parametrize("scaling", ["absolute", "scaled"])
def test_t0_current_maps_a_peak_outside_the_axis_to_rank_deficient(scaling: Scaling) -> None:
    for r in range(3):
        request = case_request("D2", r, scaling)
        far = _parameters_of(request.model, "far")
        assert len(far) == 3
        result = fit_spectrum(request)
        assert result.outcome.covariance is not None
        assert _empty_rows(result) == far
        assert _warned(result, "rank_deficient") == far
        output = t0_current(result)
        assert {"rank_deficient", "no_sigma"} <= set(output.signals)
        assert "no_covariance" not in output.signals
        assert output.signals == tuple(sorted(set(output.signals)))
        for estimate in output.estimates:
            for p in estimate.parameters:
                if p.name in far:
                    assert (p.sigma, p.lower, p.upper) == (None, None, None)
                else:
                    assert p.sigma is not None
                    assert p.lower is not None
                    assert p.upper is not None


@pytest.mark.parametrize("scaling", ["absolute", "scaled"])
def test_t0_current_maps_an_amplitude_pressed_onto_its_bound_to_the_engine_warnings(
    scaling: Scaling,
) -> None:
    hits = 0
    for r in range(N_PRESSED):
        result = fit_spectrum(_pressed_onto_bound(case_request("G1", r, scaling)))
        unidentified = _warned(result, "rank_deficient")
        assert unidentified, r
        hits += 1
        assert result.outcome.covariance is not None
        assert _empty_rows(result) == unidentified
        at_bound = _warned(result, "parameter_at_bound")
        assert at_bound
        assert at_bound == tuple(b.name for b in result.outcome.at_bound)
        output = t0_current(result)
        assert {"rank_deficient", "parameter_at_bound", "no_sigma"} <= set(output.signals)
        assert "no_covariance" not in output.signals
        for estimate in output.estimates:
            for p in estimate.parameters:
                assert (p.sigma is None) == (p.name in unidentified + at_bound), p.name
    assert hits == N_PRESSED


@pytest.mark.parametrize("scaling", ["absolute", "scaled"])
def test_t0_current_signals_no_covariance_when_the_engine_gives_none(scaling: Scaling) -> None:
    for case in ("G1", "D2"):
        for r in range(2):
            result = _fit_without_covariance(case_request(case, r, scaling))
            assert result.outcome.covariance is None
            output = t0_current(result)
            assert {"no_covariance", "no_sigma"} <= set(output.signals)
            assert output.signals == _expected_signals(result)
            for estimate in output.estimates:
                for p in estimate.parameters:
                    assert (p.sigma, p.lower, p.upper) == (None, None, None)


@pytest.mark.parametrize("scaling", ["absolute", "scaled"])
def test_t0_current_signals_ill_conditioned_by_name_and_no_dof_not_at_all(
    scaling: Scaling,
) -> None:
    """Every kind of the engine that G1 does not give by itself, planted one at a time.

    Args:
        scaling (Scaling): The method row's scaling.
    """
    request = case_request("G1", 0, scaling)
    named = free_parameter_names(request.model)[-1:]
    clean = t0_current(fit_spectrum(request))
    assert clean.signals == ()
    planted: tuple[tuple[EngineWarningKind, tuple[SignalKind, ...]], ...] = (
        ("ill_conditioned", ("ill_conditioned",)),
        ("parameter_poorly_determined", ("parameter_poorly_determined",)),
        ("no_dof", ()),
        ("noise_scale_uncertain", ()),
        ("other", ()),
    )
    for kind, expected in planted:
        warning = EngineWarning(
            kind=kind,
            parameters=() if kind == "no_dof" else named,
            message="planted",
            engine_kind="a_newer_kind" if kind == "other" else None,
        )
        result = fit_spectrum(request, engine=_PlantedEngine(extra=(warning,)))
        assert result.outcome.warnings[-1] == warning
        output = t0_current(result)
        assert output.signals == expected, kind
        assert output.signals == _expected_signals(result)
        assert output.estimates == clean.estimates


@pytest.mark.parametrize("scaling", ["absolute", "scaled"])
def test_a_t0_verdict_reason_alone_is_a_signal(scaling: Scaling) -> None:
    """A D1 replicate whose only warning is a T0 verdict reason counts as signalled.

    D1's twin peaks often end with one peak holding the whole area and the other one on noise:
    the T0 verdict says ``component_not_significant`` or ``component_not_required``
    while the engine warns about nothing. The gate counts what the product says, so each reason
    is a signal of the same name, in the signal list, in its kind's tally and in the gate's
    any-signal tally.

    Args:
        scaling (Scaling): The method row's scaling.
    """
    component_kinds: tuple[SignalKind, ...] = (
        "component_not_significant",
        "component_not_required",
    )
    only_verdict: list[int] = []
    by_kind: dict[SignalKind, int] = dict.fromkeys(component_kinds, 0)
    for r in range(N_VERDICT):
        result = fit_spectrum(case_request("D1", r, scaling))
        reasons = set(result.uncertainty.verdict.reasons)
        signals = set(t0_current(result).signals)
        assert reasons <= signals, r
        if reasons and not result.outcome.warnings and result.outcome.success:
            only_verdict.append(r)
            assert signals & set(component_kinds), r
            for kind in component_kinds:
                by_kind[kind] += kind in signals
    assert only_verdict
    assert all(by_kind.values()), by_kind
    row = ABSOLUTE if scaling == "absolute" else SCALED
    gate = run_gate(N_VERDICT, cases=("D1",), methods=(row,))
    union = next(
        s for s in gate.signal_rates if s.case == "D1" and s.kind is None and not s.conditional
    )
    assert union.count >= len(only_verdict)
    for name, count in by_kind.items():
        kind = next(
            s for s in gate.signal_rates if s.case == "D1" and s.kind == name and not s.conditional
        )
        assert kind.count >= count


def test_t0_current_signals_follow_the_fit_fields() -> None:
    seen: set[SignalKind] = set()
    for case, n in (("D4", 20), ("D2", 3), ("G1", 3)):
        for scaling in ("absolute", "scaled"):
            for r in range(n):
                request = case_request(case, r, scaling)
                pressed = _pressed_onto_bound(request) if case == "G1" else request
                for result in (
                    fit_spectrum(request),
                    _fit_without_covariance(request),
                    fit_spectrum(pressed),
                ):
                    output: MethodOutput = t0_current(result)
                    assert output.signals == _expected_signals(result)
                    seen.update(output.signals)
    assert seen == {
        "chi2_inconsistent_with_sigma",
        "component_not_significant",
        "component_not_required",
        "non_stationary_endpoint",
        "engine_not_converged",
        "no_covariance",
        "no_sigma",
        "rank_deficient",
        "parameter_at_bound",
        "correlated_residuals",
        "stopped_on_plateau",
    }


def test_missing_interval_counts_as_not_covering() -> None:
    """Two G1 replicates without intervals: one has no covariance, one an unidentified peak.

    Replicate 1 comes from an engine that gives no covariance, so no parameter has an
    interval. Replicate 5 is refitted from a peak off the axis, so the peak's rows of the
    covariance are empty and its parameters have no interval. The coverage figures
    still divide by all N, and those intervals do not cover; the pull SD uses only the
    replicates with a sigma. Every figure is recomputed from the same results.
    """
    no_covariance, far_peak = 1, 5
    peak = _parameters_of(case_request("G1", 0, "absolute").model, "g")
    assert len(peak) == 3
    index = _replicates("G1", "absolute", N_COUNTING)
    results: dict[int, FitResult] = {}

    def fit(request: FitRequest) -> FitResult:
        r = index[request.data.y]
        if r == no_covariance:
            result = _fit_without_covariance(request)
        else:
            result = fit_spectrum(_far_peak(request) if r == far_peak else request)
        results[r] = result
        return result

    gate = run_gate(N_COUNTING, cases=("G1",), methods=(ABSOLUTE,), fit=fit)
    assert sorted(results) == list(range(N_COUNTING))
    assert results[no_covariance].outcome.covariance is None
    assert all(s is None for s in _sigmas(results[no_covariance]).values())
    assert _empty_rows(results[far_peak]) == peak
    assert {n for n, s in _sigmas(results[far_peak]).items() if s is None} == set(peak)
    _assert_counts(gate, [results[r] for r in range(N_COUNTING)])
    assert _single(gate, ABSOLUTE, "G1", "no_exception").passed
    assert _raised(gate, ABSOLUTE, "G1") == (0, ())


def test_raised_replicates_are_non_covering_trials() -> None:
    """A raising fit is a non-covering trial, counted apart, and fails ``no_exception``.

    Coverage keeps the denominator N, bias, SD_emp,
    relative bias and pull SD use the replicates with an estimate, and `RaisedCount` counts the
    rest.
    """
    planted = {0, 3, 6}
    index = _replicates("G1", "absolute", N_COUNTING)
    attempts: list[int] = []
    results: dict[int, FitResult] = {}

    def fit(request: FitRequest) -> FitResult:
        r = index[request.data.y]
        attempts.append(r)
        if r in planted:
            message = f"planted failure in replicate {r}"
            raise RuntimeError(message)
        results[r] = fit_spectrum(request)
        return results[r]

    gate = run_gate(N_COUNTING, cases=("G1",), methods=(ABSOLUTE,), fit=fit)
    assert sorted(attempts) == list(range(N_COUNTING))
    _assert_counts(gate, [results.get(r) for r in range(N_COUNTING)])
    assert _raised(gate, ABSOLUTE, "G1") == (len(planted), ("RuntimeError",))
    no_exception = _single(gate, ABSOLUTE, "G1", "no_exception")
    assert not no_exception.passed
    assert no_exception in gate.misses
    assert gate.release_verdict == "failed"


def _assert_counts(gate: GateResult, results: Sequence[FitResult | None]) -> None:
    """Assert the G1 absolute-row figures of a gate run against the oracle.

    Args:
        gate (GateResult): The run, over ``len(results)`` replicates.
        results (Sequence[FitResult | None]): The fits the gate saw; None where one raised.
    """
    n = len(results)
    expected = _oracle(results, _truth("G1"))
    coverage = {level: _by_parameter(gate, ABSOLUTE, "G1", level) for level in LEVEL_CRITERIA}
    bias = _by_parameter(gate, ABSOLUTE, "G1", "bias_over_sd")
    relative = _by_parameter(gate, ABSOLUTE, "G1", "relative_bias")
    pull = _by_parameter(gate, ABSOLUTE, "G1", "pull_sd")
    for name, oracle in expected.items():
        for k, level in enumerate(LEVEL_CRITERIA):
            got = coverage[level][name]
            first, last = _band(n, level)
            assert (got.count, got.n) == (oracle.covering[k], n), (name, level)
            assert got.value == pytest.approx(oracle.covering[k] / n, abs=1e-12)
            assert got.passed == (first <= oracle.covering[k] <= last)
        assert (bias[name].n, bias[name].passed) == (oracle.n_estimates, oracle.bias_ok)
        assert (relative[name].n, relative[name].passed) == (oracle.n_estimates, oracle.relative_ok)
        assert pull[name].n == oracle.n_pull
        assert oracle.pull_sd is not None
        assert pull[name].value == pytest.approx(oracle.pull_sd, rel=1e-9)
    for entry in gate.at_bound:
        assert entry.n_at_bound == 0
        assert entry.n_covering == 0


def test_relative_bias_only_at_high_snr_and_nonzero_truth() -> None:
    bands = tuple(c.name for c in CASES if c.regime == "bands")
    gate = run_gate(2, cases=bands)
    snr = {c.name: c.snr for c in CASES}
    for c in gate.criteria:
        if c.criterion == "relative_bias":
            assert snr[c.case] > 50.0, c
            assert _truth(c.case)[c.parameter] != 0.0, c
    for row in ROWS:
        assert set(_by_parameter(gate, row, "G1", "relative_bias")) == set(_truth("G1"))
        assert _by_parameter(gate, row, "G5", "relative_bias") == {}
        # The relative bias limit is for S/N above 50: every G4 parameter is at 50, so none gets it
        assert _by_parameter(gate, row, "G4", "relative_bias") == {}
    for case in CASES:
        if case.regime != "bands":
            continue
        rows = ROWS if case.scaled_applicable else (ABSOLUTE,)
        for row in rows:
            for criterion in ("coverage_68", "coverage_95", "bias_over_sd", "pull_sd"):
                got = _by_parameter(gate, row, case.name, criterion)
                assert set(got) == set(_truth(case.name)), (row.key, case.name, criterion)
            for level in LEVEL_CRITERIA:
                assert all(c.n == 2 for c in _by_parameter(gate, row, case.name, level).values())


class AssessParameterInterval(BaseModel):
    """A stand-in with the field names of a parameter interval of `spectrafit.assess`.

    Attributes:
        name (str): Qualified parameter name.
        estimate (float): Point estimate.
        sigma (float | None): Standard error, or None.
        lower (float | None): Lower interval end, or None.
        upper (float | None): Upper interval end, or None.
        lower_at_bound (bool): The lower end was clipped at a bound.
        upper_at_bound (bool): The upper end was clipped at a bound.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    estimate: float
    sigma: float | None
    lower: float | None
    upper: float | None
    lower_at_bound: bool
    upper_at_bound: bool


class AssessIntervalEstimate(BaseModel):
    """A stand-in with the field names of an interval estimate of `spectrafit.assess`.

    Attributes:
        method (str): Method id.
        level (float): Central probability.
        parameters (tuple[AssessParameterInterval, ...]): Free parameters, model order.
        covariance (Covariance | None): Not read by the gate.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    method: str
    level: float
    parameters: tuple[AssessParameterInterval, ...]
    covariance: Covariance | None


class TruncatedParameterInterval(BaseModel):
    """A parameter interval of `spectrafit.assess` without ``upper_at_bound``: must be refused.

    Attributes:
        name (str): Qualified parameter name.
        estimate (float): Point estimate.
        sigma (float | None): Standard error, or None.
        lower (float | None): Lower interval end, or None.
        upper (float | None): Upper interval end, or None.
        lower_at_bound (bool): The lower end was clipped at a bound.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    estimate: float
    sigma: float | None
    lower: float | None
    upper: float | None
    lower_at_bound: bool


class TruncatedIntervalEstimate(BaseModel):
    """An interval estimate whose parameters lack ``upper_at_bound``.

    Attributes:
        method (str): Method id.
        level (float): Central probability.
        parameters (tuple[TruncatedParameterInterval, ...]): The parameters.
        covariance (Covariance | None): Not read by the gate.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    method: str
    level: float
    parameters: tuple[TruncatedParameterInterval, ...]
    covariance: Covariance | None


def test_assess_shaped_estimate_passes_through_from_like_unchanged() -> None:
    clipped = AssessParameterInterval(
        name="peak_a.width",
        estimate=1.5,
        sigma=0.5,
        lower=1.0,
        upper=2.48,
        lower_at_bound=True,
        upper_at_bound=False,
    )
    missing = AssessParameterInterval(
        name="peak_b.width",
        estimate=-2.0,
        sigma=None,
        lower=None,
        upper=None,
        lower_at_bound=False,
        upper_at_bound=False,
    )
    stub = AssessIntervalEstimate(
        method="t0_covariance",
        level=GATE_LEVELS[1],
        parameters=(clipped, missing),
        covariance=Covariance(names=("peak_a.width",), matrix=((0.25,),)),
    )
    conforming: IntervalEstimateLike = stub
    parameter: ParameterIntervalLike = clipped
    assert parameter.lower_at_bound
    converted = GateIntervalEstimate.from_like(conforming)
    assert converted.method == stub.method
    assert converted.level == stub.level
    assert [p.model_dump() for p in converted.parameters] == [
        p.model_dump() for p in stub.parameters
    ]


def test_estimate_without_upper_at_bound_is_refused() -> None:
    truncated = TruncatedIntervalEstimate(
        method="t0_covariance",
        level=GATE_LEVELS[0],
        parameters=(
            TruncatedParameterInterval(
                name="peak_a.width",
                estimate=1.5,
                sigma=0.5,
                lower=1.0,
                upper=2.0,
                lower_at_bound=False,
            ),
        ),
        covariance=None,
    )
    with pytest.raises((AttributeError, TypeError, ValueError)):
        GateIntervalEstimate.from_like(truncated)  # ty: ignore[invalid-argument-type]  stub lacks upper_at_bound on purpose


def _kinds_of(model: FitModel) -> set[str]:
    """Return the component kinds of a model.

    Args:
        model (FitModel): The model.

    Returns:
        set[str]: Their ``kind`` discriminators.
    """
    return {c.kind for c in model.components}


def test_every_component_kind_has_a_bands_case() -> None:
    kinds = {
        get_args(cls.model_fields["kind"].annotation)[0]
        for cls in get_args(ComponentModel.__value__)
    }
    assert len(kinds) == len(get_args(ComponentModel.__value__))
    covered: set[str] = set()
    for case in CASES:
        if case.regime == "bands":
            covered |= _kinds_of(case_spec(case.name, 0).model)
    assert kinds <= covered
    assert not [gap for gap in completeness_gaps(CASES, ROWS) if "component kind" in gap]


def test_completeness_reports_a_missing_component_kind() -> None:
    without = tuple(c for c in CASES if "arctan_step" not in _kinds_of(case_spec(c.name, 0).model))
    gaps = completeness_gaps(without, ROWS)
    assert any("arctan_step" in gap for gap in gaps), gaps


def test_completeness_reports_a_method_row_without_cases() -> None:
    only_unscaled = tuple(c for c in CASES if c.name in {"G5", "G6"})
    gaps = completeness_gaps(only_unscaled, (SCALED,))
    assert any(SCALED.key in gap for gap in gaps), gaps


@pytest.mark.parametrize("row", ROWS, ids=lambda row: row.key)
def test_d4_conditional_signal_rate_is_one(d4_gate: GateResult, row: MethodRow) -> None:
    judged, signalled, kinds = _d4_oracle(row.scaling)
    assert judged > 0
    rate = _single(d4_gate, row, "D4", "signal_rate")
    assert (rate.n, rate.count) == (judged, signalled)
    assert rate.value == pytest.approx(1.0, abs=0.0)
    assert rate.passed
    floors = _floors(d4_gate, row, "D4")
    assert "non_stationary_endpoint" in floors
    for kind, floor in floors.items():
        assert floor.count == kinds.get(kind, 0), kind
        assert floor.n == judged
        assert floor.passed, floor
    _assert_floor_counts(d4_gate)
    rates = [r for r in d4_gate.signal_rates if r.method_row == row.key and r.case == "D4"]
    union = {r.conditional: r for r in rates if r.kind is None}
    assert (union[True].count, union[True].n) == (signalled, judged)
    assert union[False].n == N_D4
    assert _single(d4_gate, row, "D4", "no_exception").passed


@pytest.mark.parametrize("row", ROWS, ids=lambda row: row.key)
def test_d2_signal_rate_is_one(row: MethodRow) -> None:
    gate = run_gate(N_D2, cases=("D2",), methods=(row,))
    rate = _single(gate, row, "D2", "signal_rate")
    assert (rate.n, rate.count) == (N_D2, N_D2)
    assert rate.passed
    floors = _floors(gate, row, "D2")
    assert set(floors) == {
        "no_sigma",
        "rank_deficient",
        "component_not_required",
        "stopped_on_plateau",
    }
    assert floors["stopped_on_plateau"].count == N_D2
    assert floors["rank_deficient"].count == N_D2
    assert floors["no_sigma"].count == N_D2
    assert floors["component_not_required"].count == N_D2
    assert all(f.passed for f in floors.values()), floors
    _assert_floor_counts(gate)
    assert _single(gate, row, "D2", "no_exception").passed


def _floor_oracle(n: int, rate: float, alpha: float) -> int:
    """Return the largest ``k`` with ``P(X < k) <= alpha``, ``X ~ Binomial(n, rate)``, by scipy.

    Args:
        n (int): Judged replicates.
        rate (float): Reference rate.
        alpha (float): Tolerated false-red probability.

    Returns:
        int: From 0 (``P(X < 0) = 0``) to ``n``.
    """
    return max(k for k in range(n + 1) if float(binom.cdf(k - 1, n, rate)) <= alpha)


def floor_count_of(floor: CriterionResult) -> int:
    """Read the floor count a ``signal_kind_floor`` result states in its bound.

    Args:
        floor (CriterionResult): The result.

    Returns:
        int: ``<k>`` from ``count >= <k> (...)``.
    """
    match = re.match(r"^count >= (\d+) ", floor.bound)
    assert match is not None, floor.bound
    return int(match[1])


def _assert_floor_counts(gate: GateResult) -> None:
    """Assert every floor of a run against the scipy quantile of its recorded reference rate.

    Args:
        gate (GateResult): A run with warn rows.
    """
    floors = {(c.name, f.kind): f for c in gate.cases for f in c.signal_floors}
    checked = 0
    for result in gate.criteria:
        if result.criterion != "signal_kind_floor":
            continue
        assert result.kind is not None
        assert result.count is not None
        spec = floors[result.case, result.kind]
        expected = _floor_oracle(result.n, spec.reference_rate, spec.alpha)
        assert floor_count_of(result) == expected, result
        assert result.passed == (result.count >= expected), result
        checked += 1
    assert checked > 0


@pytest.mark.parametrize("alpha", [1e-4, 1e-2])
@pytest.mark.parametrize("rate", [0.05, 0.2601, 0.5, 0.6399, 0.7491, 0.99, 1.0])
@pytest.mark.parametrize("n", [0, 1, 5, 20, 41, 60, 338, 500, 2000])
def test_floor_count_is_the_exact_binomial_lower_quantile(
    n: int, rate: float, alpha: float
) -> None:
    expected = _floor_oracle(n, rate, alpha)
    assert floor_count(n, rate, alpha) == expected
    if 0 < expected < n:
        assert (
            float(binom.cdf(expected - 1, n, rate)) <= alpha < float(binom.cdf(expected, n, rate))
        )


def _assert_floor_killed(gate: GateResult) -> None:
    """Assert that the D4 floor of ``non_stationary_endpoint`` failed and the union did not.

    Args:
        gate (GateResult): A D4 run under a plant that silences the warning.
    """
    assert gate.release_verdict == "failed"
    for row in ROWS:
        floor = _floors(gate, row, "D4")["non_stationary_endpoint"]
        assert floor_count_of(floor) >= 1
        assert floor.count == 0
        assert not floor.passed
        assert floor in gate.misses
        assert _single(gate, row, "D4", "signal_rate").passed
        assert _single(gate, row, "D4", "no_exception").passed


def test_plant_a_zero_predicted_decrease_fails_the_d4_kind_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plant (a): the Gauss-Newton step predicts no decrease, so the warning never fires.

    The union signal rate still passes because one-iteration fits also stop unconverged or
    without a sigma (measured at N = 500: union 1.000 with and without the plant).
    The per-kind floor is what fails, and it is the evidence that a mutant which disables a
    warning fails the gate.

    Args:
        monkeypatch (pytest.MonkeyPatch): Replaces the step function for this test.
    """

    def no_decrease(scaled: Matrix, residual: Matrix) -> tuple[float, Matrix]:
        del residual
        return 0.0, np.zeros(scaled.shape[1], dtype=np.float64)

    monkeypatch.setattr(stationarity, "_gauss_newton", no_decrease)
    _assert_floor_killed(run_gate(N_D4, cases=("D4",)))


def test_plant_b_unbounded_tau_fails_the_d4_kind_floor() -> None:
    """Plant (b): ``fit_spectrum`` runs with tau raised to the largest float.

    The check then always passes and the warning never fires. The factor is not 1e6: at
    ``tau = 1e3`` most D4 warnings still fire (module docstring). The plant enters through the
    gate's ``fit`` seam, so it also holds where ``fit_spectrum`` is wrapped (mutmut).
    """

    def unbounded(request: FitRequest) -> FitResult:
        return fit_spectrum(request, tau=sys.float_info.max)

    probe = unbounded(case_request("D4", 0, "absolute"))
    assert probe.stationarity.tau == sys.float_info.max
    _assert_floor_killed(run_gate(N_D4, cases=("D4",), fit=unbounded))


def test_plant_h_every_fit_counted_as_converged_fails_the_d4_kind_floor() -> None:
    """Plant (h): the engine's report that it did not converge is lost."""

    def converged(request: FitRequest) -> FitResult:
        result = fit_spectrum(request)
        outcome = result.outcome.model_copy(update={"success": True})
        return result.model_copy(update={"outcome": outcome})

    gate = run_gate(N_D4, cases=("D4",), fit=converged)
    assert gate.release_verdict == "failed"
    for row in (ABSOLUTE, SCALED):
        floor = _floors(gate, row, "D4")["engine_not_converged"]
        assert floor_count_of(floor) >= 1
        assert (floor.count, floor.passed) == (0, False)
        assert floor in gate.misses


def test_plant_b_prime_tau_times_1e6_is_caught_by_both_rows() -> None:
    """Plant (b'): tau times 1e6. Both rows catch it.

    The scaled row loses every ``non_stationary_endpoint`` warning. On the absolute row most
    D4 warnings have a predicted decrease above 1e3 and remain, but the D4 floor is
    every judged replicate (reference rate 338/338), so the few lost ones fail it too. With a
    reference rate of 244/338 the absolute row would pass this mutant.
    """

    def loose(request: FitRequest) -> FitResult:
        return fit_spectrum(request, tau=1e6 * TAU_DEFAULT)

    gate = run_gate(N_D4, cases=("D4",), fit=loose)
    assert gate.release_verdict == "failed"
    scaled = _floors(gate, SCALED, "D4")["non_stationary_endpoint"]
    absolute = _floors(gate, ABSOLUTE, "D4")["non_stationary_endpoint"]
    assert floor_count_of(scaled) >= 1
    assert (scaled.count, scaled.passed) == (0, False)
    assert scaled in gate.misses
    assert absolute.count is not None
    assert floor_count_of(absolute) == absolute.n
    assert 0 < absolute.count < floor_count_of(absolute)
    assert not absolute.passed
    assert absolute in gate.misses


def test_plant_d_unread_engine_warnings_fail_the_d2_kind_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plant (d): the gate maps no engine warning and no verdict reason to a signal.

    So ``rank_deficient`` never fires. Every D2 replicate still lacks a sigma, so the union rate
    passes; the per-kind floor of the engine's warning is what fails.
    The T0 verdict repeats ``rank_deficient``, so the plant silences both reads.

    Args:
        monkeypatch (pytest.MonkeyPatch): Empties the gate's engine-warning map and its verdict
            read for this test.
    """

    def no_reasons(result: FitResult) -> tuple[SignalKind, ...]:
        del result
        return ()

    monkeypatch.setattr(gate_module, "_ENGINE_SIGNALS", MappingProxyType({}))
    monkeypatch.setattr(gate_module, "_verdict_signals", no_reasons)
    gate = run_gate(N_D2, cases=("D2",))
    assert gate.release_verdict == "failed"
    for row in ROWS:
        floors = _floors(gate, row, "D2")
        unread = floors["rank_deficient"]
        assert floor_count_of(unread) >= 1
        assert (unread.count, unread.passed) == (0, False)
        assert unread in gate.misses
        assert floors["no_sigma"].passed
        assert _single(gate, row, "D2", "signal_rate").passed
        assert _single(gate, row, "D2", "no_exception").passed


def test_plant_d_prime_unread_engine_warnings_alone_still_warn_through_the_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plant (d'): only the engine-warning map is emptied; the user is still warned.

    The T0 verdict names ``rank_deficient`` for every D2 replicate and the report shows it
    (`report_warnings`), so the D2 floor passes on the verdict alone. That is not a
    surviving mutant: the warning still reaches the user. Plant (d) silences both reads.

    Args:
        monkeypatch (pytest.MonkeyPatch): Empties the gate's engine-warning map for this test.
    """
    monkeypatch.setattr(gate_module, "_ENGINE_SIGNALS", MappingProxyType({}))
    gate = run_gate(N_D2, cases=("D2",))
    for row in ROWS:
        floor = _floors(gate, row, "D2")["rank_deficient"]
        assert (floor.count, floor.passed) == (N_D2, True)
    shown = {w.kind for w in report_warnings(fit_spectrum(case_request("D2", 0, "absolute")))}
    assert "rank_deficient" in shown


def test_plant_e_unread_verdict_reasons_fail_the_d1_kind_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plant (e): the gate reads no T0 verdict reason, so ``component_not_significant`` never fires.

    The D1 floor of that kind fails on both rows.

    Args:
        monkeypatch (pytest.MonkeyPatch): Makes the gate's verdict read return nothing.
    """

    def no_reasons(result: FitResult) -> tuple[SignalKind, ...]:
        del result
        return ()

    monkeypatch.setattr(gate_module, "_verdict_signals", no_reasons)
    gate = run_gate(N_D1_PLANT, cases=("D1",))
    assert gate.release_verdict == "failed"
    for row in ROWS:
        unread = _floors(gate, row, "D1")["component_not_significant"]
        assert floor_count_of(unread) >= 1
        assert (unread.count, unread.passed) == (0, False)
        assert unread in gate.misses


def test_plant_f_a_disabled_drop_one_test_fails_the_d1_kind_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plant (f): the drop-one test measures nothing, so ``component_not_required`` never fires.

    The D1 floor of that kind fails on both rows while the Wald kind still passes, so the gate
    names the disabled warning by kind.

    Args:
        monkeypatch (pytest.MonkeyPatch): Makes `drop_one_dchi2` of the fit return nothing.
    """

    def no_drops(*args: object, **kwargs: object) -> dict[str, float]:
        del args, kwargs
        return {}

    monkeypatch.setattr(run_module, "drop_one_dchi2", no_drops)
    gate = run_gate(N_D1_PLANT, cases=("D1",))
    assert gate.release_verdict == "failed"
    for row in ROWS:
        floors = _floors(gate, row, "D1")
        disabled = floors["component_not_required"]
        assert floor_count_of(disabled) >= 1
        assert (disabled.count, disabled.passed) == (0, False)
        assert disabled in gate.misses
        assert floors["component_not_significant"].passed


def test_plant_g_a_disabled_vertex_test_fails_the_d3_kind_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plant (g): no vertex is ever called undefined, so ``vertex_undefined`` never fires.

    The D3 floor of that kind fails on both rows. The 99 % signal rate still passes, because the
    engine calls the vertex poorly determined in the same fits: only the floor names the
    silent check. With that kind silent too the rate fails, since nothing else sees a flat bowl.
    Without a plant both pass.

    Args:
        monkeypatch (pytest.MonkeyPatch): Makes `undefined_vertices` return nothing in T0.
    """
    healthy = run_gate(N_D3, cases=("D3",))

    def no_vertices(*args: object) -> tuple[UndefinedVertex, ...]:
        del args
        return ()

    monkeypatch.setattr(t0_module, "undefined_vertices", no_vertices)
    gate = run_gate(N_D3, cases=("D3",))
    assert gate.release_verdict == "failed"
    for row in ROWS:
        kept = _floors(healthy, row, "D3")["vertex_undefined"]
        assert (kept.count, kept.passed) == (N_D3, True)
        assert _single(healthy, row, "D3", "signal_rate").passed
        disabled = _floors(gate, row, "D3")["vertex_undefined"]
        assert floor_count_of(disabled) >= 1
        assert (disabled.count, disabled.passed) == (0, False)
        assert disabled in gate.misses
        assert _floors(gate, row, "D3")["parameter_poorly_determined"].count == N_D3
        assert _single(gate, row, "D3", "signal_rate").passed
    monkeypatch.setattr(gate_module, "_ENGINE_SIGNALS", MappingProxyType({}))
    unseen = run_gate(N_D3, cases=("D3",))
    for row in ROWS:
        assert not _single(unseen, row, "D3", "signal_rate").passed


def test_the_d1_floor_of_component_not_required_passes_unplanted() -> None:
    gate = run_gate(N_D1_PLANT, cases=("D1",))
    for row in ROWS:
        floor = _floors(gate, row, "D1")["component_not_required"]
        assert floor_count_of(floor) >= 1
        assert floor.count is not None
        assert floor.count >= floor_count_of(floor)
        assert floor.passed


def test_the_d1_floor_of_component_not_significant_passes_unplanted() -> None:
    gate = run_gate(N_D1_PLANT, cases=("D1",))
    for row in ROWS:
        floor = _floors(gate, row, "D1")["component_not_significant"]
        assert floor_count_of(floor) >= 1
        assert floor.count is not None
        assert floor.count >= floor_count_of(floor)
        assert floor.passed
    _assert_floor_counts(gate)


def test_plant_c_raising_fit_fails_no_exception() -> None:
    """Plant (c): every fit raises; ``no_exception`` fails and nothing is skipped.

    This is NOT the evidence that a disabled warning fails the gate: a raise is not a
    silent warning. It shows that a failing fit reaches the verdict instead of vanishing.
    """
    n = 5

    def fit(request: FitRequest) -> FitResult:
        del request
        message = "planted failure"
        raise RuntimeError(message)

    gate = run_gate(n, cases=("G1",), methods=(ABSOLUTE,), fit=fit)
    assert gate.release_verdict == "failed"
    no_exception = _single(gate, ABSOLUTE, "G1", "no_exception")
    assert not no_exception.passed
    assert no_exception in gate.misses
    assert _raised(gate, ABSOLUTE, "G1") == (n, ("RuntimeError",))
    for level in LEVEL_CRITERIA:
        for got in _by_parameter(gate, ABSOLUTE, "G1", level).values():
            assert (got.count, got.n, got.passed) == (0, n, False)


def _values(model: FitModel) -> dict[str, float]:
    """Return every parameter value of a model by qualified name.

    Args:
        model (FitModel): The model.

    Returns:
        dict[str, float]: Fixed and free parameters, model order.
    """
    return {name: spec.value for name, spec in parameter_specs(model)}


def _chi2(signal: SyntheticSignal, values: Mapping[str, float]) -> float:
    """Return the chi2 of parameter values on a replicate, weighted by the true sigma.

    The model is evaluated with the numpy kernels of the scipy oracle, not with the engine.

    Args:
        signal (SyntheticSignal): The replicate: data, true per-point sigma and truth model.
        values (Mapping[str, float]): A value for every qualified parameter name.

    Returns:
        float: ``sum(((y - f) / sigma_true)^2)``.
    """
    x = np.asarray(signal.axis, dtype=np.float64)
    residual = np.asarray(signal.values, dtype=np.float64) - model_values(
        signal.spec.model, x, values
    )
    return float(np.sum((residual / np.asarray(signal.sigma, dtype=np.float64)) ** 2))


def _wrong(case: CaseName, r: int, result: FitResult) -> bool:
    """Tell whether an endpoint is a wrong minimum: chi2_end - chi2_truth > 1.

    Args:
        case (CaseName): The case.
        r (int): The replicate.
        result (FitResult): The fit of that replicate.

    Returns:
        bool: True for a wrong minimum.
    """
    signal = generate(case_spec(case, r))
    endpoint = {p.name: p.value for p in result.outcome.parameters}
    truth = _values(signal.spec.model)
    return _chi2(signal, endpoint) - _chi2(signal, truth) > DCHI2_CONDITION


def _wrong_minima(gate: GateResult, row: MethodRow, case: CaseName) -> tuple[int, int, int]:
    """Return the gate's wrong-minimum record of one row and case.

    Args:
        gate (GateResult): A gate run.
        row (MethodRow): The method row.
        case (CaseName): The case.

    Returns:
        tuple[int, int, int]: ``n_wrong``, ``n_wrong_signalled`` and ``n``.
    """
    found = [w for w in gate.wrong_minima if w.method_row == row.key and w.case == case]
    assert len(found) == 1, found
    return found[0].n_wrong, found[0].n_wrong_signalled, found[0].n


def _assert_verdict_ignores_diagnostics(gate: GateResult) -> None:
    """Assert that the release verdict follows the deciding criteria and gaps only.

    Args:
        gate (GateResult): A gate run.
    """
    deciding_failed = any(not c.passed and not c.diagnostic for c in gate.criteria)
    failed = deciding_failed or bool(gate.completeness_gaps)
    assert gate.release_verdict == ("failed" if failed else "passed")
    assert all(not c.diagnostic for c in gate.misses)


def _swap_centres(request: FitRequest) -> FitRequest:
    """Return a G2 request whose Gaussian and Lorentzian centre starts are swapped.

    Measured on G2 replicates 0 to 9, both scalings: the fit converges, reports success, keeps
    its covariance and raises no warning, at chi2_end - chi2_truth of 570 to 740. That is a
    silent wrong minimum.

    Args:
        request (FitRequest): The gate's G2 request.

    Returns:
        FitRequest: Same data and settings; centre starts exchanged.
    """
    peak = next(c for c in request.model.components if isinstance(c, GaussianPeak))
    other = next(c for c in request.model.components if isinstance(c, LorentzianPeak))
    swapped = {
        peak.id: peak.model_copy(update={"center": other.center}),
        other.id: other.model_copy(update={"center": peak.center}),
    }
    components = tuple(swapped.get(c.id, c) for c in request.model.components)
    return request.model_copy(update={"model": FitModel(components=components)})


@pytest.mark.parametrize("row", ROWS, ids=lambda row: row.key)
@pytest.mark.parametrize("case", ["G1", "G3", "G4"])
def test_wrong_minimum_classification_matches_the_numpy_oracle(
    case: CaseName, row: MethodRow
) -> None:
    """chi2_truth and chi2_end, weighted by the true sigma also on scaled rows, classify alike.

    The gate exposes the classification only as counts, so the oracle's chi2 values are
    compared through ``n_wrong`` and ``n_wrong_signalled``.

    Args:
        case (CaseName): A bands case.
        row (MethodRow): The method row.
    """
    results: dict[int, FitResult] = {}
    index = _replicates(case, row.scaling, N_COUNTING)

    def fit(request: FitRequest) -> FitResult:
        results[index[request.data.y]] = fit_spectrum(request)
        return results[index[request.data.y]]

    gate = run_gate(N_COUNTING, cases=(case,), methods=(row,), fit=fit)
    wrong = [r for r in range(N_COUNTING) if _wrong(case, r, results[r])]
    silent = [r for r in wrong if not _expected_signals(results[r])]
    assert _wrong_minima(gate, row, case) == (len(wrong), len(wrong) - len(silent), N_COUNTING)
    _assert_verdict_ignores_diagnostics(gate)


@pytest.mark.parametrize("row", ROWS, ids=lambda row: row.key)
def test_forced_wrong_minimum_stays_in_the_deciding_figures(row: MethodRow) -> None:
    """Two G2 replicates started with swapped centres land in a wrong minimum.

    They count as wrong minima, stay inside the deciding band figures over all N, and leave the
    diagnostic figures. The wrong curve leaves correlated residuals, so both rows carry
    ``correlated_residuals``. Without a sigma the large residuals make the error bars
    wide enough for ``shifted_estimates``; on the absolute row the T0 verdict's chi2 check
    names them ``chi2_inconsistent_with_sigma`` too, which the gate counts.

    Args:
        row (MethodRow): The method row.
    """
    forced = {2, 5}
    index = _replicates("G2", row.scaling, N_COUNTING)
    results: dict[int, FitResult] = {}

    def fit(request: FitRequest) -> FitResult:
        r = index[request.data.y]
        results[r] = fit_spectrum(_swap_centres(request) if r in forced else request)
        return results[r]

    gate = run_gate(N_COUNTING, cases=("G2",), methods=(row,), fit=fit)
    wrong = {r for r in range(N_COUNTING) if _wrong("G2", r, results[r])}
    assert forced <= wrong
    named = ("correlated_residuals", "shifted_estimates")
    if row.scaling == "absolute":
        named = ("chi2_inconsistent_with_sigma", "correlated_residuals")
    assert all(_expected_signals(results[r]) == named for r in forced)
    signalled = sum(bool(_expected_signals(results[r])) for r in wrong)
    assert _wrong_minima(gate, row, "G2") == (len(wrong), signalled, N_COUNTING)
    every = _oracle([results[r] for r in range(N_COUNTING)], _truth("G2"))
    right = _oracle([results[r] for r in range(N_COUNTING) if r not in wrong], _truth("G2"))
    for k, level in enumerate(LEVEL_CRITERIA):
        deciding = _by_parameter(gate, row, "G2", level)
        diagnostic = _by_parameter(gate, row, "G2", level, diagnostic=True)
        for name in _truth("G2"):
            assert (deciding[name].count, deciding[name].n) == (every[name].covering[k], N_COUNTING)
            assert (diagnostic[name].count, diagnostic[name].n) == (
                right[name].covering[k],
                N_COUNTING - len(wrong),
            )
    rate = _single(gate, row, "G2", "wrong_minimum_signal_rate")
    assert (rate.count, rate.n) == (signalled, len(wrong))
    assert rate.passed == (signalled >= math.ceil(Fraction("0.99") * len(wrong)))
    assert rate.passed
    assert any(not c.passed for c in gate.criteria if c.diagnostic)
    _assert_verdict_ignores_diagnostics(gate)


def test_wrong_minimum_signal_rate_is_absent_without_wrong_minima() -> None:
    gate = run_gate(N_COUNTING, cases=("G1",), methods=(ABSOLUTE,))
    n_wrong, _, _ = _wrong_minima(gate, ABSOLUTE, "G1")
    found = _by_parameter(gate, ABSOLUTE, "G1", "wrong_minimum_signal_rate")
    assert (found == {}) == (n_wrong == 0)


def test_start_rules_have_the_fixed_defaults() -> None:
    gate = run_gate(2, cases=("G1",), methods=(ABSOLUTE,))
    assert gate.cases == CASES
    for case in CASES:
        rule: StartRule = case.start
        assert rule.stream == START_STREAM_OFFSET + case.stream
        assert rule.clip_to_bounds
        if case.name == "D4":
            assert rule.max_iterations == 1
        if case.regime == "bands":
            assert (rule.rel_scale, rule.center_scale) == (0.05, 0.1)
            solver = "lm" if case.name == "L1" else "trf"
            assert (rule.max_iterations, rule.tolerance, rule.solver) == (200, 1e-12, solver)


_SIGMA_KINDS: Final = (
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
"""Kinds whose ``sigma`` is an axis width."""


def _width(component: ComponentModel) -> float | None:
    """Return the true width of a component that has one.

    Args:
        component (ComponentModel): A component of the truth model.

    Returns:
        float | None: ``sigma`` of a peak, step or resonance, ``gamma`` of a Fano resonance,
            the mean side width of a split peak, ``center * sigma`` of a log-normal (its
            ``sigma`` is a width in ln x); None for a background.
    """
    if isinstance(component, SplitPearson7Peak | SplitGaussianPeak):
        return (component.sigma_l.value + component.sigma_r.value) / 2.0
    if isinstance(component, LogNormalPeak):
        return component.center.value * component.sigma.value
    if isinstance(component, FanoResonance):
        return component.gamma.value
    if isinstance(component, _SIGMA_KINDS):
        return component.sigma.value
    return None


def _clip(value: float, spec: ParameterSpec) -> float:
    """Clip a start into the bounds of its spec.

    Args:
        value (float): The drawn start.
        spec (ParameterSpec): Bounds.

    Returns:
        float: ``min(max(value, min), max)``.
    """
    lower = -math.inf if spec.min is None else spec.min
    upper = math.inf if spec.max is None else spec.max
    return min(max(value, lower), upper)


def _regenerate(rule: StartRule, case: CaseName, r: int, scaling: Scaling) -> FitRequest:
    """Rebuild a gate request from the recorded start rule alone.

    The rule with its draw order: one generator
    ``numpy.random.default_rng(replicate_seed(BASE_SEED, rule.stream, r))``, one standard
    normal per free parameter in model order. A centre draws ``truth + center_scale * width *
    z`` with the component's true width; every other parameter draws ``truth * (1 + rel_scale
    * z)``. Fixed parameters keep their truth. Every start is clipped into its bounds.

    Args:
        rule (StartRule): The recorded rule.
        case (CaseName): The case.
        r (int): The replicate.
        scaling (Scaling): ``absolute`` keeps the true sigma, ``scaled`` drops it.

    Returns:
        FitRequest: The request the rule describes.
    """
    signal = generate(case_spec(case, r))
    stated = 0.5 if case == "D5" else 1.0
    rng = np.random.default_rng(replicate_seed(BASE_SEED, rule.stream, r))
    components: list[ComponentModel] = []
    for component in signal.spec.model.components:
        width = _width(component)
        updates: dict[str, ParameterSpec] = {}
        for name, spec in component_parameters(component):
            if not spec.vary:
                continue
            z = float(rng.standard_normal())
            if name == "center" and width is not None:
                drawn = spec.value + rule.center_scale * width * z
            else:
                drawn = spec.value * (1.0 + rule.rel_scale * z)
            value = _clip(drawn, spec) if rule.clip_to_bounds else drawn
            updates[name] = spec.model_copy(update={"value": value})
        components.append(component.model_copy(update=updates))
    data = FitData(
        x=signal.axis,
        y=signal.values,
        sigma=tuple(stated * s for s in signal.sigma) if scaling == "absolute" else None,
        axis_unit="1",
        value_unit="1",
    )
    kind = LmSettings if rule.solver == "lm" else TrfSettings
    settings = kind(iteration_limit=rule.max_iterations, convergence_tolerance=rule.tolerance)
    model = FitModel(components=tuple(components), ties=signal.spec.model.ties)
    return FitRequest(model=model, data=data, settings=settings)


def test_recorded_start_rule_regenerates_the_requests_bit_for_bit() -> None:
    """Every request of the gate follows from the start rule recorded in `GateResult.cases`.

    A `QuadraticBackground` vertex has no component width, so it draws like a background
    parameter, ``truth * (1 + rel_scale * z)``, as the `StartRule` docstring says.
    """
    gate = run_gate(2, cases=("G1",), methods=(ABSOLUTE,))
    checked = 0
    for case in gate.cases:
        scalings: tuple[Scaling, ...] = (
            ("absolute", "scaled") if case.scaled_applicable else ("absolute",)
        )
        for scaling in scalings:
            for r in (0, 4):
                assert case_request(case.name, r, scaling) == _regenerate(
                    case.start, case.name, r, scaling
                ), (case.name, scaling, r)
                checked += 1
    assert checked > 0


def test_d1_truth_is_two_half_gaussians_on_the_g1_curve() -> None:
    model = case_spec("D1", 0).model
    peaks = [c for c in model.components if isinstance(c, GaussianPeak)]
    assert len(peaks) == 2
    for peak in peaks:
        assert (peak.amplitude.value, peak.center.value, peak.sigma.value) == (50.0, 50.0, 4.0)
    x = np.linspace(0.0, 100.0, 401)
    g1 = scenario_spec("G1", replicate=0).model
    assert model_values(model, x, _values(model)) == pytest.approx(
        model_values(g1, x, _values(g1)), abs=1e-12
    )
    for r in range(3):
        starts = [
            c
            for c in case_request("D1", r, "absolute").model.components
            if isinstance(c, GaussianPeak)
        ]
        assert starts[0].center.value != starts[1].center.value
        assert starts[0].amplitude.value != starts[1].amplitude.value


N_AT_BOUND: Final = 20


def _at_bound(
    output: MethodOutput, name: str, *, at_bound: bool, edges: tuple[float, float] | None = None
) -> MethodOutput:
    """Mark one parameter's interval at every level as ending at an upper bound.

    Args:
        output (MethodOutput): The method's output for one replicate.
        name (str): The qualified parameter name.
        at_bound (bool): The value of ``upper_at_bound``.
        edges (tuple[float, float] | None): New ``(lower, upper)``; None keeps the edges.

    Returns:
        MethodOutput: The output with that interval changed.
    """
    update: dict[str, float | bool] = {"upper_at_bound": at_bound}
    if edges is not None:
        update |= {"lower": edges[0], "upper": edges[1]}
    estimates = tuple(
        estimate.model_copy(
            update={
                "parameters": tuple(
                    p.model_copy(update=update) if p.name == name else p
                    for p in estimate.parameters
                )
            }
        )
        for estimate in output.estimates
    )
    return output.model_copy(update={"estimates": estimates})


def test_at_bound_intervals_count_in_coverage_with_their_real_cover_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An interval that ends at a bound stays in the denominator and covers as it does."""
    name = case_truth("G1")[0].name
    plain = run_gate(N_AT_BOUND, cases=("G1",), methods=(ABSOLUTE,))
    monkeypatch.setattr(
        gate_module, "t0_current", lambda result: _at_bound(t0_current(result), name, at_bound=True)
    )
    clipped = run_gate(N_AT_BOUND, cases=("G1",), methods=(ABSOLUTE,))
    for level in LEVEL_CRITERIA:
        before = _by_parameter(plain, ABSOLUTE, "G1", level)[name]
        after = _by_parameter(clipped, ABSOLUTE, "G1", level)[name]
        assert (after.count, after.n, after.passed) == (before.count, N_AT_BOUND, before.passed)
    counts = [a for a in clipped.at_bound if a.case == "G1" and a.parameter == name]
    assert [a.n_at_bound for a in counts] == [N_AT_BOUND, N_AT_BOUND]
    assert [a.n_covering for a in counts] == [
        _by_parameter(plain, ABSOLUTE, "G1", level)[name].count for level in LEVEL_CRITERIA
    ]


def test_a_method_that_clips_most_intervals_cannot_pass_coverage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """3 free intervals (2 covering) and 17 non-covering at a bound is 2 of 20, not 2 of 3."""
    truth = case_truth("G1")[0]
    seen: list[int] = []

    def clipping(result: FitResult) -> MethodOutput:
        index = len(seen)
        seen.append(index)
        output = t0_current(result)
        if index < 3:
            edges = (
                (truth.value - 1.0, truth.value + 1.0)
                if index < 2
                else (truth.value + 1.0, truth.value + 2.0)
            )
            return _at_bound(output, truth.name, at_bound=False, edges=edges)
        return _at_bound(
            output, truth.name, at_bound=True, edges=(truth.value + 1.0, truth.value + 2.0)
        )

    monkeypatch.setattr(gate_module, "t0_current", clipping)
    gate = run_gate(N_AT_BOUND, cases=("G1",), methods=(ABSOLUTE,))
    assert len(seen) == N_AT_BOUND
    cov68 = _by_parameter(gate, ABSOLUTE, "G1", "coverage_68")[truth.name]
    assert (cov68.count, cov68.n, cov68.passed) == (2, N_AT_BOUND, False)
    first = next(a for a in gate.at_bound if a.case == "G1" and a.parameter == truth.name)
    assert (first.n_at_bound, first.n_covering) == (N_AT_BOUND - 3, 0)


def test_coverage_reports_its_interval_population(monkeypatch: pytest.MonkeyPatch) -> None:
    """The n stays every replicate; ``intervals`` counts the closed intervals behind the count.

    Replicates 0-2 lose the parameter's interval, 3-4 get an open upper end, 5 ends at a bound.
    """
    name = case_truth("G1")[0].name
    seen: list[int] = []

    def thinning(result: FitResult) -> MethodOutput:
        index = len(seen)
        seen.append(index)
        output = t0_current(result)
        if index < 3:
            estimates = tuple(
                e.model_copy(
                    update={"parameters": tuple(p for p in e.parameters if p.name != name)}
                )
                for e in output.estimates
            )
            return output.model_copy(update={"estimates": estimates})
        if index < 5:
            estimates = tuple(
                e.model_copy(
                    update={
                        "parameters": tuple(
                            p.model_copy(update={"upper": None}) if p.name == name else p
                            for p in e.parameters
                        )
                    }
                )
                for e in output.estimates
            )
            return output.model_copy(update={"estimates": estimates})
        return _at_bound(output, name, at_bound=index == 5)

    monkeypatch.setattr(gate_module, "t0_current", thinning)
    gate = run_gate(N_AT_BOUND, cases=("G1",), methods=(ABSOLUTE,))
    for level in LEVEL_CRITERIA:
        cov = _by_parameter(gate, ABSOLUTE, "G1", level)[name]
        assert (cov.n, cov.intervals, cov.at_bound) == (N_AT_BOUND, N_AT_BOUND - 5, 1)
    pull = next(
        c
        for c in gate.criteria
        if c.case == "G1" and c.parameter == name and c.criterion == "pull_sd"
    )
    assert (pull.intervals, pull.at_bound) == (None, None)


def test_t0_closed_intervals_are_the_pull_population() -> None:
    """For t0_current an interval is closed exactly when its sigma exists, as a pull needs.

    The ``intervals`` of the coverage pins are the n of ``pull_sd``, which holds only while the two
    counts are the same.
    """
    gate = run_gate(N_AT_BOUND, cases=("G1", "D1"), methods=(ABSOLUTE,))
    pulls = {(c.case, c.parameter): c.n for c in gate.criteria if c.criterion == "pull_sd"}
    checked = 0
    for c in gate.criteria:
        if c.criterion in LEVEL_CRITERIA:
            assert c.intervals == pulls[c.case, c.parameter], (c.case, c.parameter)
            checked += 1
    assert checked > 0
