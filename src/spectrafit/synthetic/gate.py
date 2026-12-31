r"""The coverage gate: recovery, coverage and warning-firing per sigma method.

`run_gate` fits seeded replicates of the fixed cases and judges each sigma-method row against fixed
limits. Nothing here prints; the log is ``spectrafit.synthetic.gate`` and is silent by default.

`spectrafit.synthetic.gate_cases` lists the cases, each with its components, its seed stream and its
regime: ``bands`` for a case whose intervals must cover, ``warn`` for one whose fits must warn.

Starts come from the stream ``1000 + stream`` of `replicate_seed`: one standard normal ``z`` per
free parameter in model order. Amplitudes, widths and background parameters start at
``truth * (1 + 0.05 z)`` (0.20 for D4); the centre of a peak at ``truth + 0.1 sigma z`` with
its own true width; every start is clipped into its bounds. A quadratic vertex is a background
parameter, so it follows the relative rule.

Counting rules, per method row and case:

- bands: ``bias = mean(est - truth)`` and ``SD_emp`` (ddof 1) over the replicates with an
  estimate; ``|bias| <= 0.1 SD_emp``; ``|bias / truth| <= 0.01`` only for a parameter whose
  component has S/N > 50 (a background uses the case's largest peak S/N) and truth != 0;
  coverage of the Wald or profile interval at 68.27 % and 95 % over ALL N replicates, in
  [0.64, 0.73] and [0.93, 0.97] (at N = 500: counts 320 to 365 and 465 to 485); a missing
  interval or a replicate that raised does not cover; an interval that ends at a bound stays
  in that figure as it is and is also counted in `AtBoundCount`;
  ``pull = (est - truth) / sigma`` over the replicates with a sigma, SD in [0.90, 1.10].
- warn: at least 99 % of the judged replicates carry a signal (D4: only those whose endpoint
  chi2 exceeds the reference chi2 by more than 1), plus one `SignalFloor` per signal kind.
  The union alone would let a silenced warning pass behind another one.
- every row: no replicate raised.

- warn with reported bands (G3, G7): as warn, and a silent wrong minimum still decides; the band
  figures stand beside the verdict as diagnostics.

The sigma methods are rows keyed ``method_id/scaling``: `t0_current` on every case,
`t1_profile` on T1 and D9 and `t0_sandwich` (HC0) on H1 and H2 (`_METHOD_CASES`); on G1, G5 and
G6 the HC0 figures are diagnostics (`_REPORTED_ONLY`).

What the bounds allow. For a method that is exactly calibrated, one parameter leaves a band by
chance with these probabilities (binomial for the counts, normal for the bias and the pull SD):

| N | coverage 68 % | coverage 95 % | bias | pull SD |
|---|---|---|---|---|
| 500 | 2.8e-2 | 3.0e-2 | 2.5e-2 | 1.6e-3 |
| 2000 | 2.4e-5 | 4.5e-5 | 7.7e-6 | 2.5e-10 |

So a run at N = 500 without any miss is not to be expected: the 32 coverage criteria of the T1
profile rows alone give about 0.9 chance misses, and the sum over the gate is why the misses list
has ``sampling`` entries at N = 500. At N = 2000 the same 32 criteria give about 1e-3, so there the
clause can be met and a miss of such a method is most likely real. That holds only where the true
value lies well inside its band. Two figures need care:

- Relative bias: a miss by chance has the probability :math:`2\Phi(-0.01\,|\theta|\sqrt{N} / s)`
  with s the standard error of one fit. Up to :math:`s = 0.1\,|\theta|` it is no more likely than
  that of the bias row; wherever it is judged it stays below 1e-3 at N = 2000.
- The HC0 error is right for many points only: it takes the noise from residuals the fit has made
  smaller. Its 95 % interval of the amplitude covers (40000 linearised fits or more):

| Case | points | true coverage 95 % | chance miss at N = 2000 |
|---|---|---|---|
| G1 | 401 | 0.937 | 0.09 |
| G5 | 401 | 0.931 | 0.43 |
| G6 | 401 | 0.933 | 0.30 |
| H1 | 1601 | 0.946 | 9e-4 |
| H2 | 1601 | 0.944 | 3e-3 |

On 401 points a run cannot tell a correct HC0 error from a miss, so H1 and H2 decide and the three
others are reported.

Two cases cannot meet the bands at any N and must warn instead: on G7 (AR(1), rho 0.5) an interval
for independent noise is too short by
:math:`\sqrt{(1 + \rho) / (1 - \rho)} = 1.73`, a pull SD far above 1.10, and on G3 the curvature of
the weak shoulder gives a bias of about 0.2 SD_emp, twice the bound, in scipy as well.
"""

import logging
import math
import multiprocessing
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import cache, partial
from types import MappingProxyType
from typing import Final, Literal, Protocol, Self, assert_never, get_args

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, model_validator

from spectrafit.assess.profile import profile_likelihood
from spectrafit.fitting import FitRequest, FitResult, TrfSettings, fit_spectrum
from spectrafit.fitting.sigma_policy import parameter_sigmas
from spectrafit.fitting.types import EngineWarningKind, Solver
from spectrafit.model.components import (
    ComponentModel,
    FitModel,
    component_parameters,
    qualified,
)
from spectrafit.model.templates.library import template_entries
from spectrafit.project.uncertainty import (
    GATE_LEVELS,
    Covariance,
    Interval,
    Sigma,
    Uncertainty,
    UncertaintyMethod,
    coverage_quantile,
    quantile_family,
)
from spectrafit.signal import nearest_index
from spectrafit.synthetic.gate_cases import (
    _CASE_BY_NAME,
    CASES,
    CENTRED_KINDS,
    CaseName,
    GateCase,
    GateError,
    Regime,
    Scaling,
    SignalFloor,
    SignalKind,
    StartRule,
    _case_inputs,
    _request,
    _settings,
    _start_model,
    case_request,
    case_spec,
    case_truth,
    floor_count,
)
from spectrafit.synthetic.generate import generate
from spectrafit.synthetic.scenarios import BASE_SEED
from spectrafit.synthetic.spec import SyntheticSignal

__all__ = [
    "CASES",
    "COVERAGE_BANDS",
    "GATE_LEVELS",
    "GATE_VERSION",
    "METHOD_T0_CURRENT",
    "METHOD_T0_SANDWICH",
    "METHOD_T1_PROFILE",
    "PULL_BAND",
    "AtBoundCount",
    "CaseName",
    "Criterion",
    "CriterionResult",
    "EstimateColumn",
    "EstimateSink",
    "FitFunction",
    "GateCase",
    "GateError",
    "GateIntervalEstimate",
    "GateParameterInterval",
    "GateResult",
    "IntervalEstimateLike",
    "MethodOutput",
    "MethodRow",
    "ParameterIntervalLike",
    "RaisedCount",
    "Regime",
    "Scaling",
    "SignalFloor",
    "SignalKind",
    "SignalRate",
    "StartRule",
    "Verdict",
    "WrongMinimumCount",
    "case_request",
    "case_spec",
    "case_truth",
    "completeness_gaps",
    "coverage_count_band",
    "fit_one",
    "run_gate",
    "t0_current",
    "t0_sandwich",
    "t1_profile",
]

_LOG = logging.getLogger(__name__)

_ENGINE_SIGNALS: Final[Mapping[EngineWarningKind, SignalKind]] = MappingProxyType(
    {
        "rank_deficient": "rank_deficient",
        "parameter_at_bound": "parameter_at_bound",
        "ill_conditioned": "ill_conditioned",
        "parameter_poorly_determined": "parameter_poorly_determined",
    }
)
"""The engine warnings that are gate signals, by name; `_NO_GATE_SIGNAL` holds all others."""

_NO_GATE_SIGNAL: Final[Mapping[EngineWarningKind, str]] = MappingProxyType(
    {
        "no_dof": "it names no parameter, and no gate case has as few points as parameters",
        "noise_scale_uncertain": "only a joint fit gives it, and the gate fits one spectrum at a "
        "time; tests/test_joint_noise.py holds its must-warn case",
        "other": "it stands for a kind of a newer engine that this version does not know",
    }
)
"""The engine warnings that are no gate signal, each with its reason.

Every member of `EngineWarningKind` is in this table or in `_ENGINE_SIGNALS`, never in both;
tests/test_gate_registry.py fails for a new kind until it is put in one of them."""

_WARNED: Final[tuple[SignalKind, ...]] = ("correlated_residuals", "stopped_on_plateau")
"""The warnings of SpectraFit that are gate signals and no reason of the T0 verdict."""

type Vector = npt.NDArray[np.float64]
"""A 1-D float64 array."""

type Criterion = Literal[
    "bias_over_sd",
    "relative_bias",
    "coverage_68",
    "coverage_95",
    "pull_sd",
    "signal_rate",
    "signal_kind_floor",
    "no_exception",
    "wrong_minimum_signal_rate",
]
"""What a `CriterionResult` judges."""

type Verdict = Literal["passed", "failed"]
"""The outcome of a criterion or of the gate."""

GATE_VERSION: Final = 7
"""Version of the cases and criteria; bump on any change to either."""

METHOD_ID: Final = "synthetic-coverage-gate"
"""Identifier of the gate as a method."""

type MethodId = Literal["t0_current", "t1_profile_likelihood", "t0_sandwich"]
"""A sigma method of the gate; a new method is a new member, and ty finds its cases."""

METHOD_T0_CURRENT: Final[MethodId] = "t0_current"
"""Method id of the T0 covariance interval, read from one `FitResult`."""

METHOD_T1_PROFILE: Final[MethodId] = "t1_profile_likelihood"
"""Method id of the bound-aware profile likelihood."""

METHOD_T0_SANDWICH: Final[MethodId] = "t0_sandwich"
"""Method id of the robust (HC0) error the doors show beside the sigma of a fit without sigma."""

_METHOD_CASES: Final[Mapping[MethodId, frozenset[CaseName]]] = MappingProxyType(
    {
        METHOD_T1_PROFILE: frozenset({"T1", "D9"}),
        METHOD_T0_SANDWICH: frozenset({"G1", "G5", "G6", "H1", "H2"}),
    }
)
"""The cases of a method that does not run on every case.

A profile costs about 80 refits per fit, so it runs on T1, for its coverage, and on D9, whose
two parameters on 41 points are cheap, for the warnings only a profile gives. The HC0 error
exists for noise of changing size: it runs on H1 and H2, where one noise level is a wrong
assumption, on their 401-point originals G5 and G6, and on G1 with white noise."""

_PROFILE_ONLY: Final[frozenset[CaseName]] = frozenset({"D9"})
"""The cases built for a warning of the profile; its floors would fail on every other method."""

_REPORTED_ONLY: Final[Mapping[MethodId, frozenset[CaseName]]] = MappingProxyType(
    {METHOD_T0_SANDWICH: frozenset({"G1", "G5", "G6"})}
)
"""The bands cases whose band figures a method reports without being judged by them.

The true HC0 coverage there lies so near the lower edge of the 95 % band that a miss at N = 2000
says nothing (table in the module docstring). A wrong minimum or an exception still decides."""

_ROW_OF_METHOD: Final[Mapping[UncertaintyMethod, MethodId | None]] = MappingProxyType(
    {
        "t0_covariance": METHOD_T0_CURRENT,
        "t1_profile_likelihood": METHOD_T1_PROFILE,
        "t0_correlated_noise": None,
        "t2b_parametric_bootstrap": None,
        "t2b_residual_bootstrap": None,
        "t2b_block_bootstrap": None,
    }
)
"""The gate method that tests each sigma method; None for one the gate does not run."""

_METHODS_OF_KIND: Final[Mapping[SignalKind, frozenset[UncertaintyMethod]]] = MappingProxyType(
    {
        "bootstrap_refit_failed": frozenset(
            {"t2b_parametric_bootstrap", "t2b_residual_bootstrap", "t2b_block_bootstrap"}
        )
    }
)
"""The kinds that only some sigma methods can give.

Such a kind needs no floor while none of its methods has code (`_ROW_OF_METHOD`): nothing gives the
warning, so no case can show it. With a row, the kind is a gap."""

_FLOOR_N: Final = 500
"""The smallest N the gate is judged at; a floor of 0 there cannot fail (`floor_count`)."""

_BIAS_OVER_SD: Final = 0.1
_RELATIVE_BIAS: Final = 0.01
_RELATIVE_BIAS_SNR: Final = 50.0
COVERAGE_BANDS: Final[tuple[tuple[float, float], tuple[float, float]]] = (
    (0.64, 0.73),
    (0.93, 0.97),
)
"""The coverage bands, one per `GATE_LEVELS` entry, same order."""
_MIN_SAMPLE: Final = 2
_WRONG_MINIMUM_DCHI2: Final = 1.0
PULL_BAND: Final = (0.90, 1.10)
"""The band of the pull standard deviation."""
_SIGNAL_RATE: Final = 0.99
_SIGNAL_PERCENT: Final = 99
"""`_SIGNAL_RATE` in whole percent, so the rate rule compares integers exactly."""
_CHUNKS_PER_WORKER: Final = 4


class ParameterIntervalLike(Protocol):
    """Read-only view of one parameter's interval; a method's parameter entry fits it."""

    @property
    def name(self) -> str:
        """Qualified parameter name."""
        ...

    @property
    def estimate(self) -> float:
        """The point estimate."""
        ...

    @property
    def sigma(self) -> float | None:
        """Standard error, or None."""
        ...

    @property
    def lower(self) -> float | None:
        """Lower end, or None."""
        ...

    @property
    def upper(self) -> float | None:
        """Upper end, or None."""
        ...

    @property
    def lower_at_bound(self) -> bool:
        """Whether the lower end sits at a parameter bound."""
        ...

    @property
    def upper_at_bound(self) -> bool:
        """Whether the upper end sits at a parameter bound."""
        ...


class IntervalEstimateLike(Protocol):
    """Read-only view of the intervals of one method at one level."""

    @property
    def method(self) -> str:
        """Method name."""
        ...

    @property
    def level(self) -> float:
        """Coverage level, strictly between 0 and 1."""
        ...

    @property
    def parameters(self) -> Sequence[ParameterIntervalLike]:
        """One interval per free parameter, in model order."""
        ...


class GateParameterInterval(BaseModel):
    """One parameter's interval as the gate reads it.

    Attributes:
        name (str): Qualified parameter name.
        estimate (float): Point estimate; finite.
        sigma (PositiveFloat | None): Standard error; None when there is none.
        lower (float | None): Lower end; None when there is none.
        upper (float | None): Upper end; None when there is none.
        lower_at_bound (bool): The lower end sits at a parameter bound.
        upper_at_bound (bool): The upper end sits at a parameter bound.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    estimate: float = Field(allow_inf_nan=False)
    sigma: PositiveFloat | None = Field(default=None, allow_inf_nan=False)
    lower: float | None = Field(default=None, allow_inf_nan=False)
    upper: float | None = Field(default=None, allow_inf_nan=False)
    lower_at_bound: bool = False
    upper_at_bound: bool = False

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        """Require ``lower <= upper`` when both are given.

        Returns:
            Self: The unchanged interval.

        Raises:
            ValueError: The ends are reversed.
        """
        if self.lower is not None and self.upper is not None and self.lower > self.upper:
            message = f"lower {self.lower} is above upper {self.upper} for {self.name}"
            raise ValueError(message)
        return self


class GateIntervalEstimate(BaseModel):
    """The intervals of one method at one level.

    Attributes:
        method (str): Method name.
        level (float): Coverage level, strictly between 0 and 1.
        parameters (tuple[GateParameterInterval, ...]): One per free parameter, model order.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    method: str = Field(min_length=1)
    level: float = Field(gt=0.0, lt=1.0)
    parameters: tuple[GateParameterInterval, ...]

    @classmethod
    def from_like(cls, estimate: IntervalEstimateLike) -> Self:
        """Copy an interval estimate by field access.

        Args:
            estimate (IntervalEstimateLike): Anything with the protocol's fields.

        Returns:
            Self: The gate's own frozen copy.
        """
        return cls(
            method=estimate.method,
            level=estimate.level,
            parameters=tuple(
                GateParameterInterval(
                    name=p.name,
                    estimate=p.estimate,
                    sigma=p.sigma,
                    lower=p.lower,
                    upper=p.upper,
                    lower_at_bound=p.lower_at_bound,
                    upper_at_bound=p.upper_at_bound,
                )
                for p in estimate.parameters
            ),
        )


class MethodOutput(BaseModel):
    """What a method gives for one replicate: intervals per level and its signals.

    Attributes:
        estimates (tuple[GateIntervalEstimate, ...]): One per `GATE_LEVELS`, same order.
        signals (tuple[SignalKind, ...]): The signals that fired, sorted and unique.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    estimates: tuple[GateIntervalEstimate, ...]
    signals: tuple[SignalKind, ...] = ()

    @model_validator(mode="after")
    def _levels_and_signals(self) -> Self:
        """Require one estimate per coverage level and sorted, unique signals.

        Returns:
            Self: The unchanged output.

        Raises:
            ValueError: A level is missing or out of order, or the signals are not canonical.
        """
        if tuple(e.level for e in self.estimates) != GATE_LEVELS:
            message = f"estimates must be one per level {GATE_LEVELS}, in that order"
            raise ValueError(message)
        if self.signals != tuple(sorted(set(self.signals))):
            message = "signals must be sorted and unique"
            raise ValueError(message)
        return self


class MethodRow(BaseModel):
    """A sigma-method row: a method and the scaling its fits use.

    Attributes:
        method_id (MethodId): The method.
        scaling (Scaling): Absolute (true sigma given) or scaled (no sigma).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    method_id: MethodId
    scaling: Scaling

    @property
    def key(self) -> str:
        """The row id, ``<method_id>/<scaling>``.

        Returns:
            str: The key used in `CriterionResult.method_row`.
        """
        return f"{self.method_id}/{self.scaling}"

    def applies(self, case: GateCase) -> bool:
        """Tell whether the row runs on a case.

        Args:
            case (GateCase): The case.

        Returns:
            bool: The method has the case, and a scaled row a case with one noise level. The HC0
                error is read from fits without sigma only, whatever the noise is.
        """
        if case.name not in _METHOD_CASES.get(self.method_id, {case.name}):
            return False
        if case.name in _PROFILE_ONLY and self.method_id != METHOD_T1_PROFILE:
            return False
        if self.method_id == METHOD_T0_SANDWICH:
            return self.scaling == "scaled"
        return self.scaling == "absolute" or case.scaled_applicable

    def decides(self, case: GateCase) -> bool:
        """Tell whether the bands judge the row on a case.

        Args:
            case (GateCase): The case.

        Returns:
            bool: The row runs on a bands case that its method does not only report.
        """
        reported = case.name in _REPORTED_ONLY.get(self.method_id, ())
        return case.regime == "bands" and self.applies(case) and not reported


_DEFAULT_METHODS: Final[tuple[MethodRow, ...]] = (
    MethodRow(method_id=METHOD_T0_CURRENT, scaling="absolute"),
    MethodRow(method_id=METHOD_T0_CURRENT, scaling="scaled"),
    MethodRow(method_id=METHOD_T1_PROFILE, scaling="absolute"),
    MethodRow(method_id=METHOD_T1_PROFILE, scaling="scaled"),
    MethodRow(method_id=METHOD_T0_SANDWICH, scaling="scaled"),
)
"""The rows run by default: every sigma method SpectraFit ships."""

type FitFunction = Callable[[FitRequest], FitResult]
"""The fit seam: one request in, one result out."""


def fit_one(request: FitRequest) -> FitResult:
    """Fit one request with `fit_spectrum`; the one seam a batch API replaces.

    Args:
        request (FitRequest): Model with start values, data and settings.

    Returns:
        FitResult: The fit with its stationarity check.
    """
    return fit_spectrum(request)


def _diagonal_sigmas(covariance: Covariance | None, names: Sequence[str]) -> list[float | None]:
    """Return the square roots of the covariance diagonal for ``names``.

    Args:
        covariance (Covariance | None): The engine's covariance.
        names (Sequence[str]): Parameter names.

    Returns:
        list[float | None]: Per name: sqrt of the diagonal; None when the covariance, the
            name or the entry is missing, or the entry is not positive.
    """
    if covariance is None:
        return [None] * len(names)
    position = {name: i for i, name in enumerate(covariance.names)}
    sigmas: list[float | None] = []
    for name in names:
        i = position.get(name)
        entry = None if i is None else covariance.matrix[i][i]
        sigmas.append(None if entry is None or entry <= 0.0 else math.sqrt(entry))
    return sigmas


def _verdict_signals(result: FitResult) -> tuple[SignalKind, ...]:
    """Return the T0 verdict reasons the user is shown, as gate signals of the same name.

    The gate reads them from `FitResult.shown_warnings`, the tuple the report, its JSON and the
    CLI show, not from the verdict itself: a reason that is computed but not shown can never
    count. A replicate that carries a shown reason is not silent.

    Args:
        result (FitResult): A result built by `fit_spectrum`.

    Returns:
        tuple[SignalKind, ...]: The verdict's reasons that the user is shown, in its order.
    """
    shown = {warning.kind for warning in result.shown_warnings}
    return tuple(reason for reason in result.uncertainty.verdict.reasons if reason in shown)


def t0_current(result: FitResult) -> MethodOutput:
    """Read the covariance interval and the signals off one fit; nothing is inferred.

    The interval is the Wald interval ``estimate -+ q(level) sigma`` with ``q`` from
    `coverage_quantile`, the one the library reports: the normal quantile when the data
    carry a sigma, the Student t quantile at the fit's degrees of freedom when they do not. It is
    never clipped, so no end is at a bound. Signals: ``non_stationary_endpoint`` for that
    warning, ``engine_not_converged`` for an unsuccessful outcome, ``no_covariance`` when the
    engine gives no covariance at all, ``no_sigma`` when a free parameter has no sigma, and the
    engine's own warnings by name (`_ENGINE_SIGNALS`). A rank-deficient fit reports a covariance
    with empty rows and names the parameters, so ``rank_deficient`` and ``parameter_at_bound`` carry
    it, not ``no_covariance``. Every reason of the fit's T0 verdict is a signal of the same name
    (`_verdict_signals`): the gate counts what the product tells the user, so a fit the verdict
    calls ``component_not_significant`` is not silent.

    Args:
        result (FitResult): A result built by `fit_spectrum`.

    Returns:
        MethodOutput: One estimate per `GATE_LEVELS` and the signals.

    Raises:
        UncertaintyError: The data carry no sigma and the fit has no degree of freedom.
    """  # noqa: DOC502  # raised by coverage_quantile
    outcome = result.outcome
    names = [p.name for p in outcome.parameters if p.vary]
    sigmas = _diagonal_sigmas(outcome.covariance, names)
    return MethodOutput(
        estimates=_wald(result, METHOD_T0_CURRENT, sigmas), signals=_fit_signals(result, sigmas)
    )


def _wald(
    result: FitResult, method: MethodId, sigmas: Sequence[float | None]
) -> tuple[GateIntervalEstimate, ...]:
    """Return the Wald intervals of the free parameters at every coverage level.

    Args:
        result (FitResult): The fit.
        method (MethodId): The method the sigmas come from.
        sigmas (Sequence[float | None]): One per free parameter, in model order.

    Returns:
        tuple[GateIntervalEstimate, ...]: One per `GATE_LEVELS`; no end where there is no sigma.

    Raises:
        UncertaintyError: The data carry no sigma and the fit has no degree of freedom.
    """  # noqa: DOC502  # raised by coverage_quantile
    free = [p for p in result.outcome.parameters if p.vary]
    family = quantile_family("absolute" if result.request.data.sigma is not None else "scaled")
    estimates: list[GateIntervalEstimate] = []
    for level in GATE_LEVELS:
        z = coverage_quantile(level, family, result.stationarity.dof)
        estimates.append(
            GateIntervalEstimate(
                method=method,
                level=level,
                parameters=tuple(
                    GateParameterInterval(
                        name=p.name,
                        estimate=p.value,
                        sigma=s,
                        lower=None if s is None else p.value - z * s,
                        upper=None if s is None else p.value + z * s,
                    )
                    for p, s in zip(free, sigmas, strict=True)
                ),
            )
        )
    return tuple(estimates)


def _fit_signals(result: FitResult, sigmas: Sequence[float | None]) -> tuple[SignalKind, ...]:
    """Return the signals a fit carries, whatever sigma method reads it.

    Args:
        result (FitResult): The fit.
        sigmas (Sequence[float | None]): The covariance sigmas of its free parameters.

    Returns:
        tuple[SignalKind, ...]: Sorted and unique.
    """
    outcome = result.outcome
    signals: set[SignalKind] = set()
    if any(w.kind == "non_stationary_endpoint" for w in result.warnings):
        signals.add("non_stationary_endpoint")
    shown = {w.kind for w in result.shown_warnings}
    signals.update(kind for kind in _WARNED if kind in shown)
    if not outcome.success:
        signals.add("engine_not_converged")
    if outcome.covariance is None:
        signals.add("no_covariance")
    if any(s is None for s in sigmas):
        signals.add("no_sigma")
    signals.update(_ENGINE_SIGNALS[w.kind] for w in outcome.warnings if w.kind in _ENGINE_SIGNALS)
    signals.update(_verdict_signals(result))
    return tuple(sorted(signals))


def t0_sandwich(result: FitResult) -> MethodOutput:
    """Read the robust (HC0) error the doors show, and the signals, off one fit.

    The interval is the Wald interval of `t0_current` with the HC0 error in place of the sigma.
    Only a fit without a given sigma has one; elsewhere the parameter has no interval.

    Args:
        result (FitResult): A result built by `fit_spectrum`.

    Returns:
        MethodOutput: One estimate per `GATE_LEVELS` and the signals of the fit.

    Raises:
        UncertaintyError: The data carry no sigma and the fit has no degree of freedom.
    """  # noqa: DOC502  # raised by coverage_quantile
    outcome = result.outcome
    names = [p.name for p in outcome.parameters if p.vary]
    shown = {
        p.name: p.robust.value
        for p in parameter_sigmas(outcome, result.uncertainty).parameters
        if p.robust is not None
    }
    robust = [shown.get(name) or None for name in names]
    return MethodOutput(
        estimates=_wald(result, METHOD_T0_SANDWICH, robust),
        signals=_fit_signals(result, _diagonal_sigmas(outcome.covariance, names)),
    )


def t1_profile(result: FitResult) -> MethodOutput:
    """Profile every free parameter of a fit and read its intervals and signals.

    An edge that is a bound keeps its flag, so the interval stays in the coverage with its real
    cover status. A level with an open side has no interval and does not cover.

    Args:
        result (FitResult): A result built by `fit_spectrum`.

    Returns:
        MethodOutput: One estimate per `GATE_LEVELS`; the signals of the fit and the reasons of the
            profile's own verdict.
    """
    outcome = result.outcome
    names = [p.name for p in outcome.parameters if p.vary]
    profile = profile_likelihood(result)
    rows = [p for p in profile.parameters if p.name in names]
    signals = set(_fit_signals(result, _diagonal_sigmas(outcome.covariance, names)))
    signals.update(profile.verdict.reasons)
    return MethodOutput(
        estimates=tuple(
            GateIntervalEstimate(
                method=METHOD_T1_PROFILE,
                level=level,
                parameters=tuple(
                    _profiled(row.name, row.estimate, row.sigma, row.intervals, level)
                    for row in rows
                ),
            )
            for level in GATE_LEVELS
        ),
        signals=tuple(sorted(signals)),
    )


def _profiled(
    name: str,
    estimate: float,
    sigma: Uncertainty,
    intervals: Sequence[Interval],
    level: float,
) -> GateParameterInterval:
    """Return one parameter's profile interval at one level as the gate reads it.

    Args:
        name (str): Qualified parameter name.
        estimate (float): The point estimate.
        sigma (Uncertainty): The profile's sigma, or the reason there is none.
        intervals (Sequence[Interval]): The closed intervals of the parameter.
        level (float): The level asked for.

    Returns:
        GateParameterInterval: Without ends where the profile did not close at the level.
    """
    found = next((i for i in intervals if i.level == level), None)
    value = sigma.value if isinstance(sigma, Sigma) else None
    if found is None:
        return GateParameterInterval(name=name, estimate=estimate, sigma=value)
    return GateParameterInterval(
        name=name,
        estimate=estimate,
        sigma=value,
        lower=found.lower,
        upper=found.upper,
        lower_at_bound=found.lower_at_bound,
        upper_at_bound=found.upper_at_bound,
    )


class CriterionResult(BaseModel):
    """One judged criterion.

    Attributes:
        method_row (str): The row key, ``method_id/scaling``.
        case (CaseName): The case.
        parameter (str): Qualified parameter name, or ``*`` for a case-level criterion.
        criterion (Criterion): What was judged.
        kind (SignalKind | None): The signal kind of a `signal_kind_floor`; else None.
        value (float | None): The measured value; None when it cannot be computed.
        count (int | None): The count behind a rate or floor; else None.
        n (int): How many replicates the value rests on.
        bound (str): The acceptance bound in words.
        passed (bool): Whether the bound holds.
        diagnostic (bool): A figure over a subset, shown beside the verdict and never deciding it.
        status (Literal['stated', 'proposed']): ``proposed`` for a criterion that may change
            (the wrong-minimum signal rate); it still counts for the verdict.
        intervals (int | None): Coverage only: replicates whose interval at this level has both
            ends. ``n`` stays every replicate; this is the interval population behind the
            count, so a lost or opened interval shows as a change of it.
        at_bound (int | None): Coverage only: of those, intervals with an end at a bound.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    method_row: str
    case: CaseName
    parameter: str
    criterion: Criterion
    kind: SignalKind | None = None
    value: float | None
    count: int | None = None
    n: int = Field(ge=0)
    bound: str
    passed: bool
    diagnostic: bool = False
    status: Literal["stated", "proposed"] = "stated"
    intervals: int | None = Field(default=None, ge=0)
    at_bound: int | None = Field(default=None, ge=0)


class AtBoundCount(BaseModel):
    """Intervals with an end at a bound; they stay in the coverage figure and are counted here too.

    Attributes:
        method_row (str): The row key.
        case (CaseName): The case.
        parameter (str): Qualified parameter name.
        level (float): The interval level.
        n_at_bound (int): Replicates whose interval has an end at a bound.
        n_covering (int): Of those, how many cover the truth.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    method_row: str
    case: CaseName
    parameter: str
    level: float
    n_at_bound: int = Field(ge=0)
    n_covering: int = Field(ge=0)


class RaisedCount(BaseModel):
    """Replicates whose fit or adapter raised; each is a non-covering trial.

    Attributes:
        method_row (str): The row key.
        case (CaseName): The case.
        count (int): Number of replicates that raised.
        exception_types (tuple[str, ...]): The exception class names, sorted, unique.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    method_row: str
    case: CaseName
    count: int = Field(ge=1)
    exception_types: tuple[str, ...]


class WrongMinimumCount(BaseModel):
    """Replicates whose endpoint is a wrong minimum, and how many of them carried a signal.

    An endpoint is a wrong minimum when ``chi2_end - chi2_truth > 1``: chi2 of the endpoint
    minus chi2 of the true parameters, both on the same data with the true per-point sigma.

    Attributes:
        method_row (str): The row key.
        case (CaseName): The case.
        n_wrong (int): Replicates ending in a wrong minimum.
        n_wrong_signalled (int): Of those, how many carry at least one signal.
        n (int): Replicates with an endpoint.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    method_row: str
    case: CaseName
    n_wrong: int = Field(ge=0)
    n_wrong_signalled: int = Field(ge=0)
    n: int = Field(ge=0)


class SignalRate(BaseModel):
    """How many replicates of a warn row carried a signal kind; reporting only.

    Attributes:
        method_row (str): The row key.
        case (CaseName): The case.
        kind (SignalKind | None): The signal kind; None counts a replicate with any signal.
        count (int): Replicates with the signal.
        n (int): Replicates counted: all of them, or the judged ones when ``conditional``.
        conditional (bool): ``n`` counts only the replicates the case judges (D4).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    method_row: str
    case: CaseName
    kind: SignalKind | None
    count: int = Field(ge=0)
    n: int = Field(ge=0)
    conditional: bool


class GateResult(BaseModel):
    """The gate's verdict with every number behind it.

    Attributes:
        n (int): Replicates per case.
        base_seed (int): The base seed.
        criteria (tuple[CriterionResult, ...]): Every judged criterion.
        at_bound (tuple[AtBoundCount, ...]): Intervals that end at a bound; the coverage
            figures hold them too.
        raised (tuple[RaisedCount, ...]): Rows with replicates that raised.
        wrong_minima (tuple[WrongMinimumCount, ...]): Wrong-minimum counts per bands row.
        signal_rates (tuple[SignalRate, ...]): Signal rates per warn row, conditional and not.
        cases (tuple[GateCase, ...]): The full case table, with floors and start rules.
        release_verdict (Verdict): Failed if any criterion failed or a gap exists.
        completeness_gaps (tuple[str, ...]): What SpectraFit ships and the gate does not cover.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    n: int = Field(ge=1)
    base_seed: int
    criteria: tuple[CriterionResult, ...]
    at_bound: tuple[AtBoundCount, ...]
    raised: tuple[RaisedCount, ...]
    wrong_minima: tuple[WrongMinimumCount, ...] = ()
    signal_rates: tuple[SignalRate, ...] = ()
    cases: tuple[GateCase, ...] = ()
    release_verdict: Verdict
    completeness_gaps: tuple[str, ...] = ()

    @property
    def misses(self) -> tuple[CriterionResult, ...]:
        """The deciding criteria that failed; diagnostic figures are never misses.

        Returns:
            tuple[CriterionResult, ...]: In report order.
        """
        return tuple(c for c in self.criteria if not c.passed and not c.diagnostic)


class EstimateColumn(BaseModel):
    """The estimate and the sigma of one parameter in every replicate of one row and case.

    Attributes:
        method_row (str): The row key, ``method_id/scaling``.
        case (CaseName): The case.
        parameter (str): Qualified parameter name.
        estimates (tuple[float | None, ...]): By replicate number; None where the replicate raised.
        sigmas (tuple[float | None, ...]): The standard errors, same order; None where the
            replicate raised or the method gives none.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    method_row: str
    case: CaseName
    parameter: str
    estimates: tuple[float | None, ...]
    sigmas: tuple[float | None, ...]


type EstimateSink = Callable[[tuple[EstimateColumn, ...]], None]
"""Takes the estimates of a run, one column per row, case and parameter."""


def coverage_count_band(n: int, low: float, high: float) -> tuple[int, int]:
    """Return the integer counts ``k`` with ``low <= k / n <= high``.

    The bounds are read as the decimals they print as, so 0.73 * 500 is exactly 365.

    Args:
        n (int): Number of trials, at least 1.
        low (float): Lower bound of the share, in [0, 1].
        high (float): Upper bound of the share, from ``low`` to 1.

    Returns:
        tuple[int, int]: Smallest and largest count inside the band; the first is above the
            second when no count fits.

    Raises:
        GateError: ``n`` or a bound is out of range.

    Examples:
        >>> coverage_count_band(500, 0.64, 0.73)
        (320, 365)
    """
    if n < 1 or not 0.0 <= low <= high <= 1.0:
        problem = f"cannot band n = {n} with [{low}, {high}]"
        raise GateError(problem, "pass n >= 1 and 0 <= low <= high <= 1")
    return math.ceil(Fraction(repr(low)) * n), math.floor(Fraction(repr(high)) * n)


def _kinds_of(model: FitModel) -> frozenset[str]:
    """Return the component kinds of a model.

    Args:
        model (FitModel): The model.

    Returns:
        frozenset[str]: The kind of each component.
    """
    return frozenset(c.kind for c in model.components)


def _all_kinds() -> tuple[str, ...]:
    """Return every component kind of the `ComponentModel` union.

    Returns:
        tuple[str, ...]: Read from the ``kind`` Literal of each class.
    """
    return tuple(
        str(get_args(cls.model_fields["kind"].annotation)[0])
        for cls in get_args(ComponentModel.__value__)
    )


def _nominal_kinds(case: CaseName) -> frozenset[str]:
    """Return the component kinds of a case without fitting its template.

    Args:
        case (CaseName): The case.

    Returns:
        frozenset[str]: T1 has the kinds of E1 by construction.
    """
    return _kinds_of(_case_inputs("E1" if case == "T1" else case)[1])


def _can_occur(kind: SignalKind) -> bool:
    """Tell whether anything SpectraFit ships can give a signal.

    Args:
        kind (SignalKind): The signal.

    Returns:
        bool: False for a kind that only sigma methods without code give (`_METHODS_OF_KIND`).
    """
    methods = _METHODS_OF_KIND.get(kind)
    return methods is None or any(_ROW_OF_METHOD[method] is not None for method in methods)


def completeness_gaps(cases: Sequence[GateCase], methods: Sequence[MethodRow]) -> tuple[str, ...]:
    """Name what the gate does not cover.

    What SpectraFit ships is read from its own registries, not from a list of the gate:

    - every component kind of the `ComponentModel` union, every solver and every shipped template
      needs a bands case;
    - every sigma method that has code needs a row (`_ROW_OF_METHOD`), and every row a bands case
      that decides it (`MethodRow.decides`);
    - every signal kind needs a floor that can fail at N = 500: with a floor of 0 a mutant that
      silences the warning would pass. A kind that only methods without code can give is left out
      (`_METHODS_OF_KIND`).

    Args:
        cases (Sequence[GateCase]): The cases that run.
        methods (Sequence[MethodRow]): The method rows that run.

    Returns:
        tuple[str, ...]: One line per gap; empty when complete.
    """
    bands = [c for c in cases if c.regime == "bands"]
    kinds: set[str] = set()
    for case in bands:
        kinds |= _nominal_kinds(case.name)
    solvers = {c.start.solver for c in bands}
    templates = {c.template for c in bands}
    run = {row.method_id for row in methods}
    guarded = {
        f.kind
        for c in cases
        for f in c.signal_floors
        if floor_count(_FLOOR_N, f.reference_rate, f.alpha) > 0
    }
    gaps = [
        f"component kind {kind} has no bands case" for kind in _all_kinds() if kind not in kinds
    ]
    gaps += [
        f"method row {row.key} has no bands case"
        for row in methods
        if not any(row.decides(c) for c in bands)
    ]
    gaps += [
        f"sigma method {name} has no row"
        for name, row_id in _ROW_OF_METHOD.items()
        if row_id is not None and row_id not in run
    ]
    gaps += [
        f"solver {solver} has no bands case"
        for solver in get_args(Solver.__value__)
        if solver not in solvers
    ]
    gaps += [
        f"template {entry.name} has no bands case"
        for entry in template_entries()
        if entry.name not in templates
    ]
    gaps += [
        f"signal kind {kind} has no floor that can fail at N = {_FLOOR_N}"
        for kind in get_args(SignalKind.__value__)
        if kind not in guarded and _can_occur(kind)
    ]
    return tuple(gaps)


def _nearest_point(axis: npt.NDArray[np.float64], value: float) -> int:
    """Return the index of the axis point nearest a coordinate; ties go to the lower index.

    A coordinate outside the axis (case D2 has a centre at 300 on [0, 100]) belongs to the
    nearest end. The one index rule is `spectrafit.signal.nearest_index`.

    Args:
        axis (npt.NDArray[np.float64]): The axis, strictly monotonic and finite.
        value (float): The coordinate.

    Returns:
        int: The index of the nearest point.
    """
    return nearest_index(axis, float(np.clip(value, axis.min(), axis.max())))


@cache
def _parameter_snr(case: CaseName) -> dict[str, float]:
    """Return the S/N each free parameter's component has in a case.

    A peak component has ``|amplitude| / sigma_noise`` at its centre; a background uses the
    case's largest peak S/N.

    Args:
        case (CaseName): The case.

    Returns:
        dict[str, float]: By qualified parameter name.
    """
    signal = generate(case_spec(case, 0))
    axis = np.asarray(signal.axis)
    snr: dict[str, float] = {}
    for component in signal.spec.model.components:
        if isinstance(component, CENTRED_KINDS):
            index = _nearest_point(axis, component.center.value)
            value = abs(component.amplitude.value) / signal.sigma[index]
        else:
            value = _CASE_BY_NAME[case].snr
        for name, _ in component_parameters(component):
            snr[qualified(component, name)] = value
    return snr


def _crit(  # noqa: PLR0913  # one keyword per field of the stored result
    row: str,
    case: CaseName,
    parameter: str,
    criterion: Criterion,
    bound: str,
    *,
    value: float | None,
    n: int,
    passed: bool,
    count: int | None = None,
    kind: SignalKind | None = None,
    diagnostic: bool = False,
    intervals: int | None = None,
    at_bound: int | None = None,
) -> CriterionResult:
    """Build one `CriterionResult`.

    Args:
        row (str): The method row key.
        case (CaseName): The case.
        parameter (str): The parameter, or ``*``.
        criterion (Criterion): The criterion.
        bound (str): The bound in words.
        value (float | None): The measured value.
        n (int): How many replicates the value rests on.
        passed (bool): Whether the bound holds.
        count (int | None): The count behind the value.
        kind (SignalKind | None): The signal kind of a floor.
        diagnostic (bool): The figure is a diagnostic over a subset.
        intervals (int | None): Coverage only: the closed intervals behind the count.
        at_bound (int | None): Coverage only: of those, intervals with an end at a bound.

    Returns:
        CriterionResult: The result; the wrong-minimum rate is marked ``proposed``.
    """
    return CriterionResult(
        method_row=row,
        case=case,
        parameter=parameter,
        criterion=criterion,
        kind=kind,
        value=value,
        count=count,
        n=n,
        bound=bound,
        passed=passed,
        diagnostic=diagnostic,
        status="proposed" if criterion == "wrong_minimum_signal_rate" else "stated",
        intervals=intervals,
        at_bound=at_bound,
    )


class _Record(BaseModel):
    """What one replicate gave for one case and method row.

    Attributes:
        case (CaseName): The case.
        row (MethodRow): The method row.
        replicate (int): The replicate number.
        output (MethodOutput | None): The method's output; None when the replicate raised.
        exception_type (str | None): The exception class name when it raised.
        delta_chi2 (float | None): Endpoint chi2 minus reference chi2 (D4 only).
        chi2_excess (float | None): Endpoint chi2 minus chi2 of the true parameters.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    case: CaseName
    row: MethodRow
    replicate: int
    output: MethodOutput | None = None
    exception_type: str | None = None
    delta_chi2: float | None = None
    chi2_excess: float | None = None

    @property
    def wrong_minimum(self) -> bool:
        """Whether the endpoint is a wrong minimum.

        Returns:
            bool: ``chi2_excess > 1``; False without an endpoint.
        """
        return self.chi2_excess is not None and self.chi2_excess > _WRONG_MINIMUM_DCHI2


def _bands_results(
    case: GateCase, row: MethodRow, records: Sequence[_Record], *, diagnostic: bool = False
) -> tuple[list[CriterionResult], list[AtBoundCount]]:
    """Judge a bands case for one method row, parameter by parameter.

    Bias, relative bias and pull use the replicates that produced an estimate; coverage keeps
    all of them in the denominator, so a replicate that raised is a non-covering trial. An
    interval that ends at a parameter bound counts with its real cover status and is also
    counted apart in `AtBoundCount`. Each coverage criterion also carries its
    interval population: the closed intervals and, of those, the ones at a bound.

    Args:
        case (GateCase): The case.
        row (MethodRow): The method row.
        records (Sequence[_Record]): One per replicate, in replicate order.
        diagnostic (bool): Mark every figure diagnostic (a subset of the replicates).

    Returns:
        tuple[list[CriterionResult], list[AtBoundCount]]: The criteria and the at-bound counts.
    """
    crit = partial(_crit, diagnostic=diagnostic)
    results: list[CriterionResult] = []
    at_bound: list[AtBoundCount] = []
    snr = _parameter_snr(case.name)
    for truth in case_truth(case.name):
        name = truth.name
        levels = [[_find(r.output, k, name) for r in records] for k in range(len(GATE_LEVELS))]
        have = [i for i in levels[0] if i is not None]
        estimates = np.array([i.estimate for i in have])
        m = int(estimates.size)
        bias_sd = _bias_over_sd(estimates, truth.value) if m >= _MIN_SAMPLE else None
        results.append(
            crit(
                row.key,
                case.name,
                name,
                "bias_over_sd",
                "|bias| <= 0.1 SD_emp",
                value=bias_sd,
                n=m,
                passed=bias_sd is not None and abs(bias_sd) <= _BIAS_OVER_SD,
            )
        )
        if snr[name] > _RELATIVE_BIAS_SNR and truth.value != 0.0:
            rel = float(np.mean(estimates) - truth.value) / truth.value if m else None
            results.append(
                crit(
                    row.key,
                    case.name,
                    name,
                    "relative_bias",
                    "|bias/truth| <= 0.01",
                    value=rel,
                    n=m,
                    passed=rel is not None and abs(rel) <= _RELATIVE_BIAS,
                )
            )
        else:
            _LOG.info(
                "%s %s %s: no relative-bias clause (S/N %.3g, truth %g)",
                row.key,
                case.name,
                name,
                snr[name],
                truth.value,
            )
        for k, level in enumerate(GATE_LEVELS):
            low, high = COVERAGE_BANDS[k]
            n_bound = n_cover_bound = n_covering = n_closed = 0
            for interval in levels[k]:
                if interval is None:
                    continue
                n_closed += interval.lower is not None and interval.upper is not None
                covers = _covers(interval, truth.value)
                n_covering += covers
                if interval.lower_at_bound or interval.upper_at_bound:
                    n_bound += 1
                    n_cover_bound += covers
            at_bound.append(
                AtBoundCount(
                    method_row=row.key,
                    case=case.name,
                    parameter=name,
                    level=level,
                    n_at_bound=n_bound,
                    n_covering=n_cover_bound,
                )
            )
            denominator = len(records)
            lo_count, hi_count = coverage_count_band(max(denominator, 1), low, high)
            results.append(
                crit(
                    row.key,
                    case.name,
                    name,
                    "coverage_68" if k == 0 else "coverage_95",
                    f"[{low}, {high}]",
                    value=n_covering / denominator if denominator else None,
                    count=n_covering,
                    n=denominator,
                    passed=denominator > 0 and lo_count <= n_covering <= hi_count,
                    intervals=n_closed,
                    at_bound=n_bound,
                )
            )
        pulls = np.array(
            [(i.estimate - truth.value) / i.sigma for i in have if i.sigma is not None]
        )
        sd = float(np.std(pulls, ddof=1)) if pulls.size >= _MIN_SAMPLE else None
        results.append(
            crit(
                row.key,
                case.name,
                name,
                "pull_sd",
                "[0.9, 1.1]",
                value=sd,
                n=int(pulls.size),
                passed=sd is not None and PULL_BAND[0] <= sd <= PULL_BAND[1],
            )
        )
    return results, at_bound


def _wrong_minimum_results(
    case: GateCase, row: MethodRow, records: Sequence[_Record]
) -> tuple[WrongMinimumCount, list[CriterionResult]]:
    """Count the wrong minima of a bands row and judge how many of them carry a signal.

    The criterion exists only where a wrong minimum occurred. It is ``proposed``: it may
    change, and it counts for the verdict.

    Args:
        case (GateCase): The case.
        row (MethodRow): The method row.
        records (Sequence[_Record]): One per replicate.

    Returns:
        tuple[WrongMinimumCount, list[CriterionResult]]: The counts, and the one criterion
            or none.
    """
    wrong = [r for r in records if r.wrong_minimum]
    signalled = sum(1 for r in wrong if r.output is not None and r.output.signals)
    count = WrongMinimumCount(
        method_row=row.key,
        case=case.name,
        n_wrong=len(wrong),
        n_wrong_signalled=signalled,
        n=sum(1 for r in records if r.chi2_excess is not None),
    )
    if not wrong:
        return count, []
    criterion = _crit(
        row.key,
        case.name,
        "*",
        "wrong_minimum_signal_rate",
        f">= {_SIGNAL_RATE}",
        value=signalled / len(wrong),
        count=signalled,
        n=len(wrong),
        passed=signalled * 100 >= _SIGNAL_PERCENT * len(wrong),
    )
    return count, [criterion]


def _find(output: MethodOutput | None, level_index: int, name: str) -> GateParameterInterval | None:
    """Return the interval of one parameter at one level, or None.

    Args:
        output (MethodOutput | None): The replicate's output; None when it raised.
        level_index (int): Index into `GATE_LEVELS`.
        name (str): Qualified parameter name.

    Returns:
        GateParameterInterval | None: None when the replicate has no output or no such name.
    """
    if output is None:
        return None
    for interval in output.estimates[level_index].parameters:
        if interval.name == name:
            return interval
    return None


def _estimate_columns(
    case: GateCase, row: MethodRow, records: Sequence[_Record]
) -> list[EstimateColumn]:
    """Collect the estimates and sigmas of one method row on one case.

    Args:
        case (GateCase): The case.
        row (MethodRow): The method row.
        records (Sequence[_Record]): One per replicate, in replicate order.

    Returns:
        list[EstimateColumn]: One per free parameter, in model order; empty when every replicate
            raised, since none names the parameters then.
    """
    output = next((r.output for r in records if r.output is not None), None)
    names = [] if output is None else [p.name for p in output.estimates[0].parameters]
    columns: list[EstimateColumn] = []
    for name in names:
        found = [_find(r.output, 0, name) for r in records]
        columns.append(
            EstimateColumn(
                method_row=row.key,
                case=case.name,
                parameter=name,
                estimates=tuple(None if i is None else i.estimate for i in found),
                sigmas=tuple(None if i is None else i.sigma for i in found),
            )
        )
    return columns


def _bias_over_sd(estimates: Vector, truth: float) -> float | None:
    """Return ``mean(est - truth) / SD_emp`` with the sample SD.

    Args:
        estimates (Vector): At least two estimates.
        truth (float): The true value.

    Returns:
        float | None: None when the SD is zero.
    """
    sd = float(np.std(estimates, ddof=1))
    return None if sd == 0.0 else float(np.mean(estimates) - truth) / sd


def _covers(interval: GateParameterInterval, truth: float) -> bool:
    """Say whether an interval covers the truth; a missing end does not cover.

    Args:
        interval (GateParameterInterval): The interval.
        truth (float): The true value.

    Returns:
        bool: ``lower <= truth <= upper``.
    """
    return (
        interval.lower is not None
        and interval.upper is not None
        and (interval.lower <= truth <= interval.upper)
    )


def _judged(case: GateCase, records: Sequence[_Record]) -> list[_Record]:
    """Return the replicates a warn case judges.

    Args:
        case (GateCase): The case.
        records (Sequence[_Record]): One per replicate.

    Returns:
        list[_Record]: All of them, or for a conditional case those whose endpoint chi2
            exceeds the reference chi2 by more than the condition.
    """
    if case.conditional_dchi2 is None:
        return list(records)
    return [
        r for r in records if r.delta_chi2 is not None and r.delta_chi2 > case.conditional_dchi2
    ]


def _signals_of(records: Sequence[_Record]) -> list[tuple[SignalKind, ...]]:
    """Return the signals of each replicate; a replicate that raised has none.

    Args:
        records (Sequence[_Record]): The replicates.

    Returns:
        list[tuple[SignalKind, ...]]: One tuple per replicate.
    """
    return [() if r.output is None else r.output.signals for r in records]


def _signal_rates(
    case: GateCase, row: MethodRow, records: Sequence[_Record], *, conditional: bool
) -> list[SignalRate]:
    """Count the replicates with any signal and with each kind that occurred or has a floor.

    Args:
        case (GateCase): The case.
        row (MethodRow): The method row.
        records (Sequence[_Record]): The replicates counted.
        conditional (bool): Whether these are the judged replicates of a conditional case.

    Returns:
        list[SignalRate]: The any-signal rate first, then the kinds in declaration order.
    """
    signals = _signals_of(records)
    wanted = {f.kind for f in case.signal_floors} | {k for s in signals for k in s}
    kinds: list[SignalKind | None] = [
        None,
        *(k for k in get_args(SignalKind.__value__) if k in wanted),
    ]
    return [
        SignalRate(
            method_row=row.key,
            case=case.name,
            kind=kind,
            count=sum(1 for s in signals if (bool(s) if kind is None else kind in s)),
            n=len(signals),
            conditional=conditional,
        )
        for kind in kinds
    ]


def _warn_results(
    case: GateCase, row: MethodRow, records: Sequence[_Record]
) -> tuple[list[CriterionResult], list[SignalRate]]:
    """Judge a warn case for one method row: the union rate and one floor per kind.

    Args:
        case (GateCase): The case.
        row (MethodRow): The method row.
        records (Sequence[_Record]): One per replicate.

    Returns:
        tuple[list[CriterionResult], list[SignalRate]]: The signal rate and the per-kind
            floors, and the reported rates (all replicates, and the judged ones when the
            case is conditional).
    """
    judged = _judged(case, records)
    n = len(judged)
    signals = _signals_of(judged)
    any_signal = sum(1 for s in signals if s)
    rates = _signal_rates(case, row, records, conditional=False)
    if case.conditional_dchi2 is not None:
        rates += _signal_rates(case, row, judged, conditional=True)
    results = [
        _crit(
            row.key,
            case.name,
            "*",
            "signal_rate",
            f">= {_SIGNAL_RATE}",
            value=any_signal / n if n else None,
            count=any_signal,
            n=n,
            passed=n > 0 and any_signal * 100 >= _SIGNAL_PERCENT * n,
        )
    ]
    for floor in case.signal_floors:
        count = sum(1 for s in signals if floor.kind in s)
        needed = floor_count(n, floor.reference_rate, floor.alpha)
        results.append(
            _crit(
                row.key,
                case.name,
                "*",
                "signal_kind_floor",
                f"count >= {needed} (Binomial({n}, {floor.reference_rate:.4g}) "
                f"lower {floor.alpha:g} quantile)",
                value=count / n if n else None,
                count=count,
                n=n,
                passed=count >= needed,
                kind=floor.kind,
            )
        )
    return results, rates


def _raised(row: MethodRow, case: CaseName, records: Sequence[_Record]) -> RaisedCount | None:
    """Count the replicates of a row that raised.

    Args:
        row (MethodRow): The method row.
        case (CaseName): The case.
        records (Sequence[_Record]): One per replicate.

    Returns:
        RaisedCount | None: None when nothing raised.
    """
    types = sorted({r.exception_type for r in records if r.exception_type is not None})
    count = sum(1 for r in records if r.exception_type is not None)
    if not count:
        return None
    return RaisedCount(method_row=row.key, case=case, count=count, exception_types=tuple(types))


class _Job(BaseModel):
    """A chunk of replicates of one case for every method row.

    Attributes:
        case (CaseName): The case.
        start (int): First replicate.
        stop (int): One past the last replicate.
        base_seed (int): The base seed.
        methods (tuple[MethodRow, ...]): The rows to run.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    case: CaseName
    start: int
    stop: int
    base_seed: int
    methods: tuple[MethodRow, ...]


def _adapt(row: MethodRow, result: FitResult) -> MethodOutput:
    """Apply the row's method to a fit.

    Args:
        row (MethodRow): The method row.
        result (FitResult): The fit.

    Returns:
        MethodOutput: The method's intervals and signals.
    """
    match row.method_id:
        case "t0_current":
            return t0_current(result)
        case "t1_profile_likelihood":
            return t1_profile(result)
        case "t0_sandwich":
            return t0_sandwich(result)
        case _:
            assert_never(row.method_id)


def _variance(signal: SyntheticSignal) -> float:
    """Return the noise variance of a homoscedastic signal.

    Args:
        signal (SyntheticSignal): The data with its true per-point sigma.

    Returns:
        float: The squared mean true sigma.
    """
    return float(np.mean(signal.sigma)) ** 2


def _chi2_excess(signal: SyntheticSignal, result: FitResult, scaling: Scaling) -> float:
    """Return how far the endpoint's objective lies above that of the true parameters.

    Each row is compared in the objective its fit minimises. The absolute row weights by the true
    sigma. The scaled row weights every point alike, in units of the mean noise variance; with one
    noise level both are chi2.

    Args:
        signal (SyntheticSignal): The data, its clean curve and true sigma.
        result (FitResult): The fit.
        scaling (Scaling): The row's scaling.

    Returns:
        float: ``chi2_end - chi2_truth``; at a global minimum it is not positive.
    """
    residual = np.asarray(signal.values) - np.asarray(signal.clean)
    if scaling == "scaled":
        return (result.outcome.rss - float(residual @ residual)) / _variance(signal)
    weighted = residual / np.asarray(signal.sigma)
    return result.outcome.rss - float(weighted @ weighted)


def _run_job(job: _Job, fit: FitFunction) -> tuple[_Record, ...]:
    """Run one chunk: fit every replicate and row, catching what a fit or adapter raises.

    Args:
        job (_Job): The chunk.
        fit (FitFunction): The fit seam.

    Returns:
        tuple[_Record, ...]: One record per replicate and applicable row, in replicate order.
    """
    case = _CASE_BY_NAME[job.case]
    records: list[_Record] = []
    for replicate in range(job.start, job.stop):
        signal = generate(case_spec(job.case, replicate, base_seed=job.base_seed))
        start = _start_model(job.case, replicate, job.base_seed)
        variance = _variance(signal)
        for row in job.methods:
            if not row.applies(case):
                continue
            request = _request(signal, start, row.scaling, _settings(job.case), case.stated_sigma)
            try:
                result = fit(request)
                output = _adapt(row, result)
                delta = None
                excess = (
                    _chi2_excess(signal, result, row.scaling)
                    if case.regime == "bands" or case.reports_bands
                    else None
                )
                if case.conditional_dchi2 is not None:
                    reference = fit(
                        _request(signal, _case_inputs(job.case)[1], row.scaling, TrfSettings())
                    )
                    scale = variance if row.scaling == "scaled" else 1.0
                    delta = (result.outcome.rss - reference.outcome.rss) / scale
            except Exception as error:  # noqa: BLE001  # a raise is counted, never skipped
                records.append(
                    _Record(
                        case=job.case,
                        row=row,
                        replicate=replicate,
                        exception_type=type(error).__name__,
                    )
                )
                _LOG.info("%s %s replicate %d raised %s", row.key, job.case, replicate, error)
                continue
            records.append(
                _Record(
                    case=job.case,
                    row=row,
                    replicate=replicate,
                    output=output,
                    delta_chi2=delta,
                    chi2_excess=excess,
                )
            )
    return tuple(records)


class _Judged(BaseModel):
    """The judgement of one method row on one case.

    Attributes:
        criteria (tuple[CriterionResult, ...]): Deciding and diagnostic criteria.
        at_bound (tuple[AtBoundCount, ...]): At-bound counts.
        raised (RaisedCount | None): The raised replicates, if any.
        wrong (WrongMinimumCount | None): The wrong-minimum counts of a bands row.
        signal_rates (tuple[SignalRate, ...]): Reported signal rates of a warn row.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    criteria: tuple[CriterionResult, ...]
    at_bound: tuple[AtBoundCount, ...] = ()
    raised: RaisedCount | None = None
    wrong: WrongMinimumCount | None = None
    signal_rates: tuple[SignalRate, ...] = ()


def _judge(case: GateCase, row: MethodRow, records: Sequence[_Record]) -> _Judged:
    """Judge one method row on one case.

    Args:
        case (GateCase): The case.
        row (MethodRow): The method row.
        records (Sequence[_Record]): One per replicate, in replicate order.

    Returns:
        _Judged: Criteria by regime, the raised count and, where bands are judged or reported,
            the wrong minima.
    """
    criteria: list[CriterionResult] = []
    at_bound: list[AtBoundCount] = []
    wrong: WrongMinimumCount | None = None
    rates: list[SignalRate] = []
    if case.regime == "bands":
        decides = row.decides(case)
        criteria, at_bound = _bands_results(case, row, records, diagnostic=not decides)
        wrong, wrong_criteria = _wrong_minimum_results(case, row, records)
        criteria += wrong_criteria
        if decides and wrong.n_wrong:
            right = [r for r in records if not r.wrong_minimum]
            criteria += _bands_results(case, row, right, diagnostic=True)[0]
    else:
        criteria, rates = _warn_results(case, row, records)
        if case.reports_bands:
            figures, at_bound = _bands_results(case, row, records, diagnostic=True)
            wrong, wrong_criteria = _wrong_minimum_results(case, row, records)
            criteria += [*wrong_criteria, *figures]
    raised = _raised(row, case.name, records)
    raised_n = 0 if raised is None else raised.count
    criteria.append(
        _crit(
            row.key,
            case.name,
            "*",
            "no_exception",
            "== 0",
            value=float(raised_n),
            count=raised_n,
            n=len(records),
            passed=raised_n == 0,
        )
    )
    return _Judged(
        criteria=tuple(criteria),
        at_bound=tuple(at_bound),
        raised=raised,
        wrong=wrong,
        signal_rates=tuple(rates),
    )


def run_gate(  # noqa: PLR0913  # one keyword per setting of the run
    n: int,
    *,
    base_seed: int = BASE_SEED,
    cases: Sequence[CaseName] | None = None,
    methods: Sequence[MethodRow] | None = None,
    fit: FitFunction = fit_one,
    workers: int = 1,
    keep: EstimateSink | None = None,
) -> GateResult:
    """Run the gate: ``n`` replicates per case and method row, each judged.

    The result is a function of ``n``, ``base_seed``, the cases and the methods; ``workers``
    only changes the wall time, because replicates are split into chunks and put back in
    replicate order. A fit or adapter that raises is caught per replicate: it is a
    non-covering trial, it is counted in `RaisedCount`, and `no_exception` fails.

    Args:
        n (int): Replicates per case, at least 1.
        base_seed (int): The base seed of data and starts.
        cases (Sequence[CaseName] | None): The cases to run; None runs every case.
        methods (Sequence[MethodRow] | None): The method rows; None runs the default rows.
        fit (FitFunction): The fit seam; with ``workers > 1`` it must be picklable.
        workers (int): Processes, at least 1; 1 runs in this process.
        keep (EstimateSink | None): Called once with the estimate and sigma of every replicate,
            for a comparison with another version; the result is the same with it.

    Returns:
        GateResult: Every criterion, the at-bound counts, the raised counts and the verdict.

    Raises:
        GateError: ``n`` or ``workers`` is below 1, or a case is unknown.
    """
    if n < 1 or workers < 1:
        problem = f"n = {n} and workers = {workers} must both be at least 1"
        raise GateError(problem, "pass n >= 1 and workers >= 1")
    names = list(cases) if cases is not None else [c.name for c in CASES]
    unknown = [name for name in names if name not in _CASE_BY_NAME]
    if unknown:
        problem = f"unknown case {unknown[0]!r}"
        raise GateError(problem, f"use one of {', '.join(sorted(_CASE_BY_NAME))}")
    chosen = [_CASE_BY_NAME[name] for name in names]
    rows = tuple(methods) if methods is not None else _DEFAULT_METHODS
    size = max(1, math.ceil(n / (workers * _CHUNKS_PER_WORKER))) if workers > 1 else n
    jobs = [
        _Job(
            case=case.name,
            start=start,
            stop=min(start + size, n),
            base_seed=base_seed,
            methods=rows,
        )
        for case in chosen
        for start in range(0, n, size)
    ]
    runner = partial(_run_job, fit=fit)
    if workers == 1:
        chunks = [runner(job) for job in jobs]
    else:
        # spawn, not fork: a fork inherits every descriptor, a held ledger lock too
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            chunks = list(pool.map(runner, jobs))
    records = [record for chunk in chunks for record in chunk]
    groups = [
        (case, row, mine)
        for case in chosen
        for row in rows
        if (
            mine := sorted(
                (r for r in records if r.case == case.name and r.row == row),
                key=lambda r: r.replicate,
            )
        )
    ]
    judged = [_judge(*group) for group in groups]
    if keep is not None:
        keep(tuple(column for group in groups for column in _estimate_columns(*group)))
    criteria = [c for j in judged for c in j.criteria]
    at_bound = [a for j in judged for a in j.at_bound]
    raised = [j.raised for j in judged if j.raised is not None]
    wrong_minima = [j.wrong for j in judged if j.wrong is not None]
    rates = [r for j in judged for r in j.signal_rates]
    gaps = completeness_gaps(chosen, rows)
    failed = bool(gaps) or any(not c.passed and not c.diagnostic for c in criteria)
    return GateResult(
        n=n,
        base_seed=base_seed,
        criteria=tuple(criteria),
        at_bound=tuple(at_bound),
        raised=tuple(raised),
        wrong_minima=tuple(wrong_minima),
        signal_rates=tuple(rates),
        cases=CASES,
        release_verdict="failed" if failed else "passed",
        completeness_gaps=gaps,
    )
