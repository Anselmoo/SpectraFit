"""The T0 covariance of a fit by a thin SVD of the weighted finite-difference Jacobian.

T0 is the first tier of uncertainty and runs on every fit. It reads the
`Linearisation` that the stationarity check reads too, so the model is differenced once
and independently of the solver. It never raises for a degenerate fit: a result that
cannot give a sigma says why, in a typed reason.

Algorithm, on the retained columns (free parameters that are neither held at a bound nor
excluded; held is as in `spectrafit.fitting.stationarity.held_names`: active, the gradient
pointing out of the box, and a single-column decrease above tau, so a converged optimum that merely
lies inside the active tolerance of a wide box keeps its column and its sigma; the amplitude of an
absent component is held too unless the data want it back); every sigma that
remains is conditional on the held ones (``conditional_on``):

- ``J_w`` is the model Jacobian divided by sigma (the raw Jacobian without sigma); masked rows
  are 0. Each column is scaled to unit norm, ``D = diag(1 / ||col||)``; a zero column makes the
  fit rank-deficient. Unit-norm scaling does not depend on the axis origin or the parameter units.
- ``U S V^T = svd(J_w D)`` (thin). ``rank = #(s_i > RCOND * s_max)``; ``kappa = s_max / s_min``
  of the scaled matrix, None if the rank is deficient. ``J^T J`` is never formed.
- Full rank: ``cov = D V S^-2 V^T D``, taking sigma as the truth (absolute); the scaled
  covariance multiplies it by ``s2 = RSS / dof``.
- Rank-deficient: the fit has no covariance (``rank_deficient``), but a retained parameter whose
  unit vector has no share in the null space (at most `NULL_SHARE_LIMIT`, `null_shares`) and
  whose variance the dropped directions do not carry (at most `DROPPED_VARIANCE_LIMIT`,
  `dropped_variance_fractions`) is an estimable function and keeps the sigma of the identifiable
  subspace, ``D V_r S_r^-2 V_r^T D`` over the ``r`` kept directions, scaled by the same ``s2``
  (Searle, *Linear Models*, 1971, ch. 5). The second test is needed because a share is not scale
  aware: a dropped direction with ``s_k`` of 5e-10 ``s_max`` that is resolved carries 14 % to 21 %
  of the variance of a parameter whose share is only 4e-10 (seen on the twin peaks of case D1 in
  `spectrafit.synthetic.gate_cases`). Only the parameters failing either test lose their sigma
  (``rank_deficient``); a scaled fit without degrees of freedom or with a zero residual has none.
- The robust HC0 sandwich ``B diag(r_w^2) B^T`` with ``B = D V S^-1 U^T`` is stored in the
  diagnostics beside the model covariance (White 1980). It never sets a sigma.
- Without ``scaling``, sigma given means absolute and no sigma means scaled; a ``scaling`` that is
  passed overrides it and is recorded as explicit. Absolute scaling without sigma has no
  covariance.
- Under absolute scaling with ``dof >= 1`` the residual sum of squares is tested against its
  expectation by the Wilson-Hilferty normal approximation of the chi-squared; ``|z| > 3.2905``
  (a two-sided 0.1 % level) names ``chi2_inconsistent_with_sigma``. Absolute scaling trusts the
  sigma it is given: that check is the only guard, and it flags a sigma understated by a factor
  of 1.3 in about a third of fits.

The thresholds ``RCOND = 1e-8`` and ``CONDITION_LIMIT = 1e3`` are measured
(``tests/test_t0_twin_peaks.py``):
they are the least bad choice, not a gap. Twin peaks are the known weak spot: many twin endpoints
are one peak and a small stray peak, which is well conditioned, so no condition rule flags them.
"""

import math
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

import numpy as np
from pydantic import BaseModel, ConfigDict

from spectrafit.fitting.difference_steps import Evaluate
from spectrafit.fitting.engine import Vector
from spectrafit.fitting.linearisation import Linearisation, linearise
from spectrafit.fitting.stable_algebra import gram, is_large, norm, thin_svd, times
from spectrafit.fitting.stationarity import held_names, stationarity_from
from spectrafit.fitting.types import FitData, FitError, StationarityCheck
from spectrafit.fitting.vertex import undefined_vertices
from spectrafit.model.components import (
    FitModel,
    ParameterSpec,
    parameter_names,
    parameter_specs,
    qualified,
    tied_names,
)
from spectrafit.project.uncertainty import (
    CHI2_Z_LIMIT,
    SIGNIFICANCE_LEVEL,
    ComponentDrop,
    Covariance,
    CovarianceOrNone,
    CovarianceScaling,
    NoCovariance,
    NoCovarianceReason,
    NoSigma,
    NoSigmaReason,
    ParameterUncertainty,
    PositiveCheck,
    ScalingRule,
    Sigma,
    SigmaMethod,
    T0Diagnostics,
    Uncertainty,
    UncertaintyResult,
    Verdict,
    VerdictReason,
    coverage_quantile,
    not_required,
    quantile_family,
)

METHOD_ID: Final = "t0-svd-covariance"
"""Identifier of this method."""

RCOND: Final = 1e-8
"""Singular values at or below ``RCOND * s_max`` of the column-scaled Jacobian are zero."""

CONDITION_LIMIT: Final = 1e3
"""Condition number of the column-scaled Jacobian above which a result is ill-conditioned."""

NULL_SHARE_LIMIT: Final = float(np.sqrt(np.finfo(np.float64).eps))
"""A retained parameter whose share of the null space exceeds this is not identified.

The share is the norm of the parameter's row of the right singular vectors over every null
direction of the column-scaled Jacobian. T0's Jacobian is a finite difference, accurate to about
``sqrt(eps)`` per column, so a share below that cannot be told from rounding: the cut of
spectrafit-core for a finite-difference Jacobian (``NULL_SHARE_FINITE_DIFFERENCE``,
``crates/spectrafit-solver/src/covariance.rs``). Measured: the background beside two amplitudes of
one shape has a share of 7.5e-14, each amplitude 0.71.
"""

RESOLUTION_FACTOR: Final = 10.0
"""A dropped direction is resolved where its singular value exceeds this many rounding bounds.

The rounding bound of direction ``k`` is ``sqrt(sum_j (V_jk delta_j)^2)`` with ``delta_j`` the
rounding of the unit-scaled column ``j`` (`column_rounding`). Below it the singular value and the
direction's shares are difference noise, and its variance fraction is noise too; only the
`null_shares` rule applies there. The factor 10 allows a model evaluation ten ulps off instead of
one. Measured: exactly null directions of the linear pair (25 seeded draws, background scale
1e-3 to 1e3) sit at 0.09 to 0.22 bounds, as does the null direction of one data set of case D1
(twin peaks); resolved directions of that case sit above 1500 bounds.
"""

DROPPED_VARIANCE_LIMIT: Final = 1e-2
"""A retained parameter whose dropped variance exceeds this fraction of its kept one is withheld.

At the limit the sigma of the kept directions understates the full linearised one by
``1 - 1/sqrt(1.01)`` = 0.5 %, under half a unit in the last digit of a two-digit sigma and far
inside the pull-SD band [0.90, 1.10] of the coverage gate. Measured on four data sets of case D1
(twin peaks) the fractions fall in two groups, at most 3.6e-3 and at least 2.3e-2; the cut lies in
that gap.
"""

_EPS: Final = float(np.finfo(np.float64).eps)

RSS_FLOOR: Final = _EPS
"""A residual sum of squares at or below this fraction of ``sum(y^2)`` is rounding, i.e. zero."""


def is_zero_residual(rss: float, data: FitData) -> bool:
    """Tell whether a residual sum of squares is rounding: at most `RSS_FLOOR` of ``sum(y^2)``.

    T0 and T1 share this floor, so an exact fit is refused by both tiers alike.

    Args:
        rss (float): The residual sum of squares at the endpoint.
        data (FitData): The data; masked points are left out of ``sum(y^2)``.

    Returns:
        bool: True if the residual is zero to rounding.

    Examples:
        >>> data = FitData(x=(0.0, 1.0), y=(3.0, 4.0), axis_unit="1", value_unit="1")
        >>> is_zero_residual(1e-20, data), is_zero_residual(1e-3, data)
        (True, False)
    """
    left_out = set(data.masked)
    return rss <= RSS_FLOOR * math.fsum(y * y for i, y in enumerate(data.y) if i not in left_out)


def _chi2_z(chi2: float, dof: int) -> float:
    """Return the Wilson-Hilferty standard normal statistic of a chi-squared.

    Args:
        chi2 (float): The sigma-weighted residual sum of squares.
        dof (int): Degrees of freedom, at least 1.

    Returns:
        float: ``((chi2 / nu)^(1/3) - (1 - 2 / (9 nu))) / sqrt(2 / (9 nu))``.
    """
    a = 2.0 / (9.0 * dof)
    return float(((chi2 / dof) ** (1.0 / 3.0) - (1.0 - a)) / math.sqrt(a))


def _resolve(
    scaling: CovarianceScaling | None, *, weighted: bool
) -> tuple[CovarianceScaling, ScalingRule]:
    """Return the scaling to use and where it came from.

    Args:
        scaling (CovarianceScaling | None): The caller's choice; None for the default rule.
        weighted (bool): Whether sigma was given.

    Returns:
        tuple[CovarianceScaling, ScalingRule]: The scaling and its rule.
    """
    if scaling is not None:
        return scaling, "explicit"
    return ("absolute" if weighted else "scaled"), "absolute_with_sigma_scaled_without"


def _matrix(array: np.ndarray) -> tuple[tuple[float, ...], ...]:
    """Return a square array as a tuple of rows.

    Args:
        array (np.ndarray): The array.

    Returns:
        tuple[tuple[float, ...], ...]: The rows.
    """
    return tuple(tuple(float(v) for v in row) for row in array.tolist())


def _covariance(names: tuple[str, ...], array: np.ndarray) -> Covariance:
    """Return the covariance of the named parameters; the matrix is symmetrised.

    Args:
        names (tuple[str, ...]): The parameter names, the matrix order.
        array (np.ndarray): A square finite matrix.

    Returns:
        Covariance: The covariance.
    """
    return Covariance(names=names, matrix=_matrix((array + array.T) / 2.0))


def _verdict(
    reasons: set[VerdictReason],
    covariance: CovarianceOrNone,
    diagnostics: T0Diagnostics,
    *,
    stationary: bool,
) -> Verdict:
    """Return the verdict of the collected reasons and the passed positive check.

    The one positive check of T0 is ``chi2_consistent_with_sigma``: under absolute scaling the
    Wilson-Hilferty statistic stays within `CHI2_Z_LIMIT`. It is recorded in ``passed`` but does
    not measure coverage, so a T0 result without a reason against it is ``unflagged``, never
    ``defensible``; a scaled fit has no positive check at all.

    Args:
        reasons (set[VerdictReason]): The reasons found so far.
        covariance (CovarianceOrNone): The covariance, or why there is none.
        diagnostics (T0Diagnostics): The diagnostics, for the chi-squared statistic.
        stationary (bool): False if the stationarity check of the endpoint failed.

    Returns:
        Verdict: Worst severity of the reasons; ``no_covariance`` is added where a covariance is
            missing for a reason other than rank deficiency.
    """
    found = set(reasons)
    if not stationary:
        found.add("non_stationary_endpoint")
    if isinstance(covariance, NoCovariance) and covariance.reason != "rank_deficient":
        found.add("no_covariance")
    z = diagnostics.chi2_z
    consistent = diagnostics.scaling == "absolute" and z is not None and abs(z) <= CHI2_Z_LIMIT
    passed: tuple[PositiveCheck, ...] = ("chi2_consistent_with_sigma",) if consistent else ()
    return Verdict.of(found, passed)


class _Statistics(BaseModel):
    """The scalar statistics of a linearisation that go into the diagnostics.

    Attributes:
        scaling (CovarianceScaling): The scaling in force.
        rule (ScalingRule): Where it came from.
        chi2 (float | None): Residual sum of squares; None where it is undefined (the model is
            not finite at the endpoint).
        s2 (float | None): ``chi2 / dof``; None where ``dof`` is not positive or ``chi2`` is
            undefined.
        chi2_z (float | None): The Wilson-Hilferty statistic; None unless absolute scaling with
            sigma and ``dof >= 1``.
        dof (int): Degrees of freedom.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    scaling: CovarianceScaling
    rule: ScalingRule
    chi2: float | None
    s2: float | None
    chi2_z: float | None
    dof: int


def _statistics(
    scaling: CovarianceScaling | None, *, rss: float, dof: int, weighted: bool
) -> _Statistics:
    """Return the statistics of a fit.

    Args:
        scaling (CovarianceScaling | None): The caller's scaling, or None for the default rule.
        rss (float): Residual sum of squares; not finite where it is undefined.
        dof (int): Degrees of freedom.
        weighted (bool): Whether sigma was given.

    Returns:
        _Statistics: The statistics.
    """
    scaling_in_force, rule = _resolve(scaling, weighted=weighted)
    known = math.isfinite(rss)
    if not known:
        return _Statistics(
            scaling=scaling_in_force, rule=rule, chi2=None, s2=None, chi2_z=None, dof=dof
        )
    return _Statistics(
        scaling=scaling_in_force,
        rule=rule,
        chi2=rss,
        s2=rss / dof if dof > 0 else None,
        chi2_z=_chi2_z(rss, dof)
        if scaling_in_force == "absolute" and weighted and dof >= 1
        else None,
        dof=dof,
    )


class _Found(BaseModel):
    """What the linearisation says about the parameters and the verdict, before any covariance.

    Attributes:
        held (frozenset[str]): Free parameters held at a bound.
        excluded (frozenset[str]): Free parameters left out of the Jacobian.
        retained (frozenset[str]): Free parameters whose column is in the covariance.
        tied (frozenset[str]): Parameters that follow others by a tie; the fit varies none.
        reasons (frozenset[VerdictReason]): The verdict reasons found so far.
        stationary (bool): False if the stationarity check of the endpoint failed.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    held: frozenset[str] = frozenset()
    excluded: frozenset[str] = frozenset()
    retained: frozenset[str] = frozenset()
    tied: frozenset[str] = frozenset()
    reasons: frozenset[VerdictReason] = frozenset()
    stationary: bool = True

    def not_varied(self, name: str) -> NoSigma:
        """Say why a parameter that the fit did not vary has no sigma.

        Args:
            name (str): Its qualified name.

        Returns:
            NoSigma: ``tied`` for one that follows another, else ``fixed``.
        """
        return NoSigma(reason="tied" if name in self.tied else "fixed")


_FREE_NO_SIGMA: Final[Mapping[NoCovarianceReason, NoSigmaReason]] = MappingProxyType(
    {"model_not_finite": "model_not_finite", "absolute_without_sigma": "no_covariance"}
)
"""The NoSigma reason of every free parameter, for a reason that leaves nothing else to say."""

_RETAINED_NO_SIGMA: Final[Mapping[NoCovarianceReason, NoSigmaReason]] = MappingProxyType(
    {"rank_deficient": "rank_deficient", "no_dof": "no_dof", "zero_residual": "zero_sigma"}
)
"""The NoSigma reason of a retained parameter, for a reason of the fit as a whole."""


def _no_sigma(reason: NoCovarianceReason, found: _Found, name: str, spec: ParameterSpec) -> NoSigma:
    """Return why one parameter has no sigma where there is no covariance.

    A fixed parameter is ``fixed`` and one that follows another ``tied``. Under
    ``absolute_without_sigma`` every free parameter has ``no_covariance``, and under
    ``model_not_finite`` ``model_not_finite``. Otherwise a free parameter at a bound is
    ``at_bound``, an excluded one ``excluded``, a retained one under ``rank_deficient`` or
    ``no_dof`` that reason and under ``zero_residual`` ``zero_sigma``.

    Args:
        reason (NoCovarianceReason): Why there is no covariance.
        found (_Found): The parameter sets.
        name (str): The qualified parameter name.
        spec (ParameterSpec): Its spec.

    Returns:
        NoSigma: The reason.
    """
    if not spec.vary:
        return found.not_varied(name)
    if reason in _FREE_NO_SIGMA:
        return NoSigma(reason=_FREE_NO_SIGMA[reason])
    if name in found.held:
        return NoSigma(reason="at_bound")
    if name in found.excluded:
        return NoSigma(reason="excluded")
    if name in found.retained and reason in _RETAINED_NO_SIGMA:
        return NoSigma(reason=_RETAINED_NO_SIGMA[reason])
    return NoSigma(reason="no_covariance")


def _unavailable(
    lin_specs: tuple[tuple[str, ParameterSpec], ...],
    endpoint: Mapping[str, float],
    reason: NoCovarianceReason,
    found: _Found,
    diagnostics: T0Diagnostics,
) -> UncertaintyResult:
    """Return a result with no covariance and no sigma for any free parameter.

    Args:
        lin_specs (tuple[tuple[str, ParameterSpec], ...]): Every parameter, model order.
        endpoint (Mapping[str, float]): The endpoint.
        reason (NoCovarianceReason): Why there is no covariance.
        found (_Found): The parameter sets and the verdict reasons found so far.
        diagnostics (T0Diagnostics): The diagnostics.

    Returns:
        UncertaintyResult: A T0 result without a sigma.
    """
    covariance = NoCovariance(reason=reason)
    return UncertaintyResult(
        method="t0_covariance",
        parameters=tuple(
            ParameterUncertainty(
                name=name, estimate=endpoint[name], sigma=_no_sigma(reason, found, name, spec)
            )
            for name, spec in lin_specs
        ),
        covariance=covariance,
        diagnostics=diagnostics,
        verdict=_verdict(set(found.reasons), covariance, diagnostics, stationary=found.stationary),
    )


class _Svd(BaseModel):
    """The thin SVD of the column-scaled retained Jacobian and what it says about it.

    Attributes:
        d (tuple[float, ...]): The column scales, ``1 / ||col||`` (1 for a zero column).
        u (tuple[tuple[float, ...], ...]): Left singular vectors, ``(n, min(n, p))``.
        s (tuple[float, ...]): Singular values, descending.
        vt (tuple[tuple[float, ...], ...]): Right singular vectors, transposed.
        rank (int): The count of singular values above ``RCOND * s_max``.
        kappa (float | None): ``s_max / s_min``; None if the rank is deficient.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    d: tuple[float, ...]
    u: tuple[tuple[float, ...], ...]
    s: tuple[float, ...]
    vt: tuple[tuple[float, ...], ...]
    rank: int
    kappa: float | None


def _diagnostics(
    stats: _Statistics,
    *,
    svd: _Svd | None,
    sandwich: CovarianceOrNone,
    held: tuple[str, ...],
    lin: Linearisation | None,
) -> T0Diagnostics:
    """Return the T0 diagnostics.

    Args:
        stats (_Statistics): The scalar statistics.
        svd (_Svd | None): The decomposition, for the rank and the condition number; None where
            there is none (rank 0, no condition number).
        sandwich (CovarianceOrNone): The HC0 covariance, or why there is none.
        held (tuple[str, ...]): The parameters held at a bound.
        lin (Linearisation | None): The linearisation, for the exclusion list; None where there is
            none.

    Returns:
        T0Diagnostics: The block.
    """
    return T0Diagnostics(
        scaling=stats.scaling,
        scaling_rule=stats.rule,
        quantile=quantile_family(stats.scaling),
        chi2=stats.chi2,
        s2=stats.s2,
        chi2_z=stats.chi2_z,
        dof=stats.dof,
        rank=0 if svd is None else svd.rank,
        condition_number=None if svd is None else svd.kappa,
        rcond=RCOND,
        condition_limit=CONDITION_LIMIT,
        sandwich=sandwich,
        at_bound=held,
        excluded=() if lin is None else lin.excluded,
    )


def _decompose(jw: Vector) -> _Svd | None:
    """Return the thin SVD of the unit-norm column-scaled Jacobian, or None.

    Args:
        jw (Vector): The retained weighted Jacobian, finite, at least one column.

    Returns:
        _Svd | None: The decomposition; None where LAPACK does not converge or a singular value
            is not finite.
    """
    norms = np.linalg.norm(jw, axis=0)
    positive = norms > 0.0
    d = np.where(positive, 1.0 / np.where(positive, norms, 1.0), 1.0)
    try:
        u, s, vt = thin_svd(jw * d)
    except np.linalg.LinAlgError:
        return None
    if not bool(np.all(np.isfinite(s))):
        return None
    s_max = float(s[0])
    rank = int(np.count_nonzero(s > RCOND * s_max)) if s_max > 0.0 else 0
    kappa = s_max / float(s[-1]) if rank == jw.shape[1] else None
    return _Svd(
        d=tuple(d.tolist()),
        u=tuple(map(tuple, u.tolist())),
        s=tuple(s.tolist()),
        vt=tuple(map(tuple, vt.tolist())),
        rank=rank,
        kappa=kappa,
    )


def _method_of(scaling: CovarianceScaling) -> SigmaMethod:
    """Return the sigma method of a scaling.

    Args:
        scaling (CovarianceScaling): The scaling in force.

    Returns:
        SigmaMethod: ``t0_covariance_absolute`` or ``t0_covariance_scaled``.
    """
    return "t0_covariance_absolute" if scaling == "absolute" else "t0_covariance_scaled"


def t0_from(
    lin: Linearisation,
    *,
    scaling: CovarianceScaling | None = None,
    stationarity: StationarityCheck | None = None,
    estimated: bool = False,
) -> UncertaintyResult:
    """Return the T0 covariance result of a linearisation.

    Never raises for a degenerate fit: rank deficiency, no degrees of freedom, a missing sigma
    under absolute scaling and a non-finite number each give a typed reason and no sigma.

    Args:
        lin (Linearisation): The model linearised at the endpoint.
        scaling (CovarianceScaling | None): ``absolute`` takes sigma as the truth, ``scaled``
            multiplies by ``RSS / dof``; None applies absolute with sigma, scaled without.
        stationarity (StationarityCheck | None): The check of the same endpoint; if it failed,
            the verdict names ``non_stationary_endpoint``. None means not checked, and the
            verdict names ``stationarity_not_checked``.
        estimated (bool): Whether the sigma of the linearisation is a noise scale estimated from
            its own residuals, as in a joint fit with one scale per spectrum. The data then had
            no sigma, and the default rule scales as it does without one.

    Returns:
        UncertaintyResult: Per parameter a `Sigma` or the reason there is none, the covariance of
            the retained parameters in model order or the reason there is none, the diagnostics
            with the HC0 sandwich, and the verdict.
    """
    with np.errstate(all="ignore"):
        return _t0_from(lin, scaling, stationarity, weighted=lin.weighted and not estimated)


def _t0_from(
    lin: Linearisation,
    scaling: CovarianceScaling | None,
    stationarity: StationarityCheck | None,
    *,
    weighted: bool,
) -> UncertaintyResult:
    """Compute `t0_from` with floating-point warnings already silenced.

    Args:
        lin (Linearisation): The model linearised at the endpoint.
        scaling (CovarianceScaling | None): The caller's scaling, or None.
        stationarity (StationarityCheck | None): The stationarity check, or None.
        weighted (bool): Whether the data were given with a sigma.

    Returns:
        UncertaintyResult: The T0 result.
    """
    stats = _statistics(scaling, rss=lin.rss, dof=lin.dof, weighted=weighted)
    held_order = held_names(lin)
    held = frozenset(held_order)
    columns = [k for k, (name, _, _) in enumerate(lin.plan) if name not in held]
    retained = tuple(lin.plan[k][0] for k in columns)
    jw = lin.jacobian_array()[:, columns]
    base = _endpoint_reasons(lin, held=bool(held), checked=stationarity is not None)
    if stats.chi2_z is not None and abs(stats.chi2_z) > CHI2_Z_LIMIT:
        base.add("chi2_inconsistent_with_sigma")

    def found_with(svd: _Svd | None) -> _Found:
        reasons = set(base)
        if svd is not None and svd.kappa is None:
            reasons.add("rank_deficient")
        elif svd is not None and svd.kappa is not None and svd.kappa > CONDITION_LIMIT:
            reasons.add("ill_conditioned")
        return _Found(
            held=held,
            excluded=frozenset(lin.excluded),
            retained=frozenset(retained),
            tied=lin.tied,
            reasons=frozenset(reasons),
            stationary=stationarity is None or stationarity.passed,
        )

    def unavailable(reason: NoCovarianceReason, svd: _Svd | None = None) -> UncertaintyResult:
        sandwich = NoCovariance(reason=reason)
        diagnostics = _diagnostics(
            stats,
            svd=svd,
            sandwich=sandwich,
            held=held_order,
            lin=lin,
        )
        return _unavailable(lin.specs, lin.endpoint, reason, found_with(svd), diagnostics)

    early = _early_reason(lin, jw, retained)
    if early is not None:
        return unavailable(early)
    svd = _decompose(jw)
    if svd is None:
        return unavailable("model_not_finite")
    outcome = _decomposed(lin, stats, svd, retained, found_with(svd))
    return outcome if isinstance(outcome, UncertaintyResult) else unavailable(outcome, svd)


def _endpoint_reasons(lin: Linearisation, *, held: bool, checked: bool) -> set[VerdictReason]:
    """Return the verdict reasons that the columns of an endpoint give before any covariance.

    Args:
        lin (Linearisation): The linearisation.
        held (bool): Whether a parameter is held at a bound.
        checked (bool): Whether the stationarity check ran.

    Returns:
        set[VerdictReason]: ``stationarity_not_checked`` also where a column was refused: the check
            says nothing about the direction of that parameter.
    """
    found: set[VerdictReason] = {"parameter_at_bound"} if held else set()
    if not checked or lin.refused:
        found.add("stationarity_not_checked")
    if lin.unresolved or lin.refused:
        found.add("derivative_unresolved")
    if lin.refused:
        found.add("rank_deficient")
    return found


def _decomposed(
    lin: Linearisation, stats: _Statistics, svd: _Svd, retained: tuple[str, ...], found: _Found
) -> UncertaintyResult | NoCovarianceReason:
    """Return the result of a decomposed fit, or why it has no sigma at all.

    Args:
        lin (Linearisation): The linearisation.
        stats (_Statistics): The scalar statistics.
        svd (_Svd): The decomposition.
        retained (tuple[str, ...]): The retained parameters, in model order.
        found (_Found): The parameter sets and the verdict reasons.

    Returns:
        UncertaintyResult | NoCovarianceReason: A full-rank result, or a rank-deficient one with
            the sigmas of the identified parameters (`_assemble_identified`); else the reason of
            `_missing_reason`, or ``model_not_finite`` where the covariance is not finite. With a
            refused column always a reason: how the others correlate with its parameter is unknown.
    """
    reason = _missing_reason(lin, stats, svd)
    if lin.refused:
        return reason or "rank_deficient"
    if reason == "rank_deficient" and _partial_allowed(lin, stats):
        partial = _assemble_identified(lin, stats, svd, retained, found)
        return reason if partial is None else partial
    if reason is not None:
        return reason
    result = _assemble(lin, stats, svd, retained, found)
    return "model_not_finite" if result is None else result


def _early_reason(
    lin: Linearisation, jw: Vector, retained: tuple[str, ...]
) -> NoCovarianceReason | None:
    """Return why there is no covariance before any decomposition, or None.

    Args:
        lin (Linearisation): The linearisation.
        jw (Vector): The retained weighted Jacobian.
        retained (tuple[str, ...]): The retained parameters.

    Returns:
        NoCovarianceReason | None: ``model_not_finite`` for a non-finite sum of squares or
            Jacobian, ``no_free_parameters``, ``all_at_bound`` (nothing retained), else None.
    """
    if not (math.isfinite(lin.rss) and bool(np.all(np.isfinite(jw)))):
        return "model_not_finite"
    if not lin.free:
        return "no_free_parameters"
    return None if retained else "all_at_bound"


def _missing_reason(lin: Linearisation, stats: _Statistics, svd: _Svd) -> NoCovarianceReason | None:
    """Return why a decomposed fit still has no covariance, or None.

    A scaled covariance is ``s^2 = RSS / dof`` times the unit one; where the residual is rounding
    (`is_zero_residual`) that ``s^2`` is rounding too, so the fit has no covariance, as the
    profile has no sigma for it. Absolute scaling trusts the sigma given and is not floored.

    Args:
        lin (Linearisation): The linearisation, for the residual sum of squares and the data.
        stats (_Statistics): The scalar statistics.
        svd (_Svd): The decomposition.

    Returns:
        NoCovarianceReason | None: ``absolute_without_sigma``, ``rank_deficient``, ``no_dof``
            (scaled, with ``dof <= 0``), ``zero_residual`` (scaled), in that order; None if there
            is a covariance.
    """
    if stats.scaling == "absolute" and not lin.weighted:
        return "absolute_without_sigma"
    if svd.kappa is None:
        return "rank_deficient"
    if stats.scaling == "scaled" and stats.s2 is None:
        return "no_dof"
    if stats.scaling == "scaled" and is_zero_residual(lin.rss, lin.data):
        return "zero_residual"
    return None


def _assemble(
    lin: Linearisation, stats: _Statistics, svd: _Svd, retained: tuple[str, ...], found: _Found
) -> UncertaintyResult | None:
    """Return the result of a full-rank fit: the covariance, the sandwich and the sigmas.

    Args:
        lin (Linearisation): The linearisation.
        stats (_Statistics): The scalar statistics.
        svd (_Svd): The decomposition, of full rank.
        retained (tuple[str, ...]): The retained parameters, in model order.
        found (_Found): The parameter sets and the verdict reasons.

    Returns:
        UncertaintyResult | None: The result; None if the covariance is not finite or a variance
            is not positive (underflow of an absurdly scaled column).
    """
    d, u = np.array(svd.d), np.array(svd.u)
    s, vt = np.array(svd.s), np.array(svd.vt)
    w = (d[:, None] * vt.T) / s[None, :]
    cov = gram(w.T, w.T)
    if stats.scaling == "scaled" and stats.s2 is not None:
        cov = cov * stats.s2
    variances = np.diag(cov)
    if not (bool(np.all(np.isfinite(cov))) and bool(np.all(variances > 0.0))):
        return None
    b = times(u, w.T).T if is_large(*u.shape) else w @ u.T
    robust = gram((b * lin.residual_array() ** 2).T, b.T)
    covariance = _covariance(retained, cov)
    sandwich: CovarianceOrNone = (
        _covariance(retained, robust)
        if bool(np.all(np.isfinite(robust)))
        else NoCovariance(reason="model_not_finite")
    )
    sd = {
        name: float(math.sqrt(variance)) for name, variance in zip(retained, variances, strict=True)
    }
    held_order = tuple(name for name, _, _ in lin.plan if name in found.held)
    diagnostics = _diagnostics(stats, svd=svd, sandwich=sandwich, held=held_order, lin=lin)
    return UncertaintyResult(
        method="t0_covariance",
        parameters=_parameters(lin, found, sd, _method_of(stats.scaling)),
        covariance=covariance,
        diagnostics=diagnostics,
        verdict=_verdict(set(found.reasons), covariance, diagnostics, stationary=found.stationary),
    )


def _parameters(
    lin: Linearisation, found: _Found, sd: Mapping[str, float], method: SigmaMethod
) -> tuple[ParameterUncertainty, ...]:
    """Return every parameter's sigma, or its reason, in model order.

    Args:
        lin (Linearisation): The linearisation, for the specs and the endpoint.
        found (_Found): The parameter sets.
        sd (Mapping[str, float]): Standard deviation of each retained parameter that has one.
        method (SigmaMethod): The sigma method of the scaling in force.

    Returns:
        tuple[ParameterUncertainty, ...]: One per parameter; a `Sigma` is conditional on the held
            parameters.
    """
    held = tuple(sorted(found.held))
    parameters: list[ParameterUncertainty] = []
    for name, spec in lin.specs:
        sigma = _sigma(name, spec, found, sd, method)
        parameters.append(
            ParameterUncertainty(
                name=name,
                estimate=lin.endpoint[name],
                sigma=sigma,
                conditional_on=held if isinstance(sigma, Sigma) else (),
            )
        )
    return tuple(parameters)


def _partial_allowed(lin: Linearisation, stats: _Statistics) -> bool:
    """Tell whether a rank-deficient fit may still give the sigmas of its identified parameters.

    A scaled fit needs ``s2``: without degrees of freedom or with a zero residual it has none, as
    a full-rank fit would not (`_missing_reason`). Absolute scaling without sigma never comes here.

    Args:
        lin (Linearisation): The linearisation, for the residual and the data.
        stats (_Statistics): The scalar statistics.

    Returns:
        bool: True unless a scaled fit has no ``s2`` or a zero residual.
    """
    if stats.scaling != "scaled":
        return True
    return stats.s2 is not None and not is_zero_residual(lin.rss, lin.data)


def null_shares(svd_vt: np.ndarray, rank: int) -> np.ndarray:
    r"""Return each column's share of the null space of a decomposed matrix.

    The share of column ``i`` is :math:`\|V_{\mathrm{null}}[i,:]\|_2`, the norm of its unit
    vector's projection on the null directions. The thin SVD of a wide matrix returns fewer
    right singular vectors than columns; the directions it leaves out are null too, and their
    part is what the returned rows leave of the unit norm.

    Args:
        svd_vt (np.ndarray): The right singular vectors, transposed, ``(min(n, p), p)``.
        rank (int): The number of kept (leading) directions.

    Returns:
        np.ndarray: One share per column, in ``[0, 1]``.

    Examples:
        >>> vt = np.array([[1.0, 0.0, 0.0], [0.0, 0.6, 0.8], [0.0, 0.8, -0.6]])
        >>> null_shares(vt, 2).round(6).tolist()
        [0.0, 0.8, 0.6]
        >>> null_shares(np.array([[1.0, 0.0]]), 1).tolist()
        [0.0, 1.0]
    """
    null = np.sum(svd_vt[rank:] ** 2, axis=0)
    missing = svd_vt.shape[1] - svd_vt.shape[0]
    if missing > 0:
        null = null + np.clip(1.0 - np.sum(svd_vt**2, axis=0), 0.0, 1.0)
    return np.sqrt(null)


def dropped_variance_fractions(
    s: np.ndarray, svd_vt: np.ndarray, rank: int, rounding: np.ndarray
) -> np.ndarray:
    r"""Return each column's variance on the dropped directions relative to that on the kept ones.

    In the frame of the decomposed matrix the variance of column ``i`` along direction ``k`` is
    :math:`(V_{ik} / s_k)^2`. The fraction is

    .. math:: f_i = \frac{\sum_{k \ge r,\ k\ \mathrm{resolved}} V_{ik}^2 / s_k^2}
                         {\sum_{k < r} V_{ik}^2 / s_k^2}

    where a dropped direction is resolved if :math:`s_k` exceeds `RESOLUTION_FACTOR` times its
    rounding bound :math:`\sqrt{\sum_j V_{jk}^2 \delta_j^2}`. An unresolved direction, and every
    direction a wide matrix leaves out (:math:`s_k = 0`), is left to `null_shares`: its singular
    value and shares are rounding, so its fraction would be too. Column scales and ``s2`` cancel,
    so the fraction is that of the parameter's own variance. A column with no kept variance, and
    every column at rank 0, has an infinite fraction.

    Args:
        s (np.ndarray): The singular values, descending.
        svd_vt (np.ndarray): The right singular vectors, transposed, ``(min(n, p), p)``.
        rank (int): The number of kept (leading) directions.
        rounding (np.ndarray): Rounding of each column of the decomposed matrix
            (`column_rounding`), the ``delta_j`` above.

    Returns:
        np.ndarray: One fraction per column, in ``[0, inf]``.

    Examples:
        >>> c, t = math.sqrt(1.0 - 1e-18), 1e-9
        >>> vt = np.array([[c, t], [-t, c]])
        >>> s = np.array([1.0, 1e-9])
        >>> [f"{f:.2g}" for f in dropped_variance_fractions(s, vt, 1, np.full(2, 1e-16))]
        ['1', '1e+36']
        >>> dropped_variance_fractions(s, vt, 1, np.full(2, 1e-9)).tolist()
        [0.0, 0.0]
    """
    columns = svd_vt.shape[1]
    if rank == 0 or not s[0] > 0.0:
        return np.full(columns, math.inf)
    kept = np.sum((svd_vt[:rank] / s[:rank, None]) ** 2, axis=0)
    tail, tail_vt = s[rank:], svd_vt[rank:]
    bound = np.sqrt(np.sum((tail_vt * rounding[None, :]) ** 2, axis=1))
    resolved = tail > RESOLUTION_FACTOR * bound
    dropped = np.sum((tail_vt[resolved] / tail[resolved, None]) ** 2, axis=0)
    positive = kept > 0.0
    return np.where(positive, dropped / np.where(positive, kept, 1.0), math.inf)


def column_rounding(lin: Linearisation, retained: tuple[str, ...], d: np.ndarray) -> np.ndarray:
    r"""Return the rounding of each unit-scaled retained column of the difference Jacobian.

    A difference of two model evaluations, each rounded by about :math:`\epsilon |f|`, divided
    by the width :math:`w_j` of the step (:math:`2h_j` central, :math:`h_j` one-sided) has a
    rounding of at most :math:`2 \epsilon \|f_w\|_2 / w_j`, here relative to the column's norm
    (times ``d``). ``f_w`` is the model on T0's weighting (``y / sigma - r``), masked rows 0.
    The truncation error of the difference is not counted: it is smooth in the parameters and
    moves a singular value systematically, not at random.

    Args:
        lin (Linearisation): The linearisation, for the model, the data and the steps.
        retained (tuple[str, ...]): The retained parameters, in column order.
        d (np.ndarray): The column scales of `_decompose`, ``1 / ||col||``.

    Returns:
        np.ndarray: One rounding bound per retained column, in the unit-scaled frame.
    """
    y = np.asarray(lin.data.y, dtype=np.float64)
    masked = list(lin.data.masked)
    sigma = np.ones_like(y) if lin.data.sigma is None else np.array(lin.data.sigma, np.float64)
    sigma[masked] = 1.0
    model = y / sigma - lin.residual_array()
    model[masked] = 0.0
    widths = {name: (2.0 if kind == "central" else 1.0) * abs(h) for name, kind, h in lin.plan}
    # a refused column is exactly 0 and was never differenced, so it has no rounding
    width = np.array([math.inf if name in lin.refused else widths[name] for name in retained])
    return 2.0 * _EPS * norm(model) * d / width


def _assemble_identified(
    lin: Linearisation, stats: _Statistics, svd: _Svd, retained: tuple[str, ...], found: _Found
) -> UncertaintyResult | None:
    """Return the result of a rank-deficient fit: sigmas of the identified parameters only.

    The covariance stays ``rank_deficient`` (a parameter with a null share has none, so there is
    no matrix over every retained parameter); each retained parameter whose `null_shares` entry
    is at most `NULL_SHARE_LIMIT` and whose `dropped_variance_fractions` entry is at most
    `DROPPED_VARIANCE_LIMIT` gets the sigma of the identifiable subspace, the others
    ``rank_deficient``. The sandwich is not formed.

    Args:
        lin (Linearisation): The linearisation.
        stats (_Statistics): The scalar statistics, with ``s2`` for a scaled fit.
        svd (_Svd): The decomposition, of deficient rank.
        retained (tuple[str, ...]): The retained parameters, in model order.
        found (_Found): The parameter sets and the verdict reasons.

    Returns:
        UncertaintyResult | None: The result; None if an identified variance is not finite or
            not positive.
    """
    d, vt = np.array(svd.d), np.array(svd.vt)
    s = np.array(svd.s)[: svd.rank]
    w = (d[:, None] * vt[: svd.rank].T) / s[None, :]
    variances = np.sum(w * w, axis=1)
    if stats.scaling == "scaled" and stats.s2 is not None:
        variances = variances * stats.s2
    shares = null_shares(vt, svd.rank)
    rounding = column_rounding(lin, retained, d)
    fractions = dropped_variance_fractions(np.array(svd.s), vt, svd.rank, rounding)
    sd: dict[str, float] = {}
    for name, variance, share, fraction in zip(retained, variances, shares, fractions, strict=True):
        if share > NULL_SHARE_LIMIT or fraction > DROPPED_VARIANCE_LIMIT:
            continue
        if not (math.isfinite(variance) and variance > 0.0):
            return None
        sd[name] = float(math.sqrt(variance))
    covariance = NoCovariance(reason="rank_deficient")
    held_order = tuple(name for name, _, _ in lin.plan if name in found.held)
    diagnostics = _diagnostics(stats, svd=svd, sandwich=covariance, held=held_order, lin=lin)
    return UncertaintyResult(
        method="t0_covariance",
        parameters=_parameters(lin, found, sd, _method_of(stats.scaling)),
        covariance=covariance,
        diagnostics=diagnostics,
        verdict=_verdict(set(found.reasons), covariance, diagnostics, stationary=found.stationary),
    )


def _sigma(
    name: str, spec: ParameterSpec, found: _Found, sd: Mapping[str, float], method: SigmaMethod
) -> Uncertainty:
    """Return the `Sigma` of a parameter, or why it has none.

    Args:
        name (str): The qualified name.
        spec (ParameterSpec): Its spec.
        found (_Found): The parameter sets.
        sd (Mapping[str, float]): Standard deviation of each retained parameter that has one:
            every one of a full-rank fit, the identified ones of a rank-deficient fit.
        method (SigmaMethod): The sigma method of the scaling in force.

    Returns:
        Uncertainty: ``fixed`` or ``tied``, ``at_bound``, ``excluded``, a `Sigma`, or
            ``rank_deficient`` for a retained parameter without one, in that order of precedence.
    """
    if not spec.vary:
        return found.not_varied(name)
    if name in found.held:
        return NoSigma(reason="at_bound")
    if name in found.excluded:
        return NoSigma(reason="excluded")
    if name not in sd:
        return NoSigma(reason="rank_deficient")
    return Sigma(value=sd[name], method=method)


def t0_uncertainty(
    evaluate: Evaluate,
    model: FitModel,
    data: FitData,
    values: Mapping[str, float],
    *,
    scaling: CovarianceScaling | None = None,
) -> UncertaintyResult:
    """Return the T0 covariance result at an endpoint from model evaluations alone.

    Linearises the model (`linearise`), runs the stationarity check on it (`stationarity_from`)
    and reads both (`t0_from`), so an endpoint off its optimum names ``non_stationary_endpoint``.
    Where the check cannot run (no sigma and ``dof <= 0``, a model that is not finite at its
    step, or a step without a solution, as for a column that overflows) the verdict names
    ``stationarity_not_checked``. A model that is not finite at the
    endpoint or at a difference step gives ``NoCovariance("model_not_finite")``.

    Args:
        evaluate (Evaluate): The model at the data abscissa for a full parameter mapping.
        model (FitModel): Model with bounds, start values and vary flags.
        data (FitData): y and optional sigma.
        values (Mapping[str, float]): The endpoint, a value for every qualified name.
        scaling (CovarianceScaling | None): As in `t0_from`.

    Returns:
        UncertaintyResult: The T0 result; never an exception for a degenerate fit.

    Raises:
        ValueError: If ``values`` does not name every parameter of the model exactly.

    Examples:
        >>> import numpy as np
        >>> from spectrafit.model.components import ConstantBackground
        >>> model = FitModel(components=(ConstantBackground(id="bg", c=ParameterSpec(value=2.0)),))
        >>> (name,) = parameter_names(model)
        >>> y, sigma = (1.0, 2.0, 3.0), (1.0, 1.0, 1.0)
        >>> data = FitData(x=(0.0, 1.0, 2.0), y=y, sigma=sigma, axis_unit="1", value_unit="1")
        >>> result = t0_uncertainty(lambda v: np.full(3, v[name]), model, data, {name: 2.0})
        >>> round(result.parameters[0].sigma.value, 6)
        0.57735
    """
    names = set(parameter_names(model))
    missing, unknown = sorted(names - set(values)), sorted(set(values) - names)
    if missing or unknown:
        message = f"values must name every model parameter; missing {missing}, unknown {unknown}"
        raise ValueError(message)
    try:
        with np.errstate(all="ignore"):
            lin = linearise(evaluate, model, data, values)
    except FitError:
        return _not_finite(evaluate, model, data, values, scaling)
    try:
        with np.errstate(all="ignore"):
            check: StationarityCheck | None = stationarity_from(lin)
    except FitError:
        check = None
    tested = component_significance(t0_from(lin, scaling=scaling, stationarity=check), model)
    return vertex_definition(tested, model)


def component_significance(result: UncertaintyResult, model: FitModel) -> UncertaintyResult:
    """Flag the components whose amplitude the data do not show to be non-zero.

    A component with a declared amplitude is not significant when the Wald interval of that
    amplitude at `SIGNIFICANCE_LEVEL` contains 0: ``|A| < q * sigma_A``, with ``q`` the quantile
    of the result's family (normal 1.96, Student t with the fit's dof). Such an amplitude is
    listed in ``not_significant`` and the verdict gets ``component_not_significant``, a warning:
    a stray peak fitted to noise at a locally identifiable endpoint is the case that no other
    T0 reason catches. An amplitude without a Sigma (fixed, held or excluded) is not tested.

    Args:
        result (UncertaintyResult): A T0 result; a profile-likelihood result is returned as is.
        model (FitModel): The model, for the declared amplitude of each component.

    Returns:
        UncertaintyResult: The result, with the list and the reason where an amplitude is not
            significant.

    Examples:
        >>> from spectrafit.model.components import GaussianPeak
        >>> peak = GaussianPeak(
        ...     id="g",
        ...     amplitude=ParameterSpec(value=0.1),
        ...     center=ParameterSpec(value=0.0, vary=False),
        ...     sigma=ParameterSpec(value=1.0, vary=False),
        ... )
        >>> x = tuple(float(k) for k in range(-5, 6))
        >>> y, sigma = tuple(0.1 for _ in x), tuple(1.0 for _ in x)
        >>> data = FitData(x=x, y=y, sigma=sigma, axis_unit="1", value_unit="1")
        >>> model = FitModel(components=(peak,))
        >>> amplitude = qualified(peak, "amplitude")
        >>> flat = lambda v: np.full(len(x), v[amplitude])
        >>> values = {name: spec.value for name, spec in parameter_specs(model)}
        >>> result = t0_uncertainty(flat, model, data, values)
        >>> result.diagnostics.not_significant == (amplitude,)
        True
        >>> "component_not_significant" in result.verdict.reasons
        True
    """
    diagnostics = result.diagnostics
    if not isinstance(diagnostics, T0Diagnostics):
        return result
    by_name = {parameter.name: parameter for parameter in result.parameters}
    weak: list[str] = []
    for component in model.components:
        amplitude = type(component).AMPLITUDE
        if amplitude is None:
            continue
        name = qualified(component, amplitude)
        parameter = by_name.get(name)
        if parameter is None or not isinstance(parameter.sigma, Sigma):
            continue
        q = coverage_quantile(SIGNIFICANCE_LEVEL, diagnostics.quantile, diagnostics.dof)
        if abs(parameter.estimate) < q * parameter.sigma.value:
            weak.append(name)
    if not weak:
        return result
    verdict = Verdict.of(
        (*result.verdict.reasons, "component_not_significant"), result.verdict.passed
    )
    return UncertaintyResult(
        method=result.method,
        parameters=result.parameters,
        covariance=result.covariance,
        diagnostics=diagnostics.model_copy(update={"not_significant": tuple(weak)}),
        verdict=verdict,
    )


def vertex_definition(result: UncertaintyResult, model: FitModel) -> UncertaintyResult:
    """Flag a result with a quadratic background whose vertex is undefined.

    The verdict gets ``vertex_undefined``, a warning, when `undefined_vertices` names a
    component. No refit is made. The Sigma, so the answer too, follows the result's scaling:
    a result under another scaling is tested again, never given this one's reason.

    Args:
        result (UncertaintyResult): A T0 result; a profile-likelihood result is returned as is.
        model (FitModel): The fitted model.

    Returns:
        UncertaintyResult: The result, with the reason where a vertex is undefined.

    Examples:
        >>> from spectrafit.model.components import QuadraticBackground
        >>> bowl = QuadraticBackground(
        ...     id="bowl",
        ...     amplitude=ParameterSpec(value=0.01),
        ...     center=ParameterSpec(value=1.0),
        ...     offset=ParameterSpec(value=0.0, vary=False),
        ... )
        >>> x = np.arange(-2.0, 3.0)
        >>> y, sigma = tuple((0.01 * x**2).tolist()), (1.0,) * 5
        >>> data = FitData(x=tuple(x.tolist()), y=y, sigma=sigma, axis_unit="1", value_unit="1")
        >>> model = FitModel(components=(bowl,))
        >>> values = {name: spec.value for name, spec in parameter_specs(model)}
        >>> a, c = qualified(bowl, "amplitude"), qualified(bowl, "center")
        >>> result = t0_uncertainty(lambda v: v[a] * (x - v[c]) ** 2, model, data, values)
        >>> "vertex_undefined" in result.verdict.reasons
        True
    """
    if not undefined_vertices(result, model):
        return result
    verdict = Verdict.of((*result.verdict.reasons, "vertex_undefined"), result.verdict.passed)
    return UncertaintyResult(
        method=result.method,
        parameters=result.parameters,
        covariance=result.covariance,
        diagnostics=result.diagnostics,
        verdict=verdict,
    )


def component_requirement(
    result: UncertaintyResult, dchi2: Mapping[str, float]
) -> UncertaintyResult:
    """Flag the components whose drop-one test the data do not pass.

    ``dchi2`` maps a component id to its measured drop-one rise: the component's amplitude set
    to 0, the other parameters refitted from the endpoint, ``(chi2 without it - chi2 at the
    endpoint) / s^2``. A component whose rise is `not_required` is listed in the diagnostics'
    ``not_required`` and the verdict gets ``component_not_required``, a warning. The measurement
    needs an engine, so `spectrafit.fitting.fit_spectrum` makes it; `t0_uncertainty`, which has
    only a model evaluator, leaves every component unmeasured. The Wald test of
    `component_significance` is separate and unchanged.

    Args:
        result (UncertaintyResult): A T0 result; a profile-likelihood result is returned as is.
        dchi2 (Mapping[str, float]): The measured rise by component id, in model order; a
            component without an entry was not tested.

    Returns:
        UncertaintyResult: The result, with the list and the reason where a component is not
            required.

    Examples:
        >>> from spectrafit.model.components import ConstantBackground
        >>> model = FitModel(components=(ConstantBackground(id="bg", c=ParameterSpec(value=2.0)),))
        >>> (name,) = parameter_names(model)
        >>> y, sigma = (1.0, 2.0, 3.0), (1.0, 1.0, 1.0)
        >>> data = FitData(x=(0.0, 1.0, 2.0), y=y, sigma=sigma, axis_unit="1", value_unit="1")
        >>> result = t0_uncertainty(lambda v: np.full(3, v[name]), model, data, {name: 2.0})
        >>> flagged = component_requirement(result, {"g": 20.64, "h": 20.65})
        >>> [drop.component for drop in flagged.diagnostics.not_required]
        ['g']
        >>> "component_not_required" in flagged.verdict.reasons
        True
    """
    diagnostics = result.diagnostics
    if not isinstance(diagnostics, T0Diagnostics):
        return result
    drops = tuple(
        ComponentDrop(component=component, dchi2=rise)
        for component, rise in dchi2.items()
        if not_required(rise)
    )
    if not drops:
        return result
    verdict = Verdict.of((*result.verdict.reasons, "component_not_required"), result.verdict.passed)
    return UncertaintyResult(
        method=result.method,
        parameters=result.parameters,
        covariance=result.covariance,
        diagnostics=diagnostics.model_copy(update={"not_required": drops}),
        verdict=verdict,
    )


def _not_finite(
    evaluate: Evaluate,
    model: FitModel,
    data: FitData,
    values: Mapping[str, float],
    scaling: CovarianceScaling | None,
) -> UncertaintyResult:
    """Return the result for a model that cannot be evaluated or differenced.

    The residual sum of squares is that of the endpoint where the model is finite there (a
    difference step failed); where it is not, it is undefined and ``chi2`` and ``s2`` are None.

    Args:
        evaluate (Evaluate): The model.
        model (FitModel): The model.
        data (FitData): The data.
        values (Mapping[str, float]): The endpoint.
        scaling (CovarianceScaling | None): The caller's scaling, or None.

    Returns:
        UncertaintyResult: ``model_not_finite`` for the covariance and every free parameter.
    """
    specs = parameter_specs(model)
    endpoint = {name: float(values[name]) for name, _ in specs}
    rss = math.nan
    with np.errstate(all="ignore"):
        try:
            out = np.asarray(evaluate(dict(endpoint)), dtype=np.float64)
        except FitError:
            out = np.full(len(data.y), np.nan)
        if out.shape == (len(data.y),) and bool(np.all(np.isfinite(out))):
            residual = np.asarray(data.y, dtype=np.float64) - out
            if data.sigma is not None:
                residual = residual / np.asarray(data.sigma, dtype=np.float64)
            residual[list(data.masked)] = 0.0
            rss = float(np.sum(residual * residual))
    n_free = sum(spec.vary for _, spec in specs)
    stats = _statistics(
        scaling,
        rss=rss,
        dof=len(data.y) - len(data.masked) - n_free,
        weighted=data.sigma is not None,
    )
    reason: NoCovarianceReason = "model_not_finite"
    return _unavailable(
        specs,
        endpoint,
        reason,
        _Found(tied=tied_names(model)),
        _diagnostics(stats, svd=None, sandwich=NoCovariance(reason=reason), held=(), lin=None),
    )
