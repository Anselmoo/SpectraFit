"""Core's `success` and the SpectraFit 2 stationarity check agree on synthetic fits.

Since spectrafit-core 0.1.3, core reports ``success=True`` only for a convergence stop
(``gtol``, ``ftol``, ``xtol``, zero residual or ``no_improvement_possible``, never
``max_iterations``) at an end point whose Gauss-Newton predicted decrease, relative to the
RSS and over the parameters not held at an active bound, is at most `CORE_GN_TOL`
(``GN_STATIONARY_TOL`` in ``crates/spectrafit-solver/src/postfit.rs`` at v0.1.3). SpectraFit 2
keeps its own check beside it: the same Gauss-Newton measure from a
finite-difference Jacobian of the model, judged on the absolute decrease
``predicted_decrease <= tau`` and reporting the relative one as ``gn_rel``.

The verdicts can disagree in two ways that are not a defect of either side:

- The band. Core passes ``gn_rel <= 1e-6``, the check passes ``gn_rel <= tau / chi2`` with
  sigma and ``gn_rel <= tau / dof`` without; between the two edges they disagree by
  construction. Each case states whether its end point lies inside or outside the band.
- The budget. Core never reports success on a ``max_iterations`` stop, while the check judges
  only the end point, so a budget stop at a stationary end point disagrees outside the band.

So agreement is asserted at every convergence stop outside the band, and at a budget stop only
that core says no. A disagreement at a convergence stop outside the band is a finding: the
failure message carries both verdicts and both measures.

Cases: converged with no active bound (set B, seed 0), with and without sigma; converged with an
amplitude held at its bound 0 (set B, seed 45, an absent third peak); converged with a Gaussian
width held at its lower bound (projected bound step), with and without sigma; budget stops far from
the optimum, at a stationary end point and inside the band (width seeds 9 and 947 at a budget of 3:
a budget of 2 still ends far from the optimum and most seeds are stationary at 3, so 947, at gn_rel
4.6e-7 between the edges 5e-8 and 1e-6, is one of the few in-band end points of seeds 0 to 1999);
and a near-flat bowl whose vertex is unidentified, where a convergence test fires at a
non-stationary end point on arm64. For the bowl only the agreement is asserted, since its end point
may depend on the platform.
"""

from collections.abc import Callable
from typing import Literal

import pytest
from pydantic import BaseModel, ConfigDict
from tests.goodness import chi2_of
from tests.oracle.synthetic import bounded_set_b, width_at_bound
from tests.test_step_quadratic import bowl_start_model, flat_with_a_peak

from spectrafit.fitting import (
    FitData,
    FitRequest,
    FitResult,
    FitSettings,
    TrfSettings,
    fit_spectrum,
)
from spectrafit.model.components import FitModel, GaussianPeak, get, qualified

CORE_GN_TOL = 1e-6
"""Core's bound on the relative Gauss-Newton decrease (spectrafit-core 0.1.3)."""


class Case(BaseModel):
    """One synthetic fit and what both sides must say about it.

    Attributes:
        model (FitModel): Model with its start values.
        data (FitData): The spectrum.
        settings (FitSettings): Solver settings.
        check_passed (bool | None): The expected verdict of the check; None where only the
            agreement is asserted (the end point may depend on the platform).
        band (Literal["inside", "outside"]): Where ``gn_rel`` lies against the band.
        held (tuple[str, ...]): Parameters the check must hold at an active bound.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: FitModel
    data: FitData
    settings: FitSettings = TrfSettings()
    check_passed: bool | None
    band: Literal["inside", "outside"] = "outside"
    held: tuple[str, ...] = ()


def _held(model: FitModel, component_id: str, name: str) -> tuple[str, ...]:
    return (qualified(get(model, component_id, GaussianPeak), name),)


def _unweighted(data: FitData) -> FitData:
    return FitData(x=data.x, y=data.y, sigma=None, axis_unit="1", value_unit="1")


def _set_b(seed: int, *, absent_peak_held: bool, weighted: bool = True) -> Case:
    case = bounded_set_b(seed)
    held = _held(case.model, "g3", "amplitude") if absent_peak_held else ()
    data = case.data if weighted else _unweighted(case.data)
    return Case(model=case.model, data=data, check_passed=True, held=held)


def _width(  # noqa: PLR0913  # one keyword per column of the case table
    seed: int,
    max_iterations: int,
    *,
    check_passed: bool,
    band: Literal["inside", "outside"] = "outside",
    held: bool,
    weighted: bool = True,
) -> Case:
    case = width_at_bound(seed)
    return Case(
        model=case.model,
        data=case.data if weighted else _unweighted(case.data),
        settings=TrfSettings(iteration_limit=max_iterations),
        check_passed=check_passed,
        band=band,
        held=_held(case.model, "g", "sigma") if held else (),
    )


def _bowl() -> Case:
    _, model = bowl_start_model(1e-3)
    return Case(model=model, data=flat_with_a_peak(12), check_passed=None)


CASES: dict[str, Callable[[], Case]] = {
    "converged": lambda: _set_b(0, absent_peak_held=False),
    "converged_without_sigma": lambda: _set_b(0, absent_peak_held=False, weighted=False),
    "amplitude_at_bound": lambda: _set_b(45, absent_peak_held=True),
    "width_at_bound": lambda: _width(0, 200, check_passed=True, held=True),
    "width_at_bound_without_sigma": lambda: _width(
        0, 200, check_passed=True, held=True, weighted=False
    ),
    "budget_stop_far_from_optimum": lambda: _width(0, 1, check_passed=False, held=False),
    "budget_stop_at_stationary_end_point": lambda: _width(9, 3, check_passed=True, held=True),
    "budget_stop_inside_the_band": lambda: _width(
        947, 3, check_passed=False, band="inside", held=True
    ),
    "converged_off_stationary": _bowl,
}


def _verdicts(result: FitResult) -> str:
    outcome, check = result.outcome, result.stationarity
    return (
        f"core success={outcome.success} ({outcome.message}); SpectraFit 2 check "
        f"passed={check.passed}: predicted decrease {check.predicted_decrease:.4g} "
        f"({check.decrease_kind}) vs tau {check.tau:g}, gn_rel {check.gn_rel:.4g} "
        f"vs core {CORE_GN_TOL:g}, chi2 {check.chi2:.6g}"
    )


@pytest.mark.parametrize("name", sorted(CASES))
def test_core_success_and_the_stationarity_check_agree(name: str) -> None:
    case = CASES[name]()
    result = fit_spectrum(FitRequest(model=case.model, data=case.data, settings=case.settings))
    check = result.stationarity
    verdicts = _verdicts(result)
    # without sigma the check scales by s^2 = RSS / dof, so its edge is tau / dof
    edge = check.tau / (chi2_of(check) if check.decrease_kind == "delta_chi2" else check.dof)
    low, high = sorted((CORE_GN_TOL, edge))
    inside = low < check.gn_rel <= high
    assert inside is (case.band == "inside"), f"band: expected {case.band}: {verdicts}"
    if result.outcome.message == "max_iterations":
        assert not result.outcome.success, f"core success on a budget stop: {verdicts}"
    elif not inside:
        assert result.outcome.success is check.passed, f"verdicts disagree: {verdicts}"
    if case.check_passed is not None:
        assert check.passed is case.check_passed, verdicts
    assert set(case.held) <= set(check.held), (check.held, verdicts)


@pytest.mark.parametrize("name", sorted(CASES))
def test_core_success_follows_its_own_measure_on_the_checks_gn_rel(name: str) -> None:
    """At a convergence stop, ``success`` is ``gn_rel <= 1e-6`` on the check's Jacobian.

    Core differentiates analytically and holds a bound within 1e-12, the check differences
    numerically and holds within 1e-4 of the box: on these cases the two still agree.
    """
    case = CASES[name]()
    result = fit_spectrum(FitRequest(model=case.model, data=case.data, settings=case.settings))
    if result.outcome.message == "max_iterations":
        assert not result.outcome.success, _verdicts(result)
        return
    stationary = result.stationarity.gn_rel <= CORE_GN_TOL
    assert result.outcome.success is stationary, _verdicts(result)
