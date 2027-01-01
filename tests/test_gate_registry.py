"""The gate covers what SpectraFit ships, and a silenced warning of any guarded kind fails it.

The lists of what is shipped come from the registries themselves: the ``Solver`` and
``UncertaintyMethod`` literals and the template library. The HC0 oracle is the closed form
``(X'X)^-1 X' diag(r^2) X (X'X)^-1`` in numpy, with the model written out and differentiated by
hand.

Two properties are covered by tests of several files, and each needs all of them green:

- no gaps: here, no gap in what is shipped, and a gap for every solver, template, sigma method, row
  and warning kind that loses its case; in tests/test_coverage_gate.py the line shapes;
- silenced warnings: here, one plant for each of the 19 kinds a shipped method can give; in
  tests/test_coverage_gate.py the two plants of the
  stationarity warning, and in tests/test_plateau.py one more in the product itself.
"""

import math
import re
from pathlib import Path
from typing import Final, get_args

import numpy as np
import pytest
from pydantic import ValidationError
from scipy import stats

from spectrafit.assess.profile import profile_likelihood
from spectrafit.fitting import FitResult, fit_spectrum
from spectrafit.fitting import autocorrelation as autocorrelation_module
from spectrafit.fitting.types import EngineWarningKind
from spectrafit.model.components import component_parameters, qualified
from spectrafit.model.templates.library import template_entries
from spectrafit.project.uncertainty import GATE_LEVELS, Interval, Sigma, UncertaintyMethod
from spectrafit.synthetic import gate as gate_module
from spectrafit.synthetic.gate import (
    _DEFAULT_METHODS,
    _ENGINE_SIGNALS,
    _NO_GATE_SIGNAL,
    _ROW_OF_METHOD,
    CASES,
    CaseName,
    GateCase,
    GateIntervalEstimate,
    GateParameterInterval,
    MethodId,
    MethodOutput,
    MethodRow,
    Scaling,
    SignalKind,
    StartRule,
    _covers,
    _fit_signals,
    _judge,
    _profiled,
    _Record,
    case_request,
    completeness_gaps,
    coverage_count_band,
    run_gate,
    t0_current,
    t0_sandwich,
    t1_profile,
)
from spectrafit.synthetic.gate_cases import case_spec, case_truth, floor_count
from spectrafit.synthetic.generate import generate

REPO: Final = Path(__file__).resolve().parents[1]
ROWS: Final = _DEFAULT_METHODS
ABSOLUTE: Final = MethodRow(method_id="t0_current", scaling="absolute")
PROFILE: Final = MethodRow(method_id="t1_profile_likelihood", scaling="absolute")
WITHOUT_CODE: Final[tuple[SignalKind, ...]] = ("bootstrap_refit_failed",)
"""The kinds nothing SpectraFit ships can give: the bootstrap methods have no code yet."""


def _case(name: CaseName) -> GateCase:
    return next(case for case in CASES if case.name == name)


def test_completeness_leaves_no_gap() -> None:
    assert completeness_gaps(CASES, ROWS) == ()


def test_completeness_names_every_shipped_item_that_loses_its_case_or_row() -> None:
    """Each solver, template and sigma method with code is a gap once its case or row is gone."""
    expected = {f"template {entry.name} has no bands case" for entry in template_entries()}
    expected |= {"solver lm has no bands case"}
    fewer = tuple(c for c in CASES if c.template is None and c.start.solver != "lm")
    assert expected <= set(completeness_gaps(fewer, ROWS))
    assert len(expected) == 7
    assert "sigma method t1_profile_likelihood has no row" in completeness_gaps(CASES, (ABSOLUTE,))
    assert "sigma method t0_covariance has no row" in completeness_gaps(CASES, (PROFILE,))
    without_t1 = tuple(c for c in CASES if c.name != "T1")
    gaps = completeness_gaps(without_t1, ROWS)
    assert "method row t1_profile_likelihood/absolute has no bands case" in gaps


def test_a_floor_that_cannot_fail_does_not_guard_its_kind() -> None:
    """D1's ``rank_deficient`` rate of 1/500 gives a floor of 0, so D2 alone guards the kind."""
    without = tuple(c for c in CASES if c.name not in {"D2", "D6"})
    assert any(f.kind == "rank_deficient" for c in without for f in c.signal_floors)
    gap = "signal kind rank_deficient has no floor that can fail at N = 500"
    assert gap in completeness_gaps(without, ROWS)
    assert gap not in completeness_gaps(CASES, ROWS)


@pytest.mark.parametrize("kind", sorted(set(get_args(SignalKind.__value__)) - set(WITHOUT_CODE)))
def test_every_kind_a_shipped_method_can_give_is_a_gap_without_its_floors(kind: SignalKind) -> None:
    without = tuple(
        c.model_copy(update={"signal_floors": tuple(f for f in c.signal_floors if f.kind != kind)})
        for c in CASES
    )
    gap = f"signal kind {kind} has no floor that can fail at N = 500"
    assert completeness_gaps(without, ROWS) == (gap,)


def test_a_kind_only_unbuilt_methods_give_is_a_gap_again_once_one_is_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No fit can show the bootstrap's warning while no bootstrap runs, so it needs no floor.

    The exemption hangs on the registry of the methods, not on a list of kinds: with one of the
    three methods built the gap is back.
    """
    gap = "signal kind bootstrap_refit_failed has no floor that can fail at N = 500"
    methods = [m for m in _ROW_OF_METHOD if "bootstrap" in m]
    assert len(methods) == 3
    assert gap not in completeness_gaps(CASES, ROWS)
    for method in methods:
        built = {**_ROW_OF_METHOD, method: "t0_current"}
        monkeypatch.setattr(gate_module, "_ROW_OF_METHOD", built)
        assert gap in completeness_gaps(CASES, ROWS)


@pytest.mark.parametrize("scaling", get_args(Scaling.__value__))
def test_d8_has_no_derivative_by_the_centre_of_its_peak(scaling: Scaling) -> None:
    """The step of the difference is lost in the axis value: 1e13 + 1.8e-5 is 1e13 in 64 bits."""
    request = case_request("D8", 0, scaling)
    background, peak = request.model.components
    step = 3.0 * np.finfo(np.float64).eps ** (1.0 / 3.0)
    assert 1e13 + 50.0 + step == 1e13 + 50.0
    rules = {rule.name: rule.column for rule in fit_spectrum(request).stationarity.rules}
    assert rules.pop(qualified(peak, "center")) == "refused"
    assert set(rules.values()) == {"used"}
    assert background.kind == "constant"


def test_d9_shows_less_of_the_rise_than_an_open_profile_allows() -> None:
    """The bound beside the floor: an endless rate worsens chi2 by about 0.001, far below 1.

    So on the noise-free curve no profile of the rate closes above; noise closes it in a few fits.
    """
    signal = generate(case_spec("D9", 0))
    lacking = (np.asarray(signal.clean) - 100.0) / np.asarray(signal.sigma)
    assert float(np.sum(lacking**2)) == pytest.approx((100.0 * math.exp(-8.0)) ** 2, rel=1e-3)
    assert float(np.sum(lacking**2)) < 0.002


def test_every_engine_warning_is_a_gate_signal_or_named_as_none_with_its_reason() -> None:
    """A new kind of the engine cannot pass the gate unseen: it belongs in exactly one table."""
    kinds = get_args(EngineWarningKind.__value__)
    assert sorted([*_ENGINE_SIGNALS, *_NO_GATE_SIGNAL]) == sorted(kinds)
    assert all(reason.strip() for reason in _NO_GATE_SIGNAL.values())
    assert set(_ENGINE_SIGNALS.values()) <= set(get_args(SignalKind.__value__))


@pytest.mark.structural
def test_every_sigma_method_is_listed_and_an_unbuilt_one_has_no_code() -> None:
    listed = _ROW_OF_METHOD
    assert set(listed) == set(get_args(UncertaintyMethod.__value__))
    source = "\n".join(
        path.read_text("utf-8") for path in (REPO / "src" / "spectrafit").rglob("*.py")
    )
    for method, row in listed.items():
        assert (re.search(rf'method="{method}"', source) is None) == (row is None), method


@pytest.mark.parametrize(
    ("method", "scaling", "case", "runs"),
    [
        ("t0_current", "absolute", "G5", True),
        ("t0_current", "scaled", "G5", False),
        ("t0_current", "scaled", "G1", True),
        ("t0_current", "scaled", "D5", False),
        ("t1_profile_likelihood", "absolute", "T1", True),
        ("t1_profile_likelihood", "scaled", "T1", True),
        ("t1_profile_likelihood", "absolute", "G1", False),
        ("t1_profile_likelihood", "absolute", "D9", True),
        ("t1_profile_likelihood", "scaled", "D9", True),
        ("t0_current", "absolute", "D9", False),
        ("t0_current", "scaled", "D9", False),
        ("t0_sandwich", "scaled", "D9", False),
        ("t0_sandwich", "scaled", "G5", True),
        ("t0_sandwich", "scaled", "G1", True),
        ("t0_sandwich", "scaled", "H1", True),
        ("t0_sandwich", "absolute", "G5", False),
        ("t0_sandwich", "scaled", "T1", False),
    ],
)
def test_a_row_runs_only_where_its_method_and_scaling_apply(
    method: MethodId, scaling: Scaling, case: CaseName, *, runs: bool
) -> None:
    assert MethodRow(method_id=method, scaling=scaling).applies(_case(case)) is runs


def test_the_profile_row_reads_the_intervals_of_the_profile() -> None:
    result = fit_spectrum(case_request("T1", 0, "absolute"))
    profile = {p.name: p for p in profile_likelihood(result).parameters}
    output = t1_profile(result)
    assert tuple(e.level for e in output.estimates) == GATE_LEVELS
    for estimate in output.estimates:
        assert estimate.method == "t1_profile_likelihood"
        assert [p.name for p in estimate.parameters] == list(profile)
        for got in estimate.parameters:
            want = profile[got.name]
            interval = next(i for i in want.intervals if i.level == estimate.level)
            assert isinstance(want.sigma, Sigma)
            assert (got.sigma, got.lower, got.upper) == (
                want.sigma.value,
                interval.lower,
                interval.upper,
            )
    assert set(output.signals) >= set(t0_current(result).signals)


def test_an_open_profile_level_has_no_ends_and_a_bound_keeps_its_flag() -> None:
    """The open level does not cover, the bound one keeps its real cover status."""
    sigma = Sigma(value=0.5, method="profile_likelihood")
    at_bound = Interval(level=GATE_LEVELS[0], lower=0.0, upper=1.5, lower_at_bound=True)
    closed = _profiled("width", 1.0, sigma, (at_bound,), GATE_LEVELS[0])
    assert (closed.lower, closed.upper) == (0.0, 1.5)
    assert (closed.lower_at_bound, closed.upper_at_bound) == (True, False)
    assert _covers(closed, 0.0)
    opened = _profiled("width", 1.0, sigma, (at_bound,), GATE_LEVELS[1])
    assert (opened.sigma, opened.lower, opened.upper) == (0.5, None, None)
    assert not _covers(opened, 1.0)


def _curve_jacobian(x: np.ndarray, height: float, centre: float, width: float) -> np.ndarray:
    """Return the ``n x 4`` Jacobian of a constant plus a Gaussian, differentiated by hand."""
    u = (x - centre) / width
    bell = np.exp(-0.5 * u * u)
    columns = (np.ones_like(x), bell, height * bell * u / width, height * bell * u * u / width)
    return np.column_stack(columns)


def _g1_jacobian(result: FitResult) -> tuple[np.ndarray, np.ndarray]:
    """Return the Jacobian and residuals of a constant plus a Gaussian, written out by hand.

    Args:
        result (FitResult): A fit of G5 or G1.

    Returns:
        tuple[np.ndarray, np.ndarray]: ``n x 4`` columns in the order c, amplitude, center, sigma,
            and the residuals.
    """
    x = np.asarray(result.request.data.x)
    level, height, centre, width = (p.value for p in result.outcome.parameters)
    u = (x - centre) / width
    bell = np.exp(-0.5 * u * u)
    residual = np.asarray(result.request.data.y) - level - height * bell
    return _curve_jacobian(x, height, centre, width), residual


@pytest.mark.parametrize("case", ["G1", "G5", "G6", "H1", "H2"])
def test_the_sandwich_row_is_the_hc0_error_with_the_student_t_quantile(case: CaseName) -> None:
    result = fit_spectrum(case_request(case, 1, "scaled"))
    jacobian, residual = _g1_jacobian(result)
    bread = np.linalg.inv(jacobian.T @ jacobian)
    meat = jacobian.T @ (jacobian * (residual**2)[:, None])
    hc0 = np.sqrt(np.diag(bread @ meat @ bread))
    dof = len(residual) - 4
    for estimate in t0_sandwich(result).estimates:
        quantile = stats.t.ppf(0.5 + estimate.level / 2.0, dof)
        for got, sigma in zip(estimate.parameters, hc0, strict=True):
            assert got.sigma == pytest.approx(sigma, rel=1e-6)
            assert got.upper is not None
            assert got.upper - got.estimate == pytest.approx(quantile * sigma, rel=1e-6)


def _hc0_miss(case: CaseName, n: int, trials: int = 20_000) -> float:
    """Return the chance that a correct HC0 row misses the 95 % band on the amplitude of a case.

    The model is linear in its parameters at the truth, so no fit is run: the errors are the
    closed-form least-squares ones of seeded Gaussian noise with the case's noise level per point.

    Args:
        case (CaseName): A constant plus a Gaussian.
        n (int): Replicates of the gate run the chance is for.
        trials (int): Simulated data sets that give the true coverage.

    Returns:
        float: Binomial probability of a count outside the band.
    """
    signal = generate(case_spec(case, 0))
    x, sigma = np.asarray(signal.axis), np.asarray(signal.sigma)
    _, height, centre, width = (truth.value for truth in case_truth(case))
    jacobian = _curve_jacobian(x, height, centre, width)
    solve = np.linalg.inv(jacobian.T @ jacobian) @ jacobian.T
    quantile = stats.t.ppf(0.975, len(x) - 4)
    rng = np.random.default_rng(20261222)
    covered = 0
    for _ in range(trials // 1000):
        noise = rng.standard_normal((1000, len(x))) * sigma
        error = noise @ solve.T
        hc0 = np.sqrt((noise - error @ jacobian.T) ** 2 @ (solve[1] ** 2))
        covered += int(np.count_nonzero(np.abs(error[:, 1]) <= quantile * hc0))
    low, high = coverage_count_band(n, 0.93, 0.97)
    rate = covered / trials
    return float(stats.binom.cdf(low - 1, n, rate) + stats.binom.sf(high, n, rate))


def test_the_sandwich_row_is_decided_only_where_n_2000_can_tell_a_miss() -> None:
    """What the number of points allows: 401 points give a coin flip, 1601 points a judgement."""
    sandwich = MethodRow(method_id="t0_sandwich", scaling="scaled")
    deciding = {c.name for c in CASES if sandwich.decides(c)}
    assert deciding == {"H1", "H2"}
    assert all(_hc0_miss(name, 2000) < 0.01 for name in sorted(deciding))
    assert _hc0_miss("G5", 2000) > 0.2


def test_a_reported_row_shows_its_bands_and_still_fails_on_an_exception() -> None:
    sandwich = MethodRow(method_id="t0_sandwich", scaling="scaled")
    raised = _Record(case="G5", row=sandwich, replicate=0, exception_type="FitError")
    judged = {c.criterion: c for c in _judge(_case("G5"), sandwich, (raised,)).criteria}
    assert (judged["coverage_95"].passed, judged["coverage_95"].diagnostic) == (False, True)
    assert (judged["no_exception"].passed, judged["no_exception"].diagnostic) == (False, False)
    fine = _Record(case="H1", row=sandwich, replicate=0, exception_type="FitError")
    decided = {c.criterion: c for c in _judge(_case("H1"), sandwich, (fine,)).criteria}
    assert not decided["coverage_95"].diagnostic


def test_a_row_that_is_only_reported_is_a_gap() -> None:
    without = tuple(c for c in CASES if c.name not in {"H1", "H2"})
    gap = "method row t0_sandwich/scaled has no bands case"
    assert gap in completeness_gaps(without, ROWS)
    assert gap not in completeness_gaps(CASES, ROWS)


def test_the_relative_bias_clause_can_be_met_by_every_bands_case() -> None:
    """At N = 2000 an unbiased estimate misses 1 % with a chance below 1e-3, on every parameter.

    The chance is ``2 Phi(-0.01 |truth| sqrt(N) / s)``; the largest is that of X2's level.
    """
    chance: dict[str, float] = {}
    for case in (c for c in CASES if c.regime == "bands" and c.snr > 50.0):
        truth = {t.name: t.value for t in case_truth(case.name)}
        fit = fit_spectrum(case_request(case.name, 0, "absolute"))
        for p in t0_current(fit).estimates[0].parameters:
            value = truth[p.name]
            if value != 0.0 and p.sigma is not None:
                z = 0.01 * abs(value) * math.sqrt(2000) / p.sigma
                chance[f"{case.name} {p.name}"] = float(2.0 * stats.norm.sf(z))
    assert len(chance) > 100
    assert {name: value for name, value in chance.items() if value >= 1e-3} == {}


def test_the_sandwich_row_has_no_interval_where_the_doors_show_no_robust_error() -> None:
    output = t0_sandwich(fit_spectrum(case_request("G1", 0, "absolute")))
    assert all(p.sigma is None and p.lower is None for p in output.estimates[0].parameters)


GUARDS: Final[tuple[tuple[SignalKind, CaseName, int], ...]] = (
    ("non_stationary_endpoint", "D4", 20),
    ("engine_not_converged", "D4", 20),
    ("no_sigma", "D2", 5),
    ("rank_deficient", "D2", 5),
    ("vertex_undefined", "D3", 10),
    ("parameter_poorly_determined", "D3", 10),
    ("component_not_significant", "D1", 20),
    ("component_not_required", "D1", 10),
    ("chi2_inconsistent_with_sigma", "D5", 5),
    ("parameter_at_bound", "D6", 200),
    ("ill_conditioned", "D7", 120),
    ("correlated_residuals", "G7", 10),
    ("stopped_on_plateau", "D2", 5),
    ("shifted_estimates", "G3", 5),
    ("no_covariance", "D8", 10),
    ("stationarity_not_checked", "D8", 10),
    ("derivative_unresolved", "D8", 10),
    ("profile_not_closed", "D9", 10),
    ("profile_refit_failed", "D9", 30),
)
"""Per guarded kind: the case with its highest floor and an N at which that floor is above 0."""


def test_the_guards_name_every_kind_with_a_floor_that_can_fail() -> None:
    kinds = set(get_args(SignalKind.__value__)) - set(WITHOUT_CODE)
    assert {kind for kind, _, _ in GUARDS} == kinds


@pytest.mark.parametrize(("kind", "case", "n"), GUARDS)
def test_plant_a_warning_the_gate_no_longer_sees_fails_the_floor_of_its_kind(
    monkeypatch: pytest.MonkeyPatch, kind: SignalKind, case: CaseName, n: int
) -> None:
    """Without the plant the floor holds; silenced, the kind is a miss with a count of 0."""
    seen, profiled = _fit_signals, t1_profile
    row = PROFILE if case == "D9" else ABSOLUTE

    def silenced(result: FitResult, sigmas: list[float | None]) -> tuple[SignalKind, ...]:
        return tuple(k for k in seen(result, sigmas) if k != kind)

    def silenced_profile(result: FitResult) -> MethodOutput:
        output = profiled(result)
        kept = tuple(k for k in output.signals if k != kind)
        return MethodOutput(estimates=output.estimates, signals=kept)

    def floor_of() -> tuple[int | None, int, bool]:
        gate = run_gate(n, cases=(case,), methods=(row,))
        found = next(c for c in gate.criteria if c.kind == kind)
        return found.count, found.n, found not in gate.misses

    count, judged, passed = floor_of()
    rate = next(f.reference_rate for f in _case(case).signal_floors if f.kind == kind)
    assert floor_count(judged, rate, 1e-4) >= 1
    assert count is not None
    assert count > 0
    assert passed
    monkeypatch.setattr(gate_module, "_fit_signals", silenced)
    monkeypatch.setattr(gate_module, "t1_profile", silenced_profile)
    assert floor_of() == (0, judged, False)


def test_plant_h_a_disabled_autocorrelation_test_fails_the_g7_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plant (h): the level of the residual test is 0, so the product never warns.

    On G7 the kind floor fails, and so does the 99 % rate: nothing else sees correlated noise.
    """
    monkeypatch.setattr(autocorrelation_module, "AUTOCORRELATION_ALPHA", 0.0)
    gate = run_gate(10, cases=("G7",), methods=(ABSOLUTE,))
    judged = {c.criterion: c for c in gate.criteria if not c.diagnostic}
    assert (judged["signal_kind_floor"].count, judged["signal_kind_floor"].passed) == (0, False)
    assert not judged["signal_rate"].passed


def test_g7_must_warn_and_its_band_figures_are_diagnostics() -> None:
    gate = run_gate(10, cases=("G7",))
    assert gate.misses == ()
    bands = [c for c in gate.criteria if c.criterion.startswith("coverage")]
    assert len(bands) == 2 * 2 * 4
    assert all(c.diagnostic for c in bands)
    assert {c.criterion for c in gate.criteria if not c.diagnostic} == {
        "signal_rate",
        "signal_kind_floor",
        "no_exception",
    }


def _silent(value: float) -> MethodOutput:
    """Return a method output for G3 without intervals or signals, every estimate at ``value``."""
    names = [
        qualified(component, name)
        for component in case_request("G3", 0, "absolute").model.components
        for name, _ in component_parameters(component)
    ]
    parameters = tuple(GateParameterInterval(name=name, estimate=value) for name in names)
    return MethodOutput(
        estimates=tuple(
            GateIntervalEstimate(method="t0_current", level=level, parameters=parameters)
            for level in GATE_LEVELS
        )
    )


def test_a_silent_wrong_minimum_of_g3_still_decides() -> None:
    """Moving G3 out of the bands keeps the wrong-minimum rule on it."""
    records = tuple(
        _Record(case="G3", row=ABSOLUTE, replicate=r, output=_silent(float(r)), chi2_excess=excess)
        for r, excess in enumerate((0.0, 5.0))
    )
    judged = _judge(_case("G3"), ABSOLUTE, records)
    found = [c for c in judged.criteria if c.criterion == "wrong_minimum_signal_rate"]
    assert [(c.count, c.n, c.passed, c.diagnostic) for c in found] == [(0, 1, False, False)]
    assert judged.wrong is not None
    assert (judged.wrong.n_wrong, judged.wrong.n_wrong_signalled) == (1, 0)


@pytest.mark.parametrize("extra", [{"reports_bands": True}, {"stated_sigma": 0.5}])
def test_a_bands_case_refuses_what_belongs_to_a_warn_case(extra: dict[str, float]) -> None:
    with pytest.raises(ValidationError, match="judges its bands with the true sigma"):
        GateCase.model_validate(
            {
                "name": "G1",
                "regime": "bands",
                "stream": 1,
                "scaled_applicable": True,
                "snr": 100.0,
                "start": StartRule(stream=1001),
                **extra,
            }
        )
