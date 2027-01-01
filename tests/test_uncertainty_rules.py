"""Edge rules of the uncertainty contract: messages, boundaries and interval rows.

Each test pins one rule of `spectrafit.project.uncertainty` at the value where it turns: the
exact text a refused result or level reports, a boundary that is inclusive or exclusive as the
docstrings say, and the rows `as_interval_estimate` derives. The results are the fixed examples
of `tests.uncertainty_strategies`, changed in one place each.
"""

import math
from statistics import NormalDist

import pytest
from pydantic import ValidationError
from tests.uncertainty_strategies import example_t0, example_t1

from spectrafit.project import uncertainty
from spectrafit.project.uncertainty import (  # _crossing and _wald: the helpers under test
    CHI2_Z_LIMIT,
    GATE_LEVELS,
    Covariance,
    NoCovariance,
    NoSigma,
    ParameterUncertainty,
    ProfileDiagnostics,
    ProfileTrace,
    Sigma,
    T0Diagnostics,
    UncertaintyError,
    UncertaintyResult,
    Verdict,
    _crossing,
    _wald,
    as_interval_estimate,
    coverage_quantile,
)

Z975 = NormalDist().inv_cdf(0.975)
"""The 95 % two-sided normal quantile, from the standard library."""


def _t0_diagnostics() -> T0Diagnostics:
    """Return the diagnostics of the T0 example.

    Returns:
        T0Diagnostics: Absolute scaling, normal quantile, ``chi2_z = 0.3``.
    """
    diagnostics = example_t0().diagnostics
    assert isinstance(diagnostics, T0Diagnostics)
    return diagnostics


def _t1_diagnostics() -> ProfileDiagnostics:
    """Return the diagnostics of the T1 example.

    Returns:
        ProfileDiagnostics: Absolute scaling, ``max_threshold = 9``, traces of amplitude and
            center.
    """
    diagnostics = example_t1().diagnostics
    assert isinstance(diagnostics, ProfileDiagnostics)
    return diagnostics


def _messages(caught: pytest.ExceptionInfo[ValidationError]) -> tuple[str, ...]:
    """Return the messages of a validation error, each without Pydantic's ``Value error, ``.

    Args:
        caught (pytest.ExceptionInfo[ValidationError]): The caught error.

    Returns:
        tuple[str, ...]: One message per error, compared whole by the tests.
    """
    return tuple(error["msg"].removeprefix("Value error, ") for error in caught.value.errors())


def _refusal(result: UncertaintyResult) -> tuple[str, ...]:
    """Revalidate a result and return the messages of the validation error.

    Args:
        result (UncertaintyResult): An instance built without validation (`model_copy`).

    Returns:
        tuple[str, ...]: The messages, as `_messages` gives them.
    """
    with pytest.raises(ValidationError) as caught:
        UncertaintyResult.model_validate(result)
    return _messages(caught)


def _t1_with(
    parameters: tuple[ParameterUncertainty, ...], traces: tuple[ProfileTrace, ...]
) -> UncertaintyResult:
    """Return a T1 result of given parameters and traces, profiled to a threshold of 9.

    Args:
        parameters (tuple[ParameterUncertainty, ...]): The parameters.
        traces (tuple[ProfileTrace, ...]): Their profile traces.

    Returns:
        UncertaintyResult: Absolute scaling, normal quantile, an empty verdict.
    """
    return UncertaintyResult(
        method="t1_profile_likelihood",
        parameters=parameters,
        covariance=NoCovariance(reason="not_a_covariance_method"),
        diagnostics=_t1_diagnostics().model_copy(update={"traces": traces}),
        verdict=Verdict.of(()),
    )


def _profiled(name: str, estimate: float) -> ParameterUncertainty:
    """Return a T1 parameter with a profile sigma of 0.5 and no stored interval.

    Args:
        name (str): The name.
        estimate (float): The estimate.

    Returns:
        ParameterUncertainty: The parameter.
    """
    return ParameterUncertainty(
        name=name, estimate=estimate, sigma=Sigma(value=0.5, method="profile_likelihood")
    )


def test_a_negative_zero_estimate_is_stored_as_positive_zero() -> None:
    parameter = ParameterUncertainty(name="p", estimate=-0.0, sigma=NoSigma(reason="fixed"))
    assert math.copysign(1.0, parameter.estimate) == 1.0


def test_an_explicit_kind_picks_the_branch_over_a_field_of_the_other_one() -> None:
    """The module docstring: "An explicit ``kind`` is honoured"; ``value`` alone means Sigma."""
    data = {"kind": "no_sigma", "value": 0.5, "method": "engine_covariance"}
    with pytest.raises(ValidationError) as caught:
        ParameterUncertainty.model_validate({"name": "p", "estimate": 1.0, "sigma": data})
    locations = {error["loc"] for error in caught.value.errors()}
    assert locations == {
        ("sigma", "no_sigma", "reason"),
        ("sigma", "no_sigma", "value"),
        ("sigma", "no_sigma", "method"),
    }


def test_a_passed_coverage_check_makes_a_verdict_without_reasons_defensible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`COVERAGE_CHECKS` is empty today; a check registered in it earns the status."""
    monkeypatch.setattr(uncertainty, "COVERAGE_CHECKS", frozenset({"chi2_consistent_with_sigma"}))
    assert Verdict.of((), ("chi2_consistent_with_sigma",)).status == "defensible"
    assert Verdict.of(()).status == "unflagged"
    assert Verdict.of(("ill_conditioned",), ("chi2_consistent_with_sigma",)).status == "warning"


@pytest.mark.parametrize("level", [0.0, 1.0, 1.5, math.nan])
def test_a_level_outside_the_unit_interval_names_its_next_step(level: float) -> None:
    with pytest.raises(UncertaintyError) as caught:
        coverage_quantile(level, "normal", 3)
    assert caught.value.problem == f"level {level!r} is not strictly between 0 and 1"
    assert caught.value.next_step == "ask for a coverage such as 0.95"


def test_a_student_t_quantile_without_dof_names_its_next_step() -> None:
    with pytest.raises(UncertaintyError) as caught:
        coverage_quantile(0.95, "student_t", 0)
    assert caught.value.next_step == "fit fewer parameters or more points"


@pytest.mark.parametrize(("scaling", "expected"), [("absolute", "normal"), ("scaled", "student_t")])
def test_a_quantile_family_against_the_scaling_names_the_expected_one(
    scaling: str, expected: str
) -> None:
    wrong = "student_t" if expected == "normal" else "normal"
    data = _t0_diagnostics().model_dump() | {"scaling": scaling, "quantile": wrong}
    with pytest.raises(ValidationError) as caught:
        T0Diagnostics.model_validate(data)
    assert _messages(caught) == (
        f"quantile {wrong!r} does not fit scaling {scaling!r}; expected {expected!r}",
    )


def test_a_trace_whose_minimum_is_at_the_threshold_has_no_edge() -> None:
    """`_crossing`: "None if ... the minimum itself is already at or above ``t``"."""
    assert _crossing((0.0, 1.0, 2.0), (2.0, 1.0, 2.0), 1, -1, 1.0) is None
    assert _crossing((0.0, 1.0, 2.0), (2.0, 1.0, 2.0), 1, 1, 1.0) is None


def test_a_trace_that_reaches_the_threshold_on_its_last_point_has_that_edge() -> None:
    """The rise reaches ``t`` at the last value exactly: the edge is that value."""
    assert _crossing((0.0, 1.0, 2.0), (1.0, 0.0, 1.0), 1, 1, 1.0) == 2.0
    assert _crossing((0.0, 1.0, 2.0), (1.0, 0.0, 1.0), 1, -1, 1.0) == 0.0


def test_a_parameter_without_a_trace_names_its_next_step() -> None:
    result = _t1_with((_profiled("p", 10.0),), ())
    with pytest.raises(UncertaintyError) as caught:
        as_interval_estimate(result, 0.9)
    assert (
        caught.value.problem
        == "'p' has neither a stored interval at this level nor a profile trace"
    )
    assert caught.value.next_step == "run the profile for it, or ask for a stored level"


def test_a_trace_that_closes_on_one_side_only_gives_no_edges_and_keeps_its_sigma() -> None:
    trace = ProfileTrace(
        name="p", values=(9.0, 9.5, 10.0, 10.5, 11.0), delta_chi2=(4.0, 1.0, 0.0, 1.0, 1.5)
    )
    (row,) = as_interval_estimate(_t1_with((_profiled("p", 10.0),), (trace,)), 0.95).parameters
    assert (row.lower, row.upper, row.sigma) == (None, None, 0.5)


def test_an_interpolated_row_keeps_the_profile_sigma() -> None:
    (row, *_) = as_interval_estimate(example_t1(), 0.9).parameters
    assert row.name == "amplitude"
    assert row.sigma == 0.5
    assert row.lower is not None
    assert row.upper is not None


def test_an_estimate_on_an_edge_of_its_profile_interval_is_bracketed() -> None:
    """The bracket is closed: ``lower <= estimate <= upper``; the 1-sigma threshold is exactly 1.

    Each trace rises by exactly 1 at its ends, so the edges are 9 and 11 exactly.
    """
    low = ProfileTrace(name="low", values=(9.0, 10.0, 11.0), delta_chi2=(1.0, 0.0, 1.0))
    high = ProfileTrace(name="high", values=(9.0, 10.0, 11.0), delta_chi2=(1.0, 0.0, 1.0))
    result = _t1_with((_profiled("low", 9.0), _profiled("high", 11.0)), (low, high))
    rows = as_interval_estimate(result, GATE_LEVELS[0]).parameters
    assert [(row.lower, row.upper) for row in rows] == [(9.0, 11.0), (9.0, 11.0)]


def test_a_profile_that_does_not_bracket_its_estimate_names_it() -> None:
    trace = ProfileTrace(name="p", values=(9.0, 10.0, 11.0), delta_chi2=(1.0, 0.0, 1.0))
    with pytest.raises(UncertaintyError) as caught:
        as_interval_estimate(_t1_with((_profiled("p", 8.0),), (trace,)), GATE_LEVELS[0])
    assert caught.value.problem == "the profile of 'p' does not bracket its estimate"
    assert caught.value.next_step == "re-run the profile from the fitted endpoint"


def _at_threshold(max_threshold: float) -> UncertaintyResult:
    """Return a T1 result of one parameter profiled to exactly ``max_threshold``.

    Args:
        max_threshold (float): The profile's largest threshold.

    Returns:
        UncertaintyResult: Parameter ``p`` at 10, its trace rising to 8 on both sides.
    """
    trace = ProfileTrace(
        name="p", values=(8.0, 9.0, 10.0, 11.0, 12.0), delta_chi2=(8.0, 2.0, 0.0, 2.0, 8.0)
    )
    result = _t1_with((_profiled("p", 10.0),), (trace,))
    diagnostics = result.diagnostics.model_copy(update={"max_threshold": max_threshold})
    return UncertaintyResult.model_validate(result.model_copy(update={"diagnostics": diagnostics}))


def test_a_level_whose_threshold_is_the_profile_range_is_read_from_the_trace() -> None:
    """``interval_threshold(0.99, normal)`` equal to ``max_threshold``: not above it."""
    threshold = NormalDist().inv_cdf(0.995) ** 2
    (row,) = as_interval_estimate(_at_threshold(threshold), 0.99).parameters
    assert row.lower is not None


def test_a_threshold_at_the_slack_bound_is_still_within_the_profile_range() -> None:
    """The comparison is ``threshold > max_threshold * (1 + 1e-12)``: equality is accepted."""
    threshold = NormalDist().inv_cdf(0.995) ** 2
    max_threshold = threshold / (1.0 + 1e-12)
    while max_threshold * (1.0 + 1e-12) < threshold:
        max_threshold = math.nextafter(max_threshold, math.inf)
    assert max_threshold * (1.0 + 1e-12) == threshold
    assert max_threshold < threshold
    (row,) = as_interval_estimate(_at_threshold(max_threshold), 0.99).parameters
    assert row.lower is not None


def test_a_level_beyond_the_profile_range_names_its_next_step() -> None:
    with pytest.raises(UncertaintyError) as caught:
        as_interval_estimate(example_t1(), 0.999)
    assert caught.value.next_step == "re-run the profiles to a larger threshold"


def test_a_wald_interval_with_one_infinite_edge_is_refused() -> None:
    """``1.7e308 + 1e308`` overflows, ``1.7e308 - 1e308`` does not: one edge is enough."""
    parameter = ParameterUncertainty(
        name="huge", estimate=1.7e308, sigma=Sigma(value=1e308, method="t0_covariance_absolute")
    )
    with pytest.raises(UncertaintyError) as caught:
        _wald(parameter, 1e308, 1.0)
    assert caught.value.problem == "the interval of 'huge' is not finite"
    assert caught.value.next_step == "use a smaller level or check the sigma"


def test_a_t0_parameter_without_sigma_has_no_edges_even_with_a_stored_interval() -> None:
    """`as_interval_estimate`: stored intervals of a `NoSigma` parameter count in T1 only."""
    example = example_t0()
    width = example.parameters[2].model_copy(
        update={
            "sigma": NoSigma(reason="not_estimated"),
            "intervals": (uncertainty.Interval(level=0.95, lower=1.2, upper=1.8),),
        }
    )
    covariance = Covariance(names=("amplitude", "center"), matrix=((0.04, 0.002), (0.002, 0.01)))
    result = UncertaintyResult.model_validate(
        example.model_copy(
            update={
                "parameters": (*example.parameters[:2], width),
                "covariance": covariance,
                "diagnostics": _t0_diagnostics().model_copy(update={"sandwich": covariance}),
            }
        )
    )
    row = as_interval_estimate(result, 0.95).parameters[2]
    assert (row.name, row.sigma, row.lower, row.upper) == ("width", None, None, None)


def test_every_t0_parameter_with_a_sigma_gets_its_wald_row() -> None:
    """Edges ``estimate -+ z sigma`` with the normal quantile of the standard library."""
    rows = as_interval_estimate(example_t0(), 0.95).parameters
    expected = [("amplitude", 10.0, 0.2), ("center", 5.0, 0.1), ("width", 1.5, 0.15)]
    assert [row.name for row in rows] == [name for name, _, _ in expected]
    for row, (_, estimate, sigma) in zip(rows, expected, strict=True):
        assert row.lower == pytest.approx(estimate - Z975 * sigma, rel=1e-15, abs=0)
        assert row.upper == pytest.approx(estimate + Z975 * sigma, rel=1e-15, abs=0)


def test_a_t1_result_with_a_covariance_is_refused_by_name() -> None:
    example = example_t1()
    covariance = Covariance(names=("amplitude",), matrix=((0.25,),))
    messages = _refusal(example.model_copy(update={"covariance": covariance}))
    assert "a profile-likelihood result has covariance not_a_covariance_method" in messages


def test_a_t0_result_never_says_not_a_covariance_method() -> None:
    example = example_t0()
    none = NoCovariance(reason="not_a_covariance_method")
    messages = _refusal(example.model_copy(update={"covariance": none}))
    assert "a t0 result never has the covariance reason not_a_covariance_method" in messages


def test_a_t0_result_without_covariance_names_why_in_its_verdict() -> None:
    example = example_t0()
    none = NoCovariance(reason="rank_deficient")
    messages = _refusal(example.model_copy(update={"covariance": none}))
    assert (
        "a t0 result without a covariance names no_covariance or rank_deficient in its verdict"
        in messages
    )


def test_a_covariance_of_an_unknown_parameter_is_refused_by_name() -> None:
    example = example_t0()
    ghost = Covariance(names=("amplitude", "ghost"), matrix=((0.04, 0.0), (0.0, 0.01)))
    messages = _refusal(example.model_copy(update={"covariance": ghost}))
    assert "covariance names that are no parameter of this result: ['ghost']" in messages


def test_a_sigma_of_another_method_is_refused_by_name() -> None:
    example = example_t0()
    amplitude = example.parameters[0].model_copy(
        update={"sigma": Sigma(value=0.2, method="engine_covariance")}
    )
    result = example.model_copy(update={"parameters": (amplitude, *example.parameters[1:])})
    messages = _refusal(result)
    assert (
        "sigma method 'engine_covariance' of 'amplitude' does not fit this result; "
        "expected 't0_covariance_absolute'"
    ) in messages


def test_a_t1_result_passes_no_positive_check() -> None:
    example = example_t1()
    verdict = Verdict.of(example.verdict.reasons, ("chi2_consistent_with_sigma",))
    messages = _refusal(example.model_copy(update={"verdict": verdict}))
    assert (
        "verdict passed checks ['chi2_consistent_with_sigma'] do not fit the diagnostics; "
        "expected []"
    ) in messages


def test_a_chi2_z_at_the_limit_is_still_consistent() -> None:
    """``|chi2_z| > CHI2_Z_LIMIT`` is inconsistent; at the limit the check passes."""
    example = example_t0()
    diagnostics = _t0_diagnostics().model_copy(update={"chi2_z": CHI2_Z_LIMIT})
    result = UncertaintyResult.model_validate(
        example.model_copy(update={"diagnostics": diagnostics})
    )
    assert result.verdict.passed == ("chi2_consistent_with_sigma",)
    assert "chi2_inconsistent_with_sigma" not in result.verdict.reasons


def test_an_inconsistent_chi2_without_its_reason_is_refused() -> None:
    example = example_t0()
    diagnostics = _t0_diagnostics().model_copy(update={"chi2_z": 5.0})
    result = example.model_copy(update={"diagnostics": diagnostics, "verdict": Verdict.of(())})
    messages = _refusal(result)
    assert (
        "chi2_inconsistent_with_sigma is named exactly when an absolute T0 result has "
        f"|chi2_z| > {CHI2_Z_LIMIT}"
    ) in messages


def test_a_named_insignificance_without_a_listed_amplitude_is_refused() -> None:
    example = example_t0()
    verdict = Verdict.of(("component_not_significant",), example.verdict.passed)
    messages = _refusal(example.model_copy(update={"verdict": verdict}))
    assert (
        "component_not_significant is named exactly when the T0 diagnostics list an amplitude "
        "that is not significant; listed []"
    ) in messages


def test_a_scaled_result_without_dof_lists_no_amplitude() -> None:
    example = example_t0()
    parameters = tuple(
        p.model_copy(update={"sigma": Sigma(value=p_sigma, method="t0_covariance_scaled")})
        for p, p_sigma in zip(example.parameters, (0.2, 0.1, 0.15), strict=True)
    )
    diagnostics = _t0_diagnostics().model_copy(
        update={
            "scaling": "scaled",
            "quantile": "student_t",
            "chi2_z": None,
            "s2": None,
            "dof": 0,
            "not_significant": ("amplitude",),
        }
    )
    result = example.model_copy(
        update={
            "parameters": parameters,
            "diagnostics": diagnostics,
            "verdict": Verdict.of(("component_not_significant",)),
        }
    )
    messages = _refusal(result)
    assert "a scaled T0 result without a degree of freedom lists no amplitude" in messages


def _listing(name: str) -> T0Diagnostics:
    """Return the T0 example diagnostics that list one amplitude as not significant.

    Args:
        name (str): The listed parameter.

    Returns:
        T0Diagnostics: The diagnostics.
    """
    return _t0_diagnostics().model_copy(update={"not_significant": (name,)})


def test_a_listed_amplitude_without_a_sigma_is_refused_by_name() -> None:
    example = example_t0()
    width = example.parameters[2].model_copy(update={"sigma": NoSigma(reason="not_estimated")})
    covariance = Covariance(names=("amplitude", "center"), matrix=((0.04, 0.002), (0.002, 0.01)))
    result = example.model_copy(
        update={
            "parameters": (*example.parameters[:2], width),
            "covariance": covariance,
            "diagnostics": _listing("width").model_copy(update={"sandwich": covariance}),
            "verdict": Verdict.of(("component_not_significant",), example.verdict.passed),
        }
    )
    messages = _refusal(result)
    assert "'width' is listed as not significant but has no Sigma" in messages


def test_an_amplitude_exactly_at_the_quantile_is_significant() -> None:
    """``|estimate| >= q sigma`` is significant; ``q`` the 97.5 % normal quantile, sigma 1."""
    example = example_t0()
    amplitude = example.parameters[0].model_copy(
        update={
            "estimate": Z975,
            "sigma": Sigma(value=1.0, method="t0_covariance_absolute"),
            "intervals": (),
        }
    )
    result = example.model_copy(
        update={
            "parameters": (amplitude, *example.parameters[1:]),
            "diagnostics": _listing("amplitude"),
            "verdict": Verdict.of(("component_not_significant",), example.verdict.passed),
        }
    )
    messages = _refusal(result)
    assert (
        f"'amplitude' is listed as not significant, but |estimate| = {Z975:.6g} is at least "
        f"{Z975:.6g} sigma"
    ) in messages


def test_a_parameter_without_sigma_does_not_end_the_rows() -> None:
    """A `NoSigma` row first, two Wald rows after it: every parameter but a fixed one has a row."""
    example = example_t0()
    amplitude, center, width = example.parameters
    unestimated = width.model_copy(update={"sigma": NoSigma(reason="not_estimated")})
    fixed = ParameterUncertainty(name="offset", estimate=0.0, sigma=NoSigma(reason="fixed"))
    covariance = Covariance(names=("amplitude", "center"), matrix=((0.04, 0.002), (0.002, 0.01)))
    result = UncertaintyResult.model_validate(
        example.model_copy(
            update={
                "parameters": (fixed, unestimated, amplitude, center),
                "covariance": covariance,
                "diagnostics": _t0_diagnostics().model_copy(update={"sandwich": covariance}),
            }
        )
    )
    rows = as_interval_estimate(result, 0.95).parameters
    assert [row.name for row in rows] == ["width", "amplitude", "center"]


def test_a_level_exactly_the_tolerance_away_reads_the_stored_interval() -> None:
    """`_stored` uses an interval within 1e-12 of the level, the bound included.

    ``2e-12 - 1e-12 == 1e-12`` holds exactly in doubles; near 0.95 no difference of two doubles
    equals the double 1e-12, so the bound can only be met at levels this small.
    """
    assert 2e-12 - 1e-12 == 1e-12
    stored = uncertainty.Interval(level=1e-12, lower=9.75, upper=10.25)
    parameter = _profiled("p", 10.0).model_copy(update={"intervals": (stored,)})
    trace = ProfileTrace(name="p", values=(9.0, 10.0, 11.0), delta_chi2=(1.0, 0.0, 1.0))
    (row,) = as_interval_estimate(_t1_with((parameter,), (trace,)), 2e-12).parameters
    assert (row.lower, row.upper) == (9.75, 10.25)
