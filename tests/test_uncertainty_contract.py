"""The frozen `UncertaintyResult` contract and its stored verdict.

Covered here: a result has one type for every method; the
verdict survives a store round trip. Also: an `IntervalEstimate` at any level is derived from a
result without a second computation, and a worker can ship either type as JSON.
"""

import json
import math
from decimal import Decimal
from pathlib import Path
from statistics import NormalDist

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import JsonValue, TypeAdapter, ValidationError
from tests.uncertainty_strategies import (
    VERDICT_REASONS,
    example_t0,
    example_t1,
    interval_estimates,
    uncertainty_results,
)

from spectrafit.errors import SpectraFitError
from spectrafit.project import REGISTRY, ModelledResult, ObjectStore, OperationRef, ParameterValue
from spectrafit.project.hashing import content_hash, content_hash_of_body
from spectrafit.project.uncertainty import (
    CHI2_1_95,
    CHI2_Z_LIMIT,
    COVERAGE_CHECKS,
    GATE_LEVELS,
    SEVERITY,
    Covariance,
    CovarianceScaling,
    Interval,
    IntervalEstimate,
    NoCovariance,
    NoSigma,
    ParameterInterval,
    ParameterUncertainty,
    PositiveCheck,
    ProfileDiagnostics,
    ProfileTrace,
    Sigma,
    T0Diagnostics,
    UncertaintyError,
    UncertaintyResult,
    Verdict,
    VerdictReason,
    _from_trace,
    _stored,
    as_interval_estimate,
    coverage_quantile,
    interval_threshold,
    quantile_family,
)
from spectrafit.schema import dump_envelope, parse_json, read_stored

GOLDEN = Path(__file__).parent / "golden" / "uncertainty" / "modelled_result.json"
H0 = "sha256:" + "00" * 32
OPERATION = OperationRef(name="fit", digest=H0)
# Pinned after the first write of GOLDEN; a changed id means a changed stored form.
MIGRATED_UNCERTAINTY_ID = "sha256:95f0ce3ee4cf72a1d8cf9f1bd7d3caa0cabee4ee6ff7b87fb7a7e7bcdb9d8e7e"
GOLDEN_UNCERTAINTY_ID = "sha256:64344cf8f45991628a2928e4f22c3134adad00a4c1145a8367f08dc000177b81"
EXISTING_GOLDEN_ID = "sha256:f58486f3d163b667a6c8ba6704da125804eeef6ce17fb5a4d27c7f2ccb2b9909"
Z95 = 1.959963984540054
CHECKED: tuple[PositiveCheck, ...] = ("chi2_consistent_with_sigma",)


def golden_result() -> ModelledResult:
    """Build the document of the uncertainty golden: one T0 and one T1 result.

    Returns:
        ModelledResult: Three parameters, the T0 covariance and both uncertainty results.
    """
    t0 = example_t0()
    assert isinstance(t0.covariance, Covariance)
    return ModelledResult(
        parents=(H0,),
        parameters=(
            ParameterValue(
                name="amplitude",
                value=10.0,
                sigma=0.2,
                unit="a.u.",
                sigma_method="engine_covariance",
            ),
            ParameterValue(name="center", value=5.0, sigma=0.1, unit="eV"),
            ParameterValue(name="width", value=1.5, unit="eV"),
        ),
        operation=OPERATION,
        covariance=t0.covariance,
        uncertainty=(t0, example_t1()),
    )


def _body(model: ModelledResult) -> dict[str, JsonValue]:
    envelope = parse_json(dump_envelope(model))
    assert isinstance(envelope, dict)
    body = envelope["body"]
    assert isinstance(body, dict)
    return body


def test_uncertainty_result_round_trips_through_the_store_with_its_verdict(tmp_path: Path) -> None:
    """The verdict survives a store round trip, for both methods."""
    document = golden_result()
    store = ObjectStore(root=tmp_path)

    content_id = store.put(document)
    stored = store.get(ModelledResult, content_id, REGISTRY)

    assert stored.document == document
    t0, t1 = stored.document.uncertainty
    assert t0.verdict == example_t0().verdict
    assert t1.verdict == example_t1().verdict
    assert t1.verdict.status == "warning"
    assert stored.document.uncertainty == (example_t0(), example_t1())
    assert stored.extensions == {}


def test_golden_modelled_result_with_uncertainty_is_byte_stable() -> None:
    """The stored form of both results is frozen byte for byte.

    The fixture was stored at MODEL 1 and keeps its id; it has no solver settings, so MODEL 2
    changes its version and id and not one byte of its body.
    """
    raw = GOLDEN.read_bytes()
    assert not raw.endswith(b"\n")
    envelope = parse_json(raw)
    assert isinstance(envelope, dict)
    body = envelope["body"]
    assert isinstance(body, dict)
    content_id = content_hash_of_body("modelled_result", 1, body)

    stored = read_stored(ModelledResult, raw, REGISTRY, content_id)

    assert stored.extensions == {}
    assert stored.document == golden_result()
    assert stored.content_id == content_id == GOLDEN_UNCERTAINTY_ID
    assert content_hash(stored.document) == MIGRATED_UNCERTAINTY_ID
    version = f'"schema_version":"{stored.stored_version}"'.encode()
    assert raw.count(version) == 1
    assert dump_envelope(stored.document) == raw.replace(version, b'"schema_version":"2-0-2"')


def test_existing_modelled_result_golden_id_is_unchanged() -> None:
    """An empty ``uncertainty`` is a default and is not stored: no old id moves."""
    path = Path(__file__).parent / "golden" / "project" / "modelled_result.json"
    envelope = parse_json(path.read_bytes())
    assert isinstance(envelope, dict)
    body = envelope["body"]
    assert isinstance(body, dict)
    assert "uncertainty" not in body
    assert content_hash_of_body("modelled_result", 1, body) == EXISTING_GOLDEN_ID


def test_the_stored_body_carries_no_defaulted_tag() -> None:
    """The store drops defaults, so every union reads back without its ``kind`` tag."""
    body = _body(golden_result())
    assert '"kind"' not in str(body).replace("'", '"')


def test_tag_free_bodies_load() -> None:
    """Dicts without ``kind`` validate to the right branch of every union."""
    for result in (example_t0(), example_t1()):
        bare = result.model_dump(mode="json", exclude_defaults=True)
        assert "kind" not in str(bare)
        assert UncertaintyResult.model_validate(bare) == result
    sigma = TypeAdapter(ParameterUncertainty).validate_python(
        {"name": "a", "estimate": 1.0, "sigma": {"value": 0.5, "method": "profile_likelihood"}}
    )
    assert isinstance(sigma.sigma, Sigma)
    no_sigma = TypeAdapter(ParameterUncertainty).validate_python(
        {"name": "a", "estimate": 1.0, "sigma": {"reason": "fixed"}}
    )
    assert isinstance(no_sigma.sigma, NoSigma)
    t0 = example_t0().model_dump(mode="json", exclude_defaults=True)
    assert isinstance(UncertaintyResult.model_validate(t0).diagnostics, T0Diagnostics)
    assert isinstance(UncertaintyResult.model_validate(t0).covariance, Covariance)
    t1 = example_t1().model_dump(mode="json", exclude_defaults=True)
    loaded = UncertaintyResult.model_validate(t1)
    assert isinstance(loaded.diagnostics, ProfileDiagnostics)
    assert isinstance(loaded.covariance, NoCovariance)
    # an explicit tag is honoured, a wrong one is refused
    tagged = {"kind": "no_sigma", "reason": "at_bound"}
    assert isinstance(TypeAdapter(NoSigma).validate_python(tagged), NoSigma)
    with pytest.raises(ValidationError):
        TypeAdapter(ParameterUncertainty).validate_python(
            {"name": "a", "estimate": 1.0, "sigma": {"kind": "other", "reason": "fixed"}}
        )
    with pytest.raises(ValidationError):
        TypeAdapter(ParameterUncertainty).validate_python(
            {"name": "a", "estimate": 1.0, "sigma": {"estimate": 3}}
        )


def test_a_modelled_result_checks_its_uncertainty_against_its_parameters() -> None:
    base = golden_result()
    stranger = example_t0().model_copy(
        update={
            "parameters": (
                ParameterUncertainty(
                    name="other", estimate=1.0, sigma=NoSigma(reason="not_estimated")
                ),
            ),
            "covariance": NoCovariance(reason="no_free_parameters"),
            "verdict": Verdict.of(("no_covariance",), CHECKED),
        }
    )
    with pytest.raises(ValidationError, match="other"):
        ModelledResult.model_validate({**base.model_dump(), "uncertainty": (stranger,)})
    with pytest.raises(ValidationError, match="one result per method"):
        ModelledResult.model_validate(
            {**base.model_dump(), "uncertainty": (example_t0(), example_t0())}
        )


_PASSED_OPTIONS: tuple[tuple[PositiveCheck, ...], ...] = ((), CHECKED)


@given(st.lists(st.sampled_from(VERDICT_REASONS), max_size=8), st.sampled_from(_PASSED_OPTIONS))
def test_verdict_of_sorts_dedups_and_takes_the_worst_severity(
    reasons: list[VerdictReason], passed: tuple[PositiveCheck, ...]
) -> None:
    earned = bool(COVERAGE_CHECKS.intersection(passed))
    verdict = Verdict.of(reasons, passed)

    assert list(verdict.reasons) == sorted(set(reasons))
    assert verdict.passed == passed
    order = {"defensible": 0, "unflagged": 1, "warning": 2, "not_defensible": 3}
    worst = max((order[SEVERITY[r]] for r in reasons), default=0 if earned else 1)
    assert order[verdict.status] == worst
    assert (verdict.status == "defensible") == (not reasons and earned)
    assert (verdict.status == "unflagged") == (not reasons and not earned)


def test_no_reason_and_no_passed_check_is_unflagged_not_defensible() -> None:
    assert Verdict.of(()).status == "unflagged"
    assert Verdict.of((), ("chi2_consistent_with_sigma",)).status == "unflagged"
    assert Verdict.of(("ill_conditioned",), ("chi2_consistent_with_sigma",)).status == "warning"
    with pytest.raises(ValidationError, match="does not follow"):
        Verdict.model_validate({"status": "defensible", "reasons": ()})


def test_no_check_earns_defensible_yet() -> None:
    """Only a coverage-measuring check earns ``defensible``, T0 alone never.

    No tier has one yet, so no verdict can be ``defensible``; the status stays in the vocabulary
    for a T2b bootstrap or a component test.
    """
    assert not COVERAGE_CHECKS
    with pytest.raises(ValidationError, match="does not follow"):
        Verdict.model_validate(
            {"status": "defensible", "reasons": (), "passed": ("chi2_consistent_with_sigma",)}
        )


def test_stationarity_not_checked_is_a_warning() -> None:
    assert SEVERITY["stationarity_not_checked"] == "warning"


def test_component_not_significant_is_a_warning() -> None:
    assert SEVERITY["component_not_significant"] == "warning"
    assert Verdict.of(("component_not_significant",)).status == "warning"


def test_a_scaled_t0_result_claims_no_passed_check() -> None:
    scaled = _scaled_t0(6)
    assert scaled.verdict.status == "unflagged"
    with pytest.raises(ValidationError, match="passed checks"):
        UncertaintyResult.model_validate(
            {**scaled.model_dump(), "verdict": Verdict.of((), CHECKED)}
        )


def test_the_chi2_check_follows_the_statistic_of_an_absolute_result() -> None:
    far = example_t0().diagnostics.model_copy(update={"chi2_z": CHI2_Z_LIMIT * 1.01})
    with pytest.raises(ValidationError, match="passed checks"):
        _t0(diagnostics=far)
    with pytest.raises(ValidationError, match="chi2_inconsistent_with_sigma"):
        _t0(diagnostics=far, verdict=Verdict.of(()))
    flagged = _t0(diagnostics=far, verdict=Verdict.of(("chi2_inconsistent_with_sigma",)))
    assert flagged.verdict.status == "warning"
    with pytest.raises(ValidationError, match="chi2_inconsistent_with_sigma"):
        _t0(verdict=Verdict.of(("chi2_inconsistent_with_sigma",), ("chi2_consistent_with_sigma",)))


def test_a_profile_result_claims_no_passed_check() -> None:
    t1 = example_t1()
    with pytest.raises(ValidationError, match="passed checks"):
        UncertaintyResult.model_validate(
            {
                **t1.model_dump(),
                "verdict": Verdict.of(t1.verdict.reasons, ("chi2_consistent_with_sigma",)),
            }
        )


def test_severity_marks_exactly_rank_deficient_and_no_covariance_as_not_defensible() -> None:
    assert {r for r, s in SEVERITY.items() if s == "not_defensible"} == {
        "rank_deficient",
        "no_covariance",
    }
    assert set(SEVERITY) == set(VERDICT_REASONS)
    assert set(SEVERITY.values()) == {"warning", "not_defensible"}
    assert "unflagged" not in SEVERITY.values()


@pytest.mark.parametrize(
    ("status", "reasons"),
    [
        ("defensible", ("ill_conditioned",)),
        ("warning", ()),
        ("defensible", ()),
        ("unflagged", ("ill_conditioned",)),
        ("warning", ("rank_deficient",)),
        ("not_defensible", ("ill_conditioned",)),
        ("warning", ("rank_deficient", "ill_conditioned")),
        ("warning", ("ill_conditioned", "ill_conditioned")),
        ("defensible", ("no_covariance", "rank_deficient")),
    ],
)
def test_verdict_refuses_inconsistent_input(status: str, reasons: tuple[str, ...]) -> None:
    with pytest.raises(ValidationError):
        Verdict.model_validate({"status": status, "reasons": reasons})


def _t0(**update: object) -> UncertaintyResult:
    return UncertaintyResult.model_validate({**example_t0().model_dump(), **update})


def _t1(**update: object) -> UncertaintyResult:
    return UncertaintyResult.model_validate({**example_t1().model_dump(), **update})


def test_diagnostics_kind_must_match_method() -> None:
    with pytest.raises(ValidationError, match="diagnostics"):
        _t0(diagnostics=example_t1().diagnostics)
    with pytest.raises(ValidationError, match="diagnostics"):
        _t1(diagnostics=example_t0().diagnostics)


def test_t1_covariance_must_be_not_a_covariance_method() -> None:
    cov = Covariance(names=("amplitude",), matrix=((0.25,),))
    with pytest.raises(ValidationError, match="not_a_covariance_method"):
        _t1(covariance=cov)
    with pytest.raises(ValidationError, match="not_a_covariance_method"):
        _t1(covariance=NoCovariance(reason="rank_deficient"))
    with pytest.raises(ValidationError, match="not_a_covariance_method"):
        _t0(
            covariance=NoCovariance(reason="not_a_covariance_method"),
            verdict=Verdict.of(("no_covariance",), CHECKED),
        )


def test_a_t0_without_covariance_must_say_so_in_the_verdict() -> None:
    with pytest.raises(ValidationError, match="no_covariance"):
        _t0(covariance=NoCovariance(reason="rank_deficient"), parameters=_no_sigma_parameters())
    ok = _t0(
        covariance=NoCovariance(reason="rank_deficient"),
        parameters=_no_sigma_parameters(),
        verdict=Verdict.of(("rank_deficient",), CHECKED),
    )
    assert ok.verdict.status == "not_defensible"


def test_a_zero_residual_t0_needs_no_covariance_in_the_verdict() -> None:
    zero = NoCovariance(reason="zero_residual")
    parameters = (
        ParameterUncertainty(name="amplitude", estimate=10.0, sigma=NoSigma(reason="zero_sigma")),
    )
    with pytest.raises(ValidationError, match="no_covariance"):
        _t0(covariance=zero, parameters=parameters)
    ok = _t0(
        covariance=zero, parameters=parameters, verdict=Verdict.of(("no_covariance",), CHECKED)
    )
    assert ok.covariance == zero
    assert ok.verdict.status == "not_defensible"
    with pytest.raises(ValidationError, match="not_a_covariance_method"):
        _t1(covariance=zero)


def test_t0_chi2_may_be_none_but_not_negative_or_infinite() -> None:
    base = example_t0().diagnostics
    assert isinstance(base, T0Diagnostics)
    assert base.model_copy(update={"chi2": None}).chi2 is None
    for bad in (-1.0, math.inf, math.nan):
        with pytest.raises(ValidationError):
            T0Diagnostics.model_validate({**base.model_dump(), "chi2": bad})
    missing = base.model_dump()
    del missing["chi2"]
    with pytest.raises(ValidationError, match="chi2"):
        T0Diagnostics.model_validate(missing)


def _no_sigma_parameters() -> tuple[ParameterUncertainty, ...]:
    return (
        ParameterUncertainty(
            name="amplitude", estimate=10.0, sigma=NoSigma(reason="rank_deficient")
        ),
    )


def test_covariance_names_must_be_parameters_with_a_sigma() -> None:
    with pytest.raises(ValidationError, match="covariance"):
        _t0(covariance=Covariance(names=("amplitude", "stranger"), matrix=((1.0, 0.0), (0.0, 1.0))))
    only_amplitude = (
        ParameterUncertainty(
            name="amplitude", estimate=10.0, sigma=Sigma(value=0.2, method="t0_covariance_absolute")
        ),
        ParameterUncertainty(name="center", estimate=5.0, sigma=NoSigma(reason="at_bound")),
    )
    with pytest.raises(ValidationError, match="center"):
        _t0(
            parameters=only_amplitude,
            covariance=Covariance(names=("amplitude", "center"), matrix=((1.0, 0.0), (0.0, 1.0))),
        )


@pytest.mark.parametrize(
    ("scaling", "good", "bad"),
    [
        ("absolute", "t0_covariance_absolute", "t0_covariance_scaled"),
        ("scaled", "t0_covariance_scaled", "t0_covariance_absolute"),
    ],
)
def test_sigma_method_must_match_the_method_and_scaling(
    scaling: CovarianceScaling, good: str, bad: str
) -> None:
    diagnostics = example_t0().diagnostics.model_copy(
        update={"scaling": scaling, "quantile": quantile_family(scaling)}
    )

    def with_method(method: str) -> UncertaintyResult:
        parameters = tuple(
            p.model_copy(update={"sigma": Sigma.model_validate({"value": 0.1, "method": method})})
            for p in example_t0().parameters
        )
        checks: tuple[PositiveCheck, ...] = CHECKED if scaling == "absolute" else ()
        return _t0(parameters=parameters, diagnostics=diagnostics, verdict=Verdict.of((), checks))

    assert with_method(good).diagnostics == diagnostics
    for wrong in (bad, "profile_likelihood", "engine_covariance"):
        with pytest.raises(ValidationError, match="method"):
            with_method(wrong)
    with pytest.raises(ValidationError, match="method"):
        _t1(
            parameters=(
                ParameterUncertainty(
                    name="amplitude",
                    estimate=10.0,
                    sigma=Sigma(value=0.5, method="t0_covariance_absolute"),
                ),
            )
        )


def test_interval_must_contain_the_estimate_with_ascending_levels() -> None:
    sigma = Sigma(value=0.5, method="profile_likelihood")
    with pytest.raises(ValidationError, match="estimate"):
        ParameterUncertainty(
            name="a",
            estimate=3.0,
            sigma=sigma,
            intervals=(Interval(level=0.5, lower=3.1, upper=4.0),),
        )
    with pytest.raises(ValidationError, match="estimate"):
        ParameterUncertainty(
            name="a",
            estimate=3.0,
            sigma=sigma,
            intervals=(Interval(level=0.5, lower=1.0, upper=2.9),),
        )
    wide = Interval(level=0.9, lower=1.0, upper=5.0)
    narrow = Interval(level=0.5, lower=2.0, upper=4.0)
    with pytest.raises(ValidationError, match="ascending"):
        ParameterUncertainty(name="a", estimate=3.0, sigma=sigma, intervals=(wide, narrow))
    with pytest.raises(ValidationError, match="ascending"):
        ParameterUncertainty(name="a", estimate=3.0, sigma=sigma, intervals=(narrow, narrow))
    assert ParameterUncertainty(
        name="a", estimate=3.0, sigma=sigma, intervals=(narrow, wide)
    ).intervals == (narrow, wide)
    with pytest.raises(ValidationError):
        Interval(level=0.5, lower=2.0, upper=1.0)
    for level in (0.0, 1.0, -0.1, 1.5, float("nan")):
        with pytest.raises(ValidationError):
            Interval(level=level, lower=0.0, upper=1.0)


def test_profile_trace_and_diagnostics_rules() -> None:
    with pytest.raises(ValidationError):
        ProfileTrace(name="a", values=(1.0, 1.0), delta_chi2=(0.0, 1.0))
    with pytest.raises(ValidationError):
        ProfileTrace(name="a", values=(1.0, 2.0), delta_chi2=(0.0,))
    with pytest.raises(ValidationError):
        ProfileTrace(name="a", values=(1.0, 2.0), delta_chi2=(0.0, -1.0))
    with pytest.raises(ValidationError):
        ProfileTrace(name="a", values=(), delta_chi2=())
    normal = {"scaling": "absolute", "quantile": "normal", "dof": 10, "traces": ()}
    with pytest.raises(ValidationError, match="max_threshold"):
        ProfileDiagnostics.model_validate(
            {**normal, "max_threshold": 3.0, "n_refits": 1, "n_failed_refits": 0}
        )
    with pytest.raises(ValidationError, match="failed refits"):
        ProfileDiagnostics.model_validate(
            {**normal, "max_threshold": 4.0, "n_refits": 1, "n_failed_refits": 2}
        )


def test_as_interval_estimate_t0_is_wald_with_normal_quantile() -> None:
    estimate = as_interval_estimate(example_t0(), 0.95)

    assert NormalDist().inv_cdf(0.975) == pytest.approx(Z95, abs=1e-15)
    assert estimate.method == "t0_covariance"
    assert estimate.level == 0.95
    assert estimate.covariance == example_t0().covariance
    by_name = {p.name: p for p in estimate.parameters}
    assert by_name["amplitude"].lower == pytest.approx(10.0 - Z95 * 0.2, rel=1e-14)
    assert by_name["amplitude"].upper == pytest.approx(10.0 + Z95 * 0.2, rel=1e-14)
    assert by_name["center"].sigma == 0.1
    assert by_name["width"].lower == pytest.approx(1.5 - Z95 * 0.15, rel=1e-14)
    assert not by_name["width"].lower_at_bound


def test_as_interval_estimate_t0_without_covariance_gives_none() -> None:
    result = _t0(
        covariance=NoCovariance(reason="rank_deficient"),
        parameters=_no_sigma_parameters(),
        verdict=Verdict.of(("rank_deficient",), CHECKED),
    )
    assert as_interval_estimate(result, 0.9).covariance is None


def test_as_interval_estimate_t1_uses_stored_intervals_at_gate_levels() -> None:
    for level, (lower, upper) in zip(GATE_LEVELS, ((4.5, 5.5), (4.0264, 5.9736)), strict=True):
        center = {p.name: p for p in as_interval_estimate(example_t1(), level).parameters}["center"]
        assert (center.lower, center.upper) == (lower, upper)
        assert center.sigma == 0.5
    at_95 = {p.name: p for p in as_interval_estimate(example_t1(), 0.95).parameters}["center"]
    assert at_95.upper_at_bound
    assert not at_95.lower_at_bound
    # a level within 1e-12 of a stored one still takes the stored interval
    near = as_interval_estimate(example_t1(), 0.95 + 5e-13)
    assert {p.name: p for p in near.parameters}["center"].upper == 5.9736
    assert as_interval_estimate(example_t1(), 0.95).covariance is None


def test_as_interval_estimate_t1_interpolates_trace_and_raises_beyond_max_threshold() -> None:
    by_name = {p.name: p for p in as_interval_estimate(example_t1(), 0.95).parameters}
    assert by_name["amplitude"].lower == pytest.approx(10.0 - 0.5 * Z95, rel=1e-12)
    assert by_name["amplitude"].upper == pytest.approx(10.0 + 0.5 * Z95, rel=1e-12)
    # the trace of the amplitude does not reach the 99 % threshold: no edge, not a guess
    wide = {p.name: p for p in as_interval_estimate(example_t1(), 0.99).parameters}["amplitude"]
    assert (wide.lower, wide.upper) == (None, None)
    # past the largest threshold of the profile
    with pytest.raises(UncertaintyError, match="threshold") as caught:
        as_interval_estimate(example_t1(), 0.9999)
    assert isinstance(caught.value, SpectraFitError)
    assert isinstance(caught.value, ValueError)
    assert caught.value.next_step


def test_as_interval_estimate_t1_without_a_trace_or_interval_raises() -> None:
    result = _t1(diagnostics=example_t1().diagnostics.model_copy(update={"traces": ()}))
    with pytest.raises(UncertaintyError, match="amplitude"):
        as_interval_estimate(result, 0.95)


def test_no_sigma_parameters_map_to_none_and_fixed_are_omitted() -> None:
    parameters = (
        *example_t0().parameters[:1],
        ParameterUncertainty(name="center", estimate=5.0, sigma=NoSigma(reason="fixed")),
        ParameterUncertainty(name="width", estimate=1.5, sigma=NoSigma(reason="at_bound")),
    )
    result = _t0(
        parameters=parameters,
        covariance=Covariance(names=("amplitude",), matrix=((0.04,),)),
    )

    estimate = as_interval_estimate(result, 0.68)

    assert [p.name for p in estimate.parameters] == ["amplitude", "width"]
    width = estimate.parameters[1]
    assert (width.sigma, width.lower, width.upper) == (None, None, None)
    assert width.estimate == 1.5
    assert estimate.parameters[0].sigma == 0.2


def test_a_t1_parameter_truncated_at_a_bound_keeps_its_stored_interval() -> None:
    truncated = ParameterUncertainty(
        name="width",
        estimate=1.5,
        sigma=NoSigma(reason="at_bound"),
        intervals=(
            Interval(level=GATE_LEVELS[0], lower=0.0, upper=2.1, lower_at_bound=True),
            Interval(level=GATE_LEVELS[1], lower=0.0, upper=2.9, lower_at_bound=True),
        ),
    )
    result = _t1(parameters=(*example_t1().parameters[:2], truncated))

    for level, upper in zip(GATE_LEVELS, (2.1, 2.9), strict=True):
        width = {p.name: p for p in as_interval_estimate(result, level).parameters}["width"]
        assert (width.sigma, width.lower, width.upper) == (None, 0.0, upper)
        assert width.lower_at_bound
        assert not width.upper_at_bound

    # Not stored at this level and no trace: the row stays, without edges.
    width = {p.name: p for p in as_interval_estimate(result, 0.9).parameters}["width"]
    assert (width.sigma, width.lower, width.upper) == (None, None, None)


def test_chi2_1_95_is_the_correctly_rounded_quantile_not_a_platform_result() -> None:
    """A literal: the stored schema carries it as a bound, so it must not vary by platform."""
    exact = Decimal("1.959963984540054235524594430520551527955550") ** 2
    assert Decimal(CHI2_1_95) == Decimal(float(exact))
    assert NormalDist().inv_cdf(0.975) ** 2 == pytest.approx(CHI2_1_95, rel=1e-14)
    bound = TypeAdapter(UncertaintyResult).json_schema()["$defs"]["ProfileDiagnostics"][
        "properties"
    ]["max_threshold"]["minimum"]
    assert bound == CHI2_1_95


@pytest.mark.parametrize("level", [0.0, 1.0, -0.5, 1.5, float("nan"), float("inf")])
def test_level_outside_unit_interval_raises(level: float) -> None:
    for result in (example_t0(), example_t1()):
        with pytest.raises(UncertaintyError, match="level"):
            as_interval_estimate(result, level)


def test_parameter_interval_rules() -> None:
    with pytest.raises(ValidationError):
        ParameterInterval(name="a", estimate=1.0, sigma=None, lower=0.0, upper=None)
    with pytest.raises(ValidationError):
        ParameterInterval(name="a", estimate=1.0, sigma=None, lower=1.5, upper=2.0)
    with pytest.raises(ValidationError):
        ParameterInterval(name="a", estimate=1.0, sigma=0.0, lower=0.0, upper=2.0)


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(uncertainty_results())
def test_uncertainty_result_round_trips_through_json_unchanged(result: UncertaintyResult) -> None:
    """A batch worker ships results as JSON; nothing may change on the way."""
    assert UncertaintyResult.model_validate_json(result.model_dump_json()) == result


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(interval_estimates())
def test_interval_estimate_round_trips_through_json_unchanged(estimate: IntervalEstimate) -> None:
    assert IntervalEstimate.model_validate_json(estimate.model_dump_json()) == estimate


def test_interval_estimate_with_and_without_covariance_round_trips() -> None:
    with_cov = as_interval_estimate(example_t0(), 0.95)
    without = as_interval_estimate(example_t1(), 0.95)
    assert with_cov.covariance is not None
    assert without.covariance is None
    for estimate in (with_cov, without):
        assert IntervalEstimate.model_validate_json(estimate.model_dump_json()) == estimate


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(uncertainty_results())
def test_the_stored_form_of_any_result_reads_back_without_its_tags(
    result: UncertaintyResult,
) -> None:
    """The store leaves defaults out, so every union is read without its ``kind``."""
    stored = result.model_dump(mode="json", exclude_defaults=True)
    assert UncertaintyResult.model_validate(stored) == result


def test_a_tag_that_is_not_text_or_a_value_that_is_not_a_model_is_refused() -> None:
    adapter = TypeAdapter(ParameterUncertainty)
    for sigma in (5, None, ["fixed"], {"kind": 5, "reason": "fixed"}):
        with pytest.raises(ValidationError):
            adapter.validate_python({"name": "a", "estimate": 1.0, "sigma": sigma})


def test_duplicate_names_are_refused() -> None:
    trace = example_t1().diagnostics
    assert isinstance(trace, ProfileDiagnostics)
    with pytest.raises(ValidationError, match="duplicate trace names"):
        ProfileDiagnostics(
            scaling="absolute",
            quantile="normal",
            dof=40,
            max_threshold=9.0,
            traces=(trace.traces[0], trace.traces[0]),
            n_refits=1,
            n_failed_refits=0,
        )
    twice = (example_t0().parameters[0], example_t0().parameters[0])
    with pytest.raises(ValidationError, match="duplicate parameter names"):
        _t0(parameters=twice, covariance=NoCovariance(reason="no_dof"))


def test_a_trace_whose_minimum_is_above_the_threshold_gives_no_edges() -> None:
    high = ProfileTrace(name="amplitude", values=(9.0, 10.0, 11.0), delta_chi2=(7.0, 5.0, 8.0))
    diagnostics = example_t1().diagnostics.model_copy(update={"traces": (high,)})
    result = _t1(diagnostics=diagnostics)
    amplitude = as_interval_estimate(result, 0.95).parameters[0]
    assert (amplitude.lower, amplitude.upper) == (None, None)


def test_a_profile_that_does_not_bracket_its_estimate_raises() -> None:
    shifted = ProfileTrace(name="amplitude", values=(1.0, 2.0, 3.0), delta_chi2=(4.0, 0.0, 4.0))
    diagnostics = example_t1().diagnostics.model_copy(update={"traces": (shifted,)})
    with pytest.raises(UncertaintyError, match="bracket"):
        as_interval_estimate(_t1(diagnostics=diagnostics), 0.95)


def test_an_interval_that_overflows_raises_instead_of_failing_validation() -> None:
    huge = (
        example_t0()
        .parameters[0]
        .model_copy(
            update={"sigma": Sigma(value=1e308, method="t0_covariance_absolute"), "intervals": ()}
        )
    )
    result = _t0(
        parameters=(huge,),
        covariance=NoCovariance(reason="no_dof"),
        verdict=Verdict.of(("no_covariance",), CHECKED),
    )
    with pytest.raises(UncertaintyError, match="finite"):
        as_interval_estimate(result, 0.95)


SCHEMA = Path(__file__).parents[1] / "schemas" / "modelled_result.schema.json"


def test_every_lower_bound_in_the_stored_schema_is_a_json_schema_keyword() -> None:
    """A lower bound is the JSON Schema keyword ``minimum``, never the unknown ``ge``.

    Pydantic writes ``ge`` when the bound follows the zero-normalising validator.
    """
    text = SCHEMA.read_text(encoding="utf-8")
    assert '"ge"' not in text
    defs = json.loads(text)["$defs"]
    t0 = defs["T0Diagnostics"]["properties"]
    assert {"minimum": 0, "type": "number"} in t0["chi2"]["anyOf"]
    assert {"minimum": 0, "type": "number"} in t0["s2"]["anyOf"]
    assert {"minimum": 1, "type": "number"} in t0["condition_number"]["anyOf"]
    assert defs["ProfileTrace"]["properties"]["delta_chi2"]["items"]["minimum"] == 0


def test_the_bounds_still_refuse_values_below_them() -> None:
    base = example_t0().diagnostics
    for field, bad in (("s2", -1e-9), ("condition_number", 0.5), ("chi2", -1e-9)):
        with pytest.raises(ValidationError, match=field):
            T0Diagnostics.model_validate({**base.model_dump(), field: bad})


T6_975 = 2.4469118511449692
"""``scipy.stats.t.ppf(0.975, 6)``: the 95 % two-sided Student t quantile at 6 dof."""
T4_975 = 2.7764451051977987
"""``scipy.stats.t.ppf(0.975, 4)``."""
T4_95 = 2.1318467863266495
"""``scipy.stats.t.ppf(0.95, 4)``: the 90 % two-sided quantile at 4 dof."""

T_DOFS = (1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 14, 20, 30, 50, 100, 300, 1000, 10_000, 99_999, 100_000)
T_LEVELS = (0.5, GATE_LEVELS[0], 0.9, GATE_LEVELS[1], 0.99, 0.999, 0.9999)


def test_the_student_t_quantile_matches_scipy() -> None:
    """Oracle: ``scipy.stats.t.ppf`` (not a runtime dependency, so the quantile is our own)."""
    stats = pytest.importorskip("scipy.stats")
    worst = 0.0
    for dof in (*T_DOFS, 1_000_000, 10**8):
        for level in T_LEVELS:
            ours = coverage_quantile(level, "student_t", dof)
            reference = float(stats.t.ppf((1.0 + level) / 2.0, dof))
            worst = max(worst, abs(ours - reference) / reference)
    assert worst <= 1e-12


def test_the_student_t_quantile_has_the_closed_forms_of_one_and_two_dof() -> None:
    for level in T_LEVELS:
        assert coverage_quantile(level, "student_t", 1) == pytest.approx(
            math.tan(math.pi * level / 2.0), rel=1e-12
        )
        assert coverage_quantile(level, "student_t", 2) == pytest.approx(
            level * math.sqrt(2.0 / (1.0 - level * level)), rel=1e-12
        )


def test_the_normal_family_keeps_the_stored_constants() -> None:
    assert interval_threshold(GATE_LEVELS[0], "normal", 5) == 1.0
    assert interval_threshold(GATE_LEVELS[1], "normal", 5) == CHI2_1_95
    assert coverage_quantile(0.95, "normal", 5) == NormalDist().inv_cdf(0.975)
    assert interval_threshold(0.99, "normal", 5) == NormalDist().inv_cdf(0.995) ** 2
    assert interval_threshold(0.95, "student_t", 6) == coverage_quantile(0.95, "student_t", 6) ** 2


@pytest.mark.parametrize("dof", [0, -3])
def test_a_student_t_quantile_without_a_degree_of_freedom_raises(dof: int) -> None:
    with pytest.raises(UncertaintyError, match="degree") as caught:
        coverage_quantile(0.95, "student_t", dof)
    assert caught.value.next_step


def _scaled_t0(dof: int) -> UncertaintyResult:
    parameters = tuple(
        p.model_copy(
            update={
                "sigma": Sigma(value=p.sigma.value, method="t0_covariance_scaled"),
                "intervals": (),
            }
        )
        for p in example_t0().parameters
        if isinstance(p.sigma, Sigma)
    )
    diagnostics = example_t0().diagnostics.model_copy(
        update={"scaling": "scaled", "quantile": "student_t", "s2": 1.2, "chi2_z": None, "dof": dof}
    )
    return _t0(parameters=parameters, diagnostics=diagnostics, verdict=Verdict.of(()))


def test_a_scaled_t0_wald_interval_uses_the_student_t_quantile() -> None:
    """With sigma estimated from the residuals the 95 % interval is ``t(dof)``, not normal."""
    by_name = {p.name: p for p in as_interval_estimate(_scaled_t0(6), 0.95).parameters}
    assert by_name["amplitude"].sigma == 0.2
    assert by_name["amplitude"].upper == pytest.approx(10.0 + T6_975 * 0.2, rel=1e-12)
    assert by_name["width"].lower == pytest.approx(1.5 - T6_975 * 0.15, rel=1e-12)
    absolute = {p.name: p for p in as_interval_estimate(example_t0(), 0.95).parameters}
    assert absolute["amplitude"].upper == pytest.approx(10.0 + Z95 * 0.2, rel=1e-14)


def test_the_quantile_family_follows_the_scaling() -> None:
    base = example_t0().diagnostics.model_dump()
    with pytest.raises(ValidationError, match="quantile"):
        T0Diagnostics.model_validate({**base, "quantile": "student_t"})
    with pytest.raises(ValidationError, match="quantile"):
        T0Diagnostics.model_validate({**base, "scaling": "scaled", "quantile": "normal"})
    profile = example_t1().diagnostics.model_dump()
    with pytest.raises(ValidationError, match="quantile"):
        ProfileDiagnostics.model_validate({**profile, "quantile": "student_t"})
    with pytest.raises(ValidationError, match="quantile"):
        ProfileDiagnostics.model_validate({**profile, "scaling": "scaled"})


def test_a_scaled_profile_runs_to_the_student_t_threshold() -> None:
    scaled = {
        **example_t1().diagnostics.model_dump(),
        "scaling": "scaled",
        "quantile": "student_t",
        "dof": 4,
    }
    with pytest.raises(ValidationError, match="threshold"):
        ProfileDiagnostics.model_validate({**scaled, "max_threshold": T4_975**2 * 0.999})
    assert ProfileDiagnostics.model_validate({**scaled, "max_threshold": T4_975**2}).dof == 4
    # without a degree of freedom a scaled profile has no rise to trace
    with pytest.raises(ValidationError, match="dof"):
        ProfileDiagnostics.model_validate({**scaled, "dof": 0})
    assert ProfileDiagnostics.model_validate({**scaled, "dof": 0, "traces": ()}).traces == ()


def test_a_scaled_t1_interval_off_the_gate_levels_is_read_at_the_t_threshold() -> None:
    trace = ProfileTrace(
        name="amplitude",
        values=tuple(10.0 + 0.5 * k for k in range(-8, 9)),
        delta_chi2=tuple(float(k * k) for k in range(-8, 9)),
    )
    profile = example_t1().diagnostics
    assert isinstance(profile, ProfileDiagnostics)
    diagnostics = profile.model_copy(
        update={
            "scaling": "scaled",
            "quantile": "student_t",
            "dof": 4,
            "max_threshold": 64.0,
            "traces": (trace, profile.traces[1]),
        }
    )
    row = {p.name: p for p in as_interval_estimate(_t1(diagnostics=diagnostics), 0.9).parameters}
    assert row["amplitude"].lower == pytest.approx(10.0 - 0.5 * T4_95, rel=1e-12)
    assert row["amplitude"].upper == pytest.approx(10.0 + 0.5 * T4_95, rel=1e-12)


def test_a_trace_is_interpolated_in_the_square_root_of_its_rise() -> None:
    """The profile finds its edges linearly in sqrt(rise); a quadratic trace is then exact."""
    by_name = {p.name: p for p in as_interval_estimate(example_t1(), 0.95).parameters}
    assert by_name["amplitude"].lower == pytest.approx(10.0 - 0.5 * Z95, rel=1e-12)
    assert by_name["amplitude"].upper == pytest.approx(10.0 + 0.5 * Z95, rel=1e-12)


def _held_t0(conditional_on: tuple[str, ...]) -> UncertaintyResult:
    amplitude, center, _ = example_t0().parameters
    width = ParameterUncertainty(name="width", estimate=0.0, sigma=NoSigma(reason="at_bound"))
    parameters = (
        amplitude.model_copy(update={"conditional_on": conditional_on}),
        center.model_copy(update={"conditional_on": conditional_on}),
        width,
    )
    covariance = Covariance(names=("amplitude", "center"), matrix=((0.04, 0.002), (0.002, 0.01)))
    diagnostics = example_t0().diagnostics.model_copy(
        update={"at_bound": ("width",), "sandwich": covariance}
    )
    return _t0(
        parameters=parameters,
        covariance=covariance,
        diagnostics=diagnostics,
        verdict=Verdict.of(("parameter_at_bound",), CHECKED),
    )


def test_a_sigma_with_a_held_neighbour_is_marked_conditional_on_it() -> None:
    result = _held_t0(("width",))
    rows = {p.name: p for p in as_interval_estimate(result, 0.95).parameters}
    assert rows["amplitude"].conditional_on == ("width",)
    assert rows["center"].conditional_on == ("width",)
    assert rows["width"].conditional_on == ()
    with pytest.raises(ValidationError, match="conditional"):
        _held_t0(())
    with pytest.raises(ValidationError, match="conditional"):
        _t0(
            parameters=tuple(
                p.model_copy(update={"conditional_on": ("center",)}) if p.name == "width" else p
                for p in example_t0().parameters
            )
        )


def test_every_row_of_a_profiled_parameter_keeps_its_conditional_mark() -> None:
    # a T1 result cannot hold a mark today, so only the helpers can show that none drops it
    diagnostics = example_t1().diagnostics
    assert isinstance(diagnostics, ProfileDiagnostics)
    amplitude, center, _ = (
        p.model_copy(update={"conditional_on": ("width",)}) for p in example_t1().parameters
    )
    closed = _from_trace(amplitude, 0.5, diagnostics, 1.0)
    not_reached = _from_trace(amplitude, 0.5, diagnostics, 5.0)
    stored = _stored(center, 0.5, GATE_LEVELS[0])
    assert stored is not None
    assert (closed.lower, closed.upper) == (9.5, 10.5)
    assert (not_reached.lower, not_reached.upper) == (None, None)
    assert (stored.lower, stored.upper) == (4.5, 5.5)
    assert [row.conditional_on for row in (closed, not_reached, stored)] == [("width",)] * 3


def test_the_conditional_mark_is_sorted_unique_not_self_and_only_on_a_sigma() -> None:
    sigma = Sigma(value=0.2, method="t0_covariance_absolute")
    for marks in (("b", "a"), ("a", "a"), ("x",)):
        with pytest.raises(ValidationError, match="conditional"):
            ParameterUncertainty(name="x", estimate=1.0, sigma=sigma, conditional_on=marks)
    with pytest.raises(ValidationError, match="conditional"):
        ParameterUncertainty(
            name="x", estimate=1.0, sigma=NoSigma(reason="at_bound"), conditional_on=("a",)
        )
    with pytest.raises(ValidationError, match="conditional"):
        _t1(
            parameters=tuple(
                p.model_copy(update={"conditional_on": ("width",)}) if p.name == "center" else p
                for p in example_t1().parameters
            )
        )


def test_a_coarse_trace_reads_a_high_level_at_the_true_edge() -> None:
    """A fallback step leaves a trace at 0, 1, 1.96 and 10 sigma; 99 % must still be 2.576 sigma.

    Linear interpolation in the rise lands at about 2.2 sigma there, inside the true edge.
    """
    sigma, offsets = 0.5, (-10.0, -1.96, -1.0, 0.0, 1.0, 1.96, 10.0)
    trace = ProfileTrace(
        name="amplitude",
        values=tuple(50.0 + sigma * k for k in offsets),
        delta_chi2=tuple(k * k for k in offsets),
    )
    profile = example_t1().diagnostics
    assert isinstance(profile, ProfileDiagnostics)
    amplitude = ParameterUncertainty(
        name="amplitude", estimate=50.0, sigma=Sigma(value=sigma, method="profile_likelihood")
    )
    result = _t1(
        parameters=(amplitude,),
        diagnostics=profile.model_copy(update={"traces": (trace,), "max_threshold": 100.0}),
        verdict=Verdict.of(()),
    )
    (row,) = as_interval_estimate(result, 0.99).parameters
    assert row.upper is not None
    assert row.upper - 50.0 == pytest.approx(sigma * NormalDist().inv_cdf(0.995), rel=1e-12)


def test_a_profile_result_may_carry_the_chi2_reason_of_its_fit() -> None:
    """T1 inherits ``chi2_inconsistent_with_sigma`` from the T0 of its fit (profile_likelihood)."""
    t1 = example_t1()
    reasons = (*t1.verdict.reasons, "chi2_inconsistent_with_sigma")
    carried = UncertaintyResult.model_validate({**t1.model_dump(), "verdict": Verdict.of(reasons)})
    assert "chi2_inconsistent_with_sigma" in carried.verdict.reasons
