"""The component-significance check of T0 and its contract.

A component with a declared amplitude is not significant when the Wald interval of the amplitude
at `SIGNIFICANCE_LEVEL` (95 %) contains 0. The result then lists the amplitude in
``T0Diagnostics.not_significant`` and the verdict names ``component_not_significant``.
"""

import json

import pytest
from pydantic import ValidationError
from tests.uncertainty_strategies import example_t0, example_t1

from spectrafit.fitting.t0 import component_significance
from spectrafit.model.components import FitModel, GaussianPeak, ParameterSpec, qualified
from spectrafit.project.uncertainty import (
    SIGNIFICANCE_LEVEL,
    T0Diagnostics,
    UncertaintyResult,
    Verdict,
    coverage_quantile,
)

MODEL = FitModel(
    components=(
        GaussianPeak(
            id="g",
            amplitude=ParameterSpec(value=10.0),
            center=ParameterSpec(value=5.0),
            sigma=ParameterSpec(value=1.5),
        ),
    )
)
"""One Gaussian whose qualified names are those of `_qualified_t0`."""

PEAK = MODEL.components[0]
AMPLITUDE = qualified(PEAK, "amplitude")
RENAMED = (
    ("amplitude", AMPLITUDE),
    ("center", qualified(PEAK, "center")),
    ("width", qualified(PEAK, "sigma")),
)
"""The names of the T0 example and the qualified names of `MODEL` they become."""

T4_975 = 2.7764451051977987
"""scipy.stats.t.ppf(0.975, 4)."""


def _qualified_t0(amplitude: float, *, scaled_dof: int | None = None) -> UncertaintyResult:
    """Return the T0 example with qualified names, the amplitude at ``amplitude`` (sigma 0.2).

    Args:
        amplitude (float): The amplitude estimate.
        scaled_dof (int | None): Make it a scaled result with this dof; None keeps absolute.

    Returns:
        UncertaintyResult: A valid result without the significance check applied.
    """
    text = json.dumps(example_t0().model_dump(mode="json"))
    for old, new in RENAMED:
        text = text.replace(f'"{old}"', f'"{new}"')
    data = json.loads(text)
    for parameter in data["parameters"]:
        if parameter["name"] == AMPLITUDE:
            parameter["estimate"] = amplitude
            parameter["intervals"] = []
    if scaled_dof is not None:
        data["diagnostics"].update(
            {"scaling": "scaled", "quantile": "student_t", "chi2_z": None, "dof": scaled_dof}
        )
        for parameter in data["parameters"]:
            parameter["sigma"]["method"] = "t0_covariance_scaled"
        data["verdict"] = Verdict.of(()).model_dump(mode="json")
    return UncertaintyResult.model_validate(data)


def test_the_level_is_the_gate_s_wider_interval() -> None:
    assert SIGNIFICANCE_LEVEL == 0.95


@pytest.mark.parametrize(("z", "flagged"), [(1.5, True), (1.9, True), (2.0, False), (50.0, False)])
def test_an_amplitude_within_the_95_percent_quantile_of_zero_is_flagged(
    z: float, *, flagged: bool
) -> None:
    result = component_significance(_qualified_t0(0.2 * z), MODEL)

    diagnostics = result.diagnostics
    assert isinstance(diagnostics, T0Diagnostics)
    assert diagnostics.not_significant == ((AMPLITUDE,) if flagged else ())
    assert ("component_not_significant" in result.verdict.reasons) is flagged
    assert result.verdict.status == ("warning" if flagged else "unflagged")
    assert result.verdict.passed == ("chi2_consistent_with_sigma",)


def test_a_negative_amplitude_is_tested_by_its_size() -> None:
    result = component_significance(_qualified_t0(-0.2 * 1.5), MODEL)
    assert "component_not_significant" in result.verdict.reasons


def test_a_scaled_result_uses_the_student_t_quantile() -> None:
    z = 2.3
    assert 1.96 < z < T4_975
    result = component_significance(_qualified_t0(0.2 * z, scaled_dof=4), MODEL)

    assert "component_not_significant" in result.verdict.reasons
    assert result.verdict.status == "warning"
    assert coverage_quantile(SIGNIFICANCE_LEVEL, "student_t", 4) == pytest.approx(T4_975)


def test_an_amplitude_without_a_sigma_is_not_tested() -> None:
    base = _qualified_t0(0.2 * 1.5)
    fixed = MODEL.model_copy(
        update={
            "components": (
                MODEL.components[0].model_copy(
                    update={"amplitude": ParameterSpec(value=0.3, vary=False)}
                ),
            )
        }
    )
    data = base.model_dump(mode="json")
    data["parameters"] = [p for p in data["parameters"] if p["name"] != AMPLITUDE] + [
        {"name": AMPLITUDE, "estimate": 0.3, "sigma": {"kind": "no_sigma", "reason": "fixed"}}
    ]
    data["covariance"] = {"kind": "no_covariance", "reason": "rank_deficient"}
    data["verdict"] = Verdict.of(("rank_deficient",), base.verdict.passed).model_dump(mode="json")
    without = UncertaintyResult.model_validate(data)

    assert component_significance(without, fixed) == without


def test_a_profile_result_is_returned_unchanged() -> None:
    assert component_significance(example_t1(), MODEL) == example_t1()


def test_the_contract_refuses_a_list_without_the_reason_and_the_reason_without_a_list() -> None:
    flagged = component_significance(_qualified_t0(0.2 * 1.5), MODEL)
    data = flagged.model_dump(mode="json")
    with pytest.raises(ValidationError, match="component_not_significant"):
        UncertaintyResult.model_validate(
            {**data, "verdict": Verdict.of((), ("chi2_consistent_with_sigma",)).model_dump()}
        )
    plain = _qualified_t0(0.2 * 1.5).model_dump(mode="json")
    with pytest.raises(ValidationError, match="component_not_significant"):
        UncertaintyResult.model_validate(
            {
                **plain,
                "verdict": Verdict.of(
                    ("component_not_significant",), ("chi2_consistent_with_sigma",)
                ).model_dump(),
            }
        )


def test_the_contract_refuses_a_listed_amplitude_that_is_significant() -> None:
    flagged = component_significance(_qualified_t0(0.2 * 1.5), MODEL).model_dump(mode="json")
    for parameter in flagged["parameters"]:
        if parameter["name"] == AMPLITUDE:
            parameter["estimate"] = 0.2 * 2.5
    with pytest.raises(ValidationError, match="at least"):
        UncertaintyResult.model_validate(flagged)


def test_the_contract_refuses_a_listed_name_without_a_sigma() -> None:
    flagged = component_significance(_qualified_t0(0.2 * 1.5), MODEL).model_dump(mode="json")
    flagged["diagnostics"]["not_significant"] = ["nothing"]
    with pytest.raises(ValidationError, match="no Sigma"):
        UncertaintyResult.model_validate(flagged)
