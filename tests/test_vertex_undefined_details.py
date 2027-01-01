"""Further checks of ``vertex_undefined``, beside `tests/test_vertex_undefined.py`.

They pin the stored form (the reason alone, older results unchanged), the sentence for more than
one background and without the measured numbers, and the paths that do not go through
`fit_spectrum`.
"""

from collections.abc import Mapping

import numpy as np
from tests.uncertainty_strategies import example_t1

from spectrafit.fitting import FitData, FitRequest, FitResult, default_engine, fit_spectrum
from spectrafit.fitting.engine import Vector
from spectrafit.fitting.t0 import t0_uncertainty
from spectrafit.fitting.vertex import undefined_vertices
from spectrafit.model.components import FitModel, ParameterSpec, QuadraticBackground
from spectrafit.project.uncertainty import (
    T0Diagnostics,
    UndefinedVertex,
    Verdict,
    reason_message,
)
from spectrafit.synthetic.gate_cases import case_request


def _flat() -> FitResult:
    """Fit D3 replicate 0, whose only reason is ``vertex_undefined``.

    Returns:
        FitResult: The fit.
    """
    result = fit_spectrum(case_request("D3", 0, "absolute"))
    assert result.uncertainty.verdict.reasons == ("vertex_undefined",)
    return result


def test_only_the_reason_is_stored() -> None:
    """No other stored field changes; the measured numbers are derived when shown."""
    result = _flat()
    plain = result.uncertainty.model_copy(
        update={"verdict": Verdict.of((), result.uncertainty.verdict.passed)}
    )
    stored, before = result.uncertainty.model_dump(), plain.model_dump()
    assert {key for key in stored if stored[key] != before[key]} == {"verdict"}


def test_a_result_stored_before_the_reason_reads_unchanged() -> None:
    """A flat-bowl fit written without the reason loads, keeps its verdict and shows no warning."""
    result = _flat()
    old = result.model_copy(
        update={
            "uncertainty": result.uncertainty.model_copy(
                update={"verdict": Verdict.of((), result.uncertainty.verdict.passed)}
            ),
            # the identifiability lint and core's doubt about the vertex position came later still
            "outcome": result.outcome.model_copy(update={"warnings": ()}),
            "warnings": (),
        }
    )
    read = FitResult.model_validate_json(old.model_dump_json())
    assert read.uncertainty == old.uncertainty
    assert read.uncertainty.verdict.status == "unflagged"
    assert not read.shown_warnings


def test_a_stored_result_with_the_reason_shows_the_same_sentence() -> None:
    result = _flat()
    read = FitResult.model_validate_json(result.model_dump_json())
    assert read.shown_warnings == result.shown_warnings


def test_every_flat_background_is_named_in_model_order() -> None:
    """Two flat bowls with fixed, different centres determine both curvatures.

    Asked about the same model with free centres, the check names both, in model order.
    """
    x = np.linspace(0.0, 10.0, 41)
    y = 1.0 + np.random.default_rng(3).normal(0.0, 1.0, x.size)

    def bowls(*, free: bool) -> FitModel:
        return FitModel(
            components=tuple(
                QuadraticBackground(
                    id=name,
                    amplitude=ParameterSpec(value=0.0),
                    center=ParameterSpec(value=centre, vary=free),
                    offset=ParameterSpec(value=1.0, vary=name == "late"),
                )
                for name, centre in (("late", 2.0), ("early", 8.0))
            )
        )

    data = FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=(1.0,) * x.size,
        axis_unit="1",
        value_unit="1",
    )
    result = fit_spectrum(FitRequest(model=bowls(free=False), data=data))
    assert undefined_vertices(result.uncertainty, bowls(free=False)) == ()
    found = undefined_vertices(result.uncertainty, bowls(free=True))
    assert [vertex.component for vertex in found] == ["late", "early"]
    message = reason_message("vertex_undefined", (), found)
    assert message.index("component late") < message.index("component early")


def test_the_sentence_without_the_numbers_is_generic() -> None:
    vertex = UndefinedVertex(component="bowl", curvature=-1.234e-5, sigma=8e-5, limit=3.2905)
    generic = reason_message("vertex_undefined")
    assert generic.startswith("T0 verdict warning: for a quadratic background, the 99.9 %")
    assert "linear background" in generic
    assert "component bowl" not in generic
    assert "curvature -1.23e-05 +- 8e-05" in reason_message("vertex_undefined", (), (vertex,))
    assert "bowl" not in reason_message("ill_conditioned", (), (vertex,))


def test_t0_from_model_evaluations_alone_carries_the_reason() -> None:
    """`t0_uncertainty` needs no solver: the same endpoint gives the same verdict."""
    result = _flat()
    model, data = result.request.model, result.request.data
    engine = default_engine()

    def evaluate(values: Mapping[str, float]) -> Vector:
        return engine.evaluate(model, data, values)

    endpoint = {p.name: p.value for p in result.outcome.parameters}
    again = t0_uncertainty(evaluate, model, data, endpoint)
    assert isinstance(again.diagnostics, T0Diagnostics)
    assert again.verdict.reasons == ("vertex_undefined",)


def test_a_profile_result_names_no_vertex() -> None:
    assert undefined_vertices(example_t1(), _flat().request.model) == ()
