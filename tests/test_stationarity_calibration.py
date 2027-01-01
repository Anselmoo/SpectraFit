r"""Measured distributions behind the stationarity tolerance.

Endpoints of G1, G2, G8, E1 and V1, 200 seeds each, are read with the product's check. The label
"non-stationary" does not come from the check: it is the fall of chi2 that a refit from the endpoint
at tolerance 1e-14 still finds. Every fit gets the true sigma, so chi2 is in units of the noise.

What the two criteria allow, worked out before the assertions:

- The first is a false-pass rate of at most 1 % on endpoints of a solver stopped after 1 to 5
  iterations. One iteration of core is up to ``n_free + 1`` evaluations, so many stopped fits are
  already at the optimum: from starts 20 % off (500 seeds, caps 1 to 5), 302 of the 1090 endpoints
  that core itself calls not converged pass the check. No tolerance can flag an optimum, so with
  "stopped" as the label the criterion cannot be met. With a fall of chi2 above 1 as the label, 1 of
  658 endpoints passes.
- The margin runs from the 99th percentile of the stationary class to the 1st percentile of the
  non-stationary one. The latter depends on where the label is cut; the cut 1 is the one the gate
  uses for a wrong minimum and is three decades from :math:`\tau`.
- The second is a tolerance two decades above the finite-difference floor; that floor is near 1e-14.

Not measured here: endpoints with active bounds, and a sweep of the cut-off ``rcond`` in the
least-squares step.
"""

from collections.abc import Mapping
from typing import Final

import numpy as np
import pytest
from pydantic import BaseModel, ConfigDict

from spectrafit.fitting import FitRequest, StationarityCheck, TrfSettings, default_engine
from spectrafit.fitting import difference_steps as unit
from spectrafit.fitting.engine import Vector
from spectrafit.fitting.linearisation import TAU_DEFAULT
from spectrafit.fitting.stationarity import check_stationarity
from spectrafit.fitting.types import EngineOutcome
from spectrafit.model.components import FitModel, ParameterSpec, component_parameters, qualified
from spectrafit.synthetic.gate import CaseName, case_request

CASES: Final[tuple[CaseName, ...]] = ("G1", "G2", "G8", "E1", "V1")
SEEDS_QUICK: Final = 60
SEEDS_FULL: Final = 1000
START_SPREAD: Final = 0.2
LABEL_CUT: Final = 1.0
RATE_LIMIT: Final = 0.01


class Endpoint(BaseModel):
    """One endpoint as the check and the refit see it.

    Attributes:
        success (bool): What core says of the fit.
        predicted (float): The predicted decrease of the check.
        passed (bool): Whether the check passes.
        excess (float): How far a tight refit from the endpoint still lowers chi2.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    success: bool
    predicted: float
    passed: bool
    excess: float


def _moved(model: FitModel, values: dict[str, float]) -> FitModel:
    """Return the model started at the given values, clipped into the bounds."""
    components = []
    for component in model.components:
        update: dict[str, ParameterSpec] = {}
        for name, spec in component_parameters(component):
            low = -np.inf if spec.min is None else spec.min
            high = np.inf if spec.max is None else spec.max
            value = float(np.clip(values[qualified(component, name)], low, high))
            update[name] = spec.model_copy(update={"value": value})
        components.append(component.model_copy(update=update))
    return FitModel(components=tuple(components), ties=model.ties)


def _far_request(seed: int) -> FitRequest:
    """Return a gate request whose start is about 20 % off in every parameter."""
    request = case_request(CASES[seed % len(CASES)], seed, "absolute")
    rng = np.random.default_rng([20261222, seed])
    values = {
        qualified(component, name): spec.value * (1.0 + START_SPREAD * float(rng.standard_normal()))
        for component in request.model.components
        for name, spec in component_parameters(component)
    }
    return request.model_copy(update={"model": _moved(request.model, values)})


def _values(outcome: EngineOutcome) -> dict[str, float]:
    return {p.name: p.value for p in outcome.parameters}


def _check(request: FitRequest, outcome: EngineOutcome) -> StationarityCheck:
    """Run the product's check at an endpoint.

    Args:
        request (FitRequest): The fit request.
        outcome (EngineOutcome): The endpoint.

    Returns:
        StationarityCheck: The check.
    """
    engine = default_engine()

    def evaluate(values: Mapping[str, float]) -> Vector:
        return engine.evaluate(request.model, request.data, values)

    return check_stationarity(evaluate, request.model, request.data, _values(outcome))


def _polished(request: FitRequest, start: EngineOutcome | None = None) -> EngineOutcome:
    """Refit at tolerance 1e-14.

    Args:
        request (FitRequest): The fit request.
        start (EngineOutcome | None): The endpoint to start from; None keeps the own start.

    Returns:
        EngineOutcome: The refit.
    """
    model = request.model if start is None else _moved(request.model, _values(start))
    settings = TrfSettings(convergence_tolerance=1e-14)
    return default_engine().solve(FitRequest(model=model, data=request.data, settings=settings))


def _stopped(seed: int, settings: TrfSettings) -> Endpoint:
    """Fit from a far start and label the endpoint by a tight refit.

    Args:
        seed (int): The seed of data and start.
        settings (TrfSettings): What stops the fit.

    Returns:
        Endpoint: The endpoint with its label.
    """
    request = _far_request(seed).model_copy(update={"settings": settings})
    outcome = default_engine().solve(request)
    check = _check(request, outcome)
    return Endpoint(
        success=outcome.success,
        predicted=check.predicted_decrease,
        passed=check.passed,
        excess=outcome.rss - _polished(request, outcome).rss,
    )


def _assert_classes_separate(seeds: int) -> None:
    """Assert the rates and the margin on the synthetic classes.

    Args:
        seeds (int): How many seeds; each gives one stationary endpoint and one stopped after
            1 or 2 iterations, the caps at which most far starts are still on their way.
    """
    stationary = []
    for seed in range(seeds):
        request = case_request(CASES[seed % len(CASES)], seed, "absolute")
        stationary.append(_check(request, _polished(request)))
    ends = [_stopped(s, TrfSettings(iteration_limit=1 + s // len(CASES) % 2)) for s in range(seeds)]
    moving = [e for e in ends if e.excess > LABEL_CUT]
    assert len(moving) >= seeds // 2
    assert sum(not c.passed for c in stationary) <= RATE_LIMIT * seeds
    assert sum(e.passed for e in moving) <= RATE_LIMIT * len(moving)
    top = float(np.quantile([c.predicted_decrease for c in stationary], 0.99))
    bottom = float(np.quantile([e.predicted for e in moving], 0.01))
    assert top * 10.0 <= TAU_DEFAULT <= bottom
    assert bottom >= 10.0 * top


def test_the_tolerance_separates_a_sample_of_both_classes() -> None:
    _assert_classes_separate(SEEDS_QUICK)


@pytest.mark.nightly
def test_the_tolerance_separates_a_thousand_endpoints_of_each_class() -> None:
    _assert_classes_separate(SEEDS_FULL)


def _assert_two_decades_above_the_floor(monkeypatch: pytest.MonkeyPatch, seeds: int) -> None:
    """Assert that tau lies two decades above the difference floor, the step scaled by 0.5, 1 and 2.

    Args:
        monkeypatch (pytest.MonkeyPatch): Scales the two difference steps of the check.
        seeds (int): How many optima, one per seed from 0.
    """
    central, one_sided = unit.H_CENTRAL, unit.H_ONE_SIDED
    requests = [case_request(CASES[s % len(CASES)], s, "absolute") for s in range(seeds)]
    optima = [(request, _polished(request)) for request in requests]
    steps = []
    for factor in (0.5, 1.0, 2.0):
        monkeypatch.setattr(unit, "H_CENTRAL", central * factor)
        monkeypatch.setattr(unit, "H_ONE_SIDED", one_sided * factor)
        checks = [_check(request, optimum) for request, optimum in optima]
        steps.append(checks[0].rules[0].step)
        found = [check.predicted_decrease for check in checks]
        assert float(np.quantile(found, 0.99)) * 100.0 <= TAU_DEFAULT, factor
    assert steps == pytest.approx([0.5 * steps[1], steps[1], 2.0 * steps[1]], rel=1e-9)


def test_the_tolerance_lies_two_decades_above_the_difference_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _assert_two_decades_above_the_floor(monkeypatch, SEEDS_QUICK)


@pytest.mark.nightly
def test_the_tolerance_lies_two_decades_above_the_floor_of_a_thousand_optima(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _assert_two_decades_above_the_floor(monkeypatch, SEEDS_FULL)


def test_a_stopped_fit_can_already_be_at_the_optimum() -> None:
    """Why "core stopped" is no label: some stopped fits have nothing left to gain."""
    ends = [_stopped(s, TrfSettings(iteration_limit=2)) for s in range(SEEDS_QUICK)]
    at_rest = [e for e in ends if not e.success and e.excess <= TAU_DEFAULT]
    assert at_rest
    assert all(e.passed for e in at_rest)


FLAGGED_SUCCESS: Final[tuple[int, ...]] = (161, 196)
"""The seeds below 1000 at which core reports success at tolerance 1e-2 and the check fails."""


@pytest.mark.parametrize("seed", FLAGGED_SUCCESS)
def test_core_reports_success_at_a_loose_tolerance_where_the_check_fails(seed: int) -> None:
    """At a loose tolerance the pinned core stops, says success, and is flagged."""
    end = _stopped(seed, TrfSettings(convergence_tolerance=1e-2))
    assert end.success
    assert end.predicted > TAU_DEFAULT
    assert not end.passed
