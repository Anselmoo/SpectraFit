"""The replay cases: what a fresh process fits, rebuilt from a name and a seed.

Every case is generated inside the process that fits it, from its name alone, so no float
crosses a process boundary. The families:

- ``set_b``: the bounded synthetic set B, with ``trf`` and
  ``lm``; seed 45 is the stall of spectrafit-core 0.1.2 kept in ``tests/test_known_defects.py``;
- ``width``: one Gaussian whose optimum has its width at the lower bound;
- ``mixed``: two Gaussians, a Lorentzian and a background (linear for an even seed, constant
  for an odd one) on 801 points, with and without sigma;
- ``large``: the ``mixed`` model with a linear background on 400 000 points, large enough
  that spectrafit-core runs its point loops on the Rayon pool (see `parallel_paths`).
"""

from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, TypeAdapter
from tests.oracle.synthetic import bounded_set_b, width_at_bound

from spectrafit.fitting import FitData, FitRequest, FitSettings
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LinearBackground,
    LorentzianPeak,
    ParameterSpec,
    free_parameter_names,
)

type Family = Literal["set_b", "width", "mixed", "large"]
type Solver = Literal["trf", "lm"]

#: Rayon dispatch thresholds of spectrafit-core 0.1.2
#: (crates/spectrafit-graph/src/executor.rs, `should_parallel`): a point loop runs on the pool
#: only when ``n >= 512 * threads`` and ``n * work >= 1_500_000``.
POINTS_PER_THREAD_CUTOFF = 512
MIN_TOTAL_WORK_CUTOFF = 1_500_000

MIXED_POINTS = 801
LARGE_POINTS = 400_000
MIXED_BASE_SEED = 20261114
#: True values of the mixed spectrum; ``bg.*`` or ``c.c`` depending on the background.
MIXED_TRUE: dict[str, float] = {
    "g1.amplitude": 80.0,
    "g1.center": 30.0,
    "g1.sigma": 3.0,
    "g2.amplitude": 50.0,
    "g2.center": 55.0,
    "g2.sigma": 5.0,
    "l.amplitude": 40.0,
    "l.center": 75.0,
    "l.sigma": 2.0,
}


class ReplayCase(BaseModel):
    """One replay case, identified by its name.

    Attributes:
        name (str): Unique name, the worker's only input.
        family (Family): Which generator builds it.
        seed (int): Seed index within the family.
        solver (Solver): spectrafit-core solver.
        with_sigma (bool): Whether the data carry sigma (``mixed`` and ``large`` only).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    family: Family
    seed: int
    solver: Solver
    with_sigma: bool = True


def _case(family: Family, seed: int, solver: Solver, *, with_sigma: bool = True) -> ReplayCase:
    suffix = "" if with_sigma else "_nosigma"
    name = f"{family}_{solver}_{seed}{suffix}"
    return ReplayCase(name=name, family=family, seed=seed, solver=solver, with_sigma=with_sigma)


def all_cases() -> tuple[ReplayCase, ...]:
    """Return the full replay set, 105 cases.

    Returns:
        tuple[ReplayCase, ...]: 41 ``set_b`` with trf (seeds 0-39 and the stall 45),
            20 ``set_b`` with lm, 10 ``width``, 28 ``mixed`` (7 seeds x 2 solvers x with and
            without sigma) and 6 ``large``.
    """
    cases = [_case("set_b", seed, "trf") for seed in (*range(40), 45)]
    cases += [_case("set_b", seed, "lm") for seed in range(20)]
    cases += [_case("width", seed, "trf") for seed in range(10)]
    cases += [
        _case("mixed", seed, solver, with_sigma=with_sigma)
        for seed in range(7)
        for solver in ("trf", "lm")
        for with_sigma in (True, False)
    ]
    cases += [
        _case("large", 0, "trf"),
        _case("large", 0, "lm"),
        _case("large", 1, "trf", with_sigma=False),
        _case("large", 1, "lm", with_sigma=False),
        _case("large", 2, "trf"),
        _case("large", 3, "lm"),
    ]
    return tuple(cases)


#: The subset that runs in the main test gate: the stall, the width bound, a mixed case
#: without sigma, a constant background, and one large case on the Rayon pool.
GATE_CASES: tuple[str, ...] = (
    "set_b_trf_45",
    "width_trf_0",
    "mixed_lm_0_nosigma",
    "mixed_trf_1",
    "large_trf_0",
)


def case_by_name(name: str) -> ReplayCase:
    """Return the case with this name.

    Args:
        name (str): A name from `all_cases`.

    Returns:
        ReplayCase: The case.

    Raises:
        KeyError: When no case has this name.
    """
    for case in all_cases():
        if case.name == name:
            return case
    raise KeyError(name)


def _mixed_model(start: dict[str, float], *, constant: bool) -> FitModel:
    peaks = (
        GaussianPeak(
            id="g1",
            amplitude=ParameterSpec(value=start["g1.amplitude"], min=0.0),
            center=ParameterSpec(value=start["g1.center"]),
            sigma=ParameterSpec(value=start["g1.sigma"], min=0.1),
        ),
        GaussianPeak(
            id="g2",
            amplitude=ParameterSpec(value=start["g2.amplitude"], min=0.0),
            center=ParameterSpec(value=start["g2.center"]),
            sigma=ParameterSpec(value=start["g2.sigma"], min=0.1),
        ),
        LorentzianPeak(
            id="l",
            amplitude=ParameterSpec(value=start["l.amplitude"], min=0.0),
            center=ParameterSpec(value=start["l.center"]),
            sigma=ParameterSpec(value=start["l.sigma"], min=0.1),
        ),
    )
    if constant:
        return FitModel(
            components=(*peaks, ConstantBackground(id="c", c=ParameterSpec(value=start["c.c"])))
        )
    background = LinearBackground(
        id="bg",
        slope=ParameterSpec(value=start["bg.slope"]),
        intercept=ParameterSpec(value=start["bg.intercept"]),
    )
    return FitModel(components=(*peaks, background))


def _mixed(case: ReplayCase, n_points: int) -> tuple[FitModel, FitData]:
    constant = case.family == "mixed" and case.seed % 2 == 1
    truth = dict(MIXED_TRUE)
    truth |= {"c.c": 5.0} if constant else {"bg.slope": 0.05, "bg.intercept": 5.0}
    x = np.linspace(0.0, 100.0, n_points)
    clean = np.zeros_like(x)
    for peak in ("g1", "g2"):
        z = (x - truth[f"{peak}.center"]) / truth[f"{peak}.sigma"]
        clean += truth[f"{peak}.amplitude"] * np.exp(-0.5 * z * z)
    z = (x - truth["l.center"]) / truth["l.sigma"]
    clean += truth["l.amplitude"] / (1.0 + z * z)
    clean += truth["c.c"] if constant else truth["bg.slope"] * x + truth["bg.intercept"]
    rng = np.random.default_rng([MIXED_BASE_SEED, n_points, case.seed])
    sigma = 0.5 + 0.01 * clean
    y = clean + sigma * rng.standard_normal(x.size)
    start: dict[str, float] = {}
    for key, true in truth.items():
        if key.endswith(".center"):
            start[key] = true + float(rng.uniform(-1.0, 1.0))
        else:
            start[key] = true * float(np.exp(0.2 * rng.standard_normal()))
    data = FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=tuple(sigma.tolist()) if case.with_sigma else None,
        axis_unit="1",
        value_unit="1",
    )
    return _mixed_model(start, constant=constant), data


def build_request(case: ReplayCase) -> FitRequest:
    """Build the fit request of a case from its name and seed alone.

    Args:
        case (ReplayCase): The case.

    Returns:
        FitRequest: Model, data and solver.
    """
    if case.family == "set_b":
        synthetic = bounded_set_b(case.seed)
        model, data = synthetic.model, synthetic.data
    elif case.family == "width":
        synthetic = width_at_bound(case.seed)
        model, data = synthetic.model, synthetic.data
    else:
        n_points = LARGE_POINTS if case.family == "large" else MIXED_POINTS
        model, data = _mixed(case, n_points)
    settings = TypeAdapter(FitSettings).validate_python({"kind": case.solver})
    return FitRequest(model=model, data=data, settings=settings)


def parallel_paths(request: FitRequest, n_threads: int) -> tuple[bool, bool]:
    """Return which spectrafit-core point loops run on the Rayon pool for this request.

    Mirrors `should_parallel` of spectrafit-core 0.1.2 with the work per point of its
    callers: the number of model nodes for the residual and model evaluation, nodes times
    free parameters for the Jacobian (1-D data).

    Args:
        request (FitRequest): The request.
        n_threads (int): Size of the Rayon pool.

    Returns:
        tuple[bool, bool]: (residual and evaluation parallel, Jacobian parallel).
    """
    n_points = len(request.data.x)
    n_nodes = len(request.model.components)
    n_free = len(free_parameter_names(request.model))

    def parallel(work_per_point: int) -> bool:
        return (
            n_threads > 1
            and n_points >= POINTS_PER_THREAD_CUTOFF * n_threads
            and n_points * max(work_per_point, 1) >= MIN_TOTAL_WORK_CUTOFF
        )

    return parallel(n_nodes), parallel(n_nodes * n_free)
