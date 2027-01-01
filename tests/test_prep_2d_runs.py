"""The committed record of the runs with 2000 image fits, checked on every change.

The runs themselves are marked `nightly` or in `test_prep_2d_surface.py`. Here the stored figures
are judged by the bounds on bias and coverage, and a part of the fits is repeated and compared with
the stored one.
"""

import numpy as np
import pytest
from tests.image_runs import (
    RUNS,
    Replicate,
    RunName,
    load_record,
    misses,
    moved,
    other_figures,
    replicates,
)

from spectrafit.fitting._core import CoreEngine
from spectrafit.fitting.engine import ImageOutcome, ImageProblem

_RUN_NAMES: tuple[RunName, ...] = tuple(RUNS)
_WIDER = 1.5
"""The planted fault: error bars that are 50 % too large."""


class _WideErrors:
    """The engine with every error bar 50 % too large."""

    def solve_image(self, problem: ImageProblem) -> ImageOutcome:
        outcome = CoreEngine().solve_image(problem)
        assert outcome.covariance is not None
        wide = tuple(tuple(_WIDER**2 * entry for entry in row) for row in outcome.covariance)
        return outcome.model_copy(update={"covariance": wide})


def test_the_record_holds_every_planned_run() -> None:
    runs = load_record().runs
    assert set(runs) == set(_RUN_NAMES) == set(RUNS)
    for run, plan in RUNS.items():
        assert plan.n >= 2000
        assert tuple(runs[run].sample) == tuple(range(0, plan.n, plan.every))


@pytest.mark.parametrize("run", _RUN_NAMES)
def test_the_stored_run_meets_the_bounds(run: RunName) -> None:
    assert misses(run, load_record().runs[run]) == []


@pytest.mark.parametrize("run", _RUN_NAMES)
def test_a_part_of_the_run_ends_at_the_stored_fits(run: RunName) -> None:
    sample = load_record().runs[run].sample
    assert moved(replicates(run, tuple(sample)), tuple(sample.values())) == []


@pytest.mark.parametrize("run", ["peak", "plane"])
def test_error_bars_that_are_50_percent_too_large_are_noticed(run: RunName) -> None:
    """The fault changes no estimate, so each pull of the run shrinks by the same factor.

    The long run then has a pull SD of about 0.67 for every parameter, below the 0.90 allowed. The
    part repeated on every change notices it in each fit.
    """
    record = load_record().runs[run]
    numbers = tuple(record.sample)[:4]
    stored = [record.sample[k] for k in numbers]
    planted = replicates(run, numbers, _WideErrors())
    assert len(moved(planted, stored)) == len(numbers)
    for pair, then in zip(planted, stored, strict=True):
        assert pair is not None
        scale = np.array(then.sigma)
        np.testing.assert_allclose(pair[0] / scale, np.array(then.offsets) / scale, atol=1e-3)
        np.testing.assert_allclose(pair[1], _WIDER * scale, rtol=1e-3)
    figures = {
        name: found.model_copy(update={"pull_sd": found.pull_sd / _WIDER})
        for name, found in record.figures.items()
    }
    lines = misses(run, record.model_copy(update={"figures": figures}))
    assert [line.split(": pull SD")[0] for line in lines] == list(RUNS[run].names)


def test_an_unusable_fit_a_far_pull_and_another_run_are_missed_bounds() -> None:
    record = load_record().runs["map"]
    assert misses("map", record.model_copy(update={"unusable": 1})) == ["map: 1 unusable fits"]
    assert misses("map", record.model_copy(update={"seed": 1})) == ["map: not the planned run"]
    limit = RUNS["map"].largest_pull
    assert limit is not None
    for far, wanted in ((limit, []), (np.nextafter(limit, 6.0), ["center: a pull of 5.50"])):
        found = record.figures["center"].model_copy(update={"largest_pull": far})
        figures = {**record.figures, "center": found}
        assert misses("map", record.model_copy(update={"figures": figures})) == wanted


def test_a_fit_that_moved_is_named() -> None:
    then = [Replicate(offsets=(1.0, 0.0), sigma=(2.0, 4.0))]
    same, scale = np.array([1.0, 0.0]), np.array([2.0, 4.0])
    assert moved([(same + 0.0009 * scale, 1.0009 * scale)], then) == []
    assert len(moved([(same + np.array([0.0, 0.0044]), scale)], then)) == 1
    assert len(moved([(same, scale * [1.0, 1.0011])], then)) == 1
    assert len(moved([(same * np.nan, scale)], then)) == 1
    assert moved([None], then) == ["fit 0 is unusable"]


def test_a_run_with_other_figures_is_named() -> None:
    record = load_record().runs["map"]
    then = record.figures["sigma"]
    assert other_figures(record, record) == []
    for changes, named in (
        ({"inner": then.inner + 2, "outer": then.outer - 2, "bias": then.bias + 0.0009}, False),
        ({"inner": then.inner - 3}, True),
        ({"outer": then.outer + 3}, True),
        ({"bias": then.bias - 0.0011}, True),
        ({"pull_sd": then.pull_sd + 0.0011}, True),
    ):
        figures = {**record.figures, "sigma": then.model_copy(update=changes)}
        now = record.model_copy(update={"figures": figures})
        assert bool(other_figures(now, record)) is named
    assert other_figures(record.model_copy(update={"unusable": 2}), record) == ["2 unusable fits"]
