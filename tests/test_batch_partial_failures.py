"""A 20-item batch with two failing items goes on and reports both.

Items 3 and 11, counted from 1, fail with an error of the engine: the core refuses their graph.
`halt_on_error` is left unset, so the default is what is tested.
"""

from typing import Final

import pytest
import spectrafit_core
from spectrafit_core import FitGraph, FitOptions, MeasurementData
from tests.batch_fixtures import items, template

from spectrafit.errors import SpectraFitError
from spectrafit.fitting import FitRequest, fit_spectrum
from spectrafit.fitting.batch import StatusCounts, run_batch

ITEMS: Final = 20
FAILING: Final = (3, 11)
"""The failing items, counted from 1: the indices 2 and 10 of the rows."""
REFUSAL: Final = "planted: the core refused the graph"


def _refuse_spectra(
    monkeypatch: pytest.MonkeyPatch, spectra: tuple[tuple[float, ...], ...]
) -> list[tuple[float, ...]]:
    """Make the core's fit refuse the spectra whose ordinates are given.

    The spectrum, not the call number, says which item a call belongs to: the engine may call
    the core more than once for one item.

    Args:
        monkeypatch (pytest.MonkeyPatch): Replaces `spectrafit_core.fit`.
        spectra (tuple[tuple[float, ...], ...]): The ordinates that are refused.

    Returns:
        list[tuple[float, ...]]: The ordinates of every call, filled while the fits run.
    """
    real_fit = spectrafit_core.fit
    calls: list[tuple[float, ...]] = []

    def refuse(graph: FitGraph, data: MeasurementData, options: FitOptions) -> object:
        calls.append(tuple(data.y))
        if calls[-1] in spectra:
            raise spectrafit_core.SpecificationError(REFUSAL)
        return real_fit(graph, data, options)

    monkeypatch.setattr(spectrafit_core, "fit", refuse)
    return calls


def test_the_planted_refusal_is_a_typed_error(monkeypatch: pytest.MonkeyPatch) -> None:
    (item,) = items(1)
    _refuse_spectra(monkeypatch, (item.data.y,))
    with pytest.raises(SpectraFitError, match=REFUSAL):
        fit_spectrum(FitRequest(model=template(), data=item.data))


def test_two_engine_errors_in_twenty_items_give_two_failed_rows_and_eighteen_fitted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch = items(ITEMS)
    spectra = tuple(item.data.y for item in batch)
    assert len(set(spectra)) == ITEMS
    calls = _refuse_spectra(monkeypatch, tuple(spectra[number - 1] for number in FAILING))
    table = run_batch(batch, template())
    assert set(calls) == set(spectra)  # every item reached the engine
    assert [row.index for row in table.rows] == list(range(ITEMS))
    failed = {row.index + 1: row for row in table.rows if row.status == "failed"}
    assert tuple(sorted(failed)) == FAILING
    for row in failed.values():
        assert row.result is None
        assert row.reason is not None
        assert REFUSAL in row.reason
        assert "Next step: " in row.reason
    fitted = [row for row in table.rows if row.status in ("ok", "warning")]
    assert len(fitted) == ITEMS - len(FAILING)
    assert all(row.result is not None for row in fitted)
    for number in FAILING:
        assert table.rows[number].status in ("ok", "warning")
    counts = table.counts()
    assert counts == StatusCounts(
        ok=counts.ok,
        warning=ITEMS - len(FAILING) - counts.ok,
        failed=len(FAILING),
        cancelled=0,
        lost=0,
        total=ITEMS,
    )
