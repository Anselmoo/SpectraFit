"""The batch driver: one results table, a closed status set, continue on error.

`run_batch` fits many spectra with one template and returns an in-memory `ResultsTable`.
A failing item is a row, never an abort, unless `halt_on_error=True`, which cancels every later
row in input order. Every fit result here comes from `fit_spectrum`; no test
builds a `FitResult`.
"""

import csv
import functools
import inspect
import io
import itertools
import json
import math
import re
import typing
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final, NoReturn, assert_type

import pytest
import spectrafit_core
from pydantic import ValidationError
from spectrafit_core import FitGraph, FitOptions, MeasurementData
from tests.batch_fixtures import (
    POINTS,
    SPIKE_INDEX,
    TRUTH,
    RaisingEngine,
    StubEngine,
    flat_item,
    items,
    masked_item,
    spectrum,
    spike_item,
    starved_item,
    template,
)
from tests.prep_signals import raw

from spectrafit.errors import SpectraFitError
from spectrafit.fitting import (
    Engine,
    FitData,
    FitError,
    FitRequest,
    FitResult,
    LmSettings,
    TrfSettings,
    fit_spectrum,
)
from spectrafit.fitting import batch as batch_module
from spectrafit.fitting._core import CoreEngine
from spectrafit.fitting._shard import Shard, ShardLost, ShardResult, shard_digest, work_item
from spectrafit.fitting.batch import (
    RESULTS_CSV_COLUMNS,
    BatchError,
    BatchItem,
    BatchPlan,
    BatchRow,
    ItemStatus,
    ParameterRow,
    PlanRow,
    ResultsTable,
    SeedPolicy,
    StatusCounts,
    batch_key,
    model_digest,
    parameter_rows_digest,
    patches_digest,
    plan_batch,
    read_results_csv,
    results_csv,
    run_batch,
)
from spectrafit.fitting.executors import Executor, InlineExecutor, LocalPoolExecutor
from spectrafit.fitting.linearisation import TAU_DEFAULT
from spectrafit.fitting.seed import PeakFinding, SetStart, apply_patches, propose
from spectrafit.model.background import DeclaredSubtraction, static_subtraction_flag
from spectrafit.project import REGISTRY
from spectrafit.project.csv_export import CSV_COLUMNS
from spectrafit.project.identities import Digest, new_run_id
from spectrafit.project.session import ProjectSession
from spectrafit.project.store import ObjectStore
from spectrafit.project.uncertainty import CHI2_Z_LIMIT, NoSigma, Sigma, T0Diagnostics
from spectrafit.report.build import build_report
from spectrafit.report.model import ParameterRow as ReportRow
from spectrafit.schema import Document

THOUSAND: Final = 1000
ULID: Final = re.compile(r"^[0-9A-HJKMNP-TV-Z]{26}$")
STATUSES: Final = frozenset({"ok", "warning", "failed", "cancelled", "lost"})

type Done = tuple[ShardResult | ShardLost, ...]
type Answerer = Callable[[Sequence[Shard], Done], Done]


def _bits(value: float) -> str:
    """Give the exact bits of a float, so that equal text means bit-for-bit equal.

    Args:
        value (float): The number.

    Returns:
        str: Its hexadecimal float text.
    """
    return float(value).hex()


@functools.cache
def _small() -> ResultsTable:
    """Run three good items once; the validator tests forge tables from its rows.

    Returns:
        ResultsTable: Three `ok` rows.
    """
    return run_batch(items(3), template())


def _forge(
    rows: Sequence[BatchRow], *, halt_on_error: bool = False, seed_policy: SeedPolicy = "template"
) -> ResultsTable:
    """Build a table by hand around the given rows, with the fields of the small table.

    Args:
        rows (Sequence[BatchRow]): The rows.
        halt_on_error (bool): The table's halt flag.
        seed_policy (SeedPolicy): The table's seed policy.

    Returns:
        ResultsTable: The table, if its validators accept it.
    """
    base = _small()
    return ResultsTable(
        batch_key=base.batch_key,
        template=base.template,
        settings=base.settings,
        seed_policy=seed_policy,
        finding=base.finding,
        halt_on_error=halt_on_error,
        tau=base.tau,
        rows=tuple(rows),
    )


def _row(
    index: int,
    status: ItemStatus,
    *,
    reason: str | None = None,
    run_id: str | None = None,
    label: str | None = None,
) -> BatchRow:
    """Build a row at an index; an `ok` or `warning` row carries a real result.

    Args:
        index (int): The row's index.
        status (ItemStatus): The status.
        reason (str | None): The reason; None for an `ok` row, else a default text.
        run_id (str | None): The run id; None makes a new one.
        label (str | None): The label; None gives ``s<index>``.

    Returns:
        BatchRow: The row.
    """
    has_result = status in {"ok", "warning"}
    return BatchRow(
        index=index,
        label=label or f"s{index}",
        run_id=run_id or new_run_id(),
        status=status,
        reason=reason if reason is not None or status == "ok" else "a reason",
        result=_small().rows[0].result if has_result else None,
        tau=TAU_DEFAULT,
    )


def test_a_thousand_items_give_a_thousand_rows_with_distinct_run_ids() -> None:
    table = run_batch(items(THOUSAND), template())
    assert len(table.rows) == THOUSAND
    assert len({row.run_id for row in table.rows}) == THOUSAND
    assert all(ULID.fullmatch(row.run_id) for row in table.rows)
    assert {row.status for row in table.rows} <= STATUSES
    assert table.counts().total == THOUSAND
    assert [row.index for row in table.rows] == list(range(THOUSAND))
    assert [row.label for row in table.rows] == [f"s{k}" for k in range(THOUSAND)]
    assert all(row.result is not None for row in table.rows if row.status in {"ok", "warning"})


def test_every_row_gives_area_fwhm_and_height_with_sigma_or_a_reason_never_nan() -> None:
    """Every fitted row carries the peak's height, area and FWHM, each with evidence.

    The batch mixes good items with a flat one (no peak: the amplitude is not significant and
    may end near zero) and a starved one (no fit, so no numbers at all). Each derived value of a
    fitted row is finite or None, each sigma is a positive finite `Sigma` or a `NoSigma` with
    its reason; 0 values are NaN or bare floats.
    """
    batch = (*items(4), flat_item("flat"), starved_item("starved"))
    table = run_batch(batch, template())
    fitted = [row for row in table.rows if row.result is not None]

    assert len(fitted) == 5
    assert table.rows[5].status == "failed"
    for row in fitted:
        assert row.result is not None
        derived = row.result.derived
        assert {d.quantity for d in derived} == {"height", "area", "fwhm"}
        for entry in derived:
            assert entry.value is None or math.isfinite(entry.value)
            assert isinstance(entry.sigma, Sigma | NoSigma)
            assert not isinstance(entry.sigma, Sigma) or math.isfinite(entry.sigma.value)
    results = [row.result for row in fitted[:4] if row.result is not None]
    assert all(isinstance(d.sigma, Sigma) for result in results for d in result.derived)


def _withheld_table() -> ResultsTable:
    """Forge a table whose one row has a derived quantity without a value and one without sigma.

    Returns:
        ResultsTable: One ``ok`` row; its height has no value (``not_estimated``), its area a
            value but ``at_bound``, its FWHM the engine's `Sigma`.
    """
    result = _small().rows[0].result
    assert result is not None
    height, area, fwhm = result.derived
    edited = result.model_copy(
        update={
            "derived": (
                height.model_copy(update={"value": None, "sigma": NoSigma(reason="not_estimated")}),
                area.model_copy(update={"sigma": NoSigma(reason="at_bound")}),
                fwhm,
            )
        }
    )
    row = _small().rows[0].model_copy(update={"result": edited})
    return _forge([row])


def test_the_long_view_lists_each_derived_quantity_after_its_parameters_with_sigma_or_reason() -> (
    None
):
    """Every fitted row's height, area and FWHM are rows of kind ``derived``.

    Each carries the value at full precision and either the `Sigma` as ``sigma`` with its
    method and conditional mark, or the `NoSigma` reason as ``sigma_withheld``: exactly one of the
    two, never a bare number and never NaN. A row without a result has no derived rows.
    """
    table = run_batch((*items(2), flat_item("flat"), starved_item("starved")), template())
    rows = table.parameter_rows()
    for batch_row in table.rows:
        mine = [r for r in rows if r.index == batch_row.index]
        if batch_row.result is None:
            assert [r.kind for r in mine] == ["parameter"]
            continue
        n_parameters = len(batch_row.result.outcome.parameters)
        assert [r.kind for r in mine] == ["parameter"] * n_parameters + ["derived"] * 3
        for row, quantity in zip(mine[n_parameters:], batch_row.result.derived, strict=True):
            assert row.name == quantity.name
            assert row.value == quantity.value
            assert row.vary is None
            assert row.conditional_on == quantity.conditional_on
            assert (row.sigma is None) != (row.sigma_withheld is None)
            if isinstance(quantity.sigma, Sigma):
                assert row.sigma == quantity.sigma.value
                assert row.sigma_method == quantity.sigma.method
            else:
                assert row.sigma_withheld == quantity.sigma.reason
            assert row.value is None or math.isfinite(row.value)
            assert (row.status, row.run_id, row.label) == (
                batch_row.status,
                batch_row.run_id,
                batch_row.label,
            )


def test_a_derived_row_without_sigma_or_value_carries_its_reason_into_the_csv() -> None:
    table = _withheld_table()
    derived = [r for r in table.parameter_rows() if r.kind == "derived"]
    assert [(r.value is None, r.sigma, r.sigma_withheld) for r in derived[:2]] == [
        (True, None, "not_estimated"),
        (False, None, "at_bound"),
    ]
    assert derived[2].sigma is not None
    cells = [c for c in csv.DictReader(io.StringIO(results_csv(table))) if c["kind"] == "derived"]
    assert [(c["value"], c["sigma"], c["sigma_withheld"]) for c in cells[:2]] == [
        ("", "", "not_estimated"),
        (repr(derived[1].value), "", "at_bound"),
    ]
    assert cells[2]["sigma"] == repr(derived[2].sigma)
    assert cells[2]["sigma_method"] == "engine_covariance"
    assert {c["vary"] for c in cells} == {""}
    assert read_results_csv(results_csv(table)) == table.parameter_rows()


def test_a_parameter_row_leaves_its_kind_out_of_the_json_and_a_derived_row_states_it() -> None:
    rows = _small().parameter_rows()
    parameter = next(r for r in rows if r.kind == "parameter")
    derived = next(r for r in rows if r.kind == "derived")
    assert "kind" not in parameter.model_dump(mode="json")
    assert derived.model_dump(mode="json")["kind"] == "derived"


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"vary": True}, "derived row has no vary flag"),
        ({"name": None}, "derived row has a name"),
        ({"sigma": None, "sigma_method": None}, "sigma or the reason"),
        ({"sigma_withheld": "at_bound"}, "a parameter row with a sigma has no reason"),
    ],
    ids=["vary", "unnamed", "neither", "both"],
)
def test_a_derived_row_has_a_name_no_vary_flag_and_exactly_one_of_sigma_and_reason(
    update: dict[str, object], message: str
) -> None:
    row = next(r for r in _small().parameter_rows() if r.kind == "derived")
    assert row.sigma is not None
    with pytest.raises(ValidationError, match=message):
        ParameterRow.model_validate({**row.model_dump(), **update})


def test_failing_items_do_not_abort_the_batch_by_default() -> None:
    # not replicate 3: its white noise is one of the few that count as correlated (p = 1e-4)
    batch = (*items(2), starved_item("starved"), *items(2, first=4))
    table = run_batch(batch, template())
    assert [row.status for row in table.rows] == ["ok", "ok", "failed", "ok", "ok"]
    failed = table.rows[2]
    assert failed.result is None
    assert failed.reason is not None
    assert "Next step: " in failed.reason
    assert "free parameters" in failed.reason
    assert table.counts() == StatusCounts(ok=4, warning=0, failed=1, cancelled=0, lost=0, total=5)


def test_halt_on_error_cancels_every_later_row_in_input_order() -> None:
    batch = (*items(2), starved_item("starved"), *items(2, first=2))
    table = run_batch(batch, template(), halt_on_error=True)
    assert [row.index for row in table.rows] == [0, 1, 2, 3, 4]
    assert [row.status for row in table.rows] == ["ok", "ok", "failed", "cancelled", "cancelled"]
    for row in table.rows[3:]:
        assert row.result is None
        assert row.reason == "halted after item 2 'starved' failed (halt_on_error=True)"
    assert len({row.run_id for row in table.rows}) == 5


def test_halt_on_error_without_a_failure_cancels_nothing() -> None:
    table = run_batch(items(3), template(), halt_on_error=True)
    assert [row.status for row in table.rows] == ["ok", "ok", "ok"]


def test_halt_on_error_at_the_last_item_cancels_nothing_more() -> None:
    table = run_batch((*items(2), starved_item("last")), template(), halt_on_error=True)
    assert [row.status for row in table.rows] == ["ok", "ok", "failed"]


def test_halt_on_error_at_the_first_item_cancels_all_the_rest() -> None:
    table = run_batch((starved_item("first"), *items(2)), template(), halt_on_error=True)
    assert [row.status for row in table.rows] == ["failed", "cancelled", "cancelled"]


def test_a_non_stationary_endpoint_is_a_warning_that_quotes_the_label() -> None:
    table = run_batch(items(2), template(), engine=StubEngine())
    for row in table.rows:
        assert row.status == "warning"
        assert row.result is not None
        assert row.reason is not None
        assert "provisional" not in row.reason
        assert row.result.warnings[0].message in row.reason


def test_an_engine_that_reports_no_success_is_a_warning_with_its_message() -> None:
    table = run_batch(
        items(1), template(), engine=StubEngine(success=False, message="stalled at the start")
    )
    row = table.rows[0]
    assert row.status == "warning"
    assert row.result is not None
    assert row.result.outcome.success is False
    assert row.reason is not None
    assert "stalled at the start" in row.reason


def _claimed(factor: float, replicate: int = 5) -> FitData:
    """Give a seeded spectrum with a stated sigma that is wrong by a factor.

    Args:
        factor (float): The stated sigma over the true one.
        replicate (int): The replicate number.

    Returns:
        FitData: The points of `spectrum`, with the other sigma.
    """
    data = spectrum(replicate)
    return data.model_copy(update={"sigma": tuple(factor * v for v in data.sigma or ())})


CHI2_SENTENCE: Final = (
    "the reduced chi-square is too far from 1 for the stated errors: check the stated errors and "
    "the model"
)
"""What a single fit shows for it."""


@pytest.mark.parametrize("factor", [0.2, 5.0], ids=["sigma-too-small", "sigma-too-large"])
def test_a_chi_square_against_the_stated_sigma_is_a_warning_and_no_other_fit(
    factor: float,
) -> None:
    """The row says it, in the table and in the file; the numbers are those of the single fit."""
    data = _claimed(factor)
    batch = (*items(1), BatchItem(label="wrong", data=data), *items(1, first=2))
    table = run_batch(batch, template(), halt_on_error=True)
    assert [row.status for row in table.rows] == ["ok", "warning", "ok"]
    assert table.counts() == StatusCounts(ok=2, warning=1, failed=0, cancelled=0, lost=0, total=3)
    row = table.rows[1]
    assert row.reason == CHI2_SENTENCE
    assert row.result == fit_spectrum(FitRequest(model=template(), data=data))
    lines = [r for r in read_results_csv(results_csv(table)) if r.label == "wrong"]
    assert lines
    assert {(r.status, r.reason) for r in lines} == {("warning", CHI2_SENTENCE)}


def test_the_status_turns_where_the_check_of_a_single_fit_turns() -> None:
    """The batch has no limit of its own: next to `CHI2_Z_LIMIT` it follows the fit's verdict.

    The factor on sigma is halved in on the limit, until both sides of it are fits whose
    statistic differs from it by less than 1e-6.
    """

    def judged(factor: float) -> tuple[ItemStatus, float]:
        item = BatchItem(label="x", data=_claimed(factor))
        row = run_batch((item,), template()).rows[0]
        assert row.result is not None
        diagnostics = row.result.uncertainty.diagnostics
        assert isinstance(diagnostics, T0Diagnostics)
        assert diagnostics.chi2_z is not None
        assert (row.reason is None) == (row.status == "ok")
        return row.status, diagnostics.chi2_z

    warned, quiet = 0.2, 1.0
    for _ in range(30):
        middle = (warned + quiet) / 2
        if judged(middle)[1] > CHI2_Z_LIMIT:
            warned = middle
        else:
            quiet = middle
    beyond, within = judged(warned), judged(quiet)
    assert (beyond[0], within[0]) == ("warning", "ok")
    assert 0.0 <= CHI2_Z_LIMIT - within[1] < 1e-6
    assert 0.0 < beyond[1] - CHI2_Z_LIMIT < 1e-6


def test_a_batch_without_sigma_has_no_chi_square_to_judge() -> None:
    item = BatchItem(label="plain", data=spectrum(5, with_sigma=False))
    row = run_batch((item,), template()).rows[0]
    assert (row.status, row.reason) == ("ok", None)


def test_a_row_with_two_faults_names_both() -> None:
    """The engine that stops at the start is far from the data: not at rest, and chi-square off."""
    table = run_batch(items(1), template(), engine=StubEngine())
    row = table.rows[0]
    assert row.result is not None
    said = [w.message for w in row.result.shown_warnings if w.kind == "non_stationary_endpoint"]
    assert row.reason is not None
    assert row.reason.startswith(f"{said[0]}; ")
    assert row.reason.endswith(f"; {CHI2_SENTENCE}")
    assert row.reason.count(CHI2_SENTENCE) == 1


def test_an_ok_row_holds_what_fit_spectrum_returned() -> None:
    data = spectrum(5)
    table = run_batch((BatchItem(label="five", data=data),), template())
    direct = fit_spectrum(FitRequest(model=template(), data=data))
    row = table.rows[0]
    assert row.status == "ok"
    assert row.reason is None
    assert row.result is not None
    assert [_bits(p.value) for p in row.result.outcome.parameters] == [
        _bits(p.value) for p in direct.outcome.parameters
    ]


def test_the_tau_of_the_batch_reaches_every_check() -> None:
    table = run_batch(items(1), template(), tau=1e-4)
    assert table.tau == 1e-4
    assert table.rows[0].result is not None
    assert table.rows[0].result.stationarity.tau == 1e-4


def test_a_spectrafit_error_from_the_engine_is_a_failed_row() -> None:
    table = run_batch(items(2), template(), engine=RaisingEngine(FitError("it broke", "fix it")))
    assert [row.status for row in table.rows] == ["failed", "failed"]
    assert all(row.reason == "it broke. Next step: fix it." for row in table.rows)


def test_a_programming_error_is_not_caught() -> None:
    with pytest.raises(RuntimeError, match="a bug"):
        run_batch(items(2), template(), engine=RaisingEngine(RuntimeError("a bug")))


def _without_the_masked_point(item: BatchItem) -> BatchItem:
    """Build the item that has the points of ``item`` that are not masked and no mask.

    Args:
        item (BatchItem): An item with a mask.

    Returns:
        BatchItem: The same label; the masked points deleted.
    """
    data = item.data
    kept = [k for k in range(len(data.x)) if k not in set(data.masked)]
    return BatchItem(
        label=item.label,
        data=FitData(
            x=tuple(data.x[k] for k in kept),
            y=tuple(data.y[k] for k in kept),
            sigma=None if data.sigma is None else tuple(data.sigma[k] for k in kept),
            axis_unit="1",
            value_unit="1",
        ),
    )


def test_a_masked_item_is_fitted_like_its_unmasked_points() -> None:
    """A masked item is a fitted row equal to the fit of its unmasked points."""
    masked = masked_item("masked")
    left = run_batch((masked,), template()).rows[0]
    right = run_batch((_without_the_masked_point(masked),), template()).rows[0]
    assert left.status in {"ok", "warning"}
    assert left.result is not None
    assert right.result is not None
    assert left.result.outcome.dof == right.result.outcome.dof == POINTS - 1 - 4
    assert left.result.request.data.masked == (3,)
    for mine, theirs in zip(
        left.result.outcome.parameters, right.result.outcome.parameters, strict=True
    ):
        assert mine.value == pytest.approx(theirs.value, rel=1e-12)
        assert mine.engine_sigma == pytest.approx(theirs.engine_sigma, rel=1e-9)


@pytest.mark.parametrize(
    "error",
    [spectrafit_core.SpecificationError("bad bind target"), ValueError("singular matrix")],
    ids=["core-spectrafit-error", "core-value-error"],
)
def test_a_core_error_in_fit_becomes_a_fit_error_with_a_next_step(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    def refuse(_graph: FitGraph, _data: MeasurementData, _options: FitOptions) -> NoReturn:
        raise error

    monkeypatch.setattr(spectrafit_core, "fit", refuse)
    request = FitRequest(model=template(), data=spectrum(0))
    with pytest.raises(FitError, match="Next step: ") as caught:
        CoreEngine().solve(request)
    assert isinstance(caught.value, SpectraFitError)
    assert caught.value.__cause__ is error
    assert len(str(caught.value)) < 400


@pytest.mark.parametrize(
    "error",
    [spectrafit_core.SpecificationError("bad bind target"), ValueError("missing parameter")],
    ids=["core-spectrafit-error", "core-value-error"],
)
def test_a_core_error_in_evaluate_becomes_a_fit_error_with_a_next_step(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    def refuse(_graph: FitGraph, _values: dict[str, float], _data: MeasurementData) -> NoReturn:
        raise error

    monkeypatch.setattr(spectrafit_core, "evaluate", refuse)
    with pytest.raises(FitError, match="Next step: ") as caught:
        CoreEngine().evaluate(template(), spectrum(0), {})
    assert caught.value.__cause__ is error


def test_a_core_error_is_a_failed_row_and_the_next_item_still_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_fit = spectrafit_core.fit
    calls: list[int] = []

    def fail_once(graph: FitGraph, data: MeasurementData, options: FitOptions) -> object:
        calls.append(1)
        if len(calls) == 1:
            message = "the core refused the graph"
            raise spectrafit_core.SpecificationError(message)
        return real_fit(graph, data, options)

    monkeypatch.setattr(spectrafit_core, "fit", fail_once)
    table = run_batch(items(2), template())
    assert [row.status for row in table.rows] == ["failed", "ok"]
    assert table.rows[0].reason is not None
    assert "Next step: " in table.rows[0].reason


def test_two_failing_items_of_twenty_leave_eighteen_fitted_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Items 3 and 11 of 20 fail in the engine; the other 18 are fitted, also the next ones.

    ``halt_on_error`` is not passed, so this is the default. The core refuses the two items by
    their values, however often the engine calls it for one item.
    """
    batch = items(20)
    refused = {batch[index].data.y: index for index in (3, 11)}
    real_fit = spectrafit_core.fit

    def fail_two(graph: FitGraph, data: MeasurementData, options: FitOptions) -> object:
        index = refused.get(tuple(data.y))
        if index is not None:
            message = f"the core refused item {index}"
            raise spectrafit_core.SpecificationError(message)
        return real_fit(graph, data, options)

    monkeypatch.setattr(spectrafit_core, "fit", fail_two)
    table = run_batch(batch, template())
    assert table.halt_on_error is False
    assert [row.index for row in table.rows] == list(range(20))
    assert [row.index for row in table.rows if row.status == "failed"] == [3, 11]
    fitted = [row for row in table.rows if row.status in {"ok", "warning"}]
    assert len(fitted) == 18
    assert all(row.result is not None for row in fitted)
    assert {table.rows[4].status, table.rows[12].status} <= {"ok", "warning"}
    for index in (3, 11):
        row = table.rows[index]
        assert row.result is None
        assert row.reason is not None
        assert f"the core refused item {index}" in row.reason
        assert "Next step: " in row.reason


def test_a_long_core_message_is_cut_in_the_fit_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(_graph: FitGraph, _data: MeasurementData, _options: FitOptions) -> NoReturn:
        raise ValueError("x" * 5000)

    monkeypatch.setattr(spectrafit_core, "fit", refuse)
    table = run_batch(items(1), template())
    assert table.rows[0].status == "failed"
    assert table.rows[0].reason is not None
    assert len(table.rows[0].reason) < 400


def test_parameter_rows_are_one_per_result_row_and_parameter() -> None:
    batch = (*items(2), starved_item("starved"), *items(1, first=2))
    table = run_batch(batch, template())
    results = [row for row in table.rows if row.result is not None]
    rows = table.parameter_rows()
    assert len(results) == 3
    named = [r for r in rows if r.name is not None and r.kind == "parameter"]
    assert len(named) == sum(len(row.result.outcome.parameters) for row in results if row.result)
    assert {r.run_id for r in named} == {row.run_id for row in results}
    first = results[0]
    assert first.result is not None
    mine = [r for r in rows if r.index == first.index and r.kind == "parameter"]
    assert [r.name for r in mine] == [p.name for p in first.result.outcome.parameters]
    assert [r.value for r in mine] == [p.value for p in first.result.outcome.parameters]
    assert [r.sigma for r in mine] == [p.engine_sigma for p in first.result.outcome.parameters]
    assert [r.vary for r in mine] == [p.vary for p in first.result.outcome.parameters]
    assert {r.label for r in mine} == {first.label}
    assert {r.status for r in mine} == {first.status}


def test_a_row_without_a_result_has_one_empty_parameter_row_with_its_reason() -> None:
    table = run_batch((starved_item("starved"),), template())
    (only,) = table.parameter_rows()
    assert (only.name, only.value, only.sigma, only.vary) == (None, None, None, None)
    assert only.status == "failed"
    assert only.reason == table.rows[0].reason


def test_a_parameter_row_has_a_name_a_value_and_a_vary_flag_or_none_of_them() -> None:
    row = _small().parameter_rows()[0]
    for update in ({"name": None}, {"value": None}, {"vary": None}):
        with pytest.raises(ValidationError, match="name, value and vary"):
            ParameterRow.model_validate({**row.model_dump(), **update})


def test_counts_tally_every_status() -> None:
    forged = _forge(
        [
            _row(0, "ok"),
            _row(1, "warning"),
            _row(2, "failed"),
            _row(3, "cancelled"),
            _row(4, "cancelled"),
        ],
        halt_on_error=True,
    )
    assert forged.counts() == StatusCounts(ok=1, warning=1, failed=1, cancelled=2, lost=0, total=5)


def test_the_table_is_frozen_and_refuses_unknown_fields() -> None:
    table = _small()
    with pytest.raises(ValidationError):
        table.halt_on_error = True
    with pytest.raises(ValidationError):
        ResultsTable.model_validate({**table.model_dump(), "extra_field": 1})


def test_a_cancelled_row_without_halt_is_refused() -> None:
    with pytest.raises(ValidationError, match="cancelled"):
        _forge([_row(0, "ok"), _row(1, "failed"), _row(2, "cancelled")])


def test_a_cancelled_row_before_the_first_failure_is_refused() -> None:
    with pytest.raises(ValidationError, match="cancelled"):
        _forge([_row(0, "cancelled"), _row(1, "failed")], halt_on_error=True)


def test_a_cancelled_row_with_no_failure_is_refused() -> None:
    with pytest.raises(ValidationError, match="cancelled"):
        _forge([_row(0, "ok"), _row(1, "cancelled")], halt_on_error=True)


def test_halt_needs_every_row_after_the_first_failure_cancelled() -> None:
    with pytest.raises(ValidationError, match="cancelled"):
        _forge([_row(0, "failed"), _row(1, "cancelled"), _row(2, "ok")], halt_on_error=True)


def test_a_lost_row_halts_like_a_failed_one() -> None:
    table = _forge([_row(0, "ok"), _row(1, "lost"), _row(2, "cancelled")], halt_on_error=True)
    assert table.counts().lost == 1
    with pytest.raises(ValidationError, match="cancelled"):
        _forge([_row(0, "lost"), _row(1, "ok")], halt_on_error=True)


def test_a_duplicate_run_id_is_refused() -> None:
    shared = new_run_id()
    with pytest.raises(ValidationError, match="run id"):
        _forge([_row(0, "ok", run_id=shared), _row(1, "ok", run_id=shared)])


def test_a_duplicate_label_is_refused() -> None:
    with pytest.raises(ValidationError, match="label"):
        _forge([_row(0, "ok", label="same"), _row(1, "ok", label="same")])


def test_an_index_that_is_not_its_position_is_refused() -> None:
    with pytest.raises(ValidationError, match="index"):
        _forge([_row(0, "ok"), _row(2, "ok")])
    with pytest.raises(ValidationError, match="index"):
        _forge([_row(1, "ok")])


def test_an_ok_row_without_a_result_is_refused() -> None:
    with pytest.raises(ValidationError, match="result"):
        BatchRow(
            index=0,
            label="x",
            run_id=new_run_id(),
            status="ok",
            reason=None,
            result=None,
            tau=TAU_DEFAULT,
        )


@pytest.mark.parametrize(
    ("status", "reason", "has_result"),
    [
        ("ok", "a reason", True),
        ("warning", None, True),
        ("warning", "a reason", False),
        ("failed", None, False),
        ("failed", "a reason", True),
        ("cancelled", None, False),
        ("lost", "a reason", True),
    ],
)
def test_a_row_whose_status_does_not_match_its_result_and_reason_is_refused(
    status: ItemStatus, reason: str | None, *, has_result: bool
) -> None:
    result = _small().rows[0].result if has_result else None
    with pytest.raises(ValidationError):
        BatchRow(
            index=0,
            label="x",
            run_id=new_run_id(),
            status=status,
            reason=reason,
            result=result,
            tau=TAU_DEFAULT,
        )


def test_a_status_outside_the_closed_set_is_refused() -> None:
    with pytest.raises(ValidationError):
        BatchRow.model_validate(
            {
                "index": 0,
                "label": "x",
                "run_id": new_run_id(),
                "status": "skipped",
                "reason": "r",
                "tau": TAU_DEFAULT,
            }
        )


def test_a_row_refuses_a_run_id_that_is_not_a_ulid() -> None:
    with pytest.raises(ValidationError):
        BatchRow(
            index=0,
            label="x",
            run_id="not-a-ulid",
            status="failed",
            reason="r",
            result=None,
            tau=TAU_DEFAULT,
        )


def test_a_label_is_one_to_two_hundred_characters() -> None:
    data = spectrum(0)
    assert BatchItem(label="a" * 200, data=data).label == "a" * 200
    with pytest.raises(ValidationError):
        BatchItem(label="", data=data)
    with pytest.raises(ValidationError):
        BatchItem(label="a" * 201, data=data)


def test_no_items_is_a_batch_error_with_a_next_step() -> None:
    with pytest.raises(BatchError, match="Next step: "):
        run_batch((), template())


def test_duplicate_labels_are_a_batch_error_naming_the_label() -> None:
    twin = items(1)[0]
    with pytest.raises(BatchError, match="'s0'") as caught:
        run_batch((twin, twin), template())
    assert "Next step: " in str(caught.value)
    assert isinstance(caught.value, SpectraFitError)
    assert isinstance(caught.value, ValueError)


@pytest.mark.parametrize("tau", [0.0, -1.0, float("nan"), float("inf")])
def test_a_tau_that_is_not_positive_and_finite_is_a_batch_error(tau: float) -> None:
    with pytest.raises(BatchError, match="tau"):
        run_batch(items(1), template(), tau=tau)


def test_the_table_records_how_it_was_made() -> None:
    settings = LmSettings(iteration_limit=50)
    table = run_batch(items(1), template(), settings=settings, halt_on_error=True)
    assert table.settings == settings
    assert table.template == template()
    assert table.seed_policy == "template"
    assert table.halt_on_error is True
    assert table.tau == TAU_DEFAULT
    assert table.rows[0].result is not None
    assert table.rows[0].result.request.settings == settings


def _replace_execute(monkeypatch: pytest.MonkeyPatch, answer: Answerer) -> None:
    """Replace the one dispatch call of the driver by a function that edits the real answer.

    Args:
        monkeypatch (pytest.MonkeyPatch): The test's monkeypatch.
        answer (Answerer): Gets the shards and what `execute` really returned for them.
    """
    real = batch_module.execute

    def execute(
        shards: Sequence[Shard],
        executor: Executor,
        *,
        engine: Engine | None,
        batch_key: Digest | None = None,
    ) -> tuple[ShardResult | ShardLost, ...]:
        done = real(shards, executor, engine=engine, batch_key=batch_key)
        return answer(shards, done)

    monkeypatch.setattr(batch_module, "execute", execute)


def test_a_lost_shard_gives_lost_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    _replace_execute(
        monkeypatch,
        lambda shards, _done: tuple(
            ShardLost(reason="the worker exited with code 9") for _ in shards
        ),
    )
    table = run_batch(items(3), template())
    assert [row.status for row in table.rows] == ["lost", "lost", "lost"]
    assert all(row.reason == "the worker exited with code 9" for row in table.rows)
    assert all(row.result is None for row in table.rows)


def test_a_lost_shard_keeps_the_run_ids_the_executor_names(monkeypatch: pytest.MonkeyPatch) -> None:
    ids = tuple(new_run_id() for _ in range(3))
    _replace_execute(
        monkeypatch,
        lambda shards, _done: tuple(ShardLost(reason="gone", run_ids=ids) for _ in shards),
    )
    table = run_batch(items(3), template())
    assert [row.run_id for row in table.rows] == list(ids)
    assert [row.status for row in table.rows] == ["lost"] * 3


def test_a_lost_shard_whose_run_ids_do_not_fit_its_items_gets_the_ids_of_the_driver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ids = (new_run_id(),)  # one id for three items
    _replace_execute(
        monkeypatch,
        lambda shards, _done: tuple(ShardLost(reason="gone", run_ids=ids) for _ in shards),
    )
    table = run_batch(items(3), template())
    assert ids[0] not in [row.run_id for row in table.rows]
    assert [row.status for row in table.rows] == ["lost"] * 3


def test_a_row_for_another_label_than_its_item_is_lost_and_never_adopted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def relabel(_shards: Sequence[Shard], done: Done) -> Done:
        (answer,) = done
        assert isinstance(answer, ShardResult)
        other = answer.rows[1].model_copy(update={"label": "s99"})
        return (ShardResult(rows=(answer.rows[0], other, *answer.rows[2:])),)

    _replace_execute(monkeypatch, relabel)
    table = run_batch(items(3), template())
    assert [row.status for row in table.rows] == ["lost", "lost", "lost"]
    assert table.rows[0].reason is not None
    assert "other items" in table.rows[0].reason


def test_an_executor_that_returns_too_few_results_is_a_batch_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _replace_execute(monkeypatch, lambda _shards, _done: ())
    with pytest.raises(BatchError, match="Next step: "):
        run_batch(items(2), template())


def test_a_result_for_the_wrong_items_is_lost_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    def short(_shards: Sequence[Shard], done: Done) -> Done:
        (answer,) = done
        assert isinstance(answer, ShardResult)
        return (ShardResult(rows=answer.rows[:-1]),)

    _replace_execute(monkeypatch, short)
    table = run_batch(items(3), template())
    assert [row.status for row in table.rows] == ["lost", "lost", "lost"]
    assert table.rows[0].reason is not None
    assert "Next step: " in table.rows[0].reason


def test_a_row_takes_its_run_id_from_the_returned_row(monkeypatch: pytest.MonkeyPatch) -> None:
    returned = new_run_id()

    def renumber(_shards: Sequence[Shard], done: Done) -> Done:
        (answer,) = done
        assert isinstance(answer, ShardResult)
        first = answer.rows[0].model_copy(update={"run_id": returned})
        return (ShardResult(rows=(first, *answer.rows[1:])),)

    _replace_execute(monkeypatch, renumber)
    table = run_batch(items(2), template())
    assert [row.status for row in table.rows] == ["ok", "ok"]
    assert table.rows[0].run_id == returned


def test_a_worker_that_repeats_the_run_id_of_another_row_is_a_batch_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def repeat(_shards: Sequence[Shard], done: Done) -> Done:
        (answer,) = done
        assert isinstance(answer, ShardResult)
        twin = answer.rows[1].model_copy(update={"run_id": answer.rows[0].run_id})
        return (ShardResult(rows=(answer.rows[0], twin)),)

    _replace_execute(monkeypatch, repeat)
    with pytest.raises(BatchError, match="run id that another row has") as caught:
        run_batch(items(2), template())
    assert "Next step: " in str(caught.value)


def test_lost_then_halt_cancels_the_later_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    def lose_one(_shards: Sequence[Shard], done: Done) -> Done:
        (answer,) = done
        assert isinstance(answer, ShardResult)
        lost = answer.rows[1].model_copy(
            update={"status": "lost", "reason": "gone", "result": None}
        )
        return (ShardResult(rows=(answer.rows[0], lost, *answer.rows[2:])),)

    _replace_execute(monkeypatch, lose_one)
    table = run_batch(items(4), template(), halt_on_error=True)
    assert [row.status for row in table.rows] == ["ok", "lost", "cancelled", "cancelled"]
    assert table.rows[2].reason == "halted after item 1 's1' failed (halt_on_error=True)"


def test_a_real_fit_result_round_trips_bit_exactly_through_json() -> None:
    result = fit_spectrum(FitRequest(model=template(), data=spectrum(0)))
    text = result.model_dump_json()
    again = FitResult.model_validate_json(text)
    assert again == result
    assert again.model_dump_json() == text
    assert [_bits(p.value) for p in again.outcome.parameters] == [
        _bits(p.value) for p in result.outcome.parameters
    ]
    assert _bits(again.outcome.rss) == _bits(result.outcome.rss)
    assert _bits(again.stationarity.predicted_decrease) == _bits(
        result.stationarity.predicted_decrease
    )


def test_the_batch_key_is_stable_and_a_digest() -> None:
    batch = items(3)
    first = batch_key(batch, template())
    assert first == batch_key(batch, template())
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", first)


def test_the_batch_key_ignores_run_ids() -> None:
    first = run_batch(items(3), template())
    second = run_batch(items(3), template())
    assert [r.run_id for r in first.rows] != [r.run_id for r in second.rows]
    assert first.batch_key == second.batch_key == batch_key(items(3), template())


def test_the_batch_key_follows_every_input() -> None:
    base = batch_key(items(2), template())
    other_label = (BatchItem(label="renamed", data=spectrum(0)), items(2)[1])
    other_data = (items(2)[0], BatchItem(label="s1", data=spectrum(9)))
    changed = {
        batch_key(other_label, template()),
        batch_key(other_data, template()),
        batch_key(items(2)[::-1], template()),
        batch_key(items(3), template()),
        batch_key(items(2), template(), settings=LmSettings()),
        batch_key(items(2), template(), halt_on_error=True),
        batch_key(items(2), template(), tau=1e-4),
        batch_key(items(2), template().model_copy(update={"components": ()})),
    }
    assert base not in changed
    assert len(changed) == 8


def test_the_batch_key_accepts_a_masked_nan_item() -> None:
    masked = masked_item("masked")
    assert POINTS > 3
    assert masked.data.y[3] != masked.data.y[3]  # NaN, the point of the test
    key = batch_key((masked,), template())
    assert key == batch_key((masked_item("masked"),), template())
    table = run_batch((masked,), template())
    assert table.batch_key == key


def test_the_table_batch_key_is_the_key_of_its_inputs() -> None:
    settings = TrfSettings(iteration_limit=60)
    table = run_batch(items(2), template(), settings=settings, halt_on_error=True, tau=1e-4)
    assert table.batch_key == batch_key(
        items(2), template(), settings=settings, halt_on_error=True, tau=1e-4
    )


def test_the_default_seed_policy_leaves_the_template_alone() -> None:
    table = _small()
    assert table.seed_policy == "template"
    assert table.finding == PeakFinding()
    assert all(row.patches == () and row.patches_digest is None for row in table.rows)
    assert all(row.result and row.result.request.model == template() for row in table.rows)


@pytest.mark.structural
def test_seed_policy_is_the_closed_set_template_or_propose_and_has_no_random_seed() -> None:
    """The set is exactly {template, propose}; any other value is refused at every boundary."""
    assert typing.get_args(SeedPolicy.__value__) == ("template", "propose")
    for value in ("previous", "random", "Template", ""):
        other = typing.cast("SeedPolicy", typing.cast("object", value))
        with pytest.raises(ValidationError, match="seed_policy"):
            run_batch(items(1), template(), seed_policy=other)
        with pytest.raises(ValidationError, match="seed_policy"):
            plan_batch(items(1), template(), seed_policy=other)
        with pytest.raises(ValidationError, match="seed_policy"):
            _forge((), seed_policy=other)
    names = {
        f"{owner.__name__}.{name}"
        for owner in (
            ResultsTable,
            BatchPlan,
            BatchRow,
            BatchItem,
            PlanRow,
            ParameterRow,
            Shard,
            LmSettings,
            TrfSettings,
            PeakFinding,
        )
        for name in owner.model_fields
    } | {
        f"{function.__name__}({name})"
        for function in (run_batch, plan_batch)
        for name in inspect.signature(function).parameters
    }
    assert {name for name in names if re.search("seed|random|rng", name, re.IGNORECASE)} == {
        "ResultsTable.seed_policy",
        "BatchPlan.seed_policy",
        "Shard.seed_policy",
        "run_batch(seed_policy)",
        "plan_batch(seed_policy)",
    }


def test_a_batch_run_leaves_the_object_store_alone_because_the_results_table_is_not_stored(
    mcp_project: ProjectSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A project is bound and holds one signal; propose, halt and CSV runs write 0 objects."""
    store, root = mcp_project.store, mcp_project.project.root
    data = spectrum(0)
    signal = raw(data.x, data.y, data.sigma)
    store.put(signal)

    def snapshot() -> dict[Path, bytes]:
        return {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}

    def stored_types() -> list[str]:
        return [
            json.loads(path.read_bytes())["doc_type"]
            for path in (root / ".spectrafit" / "store" / "objects").rglob("*.json")
        ]

    before = snapshot()
    assert stored_types() == ["raw_signal"]
    writes: list[Document] = []
    put = ObjectStore.put

    def spy(self: ObjectStore, doc: Document) -> str:
        writes.append(doc)
        return put(self, doc)

    monkeypatch.setattr(ObjectStore, "put", spy)
    tables = (
        run_batch(items(3), template()),
        run_batch(items(3), template(), seed_policy="propose", halt_on_error=True),
        run_batch((*items(1), starved_item("starved")), template()),
    )
    assert [table.counts().total for table in tables] == [3, 3, 2]
    assert tables[2].counts().failed == 1
    assert all(results_csv(table) for table in tables)
    assert writes == []
    assert snapshot() == before
    assert stored_types() == ["raw_signal"]
    assert not issubclass(ResultsTable, Document)
    with pytest.raises(KeyError):
        REGISTRY.model_for("results_table")


def test_propose_seeds_every_item_and_records_the_patches_it_started_from() -> None:
    table = run_batch(items(4), template(), seed_policy="propose")
    assert table.seed_policy == "propose"
    for row in table.rows:
        assert row.status in {"ok", "warning"}
        assert len(row.patches) == 3
        assert all(isinstance(patch, SetStart) for patch in row.patches)
        assert row.result is not None
        assert row.result.request.model == apply_patches(template(), row.patches)
        assert row.result.request.model != template()


def test_a_finding_reaches_the_seed_and_the_table() -> None:
    finding = PeakFinding(prominence_sigma=3.0)
    table = run_batch(items(1), template(), seed_policy="propose", finding=finding)
    assert table.finding == finding
    expected = propose(spectrum(0).x, spectrum(0).y, template=template(), finding=finding)
    assert table.rows[0].patches == expected.patches


def test_a_flat_item_under_propose_is_a_failed_row_and_the_batch_continues() -> None:
    table = run_batch(
        (items(1)[0], flat_item("flat"), *items(1, first=2)), template(), seed_policy="propose"
    )
    assert [row.status in {"ok", "warning"} for row in table.rows] == [True, False, True]
    flat = table.rows[1]
    assert flat.status == "failed"
    assert flat.reason is not None
    assert "Next step: " in flat.reason
    assert flat.patches == ()
    assert flat.result is None


def test_a_masked_nan_item_under_propose_is_seeded_from_its_unmasked_points_and_fitted() -> None:
    table = run_batch((masked_item("masked"),), template(), seed_policy="propose")
    row = table.rows[0]
    assert row.status in {"ok", "warning"}
    assert row.result is not None
    assert len(row.patches) == 3


def test_a_finite_spike_at_a_masked_index_is_not_seeded() -> None:
    item = spike_item("spiked")
    plan = plan_batch((item,), template(), seed_policy="propose")
    kept = [k for k in range(POINTS) if k != SPIKE_INDEX]
    expected = propose(
        [item.data.x[k] for k in kept],
        [item.data.y[k] for k in kept],
        template=template(),
    )
    assert plan.rows[0].patches == expected.patches
    centre = next(
        p for p in plan.rows[0].patches if isinstance(p, SetStart) and p.parameter == "center"
    )
    assert abs(centre.spec.value - TRUTH["center"]) < 0.5


def test_the_patch_digest_reproduces_the_spec_key_of_the_model_the_fit_used() -> None:
    table = run_batch(items(3), template(), seed_policy="propose")
    for row in table.rows:
        assert row.patches_digest is not None
        assert row.patches_digest == patches_digest(row.patches)
        assert row.result is not None
        rebuilt = apply_patches(template(), row.patches)
        assert model_digest(rebuilt) == model_digest(row.result.request.model)
    again = run_batch(items(3), template(), seed_policy="propose")
    assert [r.patches_digest for r in again.rows] == [r.patches_digest for r in table.rows]
    assert len({r.patches_digest for r in table.rows}) == 3


def test_the_digests_are_none_for_no_patches_and_follow_the_content() -> None:
    assert patches_digest(()) is None
    assert model_digest(template()) == model_digest(template())
    row = run_batch(items(1), template(), seed_policy="propose").rows[0]
    other = run_batch(items(1, first=1), template(), seed_policy="propose").rows[0]
    assert row.patches_digest != other.patches_digest
    assert model_digest(apply_patches(template(), row.patches)) != model_digest(template())


def test_a_row_refuses_a_patch_digest_that_does_not_match_its_patches() -> None:
    row = run_batch(items(1), template(), seed_policy="propose").rows[0]
    forged = {**row.model_dump(), "patches_digest": "sha256:" + "0" * 64}
    with pytest.raises(ValidationError, match="patches_digest"):
        BatchRow.model_validate(forged)
    with pytest.raises(ValidationError, match="patches_digest"):
        BatchRow.model_validate({**row.model_dump(), "patches_digest": None})


def test_a_template_table_refuses_a_row_with_patches() -> None:
    row = run_batch(items(1), template(), seed_policy="propose").rows[0]
    with pytest.raises(ValidationError, match="patches"):
        _forge([row])


def test_every_row_carries_the_tolerance_and_no_label_of_it() -> None:
    """Every row of every status carries the default tau 1e-3 and no label of it."""
    halted = _forge(
        [_row(0, "ok"), _row(1, "warning"), _row(2, "failed"), _row(3, "cancelled")],
        halt_on_error=True,
    )
    lost = _forge([_row(0, "ok"), _row(1, "lost")])
    real = run_batch(
        (items(1)[0], starved_item("bad"), *items(1, first=2)), template(), halt_on_error=True
    )
    for table in (halted, lost, real):
        assert table.tau == 1e-3
        assert all(row.tau == 1e-3 for row in table.rows)
        assert "tau_status" not in table.model_dump_json()
        assert not any("tau_status" in r.model_dump() for r in table.parameter_rows())
    assert {row.status for row in halted.rows} | {row.status for row in lost.rows} == STATUSES


def test_a_row_with_another_tau_than_its_table_is_refused() -> None:
    row = _row(0, "ok")
    other = BatchRow.model_validate({**row.model_dump(), "tau": 0.5})
    with pytest.raises(ValidationError, match="tau"):
        _forge([other])
    with pytest.raises(ValidationError):
        BatchRow.model_validate({**row.model_dump(), "tau_status": "provisional"})


def test_dry_run_returns_the_plan_and_seeds_without_calling_the_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(*_unused: object) -> NoReturn:
        message = "the core was called"
        raise AssertionError(message)

    monkeypatch.setattr(spectrafit_core, "fit", refuse)
    monkeypatch.setattr(spectrafit_core, "evaluate", refuse)
    engine = RaisingEngine(RuntimeError("the engine was called"))
    plan = run_batch(items(3), template(), seed_policy="propose", engine=engine, dry_run=True)
    assert_type(plan, BatchPlan)
    assert isinstance(plan, BatchPlan)
    assert plan == plan_batch(items(3), template(), seed_policy="propose")
    assert [row.index for row in plan.rows] == [0, 1, 2]
    assert [row.label for row in plan.rows] == ["s0", "s1", "s2"]
    assert all(len(row.patches) == 3 and row.patches_digest for row in plan.rows)
    assert all(row.reason is None and row.model_digest for row in plan.rows)


def test_the_plan_equals_what_the_real_run_started_from() -> None:
    batch = (*items(3), flat_item("flat"))
    plan = plan_batch(batch, template(), seed_policy="propose", halt_on_error=True, tau=1e-4)
    table = run_batch(batch, template(), seed_policy="propose", halt_on_error=True, tau=1e-4)
    assert_type(table, ResultsTable)
    assert plan.batch_key == table.batch_key
    assert plan.seed_policy == "propose"
    assert [row.patches for row in plan.rows] == [row.patches for row in table.rows]
    assert [row.patches_digest for row in plan.rows] == [row.patches_digest for row in table.rows]
    for planned, row in zip(plan.rows, table.rows, strict=True):
        if row.result is not None:
            assert planned.model_digest == model_digest(row.result.request.model)
    flat = plan.rows[3]
    assert flat.patches == ()
    assert flat.model_digest is None
    assert flat.reason is not None
    assert "Next step: " in flat.reason


def test_a_template_plan_has_no_patches_and_the_digest_of_the_template() -> None:
    plan = plan_batch(items(2), template())
    assert all(row.patches == () and row.patches_digest is None for row in plan.rows)
    assert {row.model_digest for row in plan.rows} == {model_digest(template())}


def test_a_dry_run_is_refused_for_the_same_inputs_as_a_run() -> None:
    with pytest.raises(BatchError, match="Next step: "):
        run_batch((), template(), dry_run=True)
    twin = items(1)[0]
    with pytest.raises(BatchError, match="'s0'"):
        plan_batch((twin, twin), template())


def test_a_plan_row_that_has_patches_needs_their_digest() -> None:
    plan = plan_batch(items(1), template(), seed_policy="propose")
    row = plan.rows[0]
    with pytest.raises(ValidationError, match="patches_digest"):
        PlanRow.model_validate({**row.model_dump(), "patches_digest": None})


def test_a_plan_row_has_a_model_digest_or_a_reason_never_both_or_neither() -> None:
    row = plan_batch(items(1), template()).rows[0]
    with pytest.raises(ValidationError, match="model digest or a reason"):
        PlanRow.model_validate({**row.model_dump(), "model_digest": None})
    with pytest.raises(ValidationError, match="model digest or a reason"):
        PlanRow.model_validate({**row.model_dump(), "reason": "both"})


def _mixed_tables() -> tuple[ResultsTable, ...]:
    """Build tables that between them have every status, a label that needs quoting, and patches.

    Returns:
        tuple[ResultsTable, ...]: A halted table, a table with a lost row and a propose table.
    """
    odd = 'a,"b"\nc'
    halted = _forge(
        [_row(0, "ok", label=odd), _row(1, "warning"), _row(2, "failed"), _row(3, "cancelled")],
        halt_on_error=True,
    )
    lost = _forge([_row(0, "ok"), _row(1, "lost"), _row(2, "warning")])
    seeded = run_batch((*items(2), flat_item("flat")), template(), seed_policy="propose")
    return halted, lost, seeded


@pytest.mark.parametrize("table", _mixed_tables(), ids=["halted", "lost", "propose"])
def test_the_csv_round_trips_the_parameter_rows_and_their_digest(table: ResultsTable) -> None:
    text = results_csv(table)
    again = read_results_csv(text)
    assert again == table.parameter_rows()
    assert parameter_rows_digest(again) == parameter_rows_digest(table.parameter_rows())
    assert [_bits(r.value) for r in again if r.value is not None] == [
        _bits(r.value) for r in table.parameter_rows() if r.value is not None
    ]
    assert {r.index for r in again} == {row.index for row in table.rows}
    header = next(csv.reader(io.StringIO(text, newline="")))
    assert tuple(header) == RESULTS_CSV_COLUMNS
    assert header.count("status") == 1


def test_the_csv_has_a_sigma_method_column_at_full_precision() -> None:
    """The CSV names how each sigma was obtained and keeps every value and sigma bit for bit.

    ``engine_covariance`` stands where the engine gave a standard error; the cell is empty where
    it gave none and in a row without a result. No cell is a formatted ``value(sigma)`` string.
    """
    table = _mixed_tables()[1]
    text = results_csv(table)
    assert "sigma_method" in RESULTS_CSV_COLUMNS
    assert RESULTS_CSV_COLUMNS.index("sigma_method") == RESULTS_CSV_COLUMNS.index("sigma") + 1
    rows = list(csv.DictReader(io.StringIO(text, newline="")))
    written = table.parameter_rows()
    assert len(rows) == len(written)
    for cells, row in zip(rows, written, strict=True):
        assert cells["sigma"] == ("" if row.sigma is None else repr(row.sigma))
        assert cells["sigma_method"] == ("" if row.sigma is None else "engine_covariance")
        assert row.sigma_method == (None if row.sigma is None else "engine_covariance")
        assert not [text for text in cells.values() if re.search(r"\d\(\d+\)", text)]
    assert any(cells["sigma_method"] == "engine_covariance" for cells in rows)
    assert any(cells["sigma_method"] == "" for cells in rows)
    again = read_results_csv(text)
    assert again == written
    assert [r.sigma_method for r in again] == [r.sigma_method for r in written]
    assert [_bits(r.sigma) for r in again if r.sigma is not None] == [
        _bits(r.sigma) for r in written if r.sigma is not None
    ]


def test_a_parameter_row_has_a_sigma_method_exactly_when_it_has_a_stderr() -> None:
    row = next(r for r in _mixed_tables()[1].parameter_rows() if r.sigma is not None)
    assert row.sigma_method == "engine_covariance"
    with pytest.raises(ValidationError, match="sigma_method"):
        ParameterRow.model_validate({**row.model_dump(), "sigma_method": None})
    with pytest.raises(ValidationError, match="sigma_method"):
        ParameterRow.model_validate({**row.model_dump(), "sigma": None})


def test_the_csv_has_full_precision_values_and_empty_cells_for_a_row_without_a_result() -> None:
    table = _mixed_tables()[0]
    rows = list(csv.DictReader(io.StringIO(results_csv(table), newline="")))
    first = next(r for r in rows if r["name"])
    value = next(r.value for r in table.parameter_rows() if r.name == first["name"])
    assert first["value"] == repr(value)
    failed = next(r for r in rows if r["status"] == "failed")
    assert (failed["name"], failed["value"], failed["sigma"], failed["vary"]) == ("", "", "", "")
    assert failed["reason"]
    assert len([r for r in rows if r["index"] == "2"]) == 1


def test_the_digest_follows_every_bit_of_every_value() -> None:
    rows = _small().parameter_rows()
    value = rows[0].value
    assert value is not None
    changed = rows[0].model_copy(update={"value": value + 1e-12})
    assert parameter_rows_digest(rows) == parameter_rows_digest(rows)
    assert parameter_rows_digest((changed, *rows[1:])) != parameter_rows_digest(rows)
    assert parameter_rows_digest(rows[::-1]) != parameter_rows_digest(rows)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "index,label\n",
        ",".join(RESULTS_CSV_COLUMNS) + "\n1,2,3\n",
        ",".join(RESULTS_CSV_COLUMNS) + "\nx,a,AAAAAAAAAAAAAAAAAAAAAAAAAA,ok,,,n,1.0,,true\n",
        ",".join(RESULTS_CSV_COLUMNS) + "\n0,a,AAAAAAAAAAAAAAAAAAAAAAAAAA,ok,,,n,1.0,,yes\n",
    ],
    ids=["empty", "short-header", "short-row", "bad-index", "bad-vary"],
)
def test_a_csv_that_is_not_a_results_table_is_a_batch_error(text: str) -> None:
    with pytest.raises(BatchError, match="Next step: "):
        read_results_csv(text)


def test_the_csv_names_the_sigma_as_the_report_does() -> None:
    """The two names are those of the report's own table, with one meaning in both."""
    assert (
        *("index", "label", "run_id", "status", "reason", "patches_digest", "name", "value"),
        *("sigma", "sigma_method", "vary", "sigma_withheld", "conditional_on", "kind", "row_count"),
    ) == RESULTS_CSV_COLUMNS
    assert {"sigma", "sigma_method", "sigma_withheld", "conditional_on"} <= {*CSV_COLUMNS}
    batch, report = ParameterRow.model_fields, ReportRow.model_fields
    assert batch["sigma_withheld"].annotation == report["sigma_withheld"].annotation
    assert {*RESULTS_CSV_COLUMNS} == {*batch, "row_count"}


OLD_CSV: Final = Path(__file__).parent / "data" / "annotation_exports" / "results_old_header.csv"
"""A table of an older version, with ``tau_status``, ``stderr`` and ``withheld`` in its header."""


def test_a_csv_with_the_old_header_is_refused_and_the_sentence_repairs_it() -> None:
    """The error names each changed column; doing what it says gives the rows, no number moved."""
    text = OLD_CSV.read_text(encoding="utf-8")
    with pytest.raises(BatchError) as caught:
        read_results_csv(text)
    said = str(caught.value)
    assert "\n" not in said
    for part in (
        *("delete the column tau_status", "stderr to sigma", "withheld to sigma_withheld"),
        *("if you know that the file is whole", "add the last column row_count"),
    ):
        assert part in said
    old = list(csv.DictReader(io.StringIO(text, newline="")))
    renamed = {"sigma": "stderr", "sigma_withheld": "withheld"}
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(RESULTS_CSV_COLUMNS)
    known = [c for c in RESULTS_CSV_COLUMNS if c != "row_count"]
    writer.writerows([*(r[renamed.get(c, c)] for c in known), str(len(old))] for r in old)
    rows = read_results_csv(buffer.getvalue())
    assert [("" if r.value is None else repr(r.value)) for r in rows] == [r["value"] for r in old]
    assert [("" if r.sigma is None else repr(r.sigma)) for r in rows] == [r["stderr"] for r in old]


@pytest.mark.parametrize(
    "missing",
    [("kind",), ("withheld", "conditional_on", "kind"), ("tau_status",), ("stderr",), ("reason",)],
    ids="-".join,
)
def test_an_old_header_that_the_sentence_cannot_repair_gets_the_general_one(
    missing: tuple[str, ...],
) -> None:
    """A table from before the column ``kind`` would be refused again after the two renames."""
    header = OLD_CSV.read_text(encoding="utf-8").splitlines()[0].split(",")
    text = ",".join(name for name in header if name not in missing) + "\n"
    with pytest.raises(BatchError, match="does not start with the header") as caught:
        read_results_csv(text)
    assert "tau_status" not in str(caught.value)


@pytest.mark.parametrize(
    ("cells", "message"),
    [
        ({"sigma_withheld": "because"}, r": sigma_withheld: "),
        ({"sigma": "0.1", "sigma_withheld": "at_bound"}, r"exactly when it has a sigma$"),
        (
            {"sigma": "0.1", "sigma_method": "engine_covariance", "sigma_withheld": "at_bound"},
            r"a parameter row with a sigma has no reason",
        ),
    ],
    ids=["reason", "method", "both"],
)
def test_a_bad_cell_is_told_in_the_names_of_the_columns(
    cells: dict[str, str], message: str
) -> None:
    """A column and its field have one name, so the reader's words are those of the file."""
    row = dict.fromkeys(RESULTS_CSV_COLUMNS, "")
    row |= {"index": "0", "label": "a", "run_id": "A" * 26, "status": "ok", "kind": "derived"}
    row |= {"name": "g.area", "value": "1.0", **cells}
    text = ",".join(RESULTS_CSV_COLUMNS) + "\n" + ",".join(row.values()) + "\n"
    with pytest.raises(BatchError) as caught:
        read_results_csv(text)
    assert re.search(message, caught.value.problem)
    assert not re.search(r"\b(stderr|withheld)\b", caught.value.problem)


def test_a_bad_number_cell_is_quoted_as_the_file_has_it() -> None:
    """The names of the columns are put into the program's own words, never into a quoted cell."""
    row = dict.fromkeys(RESULTS_CSV_COLUMNS, "")
    row |= {"index": "0", "label": "a", "run_id": "A" * 26, "status": "ok", "kind": "derived"}
    row |= {"name": "g.area", "value": "1.0", "sigma": "stderr withheld"}
    text = ",".join(RESULTS_CSV_COLUMNS) + "\n" + ",".join(row.values()) + "\n"
    with pytest.raises(BatchError) as caught:
        read_results_csv(text)
    assert caught.value.problem.endswith("could not convert string to float: 'stderr withheld'")


@pytest.fixture(scope="module")
def table_text() -> str:
    """Write a batch with a fitted and a failed spectrum, whose reason has quotes and a line end.

    Returns:
        str: The CSV text of eight rows.
    """
    table = run_batch((*items(1), starved_item("starved")), template())
    failed = table.rows[1].model_copy(update={"reason": 'a "quoted", reason\nover two lines'})
    return results_csv(table.model_copy(update={"rows": (table.rows[0], failed)}))


def test_a_table_states_its_number_of_rows_on_every_row(table_text: str) -> None:
    """A column is a form every reader of CSV knows: the same number of cells in every line."""
    header, *lines = csv.reader(io.StringIO(table_text, newline=""))
    assert header[-1] == "row_count"
    assert [line[-1] for line in lines] == ["8"] * 8
    assert {len(line) for line in lines} == {len(header)}
    assert len(read_results_csv(table_text)) == 8


def test_a_table_cut_off_anywhere_is_refused(table_text: str) -> None:
    """Every cut is tried: only the whole text is read, with or without its last line end."""
    whole = len(table_text)
    for end in range(whole - 1):
        with pytest.raises(BatchError):
            read_results_csv(table_text[:end])
    rows = read_results_csv(table_text)
    assert read_results_csv(table_text[: whole - 1]) == rows


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda rows: rows[:0], "the file has no line below its header: it was cut off or changed"),
        (lambda rows: rows[:1], "the file has 1 line below its header, but its row_count is '8'"),
        (lambda rows: rows[:-1], "the file has 7 lines below its header, but its row_count is '8'"),
        (lambda rows: rows[1:], "the file has 7 lines below its header, but its row_count is '8'"),
        (lambda rows: [*rows, rows[0]], "the file has 9 lines below its header, but its row_count"),
        (lambda rows: [*rows[:-1], [*rows[-1][:-1], ""]], "line 9 has another row_count than line"),
        (lambda rows: [[*r[:-1], "8.0"] for r in rows], "its row_count is '8.0'"),
        (lambda rows: [*rows[:-1], rows[-1][:-1]], "line 9 is not .* it has 14 cells, not 15"),
        (lambda rows: [*rows[:-1], [*rows[-1], "8"]], "line 9 is not .* it has 16 cells, not 15"),
    ],
    ids=["none", "one", "last", "first", "doubled", "cut-number", "number", "no-count", "wide"],
)
def test_a_table_with_another_number_of_rows_than_it_states_is_refused(
    table_text: str, change: Callable[[list[list[str]]], list[list[str]]], message: str
) -> None:
    header, *lines = csv.reader(io.StringIO(table_text, newline=""))
    buffer = io.StringIO(newline="")
    csv.writer(buffer, lineterminator="\n").writerows([header, *change(lines)])
    with pytest.raises(BatchError, match=message) as caught:
        read_results_csv(buffer.getvalue())
    assert "read the whole text that results_csv wrote" in caught.value.next_step


def test_a_lost_line_is_not_hidden_by_a_doubled_one(table_text: str) -> None:
    """The number of lines is right then. Every pair of lines is tried, at every place."""
    header, *lines = csv.reader(io.StringIO(table_text, newline=""))
    count = range(len(lines))
    for lost, doubled, place in itertools.product(count, count, count):
        if lost == doubled:
            continue
        kept = [line for number, line in enumerate(lines) if number != lost]
        kept.insert(place, lines[doubled])
        buffer = io.StringIO(newline="")
        csv.writer(buffer, lineterminator="\n").writerows([header, *kept])
        first, second = (n for n, line in enumerate(kept, 2) if line == lines[doubled])
        with pytest.raises(BatchError) as caught:
            read_results_csv(buffer.getvalue())
        message = f"line {second} is the same row as line {first}: the file was changed"
        assert caught.value.problem == message


def test_rows_that_differ_in_one_part_of_their_key_alone_are_read() -> None:
    """Equal names in two spectra, and a parameter with the name of a derived quantity."""
    run = "AAAAAAAAAAAAAAAAAAAAAAAAAA"
    rows = [
        f"0,a,{run},ok,,,p.area,1.0,,,true,not_estimated,,parameter,4",
        f"0,a,{run},ok,,,p.area,1.0,,,,not_estimated,,derived,4",
        f"0,a,{run},ok,,,p.fwhm,1.0,,,,not_estimated,,derived,4",
        f"1,b,{run},ok,,,p.area,1.0,,,true,not_estimated,,parameter,4",
    ]
    text = "\n".join([",".join(RESULTS_CSV_COLUMNS), *rows]) + "\n"
    assert len(read_results_csv(text)) == 4


def test_a_vary_cell_that_is_neither_true_false_nor_empty_names_the_cell_and_the_line() -> None:
    text = (
        ",".join(RESULTS_CSV_COLUMNS)
        + "\n0,a,AAAAAAAAAAAAAAAAAAAAAAAAAA,ok,,,n,1.0,,,yes,,,parameter,1\n"
    )
    with pytest.raises(BatchError, match=r"line 2 .*vary must be true, false or empty"):
        read_results_csv(text)


DECLARED: Final = DeclaredSubtraction(method="shirley", program="Athena", version="0.9.26")


@pytest.mark.parametrize("executor", [InlineExecutor(), LocalPoolExecutor(workers=2)], ids=str)
def test_a_declared_subtraction_stays_with_its_item_and_reaches_the_report(
    executor: Executor,
) -> None:
    """Only the first item declares one; its numbers are those of the item without it."""
    plain = items(2)
    marked = plain[0].data.model_copy(update={"static_subtraction": DECLARED})
    batch = (plain[0].model_copy(update={"data": marked}), plain[1])
    results = [row.result for row in run_batch(batch, template(), executor=executor).rows]
    first, second = results
    assert first is not None
    assert second is not None
    assert first.request.data == marked
    assert second.request.data.static_subtraction is None
    unmarked = run_batch(plain, template()).rows[0].result
    assert unmarked is not None
    assert first.outcome == unmarked.outcome
    assert first.sigmas == unmarked.sigmas

    flag = static_subtraction_flag(first.request.model, first.request.data.static_subtraction)
    report = build_report(first, title="t", static_subtraction=flag)
    assert "Athena" in str(report)


def _six_decimals(item: BatchItem) -> BatchItem:
    """Round the values, because the last digit of `np.exp` depends on the processor.

    Args:
        item (BatchItem): The item.

    Returns:
        BatchItem: The item with values of six decimals.
    """
    y = tuple(round(value, 6) for value in item.data.y)
    return item.model_copy(update={"data": item.data.model_copy(update={"y": y})})


def test_an_item_without_a_declared_subtraction_keeps_its_bytes() -> None:
    """The size and digest are those of the shard before an item could carry a declaration."""
    batch = tuple(_six_decimals(item) for item in (*items(2), masked_item("masked")))
    work = tuple(
        work_item(place, item.label, f"01J{place:023d}", 0, item.data)
        for place, item in enumerate(batch)
    )
    shard = Shard(models=(template(),), items=work, tau=1e-3)
    data = shard.model_dump_json().encode("utf-8")
    assert len(data) == 4270
    assert shard_digest(data) == (
        "sha256:8e362091c5f154007a099bddf4a9c911848e3f8251a4eac6054119ade30c7100"
    )
    assert batch_key(batch, template()) == (
        "sha256:5b4f1a92d2ee589c1411390b26be19756b524e2d289ae6bd6c8703b7fdd7e14a"
    )
    assert Shard.model_validate_json(data).items[0] == work[0]
