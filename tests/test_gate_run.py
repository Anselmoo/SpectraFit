"""The orchestration of the coverage gate: chunks, rows, texts, defaults and the verdict.

`tests/test_coverage_gate.py` checks the numbers the gate reports. This file pins the glue
around them, one observable fact per test, so that a changed boundary, default, text or
argument shows up here:

- `run_gate`: the argument check (``n`` and ``workers`` each below 1), the default case and row
  lists, the chunking of replicates for one or more workers, and the verdict from the
  completeness gaps and the deciding criteria;
- `_run_job`: the replicate range, the base seed, skipped scaled rows, the endpoint chi2 excess
  of bands cases, the reference refit and the delta of the conditional case, and the record of
  a raise with its log line;
- `_judge`: the ``no_exception`` criterion;
- the small helpers `_diagonal_sigmas`, `_adapt`, `_chi2_excess`, `_judged`, `_signals_of`,
  `completeness_gaps` and the strict pairing in `t0_current`.

Where a fact cannot be reached through the public result, the test replaces one module-level
seam (`_run_job`, `ProcessPoolExecutor`, `_variance`, `completeness_gaps`, `_diagonal_sigmas`)
with a recording stand-in; the fits themselves are always real `fit_spectrum` fits.
"""

import logging
import statistics
from collections.abc import Callable, Iterable, Iterator, Sequence
from multiprocessing.context import BaseContext
from typing import ClassVar, Final, NoReturn, Self, cast

import pytest

from spectrafit.fitting import FitRequest, FitResult, TrfSettings, fit_spectrum
from spectrafit.project.uncertainty import Covariance
from spectrafit.synthetic import BASE_SEED, SyntheticSignal, generate
from spectrafit.synthetic import gate as gate_module
from spectrafit.synthetic.gate import (
    CASES,
    GATE_LEVELS,
    METHOD_T0_CURRENT,
    CaseName,
    FitFunction,
    GateCase,
    GateError,
    GateIntervalEstimate,
    MethodOutput,
    MethodRow,
    RaisedCount,
    Scaling,
    _adapt,
    _chi2_excess,
    _diagonal_sigmas,
    _Job,
    _judge,
    _judged,
    _Record,
    _run_job,
    _signals_of,
    case_request,
    case_spec,
    completeness_gaps,
    fit_one,
    run_gate,
    t0_current,
)

ABSOLUTE: Final = MethodRow(method_id=METHOD_T0_CURRENT, scaling="absolute")
SCALED: Final = MethodRow(method_id=METHOD_T0_CURRENT, scaling="scaled")
LOGGER_NAME: Final = "spectrafit.synthetic.gate"
ALL_CASES: Final[tuple[CaseName, ...]] = tuple(c.name for c in CASES)


def _case(name: CaseName) -> GateCase:
    """Return one case.

    Args:
        name (CaseName): The case id.

    Returns:
        GateCase: The case from `CASES`.
    """
    return next(c for c in CASES if c.name == name)


def _raising(request: FitRequest) -> NoReturn:
    """Fail like a broken engine; the fit seam for rows that must be counted as raised.

    Args:
        request (FitRequest): Ignored.

    Raises:
        RuntimeError: Always.
    """
    del request
    message = "planted"
    raise RuntimeError(message)


def _recording_fit() -> tuple[FitFunction, list[FitRequest], list[FitResult]]:
    """Build a fit seam that runs the real fit and remembers every request and result.

    Returns:
        tuple[FitFunction, list[FitRequest], list[FitResult]]: The seam, the requests it saw
            and the results it gave, both in call order.
    """
    requests: list[FitRequest] = []
    results: list[FitResult] = []

    def fit(request: FitRequest) -> FitResult:
        requests.append(request)
        result = fit_one(request)
        results.append(result)
        return result

    return fit, requests, results


def _expected_excess(signal: SyntheticSignal, rss: float, scaling: Scaling) -> float:
    """Recompute chi2 of the endpoint minus chi2 of the truth without the gate's helpers.

    Args:
        signal (SyntheticSignal): The data with its clean curve and true sigma.
        rss (float): The engine's residual sum of squares.
        scaling (Scaling): The row's scaling.

    Returns:
        float: ``rss / divisor - sum(((y - clean) / sigma)^2)``; the divisor is the squared
            mean sigma for a scaled row and 1 for an absolute one.
    """
    chi2_truth = sum(
        ((y - c) / s) ** 2
        for y, c, s in zip(signal.values, signal.clean, signal.sigma, strict=True)
    )
    divisor = statistics.fmean(signal.sigma) ** 2 if scaling == "scaled" else 1.0
    return rss / divisor - chi2_truth


def _output(*signals: str) -> MethodOutput:
    """Build a method output with empty parameter lists and the given signals.

    Args:
        *signals (str): Signal kinds, already sorted and unique.

    Returns:
        MethodOutput: One empty estimate per gate level.
    """
    return MethodOutput.model_validate(
        {
            "estimates": [
                GateIntervalEstimate(method=METHOD_T0_CURRENT, level=level, parameters=())
                for level in GATE_LEVELS
            ],
            "signals": list(signals),
        }
    )


def _no_gaps(cases: Sequence[GateCase], methods: Sequence[MethodRow]) -> tuple[str, ...]:
    """Stand in for `completeness_gaps` and find nothing missing.

    Args:
        cases (Sequence[GateCase]): Ignored.
        methods (Sequence[MethodRow]): Ignored.

    Returns:
        tuple[str, ...]: No gap.
    """
    del cases, methods
    return ()


def _one_gap(cases: Sequence[GateCase], methods: Sequence[MethodRow]) -> tuple[str, ...]:
    """Stand in for `completeness_gaps` and report one fixed gap.

    Args:
        cases (Sequence[GateCase]): Ignored.
        methods (Sequence[MethodRow]): Ignored.

    Returns:
        tuple[str, ...]: ``("a gap",)``.
    """
    del cases, methods
    return ("a gap",)


@pytest.fixture(scope="module")
def g1_result() -> FitResult:
    return fit_spectrum(case_request("G1", 0, "absolute"))


class _InlinePool:
    """A stand-in for `ProcessPoolExecutor` that runs `map` in this process and remembers itself."""

    created: ClassVar[list["_InlinePool"]] = []

    def __init__(
        self, max_workers: int | None = None, mp_context: BaseContext | None = None
    ) -> None:
        """Remember the worker count and the start context and register this pool.

        Args:
            max_workers (int | None): What the gate asked for.
            mp_context (BaseContext | None): The start-method context the gate passed.
        """
        self.max_workers = max_workers
        self.mp_context = mp_context
        _InlinePool.created.append(self)

    def __enter__(self) -> Self:
        """Enter the pool.

        Returns:
            Self: This pool.
        """
        return self

    def __exit__(self, *exc: object) -> None:
        """Leave the pool; nothing to release.

        Args:
            *exc (object): The exception triple, unused.
        """
        del exc

    def map(
        self,
        fn: Callable[[_Job], tuple[_Record, ...]],
        iterable: Iterable[_Job],
    ) -> Iterator[tuple[_Record, ...]]:
        """Apply ``fn`` to every job here, in order.

        Args:
            fn (Callable[[_Job], tuple[_Record, ...]]): The runner.
            iterable (Iterable[_Job]): The jobs.

        Returns:
            Iterator[tuple[_Record, ...]]: One chunk of records per job.
        """
        return iter([fn(job) for job in iterable])


@pytest.fixture
def inline_pool(monkeypatch: pytest.MonkeyPatch) -> list[_InlinePool]:
    """Replace the process pool of the gate by `_InlinePool`.

    Args:
        monkeypatch (pytest.MonkeyPatch): The pytest fixture.

    Returns:
        list[_InlinePool]: The pools the gate created, in order.
    """
    _InlinePool.created = []
    monkeypatch.setattr(gate_module, "ProcessPoolExecutor", _InlinePool)
    return _InlinePool.created


def _record_jobs(monkeypatch: pytest.MonkeyPatch) -> list[_Job]:
    """Make `run_gate` hand every chunk through a recorder before it runs.

    Args:
        monkeypatch (pytest.MonkeyPatch): The pytest fixture.

    Returns:
        list[_Job]: The chunks, in the order they were run.
    """
    jobs: list[_Job] = []

    def recorder(job: _Job, fit: FitFunction) -> tuple[_Record, ...]:
        jobs.append(job)
        return _run_job(job, fit)

    monkeypatch.setattr(gate_module, "_run_job", recorder)
    return jobs


def test_diagonal_sigmas_are_square_roots_and_none_where_unusable() -> None:
    covariance = Covariance(
        names=("a", "b", "c"),
        matrix=((4.0, None, None), (None, 0.0, None), (None, None, None)),
    )
    assert _diagonal_sigmas(covariance, ["a", "b", "c", "missing"]) == [2.0, None, None, None]
    assert _diagonal_sigmas(None, ["a", "b"]) == [None, None]
    assert _diagonal_sigmas(None, []) == []


def test_t0_current_pairs_parameters_and_sigmas_strictly(
    monkeypatch: pytest.MonkeyPatch, g1_result: FitResult
) -> None:
    def short(covariance: Covariance | None, names: Sequence[str]) -> list[float | None]:
        del covariance, names
        return [1.0]

    monkeypatch.setattr(gate_module, "_diagonal_sigmas", short)
    with pytest.raises(ValueError, match="zip"):
        t0_current(g1_result)


def test_completeness_does_not_demand_a_scaled_case_for_an_absolute_row() -> None:
    only_unscaled = tuple(c for c in CASES if c.name in {"G5", "G6"})
    assert not _case("G5").scaled_applicable
    assert not _case("G6").scaled_applicable
    gaps = completeness_gaps(only_unscaled, (ABSOLUTE,))
    assert gaps
    assert not [gap for gap in gaps if gap.startswith("method row")]
    scaled_gaps = completeness_gaps(only_unscaled, (SCALED,))
    assert f"method row {SCALED.key} has no bands case" in scaled_gaps


def test_judged_keeps_only_endpoints_strictly_above_the_condition() -> None:
    d4 = _case("D4")
    assert d4.conditional_dchi2 == 1.0
    deltas = (1.0, 1.5, None, 0.5, 1.0000001)
    records = [
        _Record(case="D4", row=ABSOLUTE, replicate=i, delta_chi2=delta)
        for i, delta in enumerate(deltas)
    ]
    assert [r.replicate for r in _judged(d4, records)] == [1, 4]
    unconditional = _case("D1")
    assert unconditional.conditional_dchi2 is None
    assert _judged(unconditional, records) == records


def test_signals_of_gives_an_empty_tuple_for_a_raised_replicate() -> None:
    records = [
        _Record(case="D1", row=ABSOLUTE, replicate=0, exception_type="RuntimeError"),
        _Record(case="D1", row=ABSOLUTE, replicate=1, output=_output("no_sigma")),
        _Record(case="D1", row=ABSOLUTE, replicate=2, output=_output()),
    ]
    assert _signals_of(records) == [(), ("no_sigma",), ()]


def test_adapt_applies_t0_current(g1_result: FitResult) -> None:
    assert _adapt(ABSOLUTE, g1_result) == t0_current(g1_result)


@pytest.mark.parametrize("scaling", ["absolute", "scaled"])
def test_chi2_excess_divides_by_the_noise_variance_only_on_the_scaled_row(
    scaling: Scaling,
) -> None:
    signal = generate(case_spec("G3", 0))
    assert statistics.fmean(signal.sigma) ** 2 == pytest.approx(0.25)
    result = fit_spectrum(case_request("G3", 0, scaling))
    assert result.outcome.rss > 0.0
    got = _chi2_excess(signal, result, scaling)
    assert got == pytest.approx(
        _expected_excess(signal, result.outcome.rss, scaling), rel=1e-9, abs=1e-9
    )


def test_run_job_runs_the_replicates_from_start_to_stop_with_the_base_seed() -> None:
    seed = BASE_SEED + 1
    fit, requests, _ = _recording_fit()
    job = _Job(case="G1", start=2, stop=4, base_seed=seed, methods=(ABSOLUTE,))
    records = _run_job(job, fit)
    assert [(r.case, r.row, r.replicate) for r in records] == [
        ("G1", ABSOLUTE, 2),
        ("G1", ABSOLUTE, 3),
    ]
    assert requests == [
        case_request("G1", 2, "absolute", base_seed=seed),
        case_request("G1", 3, "absolute", base_seed=seed),
    ]
    assert requests[0] != case_request("G1", 2, "absolute")


def test_run_job_skips_the_scaled_row_of_a_case_without_one_and_goes_on() -> None:
    assert not _case("G5").scaled_applicable
    fit, requests, _ = _recording_fit()
    job = _Job(case="G5", start=0, stop=2, base_seed=BASE_SEED, methods=(SCALED, ABSOLUTE))
    records = _run_job(job, fit)
    assert [(r.replicate, r.row) for r in records] == [(0, ABSOLUTE), (1, ABSOLUTE)]
    assert [r.data.sigma is not None for r in requests] == [True, True]


def test_run_job_gives_a_bands_record_its_chi2_excess_and_no_delta() -> None:
    assert _case("G2").regime == "bands"
    fit, _, results = _recording_fit()
    job = _Job(case="G2", start=0, stop=2, base_seed=BASE_SEED, methods=(ABSOLUTE, SCALED))
    records = _run_job(job, fit)
    assert len(records) == len(results) == 4
    for record, result in zip(records, results, strict=True):
        signal = generate(case_spec("G2", record.replicate))
        assert record.delta_chi2 is None
        assert record.chi2_excess is not None
        assert record.chi2_excess == pytest.approx(
            _expected_excess(signal, result.outcome.rss, record.row.scaling), rel=1e-9, abs=1e-9
        )
        assert record.output == t0_current(result)


def test_run_job_refits_the_truth_for_a_conditional_case_and_scales_the_delta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def four(signal: SyntheticSignal) -> float:
        del signal
        return 4.0

    monkeypatch.setattr(gate_module, "_variance", four)
    assert _case("D4").regime == "warn"
    fit, requests, results = _recording_fit()
    job = _Job(case="D4", start=0, stop=1, base_seed=BASE_SEED, methods=(ABSOLUTE, SCALED))
    records = _run_job(job, fit)
    assert len(records) == 2
    assert len(requests) == len(results) == 4
    truth = case_spec("D4", 0).model
    for index, record in enumerate(records):
        scaling = record.row.scaling
        start, reference = requests[2 * index], requests[2 * index + 1]
        assert reference == start.model_copy(update={"model": truth, "settings": TrfSettings()})
        assert (reference.data.sigma is None) == (scaling == "scaled")
        divisor = 4.0 if scaling == "scaled" else 1.0
        gap = results[2 * index].outcome.rss - results[2 * index + 1].outcome.rss
        assert gap != 0.0
        assert record.chi2_excess is None
        assert record.delta_chi2 == pytest.approx(gap / divisor, rel=1e-12)


def test_run_job_counts_a_raise_for_every_row_and_replicate() -> None:
    job = _Job(case="G1", start=0, stop=2, base_seed=BASE_SEED, methods=(ABSOLUTE, SCALED))
    records = _run_job(job, _raising)
    assert [(r.replicate, r.row.scaling, r.exception_type, r.output) for r in records] == [
        (0, "absolute", "RuntimeError", None),
        (0, "scaled", "RuntimeError", None),
        (1, "absolute", "RuntimeError", None),
        (1, "scaled", "RuntimeError", None),
    ]


def test_run_job_logs_each_raise_at_info(caplog: pytest.LogCaptureFixture) -> None:
    job = _Job(case="G1", start=2, stop=3, base_seed=BASE_SEED, methods=(ABSOLUTE,))
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        _run_job(job, _raising)
    raised = [r for r in caplog.records if r.name == LOGGER_NAME]
    assert [r.levelno for r in raised] == [logging.INFO]
    assert [r.getMessage() for r in raised] == ["t0_current/absolute G1 replicate 2 raised planted"]


def test_judge_counts_raised_replicates_in_the_no_exception_criterion() -> None:
    records = [
        _Record(case="D1", row=ABSOLUTE, replicate=i, exception_type="RuntimeError")
        for i in range(3)
    ]
    judged = _judge(_case("D1"), ABSOLUTE, records)
    (criterion,) = [c for c in judged.criteria if c.criterion == "no_exception"]
    assert criterion.method_row == ABSOLUTE.key
    assert criterion.case == "D1"
    assert criterion.parameter == "*"
    assert criterion.kind is None
    assert criterion.value == 3.0
    assert criterion.count == 3
    assert criterion.n == 3
    assert criterion.bound == "== 0"
    assert not criterion.passed
    assert judged.raised == RaisedCount(
        method_row=ABSOLUTE.key, case="D1", count=3, exception_types=("RuntimeError",)
    )


def test_judge_passes_no_exception_with_value_and_count_zero() -> None:
    judged = _judge(_case("D1"), SCALED, [])
    (criterion,) = [c for c in judged.criteria if c.criterion == "no_exception"]
    assert criterion.value == 0.0
    assert criterion.count == 0
    assert criterion.n == 0
    assert criterion.bound == "== 0"
    assert criterion.passed
    assert judged.raised is None


@pytest.mark.parametrize(("n", "workers"), [(0, 1), (1, 0), (-2, 1), (4, -1)])
def test_run_gate_refuses_n_or_workers_below_one(n: int, workers: int) -> None:
    with pytest.raises(GateError) as caught:
        run_gate(n, cases=("G1",), methods=(), workers=workers)
    assert caught.value.problem == f"n = {n} and workers = {workers} must both be at least 1"
    assert caught.value.next_step == "pass n >= 1 and workers >= 1"


def test_run_gate_refuses_an_unknown_case_name_and_names_the_known_ones() -> None:
    unknown = cast("Sequence[CaseName]", ("G1", "nope"))
    with pytest.raises(GateError) as caught:
        run_gate(1, cases=unknown, methods=(), fit=_raising)
    assert caught.value.problem == "unknown case 'nope'"
    assert caught.value.next_step == f"use one of {', '.join(sorted(ALL_CASES))}"


def test_run_gate_without_cases_runs_every_case_and_fails_when_no_row_runs() -> None:
    """Without rows no sigma method is tested: that is a gap for each one with code."""
    gate = run_gate(1, methods=())
    assert gate.n == 1
    assert gate.base_seed == BASE_SEED
    assert gate.criteria == ()
    assert gate.completeness_gaps == completeness_gaps(CASES, ())
    assert {
        "sigma method t0_covariance has no row",
        "sigma method t1_profile_likelihood has no row",
    } <= set(gate.completeness_gaps)
    assert gate.cases == CASES
    assert gate.release_verdict == "failed"


def test_run_gate_without_methods_runs_every_default_row_where_it_applies() -> None:
    gate = run_gate(1, fit=_raising)
    keys = {(c.case, c.method_row) for c in gate.criteria}
    expected: set[tuple[str, str]] = {
        (case.name, f"{METHOD_T0_CURRENT}/{scaling}")
        for case in CASES
        for scaling in ("absolute", "scaled")
        if case.name != "D9" and (scaling == "absolute" or case.scaled_applicable)
    }
    expected |= {
        (name, f"t1_profile_likelihood/{s}")
        for name in ("T1", "D9")
        for s in ("absolute", "scaled")
    }
    expected |= {(name, "t0_sandwich/scaled") for name in ("G1", "G5", "G6", "H1", "H2")}
    assert keys == expected
    assert {r.case for r in gate.raised} == set(ALL_CASES)
    assert gate.release_verdict == "failed"


def test_run_gate_fails_on_completeness_gaps_without_any_criterion() -> None:
    gate = run_gate(1, cases=("D2",), methods=())
    assert gate.criteria == ()
    assert gate.completeness_gaps
    assert gate.completeness_gaps == completeness_gaps((_case("D2"),), ())
    assert any(gap.startswith("component kind") for gap in gate.completeness_gaps)
    assert gate.release_verdict == "failed"


def test_run_gate_asks_completeness_of_the_chosen_cases_and_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The gap seam of the verdict tests is fed what the run chose, in its order."""
    asked: list[tuple[tuple[str, ...], tuple[MethodRow, ...]]] = []

    def recorder(cases: Sequence[GateCase], methods: Sequence[MethodRow]) -> tuple[str, ...]:
        asked.append((tuple(c.name for c in cases), tuple(methods)))
        return ()

    monkeypatch.setattr(gate_module, "completeness_gaps", recorder)
    run_gate(1, cases=("D2", "G1"), methods=(SCALED, ABSOLUTE), fit=_raising)
    assert asked == [(("D2", "G1"), (SCALED, ABSOLUTE))]


def test_run_gate_passes_when_every_deciding_criterion_passes_and_there_is_no_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gate_module, "completeness_gaps", _no_gaps)
    gate = run_gate(3, cases=("D2",), methods=(ABSOLUTE,))
    assert gate.criteria
    assert all(c.passed and not c.diagnostic for c in gate.criteria)
    assert gate.completeness_gaps == ()
    assert gate.release_verdict == "passed"


def test_run_gate_fails_on_one_failed_deciding_criterion_without_a_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gate_module, "completeness_gaps", _no_gaps)
    gate = run_gate(3, cases=("D2",), methods=(ABSOLUTE,), fit=_raising)
    assert gate.completeness_gaps == ()
    assert "no_exception" in {c.criterion for c in gate.misses}
    assert gate.release_verdict == "failed"


def test_run_gate_reports_the_gaps_it_found_and_fails_on_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gate_module, "completeness_gaps", _one_gap)
    gate = run_gate(3, cases=("D2",), methods=(ABSOLUTE,))
    assert all(c.passed for c in gate.criteria)
    assert gate.completeness_gaps == ("a gap",)
    assert gate.release_verdict == "failed"


@pytest.mark.parametrize(
    ("n", "workers", "chunks"),
    [
        (10, 1, [(0, 10)]),
        (10, 2, [(0, 2), (2, 4), (4, 6), (6, 8), (8, 10)]),
        (3, 2, [(0, 1), (1, 2), (2, 3)]),
        (20, 3, [(i, i + 2) for i in range(0, 20, 2)]),
        (30, 2, [(0, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 28), (28, 30)]),
    ],
)
def test_run_gate_splits_replicates_into_chunks_by_workers(
    monkeypatch: pytest.MonkeyPatch,
    inline_pool: list[_InlinePool],
    n: int,
    workers: int,
    chunks: list[tuple[int, int]],
) -> None:
    jobs = _record_jobs(monkeypatch)
    gate = run_gate(n, cases=("G1",), methods=(), workers=workers)
    assert gate.n == n
    assert [(job.case, job.start, job.stop) for job in jobs] == [("G1", a, b) for a, b in chunks]
    assert {(job.base_seed, job.methods) for job in jobs} == {(BASE_SEED, ())}
    if workers == 1:
        assert inline_pool == []
    else:
        assert [pool.max_workers for pool in inline_pool] == [workers]


def test_the_gate_pool_starts_its_workers_by_spawn_not_fork(
    inline_pool: list[_InlinePool],
) -> None:
    run_gate(2, cases=("D2",), methods=(ABSOLUTE,), workers=2)
    (pool,) = inline_pool
    assert pool.mp_context is not None
    assert pool.mp_context.get_start_method() == "spawn"


def test_run_gate_chunks_every_case_in_the_order_given(
    monkeypatch: pytest.MonkeyPatch, inline_pool: list[_InlinePool]
) -> None:
    jobs = _record_jobs(monkeypatch)
    run_gate(4, cases=("D2", "G1"), methods=(SCALED,), base_seed=7, workers=2, fit=_raising)
    assert [(job.case, job.start, job.stop) for job in jobs] == [
        ("D2", 0, 1),
        ("D2", 1, 2),
        ("D2", 2, 3),
        ("D2", 3, 4),
        ("G1", 0, 1),
        ("G1", 1, 2),
        ("G1", 2, 3),
        ("G1", 3, 4),
    ]
    assert {(job.base_seed, job.methods) for job in jobs} == {(7, (SCALED,))}
    assert len(inline_pool) == 1


def test_run_gate_result_does_not_depend_on_the_chunking(
    inline_pool: list[_InlinePool],
) -> None:
    serial = run_gate(5, cases=("D2",), methods=(ABSOLUTE,), workers=1)
    chunked = run_gate(5, cases=("D2",), methods=(ABSOLUTE,), workers=2)
    assert len(inline_pool) == 1
    assert chunked == serial


def test_run_gate_in_real_worker_processes_equals_the_serial_run() -> None:
    """The real pool pickles the jobs and runs them in other processes."""
    serial = run_gate(4, cases=("D2", "G1"), methods=(ABSOLUTE,), workers=1)
    pooled = run_gate(4, cases=("D2", "G1"), methods=(ABSOLUTE,), workers=2)
    assert pooled == serial
