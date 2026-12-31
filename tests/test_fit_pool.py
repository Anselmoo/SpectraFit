"""The executors: inline, local pool, and the equivalence of all three.

The pool tests replace the one launch seam `executors._launch`: a fake runs the worker entry in
this process (`tests.batch_fixtures.in_process_worker`), so what is tested is the parent side,
the argv, the settings, the order, the limit on concurrent workers and what becomes a lost shard.
`test_launch_*` start real processes, but only tiny ones that are not the worker.
"""

import json
import struct
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

import pytest
from pydantic import TypeAdapter, ValidationError
from tests.batch_fixtures import SLURM_TASK_ID, StubEngine, template
from tests.fake_slurm import FakeCluster, master_shard, unfinished_items, worker_launch

from spectrafit.fitting import executors
from spectrafit.fitting._run_directory import MANIFEST_ENV
from spectrafit.fitting._shard import (
    ItemStatus,
    Shard,
    ShardLost,
    ShardResult,
    result_path,
    round_robin,
    split_shard,
)
from spectrafit.fitting.batch import BatchError, ResultsTable, run_batch
from spectrafit.fitting.executors import (
    EXIT_NOT_STARTED,
    EXIT_TIMED_OUT,
    Completed,
    Executor,
    InlineExecutor,
    LocalPoolExecutor,
    SlurmExecutor,
    execute,
    shards_for,
)
from spectrafit.project.identities import spec_key

KEY: Final = spec_key({"kind": "test-batch"})
FAILING: Final = 5
WORKER_ARGV: Final = [sys.executable, "-I", "-m", "spectrafit.fitting._worker"]
HALTING_STATUSES: Final = ("failed", "lost")


type Fingerprint = tuple[int, ItemStatus, tuple[str, ...], tuple[str, ...]]


def _ids(shard: Shard) -> tuple[str, ...]:
    """List the run ids of the items of a shard.

    Args:
        shard (Shard): The shard.

    Returns:
        tuple[str, ...]: The ids, in item order.
    """
    return tuple(item.run_id for item in shard.items)


def _hex(value: float) -> str:
    """Write a float as its 64 bits, so that equality is bitwise.

    Args:
        value (float): The number.

    Returns:
        str: The bits as hex.
    """
    return struct.pack(">d", value).hex()


def _table(done: Sequence[ShardResult | ShardLost], *, halt_on_error: bool) -> list[Fingerprint]:
    """Put the answers of the shards into input order and apply the halt, as the driver does.

    Run ids are left out. A row after the first failed or lost one is ``cancelled`` when halting,
    whatever its shard did; the other rows keep status, reason and every parameter bit.

    Args:
        done (Sequence[ShardResult | ShardLost]): What `execute` returned; all are results.
        halt_on_error (bool): Whether the batch halts on the first failure.

    Returns:
        list[Fingerprint]: Index, status, reason words and parameter bits of each row.
    """
    rows = sorted(
        (row for answer in done if isinstance(answer, ShardResult) for row in answer.rows),
        key=lambda row: row.index,
    )
    stop = next((row.index for row in rows if row.status in HALTING_STATUSES), None)
    table: list[Fingerprint] = []
    for row in rows:
        if halt_on_error and stop is not None and row.index > stop:
            table.append((row.index, "cancelled", (), ()))
            continue
        bits = ()
        if row.result is not None:
            bits = tuple(
                f"{parameter.name}={_hex(parameter.value)}:{parameter.vary}"
                for parameter in row.result.outcome.parameters
            )
        table.append((row.index, row.status, tuple((row.reason or "").split()), bits))
    return table


@pytest.mark.parametrize("halt_on_error", [False, True])
def test_inline_pool_and_slurm_give_the_same_table(
    *, halt_on_error: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    master = master_shard(halt_on_error=halt_on_error)
    inline = execute((master,), InlineExecutor(), engine=None, batch_key=KEY)
    monkeypatch.setattr(executors, "_launch", worker_launch)
    pool = execute(split_shard(master, 2), LocalPoolExecutor(workers=2), engine=None)
    FakeCluster().install(monkeypatch)
    slurm_executor = SlurmExecutor(work_dir=tmp_path / "work", shards=3)
    slurm = execute(split_shard(master, 3), slurm_executor, engine=None, batch_key=KEY)
    assert not [answer for answer in (*inline, *pool, *slurm) if isinstance(answer, ShardLost)]
    expected = _table(inline, halt_on_error=halt_on_error)
    assert _table(pool, halt_on_error=halt_on_error) == expected
    assert _table(slurm, halt_on_error=halt_on_error) == expected
    statuses = [fingerprint[1] for fingerprint in expected]
    assert statuses[FAILING] == "failed"
    assert statuses.count("ok") + statuses.count("warning") == (
        FAILING if halt_on_error else len(statuses) - 1
    )
    assert statuses.count("cancelled") == (len(statuses) - FAILING - 1 if halt_on_error else 0)
    assert all(bits for _, status, _, bits in expected if status in ("ok", "warning"))


def test_inline_runs_in_this_process_with_the_given_engine() -> None:
    shard = master_shard(halt_on_error=False, count=3, failing=1)
    done = execute((shard,), InlineExecutor(), engine=StubEngine(), batch_key=None)
    assert len(done) == 1
    answer = done[0]
    assert isinstance(answer, ShardResult)
    assert [row.status for row in answer.rows] == ["warning", "failed", "warning"]
    assert answer.rows[0].result is not None
    assert answer.rows[0].result.outcome.engine.name == "start-stub"


def test_inline_gives_one_answer_per_shard_in_order() -> None:
    shards = split_shard(master_shard(halt_on_error=False, count=6, failing=4), 3)
    done = execute(shards, InlineExecutor(), engine=None)
    assert [
        [row.index for row in answer.rows] for answer in done if isinstance(answer, ShardResult)
    ] == [[0, 3], [1, 4], [2, 5]]


def test_the_pool_points_each_worker_at_its_shard_in_a_run_directory_that_it_removes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[list[str], str, bytes, float | None]] = []
    manifests: set[Path] = set()
    names: set[str] = set()

    def launch(
        argv: Sequence[str], settings: Mapping[str, str], *, timeout: float | None = None
    ) -> Completed:
        manifest, task = Path(settings[MANIFEST_ENV]), settings[SLURM_TASK_ID]
        shard_name = json.loads(manifest.read_text())["shards"][int(task)]
        seen.append((list(argv), task, (manifest.parent / shard_name).read_bytes(), timeout))
        manifests.add(manifest)
        names.update(settings)
        return worker_launch(argv, settings)

    monkeypatch.setattr(executors, "_launch", launch)
    shards = split_shard(master_shard(halt_on_error=False, count=4, failing=3), 2)
    done = execute(shards, LocalPoolExecutor(workers=2, timeout_seconds=90.0), engine=None)
    assert sorted(seen, key=lambda call: call[1]) == [
        (WORKER_ARGV, str(number), shard.model_dump_json().encode(), 90.0)
        for number, shard in enumerate(shards)
    ]
    assert names == {MANIFEST_ENV, SLURM_TASK_ID}
    (manifest,) = manifests
    assert manifest.is_absolute()
    assert not manifest.parent.exists()
    assert all(isinstance(answer, ShardResult) for answer in done)


def test_the_pool_passes_no_limit_when_none_is_set(monkeypatch: pytest.MonkeyPatch) -> None:
    limits: list[float | None] = []

    def launch(
        argv: Sequence[str], settings: Mapping[str, str], *, timeout: float | None = None
    ) -> Completed:
        limits.append(timeout)
        return worker_launch(argv, settings)

    monkeypatch.setattr(executors, "_launch", launch)
    execute(
        (master_shard(halt_on_error=False, count=2, failing=1),), LocalPoolExecutor(), engine=None
    )
    assert limits == [None]


def test_the_pool_returns_the_answers_in_shard_order_whatever_finishes_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shards = split_shard(master_shard(halt_on_error=False, count=6, failing=5), 3)

    def launch(
        argv: Sequence[str], settings: Mapping[str, str], *, timeout: float | None = None
    ) -> Completed:
        if settings[SLURM_TASK_ID] == "0":
            time.sleep(0.3)  # the first shard finishes last
        return worker_launch(argv, settings, timeout=timeout)

    monkeypatch.setattr(executors, "_launch", launch)
    done = execute(shards, LocalPoolExecutor(workers=3), engine=None)
    assert [
        [row.index for row in answer.rows] for answer in done if isinstance(answer, ShardResult)
    ] == [[0, 3], [1, 4], [2, 5]]


def test_the_pool_runs_at_most_workers_processes_at_a_time_and_uses_all_of_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    barrier = threading.Barrier(2, timeout=30.0)  # two launches must overlap, or the barrier breaks
    lock = threading.Lock()
    running = 0
    most = 0

    def launch(
        argv: Sequence[str], settings: Mapping[str, str], *, timeout: float | None = None
    ) -> Completed:
        nonlocal running, most
        del argv, timeout
        with lock:
            running += 1
            most = max(most, running)
        try:
            barrier.wait()
            time.sleep(0.05)
        finally:
            with lock:
                running -= 1
        del settings
        return Completed(code=0)

    monkeypatch.setattr(executors, "_launch", launch)
    shards = split_shard(master_shard(halt_on_error=False, count=8, failing=7), 4)
    done = execute(shards, LocalPoolExecutor(workers=2), engine=None)
    assert len(done) == 4
    assert most == 2


def test_a_crashed_worker_loses_its_shard_and_no_other(monkeypatch: pytest.MonkeyPatch) -> None:
    shards = split_shard(master_shard(halt_on_error=False, count=6, failing=5), 3)

    def launch(
        argv: Sequence[str], settings: Mapping[str, str], *, timeout: float | None = None
    ) -> Completed:
        if settings[SLURM_TASK_ID] == "1":
            return Completed(code=-9, stderr="Traceback\nfirst\nKilled by the kernel\n\n")
        return worker_launch(argv, settings, timeout=timeout)

    monkeypatch.setattr(executors, "_launch", launch)
    done = execute(shards, LocalPoolExecutor(workers=2), engine=None)
    assert [type(answer) for answer in done] == [ShardResult, ShardLost, ShardResult]
    lost = done[1]
    assert isinstance(lost, ShardLost)
    assert lost.reason == "the worker exited with code -9: 'Killed by the kernel'"
    assert lost.run_ids == _ids(shards[1])


def test_a_worker_that_says_nothing_still_loses_its_shard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(executors, "_launch", lambda *_args, **_kw: Completed(code=3))
    shard = master_shard(halt_on_error=False, count=2, failing=1)
    done = execute((shard,), LocalPoolExecutor(), engine=None)
    assert done == (ShardLost(reason="the worker exited with code 3", run_ids=_ids(shard)),)


def test_the_last_line_of_a_worker_error_is_shortened(monkeypatch: pytest.MonkeyPatch) -> None:
    long_line = "x" * 500
    monkeypatch.setattr(
        executors, "_launch", lambda *_args, **_kw: Completed(code=2, stderr=f"a\n{long_line}\n")
    )
    shard = master_shard(halt_on_error=False, count=2, failing=1)
    (lost,) = execute((shard,), LocalPoolExecutor(), engine=None)
    assert isinstance(lost, ShardLost)
    assert lost.reason.startswith("the worker exited with code 2: 'xxx")
    assert len(lost.reason) < 150
    assert "(500 characters)" in lost.reason


@pytest.mark.parametrize("written", ["", "not json", '{"format": 1, "rows": 5}'])
def test_a_result_file_that_is_not_a_shard_result_loses_the_shard(
    written: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def launch(
        argv: Sequence[str], settings: Mapping[str, str], *, timeout: float | None = None
    ) -> Completed:
        del argv, timeout
        result_path(Path(settings[MANIFEST_ENV]).parent, 0).write_text(written)
        return Completed(code=0)

    monkeypatch.setattr(executors, "_launch", launch)
    shard = master_shard(halt_on_error=False, count=2, failing=1)
    (lost,) = execute((shard,), LocalPoolExecutor(), engine=None)
    assert isinstance(lost, ShardLost)
    assert lost.reason.startswith("result-0.json is not a shard result: ")


def test_a_worker_that_stopped_in_order_without_a_result_loses_its_shard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(executors, "_launch", lambda *_args, **_kw: Completed(code=0))
    shard = master_shard(halt_on_error=False, count=2, failing=1)
    done = execute((shard,), LocalPoolExecutor(), engine=None)
    assert done == (
        ShardLost(
            reason="result-0.json was not written: the worker did not finish", run_ids=_ids(shard)
        ),
    )


def test_a_temporary_directory_that_cannot_be_made_loses_every_shard_without_its_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(executors.tempfile, "tempdir", str(tmp_path / "missing"))
    shards = split_shard(master_shard(halt_on_error=False, count=4, failing=1), 2)
    done = execute(shards, LocalPoolExecutor(), engine=None)
    assert [type(answer) for answer in done] == [ShardLost, ShardLost]
    for answer, shard in zip(done, shards, strict=True):
        assert isinstance(answer, ShardLost)
        assert answer.reason.startswith("the temporary run directory cannot be written: ")
        assert str(tmp_path) not in answer.reason
        assert answer.run_ids == _ids(shard)


def test_a_worker_stopped_at_its_limit_loses_its_shard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        executors,
        "_launch",
        lambda *_args, **_kw: Completed(code=EXIT_TIMED_OUT, timed_out=True),
    )
    shard = master_shard(halt_on_error=False, count=2, failing=1)
    done = execute((shard,), LocalPoolExecutor(timeout_seconds=1.0), engine=None)
    assert done == (
        ShardLost(reason="the worker was stopped at its time limit", run_ids=_ids(shard)),
    )


def test_a_worker_that_cannot_be_started_loses_its_shard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        executors,
        "_launch",
        lambda *_args, **_kw: Completed(code=EXIT_NOT_STARTED, stderr="No such file or directory"),
    )
    shard = master_shard(halt_on_error=False, count=2, failing=1)
    done = execute((shard,), LocalPoolExecutor(), engine=None)
    assert done == (
        ShardLost(
            reason="the worker exited with code 127: 'No such file or directory'",
            run_ids=_ids(shard),
        ),
    )


def test_launch_adds_the_settings_gives_no_input_and_returns_the_code_and_both_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SF_TEST_KEPT", "kept")
    program = (
        "import os, sys; "
        "sys.stdout.write(os.environ['SF_TEST_KEPT'] + os.environ['SF_TEST_ADDED'] "
        "+ repr(sys.stdin.read())); sys.stderr.write('oops'); sys.exit(3)"
    )
    argv = [sys.executable, "-I", "-c", program]
    done = executors._launch(argv, {"SF_TEST_ADDED": "added"}, timeout=60.0)  # noqa: SLF001  # the seam under test
    assert done == Completed(code=3, stdout="keptadded''", stderr="oops")


def test_launch_kills_a_process_at_its_limit() -> None:
    program = "import time; time.sleep(60)"
    started = time.monotonic()
    done = executors._launch([sys.executable, "-I", "-c", program], {}, timeout=0.2)  # noqa: SLF001  # the seam under test
    assert done == Completed(code=EXIT_TIMED_OUT, timed_out=True)
    assert time.monotonic() - started < 30.0


def test_launch_reports_a_program_that_cannot_be_started(tmp_path: Path) -> None:
    done = executors._launch([str(tmp_path / "missing-program")], {})  # noqa: SLF001  # the seam under test
    assert done.code == EXIT_NOT_STARTED
    assert done.stdout == ""
    assert "No such file" in done.stderr
    assert str(tmp_path) not in done.stderr


def test_the_executors_are_a_union_told_apart_by_kind(tmp_path: Path) -> None:
    adapter: TypeAdapter[Executor] = TypeAdapter(Executor)
    assert adapter.validate_python({"kind": "inline"}) == InlineExecutor()
    assert adapter.validate_python({"kind": "local_pool", "workers": 3}) == LocalPoolExecutor(
        workers=3
    )
    slurm = SlurmExecutor(work_dir=tmp_path, shards=4, directives=("--time=00:10:00",))
    assert adapter.validate_json(slurm.model_dump_json()) == slurm
    assert LocalPoolExecutor().workers == 2
    assert LocalPoolExecutor().timeout_seconds is None
    for bad in (
        {"kind": "threads"},
        {"kind": "local_pool", "workers": 0},
        {"kind": "local_pool", "timeout_seconds": 0},
        {"kind": "inline", "workers": 2},
        {"kind": "slurm", "shards": 2},
    ):
        with pytest.raises(ValidationError):
            adapter.validate_python(bad)


def test_executors_are_frozen() -> None:
    pool = LocalPoolExecutor()
    with pytest.raises(ValidationError):
        pool.workers = 5


def test_shards_for_gives_the_shards_each_executor_runs(tmp_path: Path) -> None:
    master = master_shard(halt_on_error=False)
    assert shards_for(master, InlineExecutor()) == (master,)
    pool = shards_for(master, LocalPoolExecutor(workers=5))
    assert pool == split_shard(master, 5)
    assert [[item.index for item in shard.items] for shard in pool] == [
        list(group) for group in round_robin(12, 5)
    ]
    slurm = shards_for(master, SlurmExecutor(work_dir=tmp_path, shards=3))
    assert slurm == split_shard(master, 3)
    assert len(shards_for(master, LocalPoolExecutor(workers=50))) == 12  # no empty shard


def _bits_of(table: ResultsTable) -> list[tuple[str, ...]]:
    """List every parameter value of a table as its bits, with its row index and status.

    Args:
        table (ResultsTable): The table.

    Returns:
        list[tuple[str, ...]]: One entry per row.
    """
    return [
        (
            str(row.index),
            row.status,
            *(
                f"{parameter.name}={_hex(parameter.value)}:{_hex(parameter.engine_sigma or 0.0)}"
                for parameter in (row.result.outcome.parameters if row.result else ())
            ),
        )
        for row in table.rows
    ]


def _without_ids(table: ResultsTable) -> tuple[object, ...]:
    """Take the run ids and the executor out of a table, to compare two runs.

    Args:
        table (ResultsTable): The table.

    Returns:
        tuple[object, ...]: What must be equal whatever the executor: the settings and the rows.
    """
    rows = tuple(row.model_copy(update={"run_id": "-"}) for row in table.rows)
    return (table.batch_key, table.template, table.settings, table.halt_on_error, rows)


@pytest.mark.parametrize("halt_on_error", [False, True])
def test_run_batch_gives_the_same_table_with_every_executor(
    *, halt_on_error: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    batch = unfinished_items()
    inline = run_batch(batch, template(), halt_on_error=halt_on_error)
    monkeypatch.setattr(executors, "_launch", worker_launch)
    pool_executor = LocalPoolExecutor(workers=2)
    pool = run_batch(batch, template(), halt_on_error=halt_on_error, executor=pool_executor)
    FakeCluster().install(monkeypatch)
    slurm_executor = SlurmExecutor(work_dir=tmp_path / "work", shards=3)
    slurm = run_batch(batch, template(), halt_on_error=halt_on_error, executor=slurm_executor)
    assert (inline.executor, pool.executor, slurm.executor) == (
        InlineExecutor(),
        pool_executor,
        slurm_executor,
    )
    assert _without_ids(pool) == _without_ids(inline)
    assert _without_ids(slurm) == _without_ids(inline)
    assert _bits_of(pool) == _bits_of(inline)
    assert _bits_of(slurm) == _bits_of(inline)
    counts = inline.counts()
    assert counts.failed == 1
    assert counts.lost == 0
    assert counts.cancelled == (12 - 5 - 1 if halt_on_error else 0)
    assert len({row.run_id for row in (*inline.rows, *pool.rows, *slurm.rows)}) == 36


@pytest.mark.parametrize(
    "executor", [InlineExecutor(), LocalPoolExecutor(workers=2)], ids=["inline", "pool"]
)
@pytest.mark.parametrize(
    ("failing", "statuses"),
    [
        (0, ["failed", *["cancelled"] * 5]),
        (5, [*["ok"] * 5, "failed"]),
    ],
    ids=["first", "last"],
)
def test_halt_on_error_at_an_end_of_the_batch_cancels_all_or_none_of_the_rest(
    executor: Executor,
    failing: int,
    statuses: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failure at item 0 cancels every later row; one at the last item cancels none."""
    monkeypatch.setattr(executors, "_launch", worker_launch)
    batch = unfinished_items(6, failing)
    table = run_batch(batch, template(), halt_on_error=True, executor=executor)
    assert [row.index for row in table.rows] == list(range(6))
    got = ["ok" if row.status == "warning" else row.status for row in table.rows]
    assert got == statuses
    unfitted = [row for row in table.rows if row.status in {"failed", "cancelled"}]
    assert all(row.result is None and row.reason for row in unfitted)


@pytest.mark.parametrize(
    "executor", [LocalPoolExecutor(workers=2), SlurmExecutor(work_dir=Path("work"), shards=2)]
)
def test_an_engine_is_refused_with_a_pool_or_slurm_executor(executor: Executor) -> None:
    with pytest.raises(BatchError) as caught:
        run_batch(unfinished_items(3, 1), template(), engine=StubEngine(), executor=executor)
    assert caught.value.problem == f"an engine cannot be used with the {executor.kind} executor"
    assert "run inline" in caught.value.next_step
    assert not Path("work").exists()


def test_an_engine_is_used_by_the_inline_executor_and_a_dry_run_ignores_the_executor() -> None:
    table = run_batch(unfinished_items(3, 1), template(), engine=StubEngine())
    assert table.executor == InlineExecutor()
    assert table.counts().warning == 2
    plan = run_batch(
        unfinished_items(3, 1),
        template(),
        engine=StubEngine(),
        executor=LocalPoolExecutor(),
        dry_run=True,
    )
    assert plan.batch_key == table.batch_key


def test_a_pool_that_loses_a_shard_gives_lost_rows_with_fresh_run_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def launch(
        argv: Sequence[str], settings: Mapping[str, str], *, timeout: float | None = None
    ) -> Completed:
        if settings[SLURM_TASK_ID] == "1":
            return Completed(code=-9, stderr="killed")
        return worker_launch(argv, settings, timeout=timeout)

    monkeypatch.setattr(executors, "_launch", launch)
    table = run_batch(unfinished_items(6, 5), template(), executor=LocalPoolExecutor(workers=3))
    # the white noise of replicate 3 is one of the few that count as correlated (p = 1e-4)
    assert [row.status for row in table.rows] == ["ok", "lost", "ok", "warning", "lost", "failed"]
    assert table.rows[1].reason == "the worker exited with code -9: 'killed'"
    assert len({row.run_id for row in table.rows}) == 6
