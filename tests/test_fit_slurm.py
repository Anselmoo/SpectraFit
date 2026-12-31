"""The Slurm executor: work files, submission, waiting and restart.

Most tests replace the launch seam by `tests.fake_slurm.FakeCluster`, which plays ``sbatch``,
``squeue`` and the worker in this process, so the parent-side logic is covered without a
process. `test_slurm_restart_with_fake_binaries_on_path` is the one test with real
executables: fake ``sbatch`` and ``squeue`` scripts on the PATH and the real worker as a
process (it is the only test of this file that starts one).
"""

import json
import os
import shlex
import stat
import sys
from collections.abc import Callable, Mapping, Sequence
from importlib import metadata
from pathlib import Path
from typing import Final

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import JsonValue, ValidationError
from tests.batch_fixtures import items, template
from tests.fake_slurm import (
    JOB_ID,
    FakeCluster,
    install_fake_slurm,
    master_shard,
    script_command,
    unfinished_items,
)

from spectrafit.fitting import executors
from spectrafit.fitting._shard import (
    ResultFile,
    Shard,
    ShardLost,
    ShardResult,
    result_path,
    round_robin,
    shard_digest,
    shard_path,
    split_shard,
)
from spectrafit.fitting.batch import ResultsTable, run_batch
from spectrafit.fitting.executors import (
    Completed,
    InlineExecutor,
    LocalPoolExecutor,
    SlurmError,
    SlurmExecutor,
    execute,
)
from spectrafit.project.identities import new_run_id, spec_key

KEY: Final = spec_key({"kind": "test-batch"})
OTHER_KEY: Final = spec_key({"kind": "another-batch"})
SHARDS: Final = 3
ITEMS: Final = 12


def _shards(*, count: int = SHARDS, halt_on_error: bool = False) -> tuple[Shard, ...]:
    """Build the shards of a fresh batch: new run ids every time.

    Args:
        count (int): The number of shards.
        halt_on_error (bool): The halt flag.

    Returns:
        tuple[Shard, ...]: Round-robin shards of 12 items, one of which is refused.
    """
    return split_shard(master_shard(halt_on_error=halt_on_error, count=ITEMS), count)


def _executor(tmp_path: Path, **changes: object) -> SlurmExecutor:
    """Build the executor of a test: a work directory below ``tmp_path``.

    Args:
        tmp_path (Path): The test's directory.
        **changes (object): Fields of `SlurmExecutor` to set.

    Returns:
        SlurmExecutor: Three shards unless changed; no waiting between looks at the queue.
    """
    fields = {"work_dir": tmp_path / "work", "shards": SHARDS, "poll_seconds": 30.0, **changes}
    return SlurmExecutor.model_validate(fields)


def _answers(done: tuple[ShardResult | ShardLost, ...]) -> list[ShardResult]:
    """Check that no shard is lost.

    Args:
        done (tuple[ShardResult | ShardLost, ...]): What `execute` returned.

    Returns:
        list[ShardResult]: The results.
    """
    results = [answer for answer in done if isinstance(answer, ShardResult)]
    assert len(results) == len(done)
    return results


def _run_ids(done: ShardResult) -> list[str]:
    return [row.run_id for row in done.rows]


def _started(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, count: int = SHARDS) -> Path:
    """Start a batch whose tasks all fail to run: a work directory with a manifest, no results.

    Args:
        tmp_path (Path): The test's directory.
        monkeypatch (pytest.MonkeyPatch): The test's monkeypatch.
        count (int): The number of shards.

    Returns:
        Path: The work directory.
    """
    FakeCluster(skip=range(count)).install(monkeypatch)
    execute(_shards(count=count), _executor(tmp_path, shards=count), engine=None, batch_key=KEY)
    return tmp_path / "work"


def test_the_work_files_are_the_manifest_the_shards_and_the_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cluster = FakeCluster()
    cluster.install(monkeypatch)
    shards = _shards()
    executor = _executor(tmp_path, directives=("--time=00:30:00", "--partition=short"))
    _answers(execute(shards, executor, engine=None, batch_key=KEY))
    work = tmp_path / "work"
    assert json.loads((work / "manifest.json").read_text()) == {
        "format": 2,
        "batch_key": KEY,
        "shards": ["shard-0.json", "shard-1.json", "shard-2.json"],
        "results": "results",
        "software": executors._software(),  # noqa: SLF001  # what the manifest records
    }
    for number, shard in enumerate(shards):
        assert Shard.model_validate_json(shard_path(work, number).read_bytes()) == shard
    assert [[item.index for item in shard.items] for shard in shards] == [
        list(group) for group in round_robin(ITEMS, SHARDS)
    ]
    command = shlex.join([sys.executable, "-I", "-m", "spectrafit.fitting._worker"])
    assert (work / "submit.sh").read_text().splitlines() == [
        "#!/bin/sh",
        "#SBATCH --array=0-2",
        "#SBATCH --job-name=spectrafit-batch",
        "#SBATCH --time=00:30:00",
        "#SBATCH --partition=short",
        f"export SPECTRAFIT_RUN_MANIFEST={shlex.quote(str(work.resolve() / 'manifest.json'))}",
        f"exec {command}",
    ]
    assert sorted(path.name for path in work.iterdir()) == sorted(
        ["manifest.json", "submit.sh", "results"] + [f"shard-{k}.json" for k in range(SHARDS)]
    )
    assert sorted(path.name for path in (work / "results").iterdir()) == sorted(
        [f"ledger-{k}.jsonl" for k in range(SHARDS)] + [f"result-{k}.json" for k in range(SHARDS)]
    )


def test_the_script_names_the_job_and_quotes_the_interpreter_and_the_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cluster = FakeCluster()
    cluster.install(monkeypatch)
    work = tmp_path / "a directory with spaces"
    python = "/opt/py thon/bin/python3"
    executor = _executor(tmp_path, work_dir=work, python=python, job_name="fit.1_b-2", shards=1)
    execute(_shards(count=1), executor, engine=None, batch_key=KEY)
    lines = (work / "submit.sh").read_text().splitlines()
    assert lines[1:3] == ["#SBATCH --array=0-0", "#SBATCH --job-name=fit.1_b-2"]
    assert lines[-2:] == [
        f"export SPECTRAFIT_RUN_MANIFEST='{work.resolve()}/manifest.json'",
        f"exec '{python}' -I -m spectrafit.fitting._worker",
    ]


ROUND_ROBIN: Final[dict[int, list[list[int]]]] = {
    1: [list(range(ITEMS))],
    3: [[0, 3, 6, 9], [1, 4, 7, 10], [2, 5, 8, 11]],
    7: [[0, 7], [1, 8], [2, 9], [3, 10], [4, 11], [5], [6]],
}
"""The item indices of each shard of a 12-item batch, written out: item i is in shard i mod k."""


def _module_of(words: Sequence[str]) -> str:
    """Take the module a command runs with ``python -I -m``.

    Args:
        words (Sequence[str]): The command, the interpreter first.

    Returns:
        str: The word after ``-m``; the command must isolate the interpreter with ``-I``.
    """
    assert list(words[1:3]) == ["-I", "-m"], words
    return words[3]


def test_shards_are_round_robin_and_share_one_worker_entry_point(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """For k = 1, 3 and 7 the array script runs shard n with items i, i mod k = n; one worker.

    The entry points are read from what runs: the last line of each generated ``submit.sh`` and
    each argv the local pool launches. Together they name exactly one module.
    """
    entry_points: list[str] = []
    for count, expected in ROUND_ROBIN.items():
        FakeCluster().install(monkeypatch)
        work = tmp_path / f"work-{count}"
        executor = _executor(tmp_path, work_dir=work, shards=count)
        _answers(execute(_shards(count=count), executor, engine=None, batch_key=KEY))
        written = [
            [
                item.index
                for item in Shard.model_validate_json(shard_path(work, n).read_bytes()).items
            ]
            for n in range(count)
        ]
        assert written == expected
        assert all(i % count == n for n, group in enumerate(written) for i in group)
        lines = (work / "submit.sh").read_text().splitlines()
        assert f"#SBATCH --array=0-{count - 1}" in lines
        entry_points.append(_module_of(script_command("\n".join(lines))[1]))
    pool = FakeCluster()
    pool.install(monkeypatch)
    _answers(execute(_shards(), LocalPoolExecutor(workers=2), engine=None))
    launched = [call for call in pool.calls if call[0] not in {"sbatch", "squeue", "scancel"}]
    assert len(launched) == SHARDS
    entry_points.extend(_module_of(call) for call in launched)
    assert len(entry_points) == len(ROUND_ROBIN) + SHARDS
    assert set(entry_points) == {"spectrafit.fitting._worker"}


def test_sbatch_gets_the_array_and_the_script_and_squeue_the_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cluster = FakeCluster()
    cluster.install(monkeypatch)
    execute(_shards(), _executor(tmp_path), engine=None, batch_key=KEY)
    script = str((tmp_path / "work").resolve() / "submit.sh")
    assert cluster.calls[0] == ("sbatch", "--parsable", "--array=0,1,2", script)
    assert cluster.calls[1] == ("squeue", "-h", "-j", JOB_ID)
    assert len(cluster.calls) == 2
    assert cluster.clock.slept == []


@pytest.mark.parametrize("cluster_name", [None, "alpha"])
def test_the_job_id_may_carry_a_cluster_name(
    cluster_name: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cluster = FakeCluster(cluster=cluster_name)
    cluster.install(monkeypatch)
    execute(_shards(), _executor(tmp_path), engine=None, batch_key=KEY)
    expected = (
        "squeue",
        "-h",
        "-j",
        JOB_ID,
        *([f"--clusters={cluster_name}"] if cluster_name is not None else []),
    )
    assert cluster.calls[1] == expected


@pytest.mark.parametrize("printed", ["", "Submitted batch job 7", "x;y", ";cluster"])
def test_a_job_id_that_is_not_a_number_is_refused(
    printed: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cluster = FakeCluster()
    cluster.sbatch_stdout = printed
    cluster.install(monkeypatch)
    with pytest.raises(SlurmError, match="sbatch printed no job id") as caught:
        execute(_shards(), _executor(tmp_path), engine=None, batch_key=KEY)
    assert "Next step: " in str(caught.value)
    assert str(tmp_path) not in str(caught.value)


def test_a_refused_job_is_a_slurm_error_with_the_last_line_and_without_a_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cluster = FakeCluster()
    cluster.sbatch_code = 1
    cluster.sbatch_stderr = "sbatch: noise\nsbatch: error: Invalid account\n"
    cluster.install(monkeypatch)
    with pytest.raises(SlurmError) as caught:
        execute(_shards(), _executor(tmp_path), engine=None, batch_key=KEY)
    assert caught.value.problem == "sbatch refused the job: 'sbatch: error: Invalid account'"
    assert "same work directory" in caught.value.next_step
    assert str(tmp_path) not in str(caught.value)


def test_a_refused_job_without_a_message_still_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cluster = FakeCluster()
    cluster.sbatch_code = 1
    cluster.install(monkeypatch)
    with pytest.raises(SlurmError) as caught:
        execute(_shards(), _executor(tmp_path), engine=None, batch_key=KEY)
    assert caught.value.problem == "sbatch refused the job"


def test_the_queue_is_looked_at_until_the_job_has_left_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cluster = FakeCluster(busy_polls=3)
    cluster.install(monkeypatch)
    executor = _executor(tmp_path, poll_seconds=7.5, timeout_seconds=1000.0)
    _answers(execute(_shards(), executor, engine=None, batch_key=KEY))
    assert [call[0] for call in cluster.calls].count("squeue") == 4
    assert cluster.clock.slept == [7.5, 7.5, 7.5]


def test_a_job_that_stays_in_the_queue_past_the_limit_is_a_slurm_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cluster = FakeCluster(busy_polls=10**9)
    cluster.install(monkeypatch)
    executor = _executor(tmp_path, poll_seconds=30.0, timeout_seconds=100.0)
    with pytest.raises(SlurmError) as caught:
        execute(_shards(), executor, engine=None, batch_key=KEY)
    assert (
        caught.value.problem == f"the job {JOB_ID} was still queued after 100 s and was cancelled"
    )
    assert "work directory" in caught.value.next_step
    assert cluster.calls_of("scancel") == [(JOB_ID,)]
    assert str(tmp_path) not in str(caught.value)
    assert [call[0] for call in cluster.calls].count("squeue") == 5
    assert cluster.clock.slept == [30.0] * 4


def test_the_limit_is_reached_when_the_wait_equals_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cluster = FakeCluster(busy_polls=10**9)
    cluster.install(monkeypatch)
    executor = _executor(tmp_path, poll_seconds=30.0, timeout_seconds=90.0)
    with pytest.raises(SlurmError, match="still queued after 90 s"):
        execute(_shards(), executor, engine=None, batch_key=KEY)
    assert cluster.clock.slept == [30.0] * 3


def test_without_a_limit_the_wait_goes_on_until_the_job_is_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cluster = FakeCluster(busy_polls=40)
    cluster.install(monkeypatch)
    _answers(execute(_shards(), _executor(tmp_path), engine=None, batch_key=KEY))
    assert len(cluster.clock.slept) == 40


def test_a_job_that_squeue_no_longer_knows_is_a_finished_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cluster = FakeCluster()
    cluster.squeue_code = 1
    cluster.squeue_stderr = "slurm_load_jobs error: Invalid job id specified\n"
    cluster.install(monkeypatch)
    _answers(execute(_shards(), _executor(tmp_path), engine=None, batch_key=KEY))


def test_a_squeue_failure_is_a_slurm_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cluster = FakeCluster()
    cluster.squeue_code = 1
    cluster.squeue_stderr = "slurm_load_jobs error: Unable to contact slurm controller\n"
    cluster.install(monkeypatch)
    with pytest.raises(SlurmError) as caught:
        execute(_shards(), _executor(tmp_path), engine=None, batch_key=KEY)
    assert caught.value.problem == (
        "squeue failed: 'slurm_load_jobs error: Unable to contact slurm controller'"
    )
    cluster.squeue_stderr = ""
    fresh = _executor(tmp_path, work_dir=tmp_path / "fresh")
    with pytest.raises(SlurmError) as bare:
        execute(_shards(), fresh, engine=None, batch_key=KEY)
    assert bare.value.problem == "squeue failed"


def test_a_task_that_wrote_no_result_loses_its_shard_and_no_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCluster(skip=[1]).install(monkeypatch)
    shards = _shards()
    done = execute(shards, _executor(tmp_path), engine=None, batch_key=KEY)
    assert [type(answer) for answer in done] == [ShardResult, ShardLost, ShardResult]
    assert done[1] == ShardLost(
        reason="result-1.json was not written: the array task did not finish",
        run_ids=_run_ids_of(shards[1]),
    )


def test_a_damaged_or_foreign_result_file_loses_its_shard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = _started(tmp_path, monkeypatch)
    result_path(work, 0).write_text("{ torn")
    _plant(work, 1, ShardResult(rows=()))
    done = execute(_shards(), _executor(tmp_path), engine=None, batch_key=KEY)
    assert isinstance(done[0], ShardLost)
    assert done[0].reason.startswith("result-0.json is not a shard result: ")
    ids = _run_ids_of(Shard.model_validate_json(shard_path(work, 1).read_bytes()))
    assert done[1] == ShardLost(
        reason="result-1.json answers for other items than its shard", run_ids=ids
    )
    assert isinstance(done[2], ShardLost)
    assert done[2].reason == "result-2.json was not written: the array task did not finish"


def test_a_result_file_that_cannot_be_read_loses_its_shard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = _started(tmp_path, monkeypatch, count=1)
    result_path(work, 0).mkdir()  # a directory where the file should be
    done = execute(_shards(count=1), _executor(tmp_path, shards=1), engine=None, batch_key=KEY)
    assert isinstance(done[0], ShardLost)
    assert done[0].reason.startswith("result-0.json cannot be read: ")
    assert str(tmp_path) not in done[0].reason


def test_a_restart_runs_only_the_shards_without_a_result_and_keeps_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first_cluster = FakeCluster(skip=[1])
    first_cluster.install(monkeypatch)
    executor = _executor(tmp_path)
    first_shards = _shards()
    first = execute(first_shards, executor, engine=None, batch_key=KEY)
    assert isinstance(first[1], ShardLost)
    work = tmp_path / "work"
    kept = {
        path: path.read_bytes()
        for path in (
            work / "manifest.json",
            shard_path(work, 0),
            shard_path(work, 1),
            shard_path(work, 2),
            result_path(work, 0),
            result_path(work, 2),
        )
    }
    second_cluster = FakeCluster()
    second_cluster.install(monkeypatch)
    second_shards = _shards()  # a new call of the driver: new run ids for every item
    assert [_run_ids_of(s) for s in second_shards] != [_run_ids_of(s) for s in first_shards]
    second = _answers(execute(second_shards, executor, engine=None, batch_key=KEY))
    assert second_cluster.sbatch_calls() == [
        ("--parsable", "--array=1", str(work.resolve() / "submit.sh"))
    ]
    assert [path.name for path in (work / "results").glob("result-*.json")].count(
        "result-1.json"
    ) == 1
    for path, data in kept.items():
        assert path.read_bytes() == data
    first_ok = _answers((first[0], first[2]))
    assert _run_ids(second[0]) == _run_ids(first_ok[0])
    assert _run_ids(second[2]) == _run_ids(first_ok[1])
    assert second[0] == first_ok[0]
    assert second[2] == first_ok[1]
    assert _run_ids(second[1]) == _run_ids_of(first_shards[1])
    assert [row.index for answer in second for row in answer.rows if row.status == "lost"] == []
    assert sorted(row.index for answer in second for row in answer.rows) == list(range(ITEMS))


def _files(work: Path) -> dict[str, bytes]:
    """Read every file below a work directory.

    Args:
        work (Path): The directory.

    Returns:
        dict[str, bytes]: The content by path relative to it.
    """
    return {
        path.relative_to(work).as_posix(): path.read_bytes()
        for path in sorted(work.rglob("*"))
        if path.is_file()
    }


def _run_ids_of(shard: Shard) -> list[str]:
    return [item.run_id for item in shard.items]


def test_a_finished_batch_in_its_work_directory_submits_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCluster().install(monkeypatch)
    executor = _executor(tmp_path)
    first = _answers(execute(_shards(), executor, engine=None, batch_key=KEY))
    again = FakeCluster()
    again.install(monkeypatch)
    second = _answers(execute(_shards(), executor, engine=None, batch_key=KEY))
    assert again.calls == []
    assert second == first


def test_a_restart_with_two_missing_shards_names_both(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCluster(skip=[0, 2]).install(monkeypatch)
    executor = _executor(tmp_path)
    execute(_shards(), executor, engine=None, batch_key=KEY)
    again = FakeCluster()
    again.install(monkeypatch)
    _answers(execute(_shards(), executor, engine=None, batch_key=KEY))
    assert [call[1] for call in again.sbatch_calls()] == ["--array=0,2"]


def test_a_restart_runs_a_shard_whose_result_is_damaged_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCluster().install(monkeypatch)
    executor = _executor(tmp_path)
    execute(_shards(), executor, engine=None, batch_key=KEY)
    work = tmp_path / "work"
    result_path(work, 1).write_text("{ torn")
    again = FakeCluster()
    again.install(monkeypatch)
    _answers(execute(_shards(), executor, engine=None, batch_key=KEY))
    assert [call[1] for call in again.sbatch_calls()] == ["--array=1"]


def _rewrite_results(path: Path, change: Callable[[dict[str, JsonValue]], None]) -> None:
    """Rewrite every fit result of a result file in place, as an older or edited run left it.

    Args:
        path (Path): The ``result-<k>.json`` file.
        change (Callable[[dict[str, JsonValue]], None]): Edits one fit result's JSON in place.
    """
    data = json.loads(path.read_text())
    results = [row["result"] for row in data["result"]["rows"] if row.get("result") is not None]
    assert results
    for result in results:
        change(result)
    path.write_text(json.dumps(data))


def _drop_sigmas(result: dict[str, JsonValue]) -> None:
    """Remove the sigma policy, as a run before it wrote the result.

    Args:
        result (dict[str, JsonValue]): A fit result's JSON.
    """
    del result["sigmas"]


def _stale_marks(result: dict[str, JsonValue]) -> None:
    """Mark the first stored sigma conditional on the last parameter, as no current rule does.

    Args:
        result (dict[str, JsonValue]): A fit result's JSON.
    """
    sigmas = result["sigmas"]
    assert isinstance(sigmas, dict)
    entries = sigmas["parameters"]
    assert isinstance(entries, list)
    first, last = entries[0], entries[-1]
    assert isinstance(first, dict)
    assert isinstance(last, dict)
    first["conditional_on"] = [last["name"]]


def _stale_values(result: dict[str, JsonValue]) -> None:
    """Double every shown sigma of the stored policy.

    Args:
        result (dict[str, JsonValue]): A fit result's JSON.
    """
    sigmas = result["sigmas"]
    assert isinstance(sigmas, dict)
    entries = sigmas["parameters"]
    assert isinstance(entries, list)
    for entry in entries:
        assert isinstance(entry, dict)
        sigma = entry["sigma"]
        assert isinstance(sigma, dict)
        value = sigma.get("value")
        if isinstance(value, float):
            sigma["value"] = 2.0 * value


def test_a_restart_keeps_a_result_file_written_before_the_sigma_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCluster().install(monkeypatch)
    executor = _executor(tmp_path)
    first = _answers(execute(_shards(), executor, engine=None, batch_key=KEY))
    _rewrite_results(result_path(tmp_path / "work", 1), _drop_sigmas)
    again = FakeCluster()
    again.install(monkeypatch)
    second = _answers(execute(_shards(), executor, engine=None, batch_key=KEY))
    assert again.calls == []
    assert second == first


@pytest.mark.parametrize("stale", [_stale_marks, _stale_values])
def test_a_restart_decides_a_stale_sigma_policy_again_and_reruns_only_a_damaged_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stale: Callable[[dict[str, JsonValue]], None],
) -> None:
    FakeCluster().install(monkeypatch)
    executor = _executor(tmp_path)
    first = _answers(execute(_shards(), executor, engine=None, batch_key=KEY))
    work = tmp_path / "work"
    _rewrite_results(result_path(work, 1), stale)
    again = FakeCluster()
    again.install(monkeypatch)
    second = _answers(execute(_shards(), executor, engine=None, batch_key=KEY))
    assert again.sbatch_calls() == []
    assert second == first
    result_path(work, 2).write_text("{ torn")
    third_cluster = FakeCluster()
    third_cluster.install(monkeypatch)
    third = _answers(execute(_shards(), executor, engine=None, batch_key=KEY))
    assert [call[1] for call in third_cluster.sbatch_calls()] == ["--array=2"]
    assert third == first


def test_another_batch_in_the_work_directory_is_refused_and_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCluster().install(monkeypatch)
    executor = _executor(tmp_path)
    execute(_shards(), executor, engine=None, batch_key=KEY)
    work = tmp_path / "work"
    before = _files(work)
    again = FakeCluster()
    again.install(monkeypatch)
    with pytest.raises(SlurmError, match="another batch") as caught:
        execute(_shards(), executor, engine=None, batch_key=OTHER_KEY)
    assert "empty work directory" in caught.value.next_step
    assert str(tmp_path) not in str(caught.value)
    assert again.calls == []
    assert _files(work) == before


def test_the_same_batch_in_another_number_of_shards_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCluster().install(monkeypatch)
    executor = _executor(tmp_path)
    execute(_shards(), executor, engine=None, batch_key=KEY)
    with pytest.raises(SlurmError, match="in 3 shards, not 2") as caught:
        execute(_shards(count=2), executor, engine=None, batch_key=KEY)
    assert "same number of shards" in caught.value.next_step


@pytest.mark.parametrize(
    "text",
    [
        "",
        "{ torn",
        f'{{"format": 1, "batch_key": "{KEY}", "shards": 3, "software": "x"}}',
        "[1, 2]",
    ],
)
def test_a_manifest_that_cannot_be_read_is_refused(
    text: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCluster().install(monkeypatch)
    work = tmp_path / "work"
    work.mkdir()
    (work / "manifest.json").write_text(text)
    with pytest.raises(
        SlurmError, match=r"manifest\.json is not a manifest of this version"
    ) as caught:
        execute(_shards(), _executor(tmp_path), engine=None, batch_key=KEY)
    assert str(tmp_path) not in str(caught.value)


def test_a_manifest_that_is_a_directory_is_refused_without_the_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCluster().install(monkeypatch)
    work = tmp_path / "work"
    (work / "manifest.json").mkdir(parents=True)
    with pytest.raises(SlurmError, match=r"manifest.json cannot be read: ") as caught:
        execute(_shards(), _executor(tmp_path), engine=None, batch_key=KEY)
    assert str(tmp_path) not in str(caught.value)
    assert "permissions" in caught.value.next_step


def test_a_shard_file_with_other_items_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCluster().install(monkeypatch)
    executor = _executor(tmp_path)
    execute(_shards(), executor, engine=None, batch_key=KEY)
    work = tmp_path / "work"
    shard_path(work, 0).write_bytes(shard_path(work, 1).read_bytes())
    with pytest.raises(
        SlurmError, match=r"shard-0.json holds other items than this batch's shard 0"
    ):
        execute(_shards(), executor, engine=None, batch_key=KEY)


def test_a_shard_file_that_is_not_a_shard_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCluster().install(monkeypatch)
    executor = _executor(tmp_path)
    execute(_shards(), executor, engine=None, batch_key=KEY)
    work = tmp_path / "work"
    shard_path(work, 2).write_text("{ torn")
    with pytest.raises(SlurmError, match=r"shard-2.json is not a valid shard: ") as caught:
        execute(_shards(), executor, engine=None, batch_key=KEY)
    assert str(tmp_path) not in str(caught.value)
    shard_path(work, 2).unlink()
    shard_path(work, 2).mkdir()
    with pytest.raises(SlurmError, match=r"shard-2.json cannot be read: ") as unreadable:
        execute(_shards(), executor, engine=None, batch_key=KEY)
    assert str(tmp_path) not in str(unreadable.value)


def test_a_slurm_run_without_a_batch_key_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCluster().install(monkeypatch)
    with pytest.raises(SlurmError, match="needs the key of the batch") as caught:
        execute(_shards(), _executor(tmp_path), engine=None)
    assert "batch_key" in caught.value.next_step
    assert not (tmp_path / "work").exists()


def test_no_sbatch_on_the_path_is_a_slurm_error_with_a_next_step_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    with pytest.raises(SlurmError) as caught:
        execute(_shards(), _executor(tmp_path), engine=None, batch_key=KEY)
    assert caught.value.problem == "sbatch is not on the PATH"
    assert "LocalPoolExecutor" in caught.value.next_step
    assert str(tmp_path) not in str(caught.value)
    assert not (tmp_path / "work").exists()


def test_no_squeue_on_the_path_is_a_slurm_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    only_sbatch = tmp_path / "only-sbatch"
    only_sbatch.mkdir()
    (only_sbatch / "sbatch").write_text("#!/bin/sh\n")
    (only_sbatch / "sbatch").chmod(0o755)
    monkeypatch.setenv("PATH", str(only_sbatch))
    with pytest.raises(SlurmError) as caught:
        execute(_shards(), _executor(tmp_path), engine=None, batch_key=KEY)
    assert caught.value.problem == "squeue is not on the PATH"


def test_the_work_directory_is_made_with_its_parents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCluster().install(monkeypatch)
    work = tmp_path / "a" / "b" / "work"
    executor = _executor(tmp_path, work_dir=work)
    _answers(execute(_shards(), executor, engine=None, batch_key=KEY))
    assert (work / "submit.sh").is_file()


def test_no_temporary_file_is_left_in_the_work_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCluster().install(monkeypatch)
    _answers(execute(_shards(), _executor(tmp_path), engine=None, batch_key=KEY))
    assert [
        path.name for path in (tmp_path / "work").rglob("*") if path.name.endswith(".tmp")
    ] == []


@pytest.mark.parametrize(
    ("directive", "message"),
    [
        ("--time=1\n#SBATCH --x", "printable ASCII on one line"),
        ("--time=1\r", "printable ASCII on one line"),
        ("--time=1\t2", "printable ASCII on one line"),
        ("--nodes=café", "printable ASCII on one line"),
        ("-t 5", "must start with '--'"),
        ("time=5", "must start with '--'"),
        ("--", "must start with '--'"),
        ("", "must start with '--'"),
        ("--array=0-9", "repeats an option the executor sets"),
        ("--job-name=x", "repeats an option the executor sets"),
    ],
)
def test_a_directive_that_cannot_be_written_into_the_script_is_refused(
    directive: str, message: str, tmp_path: Path
) -> None:
    with pytest.raises(ValidationError, match=message):
        SlurmExecutor(work_dir=tmp_path, shards=1, directives=(directive,))


def test_good_directives_are_kept_as_given(tmp_path: Path) -> None:
    given_directives = ("--time=00:10:00", "--mem-per-cpu=2G", "--account=proj_1", "--exclusive")
    executor = SlurmExecutor(work_dir=tmp_path, shards=1, directives=given_directives)
    assert executor.directives == given_directives


@given(text=st.text())
def test_a_directive_is_accepted_only_when_it_is_one_printable_ascii_option(text: str) -> None:
    expected = (
        text.startswith("--")
        and len(text) > 2
        and text.isascii()
        and text.isprintable()
        and not text.startswith(("--array", "--job-name"))
    )
    try:
        SlurmExecutor(work_dir=Path("work"), shards=1, directives=(text,))
    except ValidationError:
        accepted = False
    else:
        accepted = True
    assert accepted == expected


@pytest.mark.parametrize("name", ["", "has space", "new\nline", "café", "a;b", "x" * 129])
def test_a_job_name_that_is_not_a_plain_word_is_refused(name: str, tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="job_name"):
        SlurmExecutor(work_dir=tmp_path, shards=1, job_name=name)


@pytest.mark.parametrize("python", ["", "py\nthon", "py\x00thon"])
def test_an_interpreter_path_with_a_control_character_or_nothing_is_refused(
    python: str, tmp_path: Path
) -> None:
    with pytest.raises(ValidationError, match="python"):
        SlurmExecutor(work_dir=tmp_path, shards=1, python=python)


def test_the_slurm_settings_have_their_defaults_and_refuse_nonsense(tmp_path: Path) -> None:
    executor = SlurmExecutor(work_dir=tmp_path, shards=2)
    assert (executor.directives, executor.python, executor.job_name) == (
        (),
        None,
        "spectrafit-batch",
    )
    assert (executor.poll_seconds, executor.timeout_seconds) == (30.0, None)
    with pytest.raises(ValidationError):
        SlurmExecutor(work_dir=tmp_path, shards=0)
    with pytest.raises(ValidationError):
        SlurmExecutor(work_dir=tmp_path, shards=1, poll_seconds=-1.0)
    with pytest.raises(ValidationError):
        SlurmExecutor(work_dir=tmp_path, shards=1, timeout_seconds=0.0)


def test_a_restart_through_run_batch_keeps_the_run_ids_and_runs_only_the_lost_shard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = _executor(tmp_path)
    batch = unfinished_items()
    FakeCluster(skip=[1]).install(monkeypatch)
    first = run_batch(batch, template(), executor=executor)
    assert [row.index for row in first.rows if row.status == "lost"] == [1, 4, 7, 10]
    again = FakeCluster()
    again.install(monkeypatch)
    second = run_batch(batch, template(), executor=executor)
    assert [call[1] for call in again.sbatch_calls()] == ["--array=1"]
    assert second.counts().lost == 0
    assert second.counts().failed == 1
    assert [row.run_id for row in second.rows] == [row.run_id for row in first.rows]
    for index in (0, 2, 3, 5, 6, 8, 9, 11):
        assert second.rows[index] == first.rows[index]
    assert second.batch_key == first.batch_key
    inline = run_batch(batch, template())
    assert [(row.index, row.status) for row in second.rows] == [
        (row.index, row.status) for row in inline.rows
    ]


def test_a_slurm_batch_in_a_work_directory_of_another_batch_is_a_slurm_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = _executor(tmp_path)
    FakeCluster().install(monkeypatch)
    run_batch(unfinished_items(), template(), executor=executor)
    with pytest.raises(SlurmError, match="another batch"):
        run_batch(unfinished_items(6, 1), template(), executor=executor)


def test_the_executor_of_a_table_round_trips_through_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCluster().install(monkeypatch)
    executor = _executor(tmp_path, directives=("--time=00:10:00",), poll_seconds=1.5)
    table = run_batch(unfinished_items(4, 2), template(), executor=executor)
    again = ResultsTable.model_validate_json(table.model_dump_json())
    assert again == table
    assert again.executor == executor
    assert isinstance(again.executor, SlurmExecutor)
    assert again.executor.work_dir == tmp_path / "work"


def test_a_cancel_that_fails_or_cannot_be_tried_does_not_hide_the_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cluster = FakeCluster(busy_polls=10**9)
    cluster.scancel_code = 1
    cluster.install(monkeypatch)
    executor = _executor(tmp_path, poll_seconds=30.0, timeout_seconds=60.0)
    with pytest.raises(SlurmError) as failed:
        execute(_shards(), executor, engine=None, batch_key=KEY)
    assert failed.value.problem.endswith("after 60 s and could not be cancelled")
    cluster = FakeCluster(busy_polls=10**9)
    cluster.scancel_available = False
    cluster.install(monkeypatch)
    with pytest.raises(SlurmError) as absent:
        execute(
            _shards(),
            _executor(tmp_path, work_dir=tmp_path / "w2", timeout_seconds=60.0),
            engine=None,
            batch_key=KEY,
        )
    assert absent.value.problem.endswith("after 60 s and could not be cancelled")
    assert cluster.calls_of("scancel") == []


def test_the_cluster_of_a_job_reaches_squeue_and_scancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cluster = FakeCluster(busy_polls=10**9, cluster="alpha")
    cluster.install(monkeypatch)
    executor = _executor(tmp_path, poll_seconds=30.0, timeout_seconds=30.0)
    with pytest.raises(SlurmError):
        execute(_shards(), executor, engine=None, batch_key=KEY)
    assert cluster.calls_of("squeue")[0] == ("-h", "-j", JOB_ID, "--clusters=alpha")
    assert cluster.calls_of("scancel") == [(JOB_ID, "--clusters=alpha")]


def test_every_call_to_the_controller_has_a_time_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cluster = FakeCluster(busy_polls=10**9)
    cluster.install(monkeypatch)
    with pytest.raises(SlurmError):
        execute(_shards(), _executor(tmp_path, timeout_seconds=30.0), engine=None, batch_key=KEY)
    limits = {program: limit for program, limit in cluster.timeouts if program != "python"}
    assert set(limits) == {"sbatch", "squeue", "scancel"}
    assert set(limits.values()) == {executors.CONTROLLER_TIMEOUT_SECONDS}
    assert executors.CONTROLLER_TIMEOUT_SECONDS == 60.0


@pytest.mark.parametrize("program", ["sbatch", "squeue"])
def test_a_controller_that_does_not_answer_is_a_slurm_error_that_names_the_program(
    program: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cluster = FakeCluster()
    cluster.controller_timeout = frozenset({program})
    cluster.install(monkeypatch)
    with pytest.raises(SlurmError) as caught:
        execute(_shards(), _executor(tmp_path), engine=None, batch_key=KEY)
    assert caught.value.problem == f"{program} did not answer within 60 s"
    assert "work directory" in caught.value.next_step
    assert str(tmp_path) not in str(caught.value)
    assert cluster.clock.slept == []


@pytest.mark.parametrize(
    "name", ["shard-0.json", "result-2.json", "results/result-2.json", "results/ledger-0.jsonl"]
)
def test_a_directory_with_shard_or_result_files_but_no_manifest_is_refused(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cluster = FakeCluster()
    cluster.install(monkeypatch)
    work = tmp_path / "work"
    (work / name).parent.mkdir(parents=True)
    (work / name).write_text("{}")
    with pytest.raises(SlurmError, match="no manifest") as caught:
        execute(_shards(), _executor(tmp_path), engine=None, batch_key=KEY)
    assert "empty work directory" in caught.value.next_step
    assert str(tmp_path) not in str(caught.value)
    assert list(_files(work)) == [name]
    assert [path.name for path in work.iterdir()] == [Path(name).parts[0]]
    assert cluster.calls == []


def test_another_batch_cannot_adopt_the_results_of_a_batch_whose_manifest_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = _executor(tmp_path)
    FakeCluster().install(monkeypatch)
    run_batch(unfinished_items(), template(), executor=executor)
    (tmp_path / "work" / "manifest.json").unlink()
    with pytest.raises(SlurmError, match="no manifest"):
        run_batch(items(12, first=100), template(), tau=1e-4, executor=executor)


def test_a_result_with_other_run_ids_or_labels_than_its_shard_file_is_run_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCluster().install(monkeypatch)
    executor = _executor(tmp_path)
    execute(_shards(), executor, engine=None, batch_key=KEY)
    work = tmp_path / "work"
    done = _result_of(work, 0)
    forged = done.rows[0].model_copy(update={"run_id": new_run_id()})
    _plant(work, 0, ShardResult(rows=(forged, *done.rows[1:])))
    relabelled = _result_of(work, 2)
    other = relabelled.rows[0].model_copy(update={"label": "other"})
    _plant(work, 2, ShardResult(rows=(other, *relabelled.rows[1:])))
    again = FakeCluster()
    again.install(monkeypatch)
    _answers(execute(_shards(), executor, engine=None, batch_key=KEY))
    assert [call[1] for call in again.sbatch_calls()] == ["--array=0,2"]


def test_a_manifest_of_other_software_versions_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCluster().install(monkeypatch)
    executor = _executor(tmp_path)
    execute(_shards(), executor, engine=None, batch_key=KEY)
    monkeypatch.setattr(executors, "_software", lambda: "spectrafit 9.9.9; spectrafit-core 9.9.9")
    again = FakeCluster()
    again.install(monkeypatch)
    with pytest.raises(SlurmError, match="other software versions") as caught:
        execute(_shards(), executor, engine=None, batch_key=KEY)
    assert "spectrafit 9.9.9" in caught.value.problem
    assert "new work directory" in caught.value.next_step
    assert again.calls == []


def test_the_software_text_names_both_packages_with_their_installed_versions() -> None:
    text = executors._software()  # noqa: SLF001  # what the manifest records
    assert text == (
        f"spectrafit {metadata.version('spectrafit')}; "
        f"spectrafit-core {metadata.version('spectrafit-core')}"
    )


def test_a_restart_that_loses_a_shard_again_gives_its_rows_the_ids_of_the_shard_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = _executor(tmp_path)
    batch = unfinished_items()
    tables: list[ResultsTable] = []
    for skip in ([1], [1], []):
        FakeCluster(skip=skip).install(monkeypatch)
        tables.append(run_batch(batch, template(), executor=executor))
    on_disk = Shard.model_validate_json(shard_path(tmp_path / "work", 1).read_bytes())
    ids = [item.run_id for item in on_disk.items]
    assert [row.index for row in tables[0].rows if row.status == "lost"] == [1, 4, 7, 10]
    assert [row.status for row in tables[1].rows].count("lost") == 4
    assert tables[2].counts().lost == 0
    for table in tables:
        assert [table.rows[index].run_id for index in (1, 4, 7, 10)] == ids
    assert [row.run_id for row in tables[2].rows] == [row.run_id for row in tables[0].rows]


def test_the_wait_and_clock_seams_use_the_real_sleep_and_monotonic_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    slept: list[float] = []
    monkeypatch.setattr(executors.time, "sleep", slept.append)
    executors._sleep(2.5)  # noqa: SLF001  # the seam under test
    assert slept == [2.5]
    first = executors._clock()  # noqa: SLF001  # the seam under test
    assert executors._clock() >= first  # noqa: SLF001  # the seam under test
    assert executors._which("definitely-not-a-program-sf") is None  # noqa: SLF001  # the seam under test


@pytest.mark.skipif(sys.platform == "win32", reason="the fake sbatch runs submit.sh with /bin/sh")
def test_slurm_restart_with_fake_binaries_on_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    binary = install_fake_slurm(tmp_path)
    log = tmp_path / "sbatch.log"
    monkeypatch.setenv("PATH", f"{binary}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_SLURM_LOG", str(log))
    executor = _executor(tmp_path)
    first_shards = _shards()

    monkeypatch.setenv("FAKE_SLURM_SKIP", "1")
    first = execute(first_shards, executor, engine=None, batch_key=KEY)
    assert [type(answer) for answer in first] == [ShardResult, ShardLost, ShardResult]
    work = tmp_path / "work"
    assert not result_path(work, 1).exists()
    kept = {
        path: path.read_bytes()
        for path in (
            shard_path(work, 0),
            shard_path(work, 2),
            result_path(work, 0),
            result_path(work, 2),
        )
    }

    monkeypatch.delenv("FAKE_SLURM_SKIP")
    second = _answers(execute(_shards(), executor, engine=None, batch_key=KEY))

    calls = log.read_text().splitlines()
    assert len(calls) == 2
    assert calls[0].split()[:2] == ["--parsable", "--array=0,1,2"]
    assert calls[1].split()[:2] == ["--parsable", "--array=1"]
    for path, data in kept.items():
        assert path.read_bytes() == data
    first_ok = _answers((first[0], first[2]))
    assert second[0] == first_ok[0]
    assert second[2] == first_ok[1]
    assert _run_ids(second[1]) == _run_ids_of(first_shards[1])
    assert [row.status for answer in second for row in answer.rows if row.status == "lost"] == []
    assert sorted(row.index for answer in second for row in answer.rows) == list(range(ITEMS))
    inline = execute(
        (master_shard(halt_on_error=False, count=ITEMS),),
        executors.InlineExecutor(),
        engine=None,
    )
    assert isinstance(inline[0], ShardResult)
    by_index = {row.index: row.status for row in inline[0].rows}
    assert {row.index: row.status for answer in second for row in answer.rows} == by_index
    # the real pool: threads, real `_launch`, the real worker as a process
    pooled = execute(
        split_shard(master_shard(halt_on_error=False, count=ITEMS), 2),
        LocalPoolExecutor(workers=2),
        engine=None,
    )
    assert {row.index: row.status for answer in _answers(pooled) for row in answer.rows} == by_index


def _result_of(work: Path, number: int) -> ShardResult:
    """Read the result a task wrote, without its binding.

    Args:
        work (Path): The work directory.
        number (int): The shard number.

    Returns:
        ShardResult: The rows of ``result-<number>.json``.
    """
    return ResultFile.model_validate_json(result_path(work, number).read_bytes()).result


def _plant(work: Path, number: int, result: ShardResult, *, bound_to: bytes | None = None) -> None:
    """Write a result file as a writer of the work directory could.

    Args:
        work (Path): The work directory.
        number (int): The shard number.
        result (ShardResult): The rows to plant.
        bound_to (bytes | None): The shard bytes the binding names; None is the shard file on
            disk, so that only the rows can make the file wrong.
    """
    shard_bytes = shard_path(work, number).read_bytes() if bound_to is None else bound_to
    planted = ResultFile(shard_sha256=shard_digest(shard_bytes), result=result)
    result_path(work, number).write_text(planted.model_dump_json())


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _tampered(shard: Shard) -> Shard:
    """Change the data of the first item of a shard and keep its indices, ids and labels.

    Args:
        shard (Shard): The shard on disk.

    Returns:
        Shard: The same shard with the first y value of the first item doubled plus one.
    """
    first = shard.items[0]
    changed = first.model_copy(update={"y": (first.y[0] * 2.0 + 1.0, *first.y[1:])})
    return shard.model_copy(update={"items": (changed, *shard.items[1:])})


def test_the_shard_digest_is_the_sha256_of_the_bytes() -> None:
    assert shard_digest(b"abc") == (
        "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_the_work_directory_is_private_and_its_files_are_owner_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCluster().install(monkeypatch)
    _answers(execute(_shards(), _executor(tmp_path), engine=None, batch_key=KEY))
    work = tmp_path / "work"
    assert _mode(work) == 0o700
    assert _mode(work / "results") == 0o700
    names = sorted(_files(work))
    assert names == [
        "manifest.json",
        "results/ledger-0.jsonl",
        "results/ledger-1.jsonl",
        "results/ledger-2.jsonl",
        "results/result-0.json",
        "results/result-1.json",
        "results/result-2.json",
        "shard-0.json",
        "shard-1.json",
        "shard-2.json",
        "submit.sh",
    ]
    assert {name: _mode(work / name) for name in names} == dict.fromkeys(names, 0o600)


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_an_existing_work_directory_that_others_can_open_is_made_private(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    work.chmod(0o777)
    FakeCluster().install(monkeypatch)
    _answers(execute(_shards(), _executor(tmp_path), engine=None, batch_key=KEY))
    assert _mode(work) == 0o700


def test_a_work_directory_that_cannot_be_made_private_is_refused_without_the_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCluster().install(monkeypatch)

    def denied(_path: Path, _mode: int) -> None:
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(executors, "_chmod", denied)
    with pytest.raises(SlurmError) as caught:
        execute(_shards(), _executor(tmp_path), engine=None, batch_key=KEY)
    assert caught.value.problem.startswith("the work directory cannot be made private: ")
    assert str(tmp_path) not in str(caught.value)
    assert not (tmp_path / "work" / "manifest.json").exists()


def test_a_planted_result_whose_shard_digest_differs_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCluster().install(monkeypatch)
    executor = _executor(tmp_path)
    first = _answers(execute(_shards(), executor, engine=None, batch_key=KEY))
    work = tmp_path / "work"
    _plant(work, 0, first[0], bound_to=b"another shard")
    again = FakeCluster(skip=[0])
    again.install(monkeypatch)
    done = execute(_shards(), executor, engine=None, batch_key=KEY)
    assert [call[1] for call in again.sbatch_calls()] == ["--array=0"]
    ids = _run_ids_of(Shard.model_validate_json(shard_path(work, 0).read_bytes()))
    assert done[0] == ShardLost(
        reason="result-0.json is bound to another shard: its shard SHA-256 differs from "
        "shard-0.json",
        run_ids=ids,
    )
    assert done[1:] == tuple(first[1:])


def test_a_result_of_a_shard_swapped_while_the_job_ran_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cluster = FakeCluster()
    cluster.install(monkeypatch)
    work = tmp_path / "work"

    def swap_then_launch(
        argv: Sequence[str], settings: Mapping[str, str], *, timeout: float | None = None
    ) -> Completed:
        if Path(argv[0]).name == "sbatch":
            kept = Shard.model_validate_json(shard_path(work, 1).read_bytes())
            shard_path(work, 1).write_text(_tampered(kept).model_dump_json())
        return cluster.launch(argv, settings, timeout=timeout)

    monkeypatch.setattr(executors, "_launch", swap_then_launch)
    done = execute(_shards(), _executor(tmp_path), engine=None, batch_key=KEY)
    assert isinstance(done[1], ShardLost)
    assert done[1].reason == (
        "result-1.json is bound to another shard: its shard SHA-256 differs from shard-1.json"
    )
    assert [type(answer) for answer in done] == [ShardResult, ShardLost, ShardResult]


def test_a_kept_shard_file_whose_data_were_changed_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCluster().install(monkeypatch)
    executor = _executor(tmp_path)
    execute(_shards(), executor, engine=None, batch_key=KEY)
    work = tmp_path / "work"
    kept = Shard.model_validate_json(shard_path(work, 2).read_bytes())
    shard_path(work, 2).write_text(_tampered(kept).model_dump_json())
    _plant(work, 2, _result_of(work, 2))
    again = FakeCluster()
    again.install(monkeypatch)
    with pytest.raises(SlurmError) as caught:
        execute(_shards(), executor, engine=None, batch_key=KEY)
    assert caught.value.problem == "shard-2.json differs from this batch's shard 2"
    assert again.calls == []


def test_a_kept_shard_file_with_other_settings_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCluster().install(monkeypatch)
    executor = _executor(tmp_path)
    execute(_shards(), executor, engine=None, batch_key=KEY)
    work = tmp_path / "work"
    kept = Shard.model_validate_json(shard_path(work, 0).read_bytes())
    shard_path(work, 0).write_text(
        kept.model_copy(update={"halt_on_error": True}).model_dump_json()
    )
    with pytest.raises(SlurmError, match="differs from this batch's shard 0"):
        execute(_shards(), executor, engine=None, batch_key=KEY)


def test_a_kept_shard_file_in_another_spelling_of_the_same_json_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCluster().install(monkeypatch)
    executor = _executor(tmp_path)
    execute(_shards(), executor, engine=None, batch_key=KEY)
    work = tmp_path / "work"
    shard_path(work, 1).write_text(shard_path(work, 1).read_text() + "\n")
    with pytest.raises(SlurmError, match="differs from this batch's shard 1"):
        execute(_shards(), executor, engine=None, batch_key=KEY)


def test_a_result_file_without_a_binding_is_not_a_shard_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCluster().install(monkeypatch)
    executor = _executor(tmp_path)
    first = _answers(execute(_shards(), executor, engine=None, batch_key=KEY))
    work = tmp_path / "work"
    result_path(work, 1).write_text(first[1].model_dump_json())
    FakeCluster(skip=[1]).install(monkeypatch)
    done = execute(_shards(), executor, engine=None, batch_key=KEY)
    assert isinstance(done[1], ShardLost)
    assert done[1].reason.startswith("result-1.json is not a shard result: ")


@pytest.mark.skipif(os.name != "posix", reason="symbolic links")
def test_a_result_directory_that_is_a_link_is_refused_and_its_target_keeps_its_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work, outside = tmp_path / "work", tmp_path / "outside"
    work.mkdir()
    outside.mkdir()
    outside.chmod(0o755)
    (work / "results").symlink_to(outside)
    FakeCluster().install(monkeypatch)
    shard = master_shard(halt_on_error=False, count=1, failing=0)
    with pytest.raises(SlurmError, match="the result directory results is a link"):
        execute((shard,), SlurmExecutor(work_dir=work, shards=1), engine=None, batch_key=KEY)
    assert _mode(outside) == 0o755


@pytest.mark.parametrize("kind", ["inline", "local_pool"])
def test_no_shards_give_no_answers(kind: str) -> None:
    executor = InlineExecutor() if kind == "inline" else LocalPoolExecutor()
    assert execute((), executor, engine=None) == ()
