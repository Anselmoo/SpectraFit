"""The shard, the run directory and the worker entry: what a pool or an array task runs.

`main(argv, environ, stopping)` is the body of ``python -I -m spectrafit.fitting._worker``. The
environment names a run manifest and a shard of it; the worker writes the run ledger and
``result-<k>.json`` into the run's result directory. Bad input gives a non-zero exit code and a
client-safe line on standard error, never a traceback. The one subprocess test here is
`test_worker_subprocess_smoke`; signals, kills and the confinement of the writes are in
`tests/test_fit_slurm_restart.py`.
"""

import functools
import json
import math
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Final, NoReturn

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError
from tests.batch_fixtures import (
    items,
    masked_item,
    never_stopping,
    run_directory,
    spectrum,
    starved_item,
    template,
    worker_environment,
)

from spectrafit.fitting import TrfSettings
from spectrafit.fitting._run_directory import ledger_path, record_row, recorded_rows
from spectrafit.fitting._shard import (
    ResultFile,
    Shard,
    ShardLost,
    ShardResult,
    ShardRow,
    WorkItem,
    halted_reason,
    result_path,
    round_robin,
    run_shard,
    shard_digest,
    shard_path,
    split_shard,
    work_item,
)
from spectrafit.fitting._worker import EXIT_BAD_INPUT, main
from spectrafit.fitting.batch import BatchItem
from spectrafit.fitting.linearisation import TAU_DEFAULT
from spectrafit.fitting.seed import PeakFinding
from spectrafit.project.identities import Digest, new_run_id

TIMEOUT_SECONDS: Final = 120.0


def _shard(batch: tuple[BatchItem, ...], *, halt_on_error: bool = False) -> Shard:
    """Build a shard of the batch with the test template and fresh run ids.

    Args:
        batch (tuple[BatchItem, ...]): The items, in input order.
        halt_on_error (bool): The shard's halt flag.

    Returns:
        Shard: One work item per batch item, indices 0 to n - 1.
    """
    return Shard(
        models=(template(),),
        items=tuple(
            work_item(index, item.label, new_run_id(), 0, item.data)
            for index, item in enumerate(batch)
        ),
        settings=TrfSettings(),
        seed_policy="template",
        halt_on_error=halt_on_error,
        tau=TAU_DEFAULT,
    )


def _json(shard: Shard) -> bytes:
    return shard.model_dump_json().encode()


def _with(shard: Shard, **changes: object) -> Shard:
    """Return the shard with some fields replaced, validated again.

    Args:
        shard (Shard): The shard.
        **changes (object): Field names and their new values.

    Returns:
        Shard: The validated copy.
    """
    return Shard.model_validate({**shard.model_dump(), **changes})


def test_a_nan_at_a_masked_point_survives_the_json_round_trip() -> None:
    shard = _shard((masked_item("masked"), *items(1)))
    text = shard.model_dump_json()
    assert "NaN" in text
    again = Shard.model_validate_json(text)
    assert again.model_dump_json() == text
    data = again.items[0].fit_data()
    assert data.masked == (3,)
    assert data.y[3] != data.y[3]
    assert data.sigma is not None
    assert data.sigma[3] != data.sigma[3]
    assert data.y[0] == spectrum(0).y[0]


def test_a_work_item_rebuilds_the_fit_data_it_was_made_from() -> None:
    data = spectrum(4)
    item = work_item(7, "seven", new_run_id(), 0, data)
    assert item.fit_data() == data
    assert (item.index, item.label, item.model_index) == (7, "seven", 0)


def test_a_work_item_with_bad_data_is_refused_when_it_is_parsed() -> None:
    good = work_item(0, "a", new_run_id(), 0, spectrum(0))
    with pytest.raises(ValidationError):
        WorkItem.model_validate({**good.model_dump(), "y": good.y[:-1]})


@pytest.mark.parametrize("reverse", [False, True])
def test_a_shard_refuses_repeated_or_unordered_indices(*, reverse: bool) -> None:
    shard = _shard(items(3))
    bad = shard.items[::-1] if reverse else (shard.items[0], shard.items[0])
    with pytest.raises(ValidationError, match="indices"):
        _with(shard, items=bad)


def test_a_shard_refuses_a_model_index_outside_its_models() -> None:
    shard = _shard(items(2))
    moved = shard.items[0].model_copy(update={"model_index": 1})
    with pytest.raises(ValidationError, match="model"):
        _with(shard, items=(moved, shard.items[1]))


def test_a_shard_refuses_no_items_and_an_unknown_format() -> None:
    shard = _shard(items(1))
    with pytest.raises(ValidationError):
        _with(shard, items=())
    with pytest.raises(ValidationError):
        _with(shard, format=2)
    with pytest.raises(ValidationError):
        _with(shard, seed_policy="previous")


def test_work_files_are_named_by_the_shard_number(tmp_path: Path) -> None:
    assert shard_path(tmp_path, 3) == tmp_path / "shard-3.json"
    assert result_path(tmp_path, 12) == tmp_path / "results" / "result-12.json"
    assert ledger_path(tmp_path, 12) == tmp_path / "results" / "ledger-12.jsonl"


def test_a_shard_row_refuses_a_status_that_does_not_match_its_result() -> None:
    with pytest.raises(ValidationError):
        ShardRow(index=0, label="a", run_id=new_run_id(), status="ok", reason=None, result=None)
    with pytest.raises(ValidationError):
        ShardRow(index=0, label="a", run_id=new_run_id(), status="failed", reason=None, result=None)


def test_a_shard_lost_names_a_reason_and_may_carry_the_run_ids_of_its_items() -> None:
    assert ShardLost(reason="the worker exited").reason == "the worker exited"
    assert ShardLost(reason="the worker exited").run_ids == ()
    ids = (new_run_id(), new_run_id())
    assert ShardLost(reason="gone", run_ids=ids).run_ids == ids
    with pytest.raises(ValidationError):
        ShardLost(reason="")
    with pytest.raises(ValidationError):
        ShardLost(reason="gone", run_ids=("not an id",))


def test_every_row_of_a_shard_result_carries_the_label_of_its_item() -> None:
    shard = _shard((*items(2), starved_item("bad"), *items(1, first=7)), halt_on_error=True)
    done = run_shard(shard, engine=None)
    assert [row.label for row in done.rows] == [item.label for item in shard.items]
    assert [row.status for row in done.rows] == ["ok", "ok", "failed", "cancelled"]


def test_a_shard_row_needs_a_label() -> None:
    with pytest.raises(ValidationError):
        ShardRow.model_validate(
            {"index": 0, "run_id": new_run_id(), "status": "cancelled", "reason": "x"}
        )
    with pytest.raises(ValidationError):
        ShardRow(index=0, label="", run_id=new_run_id(), status="cancelled", reason="x")


@given(n_items=st.integers(0, 200), n_shards=st.integers(1, 40))
def test_round_robin_puts_item_i_into_shard_i_mod_n(n_items: int, n_shards: int) -> None:
    groups = round_robin(n_items, n_shards)
    assert len(groups) == min(n_items, n_shards)
    assert sorted(index for group in groups for index in group) == list(range(n_items))
    for position, group in enumerate(groups):
        assert group
        assert all(index % n_shards == position for index in group)
        assert list(group) == sorted(group)


def test_round_robin_refuses_no_shards() -> None:
    with pytest.raises(ValueError, match="n_shards"):
        round_robin(3, 0)


def test_split_shard_deals_the_items_out_in_turn() -> None:
    shard = _shard(items(7), halt_on_error=True)
    parts = split_shard(shard, 3)
    assert [[item.index for item in part.items] for part in parts] == [[0, 3, 6], [1, 4], [2, 5]]
    assert [item.run_id for part in parts for item in part.items if item.index == 4] == [
        shard.items[4].run_id
    ]
    for part in parts:
        assert part.models == shard.models
        assert part.settings == shard.settings
        assert part.halt_on_error is True
        assert part.tau == shard.tau
    assert len(split_shard(_shard(items(2)), 5)) == 2


def test_run_shard_returns_one_row_per_item_and_continues_on_failure() -> None:
    shard = _shard((*items(1), starved_item("bad"), *items(1, first=1)))
    done = run_shard(shard, engine=None)
    assert [row.index for row in done.rows] == [0, 1, 2]
    assert [row.run_id for row in done.rows] == [item.run_id for item in shard.items]
    assert [row.status for row in done.rows] == ["ok", "failed", "ok"]
    assert done.rows[1].reason is not None
    assert "Next step: " in done.rows[1].reason


def test_run_shard_with_halt_stops_computing_but_still_returns_every_row() -> None:
    shard = _shard((*items(1), starved_item("bad"), *items(2, first=1)), halt_on_error=True)
    done = run_shard(shard, engine=None)
    assert [row.index for row in done.rows] == [0, 1, 2, 3]
    assert [row.status for row in done.rows] == ["ok", "failed", "cancelled", "cancelled"]
    assert done.rows[2].reason == halted_reason(1, "bad")
    assert done.rows[2].result is None


def test_the_halted_reason_names_the_item_and_the_flag() -> None:
    assert halted_reason(4, "s4") == "halted after item 4 's4' failed (halt_on_error=True)"


def _run(manifest: Path, number: int = 0, *argv: str) -> tuple[int, str]:
    """Run the worker entry in this process on a run directory.

    Args:
        manifest (Path): The absolute path of the manifest.
        number (int): The shard number.
        *argv (str): Arguments, which the worker must refuse.

    Returns:
        tuple[int, str]: Exit code and standard error text.
    """
    return main(argv, worker_environment(manifest, number), never_stopping)


def _finished(manifest: Path, number: int = 0) -> ShardResult:
    """Run a shard that must finish and read its rows back.

    Args:
        manifest (Path): The absolute path of the manifest.
        number (int): The shard number.

    Returns:
        ShardResult: The rows of the result file.
    """
    assert _run(manifest, number) == (0, "")
    return ResultFile.model_validate_json(result_path(manifest.parent, number).read_bytes()).result


def _refused(manifest: Path, number: int = 0, *argv: str) -> str:
    """Run the worker on an input it must refuse and check the form of the refusal.

    Args:
        manifest (Path): The absolute path of the manifest.
        number (int): The shard number.
        *argv (str): Arguments.

    Returns:
        str: The line on standard error.
    """
    code, err = _run(manifest, number, *argv)
    assert code == EXIT_BAD_INPUT
    assert "Next step: " in err
    assert "Traceback" not in err
    assert len(err.splitlines()) == 1
    assert str(manifest.parent) not in err
    assert not result_path(manifest.parent, number).exists()
    return err


def test_the_worker_writes_the_rows_of_run_shard(tmp_path: Path) -> None:
    shard = _shard((*items(1), starved_item("bad"), *items(1, first=1)))
    done = _finished(run_directory(tmp_path / "run", (shard,)))
    assert [row.status for row in done.rows] == ["ok", "failed", "ok"]
    assert done.model_dump_json() == run_shard(shard, engine=None).model_dump_json()


def test_a_propose_shard_returns_its_patches_through_json(tmp_path: Path) -> None:
    shard = _with(
        _shard(items(2)),
        seed_policy="propose",
        finding=PeakFinding(prominence_sigma=5.0).model_dump(),
    )
    assert Shard.model_validate_json(_json(shard)).finding == PeakFinding(prominence_sigma=5.0)
    done = _finished(run_directory(tmp_path / "run", (shard,)))
    assert all(len(row.patches) == 3 for row in done.rows)
    assert done.model_dump_json() == run_shard(shard, engine=None).model_dump_json()


def test_a_masked_item_runs_through_the_worker_and_its_row_reads_back(tmp_path: Path) -> None:
    """A masked item is fitted, and its result, which holds a masked NaN, survives the JSON.

    The core adapter drops the masked point before the engine. The result still
    carries the request with the NaN at the masked index; JSON writes it as ``null`` and
    `FitData` reads it back as NaN at a masked index, so the row reads back from the result file
    and from the run ledger, and writes the same text again.
    """
    shard = _shard((masked_item("masked"),))
    manifest = run_directory(tmp_path / "run", (shard,))
    done = _finished(manifest)
    row = done.rows[0]
    assert row.status in {"ok", "warning"}
    assert row.result is not None
    data = row.result.request.data
    assert data.masked == (3,)
    assert math.isnan(data.y[3])
    assert row.result.outcome.dof == len(data.x) - 1 - 4
    text = done.model_dump_json()
    assert text == run_shard(shard, engine=None).model_dump_json()
    digest = shard_digest(shard_path(manifest.parent, 0).read_bytes())
    kept = recorded_rows(ledger_path(manifest.parent, 0), shard, digest)
    assert ShardResult(rows=(kept[0],)).model_dump_json() == text


def test_the_worker_reads_its_own_shard_and_writes_only_into_the_result_directory(
    tmp_path: Path,
) -> None:
    shards = split_shard(_shard(items(4)), 2)
    manifest = run_directory(tmp_path / "run", shards)
    done = _finished(manifest, 1)
    run = manifest.parent
    assert sorted(path.relative_to(run).as_posix() for path in run.rglob("*")) == [
        "manifest.json",
        "results",
        "results/ledger-1.jsonl",
        "results/result-1.json",
        "shard-0.json",
        "shard-1.json",
    ]
    written = ResultFile.model_validate_json(result_path(run, 1).read_bytes())
    assert written.shard_sha256 == shard_digest(shard_path(run, 1).read_bytes())
    assert done.model_dump_json() == run_shard(shards[1], engine=None).model_dump_json()


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_the_worker_writes_its_files_for_the_owner_only(tmp_path: Path) -> None:
    manifest = run_directory(tmp_path / "run", (_shard(items(1)),))
    _finished(manifest)
    for path in (result_path(manifest.parent, 0), ledger_path(manifest.parent, 0)):
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_the_worker_replaces_an_old_result_file(tmp_path: Path) -> None:
    manifest = run_directory(tmp_path / "run", (_shard(items(1)),))
    result_path(manifest.parent, 0).write_text("old", "utf-8")
    assert len(_finished(manifest).rows) == 1


def test_a_failed_write_leaves_no_result_file_and_no_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = run_directory(tmp_path / "run", (_shard(items(1)),))

    def refuse(_source: Path, _target: Path) -> NoReturn:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "replace", refuse)
    assert "result-0.json cannot be written" in _refused(manifest)
    results = result_path(manifest.parent, 0).parent
    assert [path.name for path in results.iterdir()] == ["ledger-0.jsonl"]


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"not json",
        b"[]",
        b'{"format": 2}',
        b'{"format": 1, "models": [], "items": [], "unknown": 1}',
    ],
    ids=["empty", "not-json", "not-an-object", "other-format", "unknown-field"],
)
@pytest.mark.parametrize("name", ["manifest.json", "shard-0.json"])
def test_a_malformed_input_file_gives_an_exit_code_and_a_client_safe_line(
    tmp_path: Path, name: str, content: bytes
) -> None:
    manifest = run_directory(tmp_path / "run", (_shard(items(1)),))
    (manifest.parent / name).write_bytes(content)
    assert name in _refused(manifest)


@pytest.mark.parametrize(
    "change",
    [
        {"shards": []},
        {"shards": ["../shard-0.json"]},
        {"shards": ["/etc/shard-0.json"]},
        {"shards": ["sub/shard-0.json"]},
        {"shards": ["shard-00.json"]},
        {"shards": ["shard-0.json\n"]},
        {"results": ".."},
        {"results": "/outside"},
    ],
    ids=[
        *("no shard", "a shard above", "an absolute shard", "a shard below", "a padded number"),
        *("a newline", "results above", "absolute results"),
    ],
)
def test_a_manifest_cannot_lead_a_worker_out_of_its_run_directory(
    tmp_path: Path, change: dict[str, str | list[str]]
) -> None:
    manifest = run_directory(tmp_path / "run", (_shard(items(1)),))
    document = {**json.loads(manifest.read_text()), **change}
    manifest.write_text(json.dumps(document))
    assert "manifest.json is not a run manifest" in _refused(manifest)


def test_an_item_with_bad_data_names_the_cause_and_leaks_no_input(tmp_path: Path) -> None:
    shard = _shard(items(2))
    manifest = run_directory(tmp_path / "run", (shard,))
    document = json.loads(_json(shard))
    document["items"][1]["y"] = document["items"][1]["y"][:-1]
    shard_path(manifest.parent, 0).write_text(json.dumps(document))
    err = _refused(manifest)
    assert "items.1" in err
    assert "x has 41 points but y has 40" in err
    assert "input_value" not in err
    assert "errors.pydantic.dev" not in err


@pytest.mark.parametrize("argv", [("--shard-dir", "a"), ("--unknown",), ("extra",), ("",)], ids=str)
def test_any_argument_is_refused(tmp_path: Path, argv: tuple[str, ...]) -> None:
    manifest = run_directory(tmp_path / "run", (_shard(items(1)),))
    err = _refused(manifest, 0, *argv)
    assert f"the worker takes no arguments, got {len(argv)}" in err
    assert "SPECTRAFIT_RUN_MANIFEST" in err


@pytest.mark.parametrize(
    "task",
    [None, "x", "-1", "1.5", "", "\u00b2"],
    ids=["unset", "a letter", "negative", "a fraction", "empty", "superscript two"],
)
@pytest.mark.parametrize("name", ["SLURM_ARRAY_TASK_ID", "JOB_COMPLETION_INDEX"])
def test_the_worker_needs_a_shard_number(tmp_path: Path, name: str, task: str | None) -> None:
    manifest = run_directory(tmp_path / "run", (_shard(items(1)),))
    environ = {"SPECTRAFIT_RUN_MANIFEST": str(manifest)}
    if task is not None:
        environ[name] = task
    code, err = main([], environ, never_stopping)
    assert code == EXIT_BAD_INPUT
    expected = "SLURM_ARRAY_TASK_ID" if task is None else name
    assert f"{expected} is not set to a non-negative integer" in err
    assert "Next step: " in err
    assert str(tmp_path) not in err


@pytest.mark.parametrize(
    ("environ", "number"),
    [
        ({"SLURM_ARRAY_TASK_ID": "1"}, 1),
        ({"JOB_COMPLETION_INDEX": "1"}, 1),
        ({"SLURM_ARRAY_TASK_ID": "0", "JOB_COMPLETION_INDEX": "1"}, 0),
    ],
    ids=["slurm", "kubernetes", "slurm-wins"],
)
def test_the_shard_number_comes_from_slurm_or_a_kubernetes_indexed_job(
    tmp_path: Path, environ: dict[str, str], number: int
) -> None:
    manifest = run_directory(tmp_path / "run", split_shard(_shard(items(2)), 2))
    assert main([], {"SPECTRAFIT_RUN_MANIFEST": str(manifest), **environ}, never_stopping)[0] == 0
    assert result_path(manifest.parent, number).is_file()
    assert not result_path(manifest.parent, 1 - number).exists()


@pytest.mark.parametrize("task", ["2", "3", "9" * 5000], ids=["count", "above", "huge"])
def test_a_shard_number_the_manifest_does_not_name_is_refused(tmp_path: Path, task: str) -> None:
    manifest = run_directory(tmp_path / "run", split_shard(_shard(items(2)), 2))
    code, err = main(
        [], {"SPECTRAFIT_RUN_MANIFEST": str(manifest), "SLURM_ARRAY_TASK_ID": task}, never_stopping
    )
    assert code == EXIT_BAD_INPUT
    assert "the manifest names 2 shards" in err
    assert "use shard numbers 0 to 1" in err
    assert len(err) < 300


@pytest.mark.parametrize(
    "value",
    [None, "", "run/manifest.json", "/run\0/manifest.json"],
    ids=["unset", "empty", "relative", "a zero byte"],
)
def test_the_manifest_variable_must_hold_an_absolute_path(value: str | None) -> None:
    environ = {"SLURM_ARRAY_TASK_ID": "0"}
    if value is not None:
        environ["SPECTRAFIT_RUN_MANIFEST"] = value
    code, err = main([], environ, never_stopping)
    assert code == EXIT_BAD_INPUT
    assert "SPECTRAFIT_RUN_MANIFEST is not set to an absolute path" in err


@pytest.mark.parametrize("name", ["manifest.json", "shard-0.json"])
def test_a_missing_input_file_is_named_by_its_file_name_only(tmp_path: Path, name: str) -> None:
    manifest = run_directory(tmp_path / "run", (_shard(items(1)),))
    (manifest.parent / name).unlink()
    assert f"{name} cannot be read" in _refused(manifest)


@pytest.mark.skipif(os.name != "posix", reason="symbolic links")
@pytest.mark.parametrize("kind", ["missing", "link"])
def test_a_result_directory_that_is_missing_or_a_link_is_refused_before_any_fit(
    tmp_path: Path, kind: str
) -> None:
    manifest = run_directory(tmp_path / "run", (_shard(items(1)),))
    results = manifest.parent / "results"
    results.rmdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    if kind == "link":
        results.symlink_to(outside)
    assert "the result directory results is missing or is a link" in _refused(manifest)
    assert list(outside.iterdir()) == []


@pytest.mark.skipif(os.name != "posix", reason="symbolic links")
def test_a_ledger_file_that_is_a_link_is_refused(tmp_path: Path) -> None:
    manifest = run_directory(tmp_path / "run", (_shard(items(1)),))
    outside = tmp_path / "outside.jsonl"
    outside.write_text("mine")
    ledger_path(manifest.parent, 0).symlink_to(outside)
    assert "ledger-0.jsonl cannot be written" in _refused(manifest)
    assert outside.read_text() == "mine"


def test_a_ledger_that_cannot_be_read_is_refused(tmp_path: Path) -> None:
    manifest = run_directory(tmp_path / "run", (_shard(items(1)),))
    ledger_path(manifest.parent, 0).mkdir()
    assert "ledger-0.jsonl cannot be read" in _refused(manifest)


def _recorded(tmp_path: Path, shard: Shard) -> tuple[Path, Digest, list[bytes]]:
    """Finish a shard and give what its run ledger holds.

    Args:
        tmp_path (Path): The test's directory.
        shard (Shard): The shard.

    Returns:
        tuple[Path, Digest, list[bytes]]: The ledger file, the digest of the shard file and the
            lines, each with its newline.
    """
    manifest = run_directory(tmp_path / "run", (shard,))
    _finished(manifest)
    path = ledger_path(manifest.parent, 0)
    digest = shard_digest(shard_path(manifest.parent, 0).read_bytes())
    return path, digest, path.read_bytes().splitlines(keepends=True)


def test_the_run_ledger_has_one_bound_line_per_finished_fit_and_none_for_a_cancelled_item(
    tmp_path: Path,
) -> None:
    shard = _shard((*items(1), starved_item("bad"), *items(2, first=1)), halt_on_error=True)
    path, digest, lines = _recorded(tmp_path, shard)
    documents = [json.loads(line) for line in lines]
    assert [document["row"]["status"] for document in documents] == ["ok", "failed"]
    assert {document["shard_sha256"] for document in documents} == {digest}
    assert [set(document) for document in documents] == [{"format", "shard_sha256", "row"}] * 2
    expected = run_shard(shard, engine=None).rows[:2]
    assert [
        ShardRow.model_validate(document["row"]).model_dump_json() for document in documents
    ] == [row.model_dump_json() for row in expected]
    assert sorted(recorded_rows(path, shard, digest)) == [0, 1]


def test_a_ledger_line_counts_only_if_it_is_whole_bound_and_answers_for_an_item(
    tmp_path: Path,
) -> None:
    """Each kind of line that must not count, alone in the file: no row comes back."""
    shard = _shard(items(2))
    path, digest, lines = _recorded(tmp_path, shard)
    document = json.loads(lines[0])
    row = document["row"]
    not_fitted = {**row, "result": None, "reason": "x"}
    bad = [
        lines[0][: len(lines[0]) // 2],
        json.dumps({**document, "format": 2}).encode(),
        json.dumps({**document, "shard_sha256": shard_digest(b"other")}).encode(),
        json.dumps({**document, "row": {**row, "index": 7}}).encode(),
        json.dumps({**document, "row": {**row, "index": 1}}).encode(),
        json.dumps({**document, "row": {**row, "label": "other"}}).encode(),
        json.dumps({**document, "row": {**row, "run_id": new_run_id()}}).encode(),
        json.dumps({**document, "row": {**not_fitted, "status": "cancelled"}}).encode(),
        json.dumps({**document, "row": {**not_fitted, "status": "lost"}}).encode(),
        b"\xff\xfe",
        b"",
    ]
    for text in bad:
        path.write_bytes(text + b"\n")
        assert recorded_rows(path, shard, digest) == {}, text[:80]
    path.write_bytes(b"\n".join(bad) + b"\n" + lines[1])
    assert list(recorded_rows(path, shard, digest)) == [1]
    assert recorded_rows(path.with_name("missing"), shard, digest) == {}


def test_the_first_line_of_an_item_stands(tmp_path: Path) -> None:
    shard = _shard(items(1))
    path, digest, lines = _recorded(tmp_path, shard)
    failed = (
        run_shard(shard, engine=None)
        .rows[0]
        .model_copy(update={"status": "failed", "result": None, "reason": "later"})
    )
    record_row(path, failed, digest)
    assert len(path.read_bytes().splitlines()) == 2
    assert path.read_bytes().startswith(lines[0])
    assert recorded_rows(path, shard, digest)[0].status == "ok"


@given(cut=st.data())
def test_a_ledger_cut_at_any_byte_gives_back_exactly_the_whole_lines(cut: st.DataObject) -> None:
    """A kill can end the file anywhere; the next append must still stand on its own line."""
    shard, rows = _cut_shard()
    digest = shard_digest(b"shard")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "ledger-0.jsonl"
        for row in rows[:2]:
            record_row(path, row, digest)
        data = path.read_bytes()
        end = cut.draw(st.integers(0, len(data)))
        path.write_bytes(data[:end])
        # a line is whole as soon as its closing brace is there, with or without the newline
        whole = sum(end >= len(data[: at + 1]) - 1 for at in _newlines(data))
        assert sorted(recorded_rows(path, shard, digest)) == list(range(whole))
        record_row(path, rows[2], digest)
        assert sorted(recorded_rows(path, shard, digest)) == [*range(whole), 2]


def _newlines(data: bytes) -> list[int]:
    return [at for at, byte in enumerate(data) if byte == ord("\n")]


@functools.cache
def _cut_shard() -> tuple[Shard, tuple[ShardRow, ...]]:
    """Build three items that `fit_spectrum` refuses, so that their rows are short.

    Returns:
        tuple[Shard, tuple[ShardRow, ...]]: The shard and its rows.
    """
    shard = _shard(tuple(starved_item(f"bad{number}") for number in range(3)))
    return shard, run_shard(shard, engine=None).rows


def test_worker_subprocess_smoke(tmp_path: Path) -> None:
    shard = _shard((*items(1), starved_item("bad")))
    manifest = run_directory(tmp_path / "run", (shard,))
    environ = {**os.environ, **worker_environment(manifest, 0)}
    command = [sys.executable, "-I", "-m", "spectrafit.fitting._worker"]
    finished = subprocess.run(  # noqa: S603  # our own interpreter and module, no shell
        command, env=environ, capture_output=True, timeout=TIMEOUT_SECONDS, check=False
    )
    assert (finished.returncode, finished.stdout, finished.stderr) == (0, b"", b"")
    done = ResultFile.model_validate_json(result_path(manifest.parent, 0).read_bytes()).result
    assert [row.status for row in done.rows] == ["ok", "failed"]
    assert done.model_dump_json() == run_shard(shard, engine=None).model_dump_json()
    bad = subprocess.run(  # noqa: S603  # the same, with a shard number that does not exist
        command,
        env={**environ, "SLURM_ARRAY_TASK_ID": "1"},
        capture_output=True,
        timeout=TIMEOUT_SECONDS,
        check=False,
    )
    assert bad.returncode == EXIT_BAD_INPUT
    assert bad.stdout == b""
    assert b"Next step: " in bad.stderr
