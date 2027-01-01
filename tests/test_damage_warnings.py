"""Damaged data that a program passes over is a warning, which no log level hides.

Two kinds: an object of the store the document index cannot read, and a line of the run ledger of
a batch that is no whole entry. The data is passed over, and the warning says so.
"""

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest
from tests.batch_fixtures import items, never_stopping, run_directory, worker_environment
from tests.test_fit_worker import TIMEOUT_SECONDS, _shard
from tests.test_settings_state import _bare_logging
from tests.test_show_result_repairs import _fit, _object, _project

from spectrafit.cli import main
from spectrafit.errors import set_program_log_level, warnings_on_stderr
from spectrafit.fitting._run_directory import ledger_path, recorded_rows
from spectrafit.fitting._shard import result_path, shard_digest, shard_path
from spectrafit.fitting._worker import main as run_worker
from spectrafit.project.document_index import DocumentSearch, refresh_index

BROKEN: bytes = b'{"format":1,"private text\n'


@pytest.fixture(autouse=True)
def _no_project_from_outside(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SPECTRAFIT_PROJECT", raising=False)


def test_an_object_the_index_cannot_read_is_a_warning_at_every_level(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    session = _project(tmp_path, "a")
    lost = _fit(session, "a")
    (tmp_path / "spectrafit.toml").write_text('[project]\nlog_level = "error"\n', "utf-8")
    search = ("project", "find-documents", "--project", str(tmp_path), "--json")
    _bare_logging(monkeypatch)
    capsys.readouterr()
    assert main(list(search)) == 0
    assert capsys.readouterr().err == ""
    stored = _object(tmp_path, lost)
    stored.write_bytes(stored.read_bytes()[:100])
    assert main(list(search)) == 0
    out, err = capsys.readouterr()
    assert DocumentSearch.model_validate_json(out).unreadable == (lost,)
    (line,) = err.splitlines()
    assert line.startswith("the index holds no record of an object: ")
    assert lost in line
    with warnings_on_stderr():
        set_program_log_level("error")
        refresh_index(session)
    assert capsys.readouterr().err.splitlines() == [line]


def _batch(folder: Path) -> tuple[Path, list[bytes]]:
    """Run a batch of two fits and take away its result file, as if it had been stopped.

    Args:
        folder (Path): The run directory to make.

    Returns:
        tuple[Path, list[bytes]]: The manifest, and the two lines of the run ledger.
    """
    manifest = run_directory(folder, (_shard(items(2)),))
    assert run_worker([], worker_environment(manifest, 0), never_stopping) == (0, "")
    result_path(manifest.parent, 0).unlink()
    return manifest, ledger_path(manifest.parent, 0).read_bytes().splitlines(keepends=True)


def test_a_line_of_the_run_ledger_that_is_passed_over_is_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    manifest, lines = _batch(tmp_path / "run")
    path = ledger_path(manifest.parent, 0)
    digest = shard_digest(shard_path(manifest.parent, 0).read_bytes())
    shard = _shard(items(2))
    whole = json.loads(lines[0])
    of_another_shard = json.dumps({**whole, "shard_sha256": shard_digest(b"other")}).encode()
    path.write_bytes(b"".join([lines[0], of_another_shard, b"\n\n", lines[1]]))
    with caplog.at_level(logging.DEBUG):
        recorded_rows(path, shard, digest)
        assert caplog.records == []
        path.write_bytes(b"".join([lines[0], b"\n", BROKEN, lines[1], lines[1][:40]]))
        recorded_rows(path, shard, digest)
    said = [(record.levelno, record.getMessage()) for record in caplog.records]
    assert [level for level, _ in said] == [logging.WARNING] * 2
    assert said[0][1].startswith("line 3 of ledger-0.jsonl is no whole entry and is passed over: ")
    assert said[1][1].startswith("line 5 of ledger-0.jsonl is no whole entry and is passed over: ")
    assert "private text" not in said[0][1]


def test_a_worker_says_that_it_passes_over_a_line_and_fits_the_item_again(tmp_path: Path) -> None:
    manifest, lines = _batch(tmp_path / "run")
    ledger_path(manifest.parent, 0).write_bytes(lines[0] + BROKEN)
    done = subprocess.run(  # our own interpreter and module, no shell
        [sys.executable, "-I", "-m", "spectrafit.fitting._worker"],
        env={**os.environ, **worker_environment(manifest, 0)},
        capture_output=True,
        timeout=TIMEOUT_SECONDS,
        check=False,
    )
    (line,) = done.stderr.decode().splitlines()
    assert line.startswith("line 2 of ledger-0.jsonl is no whole entry and is passed over: ")
    assert (done.returncode, done.stdout) == (0, b"")
    assert result_path(manifest.parent, 0).is_file()
