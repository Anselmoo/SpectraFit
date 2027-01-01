"""Regression tests of the project.

Each test asserts the intended behaviour directly, with no marker to remove.
"""

import subprocess
from pathlib import Path

import pytest
from pydantic import ValidationError
from tests.test_project_commit import _chain, _workspace

from spectrafit.project import commit
from spectrafit.project.commit import commit_result
from spectrafit.project.ledger import RunLedger
from spectrafit.project.recipe import Lineage, lineage_of
from spectrafit.project.replay import ReplayFailure, replay_fresh


def test_commit_never_appends_an_entry_that_breaks_its_own_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace, *_, result = _chain(_workspace(tmp_path))
    ledger = RunLedger(path=tmp_path / "runs.jsonl")
    # A failure whose reason breaks RunEntry.reason (min_length=1), as a future caller could
    # make one; the commit must refuse it before the append-only ledger is written.
    broken = ReplayFailure.model_construct(reason="")
    monkeypatch.setattr(commit, "replay_fresh", lambda *_args, **_kw: broken)
    with pytest.raises(ValidationError):
        commit_result(result, workspace, ledger)
    assert ledger.entries() == ()


def test_a_child_that_prints_no_report_is_a_replay_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace, *_, result = _chain(_workspace(tmp_path))
    found = lineage_of(result, workspace)
    assert isinstance(found, Lineage)
    assert workspace.store is not None
    finished = subprocess.CompletedProcess(
        args=[], returncode=0, stdout=b"a library printed this", stderr=b""
    )
    monkeypatch.setattr(subprocess, "run", lambda *_args, **_kw: finished)
    outcome = replay_fresh(found.recipe, workspace.store)
    assert isinstance(outcome, ReplayFailure)
    assert outcome.reason
