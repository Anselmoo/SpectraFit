"""Fuzz the operation log and the proposals in it.

Whatever the file holds, reading it, its proposals and its export as commands gives a value or a
`SpectraFitError`. The seed under ``tests/fuzz-seeds/operation_log`` holds one line of each kind
the readers tell apart: a proposal, the agent commit that accepts it, a second proposal and its
rejection.
"""

import contextlib
import json
import tempfile
from pathlib import Path
from typing import Final

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.fuzz_inputs import isolated, unchanged

from spectrafit.errors import LogError, SpectraFitError
from spectrafit.project.agent_actions import ProposeAction, stored_proposals
from spectrafit.project.annotations import qc_state
from spectrafit.project.claim_ledger import claim_ledger
from spectrafit.project.collection_steps import project_collections
from spectrafit.project.dataset_revisions import dataset_revisions
from spectrafit.project.operation_log import OperationLog
from spectrafit.project.operations import proposed_step
from spectrafit.project.session import init_project, open_project
from spectrafit.project.session_export import session_script
from spectrafit.project.staleness import descriptions_in, lineages
from spectrafit.project.undo import newest_in_effect
from spectrafit.project.watch import WatchedFile, WatchTick, held_hashes
from spectrafit.steps.paths import PathPolicy

fuzz = pytest.mark.fuzz

SEED: Final = Path(__file__).parent / "fuzz-seeds" / "operation_log" / "accepted-and-rejected.jsonl"
PARAMETERS: Final = b'{"expression":"a*x + b"}'
MADE_ID: Final = "sha256:" + "cd" * 32
SMOOTHED: Final = json.dumps(
    {
        "format": 5,
        "operation_id": 1,
        "origin": "human",
        "kind": "smooth",
        "plan_hash": "sha256:" + "ef" * 32,
        "parameters_json": json.dumps({"source": "sha256:" + "ab" * 32}),
        "result_ids": [MADE_ID],
    }
).encode()
"""The line of a prepare step, as far as the listing of revisions reads it."""
UNDONE: Final = (
    SMOOTHED
    + b"\n"
    + json.dumps(
        {
            "format": 6,
            "operation_id": 2,
            "origin": "human",
            "kind": "undo",
            "plan_hash": "sha256:" + "ef" * 32,
            "parameters_json": json.dumps({"operation_id": 1}),
            "working_copy": [
                {"path": "datasets/a.toml", "size": 1, "sha256": "sha256:" + "ab" * 32}
            ],
        }
    ).encode()
    + b"\n"
)
"""A command and its undo, which records the working copy it found."""

DESCRIBED: Final = json.dumps(
    {
        "format": 7,
        "operation_id": 1,
        "origin": "human",
        "kind": "commit",
        "plan_hash": "sha256:" + "ef" * 32,
        "parameters_json": json.dumps({"target": MADE_ID, "description": "sample B"}),
        "run_id": "0" * 26,
    }
).encode()
"""The line of a stored result with a description."""

COLLECTED: Final = json.dumps(
    {
        "format": 5,
        "operation_id": 1,
        "origin": "human",
        "kind": "new_collection",
        "plan_hash": "sha256:" + "ef" * 32,
        "parameters_json": json.dumps({"name": "c", "members": [MADE_ID]}),
    }
).encode()
"""The line of a collection."""


def _side(claim: str, outcome: str, value: float, digit: str) -> dict[str, str | float]:
    return {
        "claim": claim,
        "outcome": outcome,
        "value": value,
        "chi2": 1.0,
        "n_free": 1,
        "run_id": "0" * 26,
        "run": "sha256:" + digit * 32,
    }


REPLACED: Final = (
    SMOOTHED
    + b"\n"
    + b"\n".join(
        json.dumps(
            {
                "format": 6,
                "operation_id": number,
                "origin": "human",
                "kind": kind,
                "plan_hash": "sha256:" + "ef" * 32,
                "parameters_json": json.dumps(parameters),
                "result_ids": made,
            }
        ).encode()
        for number, kind, parameters, made in (
            (2, "supersede", {"old": "sha256:" + "ab" * 32, "new": "sha256:" + "12" * 32}, []),
            (3, "replay", {"target": MADE_ID, "replaces": [MADE_ID]}, ["sha256:" + "34" * 32]),
        )
    )
    + b"\n"
)
"""A step, the replacement of its input and the replay that rebuilt it."""

CLAIMED: Final = b"".join(
    json.dumps(
        {
            "format": 6,
            "operation_id": number,
            "origin": "human",
            "kind": kind,
            "plan_hash": "sha256:" + "ef" * 32,
            "parameters_json": json.dumps(parameters),
            "result_ids": [],
        }
    ).encode()
    + b"\n"
    for number, kind, parameters in (
        *(
            (
                number,
                "new_claim",
                {
                    "name": name,
                    "statement": "s",
                    "falsification": {"criterion": "aic", "margin": 1.0},
                    "scope": [MADE_ID],
                },
            )
            for number, name in ((1, "a"), (2, "b"))
        ),
        (
            3,
            "select_claim",
            {
                "claims": ["a", "b"],
                "runs": ["sha256:" + "ab" * 32, "sha256:" + "12" * 32],
                "verdict": {
                    "winner": _side("a", "supported", 1.0, "ab"),
                    "loser": _side("b", "refuted", 3.0, "12"),
                    "criterion": "aic",
                    "form": "aicc",
                    "difference": 2.0,
                    "member": MADE_ID,
                    "n_points": 9,
                },
            },
        ),
    )
)
"""Two claims and the verdict between them."""

JUDGED: Final = b"".join(
    json.dumps(
        {
            "format": 6,
            "operation_id": number,
            "origin": "human",
            "kind": kind,
            "plan_hash": "sha256:" + "ef" * 32,
            "parameters_json": json.dumps(
                {"author": "a", "created": "2026-12-22T10:00:00Z", **parameters}
            ),
        }
    ).encode()
    + b"\n"
    for number, kind, parameters in (
        (1, "decide_qc", {"target": MADE_ID, "state": "passed", "reason": "r"}),
        (2, "decide_qc", {"target": MADE_ID, "state": "failed", "reason": "r"}),
        (3, "withdraw_qc", {"operation_id": 2}),
    )
)
"""Two QC decisions on one document and the withdrawal of the second."""


def _watched() -> bytes:
    """Write the log of a project with one tick of a watched folder.

    Returns:
        bytes: The log file.
    """
    with tempfile.TemporaryDirectory() as folder:
        init_project(Path(folder))
        session = open_project(Path(folder), policy=PathPolicy.STRICT)
        file = WatchedFile(path="a.csv", sha256="sha256:" + "ab" * 32, results=(MADE_ID,))
        session.operations.append(origin="human", step=WatchTick(folder="runs", files=(file,)))
        assert held_hashes(session) == {file.sha256}
        return session.operations.path.read_bytes()


WATCHED: Final = _watched()
"""One tick of a watched folder that stored a run of one file."""


@isolated
def check(data: bytes) -> None:
    """Read a log file of any bytes as the project does.

    Args:
        data (bytes): The file.
    """
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "operations.jsonl"
        path.write_bytes(data)
        try:
            with unchanged(Path(folder)):
                entries = OperationLog(path=path).entries()
            proposals = stored_proposals(entries)
            session_script(entries)
            newest_in_effect(entries)
            for stored in proposals:
                with contextlib.suppress(SpectraFitError):
                    proposed_step(stored)
            qc_state(entries, MADE_ID)
        except SpectraFitError:
            return
        assert len(proposals) <= len(entries)


@isolated
def check_newest(data: bytes) -> None:
    """Find the newest command of a log file of any bytes.

    On its own: `check` builds the session script first, which refuses some logs that this
    reads.

    Args:
        data (bytes): The file.
    """
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "operations.jsonl"
        path.write_bytes(data)
        with unchanged(Path(folder)), contextlib.suppress(SpectraFitError):
            entries = OperationLog(path=path).entries()
            newest = newest_in_effect(entries)
            assert newest is None or 1 <= newest <= len(entries)


@isolated
def check_revisions(data: bytes) -> None:
    """List the revisions of a dataset from the log of a project that holds any bytes.

    Args:
        data (bytes): The log file.
    """
    with tempfile.TemporaryDirectory() as folder:
        init_project(Path(folder))
        session = open_project(Path(folder), policy=PathPolicy.STRICT)
        session.operations.path.write_bytes(data)
        with unchanged(Path(folder)), contextlib.suppress(SpectraFitError):
            dataset_revisions(session, MADE_ID)


@isolated
def check_lineages(data: bytes) -> None:
    """Compute the state of a document from the log of a project that holds any bytes.

    Args:
        data (bytes): The log file.
    """
    with tempfile.TemporaryDirectory() as folder:
        init_project(Path(folder))
        session = open_project(Path(folder), policy=PathPolicy.STRICT)
        session.operations.path.write_bytes(data)
        with unchanged(Path(folder)), contextlib.suppress(SpectraFitError):
            found = lineages(session, (MADE_ID,), session.operations.entries())
            found.state(MADE_ID)
            found.stale_closure(MADE_ID)


@isolated
def check_descriptions(data: bytes) -> None:
    """Read what was said about the results from the log of a project that holds any bytes.

    Args:
        data (bytes): The log file.
    """
    with tempfile.TemporaryDirectory() as folder:
        init_project(Path(folder))
        session = open_project(Path(folder), policy=PathPolicy.STRICT)
        session.operations.path.write_bytes(data)
        with unchanged(Path(folder)), contextlib.suppress(SpectraFitError):
            assert descriptions_in(session, session.operations.entries()) == {}, "it has no runs"


@isolated
def check_claims(data: bytes) -> None:
    """Read the claim ledger from the log of a project that holds any bytes.

    Args:
        data (bytes): The log file.
    """
    with tempfile.TemporaryDirectory() as folder:
        init_project(Path(folder))
        session = open_project(Path(folder), policy=PathPolicy.STRICT)
        session.operations.path.write_bytes(data)
        with unchanged(Path(folder)), contextlib.suppress(SpectraFitError):
            found = claim_ledger(session)
            found.lines()
            found.warnings()


@isolated
def check_collections(data: bytes) -> None:
    """Read the collections from the log of a project that holds any bytes.

    Args:
        data (bytes): The log file.
    """
    with tempfile.TemporaryDirectory() as folder:
        init_project(Path(folder))
        session = open_project(Path(folder), policy=PathPolicy.STRICT)
        session.operations.path.write_bytes(data)
        with unchanged(Path(folder)), contextlib.suppress(SpectraFitError):
            project_collections(session)


@isolated
def check_watched(data: bytes) -> None:
    """List the files a watch skips from the log of a project that holds any bytes.

    Args:
        data (bytes): The log file.
    """
    with tempfile.TemporaryDirectory() as folder:
        init_project(Path(folder))
        session = open_project(Path(folder), policy=PathPolicy.STRICT)
        session.operations.path.write_bytes(data)
        with unchanged(Path(folder)), contextlib.suppress(SpectraFitError):
            held_hashes(session)


@isolated
def check_parameters(data: bytes) -> None:
    """Propose a step with parameters of any text.

    Args:
        data (bytes): The text, decoded with replacements.
    """
    step = ProposeAction(
        action="expression_check",
        parameters_json=data.decode(errors="replace"),
        rationale="why",
        predicted_outcome="what",
    )
    try:
        step.stored_form()
    except SpectraFitError:
        return


def _edited(draw: st.DataObject, seed: bytes) -> bytes:
    data = bytearray(seed)
    for _ in range(draw.draw(st.integers(1, 8))):
        start = draw.draw(st.integers(0, len(data)))
        end = draw.draw(st.integers(start, min(len(data), start + 8)))
        data[start:end] = draw.draw(st.binary(max_size=8))
    return bytes(data)


@fuzz
@given(data=st.binary(max_size=400))
@settings(deadline=None)
def test_raw_bytes(data: bytes) -> None:
    check(data)
    check_newest(data)
    check_revisions(data)
    check_collections(data)
    check_watched(data)
    check_claims(data)
    check_lineages(data)
    check_descriptions(data)
    check_parameters(data)


@fuzz
@given(draw=st.data())
@settings(deadline=None)
def test_edits(draw: st.DataObject) -> None:
    check(_edited(draw, SEED.read_bytes()))
    check_revisions(_edited(draw, SMOOTHED) + b"\n")
    check_collections(_edited(draw, COLLECTED) + b"\n")
    check_watched(_edited(draw, WATCHED))
    check_claims(_edited(draw, CLAIMED))
    check(_edited(draw, UNDONE))
    check_newest(_edited(draw, UNDONE))
    check(_edited(draw, JUDGED))
    check_lineages(_edited(draw, REPLACED))
    check_descriptions(_edited(draw, DESCRIBED) + b"\n")
    check_parameters(_edited(draw, PARAMETERS))


_UNDO_PARAMETERS: Final = st.one_of(
    st.integers().map(lambda named: json.dumps({"operation_id": named})), st.text(max_size=60)
)


@isolated
def _newest_under_an_undo(parameters: str) -> int | None:
    """Find the newest command of a command and an undo line that holds any parameters.

    Args:
        parameters (str): The parameters of the undo line, which is line 2.

    Returns:
        int | None: What `newest_in_effect` returns for the two lines.
    """
    command, undo = UNDONE.splitlines()
    changed = json.dumps(json.loads(undo) | {"parameters_json": parameters}).encode()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "operations.jsonl"
        path.write_bytes(command + b"\n" + changed + b"\n")
        with unchanged(Path(folder)):
            return newest_in_effect(OperationLog(path=path).entries())


def test_an_undo_of_the_command_before_it_leaves_none_in_effect() -> None:
    assert _newest_under_an_undo(json.dumps({"operation_id": 1})) is None


@pytest.mark.parametrize(
    "parameters",
    ['{"operation_id": 0}', '{"operation_id": 2}', '{"operation_id": null}', "{}", ""],
    ids=["below-the-first", "itself", "null", "absent", "empty"],
)
def test_an_undo_that_names_no_earlier_command_is_refused(parameters: str) -> None:
    with pytest.raises(LogError, match="holds no valid undo"):
        _newest_under_an_undo(parameters)


@fuzz
@given(parameters=_UNDO_PARAMETERS)
@settings(deadline=None)
def test_an_undo_line_of_any_parameters(parameters: str) -> None:
    """Every example reaches the reader of undo lines: only command 1 can be undone."""
    with contextlib.suppress(LogError):
        assert _newest_under_an_undo(parameters) is None


def test_the_seed_of_the_qc_decisions_is_read_whole(tmp_path: Path) -> None:
    path = tmp_path / "operations.jsonl"
    path.write_bytes(JUDGED)
    assert qc_state(OperationLog(path=path).entries(), MADE_ID) == "passed"


def test_the_seed_of_the_claim_ledger_is_read_whole() -> None:
    with tempfile.TemporaryDirectory() as folder:
        init_project(Path(folder))
        session = open_project(Path(folder), policy=PathPolicy.STRICT)
        session.operations.path.write_bytes(CLAIMED)
        ledger = claim_ledger(session)
    assert [claim.name for claim in ledger.claims] == ["a", "b"]
    assert [found.check for found in ledger.verdicts] == ["broken"]  # it holds no run
    assert ledger.unread_lines == ()


def test_the_seed_holds_an_accepted_and_a_rejected_proposal() -> None:
    entries = OperationLog(path=SEED).entries()
    assert [stored.state for stored in stored_proposals(entries)] == ["accepted", "rejected"]
    assert "sf model expression-check '--expression=a*x + b'" in session_script(entries)
