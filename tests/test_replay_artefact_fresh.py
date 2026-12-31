"""An exported replay artefact replays bit for bit in a fresh interpreter.

The synthetic chain of `tests.replay_chain` is exported into a freeze directory; a new process
(``python -I``, see `tests/replay/artefact_worker.py`) replays the three files over the data root,
and its verdict tag (line 1, with a ``part:index`` line per mismatch after it) and the bytes of
every output document must equal those of an in-process replay. A `differs` verdict is output, not a
failure: the worker exits 0. The main gate runs one fresh process; ``poe replay`` (marker
``replay``) runs several, each with a random hash seed because ``-I`` ignores ``PYTHONHASHSEED``.
"""

import hashlib
import subprocess
import sys
from pathlib import Path
from typing import Final

import pytest
from tests.replay_chain import Chain, build_chain, read_entry

from spectrafit.project.replay_artefact import STEP_LIST_FILE, export_replay_artefact, replay_frozen
from spectrafit.schema import canonical_json, dump_envelope, parse_json

WORKER: Final = Path(__file__).parent / "replay" / "artefact_worker.py"
TIMEOUT_SECONDS: Final = 300.0


@pytest.fixture
def frozen(tmp_path: Path) -> Chain:
    chain = build_chain(tmp_path)
    export_replay_artefact(
        chain.lineage,
        chain.raw,
        manifest=chain.manifest,
        catalog=chain.catalog,
        data_root=chain.data_root,
        reader=read_entry,
        freeze_dir=chain.freeze,
    )
    return chain


def _fresh_lines(chain: Chain) -> list[str]:
    completed = subprocess.run(  # noqa: S603 -- fixed argv: this interpreter and a test script
        [sys.executable, "-I", str(WORKER), str(chain.freeze), str(chain.data_root)],
        capture_output=True,
        text=True,
        check=False,
        timeout=TIMEOUT_SECONDS,
    )
    assert completed.returncode == 0, completed.stderr
    return completed.stdout.splitlines()


def _in_process_lines(chain: Chain) -> list[str]:
    verdict = replay_frozen(chain.freeze, chain.data_root, read_entry)
    return [dump_envelope(document).hex() for document in verdict.documents]


def _check(chain: Chain, runs: int) -> None:
    for _ in range(runs):
        fresh = _fresh_lines(chain)
        assert fresh[0] == "same"
        expected = _in_process_lines(chain)
        assert len(expected) == len(chain.outputs)
        assert fresh[1:] == expected


def _tamper_the_final_answer(chain: Chain) -> None:
    """Change one value of the stored final body and write the digest of the changed body."""
    envelope = parse_json((chain.freeze / STEP_LIST_FILE).read_bytes())
    assert isinstance(envelope, dict)
    body = envelope["body"]
    assert isinstance(body, dict)
    assert "expected" in body, "the exporter wrote no expected answer"
    expected = body["expected"]
    assert isinstance(expected, dict)
    final_body = expected["final_body"]
    assert isinstance(final_body, dict)
    values = final_body["values"]
    assert isinstance(values, list)
    values[0] = 1.5
    doc_type = expected["final_doc_type"]
    assert isinstance(doc_type, str)
    preimage = b"spectrafit/values/v1\n" + doc_type.encode() + b"\n" + canonical_json(final_body)
    steps = expected["steps"]
    assert isinstance(steps, list)
    steps[-1] = hashlib.sha256(preimage).hexdigest()
    (chain.freeze / STEP_LIST_FILE).write_bytes(canonical_json(envelope))


def test_a_fresh_process_replays_the_artefact_to_the_same_bytes(frozen: Chain) -> None:
    _check(frozen, runs=1)


def test_a_fresh_process_reports_differs_for_a_tampered_final_answer_and_exits_zero(
    frozen: Chain,
) -> None:
    _tamper_the_final_answer(frozen)
    last = len(frozen.recipe.steps) - 1
    in_process = _in_process_lines(frozen)
    fresh = _fresh_lines(frozen)
    assert fresh[:2] == ["differs", f"final:{last}"]
    assert fresh[2:] == in_process


@pytest.mark.replay
def test_five_fresh_processes_replay_the_artefact_to_the_same_bytes(frozen: Chain) -> None:
    _check(frozen, runs=5)
