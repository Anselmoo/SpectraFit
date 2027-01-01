"""Fuzz the files a batch worker reads: the manifest, its shard and the run ledger.

The worker parses them or refuses them in order: exit code 0, or `EXIT_BAD_INPUT` with one line
that names no directory. The run ledger never refuses: whatever the bytes are, the rows read
back are rows of the shard, so damage costs a fit and never adds a number. In every case nothing
outside ``results`` changes. The seeds are in ``tests/fuzz-seeds/run_manifest``, ``run_shard``
and ``run_ledger``: one run of two items that `fit_spectrum` refuses, so that an example is fast.
`tests/test_fuzz_readers.py` replays them with `check`.
"""

import tempfile
from pathlib import Path
from typing import Final

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.batch_fixtures import never_stopping, worker_environment
from tests.fuzz_inputs import isolated

from spectrafit.fitting._run_directory import ledger_path, recorded_rows
from spectrafit.fitting._shard import ResultFile, Shard, result_path, shard_digest, shard_path
from spectrafit.fitting._worker import EXIT_BAD_INPUT, main

fuzz = pytest.mark.fuzz

SEEDS: Final = Path(__file__).parent / "fuzz-seeds"
MANIFEST: Final = (SEEDS / "run_manifest" / "one-shard.json").read_bytes()
SHARD: Final = (SEEDS / "run_shard" / "two-refused-items.json").read_bytes()
LEDGER: Final = (SEEDS / "run_ledger" / "two-failed-rows.jsonl").read_bytes()
FILES: Final = st.sampled_from(("manifest", "shard", "ledger"))


@isolated
def check(file: str, data: bytes) -> None:
    """Run the worker with one of its files replaced.

    Args:
        file (str): ``manifest``, ``shard`` or ``ledger``.
        data (bytes): What the file holds instead.
    """
    with tempfile.TemporaryDirectory() as folder:
        run = Path(folder).resolve()
        (run / "results").mkdir()
        manifest = run / "manifest.json"
        manifest.write_bytes(data if file == "manifest" else MANIFEST)
        shard_path(run, 0).write_bytes(data if file == "shard" else SHARD)
        ledger_path(run, 0).write_bytes(data if file == "ledger" else LEDGER)
        inputs = {path: path.read_bytes() for path in run.iterdir() if path.is_file()}
        code, err = main([], worker_environment(manifest, 0), never_stopping)
        beside = {path for path in run.rglob("*") if path.is_file()} - inputs.keys()
        assert beside <= {result_path(run, 0), ledger_path(run, 0)}
        assert {path: path.read_bytes() for path in run.iterdir() if path.is_file()} == inputs
        if code == EXIT_BAD_INPUT:
            assert file != "ledger"
            assert len(err.splitlines()) == 1
            assert folder not in err
            return
        assert (code, err) == (0, "")
        written = ResultFile.model_validate_json(result_path(run, 0).read_bytes())
        assert written.shard_sha256 == shard_digest(shard_path(run, 0).read_bytes())
        if file == "ledger":
            shard = Shard.model_validate_json(SHARD)
            asked = {(item.index, item.run_id, item.label) for item in shard.items}
            kept = recorded_rows(ledger_path(run, 0), shard, shard_digest(SHARD))
            assert {(row.index, row.run_id, row.label) for row in kept.values()} == asked


@fuzz
@given(file=FILES, data=st.binary(max_size=400))
@settings(deadline=None)
def test_raw_bytes(file: str, data: bytes) -> None:
    check(file, data)


@fuzz
@given(file=FILES, draw=st.data())
@settings(deadline=None)
def test_edits(file: str, draw: st.DataObject) -> None:
    data = bytearray({"manifest": MANIFEST, "shard": SHARD, "ledger": LEDGER}[file])
    for _ in range(draw.draw(st.integers(1, 8))):
        start = draw.draw(st.integers(0, len(data)))
        end = draw.draw(st.integers(start, min(len(data), start + 8)))
        data[start:end] = draw.draw(st.binary(max_size=8))
    check(file, bytes(data))


def test_the_ledger_seed_answers_for_the_shard_seed() -> None:
    shard = Shard.model_validate_json(SHARD)
    path = SEEDS / "run_ledger" / "two-failed-rows.jsonl"
    assert sorted(recorded_rows(path, shard, shard_digest(SHARD))) == [0, 1]
