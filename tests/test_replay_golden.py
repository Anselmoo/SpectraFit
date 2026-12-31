"""A known-answer test of the values digest and the golden step list of SchemaVer 1-0-2.

The digest of a stripped body (`body_digest`) is pinned by a known answer whose SHA-256 was
computed outside this code, from the literal preimage bytes. The step list with its expected
answer is pinned by ``tests/golden/replay/step_list-1-0-2.json``: it must still load, still be
written back to the same bytes and still replay to ``same_within_tolerance`` from the synthetic
raw files below. It lives here and not in ``tests/golden/project``, where the one-file-per-doc_type
test holds the frozen 1-0-1 step list.

The golden changes only with a SchemaVer bump of the step list or a `NUMERICS_EPOCH` bump. After a
bump of the epoch the replay test expects ``epoch_differs`` until the file is regenerated (the
epoch is stored in the step list and is part of the expected answer). To regenerate, call
`regenerate_golden` from a Python shell with an empty directory and write its result over the
file, then paste the new `GOLDEN_STEP_LIST_ID`, `ROOT_DIGESTS` and `STEP_DIGESTS` (all three
fail until then, so a silent change is impossible). It is not a test and is never run by pytest.

The raw files come from the chain of ``tests/replay_chain.py`` with a stand-in for the synthetic
scenario: its numbers use additions, multiplications and divisions only, which IEEE 754 rounds
the same on every platform, so the file hashes of the golden hold everywhere (the scenario's own
generator draws through libm). The golden's platform class is the synthetic ``fixture-class``,
which no machine has, so every replay is a replay on another class: the roots are exact, the
final body is within `RTOL` (worst ratio at most 1) and the verdict names the frozen and the
current class. The smoothing, regridding and merging of the chain sum with NumPy, whose
reduction order depends on the CPU and the BLAS build, so a Linux runner sees a ratio of about
0.007 where macOS sees 0, and a differing intermediate is listed as not compared. Across classes
only the exact intermediates are pinned.
"""

import json
from pathlib import Path
from typing import Final

import pytest
from pydantic import BaseModel, ConfigDict, JsonValue
from tests import replay_chain
from tests.replay_chain import Chain, build_chain, read_entry

from spectrafit.project import REGISTRY, hashing, identities, replay_artefact
from spectrafit.project.hashing import NUMERICS_EPOCH, content_hash
from spectrafit.project.replay_artefact import (
    STEP_LIST_FILE,
    VALUES_DIGEST_FORMAT,
    CoreEpochChange,
    ReplayEpochDiffers,
    ReplaySameWithinTolerance,
    body_digest,
    export_replay_artefact,
    load_step_list,
    replay_frozen,
    values_digest,
)
from spectrafit.project.step_list import ReplayStepList
from spectrafit.schema import SchemaVer, dump_envelope

GOLDEN: Final = Path(__file__).resolve().parent / "golden" / "replay" / "step_list-1-0-2.json"
FIXTURE_CLASS: Final = "fixture-class"
"""The platform class written into the golden: no machine has it."""
GOLDEN_VERSION: Final = SchemaVer.parse("1-0-2")
"""The SchemaVer the golden is stored in: a 1-0-2 list, so its steps carry no stored name."""

KAT_BODY: Final[dict[str, JsonValue]] = {
    "values": [1.5, -0.0, 0.1, 1e16],
    "masked": [2],
    "axis_unit": "eV",
}
KAT_PREIMAGE: Final = (
    b"spectrafit/values/v1\nprepared_signal\n"
    b'{"axis_unit":"eV","masked":[2],"values":[1.5,0,0.1,10000000000000000]}'
)
KAT_DIGEST: Final = "9ad349564b7945fa5272aadd0979cdbf107e2e5925d35aafa5fbf26543068028"
"""SHA-256 of `KAT_PREIMAGE`, from ``printf '%s' ... | shasum -a 256``, not from this code."""

GOLDEN_STEP_LIST_ID: Final = (
    "sha256:38e8b5af9162d959ff41a5cf4b5548d15ff1069814b0248c7cca5397cbebd22a"
)
"""Content id of the golden step list; not in ``tests/golden/project`` (module docstring)."""
ROOT_DIGESTS: Final[tuple[str, ...]] = (
    "ee87db70dea347ac5b595a3bc252101a3fc88eaa0e48ac65437b9472eca835b8",
    "01f2f4419f960c166ffa92f842019ab5fa62935c41378788b4d579d335de459f",
)
"""Values digest of each raw entry's signal, as the golden holds them."""
STEP_DIGESTS: Final[tuple[str, ...]] = (
    "4187b98d82cce173d9a32370a77ed6009bb965a34ea8a14f750fe3686f963dc6",
    "293bf128a341a826074e5fa21521fd0219aa58a06cbe67fffb9ff0bd3c042d16",
    "11fb6c1ebab8f4adbc15813bd7351eded15d626d34b65980c8c48196f99e901d",
    "c13b12d27e294c50dff08f44b7ad8c70844f7a7489a98b2a1ad1b6351f78d07d",
    "8e7ace8f3c473f834c7c5b1deb66478549835dfabc23f62581569f78856b329c",
)
"""Values digest of each step's output, as the golden holds them."""


class _Scan(BaseModel):
    """The three columns of one synthetic scan, as `replay_chain` reads them from a scenario.

    Attributes:
        axis (tuple[float, ...]): The axis in eV.
        values (tuple[float, ...]): The values.
        sigma (tuple[float, ...]): Their sigma.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    axis: tuple[float, ...]
    values: tuple[float, ...]
    sigma: tuple[float, ...]


def _exact_scan(name: str, /, *, replicate: int) -> _Scan:
    """A peak on a ramp with a fixed ripple, from additions, products and quotients only.

    Args:
        name (str): The scenario name; ignored.
        replicate (int): Moves the peak centre, so the two scans differ.

    Returns:
        _Scan: 401 points from 0 to 100 in steps of 0.25, which are exact binary fractions.
    """
    del name
    axis = tuple(0.25 * index for index in range(401))
    centre = 48.0 + 4.0 * replicate
    values = tuple(
        10.0 + 90.0 / (1.0 + ((x - centre) / 8.0) ** 2) + ((index * 37) % 11 - 5) / 10.0
        for index, x in enumerate(axis)
    )
    return _Scan(axis=axis, values=values, sigma=(1.0,) * len(axis))


def _export(chain: Chain) -> None:
    export_replay_artefact(
        chain.lineage,
        chain.raw,
        manifest=chain.manifest,
        catalog=chain.catalog,
        data_root=chain.data_root,
        reader=read_entry,
        freeze_dir=chain.freeze,
    )


def _in_fixture_class(data: bytes) -> bytes:
    """Write a step list as a 1-0-2 golden with its expected answer made on `FIXTURE_CLASS`.

    The export writes the code's SchemaVer, whose steps may store a name; the
    golden is a 1-0-2 list, so the stored names are dropped and it is written as `GOLDEN_VERSION`.

    Args:
        data (bytes): The step list an export wrote.

    Returns:
        bytes: The canonical 1-0-2 envelope of the step list with the synthetic class, no stored
            step names, and nothing else changed.
    """
    step_list = load_step_list(data)
    assert step_list.expected is not None
    expected = step_list.expected.model_copy(update={"platform_class": FIXTURE_CLASS})
    steps = tuple(step.model_copy(update={"name": None}) for step in step_list.steps)
    golden = step_list.model_copy(update={"expected": expected, "steps": steps})
    return dump_envelope(golden, version=GOLDEN_VERSION, registry=REGISTRY)


def regenerate_golden(base: Path) -> bytes:
    """Make the bytes of the golden step list; the recipe, not a test.

    Builds the synthetic chain below an empty directory with the exact scans, exports it,
    and sets the platform class to the synthetic one. Write the result to `GOLDEN`.

    Args:
        base (Path): An empty directory.

    Returns:
        bytes: The canonical step list.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(replay_chain, "scenario", _exact_scan)
        chain = build_chain(base)
        _export(chain)
    return _in_fixture_class((chain.freeze / STEP_LIST_FILE).read_bytes())


@pytest.fixture
def chain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Chain:
    """The synthetic chain on exact scans, exported, with the golden step list written over.

    The chain is rebuilt and exported here only for the manifest, the catalog and the raw files
    in a fresh directory; the exported step list is then replaced by the golden bytes.

    Args:
        tmp_path (Path): An empty directory.
        monkeypatch (pytest.MonkeyPatch): Puts the exact scans in place of the scenario.

    Returns:
        Chain: The data; their freeze directory holds the manifest, the catalog and the golden.
    """
    monkeypatch.setattr(replay_chain, "scenario", _exact_scan)
    built = build_chain(tmp_path)
    _export(built)
    (built.freeze / STEP_LIST_FILE).write_bytes(GOLDEN.read_bytes())
    return built


def test_the_known_answer_digest_is_pinned() -> None:
    assert len(KAT_DIGEST) == 64
    assert body_digest("prepared_signal", KAT_BODY) == KAT_DIGEST
    assert VALUES_DIGEST_FORMAT == "spectrafit/values/v1"
    assert KAT_PREIMAGE.startswith(VALUES_DIGEST_FORMAT.encode() + b"\n")


def test_the_known_answer_does_not_depend_on_key_order_or_the_sign_of_zero() -> None:
    same_value: dict[str, JsonValue] = {
        "axis_unit": "eV",
        "masked": [2],
        "values": [1.5, 0.0, 0.1, 1e16],
    }
    assert body_digest("prepared_signal", same_value) == KAT_DIGEST
    assert list(same_value) != list(KAT_BODY)


def test_the_known_answer_follows_the_doc_type_and_the_numbers() -> None:
    assert body_digest("raw_signal", KAT_BODY) != KAT_DIGEST
    moved: dict[str, JsonValue] = {**KAT_BODY, "values": [1.5, 0.0, 0.1, 1e16 + 2.0]}
    assert body_digest("prepared_signal", moved) != KAT_DIGEST


def test_the_golden_loads_and_is_written_back_byte_for_byte() -> None:
    data = GOLDEN.read_bytes()
    loaded = load_step_list(data)
    assert dump_envelope(loaded, version=GOLDEN_VERSION, registry=REGISTRY) == data
    assert isinstance(loaded, ReplayStepList)
    assert SchemaVer.parse("1-0-4") == ReplayStepList.SCHEMA_VERSION  # ADDITION: raw conditions
    assert loaded.epoch == NUMERICS_EPOCH, "NUMERICS_EPOCH moved: regenerate the golden"
    assert json.loads(data)["schema_version"] == "1-0-2"
    # the default write-back is the code's 1-0-4 with the same body; the body bytes hold
    assert json.loads(dump_envelope(loaded))["body"] == json.loads(data)["body"]


def test_the_golden_has_a_pinned_content_id_and_its_parts_are_pinned() -> None:
    loaded = load_step_list(GOLDEN.read_bytes())
    assert content_hash(loaded) == GOLDEN_STEP_LIST_ID
    assert loaded.expected is not None
    assert loaded.expected.platform_class == FIXTURE_CLASS
    assert loaded.expected.roots == ROOT_DIGESTS
    assert loaded.expected.steps == STEP_DIGESTS
    assert len(loaded.expected.steps) == len(loaded.steps)
    assert all(entry.sha256 is not None for entry in loaded.raw)


def test_the_golden_replays_within_tolerance_on_every_machine(chain: Chain) -> None:
    verdict = replay_frozen(chain.freeze, chain.data_root, read_entry)

    assert isinstance(verdict, ReplaySameWithinTolerance)
    assert verdict.frozen_class == FIXTURE_CLASS
    assert verdict.now_class != FIXTURE_CLASS
    assert verdict.worst_ratio <= 1.0
    last = len(STEP_DIGESTS) - 1
    for index, document in enumerate(verdict.documents):
        if index != last and index not in verdict.not_compared:
            assert values_digest(document) == STEP_DIGESTS[index], index


def test_the_roots_of_the_golden_are_read_from_the_exact_scans(chain: Chain) -> None:
    loaded = load_step_list(GOLDEN.read_bytes())
    assert loaded.expected is not None
    roots = tuple(
        values_digest(read_entry(entry, (chain.data_root / entry.file).read_bytes()))
        for entry in loaded.raw
    )
    assert roots == loaded.expected.roots == ROOT_DIGESTS


def test_after_an_epoch_bump_the_golden_replays_epoch_differs_until_regenerated(
    chain: Chain, monkeypatch: pytest.MonkeyPatch
) -> None:
    moved = NUMERICS_EPOCH + 1
    for module in (replay_artefact, hashing, identities):
        monkeypatch.setattr(module, "NUMERICS_EPOCH", moved)

    verdict = replay_frozen(chain.freeze, chain.data_root, read_entry)

    assert isinstance(verdict, ReplayEpochDiffers)
    assert verdict.core == CoreEpochChange(frozen=NUMERICS_EPOCH, now=moved)
