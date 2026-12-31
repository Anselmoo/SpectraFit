"""A replay of an exported artefact returns a typed verdict against its answer.

The step list holds the expected answer: one values digest per raw entry and one
for the last step's output, the digest format that wrote them, and the SHA-256 of each raw file.
`replay_frozen` replays the artefact and compares: `same`, `differs` (a hash of a part disagrees;
returned, never raised) or `epoch_differs` (the core epoch or the digest format changed, checked
first, so an epoch change is never reported as `differs`). Across platform classes the final
output is compared within `RTOL` and a pass is `same_within_tolerance`, never `same`. A hash
failure of a raw file, a step list of another MODEL and an artefact without the expected answer
are errors, not verdicts.

The chain is synthetic (`tests/replay_chain.py`); the tests edit `step-list.json` by loading its
JSON, changing the one thing and writing it back with the canonical writer, so a refusal can only
come from that edit.
"""

import hashlib
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final

import pytest
from pydantic import JsonValue, TypeAdapter, ValidationError
from tests.replay_chain import Chain, build_chain, independent_lineage, read_entry

from spectrafit.errors import SpectraFitError
from spectrafit.project import hashing, identities, replay_artefact
from spectrafit.project.external_data import ExternalFile, ExternalHashMismatchError
from spectrafit.project.hashing import NUMERICS_EPOCH, content_hash
from spectrafit.project.recipe import Lineage, RecipeStep
from spectrafit.project.replay_artefact import (
    CATALOG_FILE,
    STEP_LIST_FILE,
    VALUES_DIGEST_FORMAT,
    CoreEpochChange,
    CrossClassDetail,
    DigestMismatch,
    FormatChange,
    ReplayArtefactError,
    ReplayDiffers,
    ReplayEpochDiffers,
    ReplaySame,
    ReplaySameWithinTolerance,
    ReplayVerdict,
    RootReader,
    StoredResultMismatchError,
    _normalised,
    body_digest,
    export_replay_artefact,
    load_step_list,
    replay_frozen,
    values_digest,
)
from spectrafit.project.step_list import ExpectedAnswer, FitEntry, RawEntry, StepNode
from spectrafit.project.tiers import PreparedSignal, RawSignal
from spectrafit.schema import (
    Document,
    SchemaVer,
    canonical_json,
    dump_body,
    dump_envelope,
    parse_json,
)

HEX: Final = "0123456789abcdef"
LINEAGE_FIELDS: Final = ("parents", "operation")
"""Body fields that hold content ids or an operation digest; the values digest leaves them out."""
BUMPED: Final = SchemaVer.parse("2-0-0")

type Body = dict[str, JsonValue]
type Edit = Callable[[Body], None]


@pytest.fixture
def chain(tmp_path: Path) -> Chain:
    """The synthetic chain with its artefact frozen by the exporter.

    Returns:
        Chain: The data; their freeze directory holds the three parts.
    """
    built = build_chain(tmp_path)
    export_replay_artefact(
        built.lineage,
        built.raw,
        manifest=built.manifest,
        catalog=built.catalog,
        data_root=built.data_root,
        reader=read_entry,
        freeze_dir=built.freeze,
    )
    return built


def _envelope(chain: Chain) -> dict[str, JsonValue]:
    value = parse_json((chain.freeze / STEP_LIST_FILE).read_bytes())
    assert isinstance(value, dict)
    return value


def _body_of(envelope: dict[str, JsonValue]) -> Body:
    body = envelope["body"]
    assert isinstance(body, dict)
    return body


def _write(chain: Chain, envelope: dict[str, JsonValue]) -> bytes:
    data = canonical_json(envelope)
    (chain.freeze / STEP_LIST_FILE).write_bytes(data)
    return data


def _edit(chain: Chain, edit: Edit) -> bytes:
    """Change the stored step list with the canonical writer; only the edit differs.

    Returns:
        bytes: The step list as written.
    """
    envelope = _envelope(chain)
    edit(_body_of(envelope))
    return _write(chain, envelope)


def _expected_of(body: Body) -> Body:
    assert "expected" in body, "the exporter wrote no expected answer"
    expected = body["expected"]
    assert isinstance(expected, dict)
    return expected


def _list_at(container: Body, key: str) -> list[JsonValue]:
    assert key in container, f"{key} is not stored"
    value = container[key]
    assert isinstance(value, list)
    return value


def _steps_of(expected: Body) -> list[JsonValue]:
    return _list_at(expected, "steps")


def _raw_entry(body: Body, index: int) -> Body:
    entry = _list_at(body, "raw")[index]
    assert isinstance(entry, dict)
    assert "sha256" in entry, "the exporter wrote no raw file hash"
    return entry


def _flip(digest: JsonValue) -> str:
    """Change one hex digit, so the result is still 64 lowercase hex.

    Returns:
        str: The digest with its first digit replaced.
    """
    assert isinstance(digest, str)
    return ("1" if digest[0] == "0" else "0") + digest[1:]


def _perturbing(file: str, delta: float) -> RootReader:
    """A reader that reads as `read_entry` but scales one mid-axis value of one file.

    A single ulp is absorbed by the smoothing before the last step, so the factor is
    ``1 + delta``.

    Returns:
        RootReader: The perturbing reader, for the replay only, never the exporter.
    """

    def read(entry: RawEntry, data: bytes) -> RawSignal:
        signal = read_entry(entry, data)
        if entry.file != file:
            return signal
        values = signal.values.copy()
        values[values.size // 2] *= 1.0 + delta
        values.flags.writeable = False
        return signal.model_copy(update={"values": values})

    return read


def _perturb_step_outputs(
    monkeypatch: pytest.MonkeyPatch,
    indices: Sequence[int] | None = None,
    scale: float | None = None,
    to: float | None = None,
) -> None:
    """Make the step loop of a replay return some outputs with their first value moved.

    The outputs themselves are changed, because a change of a root can be absorbed by the steps.

    Args:
        monkeypatch (pytest.MonkeyPatch): Patches `run_recipe_steps` of the replay module.
        indices (Sequence[int] | None): The steps whose output is changed; the last one if None.
        scale (float | None): Relative change of the first value; None moves it by one ulp.
        to (float | None): Sets the first value to this number instead, if given.
    """
    original = replay_artefact.run_recipe_steps

    def moved(document: Document) -> Document:
        assert isinstance(document, PreparedSignal)
        values = document.values.copy()
        if to is not None:
            values[0] = to
        elif scale is None:
            values[0] = math.nextafter(values[0], math.inf)
        else:
            values[0] *= 1.0 + scale
        values.flags.writeable = False
        return document.model_copy(update={"values": values})

    def wrapped(
        steps: Sequence[RecipeStep], roots: Sequence[tuple[str, Document]]
    ) -> tuple[tuple[str, Document], ...]:
        made = original(steps, roots)
        chosen = {len(made) - 1} if indices is None else set(indices)
        return tuple(
            (content_id, moved(document) if number in chosen else document)
            for number, (content_id, document) in enumerate(made)
        )

    monkeypatch.setattr(replay_artefact, "run_recipe_steps", wrapped)


def _perturb_last_step_output(monkeypatch: pytest.MonkeyPatch, scale: float | None = None) -> None:
    """Change the last step's output only, as `_perturb_step_outputs`."""
    _perturb_step_outputs(monkeypatch, None, scale)


OTHER_CLASS: Final = "another-platform-class"


def _in_another_class(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the replay believe it runs on another platform class than the freeze."""
    monkeypatch.setattr(replay_artefact, "platform_class", lambda: OTHER_CLASS)


def _frozen_class(chain: Chain) -> str:
    expected = load_step_list((chain.freeze / STEP_LIST_FILE).read_bytes()).expected
    assert expected is not None
    return expected.platform_class


def _last_step(chain: Chain) -> int:
    return len(chain.recipe.steps) - 1


def _parts(verdict: ReplayDiffers | ReplayEpochDiffers) -> list[tuple[str, int]]:
    return [(mismatch.part, mismatch.index) for mismatch in verdict.mismatches]


def _same_answer(chain: Chain) -> ReplaySame:
    verdict = replay_frozen(chain.freeze, chain.data_root, read_entry)
    assert isinstance(verdict, ReplaySame)
    return verdict


def _reference_digest(document: Document) -> str:
    body = {key: value for key, value in dump_body(document).items() if key not in LINEAGE_FIELDS}
    preimage = b"spectrafit/values/v1\n" + document.DOC_TYPE.encode() + b"\n" + canonical_json(body)
    return hashlib.sha256(preimage).hexdigest()


def test_the_values_digest_has_a_named_format_and_a_fixed_definition(chain: Chain) -> None:
    assert VALUES_DIGEST_FORMAT == "spectrafit/values/v1"
    for document in chain.outputs:
        digest = values_digest(document)
        assert len(digest) == 64
        assert set(digest) <= set(HEX)
        assert digest == _reference_digest(document)


def test_the_values_digest_holds_the_numbers_not_the_lineage(
    chain: Chain, monkeypatch: pytest.MonkeyPatch
) -> None:
    document = chain.outputs[-1]
    before = values_digest(document)
    monkeypatch.setattr(PreparedSignal, "SCHEMA_VERSION", BUMPED)
    assert content_hash(document) != chain.output_ids[-1]  # the bump took effect
    assert values_digest(document) == before


def test_the_values_digest_moves_with_one_ulp_of_one_value(chain: Chain) -> None:
    document = chain.outputs[-1]
    assert isinstance(document, PreparedSignal)
    values = document.values.copy()
    values[0] = math.nextafter(values[0], math.inf)
    values.flags.writeable = False
    moved = document.model_copy(update={"values": values})
    assert values_digest(moved) != values_digest(document)


def test_the_exporter_writes_the_expected_answer_and_the_raw_hashes(chain: Chain) -> None:
    step_list = load_step_list((chain.freeze / STEP_LIST_FILE).read_bytes())
    expected = step_list.expected
    assert isinstance(expected, ExpectedAnswer)
    assert expected.digest_format == VALUES_DIGEST_FORMAT
    roots = [read_entry(entry, (chain.data_root / entry.file).read_bytes()) for entry in chain.raw]
    assert list(expected.roots) == [values_digest(root) for root in roots]
    assert list(expected.steps) == [values_digest(document) for document in chain.outputs]
    assert expected.platform_class == replay_artefact.platform_class()
    assert expected.final_doc_type == chain.outputs[-1].DOC_TYPE
    assert expected.steps[-1] == body_digest(expected.final_doc_type, expected.final_body)
    stripped = {k: v for k, v in dump_body(chain.outputs[-1]).items() if k not in LINEAGE_FIELDS}
    assert expected.final_body == parse_json(canonical_json(stripped))
    for entry in step_list.raw:
        assert entry.sha256 == chain.catalog[entry.file].sha256


def test_a_replay_of_the_unchanged_artefact_is_the_verdict_same(chain: Chain) -> None:
    verdict = replay_frozen(chain.freeze, chain.data_root, read_entry)
    assert isinstance(verdict, ReplaySame)
    assert verdict.verdict == "same"
    assert tuple(content_hash(document) for document in verdict.documents) == chain.output_ids


def test_documents_of_a_verdict_keep_their_own_types(chain: Chain) -> None:
    verdict = _same_answer(chain)
    assert [type(document) for document in verdict.documents] == [
        type(document) for document in chain.outputs
    ]
    again = TypeAdapter(ReplayVerdict).validate_python(verdict)
    assert isinstance(again, ReplaySame)
    assert [type(document) for document in again.documents] == [
        type(document) for document in chain.outputs
    ]


def test_a_changed_root_value_is_differs_at_that_root_and_at_the_final_output(
    chain: Chain,
) -> None:
    reader = _perturbing(chain.raw[0].file, 1e-9)
    verdict = replay_frozen(chain.freeze, chain.data_root, reader)
    assert isinstance(verdict, ReplayDiffers)
    assert verdict.verdict == "differs"
    assert _parts(verdict) == [("root", 0), ("step", 0), ("step", 1), ("final", _last_step(chain))]
    step_list = load_step_list((chain.freeze / STEP_LIST_FILE).read_bytes())
    assert step_list.expected is not None
    root_part, _, _, final_part = verdict.mismatches
    assert root_part.frozen == step_list.expected.roots[0]
    assert final_part.frozen == step_list.expected.steps[-1]
    assert final_part.replayed == values_digest(verdict.documents[-1])
    assert root_part.replayed != root_part.frozen
    assert len(verdict.documents) == len(chain.outputs)


def test_a_changed_final_output_alone_is_differs_at_the_final_part(
    chain: Chain, monkeypatch: pytest.MonkeyPatch
) -> None:
    _perturb_last_step_output(monkeypatch)
    verdict = replay_frozen(chain.freeze, chain.data_root, read_entry)
    assert isinstance(verdict, ReplayDiffers)
    assert _parts(verdict) == [("final", _last_step(chain))]
    assert verdict.mismatches[0].replayed == values_digest(verdict.documents[-1])
    assert verdict.mismatches[0].replayed != verdict.mismatches[0].frozen
    assert verdict.cross_class is None  # the last bit, on the same class: no tolerance


@pytest.mark.parametrize("position", [0, 1], ids=["root-0", "root-1"])
def test_a_tampered_root_digest_is_differs_naming_exactly_that_root(
    chain: Chain, position: int
) -> None:
    honest = _same_answer(chain)
    stored: dict[str, str] = {}

    def tamper(body: Body) -> None:
        roots = _list_at(_expected_of(body), "roots")
        stored["frozen"] = _flip(roots[position])
        roots[position] = stored["frozen"]

    _edit(chain, tamper)
    verdict = replay_frozen(chain.freeze, chain.data_root, read_entry)
    assert isinstance(verdict, ReplayDiffers)
    assert _parts(verdict) == [("root", position)]
    assert verdict.mismatches[0].frozen == stored["frozen"]
    assert verdict.mismatches[0].replayed != stored["frozen"]
    assert verdict.cross_class is None
    assert [content_hash(document) for document in verdict.documents] == [
        content_hash(document) for document in honest.documents
    ]


def test_a_tampered_final_digest_alone_is_refused_at_load(chain: Chain) -> None:
    """The digest and the body it stands for disagree: a damaged file, not an answer."""
    data = _edit(chain, _final_digest_flipped)
    with pytest.raises(ReplayArtefactError, match=r"final"):
        load_step_list(data)
    with pytest.raises(ReplayArtefactError, match=r"final"):
        replay_frozen(chain.freeze, chain.data_root, read_entry)


def test_a_final_body_edited_with_its_digest_is_differs_at_the_final_part(chain: Chain) -> None:
    honest = _same_answer(chain)
    stored: dict[str, str] = {}

    def tamper(body: Body) -> None:
        expected = _expected_of(body)
        final_body = expected["final_body"]
        assert isinstance(final_body, dict)
        values = final_body["values"]
        assert isinstance(values, list)
        values[3] = 1.5
        doc_type = expected["final_doc_type"]
        assert isinstance(doc_type, str)
        stored["final"] = body_digest(doc_type, final_body)
        _steps_of(expected)[-1] = stored["final"]

    data = _edit(chain, tamper)
    assert load_step_list(data).expected is not None  # the file is consistent and loads
    verdict = replay_frozen(chain.freeze, chain.data_root, read_entry)
    assert isinstance(verdict, ReplayDiffers)
    assert _parts(verdict) == [("final", _last_step(chain))]
    assert verdict.mismatches[0].frozen == stored["final"]
    assert verdict.cross_class is None
    assert [content_hash(document) for document in verdict.documents] == [
        content_hash(document) for document in honest.documents
    ]


def test_a_changed_core_epoch_is_epoch_differs_and_never_differs(chain: Chain) -> None:
    _edit(chain, lambda body: body.update(epoch=NUMERICS_EPOCH + 1))
    verdict = replay_frozen(chain.freeze, chain.data_root, read_entry)
    assert isinstance(verdict, ReplayEpochDiffers)
    assert verdict.verdict == "epoch_differs"
    assert verdict.core == CoreEpochChange(frozen=NUMERICS_EPOCH + 1, now=NUMERICS_EPOCH)
    assert verdict.format is None
    assert verdict.mismatches == ()
    assert len(verdict.documents) == len(chain.outputs)


def test_a_core_epoch_that_moved_in_the_code_is_epoch_differs(
    chain: Chain, monkeypatch: pytest.MonkeyPatch
) -> None:
    moved = NUMERICS_EPOCH + 1
    for module in (replay_artefact, hashing, identities):
        monkeypatch.setattr(module, "NUMERICS_EPOCH", moved)
    verdict = replay_frozen(chain.freeze, chain.data_root, read_entry)
    assert isinstance(verdict, ReplayEpochDiffers)
    assert verdict.core == CoreEpochChange(frozen=NUMERICS_EPOCH, now=moved)
    assert verdict.format is None


def test_a_changed_root_value_with_a_changed_core_epoch_is_differs_at_the_root_only(
    chain: Chain, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The roots are exact on every class and epoch; an epoch change cannot hide a changed root."""
    moved = NUMERICS_EPOCH + 1
    for module in (replay_artefact, hashing, identities):
        monkeypatch.setattr(module, "NUMERICS_EPOCH", moved)
    reader = _perturbing(chain.raw[0].file, 1e-9)
    verdict = replay_frozen(chain.freeze, chain.data_root, reader)
    assert isinstance(verdict, ReplayDiffers)
    assert _parts(verdict) == [("root", 0)]


def test_a_changed_root_value_with_an_edited_core_epoch_is_differs(chain: Chain) -> None:
    _edit(chain, lambda body: body.update(epoch=NUMERICS_EPOCH + 1))
    verdict = replay_frozen(chain.freeze, chain.data_root, _perturbing(chain.raw[0].file, 1e-9))
    assert isinstance(verdict, ReplayDiffers)
    assert _parts(verdict) == [("root", 0)]


def test_a_changed_core_epoch_reports_the_step_differences_as_information(
    chain: Chain, monkeypatch: pytest.MonkeyPatch
) -> None:
    _edit(chain, lambda body: body.update(epoch=NUMERICS_EPOCH + 1))
    _perturb_step_outputs(monkeypatch, [1])
    verdict = replay_frozen(chain.freeze, chain.data_root, read_entry)
    assert isinstance(verdict, ReplayEpochDiffers)
    assert verdict.core is not None
    assert _parts(verdict) == [("step", 1)]


def test_a_changed_root_value_with_a_foreign_digest_format_is_epoch_differs(chain: Chain) -> None:
    _edit(chain, lambda body: _expected_of(body).update(digest_format="spectrafit/values/v0"))
    verdict = replay_frozen(chain.freeze, chain.data_root, _perturbing(chain.raw[0].file, 1e-9))
    assert isinstance(verdict, ReplayEpochDiffers)
    assert verdict.format == FormatChange(frozen="spectrafit/values/v0", now=VALUES_DIGEST_FORMAT)
    assert verdict.mismatches == ()


def test_a_foreign_digest_format_with_longer_digests_loads_and_is_epoch_differs(
    chain: Chain,
) -> None:
    def longer(body: Body) -> None:
        expected = _expected_of(body)
        expected["digest_format"] = "spectrafit/values/v2"
        expected["roots"] = ["a" * 128 for _ in _list_at(expected, "roots")]
        expected["steps"] = ["b" * 128 for _ in _list_at(expected, "steps")]

    data = _edit(chain, longer)
    loaded = load_step_list(data)
    assert loaded.expected is not None
    assert loaded.expected.roots[0] == "a" * 128
    verdict = replay_frozen(chain.freeze, chain.data_root, read_entry)
    assert isinstance(verdict, ReplayEpochDiffers)
    assert verdict.format == FormatChange(frozen="spectrafit/values/v2", now=VALUES_DIGEST_FORMAT)
    assert verdict.mismatches == ()


def test_a_digest_of_the_current_format_must_have_exactly_64_digits(chain: Chain) -> None:
    def longer(body: Body) -> None:
        expected = _expected_of(body)
        expected["roots"] = ["a" * 128 for _ in _list_at(expected, "roots")]

    data = _edit(chain, longer)
    with pytest.raises(ReplayArtefactError, match=r"64"):
        load_step_list(data)


def test_a_changed_digest_format_is_epoch_differs_with_no_digest_comparison(chain: Chain) -> None:
    older = "spectrafit/values/v0"
    _edit(chain, lambda body: _expected_of(body).update(digest_format=older))
    verdict = replay_frozen(chain.freeze, chain.data_root, read_entry)
    assert isinstance(verdict, ReplayEpochDiffers)
    assert verdict.format == FormatChange(frozen=older, now=VALUES_DIGEST_FORMAT)
    assert verdict.core is None
    assert verdict.mismatches == ()


def test_a_digest_format_that_moved_in_the_code_is_epoch_differs(
    chain: Chain, monkeypatch: pytest.MonkeyPatch
) -> None:
    newer = "spectrafit/values/v2"
    monkeypatch.setattr(replay_artefact, "VALUES_DIGEST_FORMAT", newer)
    verdict = replay_frozen(chain.freeze, chain.data_root, read_entry)
    assert isinstance(verdict, ReplayEpochDiffers)
    assert verdict.format == FormatChange(frozen="spectrafit/values/v1", now=newer)
    assert verdict.core is None
    assert verdict.mismatches == ()


def test_core_and_format_changes_are_both_reported(chain: Chain) -> None:
    older = "spectrafit/values/v0"

    def change(body: Body) -> None:
        body["epoch"] = NUMERICS_EPOCH + 1
        _expected_of(body)["digest_format"] = older

    _edit(chain, change)
    verdict = replay_frozen(chain.freeze, chain.data_root, read_entry)
    assert isinstance(verdict, ReplayEpochDiffers)
    assert verdict.core is not None
    assert verdict.format is not None


def test_the_values_digest_does_not_depend_on_how_the_numbers_were_spelled() -> None:
    body: dict[str, JsonValue] = {"b": [1.0, 0.1, 1e2], "a": {"x": True, "y": None}, "c": "t"}
    respelled = (
        b'{"c":"t","b":[1,0.1000000000000000055511151231257827,100.0],"a":{"y":null,"x":true}}'
    )
    assert body_digest("raw_signal", parse_json(respelled)) == body_digest("raw_signal", body)
    assert body_digest("raw_signal", dict(reversed(list(body.items())))) == body_digest(
        "raw_signal", body
    )
    assert body_digest("prepared_signal", body) != body_digest("raw_signal", body)
    digest = body_digest("raw_signal", body)
    assert len(digest) == 64
    assert set(digest) <= set(HEX)


def test_an_answer_frozen_before_the_key_version_is_judged_in_its_class_as_before(
    chain: Chain, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stored class without a key version still means bit for bit where its facts agree."""
    old = _frozen_class(chain).removeprefix("v2-").split("+")[0]
    _edit(chain, lambda body: _expected_of(body).update({"platform_class": old}))
    assert _frozen_class(chain) == old
    _same_answer(chain)
    _perturb_last_step_output(monkeypatch)
    verdict = replay_frozen(chain.freeze, chain.data_root, read_entry)
    assert isinstance(verdict, ReplayDiffers)
    assert verdict.cross_class is None


def test_the_last_bit_on_another_class_is_same_within_tolerance_not_same(
    chain: Chain, monkeypatch: pytest.MonkeyPatch
) -> None:
    frozen_class = _frozen_class(chain)
    _in_another_class(monkeypatch)
    _perturb_last_step_output(monkeypatch)
    verdict = replay_frozen(chain.freeze, chain.data_root, read_entry)
    assert isinstance(verdict, ReplaySameWithinTolerance)
    assert verdict.verdict == "same_within_tolerance"
    assert (verdict.frozen_class, verdict.now_class) == (frozen_class, OTHER_CLASS)
    assert 0.0 < verdict.worst_ratio <= 1.0
    assert len(verdict.documents) == len(chain.outputs)


def test_a_bit_identical_replay_on_another_class_is_never_same(
    chain: Chain, monkeypatch: pytest.MonkeyPatch
) -> None:
    frozen_class = _frozen_class(chain)
    _in_another_class(monkeypatch)
    verdict = replay_frozen(chain.freeze, chain.data_root, read_entry)
    assert isinstance(verdict, ReplaySameWithinTolerance)
    assert verdict.worst_ratio == 0.0
    assert (verdict.frozen_class, verdict.now_class) == (frozen_class, OTHER_CLASS)


def test_a_change_beyond_the_tolerance_on_another_class_is_differs_naming_the_value(
    chain: Chain, monkeypatch: pytest.MonkeyPatch
) -> None:
    frozen_class = _frozen_class(chain)
    _in_another_class(monkeypatch)
    _perturb_last_step_output(monkeypatch, scale=1e-9)
    verdict = replay_frozen(chain.freeze, chain.data_root, read_entry)
    assert isinstance(verdict, ReplayDiffers)
    assert _parts(verdict) == [("final", _last_step(chain))]
    assert verdict.cross_class == CrossClassDetail(
        frozen_class=frozen_class, now_class=OTHER_CLASS, pointer="/values/0"
    )


def test_a_structural_difference_on_another_class_is_differs_at_that_pointer(
    chain: Chain, monkeypatch: pytest.MonkeyPatch
) -> None:
    def shorter(body: Body) -> None:
        final_body = _expected_of(body)["final_body"]
        assert isinstance(final_body, dict)
        sigma = final_body["sigma"]
        assert isinstance(sigma, list)
        sigma.pop()
        expected = _expected_of(body)
        doc_type = expected["final_doc_type"]
        assert isinstance(doc_type, str)
        _steps_of(expected)[-1] = body_digest(doc_type, final_body)

    _edit(chain, shorter)
    _in_another_class(monkeypatch)
    verdict = replay_frozen(chain.freeze, chain.data_root, read_entry)
    assert isinstance(verdict, ReplayDiffers)
    assert verdict.cross_class is not None
    assert verdict.cross_class.pointer == "/sigma"


def test_a_root_mismatch_on_another_class_is_differs_because_roots_are_exact(
    chain: Chain, monkeypatch: pytest.MonkeyPatch
) -> None:
    def tamper(body: Body) -> None:
        roots = _list_at(_expected_of(body), "roots")
        roots[1] = _flip(roots[1])

    _edit(chain, tamper)
    _in_another_class(monkeypatch)
    verdict = replay_frozen(chain.freeze, chain.data_root, read_entry)
    assert isinstance(verdict, ReplayDiffers)
    assert _parts(verdict) == [("root", 1)]  # the final output is within tolerance
    assert verdict.cross_class is None


def test_a_changed_root_value_on_another_class_is_differs(
    chain: Chain, monkeypatch: pytest.MonkeyPatch
) -> None:
    _in_another_class(monkeypatch)
    verdict = replay_frozen(chain.freeze, chain.data_root, _perturbing(chain.raw[0].file, 1e-9))
    assert isinstance(verdict, ReplayDiffers)
    assert ("root", 0) in _parts(verdict)


def test_a_root_mismatch_keeps_the_cross_class_detail_and_the_uncompared_steps(
    chain: Chain, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A root that disagrees under an unchanged core epoch still carries what the steps showed."""

    def tamper(body: Body) -> None:
        roots = _list_at(_expected_of(body), "roots")
        roots[1] = _flip(roots[1])

    _edit(chain, tamper)
    _in_another_class(monkeypatch)
    _perturb_step_outputs(monkeypatch, [0, _last_step(chain)], scale=1e-9)
    verdict = replay_frozen(chain.freeze, chain.data_root, read_entry)
    assert isinstance(verdict, ReplayDiffers)
    assert _parts(verdict) == [("root", 1), ("final", _last_step(chain))]
    assert verdict.cross_class == CrossClassDetail(
        frozen_class=_frozen_class(chain), now_class=OTHER_CLASS, pointer="/values/0"
    )
    assert verdict.not_compared == (0,)


def test_a_differs_needs_a_mismatch_and_an_epoch_verdict_needs_a_change() -> None:
    with pytest.raises(ValidationError):
        ReplayDiffers(verdict="differs", mismatches=(), documents=())
    with pytest.raises(ValidationError):
        ReplayEpochDiffers(
            verdict="epoch_differs", core=None, format=None, mismatches=(), documents=()
        )


def test_a_verdict_is_frozen_and_closed_and_its_digests_are_lowercase_hex() -> None:
    same = ReplaySame(verdict="same", documents=())
    with pytest.raises(ValidationError):
        same.documents = ()  # ty: ignore[invalid-assignment]  # frozen: the point of the test
    with pytest.raises(ValidationError):
        ReplaySame.model_validate({"verdict": "same", "documents": [], "extra": 1})
    with pytest.raises(ValidationError):
        DigestMismatch(part="root", index=0, frozen="A" * 64, replayed="b" * 64)
    with pytest.raises(ValidationError):
        DigestMismatch(part="root", index=0, frozen="a" * 63, replayed="b" * 64)
    assert DigestMismatch(part="final", index=2, frozen="a" * 64, replayed="b" * 64).part == "final"
    with pytest.raises(ValidationError):
        ReplaySameWithinTolerance(
            verdict="same_within_tolerance",
            frozen_class="a",
            now_class="b",
            worst_ratio=-1.0,
            documents=(),
        )
    detail = CrossClassDetail(frozen_class="a", now_class="b", pointer="/values/0")
    assert detail.pointer == "/values/0"


def test_a_raw_hash_edited_in_the_step_list_is_an_error(chain: Chain) -> None:
    def edit(body: Body) -> None:
        entry = _raw_entry(body, 0)
        entry["sha256"] = _flip(entry["sha256"])

    _edit(chain, edit)
    with pytest.raises(ReplayArtefactError, match=r"scans/a\.dat"):
        replay_frozen(chain.freeze, chain.data_root, read_entry)


def test_a_raw_file_and_its_catalog_line_swapped_together_is_an_error(chain: Chain) -> None:
    """The catalog agrees with the bytes now; the step list's own hash does not."""
    target = chain.raw[1].file
    swapped = b"1 2 3\n4 5 6\n"
    (chain.data_root / target).write_bytes(swapped)
    lines: list[bytes] = []
    for line in (chain.freeze / CATALOG_FILE).read_bytes().splitlines():
        entry = ExternalFile.model_validate_json(line)
        if entry.path == target:
            entry = ExternalFile(
                path=target, bytes=len(swapped), sha256=hashlib.sha256(swapped).hexdigest()
            )
        lines.append(canonical_json(entry.model_dump(mode="json")) + b"\n")
    (chain.freeze / CATALOG_FILE).write_bytes(b"".join(lines))
    with pytest.raises(ReplayArtefactError, match=r"scans/b\.dat"):
        replay_frozen(chain.freeze, chain.data_root, read_entry)


def test_changed_raw_bytes_stop_the_replay_with_the_hash_mismatch(chain: Chain) -> None:
    assert isinstance(_same_answer(chain), ReplaySame)
    (chain.data_root / chain.raw[1].file).write_bytes(b"1 2 3\n4 5 6\n")
    with pytest.raises(ExternalHashMismatchError):
        replay_frozen(chain.freeze, chain.data_root, read_entry)


def test_a_step_list_without_the_expected_answer_loads_but_does_not_replay(chain: Chain) -> None:
    assert isinstance(_same_answer(chain), ReplaySame)  # control: the answer is there

    def drop(body: Body) -> None:
        _expected_of(body)
        del body["expected"]

    data = _edit(chain, drop)
    assert load_step_list(data).expected is None
    with pytest.raises(ReplayArtefactError, match=r"no expected answer"):
        replay_frozen(chain.freeze, chain.data_root, read_entry)


def test_a_raw_entry_without_its_hash_does_not_replay(chain: Chain) -> None:
    assert isinstance(_same_answer(chain), ReplaySame)

    def drop(body: Body) -> None:
        entry = _raw_entry(body, 1)
        del entry["sha256"]

    data = _edit(chain, drop)
    assert load_step_list(data).raw[1].sha256 is None
    with pytest.raises(ReplayArtefactError, match=r"no expected answer"):
        replay_frozen(chain.freeze, chain.data_root, read_entry)


def test_an_artefact_written_before_the_expected_answer_is_refused(chain: Chain) -> None:
    assert isinstance(_same_answer(chain), ReplaySame)
    envelope = _envelope(chain)
    body = _body_of(envelope)
    _expected_of(body)
    del body["expected"]
    for index in range(len(chain.raw)):
        del _raw_entry(body, index)["sha256"]
    envelope["schema_version"] = "1-0-1"
    _write(chain, envelope)
    with pytest.raises(ReplayArtefactError, match=r"no expected answer"):
        replay_frozen(chain.freeze, chain.data_root, read_entry)


def _refused(chain: Chain, edit: Edit, match: str) -> None:
    """Require the unedited file to load with its expected answer and the edited one not to.

    The control first, so a refusal cannot come from a field that does not exist yet.
    """
    good = (chain.freeze / STEP_LIST_FILE).read_bytes()
    loaded = load_step_list(good)
    assert loaded.expected is not None
    assert all(entry.sha256 is not None for entry in loaded.raw)
    data = _edit(chain, edit)
    with pytest.raises(ReplayArtefactError, match=match):
        load_step_list(data)


def _set(key: str, value: JsonValue) -> Edit:
    def edit(body: Body) -> None:
        _expected_of(body)[key] = value

    return edit


def _first_root(value: JsonValue) -> Edit:
    def edit(body: Body) -> None:
        _list_at(_expected_of(body), "roots")[0] = value

    return edit


def _del(key: str) -> Edit:
    def edit(body: Body) -> None:
        del _expected_of(body)[key]

    return edit


def _final_digest_flipped(body: Body) -> None:
    steps = _steps_of(_expected_of(body))
    steps[-1] = _flip(steps[-1])


def _final_body_edited(body: Body) -> None:
    final_body = _expected_of(body)["final_body"]
    assert isinstance(final_body, dict)
    values = final_body["values"]
    assert isinstance(values, list)
    values[0] = 0.5


def _final_body_with_a_content_id(body: Body) -> None:
    final_body = _expected_of(body)["final_body"]
    assert isinstance(final_body, dict)
    final_body["axis_unit"] = "sha256:" + "c" * 64


def _last_step_is(value: JsonValue) -> Edit:
    def edit(body: Body) -> None:
        _steps_of(_expected_of(body))[-1] = value

    return edit


def _drop_last_step(body: Body) -> None:
    _steps_of(_expected_of(body)).pop()


def _add_a_step(body: Body) -> None:
    _steps_of(_expected_of(body)).append("a" * 64)


def _drop_last_root(body: Body) -> None:
    _list_at(_expected_of(body), "roots").pop()


def _add_a_root(body: Body) -> None:
    _list_at(_expected_of(body), "roots").append("a" * 64)


def _raw_hash(value: JsonValue) -> Edit:
    def edit(body: Body) -> None:
        _raw_entry(body, 0)["sha256"] = value

    return edit


_REFUSED: Final = [
    pytest.param(_set("unknown", 1), "expected", id="expected-unknown-key"),
    pytest.param(_del("steps"), "steps", id="expected-steps-missing"),
    pytest.param(_set("final", "a" * 64), "final", id="expected-final-is-an-unknown-key"),
    pytest.param(_set("steps", []), "steps", id="steps-empty"),
    pytest.param(_set("steps", None), "steps", id="steps-null"),
    pytest.param(_drop_last_step, "steps", id="steps-fewer-than-the-list"),
    pytest.param(_add_a_step, "steps", id="steps-more-than-the-list"),
    pytest.param(_last_step_is("A" * 64), "steps", id="step-uppercase-hex"),
    pytest.param(_last_step_is("b" * 63), "steps", id="step-63-digits"),
    pytest.param(_last_step_is("b" * 65), "steps", id="step-65-digits"),
    pytest.param(_last_step_is("b" * 15), "steps", id="step-15-digits"),
    pytest.param(_last_step_is("sha256:" + "b" * 64), "content id", id="step-as-a-content-id"),
    pytest.param(_del("roots"), "roots", id="expected-roots-missing"),
    pytest.param(_del("digest_format"), "digest_format", id="expected-format-missing"),
    pytest.param(_del("final_body"), "final_body", id="expected-final-body-missing"),
    pytest.param(_del("final_doc_type"), "final_doc_type", id="expected-final-doc-type-missing"),
    pytest.param(_del("platform_class"), "platform_class", id="expected-platform-class-missing"),
    pytest.param(_set("platform_class", ""), "platform_class", id="platform-class-empty"),
    pytest.param(_set("final_doc_type", ""), "final_doc_type", id="final-doc-type-empty"),
    pytest.param(_set("final_body", None), "final_body", id="final-body-null"),
    pytest.param(_set("final_doc_type", "another_type"), "final", id="final-doc-type-changed"),
    pytest.param(_final_digest_flipped, "final", id="final-is-not-the-digest-of-its-body"),
    pytest.param(_final_body_edited, "final", id="final-body-edited-alone"),
    pytest.param(_final_body_with_a_content_id, "content id", id="final-body-names-a-content-id"),
    pytest.param(_drop_last_root, "roots", id="roots-fewer-than-raw"),
    pytest.param(_add_a_root, "roots", id="roots-more-than-raw"),
    pytest.param(_set("roots", []), "roots", id="roots-empty"),
    pytest.param(_first_root("A" * 64), "roots", id="root-uppercase-hex"),
    pytest.param(_first_root("a" * 63), "roots", id="root-63-digits"),
    pytest.param(_first_root("a" * 65), "roots", id="root-65-digits"),
    pytest.param(_first_root("g" * 64), "roots", id="root-not-hex"),
    pytest.param(_set("digest_format", 1), "digest_format", id="format-not-text"),
    pytest.param(
        lambda body: body.update(expected="a" * 64), "expected", id="expected-not-an-object"
    ),
    pytest.param(lambda body: body.update(expected=None), "expected", id="expected-explicit-null"),
    pytest.param(_raw_hash(None), "sha256", id="raw-hash-explicit-null"),
    pytest.param(_raw_hash("A" * 64), "sha256", id="raw-hash-uppercase-hex"),
    pytest.param(_raw_hash("a" * 63), "sha256", id="raw-hash-63-digits"),
    pytest.param(_raw_hash("sha256:" + "a" * 64), "content id", id="raw-hash-as-a-content-id"),
]


@pytest.mark.parametrize(("edit", "match"), _REFUSED)
def test_the_loader_refuses_a_malformed_expected_answer_or_raw_hash(
    chain: Chain, edit: Edit, match: str
) -> None:
    _refused(chain, edit, match)


def _export(chain: Chain, raw: Sequence[RawEntry]) -> None:
    export_replay_artefact(
        chain.lineage,
        raw,
        manifest=chain.manifest,
        catalog=chain.catalog,
        data_root=chain.data_root,
        reader=read_entry,
        freeze_dir=chain.freeze,
    )


def test_the_exporter_refuses_a_caller_hash_that_differs_from_the_catalog(tmp_path: Path) -> None:
    built = build_chain(tmp_path)
    wrong = built.raw[0].model_copy(update={"sha256": "0" * 64})
    with pytest.raises(ReplayArtefactError, match=r"scans/a\.dat"):
        _export(built, (wrong, built.raw[1]))
    assert list(built.freeze.iterdir()) == []


def test_the_exporter_takes_a_caller_hash_that_equals_the_catalog(tmp_path: Path) -> None:
    built = build_chain(tmp_path)
    given = tuple(
        entry.model_copy(update={"sha256": built.catalog[entry.file].sha256}) for entry in built.raw
    )
    _export(built, given)
    verdict = replay_frozen(built.freeze, built.data_root, read_entry)
    assert isinstance(verdict, ReplaySame)
    stored = load_step_list((built.freeze / STEP_LIST_FILE).read_bytes())
    assert [entry.sha256 for entry in stored.raw] == [entry.sha256 for entry in given]


def test_a_fresh_export_replays_to_the_verdict_same(tmp_path: Path) -> None:
    built = build_chain(tmp_path)
    _export(built, built.raw)
    assert isinstance(replay_frozen(built.freeze, built.data_root, read_entry), ReplaySame)


def _problem_of(call: Callable[[], object]) -> tuple[str, str]:
    """Run a call that must raise `ReplayArtefactError` and return its two texts.

    Returns:
        tuple[str, str]: The problem and the next step, exactly.
    """
    with pytest.raises(ReplayArtefactError) as caught:
        call()
    return caught.value.problem, caught.value.next_step


def test_a_final_digest_that_is_not_the_digest_of_its_body_says_so(chain: Chain) -> None:
    data = _edit(chain, _final_digest_flipped)
    assert _problem_of(lambda: load_step_list(data)) == (
        "the expected answer's final digest is not the digest of its final body",
        "write the step list again with the exporter",
    )


def test_a_step_list_hash_that_is_not_the_catalogs_says_so(chain: Chain) -> None:
    def edit(body: Body) -> None:
        entry = _raw_entry(body, 0)
        entry["sha256"] = _flip(entry["sha256"])

    _edit(chain, edit)
    assert _problem_of(lambda: replay_frozen(chain.freeze, chain.data_root, read_entry)) == (
        "the step list's hash of scans/a.dat is not the hash catalog's",
        "take the step list and the catalog from an unchanged copy, or export them again",
    )


def test_a_step_list_without_the_expected_answer_says_what_to_do(chain: Chain) -> None:
    def drop(body: Body) -> None:
        _expected_of(body)
        del body["expected"]

    _edit(chain, drop)
    assert _problem_of(lambda: replay_frozen(chain.freeze, chain.data_root, read_entry)) == (
        "the step list holds no expected answer; it has an older schema version",
        "export the replay artefact again",
    )


def test_a_raw_entry_without_its_hash_says_which_entry(chain: Chain) -> None:
    def drop(body: Body) -> None:
        del _raw_entry(body, 1)["sha256"]

    _edit(chain, drop)
    assert _problem_of(lambda: replay_frozen(chain.freeze, chain.data_root, read_entry)) == (
        "raw entry 1 has no sha256, so the step list holds no expected answer",
        "export the replay artefact again",
    )


def test_a_null_expected_answer_or_hash_says_absent_is_the_one_form(chain: Chain) -> None:
    null_expected = _edit(chain, lambda body: body.update(expected=None))
    problem, _ = _problem_of(lambda: load_step_list(null_expected))
    assert "expected is stored as null; absent is the one stored form of no answer" in problem

    def null_hash(body: Body) -> None:
        _raw_entry(body, 0)["sha256"] = None

    data = _edit(chain, null_hash)
    problem, _ = _problem_of(lambda: load_step_list(data))
    assert "sha256 is stored as null; absent is the one stored form of no hash" in problem


def test_a_hash_the_caller_gives_that_is_not_the_catalogs_says_so(tmp_path: Path) -> None:
    built = build_chain(tmp_path)
    wrong = built.raw[0].model_copy(update={"sha256": "0" * 64})
    assert _problem_of(lambda: _export(built, (wrong, built.raw[1]))) == (
        "the given hash of scans/a.dat is not the hash catalog's",
        "leave the hash out; the exporter takes the catalog's",
    )


def test_a_body_that_is_not_an_object_is_a_defect_of_the_document_type(
    chain: Chain, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(replay_artefact, "normalised", lambda _value: [1])
    assert _problem_of(lambda: _normalised(chain.outputs[-1])) == (
        "a document body is not an object",
        "report this as a defect of the document type",
    )


def _unstable_reader(after: int) -> RootReader:
    """A reader that gives the same signal for ``after`` calls and a changed one from then on.

    Returns:
        RootReader: The reader; the export reads each of its two files three times.
    """
    calls: list[int] = []

    def read(entry: RawEntry, data: bytes) -> RawSignal:
        calls.append(1)
        signal = read_entry(entry, data)
        if len(calls) <= after:
            return signal
        values = signal.values.copy()
        values[values.size // 2] *= 1.0 + 1e-9
        values.flags.writeable = False
        return signal.model_copy(update={"values": values})

    return read


def test_an_artefact_that_does_not_replay_to_its_own_answer_is_not_written(tmp_path: Path) -> None:
    built = build_chain(tmp_path)
    reader = _unstable_reader(after=4)

    def export() -> object:
        return export_replay_artefact(
            built.lineage,
            built.raw,
            manifest=built.manifest,
            catalog=built.catalog,
            data_root=built.data_root,
            reader=reader,
            freeze_dir=built.freeze,
        )

    assert _problem_of(export) == (
        "the artefact does not replay to its own expected answer (differs)",
        "check that the reader gives the same signal twice",
    )
    assert list(built.freeze.iterdir()) == []


def test_every_fit_request_is_validated_at_each_load_and_replay_of_the_export(
    tmp_path: Path,
) -> None:
    built = build_chain(tmp_path)
    seen: list[JsonValue] = []

    def validator(request: JsonValue) -> None:
        seen.append(request)

    fits = (FitEntry(input=StepNode(origin="step", index=4), request={"model": "line"}),)
    export_replay_artefact(
        built.lineage,
        built.raw,
        manifest=built.manifest,
        catalog=built.catalog,
        data_root=built.data_root,
        reader=read_entry,
        freeze_dir=built.freeze,
        fits=fits,
        fit_validator=validator,
    )
    assert seen == [{"model": "line"}] * 5


def _freeze_independent(base: Path) -> Chain:
    """Freeze the lineage of two independent chains of steps.

    Returns:
        Chain: The synthetic chain whose freeze directory holds that artefact.
    """
    built = build_chain(base)
    export_replay_artefact(
        independent_lineage(built),
        built.raw,
        manifest=built.manifest,
        catalog=built.catalog,
        data_root=built.data_root,
        reader=read_entry,
        freeze_dir=built.freeze,
    )
    return built


def test_a_changed_early_step_of_an_independent_chain_is_differs_at_that_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = _freeze_independent(tmp_path)
    assert isinstance(replay_frozen(built.freeze, built.data_root, read_entry), ReplaySame)
    _perturb_step_outputs(monkeypatch, [0])
    verdict = replay_frozen(built.freeze, built.data_root, read_entry)
    assert isinstance(verdict, ReplayDiffers)
    assert _parts(verdict) == [("step", 0)]
    assert verdict.cross_class is None
    assert verdict.not_compared == ()


def test_a_changed_intermediate_step_on_another_class_is_not_compared_and_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = _freeze_independent(tmp_path)
    _in_another_class(monkeypatch)
    _perturb_step_outputs(monkeypatch, [0])
    verdict = replay_frozen(built.freeze, built.data_root, read_entry)
    assert isinstance(verdict, ReplaySameWithinTolerance)
    assert verdict.not_compared == (0,)
    assert verdict.worst_ratio == 0.0


def test_a_replay_on_another_class_lists_no_step_as_not_compared_when_all_digests_agree(
    chain: Chain, monkeypatch: pytest.MonkeyPatch
) -> None:
    _in_another_class(monkeypatch)
    verdict = replay_frozen(chain.freeze, chain.data_root, read_entry)
    assert isinstance(verdict, ReplaySameWithinTolerance)
    assert verdict.not_compared == ()


def test_not_compared_steps_and_a_failed_final_are_both_reported_on_another_class(
    chain: Chain, monkeypatch: pytest.MonkeyPatch
) -> None:
    _in_another_class(monkeypatch)
    _perturb_step_outputs(monkeypatch, [1, _last_step(chain)], scale=1e-9)
    verdict = replay_frozen(chain.freeze, chain.data_root, read_entry)
    assert isinstance(verdict, ReplayDiffers)
    assert _parts(verdict) == [("final", _last_step(chain))]
    assert verdict.not_compared == (1,)
    assert verdict.cross_class is not None


def test_a_zero_that_differs_only_in_its_sign_is_the_same_value(
    chain: Chain, monkeypatch: pytest.MonkeyPatch
) -> None:
    def zero(body: Body) -> None:
        expected = _expected_of(body)
        final_body = expected["final_body"]
        assert isinstance(final_body, dict)
        values = final_body["values"]
        assert isinstance(values, list)
        values[0] = 0.0
        doc_type = expected["final_doc_type"]
        assert isinstance(doc_type, str)
        _steps_of(expected)[-1] = body_digest(doc_type, final_body)

    _edit(chain, zero)
    _perturb_step_outputs(monkeypatch, None, to=-0.0)
    assert isinstance(replay_frozen(chain.freeze, chain.data_root, read_entry), ReplaySame)


def _lineage_with_output(lineage: Lineage, number: int, content_id: str) -> Lineage:
    outputs = list(lineage.step_outputs)
    outputs[number] = content_id
    return lineage.model_copy(update={"step_outputs": tuple(outputs)})


def _export_lineage(built: Chain, lineage: Lineage) -> object:
    return export_replay_artefact(
        lineage,
        built.raw,
        manifest=built.manifest,
        catalog=built.catalog,
        data_root=built.data_root,
        reader=read_entry,
        freeze_dir=built.freeze,
    )


def test_the_exporter_refuses_a_stored_result_that_does_not_reproduce_from_the_raw_files(
    tmp_path: Path,
) -> None:
    built = build_chain(tmp_path)
    other = _lineage_with_output(built.lineage, 1, built.root_ids[0])
    with pytest.raises(StoredResultMismatchError) as caught:
        _export_lineage(built, other)
    assert caught.value.problem == (
        "step 1 replays at export to another document than the stored result holds; "
        "the stored result does not reproduce from the raw files"
    )
    assert caught.value.next_step == (
        "do not export this result: a step or the reader is not deterministic, or the store was "
        "changed; replay it with sf.commit and report the step"
    )
    assert list(built.freeze.iterdir()) == []


def test_the_exporter_names_the_first_step_that_replays_to_another_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = build_chain(tmp_path)
    _perturb_step_outputs(monkeypatch, [2, 4])
    with pytest.raises(StoredResultMismatchError, match=r"step 2 replays"):
        _export_lineage(built, built.lineage)
    assert list(built.freeze.iterdir()) == []


def test_the_exporter_refuses_a_lineage_with_a_missing_step_output(tmp_path: Path) -> None:
    built = build_chain(tmp_path)
    short = built.lineage.model_copy(update={"step_outputs": built.lineage.step_outputs[:-1]})
    with pytest.raises(StoredResultMismatchError) as caught:
        _export_lineage(built, short)
    assert caught.value.problem == "the lineage names 4 step outputs, the step list has 5 steps"
    assert list(built.freeze.iterdir()) == []


def test_the_stored_result_error_is_a_sibling_of_the_artefact_error() -> None:
    assert not issubclass(StoredResultMismatchError, ReplayArtefactError)
    assert StoredResultMismatchError.__mro__[1] is SpectraFitError


@pytest.mark.parametrize(
    "number", [float(2**53), 1e16, -1e20, 9.99e20], ids=["2^53", "1e16", "-1e20", "9.99e20"]
)
def test_a_final_body_with_a_large_float_round_trips_as_a_float(
    chain: Chain, number: float
) -> None:
    def large(body: Body) -> None:
        expected = _expected_of(body)
        final_body = expected["final_body"]
        assert isinstance(final_body, dict)
        final_body["values"] = [number, 1.5]
        doc_type = expected["final_doc_type"]
        assert isinstance(doc_type, str)
        _steps_of(expected)[-1] = body_digest(doc_type, final_body)

    data = _edit(chain, large)
    loaded = load_step_list(data)
    assert loaded.expected is not None
    values = loaded.expected.final_body["values"]
    assert isinstance(values, list)
    assert [type(value) for value in values] == [float, float]
    assert values[0] == number
    assert load_step_list(dump_envelope(loaded)) == loaded


def _final_body_edited_to(final_values: JsonValue, extra: JsonValue = None) -> Edit:
    def edit(body: Body) -> None:
        expected = _expected_of(body)
        final_body = expected["final_body"]
        assert isinstance(final_body, dict)
        final_body["values"] = final_values
        if extra is not None:
            final_body["extra"] = extra
        doc_type = expected["final_doc_type"]
        assert isinstance(doc_type, str)
        _steps_of(expected)[-1] = body_digest(doc_type, final_body)

    return edit


def test_the_largest_safe_integers_stay_integers_and_the_next_ones_become_floats(
    chain: Chain,
) -> None:
    safe = 2**53 - 1
    data = _edit(chain, _final_body_edited_to([safe, -safe, float(2**53), -float(2**53), 7]))
    loaded = load_step_list(data)
    assert loaded.expected is not None
    values = loaded.expected.final_body["values"]
    assert isinstance(values, list)
    assert [type(value) for value in values] == [int, int, float, float, int]
    assert values == [safe, -safe, float(2**53), -float(2**53), 7]


def test_a_large_number_in_any_nesting_of_lists_and_dicts_becomes_a_float(chain: Chain) -> None:
    nested: JsonValue = {"k": [[1e16], {"d": [1e16, {"e": -1e20}]}], "m": {"n": {"o": 1e16}}}
    data = _edit(chain, _final_body_edited_to([1.5], nested))
    loaded = load_step_list(data)
    assert loaded.expected is not None
    extra = loaded.expected.final_body["extra"]
    assert isinstance(extra, dict)
    k, m = extra["k"], extra["m"]
    assert isinstance(k, list)
    assert isinstance(m, dict)
    inner = k[1]
    assert isinstance(inner, dict)
    d = inner["d"]
    assert isinstance(d, list)
    assert k[0] == [1e16]
    assert isinstance(k[0], list)
    assert type(k[0][0]) is float
    assert type(d[0]) is float
    assert isinstance(d[1], dict)
    assert type(d[1]["e"]) is float
    assert isinstance(m["n"], dict)
    assert type(m["n"]["o"]) is float


def test_a_synthetic_chain_of_values_near_1e16_exports_and_replays_to_same(tmp_path: Path) -> None:
    built = build_chain(tmp_path, scale=1e15)
    _export_lineage(built, built.lineage)
    verdict = replay_frozen(built.freeze, built.data_root, read_entry)
    assert isinstance(verdict, ReplaySame)
    step_list = load_step_list((built.freeze / STEP_LIST_FILE).read_bytes())
    assert step_list.expected is not None
    values = step_list.expected.final_body["values"]
    assert isinstance(values, list)
    assert all(isinstance(value, float) and value > 1e15 for value in values[:3])
