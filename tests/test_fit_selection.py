"""Selection by filter and metadata as batch input.

The project is the 50-spectrum one of `tests.selection_project`; every expected set below is
written out by hand from its table, never computed by a query.
"""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import TypeAdapter, ValidationError
from tests.batch_fixtures import is_drop_one_refit, items, template
from tests.selection_project import (
    COUNT,
    TEMPERATURES,
    add_spectrum,
    build_project,
    label_of,
    metadata_of,
)

from spectrafit.errors import SpectraFitError
from spectrafit.fitting import EngineInfo, EngineOutcome, FitData, FitRequest, Vector
from spectrafit.fitting._core import CoreEngine
from spectrafit.fitting.batch import (
    BatchError,
    ResultsTable,
    replay_selection,
    run_batch,
    run_selection,
)
from spectrafit.model.components import FitModel
from spectrafit.project import Metadata, MetaItem
from spectrafit.project.registry import Registry
from spectrafit.project.selection import (
    AllOf,
    AnyOf,
    Between,
    Candidate,
    EmptySelectionError,
    Equals,
    Filter,
    IsMissing,
    MistypedMetadataError,
    Not,
    OneOf,
    Selection,
    project_candidates,
    select,
)
from spectrafit.project.session import ProjectSession
from spectrafit.project.store import ObjectStore
from spectrafit.schema import Document

type Table = Mapping[str, int]

F1: Final = AllOf(
    parts=(Equals(field="sample", value="FeS"), Equals(field="quality", value="good"))
)
F1_SET: Final = frozenset({0, 1, 2, 4, 5, 6, 7, 9, 10, 12, 14, 15, 16, 18, 19})
"""FeS is 0 to 19; of these 3, 11, 17 are bad, 8 marginal and 13 has no sample."""

F2: Final = Between(field="temperature", low=250, high=300)
F2_SET: Final = frozenset({3, 8, 9, 13, 14, 18, 19, 23, 24, 28, 29, 33, 34, 38, 39, 43, 44, 48, 49})
"""i % 5 is 3 or 4 (250 K, 300 K); 4 and 40 have no temperature."""

F3: Final = AnyOf(
    parts=(Equals(field="sample", value="NiS"), OneOf(field="quality", values=("bad", "marginal")))
)
F3_SET: Final = frozenset({3, 8, 11, 17, 24, 29, 30, *range(35, 50)})
"""NiS is 35 to 49; bad is 3, 11, 17, 24, 30, 41, 47; marginal is 8, 29."""

F4: Final = Not(part=Equals(field="quality", value="good"))
F4_SET: Final = frozenset({3, 8, 11, 17, 24, 29, 30, 41, 47})
"""Not good, but 31 has no quality and never matches."""

CASES: Final = (
    (F1, F1_SET),
    (F2, F2_SET),
    (F3, F3_SET),
    (F4, F4_SET),
    (
        Between(field="temperature", low=100, high=100),
        frozenset({0, 5, 10, 15, 20, 25, 30, 35, 45}),
    ),
    (Equals(field="sample", value="CoS"), frozenset(range(20, 35))),
)


@pytest.fixture(scope="module")
def project_50(tmp_path_factory: pytest.TempPathFactory) -> tuple[ProjectSession, Table]:
    """Build the 50-spectrum project once for the module.

    Args:
        tmp_path_factory (pytest.TempPathFactory): Makes the folder.

    Returns:
        tuple[ProjectSession, Table]: The project and the spectrum number of every content id.
    """
    root = tmp_path_factory.mktemp("selection50")
    return build_project(root)


def _numbers(selection: Selection, table: Table) -> frozenset[int]:
    """Translate a selection into the spectrum numbers of the module table.

    Args:
        selection (Selection): The selection.
        table (Table): Spectrum number of every content id.

    Returns:
        frozenset[int]: The numbers.
    """
    return frozenset(table[content_id] for content_id in selection.content_ids)


def test_a_filter_returns_the_hand_written_expected_set(
    project_50: tuple[ProjectSession, Table],
) -> None:
    """Each filter gives exactly its hand-written set, in the same order on 2 calls.

    The project holds 50 spectra; the candidates come from the project itself, in whatever
    order the store lists them, and a shuffled copy gives the same selection: the order is
    ascending content id.
    """
    project, table = project_50
    assert len(table) == COUNT == len(project_candidates(project))
    candidates = project_candidates(project)
    shuffled = sorted(candidates, key=lambda candidate: candidate.content_id[::-1])
    assert tuple(shuffled) != candidates
    for filter_, expected in CASES:
        first = select(candidates, filter_)
        second = select(candidates, filter_)
        assert _numbers(first, table) == expected
        assert len(first.content_ids) == len(expected)
        assert first.content_ids == second.content_ids
        assert first.content_ids == tuple(sorted(first.content_ids))
        assert select(tuple(shuffled), filter_).content_ids == first.content_ids
        assert first.filter == filter_


def test_the_selection_and_its_filter_read_back_from_json() -> None:
    """The recorded filter and ids survive JSON, so a table that holds them can be stored."""
    ids = tuple(sorted("sha256:" + f"{n:02x}" * 32 for n in (3, 1, 2)))
    selection = Selection(filter=F3, content_ids=ids)
    again = TypeAdapter(Selection).validate_json(selection.model_dump_json())
    assert again == selection
    assert isinstance(again.filter, AnyOf)


def test_missing_and_mistyped_metadata_follow_the_stated_rules(
    project_50: tuple[ProjectSession, Table],
) -> None:
    """5 spectra lack a field and 2 carry a mistyped one; the rules hold for each.

    Rule 1: a spectrum without a field matches no predicate on it, not even a negated one, and
    is selected only by `IsMissing`. Rule 2: a mistyped value is a `MistypedMetadataError` that
    names both items (content id and label) and the field, however the filter is built.
    """
    project, table = project_50
    candidates = project_candidates(project)
    by_number = {number: content_id for content_id, number in table.items()}
    gaps = {"temperature": {4, 40}, "sample": {13}, "beamtime": {22}, "quality": {31}}
    assert sum(len(numbers) for numbers in gaps.values()) == 5  # the 5 absent
    for field, numbers in gaps.items():
        assert _numbers(select(candidates, IsMissing(field=field)), table) == numbers
    everyone = frozenset(range(COUNT))
    every_temperature = Between(field="temperature", low=0, high=1000)
    assert _numbers(select(candidates, every_temperature), table) == everyone - {4, 40}
    with pytest.raises(EmptySelectionError):  # 4 and 40 are no match of the negation either
        select(candidates, Not(part=every_temperature))
    assert _numbers(
        select(candidates, Not(part=Equals(field="sample", value="FeS"))), table
    ) == frozenset(range(20, 50))
    assert _numbers(select(candidates, Not(part=IsMissing(field="quality"))), table) == everyone - {
        31
    }
    either = AnyOf(parts=(Equals(field="sample", value="FeS"), IsMissing(field="sample")))
    assert _numbers(select(candidates, either), table) == frozenset(range(20)), (
        "13 is in by IsMissing"
    )
    for filter_ in (
        Equals(field="beamtime", value="bt1"),
        AllOf(parts=(Equals(field="sample", value="NiS"), Equals(field="beamtime", value="bt2"))),
        Not(part=OneOf(field="beamtime", values=("bt1",))),
    ):
        with pytest.raises(MistypedMetadataError) as caught:
            select(candidates, filter_)
        text = str(caught.value)
        for number in (12, 33):
            assert by_number[number] in text
            assert label_of(number) in text
        assert "beamtime" in text
        assert by_number[22] not in text, "the item without the field is not mistyped"


def _candidate(*, key: str, value: bool | float | str) -> Candidate:
    """Build a candidate with one item.

    Args:
        key (str): The field.
        value (bool | int | float | str): Its value.

    Returns:
        Candidate: One candidate with a fixed content id.
    """
    return Candidate(
        content_id="sha256:" + "ab" * 32,
        label=None,
        metadata=Metadata.of(items=(MetaItem(key=key, value=value, source="user"),)),
    )


@pytest.mark.parametrize(
    ("value", "filter_", "matches", "mistyped"),
    [
        (295, Equals(field="t", value=295), True, False),
        (295, Equals(field="t", value=295.0), True, False),
        (295.5, Equals(field="t", value=295), False, False),
        (True, Equals(field="t", value=1), False, True),
        (1, Equals(field="t", value=True), False, True),
        ("295", Equals(field="t", value=295), False, True),
        (295, Equals(field="t", value="295"), False, True),
        (250, Between(field="t", low=250, high=300), True, False),
        (300, Between(field="t", low=250, high=300), True, False),
        (249, Between(field="t", low=250, high=300), False, False),
        (301, Between(field="t", low=250, high=300), False, False),
        (249.999999999, Between(field="t", low=250, high=300), False, False),
        (250.0, Between(field="t", low=250, high=250), True, False),
        ("hot", Between(field="t", low=250, high=300), False, True),
        (True, Between(field="t", low=0, high=2), False, True),
        ("a", OneOf(field="t", values=("a", "b")), True, False),
        ("c", OneOf(field="t", values=("a", "b")), False, False),
        (1, OneOf(field="t", values=("a", "b")), False, True),
    ],
)
def test_a_predicate_compares_at_its_boundary_and_refuses_the_wrong_type(
    *,
    value: bool | float | str,
    filter_: Filter,
    matches: bool,
    mistyped: bool,
) -> None:
    """Decision table of one leaf: value type against operand type, and the inclusive bounds.

    Rows: equal numbers match whatever int or float they are; a boolean is no number; a string
    is no number; `Between` includes both ends and excludes the next value either side.
    """
    candidate = _candidate(key="t", value=value)
    if mistyped:
        with pytest.raises(MistypedMetadataError):
            select((candidate,), filter_)
    elif matches:
        assert select((candidate,), filter_).content_ids == (candidate.content_id,)
    else:
        with pytest.raises(EmptySelectionError):
            select((candidate,), filter_)


def test_a_malformed_predicate_is_refused_when_it_is_built() -> None:
    """An empty value list, a reversed range, a non-finite bound and a bad field are refused."""
    with pytest.raises(ValidationError):
        OneOf(field="t", values=())
    with pytest.raises(ValidationError):
        OneOf(field="t", values=("a", 1))
    with pytest.raises(ValidationError):
        Between(field="t", low=2, high=1)
    with pytest.raises(ValidationError):
        Between(field="t", low=float("nan"), high=1)
    with pytest.raises(ValidationError):
        Equals(field="Not A Key", value=1)
    with pytest.raises(ValidationError):
        AllOf(parts=())
    with pytest.raises(ValidationError):
        Selection(filter=F1, content_ids=("sha256:" + "02" * 32, "sha256:" + "01" * 32))
    with pytest.raises(ValidationError):
        Selection(filter=F1, content_ids=())


@given(
    low=st.integers(min_value=50, max_value=350),
    width=st.integers(min_value=0, max_value=150),
    samples=st.sets(st.sampled_from(("FeS", "CoS", "NiS")), min_size=1),
)
def test_a_filter_equals_a_naive_scan_of_the_table(low: int, width: int, samples: set[str]) -> None:
    """Property: a range and a value list together give what a plain loop over the table gives.

    The model is the loop over `metadata_of` written with `dict` lookups, a deliberately naive
    reading of the same table; a missing field excludes the spectrum.
    """
    high = low + width
    candidates = tuple(
        Candidate(content_id="sha256:" + f"{n:064x}", label=None, metadata=metadata_of(n))
        for n in range(COUNT)
    )
    expected = {
        n
        for n in range(COUNT)
        if n not in {4, 40}
        and low <= TEMPERATURES[n % 5] <= high
        and n != 13
        and (("FeS" if n < 20 else "CoS" if n < 35 else "NiS") in samples)
    }
    filter_ = AllOf(
        parts=(
            Between(field="temperature", low=low, high=high),
            OneOf(field="sample", values=tuple(sorted(samples))),
        )
    )
    if not expected:
        with pytest.raises(EmptySelectionError):
            select(candidates, filter_)
        return
    chosen = select(candidates, filter_)
    assert {int(cid.removeprefix("sha256:"), 16) for cid in chosen.content_ids} == expected


class CountingEngine:
    """The core engine, counting how many spectra it was asked to fit.

    Attributes:
        spectra (set[tuple[float, ...]]): The distinct ``y`` of every solved request.
        fits (int): How many solved requests were no drop-one refit.
    """

    def __init__(self) -> None:
        """Start with no request."""
        self._core = CoreEngine()
        self.spectra: set[tuple[float, ...]] = set()
        self.fits = 0

    @property
    def info(self) -> EngineInfo:
        """Name the wrapped engine.

        Returns:
            EngineInfo: Its info.
        """
        return self._core.info

    def evaluate(self, model: FitModel, data: FitData, values: Mapping[str, float]) -> Vector:
        """Evaluate with the core.

        Args:
            model (FitModel): The model.
            data (FitData): The abscissa.
            values (Mapping[str, float]): Every parameter.

        Returns:
            Vector: The model at ``data.x``.
        """
        return self._core.evaluate(model, data, values)

    def solve(self, request: FitRequest) -> EngineOutcome:
        """Record the spectrum and solve it.

        Args:
            request (FitRequest): Model and data.

        Returns:
            EngineOutcome: The core's outcome.
        """
        self.spectra.add(tuple(float(y) for y in request.data.y))
        if not is_drop_one_refit(request):
            self.fits += 1
        return self._core.solve(request)


def _values(table: ResultsTable) -> dict[str, dict[str, float]]:
    """Read the fitted values of every row by its label.

    Args:
        table (ResultsTable): A batch table.

    Returns:
        dict[str, dict[str, float]]: Parameter values per label.
    """
    out: dict[str, dict[str, float]] = {}
    for row in table.rows:
        assert row.result is not None
        out[row.label] = {p.name: p.value for p in row.result.outcome.parameters}
    return out


def test_a_batch_from_a_selection_fits_exactly_that_set(tmp_path: Path) -> None:
    """The batch fits the selected 15 and no other; the table records filter and ids.

    Oracle: `run_batch` over the same 15 seeded spectra built by hand. After a 16th spectrum
    that matches the filter is stored, `select` gives 16 but the replay of the table still fits
    the recorded 15, with an equal batch key and equal values; it never calls `select` or lists
    the project.
    """
    project, table_of = build_project(tmp_path)
    chosen = select(project_candidates(project), F1)
    engine = CountingEngine()
    table = run_selection(project, chosen, template(), engine=engine)
    oracle = run_batch(items(COUNT), template())
    expected_labels = {label_of(n) for n in F1_SET}
    assert {row.label for row in table.rows} == expected_labels
    assert [row.label for row in table.rows] == [label_of(table_of[c]) for c in chosen.content_ids]
    assert len(engine.spectra) == len(F1_SET) == 15  # the hand-written set
    assert engine.fits == 15, "one solve per selected spectrum, no extra fit"
    assert table.selection == chosen
    assert table.selection is not None
    assert table.selection.filter == F1
    assert table.selection.content_ids == chosen.content_ids
    assert table.counts().total == 15
    by_number = _values(oracle)
    for label, values in _values(table).items():
        assert values == by_number[f"s{label.removeprefix('run_')}"]
    assert ResultsTable.model_validate_json(table.model_dump_json()) == table

    add_spectrum_id = add_spectrum_matching(project)
    assert len(select(project_candidates(project), F1).content_ids) == 16
    assert add_spectrum_id not in chosen.content_ids

    fetched: list[str] = []
    real_fetch = ObjectStore.fetch

    def recording(self: ObjectStore, content_id: str, registry: Registry) -> Document:
        fetched.append(content_id)
        return real_fetch(self, content_id, registry)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ObjectStore, "fetch", recording)
        replay_engine = CountingEngine()
        replayed = replay_selection(project, table, engine=replay_engine)
    assert sorted(fetched) == list(chosen.content_ids), "only the 15 recorded signals were read"
    assert replayed.selection == table.selection
    assert replayed.batch_key == table.batch_key
    assert _values(replayed) == _values(table)
    assert len(replay_engine.spectra) == 15
    assert replay_engine.fits == 15


def add_spectrum_matching(project: ProjectSession) -> str:
    """Store a 51st spectrum (number 100) with the metadata of 0, so F1 selects it: FeS, good.

    Args:
        project (ProjectSession): The bound project.

    Returns:
        str: Its content id.
    """
    return add_spectrum(project, 100, like=0)


def test_a_replay_of_a_table_without_a_selection_is_refused(tmp_path: Path) -> None:
    """A table from a plain batch has no recorded ids to replay."""
    project, _ = build_project(tmp_path, indices=(0, 1))
    table = run_batch(items(2), template())
    with pytest.raises(BatchError):
        replay_selection(project, table)


def test_a_selection_whose_signal_left_the_store_is_a_typed_error(tmp_path: Path) -> None:
    """A recorded id that no stored signal has is an error, never a smaller batch."""
    project, _ = build_project(tmp_path, indices=(0, 1))
    ghost = Selection(filter=F1, content_ids=("sha256:" + "00" * 32,))
    with pytest.raises(SpectraFitError):
        run_selection(project, ghost, template())


def test_an_empty_selection_is_a_typed_error(project_50: tuple[ProjectSession, Table]) -> None:
    """A filter that matches nothing raises `EmptySelectionError` and 0 fits run.

    The call a user writes is `run_selection(project, select(...), ...)`: the error comes from
    `select`, before any engine is asked. No `Selection` can hold 0 ids, and a plain batch of
    no items is still refused.
    """
    project, _ = project_50
    engine = CountingEngine()
    nothing = Equals(field="sample", value="no such sample")
    with pytest.raises(EmptySelectionError) as caught:
        run_selection(
            project, select(project_candidates(project), nothing), template(), engine=engine
        )
    assert isinstance(caught.value, SpectraFitError)
    assert engine.spectra == set()
    with pytest.raises(EmptySelectionError):
        select((), IsMissing(field="sample"))
    with pytest.raises(BatchError):
        run_batch((), template(), engine=engine)
    assert engine.spectra == set()


def test_a_replay_keeps_its_recorded_labels_and_ignores_the_label_index(tmp_path: Path) -> None:
    """The rows and the key of a replay do not change when the label index does.

    The index is overwritten with a line that is no label entry after the first run; a replay
    that read it would raise, and one that took its labels from it would rename the rows.
    """
    project, _ = build_project(tmp_path, indices=(0, 1, 2))
    chosen = select(project_candidates(project), Not(part=IsMissing(field="sample")))
    table = run_selection(project, chosen, template())
    assert [row.label for row in table.rows] != list(chosen.content_ids)
    (project.project.root / ".spectrafit" / "labels.jsonl").write_text("not a label entry\n")
    replayed = replay_selection(project, table)
    assert [row.label for row in replayed.rows] == [row.label for row in table.rows]
    assert replayed.batch_key == table.batch_key


def test_a_missing_beamtime_matches_no_predicate_on_a_clean_subset(
    project_50: tuple[ProjectSession, Table],
) -> None:
    """Without the 2 mistyped spectra, beamtime predicates leave 22 out, negated ones too."""
    project, table = project_50
    clean = tuple(
        candidate
        for candidate in project_candidates(project)
        if table[candidate.content_id] not in {12, 33}
    )
    first = frozenset(range(25)) - {12, 22}
    second = frozenset(range(25, 50)) - {33}
    assert _numbers(select(clean, Equals(field="beamtime", value="bt1")), table) == first
    assert _numbers(select(clean, OneOf(field="beamtime", values=("bt1",))), table) == first
    assert (
        _numbers(select(clean, Not(part=OneOf(field="beamtime", values=("bt1",)))), table) == second
    )
    assert _numbers(select(clean, IsMissing(field="beamtime")), table) == {22}


def test_a_repeated_predicate_lists_each_mistyped_item_once(
    project_50: tuple[ProjectSession, Table],
) -> None:
    """Five copies of one predicate name 12 and 33 once each, not the first of them five times."""
    project, table = project_50
    by_number = {number: content_id for content_id, number in table.items()}
    repeated = AllOf(parts=(Equals(field="beamtime", value="bt1"),) * 5)
    with pytest.raises(MistypedMetadataError) as caught:
        select(project_candidates(project), repeated)
    text = str(caught.value)
    assert text.count(by_number[12]) == 1
    assert text.count(by_number[33]) == 1
    assert "2 metadata value(s)" in text


@pytest.mark.parametrize(
    "build",
    [
        lambda: Equals(field="t", value=float("nan")),
        lambda: Equals(field="t", value=float("inf")),
        lambda: Equals(field="t", value=2**53),
        lambda: OneOf(field="t", values=(100, float("inf"))),
        lambda: Between(field="t", low=0, high=2**53),
        lambda: Between(field="t", low=-(2**53), high=0),
    ],
)
def test_an_operand_the_stored_filter_cannot_hold_is_refused(
    build: Callable[[], Filter],
) -> None:
    """A NaN, an infinity or a number beyond 2^53 - 1 cannot be written into the recorded filter."""
    with pytest.raises(ValidationError):
        build()
    Equals(field="t", value=2**53 - 1)
    Between(field="t", low=-(2**53 - 1), high=2**53 - 1)
