"""Load statistics: computed once per session, tied to the file's content hash."""

from functools import partial

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict, Field
from tests.read_fixtures import columns_options, refusal, render

from spectrafit.project import Condition, Metadata, MetaItem, Note, RawSignal, SourceFile
from spectrafit.project.tiers import SubtractionRecord
from spectrafit.reading import stats
from spectrafit.reading._files import ReadError, file_hash
from spectrafit.reading.columns import ColumnsOptions, TableFormat, read_columns
from spectrafit.reading.stats import LoadStatistics, ReadSession, compute_statistics

FINITE = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False)
OPTIONS = TableFormat()
"""Reader options for the tests whose parser ignores options; any model would do."""
EXPECTED_KEYS = (
    "load_axis_max",
    "load_axis_min",
    "load_file_sha256",
    "load_n_bytes",
    "load_n_points",
    "load_n_signals",
    "load_value_max",
    "load_value_min",
)


def gaussian_signal(
    raw: bytes,
    *,
    centre: float = 710.0,
    n_points: int = 40,
    metadata: Metadata = Metadata(),  # noqa: B008  # a frozen model is a safe default
) -> RawSignal:
    """Build a Gaussian signal whose source is the given bytes.

    Args:
        raw (bytes): The bytes of the file the signal claims to come from.
        centre (float): Peak centre in eV.
        n_points (int): Number of points.
        metadata (Metadata): Metadata the reader found.

    Returns:
        RawSignal: The signal.
    """
    axis = np.linspace(centre - 10.0, centre + 10.0, n_points)
    values = 3.0 * np.exp(-0.5 * ((axis - centre) / 1.5) ** 2) + 0.25
    return RawSignal(
        axis=axis,
        values=values,
        axis_unit="eV",
        value_unit="a.u.",
        source=SourceFile(path="raw/scan.dat", sha256=file_hash(raw)),
        metadata=metadata,
    )


def parse_one(raw: bytes, path: str, options: TableFormat) -> tuple[RawSignal, ...]:
    """Parse as one Gaussian signal.

    Args:
        raw (bytes): The file's bytes.
        path (str): The project-relative path; unused.
        options (TableFormat): The options of the key; unused.

    Returns:
        tuple[RawSignal, ...]: One signal.
    """
    del path, options
    return (gaussian_signal(raw),)


class Shifted(BaseModel):
    """Options of `parse_two`.

    Attributes:
        shift (float): Centre of the second signal minus that of the first, in eV.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    shift: float


def parse_two(raw: bytes, path: str, options: Shifted) -> tuple[RawSignal, ...]:
    """Parse as two Gaussian signals, the second shifted.

    Args:
        raw (bytes): The file's bytes.
        path (str): The project-relative path; unused.
        options (Shifted): The shift of the second signal.

    Returns:
        tuple[RawSignal, ...]: Two signals.
    """
    del path
    second = gaussian_signal(raw, centre=710.0 + options.shift, n_points=25)
    return (gaussian_signal(raw), second)


SHIFTED = Shifted(shift=40.0)
"""Options of `parse_two` for the tests of two signals."""


class Spy:
    """Count the calls of `compute_statistics`, passing each on to the real function."""

    def __init__(self) -> None:
        """Start with no calls."""
        self.calls = 0

    def __call__(self, raw: bytes, signals: tuple[RawSignal, ...]) -> LoadStatistics:
        """Count one call and compute.

        Args:
            raw (bytes): The file's bytes.
            signals (tuple[RawSignal, ...]): The signals read from them.

        Returns:
            LoadStatistics: The real statistics.
        """
        self.calls += 1
        return compute_statistics(raw, signals)


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> Spy:
    """Replace `compute_statistics` in the stats module by a counting wrapper.

    Args:
        monkeypatch (pytest.MonkeyPatch): The pytest fixture.

    Returns:
        Spy: The counter.
    """
    counter = Spy()
    monkeypatch.setattr(stats, "compute_statistics", counter)
    return counter


def test_same_file_twice_computes_once(spy: Spy) -> None:
    """The second load of the same bytes reads the cache."""
    session = ReadSession()
    first = session.load(b"scan one", path="raw/scan.dat", options=OPTIONS, parse=parse_one)
    second = session.load(b"scan one", path="raw/scan.dat", options=OPTIONS, parse=parse_one)
    assert spy.calls == 1
    assert session.computations == 1
    assert first == second


def test_different_bytes_compute_again(spy: Spy) -> None:
    """Another file is another computation, and each is then cached."""
    session = ReadSession()
    for raw in (b"scan one", b"scan two", b"scan one", b"scan two"):
        session.load(raw, path="raw/scan.dat", options=OPTIONS, parse=parse_one)
    assert spy.calls == 2


def test_sessions_do_not_share_the_cache(spy: Spy) -> None:
    """Each session computes once; nothing is cached at module level."""
    for _ in range(2):
        session = ReadSession()
        session.load(b"scan one", path="raw/scan.dat", options=OPTIONS, parse=parse_one)
        session.load(b"scan one", path="raw/scan.dat", options=OPTIONS, parse=parse_one)
    assert spy.calls == 2


def columns_parse(raw: bytes, path: str, options: ColumnsOptions) -> tuple[RawSignal, ...]:
    """Read a table with the columns reader, as `ReadSession.load` calls a parse.

    Args:
        raw (bytes): The file's bytes.
        path (str): The project-relative path.
        options (ColumnsOptions): The options the session keys the statistics by.

    Returns:
        tuple[RawSignal, ...]: The signals of the table.
    """
    return read_columns(raw, path=path, options=options).signals


def test_the_same_bytes_with_other_options_compute_again() -> None:
    """Options that change what a file yields are part of the cache key.

    One table read once with one value column and once with two gives two statistics; reading
    it again with either option set computes nothing.
    """
    raw = render([[1.0, 5.0, -7.0], [2.0, 6.0, 8.0], [3.0, 4.0, 9.0]])
    one = columns_options(value_indices=(1,))
    two = columns_options(value_indices=(1, 2))
    session = ReadSession()
    first = session.load(raw, path="raw/scan.dat", options=one, parse=columns_parse)
    second = session.load(raw, path="raw/scan.dat", options=two, parse=columns_parse)
    assert session.computations == 2
    assert first[0].metadata.get("load_n_signals") == MetaItem(
        key="load_n_signals", value=1, source="reader_derived"
    )
    assert second[0].metadata.get("load_n_signals") == MetaItem(
        key="load_n_signals", value=2, source="reader_derived"
    )
    assert second[0].metadata.get("load_value_min") == MetaItem(
        key="load_value_min", value=-7.0, source="reader_derived"
    )
    for options in (one, two, one):
        session.load(raw, path="raw/scan.dat", options=options, parse=columns_parse)
    assert session.computations == 2
    stored_one = session.statistics(file_hash(raw), one, columns_parse)
    stored_two = session.statistics(file_hash(raw), two, columns_parse)
    assert stored_one is not None
    assert stored_two is not None
    assert (stored_one.n_signals, stored_two.n_signals) == (1, 2)
    assert stored_one.file_sha256 == stored_two.file_sha256 == file_hash(raw)


def test_two_cap_overrides_are_two_computations() -> None:
    """The caps are reader options, so they enter the cache key through the options JSON."""
    raw = render([[1.0, 5.0], [2.0, 6.0]])
    session = ReadSession()
    for max_rows in (10, 20, 10):
        options = ColumnsOptions.model_validate(
            {"axis_unit": "eV", "value_unit": "a.u.", "table": {"max_rows": max_rows}}
        )
        session.load(raw, path="raw/scan.dat", options=options, parse=columns_parse)
    assert session.computations == 2


def test_two_byte_cap_overrides_are_two_keys() -> None:
    """Two ``max_bytes`` values on the same bytes do not share a cache entry."""
    raw = render([[1.0, 5.0], [2.0, 6.0]])
    small, large = (
        ColumnsOptions.model_validate(
            {"axis_unit": "eV", "value_unit": "a.u.", "table": {"max_bytes": max_bytes}}
        )
        for max_bytes in (len(raw), 2 * len(raw))
    )
    session = ReadSession()
    session.load(raw, path="raw/scan.dat", options=small, parse=columns_parse)
    assert session.statistics(file_hash(raw), large, columns_parse) is None
    for options in (large, small, large):
        session.load(raw, path="raw/scan.dat", options=options, parse=columns_parse)
    assert session.computations == 2


def bound_to(options: ColumnsOptions) -> stats.Parse[ColumnsOptions]:
    """Make a parse that reads with its own options and ignores the ones it is given.

    Args:
        options (ColumnsOptions): The options the parse really reads with.

    Returns:
        stats.Parse[ColumnsOptions]: A parse that is not the reader of the options it gets.
    """

    def parse(raw: bytes, path: str, given: ColumnsOptions) -> tuple[RawSignal, ...]:
        del given
        return read_columns(raw, path=path, options=options).signals

    return parse


def test_a_parse_bound_to_other_options_does_not_poison_the_cache() -> None:
    """Statistics of a parse that reads with other options are never reused by the true reader.

    The key holds the parse actually called, so a load whose parse ignores the options of the
    key stores its statistics under that parse only.
    """
    raw = render([[1.0, 5.0, -7.0], [2.0, 6.0, 8.0], [3.0, 4.0, 9.0]])
    one = columns_options(value_indices=(1,))
    two = columns_options(value_indices=(1, 2))
    session = ReadSession()
    wrong = session.load(raw, path="raw/scan.dat", options=one, parse=bound_to(two))
    assert len(wrong) == 2
    assert session.statistics(file_hash(raw), one, columns_parse) is None
    (right,) = session.load(raw, path="raw/scan.dat", options=one, parse=columns_parse)
    assert right.metadata.get("load_n_signals") == MetaItem(
        key="load_n_signals", value=1, source="reader_derived"
    )
    assert session.computations == 2


def test_the_parse_reads_with_the_options_of_the_key() -> None:
    """The session hands its options to the parse, so the key is what was read with."""
    seen: list[TableFormat] = []

    def parse(raw: bytes, path: str, options: TableFormat) -> tuple[RawSignal, ...]:
        seen.append(options)
        return parse_one(raw, path, options)

    capped = TableFormat(max_rows=7)
    ReadSession().load(b"x", path="raw/scan.dat", options=capped, parse=parse)
    assert seen == [capped]
    assert seen[0] is capped


class Hidden(BaseModel):
    """Reader options with a field that serialisation leaves out.

    Attributes:
        count (int): How many signals the parse returns; excluded from dumps.
        table (TableFormat): A nested model, so its own excluded fields are reached too.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    count: int = Field(default=1, exclude=True)
    table: TableFormat = TableFormat()


def parse_hidden(raw: bytes, path: str, options: Hidden) -> tuple[RawSignal, ...]:
    """Parse as ``options.count`` Gaussian signals.

    Args:
        raw (bytes): The file's bytes.
        path (str): The project-relative path; unused.
        options (Hidden): How many signals to return.

    Returns:
        tuple[RawSignal, ...]: The signals.
    """
    del path
    return tuple(gaussian_signal(raw, centre=700.0 + i) for i in range(options.count))


def test_a_field_excluded_from_dumps_stays_in_the_key() -> None:
    """``Field(exclude=True)`` hides a field from the JSON form, not from the cache key."""
    one, three = Hidden(count=1), Hidden(count=3)
    assert one.model_dump_json() == three.model_dump_json()
    session = ReadSession()
    first = session.load(b"x", path="raw/scan.dat", options=one, parse=parse_hidden)
    second = session.load(b"x", path="raw/scan.dat", options=three, parse=parse_hidden)
    assert (len(first), len(second)) == (1, 3)
    assert second[0].metadata.get("load_n_signals") == MetaItem(
        key="load_n_signals", value=3, source="reader_derived"
    )
    assert session.computations == 2
    stored = session.statistics(file_hash(b"x"), one, parse_hidden)
    assert stored is not None
    assert stored.n_signals == 1


def test_two_signal_caps_are_two_keys() -> None:
    """``max_signals`` is an option, so two values on the same bytes are two keys."""
    raw = render([[1.0, 5.0], [2.0, 6.0]])
    session = ReadSession()
    for max_signals in (2, 3, 2):
        options = ColumnsOptions.model_validate(
            {"axis_unit": "eV", "value_unit": "a.u.", "table": {"max_signals": max_signals}}
        )
        session.load(raw, path="raw/scan.dat", options=options, parse=columns_parse)
    assert session.computations == 2


def test_a_parse_made_anew_for_each_call_never_hits() -> None:
    """The parse is keyed by identity, so a fresh partial per load is a miss every time."""
    session = ReadSession()
    for _ in range(2):
        session.load(
            b"x",
            path="raw/scan.dat",
            options=OPTIONS,
            parse=partial(parse_one),
        )
    assert session.computations == 2
    for _ in range(2):
        session.load(b"x", path="raw/scan.dat", options=OPTIONS, parse=parse_one)
    assert session.computations == 3


class MutableReader(list[bytes]):
    """A callable reader that is a list, so it is unhashable; it records the bytes it read."""

    def __call__(self, raw: bytes, path: str, options: TableFormat) -> tuple[RawSignal, ...]:
        """Record the bytes and parse as one Gaussian signal.

        Args:
            raw (bytes): The file's bytes.
            path (str): The project-relative path.
            options (TableFormat): The options of the key.

        Returns:
            tuple[RawSignal, ...]: One signal.
        """
        self.append(raw)
        return parse_one(raw, path, options)


def test_an_unhashable_parse_is_refused_before_it_runs() -> None:
    """The key is built first; an unhashable parse is a `ReadError` and nothing is read."""
    reader = MutableReader()
    session = ReadSession()
    assert refusal(
        lambda: session.load(b"x", path="raw/scan.dat", options=OPTIONS, parse=reader)
    ) == (
        "the parse MutableReader is not hashable, so it cannot key a read",
        "pass a module-level function or a long-lived object",
    )
    assert reader == []
    assert session.computations == 0


class Opaque:
    """A value pydantic cannot write as JSON."""


class OpaqueOptions(BaseModel):
    """Reader options with a field that has no JSON form.

    Attributes:
        handle (Opaque): The opaque value.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    handle: Opaque


def parse_opaque(raw: bytes, path: str, options: OpaqueOptions) -> tuple[RawSignal, ...]:
    """Parse as one Gaussian signal, ignoring the options.

    Args:
        raw (bytes): The file's bytes.
        path (str): The project-relative path; unused.
        options (OpaqueOptions): Unused.

    Returns:
        tuple[RawSignal, ...]: One signal.
    """
    del path, options
    return (gaussian_signal(raw),)


def test_options_without_a_json_form_are_a_read_error() -> None:
    """Options that cannot be canonicalised are a typed refusal, not a serialisation error."""
    options = OpaqueOptions(handle=Opaque())
    assert refusal(
        lambda: ReadSession().load(b"x", path="raw/scan.dat", options=options, parse=parse_opaque)
    ) == (
        "the reader options OpaqueOptions have a value without JSON form",
        "use options whose fields serialise to JSON",
    )


class Keyed(BaseModel):
    """Reader options with a mapping and a set.

    Attributes:
        mapping (dict[int | str, int]): Keys of either type.
        tags (frozenset[int]): An unordered set of tags.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    mapping: dict[int | str, int] = Field(default_factory=dict)
    tags: frozenset[int] = frozenset()


def parse_keyed(raw: bytes, path: str, options: Keyed) -> tuple[RawSignal, ...]:
    """Parse as one Gaussian signal, ignoring the options.

    Args:
        raw (bytes): The file's bytes.
        path (str): The project-relative path; unused.
        options (Keyed): Unused.

    Returns:
        tuple[RawSignal, ...]: One signal.
    """
    del path, options
    return (gaussian_signal(raw),)


def test_mapping_keys_of_different_types_are_different_keys() -> None:
    """``{1: 5}`` and ``{"1": 5}`` are different options, so they do not share statistics."""
    as_int, as_str = Keyed(mapping={1: 5}), Keyed(mapping={"1": 5})
    assert as_int.mapping != as_str.mapping
    session = ReadSession()
    session.load(b"x", path="raw/scan.dat", options=as_int, parse=parse_keyed)
    assert session.statistics(file_hash(b"x"), as_str, parse_keyed) is None
    session.load(b"x", path="raw/scan.dat", options=as_str, parse=parse_keyed)
    assert session.computations == 2


def test_equal_sets_in_any_iteration_order_are_one_key() -> None:
    """Sets enter the key sorted, so equal sets built in another order share statistics.

    ``1`` and ``2**61`` have the same hash, so the insertion order decides how the set iterates.
    """
    first = Keyed(tags=frozenset([1, 2**61]))
    second = Keyed(tags=frozenset([2**61, 1]))
    assert list(first.tags) != list(second.tags)
    session = ReadSession()
    session.load(b"x", path="raw/scan.dat", options=first, parse=parse_keyed)
    session.load(b"x", path="raw/scan.dat", options=second, parse=parse_keyed)
    assert session.computations == 1
    session.load(b"x", path="raw/scan.dat", options=Keyed(tags=frozenset([1])), parse=parse_keyed)
    assert session.computations == 2


def test_load_documents_the_errors_of_the_readers() -> None:
    """The load docstring names the size and grid errors beside `ReadError`."""
    doc = ReadSession.load.__doc__ or ""
    for name in ("ReadError", "TableTooLargeError", "NonRectangularGridError"):
        assert f"`{name}`" in doc


def test_equal_options_of_another_reader_type_are_another_key() -> None:
    """Two option models that serialise alike but belong to different readers do not mix."""

    class Other(TableFormat):
        """A distinct options type with the same fields."""

    session = ReadSession()
    session.load(b"x", path="raw/scan.dat", options=OPTIONS, parse=parse_one)
    assert session.statistics(file_hash(b"x"), Other(), parse_one) is None
    session.load(b"x", path="raw/scan.dat", options=Other(), parse=parse_one)
    assert session.computations == 2


def test_statistics_carry_the_content_hash_of_the_file() -> None:
    """The stored statistics, their metadata and the signal's source name the same hash."""
    raw = b"Fe K edge, synthetic"
    session = ReadSession()
    (signal,) = session.load(raw, path="raw/scan.dat", options=OPTIONS, parse=parse_one)
    stored = session.statistics(file_hash(raw), OPTIONS, parse_one)
    assert stored is not None
    assert stored.file_sha256 == file_hash(raw) == signal.source.sha256
    item = signal.metadata.get("load_file_sha256")
    assert item is not None
    assert item.value == file_hash(raw)
    assert stored.n_bytes == len(raw)


def test_metadata_items_on_every_signal() -> None:
    """Every returned signal has all load items, derived by the reader and sorted."""
    session = ReadSession()
    signals = session.load(
        b"two scans",
        path="raw/scan.dat",
        options=SHIFTED,
        parse=parse_two,
    )
    assert len(signals) == 2
    for signal in signals:
        keys = tuple(item.key for item in signal.metadata.items)
        assert keys == EXPECTED_KEYS
        assert {item.source for item in signal.metadata.items} == {"reader_derived"}
    stored = session.statistics(file_hash(b"two scans"), SHIFTED, parse_two)
    assert stored is not None
    assert stored.n_signals == 2
    assert stored.n_points == 40 + 25
    assert stored.axis_max == pytest.approx(760.0)


def test_the_unknown_hash_has_no_statistics() -> None:
    """A file that was not loaded has no statistics in the session."""
    assert ReadSession().statistics(file_hash(b"never loaded"), OPTIONS, parse_one) is None


def test_existing_metadata_is_kept_and_sorted() -> None:
    """Items the reader found stay, merged in key order with the load items."""
    header = Metadata.of(items=(MetaItem(key="sample", value="Fe-S", source="file_header"),))

    def parse(raw: bytes, path: str, options: TableFormat) -> tuple[RawSignal, ...]:
        del path, options
        return (gaussian_signal(raw, metadata=header),)

    (signal,) = ReadSession().load(b"x", path="raw/scan.dat", options=OPTIONS, parse=parse)
    keys = [item.key for item in signal.metadata.items]
    assert keys == sorted(keys)
    assert "sample" in keys
    assert "load_n_points" in keys


def test_a_reader_cannot_use_the_load_keys() -> None:
    """A reader that sets a ``load_`` key is refused, not overwritten."""
    header = Metadata.of(items=(MetaItem(key="load_n_points", value=3, source="file_header"),))

    def parse(raw: bytes, path: str, options: TableFormat) -> tuple[RawSignal, ...]:
        del path, options
        return (gaussian_signal(raw, metadata=header),)

    with pytest.raises(ReadError, match="load_n_points"):
        ReadSession().load(b"x", path="raw/scan.dat", options=OPTIONS, parse=parse)


def test_a_signal_with_another_source_hash_is_refused() -> None:
    """Statistics must describe the bytes they name, so a wrong source hash is an error."""

    def parse(raw: bytes, path: str, options: TableFormat) -> tuple[RawSignal, ...]:
        del path, options
        return (gaussian_signal(raw + b"changed"),)

    with pytest.raises(ReadError, match="source hash"):
        ReadSession().load(b"x", path="raw/scan.dat", options=OPTIONS, parse=parse)


def test_no_signals_is_a_read_error() -> None:
    """A file that yields nothing has no statistics to store."""

    def parse(raw: bytes, path: str, options: TableFormat) -> tuple[RawSignal, ...]:
        del raw, path, options
        return ()

    with pytest.raises(ReadError, match="no signals"):
        ReadSession().load(b"x", path="raw/scan.dat", options=OPTIONS, parse=parse)


def test_a_statistic_beyond_metadata_range_is_a_read_error() -> None:
    """A value metadata cannot store is reported as a read error, not a validation error."""
    huge = LoadStatistics(
        file_sha256=file_hash(b"x"),
        n_bytes=1,
        n_signals=1,
        n_points=2,
        axis_min=0.0,
        axis_max=1.0,
        value_min=0.0,
        value_max=1e300,
    )
    with pytest.raises(ReadError, match="range"):
        huge.as_metadata()


def signal_from(axis: npt.NDArray[np.float64], values: npt.NDArray[np.float64]) -> RawSignal:
    """Build a signal from arrays, with a fixed source.

    Args:
        axis (npt.NDArray[np.float64]): The axis.
        values (npt.NDArray[np.float64]): The values.

    Returns:
        RawSignal: The signal.
    """
    return RawSignal(
        axis=axis,
        values=values,
        axis_unit="eV",
        value_unit="a.u.",
        source=SourceFile(path="raw/scan.dat", sha256=file_hash(b"x")),
    )


@given(
    data=st.lists(
        st.lists(st.tuples(FINITE, FINITE), min_size=2, max_size=30),
        min_size=1,
        max_size=4,
    ),
    raw=st.binary(max_size=64),
)
def test_statistics_match_numpy(data: list[list[tuple[float, float]]], raw: bytes) -> None:
    """Sizes and ranges equal NumPy's over every signal, for any finite signals."""
    signals = tuple(
        signal_from(
            np.array([point[0] for point in points]), np.array([point[1] for point in points])
        )
        for points in data
    )
    result = compute_statistics(raw, signals)
    all_axis = np.concatenate([signal.axis for signal in signals])
    all_values = np.concatenate([signal.values for signal in signals])
    assert result.file_sha256 == file_hash(raw)
    assert result.n_bytes == len(raw)
    assert result.n_signals == len(signals)
    assert result.n_points == all_values.size
    assert result.axis_min == float(all_axis.min())
    assert result.axis_max == float(all_axis.max())
    assert result.value_min == float(all_values.min())
    assert result.value_max == float(all_values.max())
    items = {item.key: item.value for item in result.as_metadata()}
    assert items["load_file_sha256"] == file_hash(raw)
    assert items["load_n_points"] == all_values.size


def test_every_cache_miss_is_counted() -> None:
    """Two different files are two computations; a repeat is none."""
    session = ReadSession()
    for raw in (b"scan one", b"scan two", b"scan one"):
        session.load(raw, path="raw/scan.dat", options=OPTIONS, parse=parse_one)
    assert session.computations == 2


def test_the_sigma_conditions_and_notes_of_a_signal_survive_loading() -> None:
    """Adding the load items changes nothing but the metadata items."""
    raw = b"with everything"
    note = Note(text="beam drifted", source="user")
    conditions = (Condition(name="temperature", value=295.0, sigma=0.5, unit="K"),)

    def parse(raw: bytes, path: str, options: TableFormat) -> tuple[RawSignal, ...]:
        del path, options
        plain = gaussian_signal(raw, metadata=Metadata.of(notes=(note,)))
        return (
            plain.model_copy(update={"conditions": conditions, "sigma": 0.1 + 0.0 * plain.axis}),
        )

    (signal,) = ReadSession().load(raw, path="raw/scan.dat", options=OPTIONS, parse=parse)
    assert signal.metadata.notes == (note,)
    assert signal.conditions == conditions
    assert signal.sigma is not None
    assert np.array_equal(signal.sigma, np.full(40, 0.1))
    assert tuple(item.key for item in signal.metadata.items) == EXPECTED_KEYS


def test_the_refusals_say_what_went_wrong_and_what_to_do() -> None:
    """The problem and the next step of each read error are fixed text."""

    def foreign_source(raw: bytes, path: str, options: TableFormat) -> tuple[RawSignal, ...]:
        del path, options
        return (gaussian_signal(raw + b"changed"),)

    def nothing(raw: bytes, path: str, options: TableFormat) -> tuple[RawSignal, ...]:
        del raw, path, options
        return ()

    def reserved(raw: bytes, path: str, options: TableFormat) -> tuple[RawSignal, ...]:
        del path, options
        header = Metadata.of(items=(MetaItem(key="load_n_bytes", value=3, source="file_header"),))
        return (gaussian_signal(raw, metadata=header),)

    def load(parse: stats.Parse[TableFormat]) -> object:
        return ReadSession().load(b"x", path="raw/scan.dat", options=OPTIONS, parse=parse)

    assert refusal(lambda: load(foreign_source)) == (
        "a signal's source hash differs from the hash of the bytes that were read",
        "build the signal's source from file_hash of the bytes",
    )
    assert refusal(lambda: load(nothing)) == (
        "the reader returned no signals",
        "check the file and the reader options",
    )
    assert refusal(lambda: load(reserved)) == (
        "the reader set keys reserved for load statistics: ['load_n_bytes']",
        "rename keys that start with 'load_'",
    )


def test_a_statistic_beyond_metadata_range_says_what_to_check() -> None:
    """The message of the range error is fixed text with a next step."""
    huge = LoadStatistics(
        file_sha256=file_hash(b"x"),
        n_bytes=1,
        n_signals=1,
        n_points=2,
        axis_min=0.0,
        axis_max=1.0,
        value_min=0.0,
        value_max=1e300,
    )
    assert refusal(huge.as_metadata) == (
        "a load statistic is outside the range metadata can store",
        "check the file for implausibly large values",
    )


def test_a_static_subtraction_survives_loading() -> None:
    """Attaching the statistics keeps what was already subtracted from the values."""
    raw = b"data"
    plain = gaussian_signal(raw)
    subtracted = SubtractionRecord(method="shirley", program="Quillfit", version="2.3")
    stored = plain.model_copy(update={"static_subtraction": subtracted})

    def parse(data: bytes, path: str, options: TableFormat) -> tuple[RawSignal, ...]:
        del data, path, options
        return (stored,)

    (loaded,) = ReadSession().load(raw, path="raw/scan.dat", options=OPTIONS, parse=parse)
    assert loaded.static_subtraction == subtracted


class Tagged(BaseModel):
    """Options whose values sit in containers and extra fields.

    Attributes:
        columns (tuple[str, ...]): An ordered choice.
        skip (frozenset[str]): A set of choices.
        names (dict[str, str]): A mapping.
    """

    model_config = ConfigDict(frozen=True, extra="allow")

    columns: tuple[str, ...] = ()
    skip: frozenset[str] = frozenset()
    names: dict[str, str] = Field(default_factory=dict)


def parse_tagged(raw: bytes, path: str, options: Tagged) -> tuple[RawSignal, ...]:
    """Parse as one Gaussian signal whatever the options say.

    Returns:
        tuple[RawSignal, ...]: One signal.
    """
    del path, options
    return (gaussian_signal(raw),)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (Tagged(columns=("a",)), Tagged(columns=("b",))),
        (Tagged(skip=frozenset({"a"})), Tagged(skip=frozenset({"b"}))),
        (Tagged(names={"x": "a"}), Tagged(names={"x": "b"})),
        (Tagged.model_validate({"decimal": ","}), Tagged.model_validate({"decimal": "."})),
    ],
    ids=["tuple", "set", "mapping", "extra-field"],
)
def test_options_that_differ_inside_a_container_are_computed_again(
    first: Tagged, second: Tagged
) -> None:
    """Each value inside the options is part of the key, so no statistics are reused wrongly."""
    session = ReadSession()
    for options in (first, second):
        session.load(b"data", path="raw/scan.dat", options=options, parse=parse_tagged)
    assert session.computations == 2


class NamedUnhashable(BaseModel):
    """A parse that cannot key a read and states its own name.

    Attributes:
        __qualname__ (str): The name it goes by.
    """

    __hash__ = None  # type: ignore[assignment]  # the case under test

    def __call__(self, _raw: bytes, _path: str, _options: TableFormat) -> tuple[RawSignal, ...]:
        """Never reached: the key is built first.

        Raises:
            AssertionError: Always.
        """
        raise AssertionError


def test_the_refusal_of_an_unhashable_parse_names_it() -> None:
    """The message says which parse was refused."""
    parse = NamedUnhashable()
    object.__setattr__(parse, "__qualname__", "my_instrument_reader")
    with pytest.raises(ReadError, match="my_instrument_reader"):
        ReadSession().load(b"data", path="raw/scan.dat", options=OPTIONS, parse=parse)
