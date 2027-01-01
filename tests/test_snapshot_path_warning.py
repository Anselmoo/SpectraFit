"""A snapshot whose user-written text holds an absolute path is taken and warns.

The snapshot is taken unchanged, and the output carries one typed warning that
counts and names the places (file, line, field) and never repeats a text. These tests cover the
library, Python and notebook doors; `tests/test_snapshot_path_warning_doors.py` the command line
and MCP.
"""

import importlib.metadata
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from tests.longhand_project import make_project

import spectrafit as sf
from spectrafit.notebook._render import field_view, file_contents_view
from spectrafit.notebook.views import mime_bundle
from spectrafit.project import snapshots
from spectrafit.project.annotations import Annotation
from spectrafit.project.hashing import content_hash
from spectrafit.project.metadata import Metadata, MetaItem, Note
from spectrafit.project.operations import run_view_step
from spectrafit.project.snapshots import TakeSnapshot, holds_absolute_path, places_in
from spectrafit.project.tiers import RawSignal, SourceFile
from spectrafit.steps.files import FileContent, FileContents, PathInTextWarning

if TYPE_CHECKING:
    from pydantic import JsonValue


ROOT: Final = "/planted/beam/project"
HOME: Final = "/planted/users/someone"

CASES: Final = (
    ("/srv/data/run.dat", True),
    ("/srv/data", True),
    ("read /srv/data/run.dat today", True),
    ("source=/srv/data/run.dat", True),
    ("(/srv/data)", True),
    ('"/srv/data"', True),
    ("<//server/share>", True),
    ("file:///srv/data", True),
    ("git+file:///srv/data", True),
    ("FILE:/srv/data", True),
    ("C:\\Data\\probe", True),
    ("in d:/Data/probe.dat", True),
    ("\\\\server\\share\\probe", True),
    (f"saved below{ROOT}/data", True),
    (f"see:{HOME}", True),
    (f"{ROOT}.", True),
    ("/min", False),
    ("rate in counts /min and /s", False),
    ("/scratch/", False),
    ("C:\\probe", False),
    ("\\\\server", False),
    ("file:probe.dat", False),
    ("file:" + "a" * 255 + "/b", True),
    ("data/run/one.dat", False),
    ("counts/s/eV", False),
    ("1/2/3 of the beamtime", False),
    ("E - E0 / w / 2", False),
    ("https://example.org/a/b", False),
    ("// a comment", False),
    (f"below{ROOT}-neu", False),
    (f"see:{HOME}2", False),
    ("", False),
)
"""The decision table of the definition: one text per row, and whether it warns.

A text warns when it holds the project root or the home folder as a whole name, or when a word of
it starts with ``/``, ``file:``, a drive letter or two backslashes and two segments follow. A
word starts at the start of the text, after white space, a quote, an opening bracket, ``=``,
``,``, ``;`` or ``|``.
"""


@pytest.mark.parametrize(("text", "warns"), CASES)
def test_the_definition_of_an_absolute_path_in_free_text(text: str, *, warns: bool) -> None:
    assert holds_absolute_path(text, (ROOT, HOME)) is warns


_SEGMENTS: Final = st.text(alphabet="abcXYZ019_-", min_size=1, max_size=12)


@given(before=st.text(max_size=40), first=_SEGMENTS, second=_SEGMENTS, after=st.text(max_size=40))
def test_two_segments_after_a_word_start_always_warn(
    before: str, first: str, second: str, after: str
) -> None:
    for path in (f"/{first}/{second}", f"C:\\{first}\\{second}", f"\\\\{first}\\{second}"):
        assert holds_absolute_path(f"{before} {path} {after}", ())


@given(text=st.text(alphabet=st.characters(exclude_characters="/\\"), max_size=200))
def test_a_text_without_a_separator_never_warns(text: str) -> None:
    assert not holds_absolute_path(text, (ROOT, HOME))


@given(first=_SEGMENTS)
def test_one_segment_never_warns(first: str) -> None:
    assert not holds_absolute_path(f"rate /{first} and file:{first} and C:\\{first}", ())


@pytest.mark.parametrize("home", ["/", "C:\\", ""])
def test_a_home_that_is_a_bare_root_marks_no_unit(home: str) -> None:
    assert not holds_absolute_path("rate /min, counts/s", (home,))


@pytest.mark.parametrize(
    "text",
    [
        "/" * 200_000,
        "+" * 200_000,
        "a/" * 200_000,
        "\\" * 200_000,
        "file:" + "/" * 200_000,
        ",file:" * 40_000,
        ",a+file:" * 30_000,
        ",a:/b" * 40_000,
    ],
)
def test_a_long_hostile_text_is_searched_in_little_time(text: str) -> None:
    started = time.process_time()
    holds_absolute_path(text, (ROOT, HOME))
    assert time.process_time() - started < 5.0


PLANTED: Final = "/srv/crystal-group/probe-alpha"
"""A planted path with a folder name that no message may repeat."""
NOTE: Final = f"measured in {PLANTED}/day1, " + "x" * 19_000
LOCK: Final = (
    'version = 1\n\n[[package]]\nname = "spectrafit-core"\n'
    f'version = "{importlib.metadata.version("spectrafit-core")}"\n'
)


def _signal(seed: int, metadata: Metadata) -> RawSignal:
    axis = np.linspace(0.0, 1.0, 8)
    return RawSignal(
        axis=axis,
        values=axis + seed,
        axis_unit="eV",
        value_unit="counts/min",
        source=SourceFile(path="data/fe_k.dat", sha256="sha256:" + "a" * 64),
        metadata=metadata,
    )


def _project(folder: Path, *signals: RawSignal) -> tuple[Path, tuple[str, ...]]:
    """Make a project that holds the signals.

    Returns:
        tuple[Path, tuple[str, ...]]: Its root and the content ids of the signals.
    """
    project = make_project(folder)
    store = project.workspace.store
    assert store is not None
    for signal in signals:
        store.put(signal)
    (project.root / "uv.lock").write_text(LOCK, encoding="utf-8")
    return project.root, tuple(content_hash(signal) for signal in signals)


def _marked() -> RawSignal:
    """Make a signal with a long note, a header value and two HDF5 names.

    Returns:
        RawSignal: The signal.
    """
    return _signal(
        1,
        Metadata(
            items=(
                MetaItem(key="hdf5_axis[*]", value="/entry/a, /entry/b", source="reader_derived"),
                MetaItem(key="hdf5_dataset", value="/entry/data/signal", source="reader_derived"),
                MetaItem(key="raw_file", value=f"{PLANTED}/raw.dat", source="file_header"),
                MetaItem(key="sample", value="probe alpha", source="user"),
            ),
            notes=(Note(text=NOTE, source="user"),),
        ),
    )


def _annotate(root: Path, target: str, text: str) -> None:
    note = Annotation(
        target=target,
        author="someone",
        created=datetime(2026, 1, 1, tzinfo=UTC),
        text=text,
        reason=f"see {PLANTED}",
    )
    sf.open_project(root).annotations.append(note)


def test_a_snapshot_warns_once_and_names_the_places(tmp_path: Path) -> None:
    root, ids = _project(tmp_path, _signal(0, Metadata()), _marked())
    _annotate(root, ids[0], "nothing to see")
    made = sf.snapshot(name="s", revisions=ids, project=sf.open_project(root))
    (warning,) = made.warnings
    assert warning.kind == "absolute_path_in_text"
    assert warning.count == 3
    assert [(p.file, p.line, p.doc_type, p.field) for p in warning.places] == [
        ("revisions.jsonl", 2, "raw_signal", "metadata.items[2].value"),
        ("revisions.jsonl", 2, "raw_signal", "metadata.notes[0].text"),
        ("annotations.jsonl", 1, "annotation", "reason"),
    ]
    assert [p.document for p in warning.places[:2]] == [ids[1], ids[1]]
    assert warning.places[2].document.startswith("sha256:")
    assert "3 places" in warning.message
    assert (
        "revisions.jsonl line 2 (raw_signal): metadata.items[2].value, metadata.notes[0].text; "
        "annotations.jsonl line 1 (annotation): reason"
    ) in warning.message
    dumped = warning.model_dump_json()
    for text in ("crystal", "probe", "measured", "someone", "xxxx"):
        assert text not in dumped
    assert (root / "verification" / "snapshots" / "s" / "snapshot.json").is_file()


def test_many_places_are_all_counted_and_named(tmp_path: Path) -> None:
    notes = tuple(Note(text=f"{PLANTED}/{i}", source="user") for i in range(300))
    root, ids = _project(tmp_path, _signal(0, Metadata(notes=notes)))
    made = sf.snapshot(name="s", revisions=ids, project=sf.open_project(root))
    (warning,) = made.warnings
    assert isinstance(warning, PathInTextWarning)
    assert warning.count == 300
    assert [p.field for p in warning.places] == [f"metadata.notes[{i}].text" for i in range(300)]
    assert "metadata.notes[299].text" in warning.message
    assert "crystal" not in warning.model_dump_json()


def test_one_place_is_named_in_the_singular(tmp_path: Path) -> None:
    metadata = Metadata(notes=(Note(text=PLANTED, source="agent"),))
    root, ids = _project(tmp_path, _signal(0, metadata))
    made = sf.snapshot(name="s", revisions=ids, project=sf.open_project(root))
    assert made.warnings[0].message.startswith("1 place of text ")


def test_a_snapshot_without_such_a_text_carries_no_warning(tmp_path: Path) -> None:
    metadata = Metadata(
        items=(MetaItem(key="hdf5_dataset", value="/entry/data", source="reader_derived"),),
        notes=(Note(text="rate in /min, see data/run.dat", source="user"),),
    )
    root, ids = _project(tmp_path, _signal(0, metadata))
    made = sf.snapshot(name="s", revisions=ids, project=sf.open_project(root))
    assert made.warnings == ()


def test_an_hdf5_name_a_user_typed_is_searched(tmp_path: Path) -> None:
    item = MetaItem(key="hdf5_dataset", value="/entry/data", source="user")
    root, ids = _project(tmp_path, _signal(0, Metadata(items=(item,))))
    made = sf.snapshot(name="s", revisions=ids, project=sf.open_project(root))
    (warning,) = made.warnings
    assert isinstance(warning, PathInTextWarning)
    assert [p.field for p in warning.places] == ["metadata.items[0].value"]


def test_a_key_that_holds_a_path_is_not_repeated() -> None:
    body: dict[str, JsonValue] = {"table": {"ok": 1, f"{PLANTED}/k": "plain"}}
    found = list(places_in(body, ()))
    assert found == ["table.<key 2>"]


def test_the_files_are_byte_identical_with_and_without_the_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, ids = _project(tmp_path, _marked())
    _annotate(root, ids[0], NOTE)
    session = sf.open_project(root)
    step = TakeSnapshot(name="s", revisions=ids)
    searched = run_view_step(step, FileContents, project=session, door="library")
    with monkeypatch.context() as patched:
        patched.setattr(snapshots, "_path_warnings", lambda _files, _root: ())
        unsearched = run_view_step(step, FileContents, project=session, door="library")
    assert searched.warnings
    assert not unsearched.warnings
    assert searched.files == unsearched.files
    frozen = {item.path.rsplit("/", 1)[1]: item.data for item in searched.files}
    assert NOTE.encode() in frozen["revisions.jsonl"]
    assert frozen["annotations.jsonl"] == (root / ".spectrafit" / "annotations.jsonl").read_bytes()
    sf.snapshot(name="s", revisions=ids, project=session)
    folder = root / "verification" / "snapshots" / "s"
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == frozen


def test_the_notebook_shows_every_place_and_no_text(tmp_path: Path) -> None:
    notes = tuple(Note(text=f"{PLANTED}/{i}", source="user") for i in range(60))
    root, ids = _project(tmp_path, _signal(0, Metadata(notes=notes)))
    made = sf.snapshot(name="s", revisions=ids, project=sf.open_project(root))
    view = file_contents_view(made)
    shown = [row for row in view.rows if row.label == "absolute_path_in_text"]
    assert [row.text for row in shown] == [made.warnings[0].message]
    assert "metadata.notes[59].text" in shown[0].text
    bundle = mime_bundle(made)
    assert bundle is not None
    assert "metadata.notes[59].text" in bundle.plain
    assert "crystal" not in bundle.plain


def test_a_files_output_without_a_warning_is_shown_as_before() -> None:
    planned = FileContents(files=(FileContent(path="verification/a.txt", data=b"x"),))
    view = file_contents_view(planned)
    assert view.title == "FileContents"
    unsaid = {"warnings", "own_folder"}
    assert view.rows == tuple(row for row in field_view(planned).rows if row.label not in unsaid)
