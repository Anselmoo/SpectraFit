"""A note attached at read time stays byte-identical in the stored L0 record.

That the note reaches the rendered report is proven in `tests/test_report_render.py`. This file
proves what the library can show of the stored record: the note text comes back from the canonical
stored bytes of the L0 `RawSignal` exactly as it was written, and from there into the report. The
stored L0 tier document (`RawSignal`, read back by its content hash) is the record of a dataset.
"""

import json
from typing import Literal

from hypothesis import given
from hypothesis import strategies as st
from tests.report_fit import UNITS, gaussian_fit

from spectrafit.project.hashing import content_hash
from spectrafit.project.metadata import Metadata, Note
from spectrafit.project.registry import REGISTRY
from spectrafit.project.tiers import RawSignal, SourceFile
from spectrafit.report.build import build_report
from spectrafit.report.renderers import render_json
from spectrafit.schema import dump_envelope, read_stored

SOURCE = SourceFile(path="raw/a.dat", sha256="sha256:" + "11" * 32)
TEXT = 'A | b <c> & "d" *e* éσ\n  second line\n\nlast \U0001f600'
"""A note with markup characters, a line break, a blank line and non-ASCII text."""


def _record(notes: tuple[Note, ...]) -> RawSignal:
    return RawSignal(
        axis=[1.0, 2.0],
        values=[3.0, 4.0],
        axis_unit="eV",
        value_unit="a.u.",
        source=SOURCE,
        metadata=Metadata.of(notes=notes),
    )


def _stored_notes(record: RawSignal) -> tuple[Note, ...]:
    stored = read_stored(RawSignal, dump_envelope(record), REGISTRY, content_hash(record))
    return stored.document.metadata.notes


def test_a_read_time_note_is_unchanged_in_the_dataset_record_and_reaches_the_report() -> None:
    """The stored bytes hold the note text, and the report copies it.

    The note is written into the dataset record, the record is written to its canonical bytes and
    read back by its content hash. The text in the bytes, in the read-back record and in the
    report built from it is the text that was attached, to the byte.
    """
    note = Note(text=TEXT, source="file_note")
    record = _record((note,))
    raw = dump_envelope(record)
    written = json.loads(raw)["body"]["metadata"]["notes"]
    assert [(n["text"], n["source"]) for n in written] == [(TEXT, "file_note")]
    assert written[0]["text"].encode() == TEXT.encode()
    stored = _stored_notes(record)
    assert stored == (note,)
    assert stored[0].text.encode() == TEXT.encode()
    report = build_report(gaussian_fit(), title="t", units=UNITS, notes=stored)
    shown = json.loads(render_json(report))["notes"]
    assert [n["text"].encode() for n in shown] == [TEXT.encode()]


@given(
    texts=st.lists(
        st.text(
            alphabet=st.characters(blacklist_categories=("Cs",)),
            min_size=1,
            max_size=40,
        ),
        min_size=1,
        max_size=4,
    ),
    source=st.sampled_from(["file_note", "user", "agent"]),
)
def test_any_note_text_survives_the_stored_record_byte_for_byte(
    texts: list[str], source: Literal["file_note", "user", "agent"]
) -> None:
    notes = tuple(Note(text=text, source=source) for text in texts)
    assert [n.text.encode() for n in _stored_notes(_record(notes))] == [
        text.encode() for text in texts
    ]
