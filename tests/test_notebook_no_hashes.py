"""No notebook view shows a hash or a ULID.

Every type the notebook view registry renders is built as a real instance (the samples of
`tests/test_notebook_views.py`), and its ``text/plain`` and ``text/html`` must hold neither
``sha256:``, nor a hex run of 12 or more characters with at least one letter a-f (so decimal
digits do not match), nor a 26-character Crockford ULID. The promote display, the one exception to
this rule, is not a registered view and is tested in `tests/test_code_promote_notebook.py`.
A ``sha256:`` digest, a bare 64-hex digest or a ULID planted as a token in a view's title and
rows reaches neither layout; a field holding one id is hidden by field, and a file name
SpectraFit made from a content id loses only its digest tail. User text is never rewritten: a
file name or a column label with a hex run, and a full-precision float in an engine message,
are shown as given.
"""

import re
from typing import Final

import pytest
from pydantic import BaseModel
from tests.batch_fixtures import items, template
from tests.report_fit import gaussian_fit, hand_built
from tests.test_notebook_views import _enumerated, samples, session

from spectrafit.fitting.batch import run_batch
from spectrafit.notebook import Row, View, field_view, mime_bundle, register_view
from spectrafit.steps.files import FileContent, FileContents

__all__ = ["samples", "session"]


ULID: Final = re.compile(r"[0-9A-HJKMNP-TV-Z]{26}")
HEX_RUN: Final = re.compile(r"[0-9a-f]{12,}")
PLANTED_SHA: Final = "sha256:" + "ab12" * 16
PLANTED_ULID: Final = "01JF8Z3Q4R5S6T7V8W9XAYBZC0"
PLANTED_HEX: Final = "0123456789ab"
HEX_FILE: Final = "data_0123456789abcdef.csv"
LONG_FLOAT: Final = "1.2345678901234567e-05"


def _leaks(text: str) -> list[str]:
    """Find every digest, hex id and ULID in a text.

    Args:
        text (str): A ``text/plain`` or ``text/html`` layout.

    Returns:
        list[str]: The matches: ``sha256:`` prefixes, hex runs with a letter, then ULIDs.
    """
    runs = [run for run in HEX_RUN.findall(text) if re.search("[a-f]", run)]
    return [*re.findall("sha256:", text), *runs, *ULID.findall(text)]


@pytest.mark.parametrize("kind", _enumerated(), ids=lambda kind: kind.__name__)
def test_no_notebook_view_shows_a_hash_or_ulid(
    kind: type[BaseModel], samples: dict[type[BaseModel], BaseModel]
) -> None:
    bundle = mime_bundle(samples[kind])
    assert bundle is not None
    assert _leaks(bundle.plain) == []
    assert _leaks(bundle.html) == []


class _Planted(BaseModel):
    """A model whose view plants a digest and a ULID in its title and rows.

    Attributes:
        text (str): The planted text.
    """

    text: str


def _planted_view(model: _Planted) -> View:
    """Show the planted text as title, label and row text.

    Args:
        model (_Planted): The model.

    Returns:
        View: The planted view.
    """
    return View(
        title=f"Planted {model.text}",
        rows=(Row(label=model.text, text=f"id {model.text} kept"),),
    )


@pytest.fixture
def planted_view() -> None:
    """Register the planted view, as the other notebook tests register their test models."""
    register_view(_Planted, _planted_view)


@pytest.mark.parametrize(
    "planted",
    [
        PLANTED_SHA,
        PLANTED_ULID,
        "ab" * 32,
        f"{PLANTED_SHA},{PLANTED_ULID}",
        f"stored as {PLANTED_SHA} in run ({PLANTED_ULID})",
        f"operation {PLANTED_ULID}: committed",
        f"result {'ab' * 32}.",
    ],
)
@pytest.mark.usefixtures("planted_view")
def test_a_planted_hash_or_ulid_does_not_reach_the_layout(planted: str) -> None:
    bundle = mime_bundle(_Planted(text=planted))
    assert bundle is not None
    assert _leaks(bundle.plain) == []
    assert _leaks(bundle.html) == []
    assert "kept" in bundle.plain
    assert planted in bundle.response


@pytest.mark.parametrize(
    "text",
    [
        "0123456789a",
        "1234567890123456",
        "0" * 25,
        "01JF8Z3Q4R5S6T7V8W9XAYBZCI",
        "7110.01 eV",
        PLANTED_HEX,
        "deadbeefcafe",
        HEX_FILE,
        pytest.param(LONG_FLOAT, id="long-float"),
        pytest.param(f"gtol reached at {LONG_FLOAT}", id="long-float-in-a-sentence"),
        f"{PLANTED_ULID}.csv",
        "ab" * 33,
    ],
)
@pytest.mark.usefixtures("planted_view")
def test_text_without_a_full_digest_or_ulid_is_shown_unchanged(text: str) -> None:
    bundle = mime_bundle(_Planted(text=text))
    assert bundle is not None
    assert f"id {text} kept" in bundle.plain
    assert f"  {text}:" in bundle.plain
    assert f"Planted {text}" in bundle.plain


@pytest.mark.parametrize("label", [HEX_FILE, PLANTED_HEX, "deadbeefcafe"])
def test_a_batch_item_label_with_a_hex_run_is_shown_unchanged(label: str) -> None:
    """A user's file name or column label is no id: the batch view shows it as given.

    The second item fails with a reason holding a full-precision float, which is shown whole.
    """
    table = run_batch(items(2), template())
    reason = f"the engine stopped at gtol {LONG_FLOAT}"
    first = table.rows[0].model_copy(update={"label": label})
    failed = table.rows[1].model_copy(update={"status": "failed", "reason": reason, "result": None})
    bundle = mime_bundle(table.model_copy(update={"rows": (first, failed)}))
    assert bundle is not None
    assert f"  {label}:" in bundle.plain
    assert f"<th>{label}</th>" in bundle.html
    assert f"failed: {reason}" in bundle.plain
    assert f"failed: {reason}" in bundle.html


def test_a_full_precision_float_in_an_engine_message_is_shown_whole() -> None:
    message = f"xtol {LONG_FLOAT} reached"
    fit = hand_built(gaussian_fit().outcome.parameters, message=message)
    bundle = mime_bundle(fit)
    assert bundle is not None
    assert f"yes: {message}" in bundle.plain
    assert f"yes: {message}" in bundle.html


@pytest.mark.parametrize(
    ("path", "shown"),
    [
        ("verification/verify-6a8ab720c172.py", "verification/verify-….py"),
        ("longhand/longhand-6a8ab720c172.ipynb", "longhand/longhand-….ipynb"),
        (f"data/{HEX_FILE}", f"data/{HEX_FILE}"),
        ("verification/verify-6a8ab720c17.py", "verification/verify-6a8ab720c17.py"),
        ("verification/verify-6a8ab720c172.csv", "verification/verify-6a8ab720c172.csv"),
        ("verification/myverify-6a8ab720c172.py", "verification/myverify-6a8ab720c172.py"),
    ],
)
def test_only_the_digest_tail_of_a_generated_file_name_is_hidden(path: str, shown: str) -> None:
    """A planned file shows its path; only the 12-hex digest tail of a made-up name is hidden.

    ``verify-<12 hex>`` and ``longhand-<12 hex>`` with ``.py`` or ``.ipynb`` are the names
    SpectraFit makes from a content id; one hex digit less, another suffix or another stem is a
    name as given and stays.
    """
    planned = FileContents(files=(FileContent(path=path, data=b"x"),))
    view = field_view(planned)
    assert Row(label="path", text=shown, depth=2) in view.rows


@pytest.mark.parametrize("planted", [PLANTED_SHA, "ab" * 32, PLANTED_ULID])
def test_an_id_field_is_hidden_and_its_row_dropped(planted: str) -> None:
    """A field holding exactly one id is hidden by field; the row of the id alone is dropped."""
    planned = FileContents(files=(FileContent(path=planted, data=b"x"),))
    assert Row(label="path", text="…", depth=2) in field_view(planned).rows
    bundle = mime_bundle(planned)
    assert bundle is not None
    assert "path:" not in bundle.plain
    assert _leaks(bundle.plain) == []
