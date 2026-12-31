"""A reader's child exchange refuses only a frame over its cap or a reply that is not valid.

`read_frame` raises `FrameOverCapError`, and the exchange catches only that and the reply's own
`ValidationError`. Any other ``ValueError`` is a bug in our own code (a frame write, a request we
build) and must not read as "a reply that is not valid".
"""

import io
import os
import queue
from typing import TYPE_CHECKING, Final, cast

import pytest
from pydantic import ValidationError

from spectrafit.reading import _child, _pdf_render, _pdf_text, hdf5
from spectrafit.reading import _hdf5_child as hdf5_child
from spectrafit.reading._files import FrameOverCapError

if TYPE_CHECKING:
    import subprocess


_HUGE: Final = _child.FRAME.pack(2**31 - 1)
"""A frame header that announces more bytes than any cap allows."""


class _Process:
    """The pipes and pid of a child, without a child."""

    def __init__(self, out: bytes) -> None:
        self.stdin = io.BytesIO()
        self.stdout = io.BytesIO(out)
        self.pid = os.getpid()


def _popen(out: bytes) -> "subprocess.Popen[bytes]":
    return cast("subprocess.Popen[bytes]", _Process(out))


def _frame(body: bytes) -> bytes:
    return _child.FRAME.pack(len(body)) + body


def _bug(*_args: object) -> None:
    problem = "a bug in our own code"
    raise ValueError(problem)


def _validation_error() -> ValidationError:
    try:
        _pdf_text.TextReply.model_validate({"status": "unknown"})
    except ValidationError as error:
        return error
    raise AssertionError


def test_read_frame_raises_the_typed_error_over_the_cap() -> None:
    with pytest.raises(FrameOverCapError, match="over the cap of 10"):
        _child.read_frame(io.BytesIO(_child.FRAME.pack(11)), 10)
    with pytest.raises(FrameOverCapError, match="over the cap of 10"):
        hdf5_child.read_frame(io.BytesIO(hdf5_child.FRAME.pack(11)), 10)


def test_the_render_exchange_refuses_a_frame_over_its_cap() -> None:
    outcome = _pdf_render._exchange(_popen(_HUGE), (b"c", b"r", b"p"), 10, queue.Queue())  # noqa: SLF001  # the exchange under test
    assert outcome.invalid is not None


def test_the_render_exchange_propagates_a_value_error_of_our_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_pdf_render, "write_frames", _bug)
    with pytest.raises(ValueError, match="our own code"):
        _pdf_render._exchange(_popen(b""), (b"c", b"r", b"p"), 10, queue.Queue())  # noqa: SLF001  # the exchange under test


def test_the_text_exchange_refuses_a_frame_over_its_cap() -> None:
    options = _pdf_text.PdfTableOptions()
    outcome = _pdf_text._exchange(_popen(_HUGE), (b"c", b"p"), options, 1e9, queue.Queue())  # noqa: SLF001  # the exchange under test
    assert outcome.invalid is not None


def test_the_text_exchange_propagates_a_value_error_of_our_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_pdf_text, "write_frames", _bug)
    options = _pdf_text.PdfTableOptions()
    with pytest.raises(ValueError, match="our own code"):
        _pdf_text._exchange(_popen(b""), (b"c", b"p"), options, 1e9, queue.Queue())  # noqa: SLF001  # the exchange under test


def test_the_text_exchange_propagates_a_request_it_cannot_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = _validation_error()

    def broken(**_kwargs: object) -> object:
        raise error

    monkeypatch.setattr(_pdf_text, "TextRequest", broken)
    ready = _frame(_pdf_text.TextReply(status="ready").model_dump_json().encode())
    options = _pdf_text.PdfTableOptions()
    with pytest.raises(ValidationError):
        _pdf_text._exchange(_popen(ready), (b"c", b"p"), options, 1e9, queue.Queue())  # noqa: SLF001  # the exchange under test


def test_the_hdf5_exchange_refuses_a_frame_over_its_cap() -> None:
    outcome = hdf5._exchange(_popen(_HUGE), (b"c",), 10)  # noqa: SLF001  # the exchange under test
    assert outcome.invalid is not None


def test_the_hdf5_exchange_propagates_a_value_error_of_our_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(hdf5, "write_frames", _bug)
    with pytest.raises(ValueError, match="our own code"):
        hdf5._exchange(_popen(b""), (b"c",), 10)  # noqa: SLF001  # the exchange under test
