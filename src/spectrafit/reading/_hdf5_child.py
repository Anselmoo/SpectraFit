"""The child process of `open_hdf5`: libhdf5 runs here, never in the caller.

Run as ``python -I -m spectrafit.reading._hdf5_child``, no shell. A frame is an 8-byte little-endian
length and the payload. In: a `ChildConfig` (JSON), the file's bytes (raw, never a path), then
`ChildRequest`s (JSON) until the input ends. Out: a `ChildReply` (JSON) per frame, after a
``slab`` reply the axis and values as raw little-endian float64, after a ``kimopack`` reply the
axis, the delays and the values (delays by axis points) the same way. No pickle. A frame's length
prefix and its payload are written apart, never joined into a copy. File descriptor 1 points at
standard error, so stray C output cannot break a frame. Before h5py is imported the child sets
a CPU limit, renewed per request (SIGXCPU ends a spin even when the parent is gone), and on
Linux an address-space limit and a parent-death signal; the caller starts every child from one
thread that lives as long as its process, because Linux sends the signal when the thread that
started the child ends. A child whose parent is already gone exits with `EXIT_ORPHAN`. A
`MemoryError` (a read over the memory budget, a failed allocation in Python or in libhdf5)
exits with `EXIT_MEMORY`: the parent reports a memory breach, not a damaged file.
"""

import io
import os
import struct
import sys
from math import ceil
from typing import IO, BinaryIO, Final, Literal, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from spectrafit.reading._files import FrameOverCapError, ReadError
from spectrafit.reading._kimopack_hdf5 import KimopackHeader, KimopackRequest, _read_frame
from spectrafit.reading.columns import TableTooLargeError
from spectrafit.reading.nexus import (
    MAX_HDF5_BYTES_CEILING,
    ExplainOptions,
    Hdf5Explain,
    Hdf5ExtraMissingError,
    Hdf5TooLargeError,
    HyperslabOptions,
    SlabHeader,
    _data_explain,
    _slab,
)
from spectrafit.steps.extras import install_hint

FRAME: Final = struct.Struct("<Q")
"""The length prefix of every frame."""

EXIT_MEMORY: Final = 3
"""The exit code of a child that ran out of memory."""

EXIT_ORPHAN: Final = 4
"""The exit code of a child whose parent was gone before the parent-death signal was set."""

MAX_REPLY_TEXT: Final = 4096
"""The most characters of the problem or the next step of a refusal; longer is a protocol
error in the caller, so the child shortens a text and names its length."""

_REPLY_FIELDS: Final = {
    "explained": "explain",
    "slab": "slab",
    "kimopack": "kimopack",
    "refused": "refusal",
}

type RefusalKind = Literal["read", "too_large", "table_too_large", "extra_missing"]
"""Which typed refusal the child raised; the parent maps it back to its class."""


class ChildConfig(BaseModel):
    """The first frame: the limits the child sets on itself.

    Attributes:
        file_bytes (int): The size of the file's bytes, which count against the memory limit.
        memory_bytes (int): The working budget above the start footprint; 0 sets no limit.
        cpu_seconds (int): The CPU seconds one call may use.
        parent_pid (int): The process id of the caller; 0 skips the orphan check.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    file_bytes: int = Field(ge=0)
    memory_bytes: int = Field(ge=0)
    cpu_seconds: int = Field(ge=1)
    parent_pid: int = Field(default=0, ge=0)


class ChildRequest(BaseModel):
    """One call: explain the file, cut one hyperslab or read a KiMoPack frame (one field set).

    Attributes:
        explain (ExplainOptions | None): The options of a `data_explain` call.
        slab (HyperslabOptions | None): The options of a `read_hyperslab` call.
        kimopack (KimopackRequest | None): The frame of a `read_kimopack_hdf5` call.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    explain: ExplainOptions | None = None
    slab: HyperslabOptions | None = None
    kimopack: KimopackRequest | None = None


class ChildReply(BaseModel):
    """One answer of the child; the field of its status is set and no other.

    Attributes:
        status (Literal['ready', 'loaded', 'explained', 'slab', 'kimopack', 'refused']): What it
            answers.
        explain (Hdf5Explain | None): The tree, for ``explained``.
        slab (SlabHeader | None): The header, for ``slab``; two raw frames follow.
        kimopack (KimopackHeader | None): The header, for ``kimopack``; three raw frames follow.
        refusal (RefusalKind | None): The class of the refusal, for ``refused``.
        problem (str): The problem text of the refusal, at most `MAX_REPLY_TEXT` characters.
        next_step (str): The next step of the refusal, at most `MAX_REPLY_TEXT` characters.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["ready", "loaded", "explained", "slab", "kimopack", "refused"]
    explain: Hdf5Explain | None = None
    slab: SlabHeader | None = None
    kimopack: KimopackHeader | None = None
    refusal: RefusalKind | None = None
    problem: str = Field(default="", max_length=MAX_REPLY_TEXT)
    next_step: str = Field(default="", max_length=MAX_REPLY_TEXT)

    @model_validator(mode="after")
    def _one_field_per_status(self) -> Self:
        """Refuse a reply whose fields do not match its status.

        Returns:
            Self: The reply.

        Raises:
            ValueError: If the field of the status is missing or another one is set.
        """
        fields = ("explain", "slab", "kimopack", "refusal")
        present = {name for name in fields if getattr(self, name)}
        wanted = {_REPLY_FIELDS[self.status]} if self.status in _REPLY_FIELDS else set()
        if present != wanted:
            problem = f"a {self.status!r} reply with the fields {sorted(present)}"
            raise ValueError(problem)
        return self


def read_frame(stream: IO[bytes], cap: int) -> bytes | None:
    """Read one frame.

    Args:
        stream (IO[bytes]): The pipe.
        cap (int): The largest payload accepted.

    Returns:
        bytes | None: The payload; None at the end of the input or for a cut frame.

    Raises:
        FrameOverCapError: If the frame announces more than ``cap`` bytes; nothing more is read.
    """
    head = stream.read(FRAME.size)
    if len(head) != FRAME.size:
        return None
    (size,) = FRAME.unpack(head)
    if size > cap:
        problem = f"a frame of {size} bytes is over the cap of {cap}"
        raise FrameOverCapError(
            problem, "stop reading this stream; the other side broke the protocol"
        )
    payload = stream.read(size)
    return payload if len(payload) == size else None


def write_frames(stream: IO[bytes], payloads: list[bytes] | tuple[bytes, ...]) -> None:
    """Write frames and flush: each length prefix and payload apart, so no payload is copied.

    Args:
        stream (IO[bytes]): The pipe.
        payloads (list[bytes] | tuple[bytes, ...]): The payloads.
    """
    for payload in payloads:
        stream.write(FRAME.pack(len(payload)))
        stream.write(payload)
    stream.flush()


def _renew_cpu(seconds: int) -> None:
    """Allow ``seconds`` more CPU time than used so far (POSIX; elsewhere nothing).

    Args:
        seconds (int): The per-call CPU budget.
    """
    if sys.platform == "win32":
        return
    import resource  # noqa: PLC0415  # POSIX only

    used = ceil(sum(os.times()[:2]))
    hard = resource.getrlimit(resource.RLIMIT_CPU)[1]
    soft = used + seconds
    resource.setrlimit(
        resource.RLIMIT_CPU, (soft if hard == resource.RLIM_INFINITY else min(soft, hard), hard)
    )


def _limit(config: ChildConfig) -> None:
    """Set the kernel limits before h5py is imported.

    Args:
        config (ChildConfig): The limits.

    Raises:
        OSError: If Linux refuses the parent-death signal; the child then ends at its start.
    """
    _renew_cpu(config.cpu_seconds)
    if sys.platform != "linux":
        return
    import ctypes  # noqa: PLC0415  # Linux only
    import resource  # noqa: PLC0415  # POSIX only
    import signal  # noqa: PLC0415  # Linux only

    if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL) != 0:  # PR_SET_PDEATHSIG
        raise OSError(ctypes.get_errno(), "the parent-death signal could not be set")
    if config.parent_pid and os.getppid() != config.parent_pid:  # the parent died first
        os._exit(EXIT_ORPHAN)
    if config.memory_bytes:
        with open("/proc/self/statm", encoding="ascii") as statm:  # noqa: PTH123  # own process
            start = int(statm.read().split()[0]) * os.sysconf("SC_PAGE_SIZE")
        limit = start + config.file_bytes + config.memory_bytes
        resource.setrlimit(resource.RLIMIT_AS, (limit, resource.getrlimit(resource.RLIMIT_AS)[1]))


type Refusal = ReadError | Hdf5TooLargeError | TableTooLargeError | Hdf5ExtraMissingError
"""A typed refusal of a reader that the child reports to the caller."""


def _refusal(error: Refusal) -> ChildReply:
    """Turn a typed refusal into a reply.

    Args:
        error (Refusal): The refusal.

    Returns:
        ChildReply: The ``refused`` reply.
    """
    kind: RefusalKind = "too_large" if isinstance(error, Hdf5TooLargeError) else "read"
    kind = "table_too_large" if isinstance(error, TableTooLargeError) else kind
    kind = "extra_missing" if isinstance(error, Hdf5ExtraMissingError) else kind
    problem, next_step = _capped(error.problem), _capped(error.next_step)
    return ChildReply(status="refused", refusal=kind, problem=problem, next_step=next_step)


def _capped(text: str) -> str:
    """Shorten a text to `MAX_REPLY_TEXT` characters, naming its full length.

    Args:
        text (str): The text.

    Returns:
        str: The text, or its start and its length in characters.
    """
    if len(text) <= MAX_REPLY_TEXT:
        return text
    return f"{text[: MAX_REPLY_TEXT - 64]}... ({len(text)} characters)"


def answer(stream: BinaryIO, request: ChildRequest, memory_bytes: int) -> list[bytes]:
    """Run one request on the file.

    Args:
        stream (BinaryIO): The file's bytes.
        request (ChildRequest): The call.
        memory_bytes (int): The memory budget of a read; 0 for none.

    Returns:
        list[bytes]: The payloads to send: one reply, for a slab the two arrays and for a
            KiMoPack frame the three.
    """
    try:
        if request.kimopack is not None:
            axis, delays, values = _read_frame(stream, request.kimopack, memory_bytes=memory_bytes)
            header = KimopackHeader(delays=delays.size, axis_points=axis.size)
            reply = ChildReply(status="kimopack", kimopack=header)
            arrays = [
                np.ascontiguousarray(a, dtype="<f8").tobytes() for a in (axis, delays, values)
            ]
            return [reply.model_dump_json().encode(), *arrays]
        if request.slab is not None:
            # the file cap was checked at open
            whole = request.slab.model_copy(update={"max_bytes": MAX_HDF5_BYTES_CEILING})
            header, axis, values = _slab(stream, whole, memory_bytes=memory_bytes)
            reply = ChildReply(status="slab", slab=header)
            arrays = [np.ascontiguousarray(a, dtype="<f8").tobytes() for a in (axis, values)]
            return [reply.model_dump_json().encode(), *arrays]
        options = request.explain or ExplainOptions()
        explained = _data_explain(
            stream,
            max_bytes=MAX_HDF5_BYTES_CEILING,
            max_nodes=options.max_nodes,
            preview_points=options.preview_points,
            max_attribute_bytes=options.max_attribute_bytes,
            max_attributes=options.max_attributes,
        )
        reply = ChildReply(status="explained", explain=explained)
    except (ReadError, Hdf5TooLargeError, TableTooLargeError, Hdf5ExtraMissingError) as error:
        reply = _refusal(error)
    return [reply.model_dump_json().encode()]


def main() -> int:
    """Serve one file until the input ends.

    Returns:
        int: 0 at the end of the input; `EXIT_MEMORY` (by ``os._exit``) out of memory.
    """
    reader = sys.stdin.buffer
    writer = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)

    def send(payloads: list[bytes]) -> None:
        write_frames(writer, payloads)

    config_frame = read_frame(reader, 2**16)
    if config_frame is None:
        return 0
    config = ChildConfig.model_validate_json(config_frame)
    try:
        _limit(config)
        try:
            import h5py  # noqa: F401, PLC0415  # imported after the limits are set
        except ImportError:
            missing = Hdf5ExtraMissingError("reading HDF5 needs h5py", install_hint("hdf5"))
            send([_refusal(missing).model_dump_json().encode()])
            return 0
        send([ChildReply(status="ready").model_dump_json().encode()])
        data = read_frame(reader, config.file_bytes)
        if data is None:
            return 0
        stream = io.BytesIO(data)
        send([ChildReply(status="loaded").model_dump_json().encode()])
        while (payload := read_frame(reader, 2**20)) is not None:
            _renew_cpu(config.cpu_seconds)
            request = ChildRequest.model_validate_json(payload)
            send(answer(stream, request, config.memory_bytes))
    except MemoryError:
        os._exit(EXIT_MEMORY)
    return 0


if __name__ == "__main__":
    sys.exit(main())
