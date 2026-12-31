"""Read a wheel or an sdist so that nothing in the file stays unseen.

The usual libraries read an archive with good will: they pass over bytes between two members, text
behind the end of a name, comments and a second field of one name. So no list of such places is
searched here. The members are read, and from them the whole file is written anew in the exact form
of ``uv_build``. Every byte of the file has to equal it, so a byte that says nothing about a member
has no place to stand in, wherever that would be.

**The form of an sdist.** One gzip stream with the ten bytes `_GZIP` in front and nothing behind. In
it a tar file: for each member an extended header named ``PaxHeaders/<n>``, counted from 0, with the
fields ``path`` and ``size``, then its header, its content and zeros up to a whole block; at the end
two blocks of zeros. A path of more than 100 bytes stands in the header as a folder of at most 155
bytes and the rest. Owner and group are 0 and without a name, and the time is 0.

**The form of a wheel.** A zip file with one header for each member and one entry in the table of
contents, in the same order, without a comment, an extra field or a data descriptor. The fixed
fields stand in `_FIXED` and `_MADE_BY`; the time is the first day of 1980.

**Fields that may vary.** The mode is 644 or 755 for a file and 755 for a folder. The checksums, the
sizes and the places follow from the content. The order of the members is free.

**The one thing that is not compared** is how the content was compressed, because that depends on
the version of the compressor. The compressed bytes must end where the archive says and unpack to
the content that is compared. A person who wants to can still place a readable text there, in
blocks that unpack to nothing; the builder does not write such blocks.
"""

import io
import stat
import struct
import tarfile
import zipfile
import zlib
from typing import Final

from pydantic import BaseModel, ConfigDict

LIMIT: Final = 256 * 1024 * 1024
"""The most bytes that are unpacked, of a member of a wheel or of a whole sdist."""

FORM: Final = (
    "holds bytes that uv_build does not write there, or uv_build writes another form now; "
    "tools/package_archive.py describes the form it knows"
)
"""What is said about a file that is not in the exact form."""

_GZIP: Final = b"\x1f\x8b\x08\0\0\0\0\0\0\xff"
"""The header of the gzip stream: no name, no comment, no time and no system."""

_LOCAL: Final = struct.Struct("<4s5H3I2H")
_CENTRAL: Final = struct.Struct("<4s6H3I5H2I")
_END: Final = struct.Struct("<4s4H2IH")
_UTF8: Final = 0x800
_FIXED: Final = (20, _UTF8)
"""The version of the zip format that a reader needs, and the flag for a name in UTF-8."""

_MADE_BY: Final = 3 << 8 | 63
"""Unix, and the version of the zip format of the writer."""

_DAY: Final = 1 << 5 | 1
"""The first of January 1980."""

_BLOCK: Final = 512
_NAME: Final = 100
_PREFIX: Final = 155
_FILE_MODES: Final = frozenset({0o644, 0o755})
_FOLDER_MODE: Final = 0o755


class ArchiveError(Exception):
    """The file cannot be read; the text says why."""


class Entry(BaseModel):
    """One member of an archive.

    Attributes:
        name (str): Its name as the archive has it.
        folder (bool): Whether it is a folder.
        data (bytes): Its content; empty for a folder and for a member with a fault.
        fault (str): Why it is no plain file or folder; empty when it is one.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    folder: bool = False
    data: bytes = b""
    fault: str = ""


class Archive(BaseModel):
    """What was read from a file.

    Attributes:
        entries (tuple[Entry, ...]): The members in the order of the file, a doubled name twice.
        exact (bool): Whether every byte of the file is the one that ``uv_build`` writes for them.
    """

    model_config = ConfigDict(frozen=True)

    entries: tuple[Entry, ...]
    exact: bool


def _inflate(packed: bytes, method: int) -> bytes:
    """Unpack the content of one member of a zip file.

    Args:
        packed (bytes): Its compressed bytes.
        method (int): The compression method of the zip format.

    Returns:
        bytes: The content.

    Raises:
        ArchiveError: If the method is another than none and deflate, or if bytes are left over.
    """
    if method == zipfile.ZIP_STORED:
        return packed
    if method != zipfile.ZIP_DEFLATED:
        msg = "a member is packed in an unknown way"
        raise ArchiveError(msg)
    unpack = zlib.decompressobj(-zlib.MAX_WBITS)
    data = unpack.decompress(packed, LIMIT)
    if not unpack.eof or unpack.unused_data:
        msg = "a member does not end where the archive says, or is too large"
        raise ArchiveError(msg)
    return data


def _zip_fault(info: zipfile.ZipInfo) -> str:
    """Say why a member of a zip file is no plain file or folder.

    Returns:
        str: The reason; empty when it is one.
    """
    form = stat.S_IFMT(info.external_attr >> 16)
    if form == stat.S_IFLNK:
        return "is a link"
    if form not in {0, stat.S_IFDIR if info.is_dir() else stat.S_IFREG}:
        return "is no regular file"
    if info.is_dir() and info.file_size:
        return "is a folder with a content"
    return ""


def _attributes(info: zipfile.ZipInfo) -> int:
    """Give the attributes of a member with a mode that is allowed.

    Returns:
        int: Its own attributes if they are allowed ones, else those of a plain file or folder.
    """
    kind, modes = (stat.S_IFDIR, {_FOLDER_MODE}) if info.is_dir() else (stat.S_IFREG, _FILE_MODES)
    allowed = [(kind | mode) << 16 for mode in sorted(modes)]
    return info.external_attr if info.external_attr in allowed else allowed[0]


def _read_wheel(data: bytes) -> Archive:
    """Read the members of a zip file and write it anew from them.

    Args:
        data (bytes): The file.

    Returns:
        Archive: The members, and whether the two files are equal.

    Raises:
        ArchiveError: If a member cannot be unpacked to the size and the checksum it announces.
    """
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        members = archive.infolist()
    body, table, entries = bytearray(), bytearray(), []
    for info in members:
        name = info.orig_filename.encode("utf-8", "surrogateescape")
        name_size, extra_size = _LOCAL.unpack_from(data, info.header_offset)[9:]
        begin = info.header_offset + _LOCAL.size + name_size + extra_size
        packed = data[begin : begin + info.compress_size]
        content = _inflate(packed, info.compress_type)
        if len(content) != info.file_size or zlib.crc32(content) != info.CRC:
            msg = "the content of a member does not agree with its size and checksum"
            raise ArchiveError(msg)
        method = zipfile.ZIP_STORED if info.is_dir() else zipfile.ZIP_DEFLATED
        sizes = (zlib.crc32(content), len(packed), len(content), len(name), 0)
        place = len(body)
        body += _LOCAL.pack(b"PK\3\4", *_FIXED, method, 0, _DAY, *sizes) + name + packed
        table += _CENTRAL.pack(
            *(b"PK\1\2", _MADE_BY, *_FIXED, method, 0, _DAY, *sizes),
            *(0, 0, 0, _attributes(info), place),
        )
        table += name
        fault = _zip_fault(info)
        entries.append(
            Entry(
                name=info.orig_filename,
                folder=info.is_dir(),
                data=b"" if fault else content,
                fault=fault,
            )
        )
    count = len(members)
    end = _END.pack(b"PK\5\6", 0, 0, count, count, len(table), len(body), 0)
    return Archive(entries=tuple(entries), exact=bytes(body + table + end) == data)


def _tar_fault(member: tarfile.TarInfo) -> str:
    """Say why a member of a tar file is no plain file or folder.

    Returns:
        str: The reason; empty when it is one.
    """
    if member.issym() or member.islnk():
        return "is a link"
    if member.type not in {tarfile.REGTYPE, tarfile.DIRTYPE}:
        return "is no regular file"
    if member.isdir() and member.size:
        return "is a folder with a content"
    return ""


def _block(path: bytes, size: int, mode: int, kind: bytes) -> bytes:
    """Write one header of a tar file.

    Args:
        path (bytes): The path; one of more than 100 bytes is split at a slash.
        size (int): The size of the content.
        mode (int): The mode.
        kind (bytes): The type of the member.

    Returns:
        bytes: The 512 bytes.
    """
    prefix = path if len(path) > _NAME else b""
    while len(prefix) > _PREFIX or prefix == path != b"":
        prefix = prefix.rstrip(b"/").rpartition(b"/")[0]
    name = path[len(prefix) + 1 :] if prefix else path
    start = b"".join(
        (
            name[:_NAME].ljust(_NAME, b"\0"),
            b"%07o\0" % mode,
            b"0000000\0" * 2,
            b"%011o\0" % size,
            b"%011o\0" % 0,
        )
    )
    rest = b"".join(
        (
            kind,
            bytes(_NAME),
            b"ustar\x0000",
            bytes(64),
            b"0000000\0" * 2,
            prefix.ljust(_PREFIX, b"\0"),
            bytes(12),
        )
    )
    return start + b"%06o\0 " % (sum(start) + sum(rest) + 8 * ord(" ")) + rest


def _field(key: bytes, value: bytes) -> bytes:
    """Write one field of an extended header.

    Args:
        key (bytes): Its name.
        value (bytes): Its value.

    Returns:
        bytes: The field with its own length in front, which counts its own digits too.
    """
    text = b" " + key + b"=" + value + b"\n"
    size = len(text) + len(str(len(text)))
    return b"%d" % (len(text) + len(str(size))) + text


def _filled(data: bytes) -> bytes:
    """Fill a content up to whole blocks.

    Returns:
        bytes: The content and the zeros behind it.
    """
    return data + bytes(-len(data) % _BLOCK)


def _read_sdist(data: bytes) -> Archive:
    """Read the members of a packed tar file and write the tar file anew from them.

    Args:
        data (bytes): The file.

    Returns:
        Archive: The members, and whether the two files are equal.

    Raises:
        ArchiveError: If the gzip stream does not end, or is too large.
    """
    unpack = zlib.decompressobj(zlib.MAX_WBITS | 16)
    plain = unpack.decompress(data, LIMIT)
    if not unpack.eof:
        msg = "it is cut short, or is too large"
        raise ArchiveError(msg)
    made, entries = bytearray(), []
    with tarfile.open(fileobj=io.BytesIO(plain), mode="r:") as archive:
        for number, member in enumerate(archive):
            name = member.pax_headers.get("path", member.name)
            path = name.encode("utf-8", "surrogateescape")
            content = plain[member.offset_data : member.offset_data + member.size]
            fields = _field(b"path", path) + _field(b"size", b"%d" % len(content))
            kind = tarfile.DIRTYPE if member.isdir() else tarfile.REGTYPE
            modes = {_FOLDER_MODE} if member.isdir() else _FILE_MODES
            mode = member.mode if member.mode in modes else min(modes)
            made += _block(b"PaxHeaders/%d" % number, len(fields), min(_FILE_MODES), b"x")
            made += _filled(fields) + _block(path, len(content), mode, kind) + _filled(content)
            fault = _tar_fault(member)
            entries.append(
                Entry(
                    name=name,
                    folder=member.isdir(),
                    data=b"" if fault else content,
                    fault=fault,
                )
            )
    exact = data.startswith(_GZIP) and not unpack.unused_data and plain == made + bytes(2 * _BLOCK)
    return Archive(entries=tuple(entries), exact=exact)


def read_archive(name: str, data: bytes) -> Archive:
    """Read every member of a wheel or an sdist.

    Args:
        name (str): The file name; a wheel ends with ``.whl``.
        data (bytes): The file.

    Returns:
        Archive: The members, and whether nothing but them stands in the file.

    Raises:
        ArchiveError: If the file cannot be read.
    """
    try:
        return _read_wheel(data) if name.endswith(".whl") else _read_sdist(data)
    except (
        *(zipfile.BadZipFile, tarfile.TarError, zlib.error, struct.error),
        *(ValueError, IndexError, EOFError, OverflowError, NotImplementedError, RecursionError),
    ) as error:
        msg = f"it cannot be read ({type(error).__name__})"
        raise ArchiveError(msg) from error
