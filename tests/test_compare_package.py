"""The comparison of a wheel and an sdist with their commit, on planted packages.

`checkout` is a small repository with every packaging rule of the real one. The packages are written
by hand here, so that each test can plant one fault; two tests let ``uv build`` make them instead.
"""

import base64
import gzip
import hashlib
import io
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import warnings
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Final

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tools.compare_package import CompareError, approved, compare_folder, main
from tools.package_archive import FORM, ArchiveError, read_archive

pytestmark = [
    pytest.mark.skipif(
        sys.platform == "win32",
        reason="the packages are built and compared on Linux; an archive made on Windows says so",
    )
]

type Members = list[tuple[str, bytes]]
"""Names and contents; a name with a slash at the end is a folder."""

PROJECT: Final = """\
[project]
name = "SpectraFit"
version = "2.0.0a1"  # the next release
description = "Fits."
readme = "README.md"
license = "BSD-3-Clause"
license-files = ["LICENSE"]
authors = [{ name = "A. Author", email = "a@example.org" }]
requires-python = ">=3.13"
classifiers = ["Typing :: Typed"]
dependencies = ["Num_py[a]<3,>=2,!=2.5"]

[project.scripts]
sf = "spectrafit.cli:main"

[project.optional-dependencies]
pdf = ["pdfminer.six>=1"]

[build-system]
requires = ["uv_build>=0.13.13,<0.14"]
build-backend = "uv_build"

[tool.uv.build-backend]
module-name = "spectrafit"
module-root = "src"
source-exclude = ["src/spectrafit/**/README.md"]

[tool.other]
version = "2.0.0a1"
strict = true
"""
NORMAL: Final = PROJECT.replace("  # the next release", "")
"""The project file as the builder writes it: without the comment."""
README: Final = b"# Title\n\nText.\n"
FILES: Final = {
    "pyproject.toml": PROJECT.encode(),
    "README.md": README,
    "LICENSE": b"Licence\n",
    "notes.md": b"stays\n",
    "src/spectrafit/__init__.py": b"A = 1\n",
    "src/spectrafit/py.typed": b"",
    "src/spectrafit/part/README.md": b"about the part\n",
    "src/spectrafit/part/one.py": b"B = 2\n",
}
METADATA: Final = (
    b"""\
Metadata-Version: 2.4
Name: SpectraFit
Version: 2.0.0a1
Summary: Fits.
Author: A. Author
Author-email: A. Author <a@example.org>
License-Expression: BSD-3-Clause
License-File: LICENSE
Classifier: Typing :: Typed
Requires-Dist: num-py[a]>=2,!=2.5,<3
Requires-Dist: pdfminer-six>=1 ; extra == 'pdf'
Requires-Python: >=3.13
Provides-Extra: pdf
Description-Content-Type: text/markdown

"""
    + README
)
WHEEL: Final = (
    b"Wheel-Version: 1.0\nGenerator: uv 0.13.17\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
)
TOP: Final = "spectrafit-2.0.0a1"
INFO: Final = f"{TOP}.dist-info"
WHEEL_NAME: Final = f"{TOP}-py3-none-any.whl"
SDIST_NAME: Final = f"{TOP}.tar.gz"
DEVELOPMENT: Final = "2.0.0a1.dev20261226213005"
MODULE: Final[Members] = [
    ("spectrafit/", b""),
    ("spectrafit/__init__.py", b"A = 1\n"),
    ("spectrafit/py.typed", b""),
    ("spectrafit/part/", b""),
    ("spectrafit/part/one.py", b"B = 2\n"),
]
WHEEL_MEMBERS: Final[Members] = [
    *MODULE,
    (f"{INFO}/licenses/LICENSE", b"Licence\n"),
    (f"{INFO}/WHEEL", WHEEL),
    (f"{INFO}/entry_points.txt", b"[console_scripts]\nsf = spectrafit.cli:main\n\n"),
    (f"{INFO}/METADATA", METADATA),
]
SDIST_MEMBERS: Final[Members] = [
    (f"{TOP}/PKG-INFO", METADATA),
    (f"{TOP}/pyproject.toml", NORMAL.encode()),
    (f"{TOP}/pyproject.toml.orig", PROJECT.encode()),
    (f"{TOP}/", b""),
    (f"{TOP}/LICENSE", b"Licence\n"),
    (f"{TOP}/README.md", README),
    *((f"{TOP}/src/{name}", data) for name, data in MODULE),
]


def _git(folder: Path, *call: str) -> None:
    """Run git in a planted repository, with a fixed time for a commit."""
    names = {
        "GIT_AUTHOR_NAME": "a",
        "GIT_AUTHOR_EMAIL": "a@example.org",
        "GIT_COMMITTER_NAME": "a",
        "GIT_COMMITTER_EMAIL": "a@example.org",
        "GIT_COMMITTER_DATE": "2026-12-26T23:30:05+02:00",
    }
    subprocess.run(  # noqa: S603  # fixed arguments
        ["git", "-C", str(folder), *call],  # noqa: S607  # git from PATH
        env={"PATH": os.environ["PATH"], "HOME": str(folder), **names},
        check=True,
        capture_output=True,
    )


def _repository(folder: Path, files: dict[str, bytes]) -> Path:
    """Make a repository with one commit.

    Returns:
        Path: Its folder.
    """
    for name, data in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(data)
    _git(folder, "init", "-q")
    _git(folder, "add", "-A")
    _git(folder, "commit", "-q", "-m", "One")
    return folder


@pytest.fixture(scope="module")
def checkout(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Give the planted repository; no test changes it.

    Returns:
        Path: Its folder.
    """
    return _repository(tmp_path_factory.mktemp("checkout"), FILES)


@pytest.fixture
def packages(checkout: Path, tmp_path: Path) -> tuple[Path, Path]:
    """Give the planted repository and an empty folder for its packages.

    Returns:
        tuple[Path, Path]: The two folders.
    """
    return checkout, tmp_path


def _record(members: Members) -> bytes:
    """Write the right ``RECORD`` of a wheel.

    Returns:
        bytes: The file.
    """
    lines = [
        f"{name},sha256={base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode()[:-1]}"
        f",{len(data)}\n"
        for name, data in dict(members).items()
        if not name.endswith("/")
    ]
    return ("".join(lines) + f"{INFO}/RECORD,,\n").encode()


def _zip(members: Members, link: str = "", record: bytes | None = None) -> bytes:
    """Write a wheel, with the ``RECORD`` that fits unless another one is given.

    Args:
        members (Members): Its members but for ``RECORD``.
        link (str): The member that is written as a link.
        record (bytes | None): Another ``RECORD``.

    Returns:
        bytes: The file.
    """
    out = io.BytesIO()
    every = [*members, (f"{INFO}/RECORD", _record(members) if record is None else record)]
    with zipfile.ZipFile(out, "w") as archive, warnings.catch_warnings():
        warnings.simplefilter("ignore")  # a double name is planted on purpose
        for name, data in every:
            info = zipfile.ZipInfo(name)
            info.create_version = 63
            form = 0o120777 if name == link else 0o040755 if name.endswith("/") else 0o100644
            info.external_attr = form << 16
            info.compress_type = zipfile.ZIP_STORED if name.endswith("/") else zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
        places = [one.header_offset for one in archive.infolist()]
    made = bytearray(out.getvalue())
    table = int(struct.unpack("<I", made[-6:-2])[0])
    for place in places:  # the library sets the flag for a name in UTF-8 only where it needs it
        made[place + 7] |= 8
        made[table + 9] |= 8
        table += 46 + struct.unpack("<H", made[table + 28 : table + 30])[0]
    return bytes(made)


def _summed(block: bytes) -> bytes:
    """Give a header of a tar file its right checksum.

    Returns:
        bytes: The header.
    """
    plain = block[:148] + b" " * 8 + block[156:]
    return plain[:148] + b"%06o\0 " % sum(plain) + plain[156:]


def _header(info: tarfile.TarInfo) -> bytes:
    """Write a header as uv does, which gives the numbers of a device to every member.

    Returns:
        bytes: The header.
    """
    block = info.tobuf(tarfile.USTAR_FORMAT, "utf-8", "surrogateescape")
    return _summed(block[:329] + b"0000000\0" * 2 + block[345:])


def _pax(body: bytes, number: int = 0) -> bytes:
    """Write an extended header by hand.

    Returns:
        bytes: Its own header and its body, in whole blocks.
    """
    info = tarfile.TarInfo(f"PaxHeaders/{number}")
    info.type, info.size = tarfile.XHDTYPE, len(body)
    return _header(info) + body + bytes(-len(body) % 512)


def _record_of(key: str, value: str) -> bytes:
    """Write one field of an extended header.

    Returns:
        bytes: The field with the smallest length that counts its own digits.
    """
    text = f" {key}={value}\n".encode()
    size = next(one for one in range(len(text), 2000) if one == len(text) + len(str(one)))
    return str(size).encode() + text


def _tar(members: Members, link: str = "", behind: bytes = b"") -> bytes:
    """Write an sdist.

    Args:
        members (Members): Its members.
        link (str): The member that is written as a link.
        behind (bytes): What follows the archive inside the gzip stream.

    Returns:
        bytes: The file.
    """
    out = b""
    for number, (name, data) in enumerate(members):
        info = tarfile.TarInfo(name)
        if name == link:
            info.type, info.linkname, content = tarfile.SYMTYPE, "../secret", b""
        elif name.endswith("/"):
            info.type, info.mode, content = tarfile.DIRTYPE, 0o755, b""
        else:
            content = data
        info.size = len(content)
        out += _pax(_record_of("path", name) + _record_of("size", str(info.size)), number)
        out += _header(info) + content + bytes(-len(content) % 512)
    return _gzip(out + bytes(1024) + behind)


def _gzip(data: bytes) -> bytes:
    """Pack a tar file as uv does, without a time and a system.

    Returns:
        bytes: The one stream.
    """
    packed = gzip.compress(data, mtime=0)
    return packed[:8] + b"\0\xff" + packed[10:]


UNKNOWN: Final = ("(archive)", FORM)
WHEEL_FILE: Final = _zip(WHEEL_MEMBERS)
SDIST_FILE: Final = _tar(SDIST_MEMBERS)


def _changed(members: Members, name: str, data: bytes) -> Members:
    """Give one member another content.

    Returns:
        Members: The members.
    """
    assert name in dict(members)
    return [(one, data if one == name else old) for one, old in members]


def _without(members: Members, name: str) -> Members:
    """Take one member away.

    Returns:
        Members: The members.
    """
    assert name in dict(members)
    return [one for one in members if one[0] != name]


def _refused(
    checkout: Path, folder: Path, *, wheel: bytes = WHEEL_FILE, sdist: bytes = SDIST_FILE
) -> list[tuple[str, str]]:
    """Compare two files with the planted commit.

    Returns:
        list[tuple[str, str]]: Path and reason of each finding.
    """
    (folder / WHEEL_NAME).write_bytes(wheel)
    (folder / SDIST_NAME).write_bytes(sdist)
    results = compare_folder(folder, approved(checkout, "HEAD", development=False))
    found = [(one.path, one.reason) for result in results.values() for one in result.findings]
    return found + [UNKNOWN for result in results.values() if not result.exact]


def test_right_packages_pass_and_the_output_counts_them(
    checkout: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _refused(checkout, tmp_path) == []
    assert main([str(tmp_path)], checkout) == 0
    lines = capsys.readouterr().out.splitlines()
    names = ("METADATA", "WHEEL", "RECORD", "entry_points.txt")
    wheel_made = ", ".join(f"{INFO}/{name}" for name in names)
    sdist_made = f"{TOP}/PKG-INFO, {TOP}/pyproject.toml"
    assert lines[0].endswith("version 2.0.0a1 (rule: version of the commit)")
    assert lines[1:] == [
        "1 files of the module are left out by source-exclude",
        f"{WHEEL_NAME}: 4 files equal those of the commit; generated: {wheel_made}",
        f"{SDIST_NAME}: 6 files equal those of the commit; generated: {sdist_made}",
        "0 findings, 0 archives in an unknown form",
    ]


FOREIGN: Final = "is no file of the commit that belongs here, and no known generated one"
OTHER: Final = "differs from the file of the commit"
ONE: Final = "spectrafit/part/one.py"
ALLOWS: Final = "the builder has a version that build-system does not allow"
LINES: Final = "it has not the four lines of a wheel of pure Python"
ODD: Final = "is a path that is not in its plain form"
ABSOLUTE: Final = "is an absolute path or one of another system"


@pytest.mark.parametrize(
    ("change", "path", "reason"),
    [
        pytest.param(lambda m, p: _changed(m, f"{p}{ONE}", b"B = 3\n"), ONE, OTHER, id="byte"),
        pytest.param(lambda m, p: _changed(m, f"{p}{ONE}", b""), ONE, OTHER, id="emptied"),
        pytest.param(
            lambda m, p: _changed(m, f"{p}spectrafit/py.typed", b"x"),
            *("spectrafit/py.typed", OTHER),
            id="filled",
        ),
        pytest.param(
            lambda m, p: [*m, (f"{p}spectrafit/two.py", b"")],
            *("spectrafit/two.py", FOREIGN),
            id="added",
        ),
        pytest.param(
            lambda m, p: [*m, (f"{p}spectrafit/run.log", b"x")],
            *("spectrafit/run.log", FOREIGN),
            id="log",
        ),
        pytest.param(
            lambda m, p: [*m, (f"{p}spectrafit/part/README.md", b"about the part\n")],
            *("spectrafit/part/README.md", FOREIGN),
            id="excluded",
        ),
        pytest.param(lambda m, p: _without(m, f"{p}{ONE}"), ONE, "is missing", id="missing"),
        pytest.param(
            lambda m, p: [*m, (f"{p}{ONE}", b"B = 2\n")],
            *(ONE, "stands in the archive twice"),
            id="double",
        ),
        pytest.param(
            lambda m, p: [*m, (f"{p}spectrafit/empty/", b"")],
            *("spectrafit/empty", "is a folder that no file of the package needs"),
            id="folder",
        ),
        pytest.param(
            lambda m, p: [*m, (f"{p}spectrafit/../x.py", b"")],
            *("spectrafit/../x.py", ODD),
            id="upwards",
        ),
        pytest.param(
            lambda m, p: [*m, (f"{p}spectrafit//x.py", b"")],
            *("spectrafit//x.py", ODD),
            id="two-slashes",
        ),
        pytest.param(
            lambda m, p: [*m, (f"{p}spectrafit\\x.py", b"")],
            *("spectrafit\\x.py", ABSOLUTE),
            id="backslash",
        ),
    ],
)
def test_a_planted_fault_is_the_one_finding_in_either_archive(
    checkout: Path,
    tmp_path: Path,
    change: Callable[[Members, str], Members],
    path: str,
    reason: str,
) -> None:
    prefix = f"{TOP}/src/"
    wheel = _refused(checkout, tmp_path, wheel=_zip(change(WHEEL_MEMBERS, "")))
    assert [(name.removesuffix("/"), why) for name, why in wheel] == [(path, reason)]
    sdist = _refused(checkout, tmp_path, sdist=_tar(change(SDIST_MEMBERS, prefix)))
    assert [(name.removesuffix("/"), why) for name, why in sdist] == [(prefix + path, reason)]


@pytest.mark.parametrize("name", ["/etc/x", "C:/x"])
def test_an_absolute_path_is_refused(checkout: Path, tmp_path: Path, name: str) -> None:
    wheel, sdist = _zip([*WHEEL_MEMBERS, (name, b"")]), _tar([*SDIST_MEMBERS, (name, b"")])
    assert _refused(checkout, tmp_path, wheel=wheel, sdist=sdist) == [(name, ABSOLUTE)] * 2


def test_a_link_is_refused_even_in_the_place_of_a_file(
    checkout: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inside = f"{TOP}/src/{ONE}"
    wheel, sdist = _zip(WHEEL_MEMBERS, link=ONE), _tar(SDIST_MEMBERS, link=inside)
    found = _refused(checkout, tmp_path, wheel=wheel, sdist=sdist)
    assert [one for one in found if one[0] != f"{INFO}/RECORD"] == [
        (ONE, "is a link"),
        (inside, "is a link"),
        *[UNKNOWN] * 2,
    ]
    assert main([str(tmp_path)], checkout) == 1
    assert "is a link" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        (b"Text.", b"Texts.", "the description is not the readme of the commit"),
        (b"Text.\n", b"Text.\n\n", "the description is not the readme of the commit"),
        (b"2.0.0a1", b"2.0.0a2", "the field Version differs from pyproject.toml"),
        (
            b"num-py[a]>=2,",
            b"num-py[a]>=2, ",
            "the field Requires-Dist differs from pyproject.toml",
        ),
        (b" ; extra == 'pdf'", b"", "the field Requires-Dist differs from pyproject.toml"),
        (b"Provides-Extra: pdf\n", b"", "the field Provides-Extra differs from pyproject.toml"),
        (
            b"Name: SpectraFit\n",
            b"Name: SpectraFit\nName: SpectraFit\n",
            "the field Name differs from pyproject.toml",
        ),
        (b"Summary: Fits.", b"Summary: Fits.\r", "the field Summary differs from pyproject.toml"),
        (
            b"Requires-Python",
            b"Project-URL: secret, https://example.org\nRequires-Python",
            "it has a field that pyproject.toml does not give",
        ),
        (b"\nAuthor:", b"\n folded\nAuthor:", "it has a field that pyproject.toml does not give"),
    ],
    ids=[
        *("text", "line-end", "version", "bound", "marker", "extra", "double", "return"),
        *("unknown", "folded"),
    ],
)
def test_the_metadata_follow_from_the_commit(
    checkout: Path, tmp_path: Path, old: bytes, new: bytes, reason: str
) -> None:
    assert old in METADATA
    data = METADATA.replace(old, new, 1)
    wheel = _zip(_changed(WHEEL_MEMBERS, f"{INFO}/METADATA", data))
    sdist = _tar(_changed(SDIST_MEMBERS, f"{TOP}/PKG-INFO", data))
    assert _refused(checkout, tmp_path, wheel=wheel, sdist=sdist) == [
        (f"{INFO}/METADATA", reason),
        (f"{TOP}/PKG-INFO", reason),
    ]


def test_the_fields_of_the_metadata_stand_in_the_order_of_the_builder(
    checkout: Path, tmp_path: Path
) -> None:
    lines = METADATA.split(b"\n")
    lines[2], lines[3] = lines[3], lines[2]
    wheel = _zip(_changed(WHEEL_MEMBERS, f"{INFO}/METADATA", b"\n".join(lines)))
    assert _refused(checkout, tmp_path, wheel=wheel) == [
        (f"{INFO}/METADATA", "its fields stand in another order")
    ]


@pytest.mark.parametrize(
    ("change", "reasons"),
    [
        (lambda r: r.replace(b"part/one.py,sha256=", b"part/one.py,sha256=A"), "both"),
        (lambda r: r.replace(b",6\n", b",7\n", 1), "both"),
        (lambda r: r.split(b"\n", 1)[1], "absent"),
        (lambda r: r + b"spectrafit/two.py,,\n", "more"),
        (lambda r: r + r.split(b"\n", 1)[0] + b"\n", "more"),
    ],
    ids=["digest", "size", "short", "long", "double"],
)
def test_the_record_has_one_right_line_for_each_file(
    checkout: Path, tmp_path: Path, change: Callable[[bytes], bytes], reasons: str
) -> None:
    absent = (f"{INFO}/RECORD", "1 files of the wheel have no right line")
    more = (f"{INFO}/RECORD", "1 lines agree with no file of the wheel")
    wheel = _zip(WHEEL_MEMBERS, record=change(_record(WHEEL_MEMBERS)))
    wanted = {"both": [absent, more], "absent": [absent], "more": [more]}[reasons]
    assert _refused(checkout, tmp_path, wheel=wheel) == wanted


@pytest.mark.parametrize(
    ("version", "reason"),
    [
        ("0.13.12", ALLOWS),
        ("0.13.13", ""),
        ("0.13.14", ""),
        ("0.13.99", ""),
        ("0.13.100", LINES),
        ("0.13.19491224", LINES),
        ("0.14.0", ALLOWS),
    ],
)
def test_the_builder_has_a_version_that_the_project_allows(
    checkout: Path, tmp_path: Path, version: str, reason: str
) -> None:
    data = WHEEL.replace(b"0.13.17", version.encode())
    found = _refused(checkout, tmp_path, wheel=_zip(_changed(WHEEL_MEMBERS, f"{INFO}/WHEEL", data)))
    assert found == ([(f"{INFO}/WHEEL", reason)] if reason else [])


def test_a_pinned_builder_is_the_only_one_allowed(tmp_path: Path) -> None:
    root, folder = tmp_path / "checkout", tmp_path / "dist"
    root.mkdir()
    folder.mkdir()
    pin = (">=0.13.13,<0.14", "==0.13.16")
    _repository(root, {**FILES, "pyproject.toml": PROJECT.replace(*pin).encode()})
    members = _changed(SDIST_MEMBERS, f"{TOP}/pyproject.toml", NORMAL.replace(*pin).encode())
    sdist = _tar(_changed(members, f"{TOP}/pyproject.toml.orig", PROJECT.replace(*pin).encode()))
    right = WHEEL.replace(b"0.13.17", b"0.13.16")
    wheel = _zip(_changed(WHEEL_MEMBERS, f"{INFO}/WHEEL", right))
    assert _refused(root, folder, wheel=wheel, sdist=sdist) == []
    assert _refused(root, folder, sdist=sdist) == [(f"{INFO}/WHEEL", ALLOWS)]


@pytest.mark.parametrize(
    ("name", "swap", "reason"),
    [
        (
            "WHEEL",
            (b"Tag:", b"Note: x\nTag:"),
            LINES,
        ),
        ("entry_points.txt", (b"sf =", b"sg ="), "it differs from the scripts of pyproject.toml"),
        ("licenses/LICENSE", (b"L", b"l"), OTHER),
    ],
    ids=["wheel", "scripts", "licence"],
)
def test_the_other_files_beside_the_module_are_checked(
    checkout: Path, tmp_path: Path, name: str, swap: tuple[bytes, bytes], reason: str
) -> None:
    path = f"{INFO}/{name}"
    data = dict(WHEEL_MEMBERS)[path].replace(*swap, 1)
    wheel = _zip(_changed(WHEEL_MEMBERS, path, data))
    assert _refused(checkout, tmp_path, wheel=wheel) == [(path, reason)]


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        ("strict = true", "strict = 1", "its values differ from pyproject.toml of the commit"),
        ("strict = true", "strict = ", "it is no TOML file"),
        ("strict = true", "strict = true # x", "it holds a comment, and the builder writes none"),
        (
            "strict = true",
            "strict = true\n[tool.x]",
            "its values differ from pyproject.toml of the commit",
        ),
        ('"Fits."', '"Fits."\n# "', "it holds a comment, and the builder writes none"),
    ],
    ids=["kind", "broken", "comment", "table", "comment-with-a-quote"],
)
def test_the_rewritten_project_file_holds_the_same_values_and_no_comment(
    checkout: Path, tmp_path: Path, old: str, new: str, reason: str
) -> None:
    path = f"{TOP}/pyproject.toml"
    data = NORMAL.replace(old, new, 1).encode()
    sdist = _tar(_changed(SDIST_MEMBERS, path, data))
    assert _refused(checkout, tmp_path, sdist=sdist) == [(path, reason)]


def test_a_number_sign_inside_a_text_is_no_comment(tmp_path: Path) -> None:
    texts = 'a = "#"\nb = \'#\'\nc = """\n# \\""""\nd = \'\'\'#\'\'\'\n'
    root = tmp_path / "checkout"
    folder = tmp_path / "dist"
    folder.mkdir()
    root.mkdir()
    _repository(root, {**FILES, "pyproject.toml": (PROJECT + texts).encode()})
    members = _changed(SDIST_MEMBERS, f"{TOP}/pyproject.toml", (NORMAL + texts).encode())
    members = _changed(members, f"{TOP}/pyproject.toml.orig", (PROJECT + texts).encode())
    assert _refused(root, folder, sdist=_tar(members)) == []


def _with_a_gap(wheel: bytes) -> bytes:
    """Put bytes between the last member and the table of contents, and correct its place.

    Returns:
        bytes: A file that every usual program reads without a word.
    """
    start = int(struct.unpack("<I", wheel[-6:-2])[0])
    return wheel[:start] + b"note" + wheel[start:-6] + struct.pack("<I", start + 4) + wheel[-2:]


def _with_a_field(wheel: bytes) -> bytes:
    """Give the first entry of the table of contents an extra field, which no header announces.

    Returns:
        bytes: A file that every usual program reads without a word.
    """
    size, start = struct.unpack("<II", wheel[-10:-2])
    (name_size,) = struct.unpack("<H", wheel[start + 28 : start + 30])
    behind = start + 46 + name_size
    entry = wheel[start : start + 30] + struct.pack("<H", 8) + wheel[start + 32 : behind]
    end = wheel[-22:-10] + struct.pack("<II", size + 8, start) + wheel[-2:]
    return wheel[:start] + entry + b"\xfe\xca\4\0note" + wheel[behind:-22] + end


@pytest.mark.parametrize(
    "wheel",
    [
        pytest.param(_with_a_field(WHEEL_FILE), id="extra-field"),
        pytest.param(WHEEL_FILE[:-18] + b"note" + WHEEL_FILE[-14:], id="disk-numbers"),
        pytest.param(WHEEL_FILE + b"x", id="behind"),
        pytest.param(b"x" + WHEEL_FILE, id="in-front"),
        pytest.param(_with_a_gap(WHEEL_FILE), id="between"),
        pytest.param(WHEEL_FILE[:-2] + b"\1\0x", id="comment"),
        pytest.param(WHEEL_FILE[:100], id="cut"),
        pytest.param(b"", id="empty"),
    ],
)
def test_a_wheel_with_a_byte_of_no_member_is_refused(
    checkout: Path, tmp_path: Path, wheel: bytes
) -> None:
    ((path, _),) = _refused(checkout, tmp_path, wheel=wheel)
    assert path == "(archive)"


@pytest.mark.parametrize(
    "sdist",
    [
        pytest.param(SDIST_FILE + b"x", id="behind"),
        pytest.param(SDIST_FILE + gzip.compress(b"x"), id="second-stream"),
        pytest.param(_tar(SDIST_MEMBERS, behind=b"note"), id="behind-inside"),
        pytest.param(_tar(SDIST_MEMBERS, behind=gzip.decompress(SDIST_FILE)), id="second-archive"),
        pytest.param(
            SDIST_FILE[:3] + b"\x08" + SDIST_FILE[4:10] + b"n\0" + SDIST_FILE[10:], id="name"
        ),
        pytest.param(SDIST_FILE[:-9], id="cut"),
        pytest.param(b"", id="empty"),
    ],
)
def test_an_sdist_with_a_byte_of_no_member_is_refused(
    checkout: Path, tmp_path: Path, sdist: bytes
) -> None:
    ((path, _),) = _refused(checkout, tmp_path, sdist=sdist)
    assert path == "(archive)"


NOTE: Final = b"a foreign text"


def _places(start: int, header: bytes) -> list[int]:
    """List every byte of a header that does not say something about its member.

    Returns:
        list[int]: The places: all but the mode, the size, the checksum and the type.
    """
    kept = {*range(100, 108), *range(124, 136), *range(148, 157)}
    return [start + one for one in range(len(header)) if one not in kept]


def test_every_byte_of_the_headers_of_an_sdist_is_held(checkout: Path, tmp_path: Path) -> None:
    """Changes each free byte of both headers of one member, one after the other."""
    plain = gzip.decompress(SDIST_FILE)
    first = _places(0, plain[:512])
    second = _places(1024, plain[1024:1536])
    assert plain[1024:1036] == b"spectrafit-2"
    source = approved(checkout, "HEAD", development=False)
    for place in first + second:
        start = place // 512 * 512
        block = bytearray(plain[start : start + 512])
        block[place - start] = (block[place - start] + 1) % 128
        made = plain[:start] + _summed(bytes(block)) + plain[start + 512 :]
        (tmp_path / SDIST_NAME).write_bytes(_gzip(made))
        result = compare_folder(tmp_path, source)[SDIST_NAME]
        assert result.findings or not result.exact, place


@pytest.mark.parametrize(
    "place",
    [
        pytest.param(slice(40, 54), id="behind-the-name"),
        pytest.param(slice(158, 172), id="link"),
        pytest.param(slice(265, 279), id="owner"),
        pytest.param(slice(297, 311), id="group"),
        pytest.param(slice(329, 343), id="device"),
        pytest.param(slice(346, 360), id="behind-the-folder"),
        pytest.param(slice(498, 512), id="end"),
        pytest.param(slice(108, 122), id="numbers-of-the-owner"),
    ],
)
@pytest.mark.parametrize("start", [0, 1024], ids=["extended", "member"])
def test_a_text_in_a_header_of_an_sdist_ends_with_two(
    packages: tuple[Path, Path], capsys: pytest.CaptureFixture[str], start: int, place: slice
) -> None:
    checkout, folder = packages
    plain = gzip.decompress(SDIST_FILE)
    block = bytearray(plain[start : start + 512])
    block[place] = NOTE if place.start not in {108, 329} else b"0000001\x00000000"
    sdist = _gzip(plain[:start] + _summed(bytes(block)) + plain[start + 512 :])
    assert _refused(checkout, folder, sdist=sdist) == [UNKNOWN]
    assert main([str(folder)], checkout) == 2
    said = capsys.readouterr().out.splitlines()
    assert said[-2:] == [
        f"REFUSED {SDIST_NAME}: {FORM}",
        "0 findings, 1 archives in an unknown form",
    ]


def test_free_names_of_the_two_headers_of_a_member_are_refused(
    checkout: Path, tmp_path: Path
) -> None:
    """A usual program shows neither of them, since the path of the extended header counts."""
    plain = gzip.decompress(SDIST_FILE)
    for start in (0, 1024):
        block = NOTE.ljust(100, b"\0") + plain[start + 100 : start + 512]
        sdist = _gzip(plain[:start] + _summed(block) + plain[start + 512 :])
        assert _refused(checkout, tmp_path, sdist=sdist) == [UNKNOWN]


@pytest.mark.parametrize(
    ("body", "exact"),
    [
        (b"", False),
        (b"12 path=abc\n12 path=abc\n9 size=0\n", False),
        (b"12 path=abc\n9 size=0\n\0note", False),
        (b"9 size=0\n12 path=abc\n", False),
        (b"12 path=abc\n9 size=0\n", True),
    ],
    ids=["no-field", "twice", "behind", "order", "right"],
)
def test_an_extended_header_holds_its_fields_and_nothing_else(body: bytes, *, exact: bool) -> None:
    plain = _pax(body) + _header(tarfile.TarInfo("abc")) + bytes(1024)
    assert read_archive("x.tar.gz", _gzip(plain)).exact is exact


@pytest.mark.parametrize(
    ("mode", "exact"), [(0o644, True), (0o755, True), (0o600, False), (0o4755, False)]
)
def test_a_file_has_one_of_two_modes(mode: int, *, exact: bool) -> None:
    info = tarfile.TarInfo("abc")
    info.mode = mode
    plain = _pax(b"12 path=abc\n9 size=0\n") + _header(info) + bytes(1024)
    assert read_archive("x.tar.gz", _gzip(plain)).exact is exact


@pytest.mark.parametrize("length", [87, 88, 89, 90, 91, 92, 984, 985, 986, 987, 988])
def test_the_length_of_a_field_counts_its_own_digits(length: int) -> None:
    """At 99 and 999 one more digit is needed for the digits themselves."""
    path = "a" * length
    info = tarfile.TarInfo(path[:100])
    plain = _pax(_record_of("path", path) + _record_of("size", "0")) + _header(info) + bytes(1024)
    archive = read_archive("x.tar.gz", _gzip(plain))
    assert [one.name for one in archive.entries] == [path]
    assert archive.exact


def test_very_many_extended_headers_are_a_finding_and_no_crash() -> None:
    with pytest.raises(ArchiveError):
        read_archive("x.tar.gz", _gzip(_pax(b"") * 5000))


def _first_places(wheel: bytes) -> list[int]:
    """List the bytes of the first header and of the first entry of the table of a wheel.

    Returns:
        list[int]: The places, without those of the name.
    """
    (table,) = struct.unpack("<I", wheel[-6:-2])
    return [*range(30), *range(table, table + 46), *range(len(wheel) - 22, len(wheel))]


@pytest.mark.parametrize("place", _first_places(WHEEL_FILE))
def test_every_byte_of_the_headers_of_a_wheel_is_held(
    checkout: Path, tmp_path: Path, place: int
) -> None:
    data = bytearray(WHEEL_FILE)
    data[place] ^= 1
    assert _refused(checkout, tmp_path, wheel=bytes(data))


@pytest.mark.parametrize("place", range(10))
def test_every_byte_of_the_gzip_header_is_held(checkout: Path, tmp_path: Path, place: int) -> None:
    data = bytearray(SDIST_FILE)
    data[place] ^= 1
    assert _refused(checkout, tmp_path, sdist=bytes(data))


@pytest.mark.parametrize("zeros", [512, 1023, 1025, 1536, 1 << 20])
def test_two_blocks_of_zeros_end_an_sdist(checkout: Path, tmp_path: Path, zeros: int) -> None:
    plain = gzip.decompress(SDIST_FILE)[:-1024] + bytes(zeros)
    assert _refused(checkout, tmp_path, sdist=_gzip(plain)) == [UNKNOWN]


def test_bytes_that_are_no_text_do_not_pass_as_the_sign_for_them(tmp_path: Path) -> None:
    root, folder = tmp_path / "checkout", tmp_path / "dist"
    root.mkdir()
    folder.mkdir()
    mark = "\ufffd".encode()
    project, normal = (one.encode().replace(b"Fits", mark) for one in (PROJECT, NORMAL))
    _repository(root, {**FILES, "pyproject.toml": project})
    members = _changed(SDIST_MEMBERS, f"{TOP}/pyproject.toml", normal)
    members = _changed(members, f"{TOP}/pyproject.toml.orig", project)
    right = _changed(members, f"{TOP}/PKG-INFO", METADATA.replace(b"Fits", mark))
    wrong = _changed(members, f"{TOP}/PKG-INFO", METADATA.replace(b"Fits", b"\xff"))
    wheel = _zip(_changed(WHEEL_MEMBERS, f"{INFO}/METADATA", METADATA.replace(b"Fits", mark)))
    assert _refused(root, folder, wheel=wheel, sdist=_tar(right)) == []
    assert _refused(root, folder, wheel=wheel, sdist=_tar(wrong)) == [
        (f"{TOP}/PKG-INFO", "the field Summary differs from pyproject.toml")
    ]


def test_a_file_name_that_is_no_text_is_not_taken_for_another(tmp_path: Path) -> None:
    name = os.fsdecode(b"src/spectrafit/\xff.py")
    _repository(tmp_path, {**FILES, name: b""})
    module = approved(tmp_path, "HEAD", development=False).module
    assert name.removeprefix("src/") in module
    assert "spectrafit/\ufffd.py" not in module


@given(place=st.integers(0, max(len(WHEEL_FILE), len(SDIST_FILE)) - 1), flip=st.integers(1, 255))
def test_no_changed_byte_of_an_archive_stops_the_program(
    checkout: Path, tmp_path_factory: pytest.TempPathFactory, place: int, flip: int
) -> None:
    """A damaged archive is a finding, unless a usual program still reads the same out of it."""

    def damaged(data: bytes) -> bytes:
        at = place % len(data)
        return data[:at] + bytes([data[at] ^ flip]) + data[at + 1 :]

    wheel, sdist = damaged(WHEEL_FILE), damaged(SDIST_FILE)
    folder = tmp_path_factory.mktemp("dist")
    if not _refused(checkout, folder, wheel=wheel):
        with zipfile.ZipFile(io.BytesIO(wheel)) as archive:
            read = [(one, archive.read(one)) for one in archive.namelist()]
        assert read == [*WHEEL_MEMBERS, (f"{INFO}/RECORD", _record(WHEEL_MEMBERS))]
    if not _refused(checkout, folder, sdist=sdist):
        assert gzip.decompress(sdist) == gzip.decompress(SDIST_FILE)
        assert sdist[:10] == SDIST_FILE[:10]


def test_other_files_in_the_folder_and_a_missing_archive_are_refused(
    checkout: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / ".gitignore").write_bytes(b"*")
    (tmp_path / WHEEL_NAME).write_bytes(WHEEL_FILE)
    (tmp_path / "run.log").write_bytes(b"x")
    assert main([str(tmp_path)], checkout) == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[-3:] == [
        "REFUSED run.log: (archive): is neither the wheel nor the sdist of version 2.0.0a1",
        f"REFUSED {SDIST_NAME}: (archive): is missing",
        "2 findings, 0 archives in an unknown form",
    ]
    (tmp_path / ".gitignore").write_bytes(b"* # a note")
    assert main([str(tmp_path)], checkout) == 1
    assert capsys.readouterr().out.splitlines()[-1].startswith("3 findings,")


def test_a_name_with_a_line_end_stays_on_one_line(
    checkout: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _refused(checkout, tmp_path, sdist=_tar([*SDIST_MEMBERS, ("a\n::error::b", b"")]))
    assert main([str(tmp_path)], checkout) == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[-2].startswith(f"REFUSED {SDIST_NAME}: 'a\\n::error::b': ")


def test_the_content_comes_from_the_commit_and_a_changed_checkout_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root, folder = tmp_path / "checkout", tmp_path / "dist"
    root.mkdir()
    folder.mkdir()
    _repository(root, FILES)
    (root / "src/spectrafit/part/one.py").write_bytes(b"B = 3\n")
    assert _refused(root, folder) == []
    assert main([str(folder)], root) == 1
    assert capsys.readouterr().out.splitlines()[-2:] == [
        "REFUSED checkout: src/spectrafit/part/one.py: differs from the commit",
        "1 findings, 0 archives in an unknown form",
    ]
    _git(root, "update-index", "--assume-unchanged", "src/spectrafit/part/one.py")
    (root / "notes.md").unlink()
    assert main([str(folder)], root) == 1
    assert capsys.readouterr().out.splitlines()[-3:] == [
        "REFUSED checkout: notes.md: differs from the commit",
        "REFUSED checkout: src/spectrafit/part/one.py: differs from the commit",
        "2 findings, 0 archives in an unknown form",
    ]
    wheel = _zip(_changed(WHEEL_MEMBERS, ONE, b"B = 3\n"))
    assert _refused(root, folder, wheel=wheel) == [(ONE, OTHER)]


@pytest.mark.parametrize(
    "arguments",
    [["--commit", "0" * 40, "."], ["--commit", "--all", "."], [], ["--commit", "HEAD", "gone"]],
    ids=["unknown", "option", "nothing", "no-folder"],
)
def test_misuse_and_an_unknown_commit_end_with_two(
    checkout: Path, arguments: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(arguments, checkout) == 2
    assert capsys.readouterr().err


@pytest.mark.parametrize(
    ("old", "new", "said"),
    [
        ('readme = "README.md"', 'readme = "README.md"\nkeywords = ["x"]', "project.keywords"),
        ('module-root = "src"', 'module-root = "src"\ndata = { data = "x" }', "build.*data"),
        ('build-backend = "uv_build"', 'build-backend = "other"', "build-system"),
        ('readme = "README.md"', 'readme = "GONE.md"', "GONE.md: no regular file"),
        ("<3,>=2,!=2.5", ">=2 ; python_version > '3'", "the requirement"),
        ("<3,>=2,!=2.5", ">= 2", "the requirement"),
        ("<3,>=2,!=2.5", "==2.*", "the requirement"),
        ("<3,>=2,!=2.5", "==2x", "the requirement"),
    ],
    ids=["project", "build", "backend", "readme", "marker", "space", "star", "version"],
)
def test_a_rule_that_is_not_understood_stops_the_comparison(
    tmp_path: Path, old: str, new: str, said: str
) -> None:
    assert old in PROJECT
    _repository(tmp_path, {**FILES, "pyproject.toml": PROJECT.replace(old, new, 1).encode()})
    with pytest.raises(CompareError, match=said):
        approved(tmp_path, "HEAD", development=False)


def test_a_link_in_the_commit_stops_the_comparison(tmp_path: Path) -> None:
    (tmp_path / "src/spectrafit").mkdir(parents=True)
    (tmp_path / "src/spectrafit/link.py").symlink_to("../../notes.md")
    _repository(tmp_path, FILES)
    with pytest.raises(CompareError, match=r"link\.py: no regular file"):
        approved(tmp_path, "HEAD", development=False)


def test_a_link_outside_the_package_is_compared_by_its_goal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root, folder = tmp_path / "checkout", tmp_path / "dist"
    root.mkdir()
    folder.mkdir()
    (root / "link").symlink_to("notes.md")
    _repository(root, FILES)
    assert _refused(root, folder) == []
    assert main([str(folder)], root) == 0
    (root / "link").unlink()
    (root / "link").symlink_to("LICENSE")
    assert main([str(folder)], root) == 1
    assert "REFUSED checkout: link: differs from the commit" in capsys.readouterr().out


def _build(root: Path, folder: Path) -> None:
    """Let uv build both packages."""
    uv = shutil.which("uv")
    assert uv is not None, "uv is required to build the packages"
    subprocess.run(  # noqa: S603  # fixed arguments
        [uv, "build", "--quiet", "--out-dir", str(folder), str(root)],
        check=True,
        capture_output=True,
    )


def test_the_packages_of_the_real_builder_pass(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """With paths of 98 to 107 bytes, of which a header holds 100, one beyond ASCII, a program."""
    root = tmp_path / "checkout"
    program = root / "src/spectrafit/run.py"
    program.parent.mkdir(parents=True)
    program.touch()
    program.chmod(0o755)
    folder = f"src/spectrafit/{'d' * 55}"
    long = {f"{folder}/{'n' * length}.py": b"C = 3\n" for length in (*range(5, 15), 90)}
    odd = {"src/spectrafit/\u00e4.py": b"", f"src/spectrafit/{'n' * 68}/e/f.py": b"D = 4\n" * 999}
    _repository(root, {**FILES, **long, **odd, "src/spectrafit/run.py": b"R = 1\n"})
    _build(root, tmp_path / "dist")
    assert main([str(tmp_path / "dist")], root) == 0, capsys.readouterr().out


def test_a_development_build_passes_only_with_its_option_and_its_version(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The version comes from the time of the commit, and only that value may differ."""
    root, folder = tmp_path / "checkout", tmp_path / "dist"
    root.mkdir()
    _repository(root, FILES)
    project = root / "pyproject.toml"
    changed = PROJECT.replace("2.0.0a1", DEVELOPMENT, 1)
    project.write_text(changed, encoding="utf-8")
    _build(root, folder)
    assert main(["--development", str(folder)], root) == 0, capsys.readouterr().out
    assert f"version {DEVELOPMENT} (rule: development version" in capsys.readouterr().out
    assert main([str(folder)], root) == 1
    said = capsys.readouterr().out
    assert "REFUSED checkout: pyproject.toml: differs from the commit" in said
    assert f"REFUSED {SDIST_NAME}: (archive): is missing" in said
    project.write_text(changed.replace("strict = true", "strict = false"), encoding="utf-8")
    assert main(["--development", str(folder)], root) == 1
    shutil.rmtree(folder)
    _build(root, folder)
    project.write_text(changed, encoding="utf-8")
    assert main(["--development", str(folder)], root) == 1
    said = capsys.readouterr().out
    assert "pyproject.toml.orig: differs from the file of the commit" in said
    assert "pyproject.toml: its values differ from pyproject.toml of the commit" in said
