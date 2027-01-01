"""Exact renderings, tables and bundle of one small report.

The files in ``tests/golden/report`` were written once from `pinned_report` and read through
by hand against the rules of `spectrafit.report.renderers` and `spectrafit.report.tables`; a
test fails on the first changed byte, so a changed layout is a visible decision.
"""

import hashlib
import platform
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import override

import pytest
from pydantic import BaseModel
from tests.report_fit import pinned_report

from spectrafit.report import bundle as bundle_module
from spectrafit.report.bundle import (
    CHECKSUMS_NAME,
    Environment,
    lockfile_text,
    verify_bundle,
    write_bundle,
)
from spectrafit.report.model import Report, ReportError, ReportWriteError
from spectrafit.report.renderers import render_html, render_json, render_markdown, render_notebook
from spectrafit.report.tables import _write, parameters_csv, report_xlsx, statistics_csv

GOLDEN = Path(__file__).parent / "golden" / "report"
VERSIONS = {
    "spectrafit": "2.0.0a1",
    "spectrafit-core": "0.9.1",
    "numpy": "2.4.0",
    "pydantic": "2.13.0",
}
BUNDLE_FILES = {
    "report.md": "pinned.md.golden",
    "report.html": "pinned.html.golden",
    "report.ipynb": "pinned.ipynb.golden",
    "report.json": "pinned.json.golden",
    "parameters.csv": "parameters.csv.golden",
    "statistics.csv": "statistics.csv.golden",
    "provenance.json": "provenance.json.golden",
    "environment.lock": "environment.lock.golden",
    CHECKSUMS_NAME: "checksums.sha256.golden",
}
BINARY_FILES = ("report.xlsx",)
"""Bundle files pinned by their line in ``checksums.sha256.golden``, not by a text golden."""


class _Distribution(BaseModel):
    """A stand-in for an installed distribution: only what the lockfile reads."""

    name: str
    version: str
    record: str | None = "pkg/__init__.py,sha256=abc,3\n"

    def read_text(self, filename: str) -> str | None:
        return self.record if filename == "RECORD" else None


def _golden(name: str) -> str:
    return (GOLDEN / name).read_bytes().decode("utf-8")


def _installed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the installed software by a fixed set, so a bundle is the same everywhere."""

    def version(name: str) -> str:
        return VERSIONS[name]

    def distributions() -> list[_Distribution]:
        return [
            _Distribution(name="Zeta_Pkg", version="1.0"),
            _Distribution(name="Alpha.Beta", version="2.1"),
            _Distribution(name="alpha-beta", version="2.1"),
            _Distribution(name="ALPHA__BETA", version="2.0"),
            _Distribution(name="Foo-.-Bar", version="3"),
        ]

    monkeypatch.setattr(bundle_module, "package_version", version)
    monkeypatch.setattr(platform, "python_version", lambda: "3.13.0")
    monkeypatch.setattr(platform, "platform", lambda: "TestOS-1.0-x86_64")
    monkeypatch.setattr(metadata, "distributions", distributions)


@pytest.mark.parametrize(
    ("render", "name"),
    [
        (render_markdown, "pinned.md.golden"),
        (render_html, "pinned.html.golden"),
        (render_notebook, "pinned.ipynb.golden"),
        (render_json, "pinned.json.golden"),
    ],
)
def test_each_rendering_of_the_pinned_report_is_exact(
    render: Callable[[Report], str], name: str
) -> None:
    assert render(pinned_report()) == _golden(name)


def test_a_warning_is_a_table_in_markdown() -> None:
    assert render_markdown(pinned_report(warning=True)) == _golden("warned.md.golden")


def test_the_csv_tables_of_the_pinned_report_are_exact() -> None:
    assert parameters_csv(pinned_report()) == _golden("parameters.csv.golden")
    assert statistics_csv(pinned_report()) == _golden("statistics.csv.golden")
    assert statistics_csv(pinned_report(warning=True)) == _golden("warned.statistics.csv.golden")


def test_a_cell_with_a_line_break_keeps_it_inside_quotes() -> None:
    assert _write(("a", "b"), [("x\r\ny", "z")]) == 'a,b\n"x\r\ny",z\n'


_KEPT = hashlib.sha256(b"pkg/__init__.py,sha256=abc\n").hexdigest()


def test_the_lockfile_is_exact_for_a_fixed_set_of_distributions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _installed(monkeypatch)
    names = ("alpha-beta==2.0", "alpha-beta==2.1", "foo-bar==3", "zeta-pkg==1.0")
    assert lockfile_text() == "".join(f"{name} record-sha256:{_KEPT}\n" for name in names)


def test_the_record_digest_keeps_only_the_files_of_the_wheel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = (
        "pkg/b.py,sha256=bbb,2\n"
        "pkg/a.py,sha256=aaa,1\n"
        "pkg/a.py,sha256=aaa\n"
        "pkg/__pycache__/a.cpython-313.pyc,sha256=ccc,9\n"
        "../../../bin/tool,sha256=ddd,40\n"
        "pkg-1.0.dist-info/INSTALLER,sha256=eee,2\n"
        "pkg-1.0.dist-info/REQUESTED,sha256=fff,0\n"
        "pkg-1.0.dist-info/direct_url.json,sha256=ggg,9\n"
        "pkg-1.0.dist-info/RECORD,,\n"
        "pkg-1.0.dist-info/METADATA,sha256=hhh,7\n"
        "pkg/INSTALLER,sha256=iii,1\n"
        "pkg/empty.py,,\n"
        "pkg/short.py\n"
    )
    kept = (
        "pkg-1.0.dist-info/METADATA,sha256=hhh\n"
        "pkg/INSTALLER,sha256=iii\n"
        "pkg/a.py,sha256=aaa\n"
        "pkg/a.py,sha256=aaa\n"
        "pkg/b.py,sha256=bbb\n"
    )

    def distributions() -> list[_Distribution]:
        return [_Distribution(name="pkg", version="1.0", record=record)]

    monkeypatch.setattr(metadata, "distributions", distributions)
    digest = hashlib.sha256(kept.encode()).hexdigest()
    assert lockfile_text() == f"pkg==1.0 record-sha256:{digest}\n"


@pytest.mark.parametrize("record", [None, "", "pkg-1.0.dist-info/RECORD,,\npkg/x.pyc,sha256=a,1\n"])
def test_a_distribution_without_hashed_files_is_refused(
    monkeypatch: pytest.MonkeyPatch, record: str | None
) -> None:
    def distributions() -> list[_Distribution]:
        return [_Distribution(name="Odd_Pkg", version="1", record=record)]

    monkeypatch.setattr(metadata, "distributions", distributions)
    with pytest.raises(ReportError) as refused:
        lockfile_text()
    assert str(refused.value) == (
        "the distribution 'Odd_Pkg' has no RECORD with hashed files. "
        "Next step: reinstall it with uv or pip, then build the report again."
    )


class _Undecodable(_Distribution):
    """A distribution whose RECORD bytes are not UTF-8, as `Distribution.read_text` reports."""

    @override
    def read_text(self, filename: str) -> str | None:
        if filename == "RECORD":
            return b"pkg/a.py,sha256=\xff,1\n".decode("utf-8")
        return None


@pytest.mark.parametrize(
    "distribution",
    [
        _Distribution(name="Odd_Pkg", version="1", record="pkg/a.py,sha256=" + "x" * 131072 + "\n"),
        _Undecodable(name="Odd_Pkg", version="1"),
        _Distribution(
            name="Odd_Pkg",
            version="1",
            record='pkg/a.py,sha256=abc,1\n"pkg/b.py,sha256=def,2\npkg/c.py,sha256=ghi,3\n',
        ),
    ],
    ids=["field-over-limit", "not-utf-8", "unbalanced-quote"],
)
def test_a_damaged_record_is_a_report_error_with_a_next_step(
    monkeypatch: pytest.MonkeyPatch, distribution: _Distribution
) -> None:
    def distributions() -> list[_Distribution]:
        return [distribution]

    monkeypatch.setattr(metadata, "distributions", distributions)
    with pytest.raises(ReportError) as refused:
        lockfile_text()
    assert str(refused.value) == (
        "the RECORD of the distribution 'Odd_Pkg' cannot be read. "
        "Next step: reinstall it with uv or pip, then build the report again."
    )


def test_the_environment_reads_the_four_packages_and_the_platform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _installed(monkeypatch)
    assert bundle_module._environment() == Environment(  # noqa: SLF001  # the unit under test
        python="3.13.0",
        platform="TestOS-1.0-x86_64",
        spectrafit="2.0.0a1",
        spectrafit_core="0.9.1",
        numpy="2.4.0",
        pydantic="2.13.0",
    )


def test_the_pinned_bundle_has_exactly_these_files_and_bytes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _installed(monkeypatch)
    written = write_bundle(pinned_report(), tmp_path / "deep" / "er" / "out")
    assert sorted(path.name for path in written.directory.iterdir()) == sorted(
        (*BUNDLE_FILES, *BINARY_FILES)
    )
    for name, golden in BUNDLE_FILES.items():
        assert (written.directory / name).read_bytes() == _golden(golden).encode("utf-8"), name
    assert (written.directory / "report.xlsx").read_bytes() == report_xlsx(pinned_report())
    listing = _golden("checksums.sha256.golden")
    assert "".join(f"{file.sha256}  {file.path}\n" for file in written.files) == listing
    assert [file.path for file in written.files] == sorted(
        (BUNDLE_FILES.keys() - {CHECKSUMS_NAME}) | set(BINARY_FILES)
    )
    assert verify_bundle(written.directory) == ()


def test_the_checksum_list_is_read_as_utf8(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "é.txt").write_text("x", encoding="utf-8")
    listing = tmp_path / CHECKSUMS_NAME
    digest = "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881"
    listing.write_bytes(f"{digest}  é.txt\n".encode())
    seen: list[str | None] = []
    original = Path.read_text

    def spy(self: Path, encoding: str | None = None) -> str:
        seen.append(encoding)
        return original(self, encoding=encoding)

    monkeypatch.setattr(Path, "read_text", spy)
    assert verify_bundle(tmp_path) == ()
    assert set(seen) <= {"utf-8"}  # no read in the encoding of the locale


def test_the_refusals_of_the_bundle_have_exact_messages(tmp_path: Path) -> None:
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    (occupied / "keep.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(ReportWriteError) as refused:
        write_bundle(pinned_report(), occupied)
    assert str(refused.value) == (
        "the bundle directory exists and is not empty. Next step: give a new or empty directory."
    )
    with pytest.raises(ReportError) as missing:
        verify_bundle(tmp_path / "occupied")
    assert str(missing.value) == (
        "the bundle has no checksums.sha256. Next step: check the directory is a report bundle."
    )
    (occupied / CHECKSUMS_NAME).write_text("not a checksum\n", encoding="utf-8")
    with pytest.raises(ReportError) as damaged:
        verify_bundle(occupied)
    assert str(damaged.value) == (
        "a line of checksums.sha256 is not a checksum and a relative path: 'not a checksum'. "
        "Next step: write the list again with write_bundle."
    )
    for drive in ("C:x", "c:/x"):
        line = "ab" * 32 + f"  {drive}"
        (occupied / CHECKSUMS_NAME).write_text(line + "\n", encoding="utf-8")
        with pytest.raises(ReportError) as escaped:
            verify_bundle(occupied)
        assert str(escaped.value) == (
            f"a line of checksums.sha256 is not a checksum and a relative path: '{line}'. "
            "Next step: write the list again with write_bundle."
        )
