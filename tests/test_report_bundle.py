"""The report bundle: checksums, provenance and lockfile that verify."""

import base64
import errno
import hashlib
import html.parser
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import override

import pytest
from tests.report_fit import AMPLITUDE, UNITS, gaussian_fit, pinned_report
from tests.test_report_tables import _read_xlsx

from spectrafit.model.background import StaticSubtraction
from spectrafit.report.build import build_report
from spectrafit.report.bundle import (
    CHECKSUMS_NAME,
    ProvenanceFile,
    lockfile_text,
    verify_bundle,
    write_bundle,
)
from spectrafit.report.model import Door, Report, ReportError, ReportWriteError
from spectrafit.report.renderers import render_html, render_json, render_markdown, render_notebook
from spectrafit.report.tables import report_xlsx
from spectrafit.show.builders import fit_figure, qq_figure
from spectrafit.show.mpl import render
from spectrafit.show.spec import FigureSpec

FILES = (
    "environment.lock",
    "parameters.csv",
    "provenance.json",
    "report.html",
    "report.ipynb",
    "report.json",
    "report.md",
    "report.xlsx",
    "statistics.csv",
)
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def report() -> Report:
    return build_report(gaussian_fit(), title="Gaussian on a line", units=UNITS)


def _flip_a_byte(path: Path) -> None:
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0x01
    path.write_bytes(bytes(data))


def test_a_bundle_holds_every_file_and_an_intact_checksum_list(
    report: Report, tmp_path: Path
) -> None:
    bundle = write_bundle(report, tmp_path / "out")
    names = sorted(path.name for path in bundle.directory.iterdir())
    assert names == sorted((*FILES, CHECKSUMS_NAME))
    assert [file.path for file in bundle.files] == list(FILES)
    for file in bundle.files:
        assert (
            file.sha256 == hashlib.sha256((bundle.directory / file.path).read_bytes()).hexdigest()
        )
    listing = (bundle.directory / CHECKSUMS_NAME).read_bytes().decode("utf-8")
    assert listing == "".join(f"{file.sha256}  {file.path}\n" for file in bundle.files)
    assert verify_bundle(bundle.directory) == ()
    assert (bundle.directory / "report.json").read_text(encoding="utf-8") == render_json(report)


def test_a_changed_byte_and_a_deleted_file_are_named(report: Report, tmp_path: Path) -> None:
    directory = write_bundle(report, tmp_path / "out").directory
    _flip_a_byte(directory / "report.json")
    assert verify_bundle(directory) == ("report.json",)
    (directory / "parameters.csv").unlink()
    assert verify_bundle(directory) == ("parameters.csv", "report.json")


def test_a_directory_that_is_not_empty_is_refused(report: Report, tmp_path: Path) -> None:
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    (occupied / "keep.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(
        ReportWriteError, match=r"not empty.*Next step: give a new or empty directory"
    ):
        write_bundle(report, occupied)
    assert [path.name for path in occupied.iterdir()] == ["keep.txt"]
    empty = tmp_path / "empty"
    empty.mkdir()
    assert write_bundle(report, empty).directory == empty
    plain_file = tmp_path / "file"
    plain_file.write_text("x", encoding="utf-8")
    with pytest.raises(ReportWriteError):
        write_bundle(report, plain_file)


def test_a_damaged_checksum_list_is_an_error_not_a_pass(report: Report, tmp_path: Path) -> None:
    directory = write_bundle(report, tmp_path / "out").directory
    listing = directory / CHECKSUMS_NAME
    good = listing.read_text(encoding="utf-8")
    escaping = ("../outside", "a/../../b", "/abs", "C:x", "c:/x", "D:")
    for bad in ("not a checksum\n", *("ab" * 32 + f"  {path}\n" for path in escaping)):
        listing.write_text(bad, encoding="utf-8")
        with pytest.raises(ReportError, match="Next step: write the list again"):
            verify_bundle(directory)
    listing.write_text(good, encoding="utf-8")
    assert verify_bundle(directory) == ()
    listing.unlink()
    with pytest.raises(ReportError, match=r"no checksums\.sha256"):
        verify_bundle(directory)


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("a" * 255, id="255-characters"),
        pytest.param("a" * 256, id="256-characters"),
        pytest.param("a" * 257, id="257-characters"),
        pytest.param("a/" * 4096 + "a", id="path-of-8193-characters"),
        pytest.param("plain/below", id="below-a-file"),
        pytest.param("folder", id="a-directory"),
        pytest.param("loop", id="a-link-to-itself"),
    ],
)
def test_a_listed_name_that_cannot_be_a_file_is_damaged(name: str, tmp_path: Path) -> None:
    """A name no file can have is reported like a missing file; 255 is the longest on Linux."""
    (tmp_path / "plain").write_bytes(b"x")
    (tmp_path / "folder").mkdir()
    (tmp_path / "loop").symlink_to("loop")
    (tmp_path / CHECKSUMS_NAME).write_text(f"{'ab' * 32}  {name}\n", encoding="utf-8")
    assert verify_bundle(tmp_path) == (name,)


def test_a_file_that_cannot_be_read_is_an_error_not_damage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read fault says nothing about the content, so the file is not called damaged."""
    (tmp_path / "report.json").write_bytes(b"x")
    digest = hashlib.sha256(b"x").hexdigest()
    (tmp_path / CHECKSUMS_NAME).write_text(f"{digest}  report.json\n", encoding="utf-8")
    assert verify_bundle(tmp_path) == ()

    def refuse(path: Path) -> str:
        raise PermissionError(errno.EACCES, "Permission denied", str(path))

    monkeypatch.setattr("spectrafit.report.bundle._file_sha256", refuse)
    with pytest.raises(
        ReportError, match=r"^'report\.json' cannot be read: Permission denied\. Next step: check"
    ):
        verify_bundle(tmp_path)


def test_an_unreadable_checksum_list_is_not_to_be_written_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A new list would hide damage, so a read fault asks for access to the present one."""
    (tmp_path / CHECKSUMS_NAME).write_bytes(b"")

    def refuse(path: Path, limit: int) -> bytes:
        raise PermissionError(errno.EACCES, f"Permission denied for {limit}", str(path))

    monkeypatch.setattr("spectrafit.report.bundle.read_capped", refuse)
    with pytest.raises(ReportError, match=r"Permission denied.*Next step: check that the file"):
        verify_bundle(tmp_path)


@pytest.mark.skipif(shutil.which("sha256sum") is None, reason="sha256sum is not installed")
def test_sha256sum_accepts_the_list_and_rejects_a_changed_file(
    report: Report, tmp_path: Path
) -> None:
    directory = write_bundle(report, tmp_path / "out").directory

    def check() -> subprocess.CompletedProcess[str]:
        return subprocess.run(  # noqa: S603  # fixed argument list, no shell
            ["sha256sum", "-c", CHECKSUMS_NAME],  # noqa: S607  # the tool under test
            cwd=directory,
            capture_output=True,
            text=True,
            check=False,
        )

    passed = check()
    assert passed.returncode == 0, passed.stderr
    assert passed.stdout.count(": OK") == len(FILES)
    _flip_a_byte(directory / "report.json")
    failed = check()
    assert failed.returncode != 0
    assert "report.json: FAILED" in failed.stdout


def test_the_provenance_has_an_environment_block_and_no_host_or_path(
    report: Report, tmp_path: Path
) -> None:
    directory = write_bundle(report, tmp_path / "out").directory
    text = (directory / "provenance.json").read_text(encoding="utf-8")
    parsed = ProvenanceFile.model_validate_json(text)
    assert parsed.provenance == report.provenance
    env = parsed.environment
    assert env.spectrafit == report.provenance.spectrafit_version
    assert env.spectrafit_core == report.provenance.engine_version
    assert all((env.python, env.platform, env.numpy, env.pydantic))
    for private in (str(tmp_path), str(Path.home()), "/Users/", "/home/"):
        assert private not in text


def test_the_lockfile_is_sorted_normalised_and_without_duplicates() -> None:
    lines = lockfile_text().splitlines()
    assert lines == sorted(set(lines))
    assert lockfile_text().endswith("\n")
    names = [line.split("==", 1)[0] for line in lines]
    assert all(re.fullmatch(r"[^ ]+==[^ ]+ record-sha256:[0-9a-f]{64}", line) for line in lines)
    assert all(name == name.lower() and "_" not in name and "." not in name for name in names)
    assert any(line.startswith("pydantic==") for line in lines)
    assert any(line.startswith("spectrafit-core==") for line in lines)


_DOORS: tuple[Door, ...] = ("library", "cli", "notebook", "mcp")


def _variants() -> dict[str, Report]:
    """Build one report of every shape: each door, no units, a static-subtraction flag, a warning.

    Returns:
        dict[str, Report]: The reports by variant name.
    """
    fit = gaussian_fit()
    flagged = StaticSubtraction(method="subtract_background", message="subtracted before the fit")
    variants = {
        f"door-{door}": build_report(fit, title="Gaussian", units=UNITS, door=door)
        for door in _DOORS
    }
    variants["no-units"] = build_report(fit, title="Gaussian")
    variants["static-subtraction"] = build_report(fit, title="Gaussian", static_subtraction=flagged)
    variants["pinned"] = pinned_report()
    variants["pinned-warning"] = pinned_report(warning=True)
    return variants


@pytest.mark.parametrize("name", list(_variants()))
def test_every_report_ships_its_provenance_and_the_lockfile(name: str, tmp_path: Path) -> None:
    report = _variants()[name]
    bundle = write_bundle(report, tmp_path / "out")
    listed = {file.path for file in bundle.files}
    assert {"provenance.json", "environment.lock"} <= listed
    provenance = ProvenanceFile.model_validate_json(
        (bundle.directory / "provenance.json").read_text(encoding="utf-8")
    )
    assert provenance.provenance == report.provenance
    assert (bundle.directory / "environment.lock").read_text(encoding="utf-8") == lockfile_text()
    assert lockfile_text() != ""
    assert report.provenance.request_digest in (bundle.directory / "report.json").read_text(
        encoding="utf-8"
    )
    assert verify_bundle(bundle.directory) == ()


@pytest.fixture(scope="module")
def figures() -> tuple[FigureSpec, ...]:
    fit = gaussian_fit()
    drawn = fit_figure(fit, x_label="energy", x_unit="eV", y_label="intensity", y_unit="counts")
    return (drawn, qq_figure(fit))


def test_the_bundle_holds_the_workbook_with_the_fitted_values(
    report: Report, tmp_path: Path
) -> None:
    directory = write_bundle(report, tmp_path / "out").directory
    data = (directory / "report.xlsx").read_bytes()
    assert data == report_xlsx(report)
    header, *rows = _read_xlsx(data)["parameters"]
    assert (header[1], header[2]) == (("inlineStr", "name"), ("inlineStr", "value"))
    amplitude = next(cells for cells in rows if cells[1] == ("inlineStr", AMPLITUDE))
    fitted = next(p.value for p in gaussian_fit().outcome.parameters if p.name == AMPLITUDE)
    assert amplitude[2] == ("n", repr(fitted))


def test_build_report_keeps_the_figures_it_is_given_and_none_by_default(
    report: Report, figures: tuple[FigureSpec, ...]
) -> None:
    assert report.figures == ()
    drawn = build_report(gaussian_fit(), title="Gaussian on a line", figures=figures)
    assert drawn.figures == figures


class _Pictures(html.parser.HTMLParser):
    """Collect the attributes of every image of a page."""

    def __init__(self) -> None:
        super().__init__()
        self.found: list[dict[str, str | None]] = []

    @override
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "img":
            self.found.append(dict(attrs))


def _images(markdown: str) -> list[tuple[str, str]]:
    found = re.finditer(r"^!\[(.*)\]\((\S+)\)$", markdown, re.MULTILINE)
    return [(str(match[1]), str(match[2])) for match in found]


def test_the_html_the_markdown_and_the_notebook_show_every_figure(
    figures: tuple[FigureSpec, ...], tmp_path: Path
) -> None:
    drawn = build_report(gaussian_fit(), title="Gaussian on a line", figures=figures)
    folder = write_bundle(drawn, tmp_path / "out").directory
    names = ["figure-1.png", "figure-2.png"]
    files = [(folder / name).read_bytes() for name in names]
    said = [spec.description for spec in figures]
    page = _Pictures()
    page.feed((folder / "report.html").read_text(encoding="utf-8"))
    assert [picture["alt"] for picture in page.found] == said
    prefix = "data:image/svg+xml;base64,"
    sources = [picture["src"] or "" for picture in page.found]
    assert [base64.b64decode(source.removeprefix(prefix)) for source in sources] == [
        render(spec, "svg") for spec in figures
    ]
    assert {picture["style"] for picture in page.found} == {"display:block;width:100%"}
    markdown = (folder / "report.md").read_text(encoding="utf-8")
    assert _images(markdown) == list(zip(said, names, strict=True))
    title, pictures, table = json.loads((folder / "report.ipynb").read_text("utf-8"))["cells"][:3]
    assert "attachments" not in title
    assert "attachments" not in table
    assert _images("".join(pictures["source"])) == [
        (text, f"attachment:{name}") for text, name in zip(said, names, strict=True)
    ]
    held = [pictures["attachments"][name]["image/png"] for name in names]
    assert [base64.b64decode(data) for data in held] == files


def test_a_rendering_on_its_own_draws_the_picture_the_bundle_holds(
    figures: tuple[FigureSpec, ...], tmp_path: Path
) -> None:
    drawn = build_report(gaussian_fit(), title="Gaussian on a line", figures=figures[:1])
    folder = write_bundle(drawn, tmp_path / "out").directory
    assert render_html(drawn) == (folder / "report.html").read_text(encoding="utf-8")
    assert render_notebook(drawn) == (folder / "report.ipynb").read_text(encoding="utf-8")


def test_a_description_of_two_paragraphs_is_one_image_with_its_text_escaped(
    figures: tuple[FigureSpec, ...],
) -> None:
    odd = figures[0].model_copy(update={"description": 'a "b" ] <i>\n\nsecond'})
    drawn = build_report(gaussian_fit(), title="Gaussian on a line", figures=(odd,))
    assert _images(render_markdown(drawn)) == [('a "b" \\] \\<i\\> second', "figure-1.png")]
    page = render_html(drawn)
    assert "<i>" not in page
    assert "<figcaption>a &quot;b&quot; ] &lt;i&gt; second</figcaption>" in page


def test_a_bundle_whose_renderings_have_no_picture_still_verifies(
    report: Report, figures: tuple[FigureSpec, ...], tmp_path: Path
) -> None:
    """The figure files are there, but no rendering shows them."""
    drawn = build_report(gaussian_fit(), title="Gaussian on a line", figures=figures)
    folder = write_bundle(drawn, tmp_path / "out").directory
    for name, render_one in (
        ("report.html", render_html),
        ("report.md", render_markdown),
        ("report.ipynb", render_notebook),
    ):
        (folder / name).write_bytes(render_one(report).encode("utf-8"))
    assert verify_bundle(folder) == ("report.html", "report.ipynb", "report.md")
    names = sorted(path.name for path in folder.iterdir() if path.name != CHECKSUMS_NAME)
    digests = [hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in names]
    listing = "".join(f"{d}  {name}\n" for d, name in zip(digests, names, strict=True))
    (folder / CHECKSUMS_NAME).write_text(listing, encoding="utf-8", newline="\n")
    assert verify_bundle(folder) == ()


def test_each_report_figure_is_a_pdf_and_a_png_in_the_bundle(
    figures: tuple[FigureSpec, ...], tmp_path: Path
) -> None:
    drawn = build_report(gaussian_fit(), title="Gaussian on a line", figures=figures)
    bundle = write_bundle(drawn, tmp_path / "out")
    names = ("figure-1.pdf", "figure-1.png", "figure-2.pdf", "figure-2.png")
    assert [file.path for file in bundle.files] == sorted((*FILES, *names))
    for number, spec in enumerate(figures, start=1):
        pdf = (bundle.directory / f"figure-{number}.pdf").read_bytes()
        png = (bundle.directory / f"figure-{number}.png").read_bytes()
        assert pdf.startswith(b"%PDF-")
        assert png.startswith(PNG_MAGIC)
        assert pdf == render(spec, "pdf")
        assert png == render(spec, "png")
    assert verify_bundle(bundle.directory) == ()
    _flip_a_byte(bundle.directory / "figure-1.png")
    assert verify_bundle(bundle.directory) == ("figure-1.png",)
