"""What the guide pages promise beyond a run of the whole page.

`tests/test_docs_statements.py` runs all blocks of a page in one session, so it cannot see a block
that leans on an import of an earlier one, a check that reads the wrong list of warnings, or a
command that is shown with placeholders. Those three are held here, together with limits that the
pages name in words only: each such test reads the sentence and measures what it says.
"""

import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Final

import numpy as np
import pytest

import spectrafit as sf
from spectrafit.fitting import FitRequest, fit_data_from_signal, fit_spectrum
from spectrafit.fitting.types import FitResult, JointFitResult
from spectrafit.fitting.values import values_of
from spectrafit.model.components import ConstantBackground, FitModel, GaussianPeak, ParameterSpec
from spectrafit.modules import technique_module
from spectrafit.modules.rixs_map import ElasticWindow, MapCut, Normalise, cut_map, normalise_map
from spectrafit.prep.despike import Hampel
from spectrafit.project.maps import SignalMap
from spectrafit.reading import ReadError
from spectrafit.reading.detector_map import DetectorTableOptions, read_detector_map
from spectrafit.steps.paths import ProjectPath

pytestmark = [pytest.mark.structural]

DOCS: Final = Path(__file__).resolve().parents[1] / "docs"
PYTHON: Final = re.compile(r"^```python\n(.*?)^```$", re.MULTILINE | re.DOTALL)
CALIBRATE: Final = re.compile(r"`(sf prepare calibrate-velocity --[^`]*)`")
PNG: Final = b"\x89PNG"


def _python_blocks(page: str) -> list[str]:
    """List the Python blocks of a page.

    Args:
        page (str): The page, relative to ``docs/``.

    Returns:
        list[str]: The body of each block, in order.
    """
    text = (DOCS / page).read_text(encoding="utf-8")
    return [match.group(1) for match in PYTHON.finditer(text)]


def _run(page: str, blocks: list[str]) -> dict[str, object]:
    """Run blocks in one new session in the working folder.

    Args:
        page (str): The page the blocks are from, named in a traceback.
        blocks (list[str]): The blocks.

    Returns:
        dict[str, object]: The names the blocks left behind.
    """
    names: dict[str, object] = {"__name__": "__main__"}
    for block in blocks:
        exec(compile(block, page, "exec"), names)  # noqa: S102  # the page's own example
    return names


def _paragraph(page: str, start: str) -> str:
    """Return the one paragraph or list item of a page that starts with a text.

    Args:
        page (str): The page, relative to ``docs/``.
        start (str): The first words.

    Returns:
        str: The whole line.
    """
    lines = (DOCS / page).read_text(encoding="utf-8").splitlines()
    (line,) = [line for line in lines if line.startswith(start)]
    return line


@pytest.fixture(autouse=True)
def _fresh_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run every test in an empty folder of its own.

    Args:
        tmp_path (Path): The folder.
        monkeypatch (pytest.MonkeyPatch): Restores the working folder.
    """
    monkeypatch.chdir(tmp_path)


def test_the_plane_example_of_the_show_chapter_runs_alone() -> None:
    """A reader copies the block that makes a plane without the fit example above it."""
    (block,) = [b for b in _python_blocks("manual/show.md") if "plane-transfer.png" in b]
    _run("show.md", [block])
    for name in ("plane-emission.png", "plane-transfer.png"):
        assert Path(name).read_bytes().startswith(PNG)


def test_no_page_reads_the_warnings_of_the_engine_alone() -> None:
    """``outcome.warnings`` leaves out the reasons of the verdict, so no example may teach it."""
    pages = sorted(page.relative_to(DOCS).as_posix() for page in DOCS.rglob("*.md"))
    assert "techniques.md" in pages
    assert [p for p in pages if any("outcome.warnings" in b for b in _python_blocks(p))] == []


def test_the_missed_loss_of_the_rixs_example_is_seen_in_the_shown_warnings_only() -> None:
    """The example fits a line that is not there and says success; the shown list tells it."""
    names = _run("techniques.md", _python_blocks("techniques.md"))
    missed = names["missed"]
    assert isinstance(missed, FitResult)
    loss = missed.request.model.components[1]
    assert isinstance(loss, GaussianPeak)
    assert loss.id == "loss"
    assert missed.outcome.success
    assert abs(values_of(missed, loss).center.value - 2.5) > 1.0
    assert missed.outcome.warnings == ()
    assert "correlated_residuals" in {warning.kind for warning in missed.shown_warnings}


def test_the_calibration_command_of_the_prepare_chapter_runs() -> None:
    """The page shows the command with two placeholders, since an id is known only after a read."""
    names = _run("prepare.md", _python_blocks("manual/prepare.md"))
    (command,) = CALIBRATE.findall((DOCS / "manual" / "prepare.md").read_text(encoding="utf-8"))
    ids = {"SAMPLE_ID": str(names["sample"]), "IRON_ID": str(names["iron"])}
    words = [ids.get(word, word) for word in shlex.split(command)]
    assert set(ids.values()) <= set(words)
    done = subprocess.run(  # noqa: S603  # the documentation's own sf line, no shell
        [sys.executable, "-m", "spectrafit", *words[1:]],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert "committed" in done.stdout


@pytest.mark.parametrize(("place", "found"), [(7118.75, False), (7150.0, True)])
def test_the_median_filter_misses_a_glitch_on_the_edge_only(place: float, *, found: bool) -> None:
    """The technique page warns that `deglitch` is blind on the steep edge.

    One point is raised by 0.05 on an edge jump of 1.7 with noise 0.004: 12 times the noise.
    """
    energy = np.linspace(7080.0, 7180.0, 401)
    absorption = 1.7 * (0.5 + np.arctan((energy - 7119.2) / 1.2) / np.pi)
    absorption += np.random.default_rng(3).normal(0.0, 0.004, energy.size)
    glitch = int(np.argmin(np.abs(energy - place)))
    absorption[glitch] += 0.05
    table = np.column_stack([energy, absorption, np.full(energy.size, 0.004)])
    np.savetxt("edge.dat", table, header="energy_eV mu sigma")
    sf.init_project(Path())
    project = sf.open_project(Path())
    options = technique_module("xas").readers[0].options
    source = sf.read(
        path=ProjectPath.model_validate("edge.dat"), options=options, project=project
    ).content_ids[0]
    flagged = sf.despike(source=source, method=Hampel(window_x=4.0), project=project)
    assert (glitch in flagged.signal.masked) is found


def test_the_first_cell_of_a_condition_row_holds_a_number_that_is_not_used() -> None:
    """The read chapter says what to write there: a number is passed over, all else is refused."""
    text = _paragraph("manual/read.md", "A table can hold a condition of each spectrum")
    assert "The first cell of the row must hold a number" in text
    block = next(b for b in _python_blocks("manual/read.md") if "label_index" in b)
    assert '"0,10,300"' in block
    setup = _python_blocks("manual/read.md")[0]
    for cell in ("0", "7.5"):
        names = _run("read.md", [setup, block.replace('"0,10,300"', f'"{cell},10,300"')])
        assert "series" in names
    for cell in ("", "field", "nan"):
        with pytest.raises(ReadError, match=f"line 2: cell '{cell}' is not a number"):
            _run("read.md", [setup, block.replace('"0,10,300"', f'"{cell},10,300"')])


def test_the_first_spectrum_of_a_joint_result_is_the_first_content_id() -> None:
    """The fit chapter says which spectrum `s0` is: not the first column of the file."""
    text = _paragraph("manual/fit.md", "You give the `factor` of a `ConditionTie`")
    assert "the spectrum marked `s0`" in text
    assert "`joint.request.spectra[0].conditions`" in text
    names = _run("fit.md", _python_blocks("manual/fit.md"))
    joint = names["joint"]
    assert isinstance(joint, JointFitResult)
    marked = [spectrum.signal for spectrum in joint.request.spectra]
    assert marked == sorted(marked)
    values = {p.name: p.value for p in joint.outcome.parameters}
    fields = [spectrum.conditions[0].value for spectrum in joint.request.spectra]
    positions = [f"a_s{place}.center" for place in range(len(fields))]
    assert [name for name in positions if name in joint.sigmas.with_sigma] == positions[:1]
    first = values[positions[0]]
    for name, field in zip(positions, fields, strict=True):
        assert values[name] == pytest.approx(first + 0.12 * (field - fields[0]), abs=1e-6)


def _cut_fit(plane: SignalMap, unit: float) -> tuple[float, float, set[str]]:
    """Fit an elastic line, a loss and a constant to the row at 101 eV.

    Args:
        plane (SignalMap): The plane over the emission energy.
        unit (float): One count in the unit of the plane, for the start values.

    Returns:
        tuple[float, float, set[str]]: The background and its error in counts, and the kinds of the
            shown warnings.
    """
    cut = cut_map(plane, MapCut(held="incident_energy", at=101.0, over_transfer=True))
    background = ConstantBackground(id="bg", c=ParameterSpec(value=3.0 * unit))
    lines = [
        GaussianPeak(
            id=name,
            amplitude=ParameterSpec(value=height * unit),
            center=ParameterSpec(value=centre),
            sigma=ParameterSpec(value=width),
        )
        for name, height, centre, width in (("elastic", 380.0, 0.0, 0.2), ("loss", 550.0, 2.0, 0.3))
    ]
    model = FitModel(components=(background, *lines))
    result = fit_spectrum(FitRequest(model=model, data=fit_data_from_signal(cut.signal)))
    assert result.outcome.success
    level = values_of(result, background).c
    sigma = result.sigmas.of(level.name).shown
    assert sigma is not None
    return level.value / unit, sigma / unit, {w.kind for w in result.shown_warnings}


@pytest.mark.parametrize(
    ("page", "start"),
    [
        ("manual/fit.md", "- **A normalised plane does not warn about low counts.**"),
        ("manual/show.md", "A normalised plane does not give this warning either"),
    ],
)
def test_the_fit_of_the_raw_cut_has_the_same_shift_and_warns(page: str, start: str) -> None:
    """Fitting the raw cut brings the warning back, not the background of 3 counts."""
    assert "The raw fit has the same shift, but it has the warning" in _paragraph(page, start)
    incident, emission = 100.0 + 0.1 * np.arange(21), 95.0 + 0.1 * np.arange(81)
    loss = incident[:, None] - emission[None, :]
    expected = 3.0 + 400.0 * np.exp(-0.5 * (loss / 0.2) ** 2)
    expected += 600.0 * np.exp(-0.5 * ((loss - 2.0) / 0.3) ** 2)
    counts = np.random.default_rng(0).poisson(expected)
    rows = [
        f"{energy:.1f} {point} " + " ".join(map(str, counts[point]))
        for point, energy in enumerate(incident)
    ]
    options = DetectorTableOptions(
        incident_column="energy", step_column="point", calibration=(95.0, 0.1), noise="counts"
    )
    table = ("# energy point\n" + "\n".join(rows) + "\n").encode()
    raw = read_detector_map(table, path="plane.dat", options=options).map
    normalised = normalise_map(raw, Normalise(window=ElasticWindow(half_width=0.15)))

    background, sigma, warned = _cut_fit(raw, 1.0)
    divided, _, silent = _cut_fit(normalised.map, 1.0 / normalised.report.divisor[10])
    assert background < 3.0 - 3.0 * sigma
    assert divided == pytest.approx(background, rel=1e-4)
    assert "low_counts" in warned
    assert "low_counts" not in silent
