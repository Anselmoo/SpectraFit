"""`sf show result`: a stored result of the bound project, in the words of the fit that made it.

The project is filled by `sf watch`, which stores fits without asking. Every number and warning
`sf show result` writes is compared with what `sf fit fit` writes for the same signal and model.
"""

import hashlib
import json
import re
from collections.abc import Sequence
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from tests.step_examples import StepExample

from spectrafit import _facade as sf
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import main
from spectrafit.cli._adapter import _statistics_lines
from spectrafit.fitting import FitData, FitRequest, FitResult, fit_spectrum
from spectrafit.fitting.joint import fit_joint
from spectrafit.fitting.types import JointFitResult, JointInput, JointRequest
from spectrafit.model.components import ConstantBackground, FitModel, GaussianPeak, ParameterSpec
from spectrafit.notebook._render import fit_view, stored_fit_view
from spectrafit.project.labels import LabelIndexError
from spectrafit.project.recipe import Workspace
from spectrafit.project.session import ProjectSession, init_project, open_project
from spectrafit.project.tiers import ModelledResult
from spectrafit.reading.columns import ColumnsOptions, TableFormat
from spectrafit.show.result_step import AmbiguousResultError, StoredFit, UnreproducedResultError
from spectrafit.steps import Step
from spectrafit.steps.paths import PathPolicy, ProjectPath

MODEL: Final = FitModel(
    components=(
        GaussianPeak(
            id="p",
            amplitude=ParameterSpec(value=3.0, min=0.0),
            center=ParameterSpec(value=7109.5),
            sigma=ParameterSpec(value=1.0, min=0.01),
        ),
        ConstantBackground(id="bg", c=ParameterSpec(value=0.0)),
    )
)
OPTIONS: Final = ColumnsOptions(
    table=TableFormat(delimiter=",", header_rows=1), axis_unit="eV", value_unit="a.u."
)
_ID: Final = re.compile(r"sha256:|[0-9a-f]{12}")
DOOR_EXAMPLE: Final = StepExample(step={"target": "@fit"}, chains=False)
"""The call the door tests make of `show_result`."""


@pytest.fixture(autouse=True)
def _no_project_from_outside(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SPECTRAFIT_PROJECT", raising=False)


def _peak(center: float, seed: int) -> np.ndarray:
    x = np.linspace(7100.0, 7120.0, 201)
    y = 5.0 * np.exp(-0.5 * ((x - center) / 1.0) ** 2) + 0.3
    return y + np.random.default_rng(seed).normal(0.0, 0.05, x.size)


def _write_csv(folder: Path, name: str, columns: Sequence[tuple[str, np.ndarray]]) -> None:
    x = np.linspace(7100.0, 7120.0, 201)
    header = ",".join(["energy", *(label for label, _ in columns)])
    rows = zip(x, *(values for _, values in columns), strict=True)
    lines = [header, *(",".join(f"{number:.6f}" for number in row) for row in rows)]
    (folder / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _watch(root: Path) -> None:
    args = [
        "watch",
        *("--project", str(root)),
        *("--folder", "incoming"),
        *("--options", OPTIONS.model_dump_json()),
        *("--model", MODEL.model_dump_json()),
        *("--interval", "0.01"),
        *("--ticks", "3"),
    ]
    with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
        assert main(args) == 0


@pytest.fixture(scope="module")
def watched(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Fill a project with `sf watch`: a.csv with `good`, then b.csv with `far` and `weak`.

    `far` peaks outside the fitted range, so its fit carries warnings.

    Returns:
        Path: The project folder.
    """
    root = tmp_path_factory.mktemp("watched")
    init_project(root)
    (root / "incoming").mkdir()
    _write_csv(root / "incoming", "a.csv", [("good", _peak(7111.0, 1))])
    _watch(root)
    _write_csv(root / "incoming", "b.csv", [("far", _peak(7121.5, 2)), ("weak", _peak(7108.0, 3))])
    _watch(root)
    return root


def _show(root: Path, capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str, str]:
    capsys.readouterr()
    code = main(["show", "result", "--project", str(root), *args])
    shown = capsys.readouterr()
    return code, shown.out, shown.err


def _numbers(output: str) -> list[str]:
    """Take the lines from ``parameters`` to the end: the numbers and warnings of a fit.

    The line on the repeats from other starts is no part of them: only a new fit has it.

    Returns:
        list[str]: The lines.
    """
    lines = output.splitlines()
    shown = lines[lines.index("parameters") :]
    return [line for line in shown if not line.startswith("other starts: ")]


def _after_fit(root: Path, capsys: pytest.CaptureFixture[str], label: str) -> list[str]:
    capsys.readouterr()
    args = ["fit", "fit", "--project", str(root), "--source", label, "--dry-run"]
    assert main([*args, "--model", MODEL.model_dump_json()]) == 0
    return _numbers(capsys.readouterr().out)


def _files(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


@pytest.mark.parametrize("label", ["good", "far", "weak"])
def test_a_stored_result_reads_as_directly_after_the_fit(
    watched: Path, capsys: pytest.CaptureFixture[str], label: str
) -> None:
    expected = _after_fit(watched, capsys, label)
    code, out, err = _show(watched, capsys, "--target", label)
    assert (code, err) == (0, "")
    assert _numbers(out) == expected


def test_the_warnings_and_statistics_of_a_fit_are_shown(
    watched: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    far = _numbers(_show(watched, capsys, "--target", "far")[1])
    assert "warnings" in far
    at = far.index("statistics")
    assert far[at + 1 : at + 3] == ["  points: 201", "  degrees of freedom: 197"]
    assert far[at + 3] == "  residual sum of squares (no sigma given): 8.97452"
    assert far[at + 4] == "warnings"


def test_without_a_name_the_newest_result_is_shown(
    watched: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = _show(watched, capsys)
    assert code == 0
    assert "fit of 'weak' from incoming/b.csv" in out.splitlines()
    count = "the newest of 3 stored results"
    assert f"{count}; a target, such as a label or a file, shows another" in out


@pytest.mark.parametrize("name", ["good", "a.csv", "incoming/a.csv"])
def test_a_result_is_named_by_its_label_or_its_file(
    watched: Path, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    code, out, _ = _show(watched, capsys, "--target", name)
    assert code == 0
    assert "fit of 'good' from incoming/a.csv" in out.splitlines()


def test_plain_output_holds_no_id_and_json_holds_them(
    watched: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert not _ID.search(_show(watched, capsys)[1])
    code, out, _ = _show(watched, capsys, "--json")
    assert code == 0
    shown = json.loads(out)
    assert shown["content_id"].startswith("sha256:")
    assert "fit" not in shown
    stored = open_project(watched, policy=PathPolicy.LOCATE).fetch(shown["content_id"])
    assert isinstance(stored, ModelledResult)
    assert shown["parameters"] == [p.model_dump(mode="json") for p in stored.parameters]
    assert shown["statistics"]["n_points"] == 201
    assert shown["statistics"]["dof"] == 197
    assert shown["content_id"] in [
        e.content_id for e in open_project(watched, policy=PathPolicy.LOCATE).runs.entries()
    ]
    again = json.loads(_show(watched, capsys, "--target", shown["content_id"], "--json")[1])
    for key in ("content_id", "parameters", "derived", "statistics", "warnings"):
        assert again[key] == shown[key]


def test_python_gives_the_same_result(watched: Path) -> None:
    session = open_project(watched, policy=PathPolicy.LOCATE)
    shown = sf.result(target="good", project=session)
    assert [signal.label for signal in shown.signals] == ["good"]
    assert shown.fit is not None
    assert shown.fit.result_id == shown.content_id
    assert shown.warnings == shown.fit.shown_warnings


def test_showing_writes_nothing(watched: Path, capsys: pytest.CaptureFixture[str]) -> None:
    before = _files(watched)
    assert _show(watched, capsys)[0] == 0
    assert _show(watched, capsys, "--target", "good", "--json")[0] == 0
    assert _show(watched, capsys, "--target", "nothing")[0] != 0
    assert _files(watched) == before


def test_without_a_project_the_message_says_how_to_bind_one(
    capsys: pytest.CaptureFixture[str],
) -> None:
    capsys.readouterr()
    assert main(["show", "result"]) != codes.OK
    err = capsys.readouterr().err
    assert "project" in err
    assert "--project" in err


def test_a_project_without_a_result_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    init_project(tmp_path)
    code, out, err = _show(tmp_path, capsys)
    assert code != 0
    assert out == ""
    assert "no stored result" in err
    assert "sf project commit" in err


def test_an_unknown_name_lists_the_names_there_are(
    watched: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = _show(watched, capsys, "--target", "nothing")
    assert code != 0
    assert "'nothing'" in err
    for name in ("good", "far", "weak", "incoming/a.csv", "incoming/b.csv"):
        assert name in err
    assert not _ID.search(err)


def test_a_name_of_several_signals_lists_them(
    watched: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = _show(watched, capsys, "--target", "b.csv")
    assert code != 0
    assert out == ""
    assert "2 different stored results" in err
    assert "'far' from incoming/b.csv" in err
    assert "'weak' from incoming/b.csv" in err
    assert "sf show result --target sha256:" in err


def test_a_file_name_means_its_newest_content(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    init_project(tmp_path)
    (tmp_path / "incoming").mkdir()
    _write_csv(tmp_path / "incoming", "a.csv", [("good", _peak(7111.0, 1))])
    _watch(tmp_path)
    _write_csv(tmp_path / "incoming", "a.csv", [("good", _peak(7108.0, 2))])
    _watch(tmp_path)
    for name in ("a.csv", "good"):
        code, out, err = _show(tmp_path, capsys, "--target", name)
        assert (code, err) == (0, "")
        assert "the newest of 2 stored results of this signal" in out
        assert "p.center: 7107.999" in out


def test_two_columns_without_labels_are_two_signals(tmp_path: Path) -> None:
    init_project(tmp_path)
    _write_csv(tmp_path, "bare.csv", [("u", _peak(7110.0, 6)), ("v", _peak(7111.0, 7))])
    text = (tmp_path / "bare.csv").read_text(encoding="utf-8").split("\n", 1)[1]
    (tmp_path / "bare.csv").write_text(text, encoding="utf-8")
    session = _bound(tmp_path)
    options = ColumnsOptions(table=TableFormat(delimiter=","), axis_unit="eV", value_unit="a.u.")
    read = sf.read(path=ProjectPath.model_validate("bare.csv"), options=options, project=session)
    assert len(read.content_ids) == 2
    for source in read.content_ids:
        fitted = sf.fit(source=source, model=MODEL, project=session)
        assert fitted.result_id is not None
        sf.commit(target=fitted.result_id, project=session)
    with pytest.raises(AmbiguousResultError, match="2 different stored results"):
        sf.result(target="bare.csv", project=session)


def test_a_damaged_label_index_costs_no_numbers_of_the_newest_result(tmp_path: Path) -> None:
    session = _one_fit(tmp_path, [7109.0])
    (tmp_path / ".spectrafit" / "labels.jsonl").write_text("damaged\n", encoding="utf-8")
    assert sf.result(project=session).signals[0].text() == "one.csv"
    with pytest.raises(LabelIndexError):
        sf.result(target="one", project=session)


def test_the_notebook_shows_which_result_it_is_and_the_view_of_its_fit(watched: Path) -> None:
    session = open_project(watched, policy=PathPolicy.LOCATE)
    shown = sf.result(target="far", project=session)
    assert shown.fit is not None
    assert isinstance(shown.fit, FitResult)
    view = stored_fit_view(shown)
    assert view.title == "StoredFit"
    assert view.rows[0].text == "fit of 'far' from incoming/b.csv"
    assert view.rows[len(shown.lines()) :] == fit_view(shown.fit).rows
    read_back = StoredFit.model_validate_json(shown.model_dump_json())
    assert read_back.fit is None
    assert stored_fit_view(read_back).rows[-1].label == "fit"


def _bound(root: Path) -> ProjectSession:
    return open_project(root, policy=PathPolicy.LOCATE)


def _one_fit(root: Path, settings_of: Sequence[float]) -> ProjectSession:
    """Fit and commit one signal once per start value of the centre.

    Returns:
        ProjectSession: The bound project.
    """
    init_project(root)
    _write_csv(root, "one.csv", [("one", _peak(7110.0, 5))])
    session = _bound(root)
    sf.read(path=ProjectPath.model_validate("one.csv"), options=OPTIONS, project=session)
    for start in settings_of:
        peak, background = MODEL.components
        assert isinstance(peak, GaussianPeak)
        model = FitModel(
            components=(
                peak.model_copy(update={"center": ParameterSpec(value=start)}),
                background,
            )
        )
        fitted = sf.fit(source="one", model=model, project=session)
        assert fitted.result_id is not None
        sf.commit(target=fitted.result_id, project=session)
    return session


def test_of_several_fits_of_one_signal_the_newest_is_shown(tmp_path: Path) -> None:
    session = _one_fit(tmp_path, [7109.0, 7111.0])
    shown = sf.result(target="one", project=session)
    assert shown.fit is not None
    first = shown.fit.request.model.components[0]
    assert isinstance(first, GaussianPeak)
    assert first.center.value == 7111.0
    assert "the newest of 2 stored results of this signal" in "\n".join(shown.lines())


def test_a_joint_fit_is_shown_with_all_its_signals(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    init_project(tmp_path)
    _write_csv(tmp_path, "two.csv", [("u", _peak(7110.0, 6)), ("v", _peak(7110.0, 7))])
    session = _bound(tmp_path)
    ids = sf.read(
        path=ProjectPath.model_validate("two.csv"), options=OPTIONS, project=session
    ).content_ids
    fitted = sf.joint(sources=ids, model=MODEL, project=session)
    assert fitted.result_id is not None
    sf.commit(target=fitted.result_id, project=session)
    code, out, err = _show(tmp_path, capsys, "--target", "u")
    assert (code, err) == (0, "")
    assert "noise model: " in out
    assert "'u' from two.csv" in out
    assert "'v' from two.csv" in out
    assert "  points: 402" in out


def test_a_result_this_version_does_not_make_again_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = _one_fit(tmp_path, [7109.0])
    monkeypatch.setattr(Workspace, "step", lambda *_: None)
    with pytest.raises(UnreproducedResultError, match="step"):
        sf.result(project=session)


@pytest.fixture(scope="module")
def weighted() -> FitResult:
    """Fit a peak with a sigma for every point: 201 points and 197 degrees of freedom.

    Returns:
        FitResult: The fit.
    """
    x = np.linspace(7100.0, 7120.0, 201)
    data = FitData(
        x=tuple(x),
        y=tuple(_peak(7110.0, 8)),
        sigma=(0.05,) * 201,
        axis_unit="eV",
        value_unit="a.u.",
    )
    return fit_spectrum(FitRequest(model=MODEL, data=data))


@pytest.mark.parametrize(
    ("dof", "chi2", "expected"),
    [
        (197, 197.0, ["  chi2: 197", "  reduced chi2: 1"]),
        (1, 2.5, ["  chi2: 2.5", "  reduced chi2: 2.5"]),
        (0, 2.5, ["  chi2: 2.5", "  reduced chi2: not available"]),
        (-1, 2.5, ["  chi2: 2.5", "  reduced chi2: not available"]),
    ],
)
def test_the_reduced_chi2_needs_positive_degrees_of_freedom(
    weighted: FitResult, dof: int, chi2: float, expected: list[str]
) -> None:
    fit = weighted.model_copy(
        update={
            "outcome": weighted.outcome.model_copy(update={"dof": dof}),
            "stationarity": weighted.stationarity.model_copy(update={"chi2": chi2}),
        }
    )
    assert _statistics_lines(fit)[2:] == [f"  degrees of freedom: {dof}", *expected]


@given(chi2=st.floats(0.0, 1e12), dof=st.integers(1, 10**7))
def test_property_the_reduced_chi2_is_chi2_over_the_degrees_of_freedom(
    weighted: FitResult, chi2: float, dof: int
) -> None:
    fit = weighted.model_copy(
        update={
            "outcome": weighted.outcome.model_copy(update={"dof": dof}),
            "stationarity": weighted.stationarity.model_copy(update={"chi2": chi2}),
        }
    )
    shown = float(_statistics_lines(fit)[-1].removeprefix("  reduced chi2: "))
    assert shown == pytest.approx(chi2 / dof, rel=5e-6, abs=0.0)


def test_a_poisson_fit_shows_its_deviance(weighted: FitResult) -> None:
    fit = weighted.model_copy(
        update={
            "stationarity": weighted.stationarity.model_copy(
                update={"chi2": None, "deviance": 210.5}
            )
        }
    )
    assert _statistics_lines(fit)[3:] == ["  deviance: 210.5"]


def test_a_refit_with_other_numbers_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = _one_fit(tmp_path, [7109.0])
    kept = Workspace.step

    def other(workspace: Workspace, digest: str) -> Step | None:
        step = kept(workspace, digest)
        assert step is not None
        return step.model_copy(update={"model": FitModel(components=MODEL.components[:1])})

    monkeypatch.setattr(Workspace, "step", other)
    with pytest.raises(UnreproducedResultError, match="does not make the stored result of"):
        sf.result(project=session)


def test_a_result_of_an_earlier_calculation_is_refused_without_an_id(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    written = json.loads((Path(__file__).parent / "data" / "model_1_project.json").read_bytes())
    for name, text in written["files"].items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8", newline="\n")
    init_project(tmp_path)
    code, out, err = _show(tmp_path, capsys)
    assert code != codes.OK
    assert out == ""
    assert "earlier calculation" in err
    assert "data/fe_k.dat (sha256:" in err


@pytest.fixture
def fits(weighted: FitResult) -> dict[bool, FitResult | JointFitResult]:
    """Give one fit of one spectrum and one joint fit, by whether it is joint.

    Returns:
        dict[bool, FitResult | JointFitResult]: The two fits.
    """
    x = tuple(np.linspace(7100.0, 7120.0, 201))
    spectra = tuple(
        JointInput(
            signal=f"sha256:{place}" + "0" * 63,
            data=FitData(x=x, y=tuple(_peak(7110.0, place)), axis_unit="eV", value_unit="a.u."),
        )
        for place in (1, 2)
    )
    return {False: weighted, True: fit_joint(JointRequest(spectra=spectra, model=MODEL))}


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ((None, False, False), ["  deviance: 3.5"]),
        ((None, False, True), ["  deviance: 3.5"]),
        ((394.0, True, False), ["  chi2: 394", "  reduced chi2: 2"]),
        ((394.0, True, True), ["  chi2: 394", "  reduced chi2: 2"]),
        ((394.0, False, False), ["  residual sum of squares (no sigma given): 394"]),
        ((394.0, False, True), []),
    ],
)
def test_what_the_statistics_name_depends_on_the_noise(
    fits: dict[bool, FitResult | JointFitResult],
    *,
    case: tuple[float | None, bool, bool],
    expected: list[str],
) -> None:
    """One row per chi2 or deviance, sigma or none, one spectrum or several (197 dof each)."""
    chi2, with_sigma, joint = case
    fit = fits[joint]
    sigma = (0.05,) * 201 if with_sigma else None
    request = fit.request
    if isinstance(request, JointRequest):
        spectra = tuple(
            one.model_copy(update={"data": one.data.model_copy(update={"sigma": sigma})})
            for one in request.spectra
        )
        request = request.model_copy(update={"spectra": spectra})
    else:
        request = request.model_copy(
            update={"data": request.data.model_copy(update={"sigma": sigma})}
        )
    made = fit.model_copy(
        update={
            "request": request,
            "outcome": fit.outcome.model_copy(update={"dof": 197, "rss": chi2 or 0.0}),
            "stationarity": fit.stationarity.model_copy(
                update={"chi2": chi2, "deviance": 3.5 if chi2 is None else None}
            ),
        }
    )
    assert _statistics_lines(made)[3:] == expected


def test_without_sigma_no_chi2_is_reported(tmp_path: Path) -> None:
    statistics = sf.result(project=_one_fit(tmp_path, [7109.0])).statistics
    assert statistics.chi2 is None
    assert statistics.reduced_chi2 is None
    assert statistics.rss is not None
    assert statistics.rss > 0.0


def test_the_json_holds_the_warnings_of_the_fit(watched: Path) -> None:
    session = open_project(watched, policy=PathPolicy.LOCATE)
    shown = sf.result(target="far", project=session)
    read_back = StoredFit.model_validate_json(shown.model_dump_json())
    assert shown.fit is not None
    assert {warning.kind for warning in read_back.warnings} >= {"rank_deficient"}
    assert read_back.warnings == shown.fit.shown_warnings
