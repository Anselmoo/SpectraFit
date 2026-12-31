"""Counting noise declared when reading.

A user declares with `ColumnsOptions.noise` that the values of a file are raw counts. The read then
sets the sigma of every point to ``sqrt(max(y, 1))`` and stores the declaration with the signal;
values that are no counts are refused, and a fit of counts too low for this weighting warns. The
expectations come from NumPy, from scipy's Poisson distribution, from scipy's least-squares solver
and from bytes recorded without the option; none of them from the code under test.
"""

import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import pytest
from fastmcp import Client
from hypothesis import given
from hypothesis import strategies as st
from scipy.optimize import least_squares
from scipy.special import expi
from scipy.stats import norm, poisson
from tests.agent_proposals import file_tool_proposal

import spectrafit as sf
from spectrafit.assess.lenses.correlation import CorrelationLensError, ensemble_from_table
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.errors import SpectraFitError
from spectrafit.fitting import (
    BatchItem,
    FitData,
    FitRequest,
    FitResult,
    LowCountsWarning,
    fit_spectrum,
    run_batch,
)
from spectrafit.fitting._shard import WorkItem, work_item
from spectrafit.fitting.counting import (
    BACKGROUND_LIMIT,
    ERROR_BAR_LIMIT,
    SHIFT_LIMIT,
    _look_like_counts,
    _message,
    expected_weighting,
)
from spectrafit.fitting.run import fit_data_from_signal, fit_signal, modelled_result
from spectrafit.fitting.values import values_of
from spectrafit.mcp import build_server
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LinearBackground,
    ParameterSpec,
    RatioTie,
    SaturatingExponential,
)
from spectrafit.prep.combine import Combine
from spectrafit.prep.mask import Mask, ValueRange
from spectrafit.prep.merge import Merge
from spectrafit.prep.regrid import BinFactor, Regrid, regrid_signal
from spectrafit.prep.smooth import MovingAverage, Smooth
from spectrafit.project import content_hash
from spectrafit.project.approval import ApprovalGate
from spectrafit.project.identities import new_run_id
from spectrafit.project.metadata import MetaItem
from spectrafit.project.session import PROJECT_ENV, init_project, open_project
from spectrafit.project.tiers import OperationRef, RawSignal
from spectrafit.project.uncertainty import Sigma
from spectrafit.reading.columns import ColumnsOptions, TableFormat, read_columns
from spectrafit.reading.counts import counting_sigma
from spectrafit.report.longhand.program import LonghandRefusedError, _supported_read
from spectrafit.report.longhand.step import LonghandSource
from spectrafit.schema import Document
from spectrafit.steps.paths import PathPolicy, ProjectPath

type Vector = npt.NDArray[np.float64]

PLAIN: Final = ColumnsOptions(axis_unit="eV", value_unit="counts")
COUNTS: Final = ColumnsOptions(axis_unit="eV", value_unit="counts", noise="counts")
DECLARATION: Final = MetaItem(key="noise_model", value="counts", source="user")

FILE: Final = b"energy,counts\n1.0,0\n2.0,1\n3.0,2\n4.0,400\n"
STORED_BEFORE: Final = (
    b'{"body":{"axis":[1,2,3,4],"axis_unit":"eV","source":{"path":"counts.csv","sha256":'
    b'"sha256:37e0332f463e72a28ca5f2507f36c83cb35ba80a9be77ef8c71e396dd333a171"},"value_unit":'
    b'"counts","values":[0,1,2,400]},"doc_type":"raw_signal","schema_version":"1-1-0"}'
)
"""The object `sf.read` stores for `FILE` without the option, as recorded bytes.

The id leaves the schema version out.
"""
ID_BEFORE: Final = "sha256:d67885f374f7852b66d9e0c8de636b1abaa64070d9b8f47e55d4baf7b5a0d912"


@pytest.fixture(autouse=True)
def _unbound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _project(base: Path, name: str = "project") -> Path:
    """Make a project that holds `FILE` as ``counts.csv``.

    Returns:
        Path: The project folder.
    """
    root = base / name
    root.mkdir()
    (root / "counts.csv").write_bytes(FILE)
    init_project(root)
    return root


def _table(axis: Vector, *columns: Vector) -> bytes:
    rows = zip(axis, *columns, strict=True)
    return "\n".join(" ".join(repr(float(cell)) for cell in row) for row in rows).encode()


def _read(axis: Vector, counts: Vector, options: ColumnsOptions = COUNTS) -> RawSignal:
    (signal,) = read_columns(_table(axis, counts), path="a.dat", options=options).signals
    return signal


# the declaration and the stored signal


def _objects(root: Path) -> dict[str, bytes]:
    return {
        f"sha256:{path.stem}": path.read_bytes()
        for path in (root / ".spectrafit" / "store" / "objects").rglob("*.json")
    }


def test_declared_counts_get_their_sigma_and_undeclared_files_keep_their_bytes(
    tmp_path: Path,
) -> None:
    """The sigma is NumPy's to the bit, the store names the declaration, and else nothing moves.

    The stored bytes and the id of the read without the declaration are the recorded ones.
    """
    counts = np.random.default_rng(5).poisson(np.geomspace(0.05, 5e4, 400)).astype(np.float64)
    assert (counts == 0.0).sum() > 20
    signal = _read(np.arange(400.0), counts)
    assert signal.sigma is not None
    assert signal.sigma.tobytes() == np.sqrt(np.maximum(counts, 1)).tobytes()
    assert signal.values.tobytes() == counts.tobytes()

    path = ProjectPath.model_validate("counts.csv")
    declared = _project(tmp_path, "declared")
    (named,) = sf.read(path=path, options=COUNTS, project=sf.open_project(declared)).content_ids
    body = json.loads(_objects(declared)[named])["body"]
    assert body["metadata"] == {
        "items": [{"key": "noise_model", "source": "user", "value": "counts"}]
    }
    assert body["sigma"] == [1, 1, math.sqrt(2.0), 20]
    assert named != ID_BEFORE

    plain = _project(tmp_path, "plain")
    read = sf.read(path=path, options=PLAIN, project=sf.open_project(plain))
    assert read.content_ids == (ID_BEFORE,)
    assert _objects(plain) == {ID_BEFORE: STORED_BEFORE}


def test_declared_options_leave_the_json_of_other_options_alone() -> None:
    """Options without the declaration have no key for it, so a recorded read keeps its digest."""
    assert "noise" not in PLAIN.model_dump(mode="json")
    assert ColumnsOptions.model_validate_json(COUNTS.model_dump_json()) == COUNTS


@given(st.lists(st.integers(min_value=0, max_value=2**53), min_size=2, max_size=40))
def test_declared_counts_of_any_size_have_the_sigma_of_numpy(counts: list[int]) -> None:
    values = np.array(counts, dtype=np.float64)
    sigma = counting_sigma(np.arange(values.size, dtype=np.float64), values, "column 2")
    assert np.array_equal(sigma, np.sqrt(np.maximum(values, 1)))


def test_declared_counts_in_rows_and_in_several_columns_each_get_their_own_sigma() -> None:
    axis, one, two = np.arange(3.0), np.array([0.0, 4.0, 9.0]), np.array([16.0, 0.0, 1.0])
    columns = read_columns(_table(axis, one, two), path="a.dat", options=COUNTS).signals
    rows = read_columns(
        b"0 1 2\n0 4 9\n16 0 1\n",
        path="a.dat",
        options=COUNTS.model_copy(update={"orientation": "rows"}),
    ).signals
    for signals in (columns, rows):
        sigmas = [None if s.sigma is None else s.sigma.tolist() for s in signals]
        assert sigmas == [[1.0, 2.0, 3.0], [4.0, 1.0, 1.0]]
        assert all(DECLARATION in signal.metadata.items for signal in signals)


# values and files that are refused


def _refusal(raw: bytes, options: ColumnsOptions) -> str:
    with pytest.raises(SpectraFitError) as caught:
        read_columns(raw, path="a.csv", options=options)
    assert type(caught.value).__name__ == "ReadError"
    return caught.value.problem


def test_refused_are_values_that_are_no_counts_and_a_sigma_column_beside_them() -> None:
    """Each refusal is a `ReadError` that names the point, its line or the column.

    The same files read without the declaration where their values are numbers, so only the
    declaration refuses them.
    """
    template = "energy,counts\n7100.0,3\n7101.5,{}\n7102.0,5\n"
    for cell, fault in (("-1", "is negative: -1.0"), ("2.5", "is not a whole number: 2.5")):
        raw = template.format(cell).encode()
        named = "column 2 ('counts'): point 2 (axis 7101.5) "
        assert _refusal(raw, COUNTS).startswith(named + fault)
        assert read_columns(raw, path="a.csv", options=PLAIN).signals
    for cell in ("nan", "inf", "-inf"):
        assert _refusal(template.format(cell).encode(), COUNTS).startswith(
            f"line 3: cell '{cell}' is not a number"
        )
    assert _refusal(template.format("1e999").encode(), COUNTS).startswith("line 3: cell '1e999'")
    for value in (math.nan, math.inf, -math.inf):
        with pytest.raises(SpectraFitError, match=r"point 2 \(axis 8\.0\) is not finite") as caught:
            counting_sigma(np.array([7.0, 8.0]), np.array([3.0, value]), "column 2")
        assert type(caught.value).__name__ == "ReadError"

    both = b"energy,counts,err\n1.0,4,2\n2.0,9,3\n"
    indices = {"value_indices": (1,), "sigma_indices": (2,)}
    with_sigma = COUNTS.model_copy(update=indices)
    assert _refusal(both, with_sigma).startswith("column 3 ('err') gives a sigma")
    assert read_columns(both, path="a.csv", options=PLAIN.model_copy(update=indices)).signals


@pytest.mark.parametrize(
    ("value", "refused"),
    [
        (-0.0, False),
        (0.0, False),
        (5e-324, True),
        (-5e-324, True),
        (np.nextafter(1.0, 0.0), True),
        (1.0, False),
        (np.nextafter(1.0, 2.0), True),
        (2.0**53, False),
    ],
    ids=["-0", "0", "above 0", "below 0", "below 1", "1", "above 1", "2^53"],
)
def test_refused_at_the_boundary_is_the_next_float_beside_a_count(
    value: float, *, refused: bool
) -> None:
    axis, values = np.array([7.0, 8.0]), np.array([3.0, value])
    if not refused:
        assert counting_sigma(axis, values, "column 2").min() >= 1.0
        return
    with pytest.raises(SpectraFitError, match="point 2"):
        counting_sigma(axis, values, "column 2")


def test_refused_row_is_named_as_a_row_without_a_header() -> None:
    options = COUNTS.model_copy(update={"orientation": "rows"})
    problem = _refusal(b"1 2\n3 0.5\n", options)
    assert problem.startswith("row 2: point 2 (axis 2.0) is not a whole number: 0.5")


def test_refused_through_the_command_line_is_a_data_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _project(tmp_path)
    (root / "rate.csv").write_text("energy,rate\n1.0,0.5\n2.0,3\n", encoding="utf-8")
    read = ("read", "read", "--project", str(root), "--path", "rate.csv")
    assert run_cli(app, [*read, "--options", COUNTS.model_dump_json(), "--yes"]) == codes.DATA
    assert "column 2 ('rate'): point 1 (axis 1.0)" in " ".join(capsys.readouterr().err.split())


def test_refused_by_the_standalone_export_which_could_not_write_the_sigma() -> None:
    with pytest.raises(LonghandRefusedError, match="noise"):
        _supported_read(COUNTS.model_copy(update={"table": TableFormat(delimiter=",")}), 0)


# the warning of a fit

SEEDS: Final = 500
LADDER: Final = [
    (top, share, biased)
    for top, shares in {
        5: {0.0: True, 0.05: True, 0.2: True},
        20: {0.0: True, 0.05: True, 0.2: False},
        100: {0.0: False, 0.05: False, 0.2: False},
        1000: {0.0: False, 0.05: False, 0.2: False},
    }.items()
    for share, biased in shares.items()
]
"""Counts in the top, background as a fraction of them, and whether the area is off by over 5 %.

The test measures the last column from its own fits, so a rung that changes sides fails."""


STEADY: Final = "no peak or edge is expected to shift by more than 0.4 of its error bar"
"""What the text says of the peaks where the prediction leaves them within that part."""

NO_POISSON_FIT: Final = "a Poisson fit would remove this shift, but SpectraFit does not have one"
"""The lasting remedy, which the text names without a release."""


def _peak(height: float, *, center: float = 0.2, width: float = 1.2) -> GaussianPeak:
    return GaussianPeak(
        id="p",
        amplitude=ParameterSpec(value=height, min=0.0),
        center=ParameterSpec(value=center),
        sigma=ParameterSpec(value=width, min=0.05),
    )


def _model(height: float, level: float) -> FitModel:
    return FitModel(
        components=(_peak(height), ConstantBackground(id="bg", c=ParameterSpec(value=level)))
    )


def _low(result: FitResult) -> bool:
    return "low_counts" in {warning.kind for warning in result.shown_warnings}


def _named(result: FitResult) -> tuple[str, ...]:
    return next((w.components for w in result.warnings if isinstance(w, LowCountsWarning)), ())


@pytest.mark.parametrize(("top", "share", "biased"), LADDER)
def test_ladder_of_low_counts_warns_where_the_area_is_off(
    top: int, share: float, *, biased: bool
) -> None:
    """500 spectra per rung, read with the declaration and fitted: 99 % or 1 % warn for the peak.

    The background is judged by its own error bar and may warn on every rung.

    A Gaussian of width 1 over 201 points from -10 to 10. ``top`` is the expected count in its
    top, the background included, of which ``share`` is background. Each rung measures the mean
    fitted area against the true one, height times width times ``sqrt(2 pi)``.
    """
    axis = np.linspace(-10.0, 10.0, 201)
    height, level = top * (1.0 - share), top * share
    expected = height * np.exp(-0.5 * axis**2) + level
    model = _model(0.9 * height, level)
    areas: list[float] = []
    warned = 0
    for seed in range(SEEDS):
        counts = np.random.default_rng(seed).poisson(expected).astype(np.float64)
        result = fit_signal(_read(axis, counts), model)
        (area,) = (q.value for q in result.derived if q.quantity == "area")
        assert area is not None
        areas.append(area)
        warned += "p" in _named(result)
    off = abs(np.mean(areas) / (height * math.sqrt(2.0 * math.pi)) - 1.0) > 0.05
    assert off == biased
    if off:
        assert warned >= 0.99 * SEEDS
    elif top >= 100 and share == 0.2:
        assert warned <= 0.01 * SEEDS


def test_expected_weighting_is_the_poisson_mean_of_scipy() -> None:
    """Both means equal the sum over scipy's Poisson masses, below and above 50."""
    means = np.array([0.0, 1e-3, 0.3, 1.0, 5.0, 20.0, 49.999, 50.0, 50.001, 80.0, 400.0])
    counts = np.arange(0.0, 900.0)
    masses = poisson.pmf(counts[None, :], means[:, None])
    weights = masses / np.maximum(counts, 1.0)
    weight, deviation = expected_weighting(means)
    np.testing.assert_allclose(weight, weights.sum(axis=1), rtol=1e-12)
    oracle = (weights * (counts[None, :] - means[:, None])).sum(axis=1)
    np.testing.assert_allclose(deviation, oracle, rtol=1e-9, atol=1e-13)
    closed = np.exp(-means[1:]) * (1.0 + expi(means[1:]) - np.log(means[1:]) - np.euler_gamma)
    np.testing.assert_allclose(weight[1:], closed, rtol=1e-12)
    for edge in expected_weighting(np.array([-3.0, 1e15])):
        assert np.isfinite(edge).all()
    assert expected_weighting(np.array([-3.0]))[1][0] == 0.0


def _fit(
    expected: Vector, model: FitModel, *, axis: Vector, seed: int = 1, declared: bool = True
) -> FitResult:
    counts = np.random.default_rng(seed).poisson(expected).astype(np.float64)
    data = FitData(
        x=tuple(axis.tolist()),
        y=tuple(counts.tolist()),
        sigma=tuple(np.sqrt(np.maximum(counts, 1.0)).tolist()),
        axis_unit="eV",
        value_unit="counts",
        noise="counts" if declared else None,
    )
    return fit_spectrum(FitRequest(model=model, data=data))


def _warning(result: FitResult) -> LowCountsWarning:
    (found,) = (w for w in result.warnings if isinstance(w, LowCountsWarning))
    return found


def test_the_predicted_shift_is_the_bias_scipy_measures() -> None:
    """At 50 counts without a background the mean scipy fit and the prediction agree.

    scipy fits 300 spectra with the same weights; its mean area is 4 to 5 % too small. The
    prediction comes from one fit of the rounded expectation.
    """
    axis = np.linspace(-10.0, 10.0, 201)
    expected = 40.0 * np.exp(-0.5 * axis**2)

    def curve(p: Vector) -> Vector:
        return p[0] * np.exp(-0.5 * ((axis - p[1]) / p[2]) ** 2)

    areas = []
    for seed in range(300):
        counts = np.random.default_rng(seed).poisson(expected)
        sigma = np.sqrt(np.maximum(counts, 1))
        found = least_squares(
            lambda p, y=counts, s=sigma: (curve(p) - y) / s, np.array([40.0, 0.0, 1.0])
        )
        areas.append(found.x[0] * found.x[2] / 40.0)
    bias = 1.0 - float(np.mean(areas))
    shift = _warning(_fit(expected, FitModel(components=(_peak(40.0),)), axis=axis)).shift
    assert shift == pytest.approx(bias, abs=0.01)
    assert shift > SHIFT_LIMIT


def test_only_the_low_peak_of_two_is_named_and_no_background_of_zero() -> None:
    axis = np.linspace(-10.0, 30.0, 401)
    strong = 5000.0 * np.exp(-0.5 * axis**2)
    expected = strong + 5.0 * np.exp(-0.5 * (axis - 20.0) ** 2)
    weak = _peak(5.0, center=20.0).model_copy(update={"id": "weak"})
    model = FitModel(
        components=(
            _peak(5000.0),
            weak,
            ConstantBackground(id="bg", c=ParameterSpec(value=0.0)),
        )
    )
    warning = _warning(_fit(expected, model, axis=axis))
    assert warning.components == ("weak",)
    assert "weak by up to" in warning.message


def _constant(level: float) -> ConstantBackground:
    return ConstantBackground(id="bg", c=ParameterSpec(value=level))


AXIS: Final = np.linspace(0.0, 20.0, 201)
LINE: Final = LinearBackground(
    id="bg", slope=ParameterSpec(value=0.4), intercept=ParameterSpec(value=2.0)
)
SATURATION: Final = SaturatingExponential(
    id="bg", amplitude=ParameterSpec(value=4.0, min=0.0), rate=ParameterSpec(value=0.5, min=0.0)
)


def _level(
    result: FitResult, component: ConstantBackground | LinearBackground | SaturatingExponential
) -> float:
    if isinstance(component, ConstantBackground):
        return values_of(result, component).c.value
    if isinstance(component, LinearBackground):
        return values_of(result, component).intercept.value
    return values_of(result, component).amplitude.value


@pytest.mark.parametrize(
    ("component", "expected", "true", "biased"),
    [
        (_constant(1.0), np.full(201, 1.0), 1.0, True),
        (_constant(3.0), np.full(201, 3.0), 3.0, True),
        (_constant(15.0), np.full(201, 15.0), 15.0, True),
        (_constant(5000.0), np.full(201, 5000.0), 5000.0, False),
        (LINE, 2.0 + 0.4 * AXIS, 2.0, True),
        (SATURATION, 4.0 * (1.0 - np.exp(-0.5 * AXIS)), 4.0, True),
    ],
    ids=["constant-1", "constant-3", "constant-15", "constant-5000", "line", "saturation"],
)
def test_a_background_that_is_the_whole_signal_warns_where_it_is_off(
    component: ConstantBackground | LinearBackground | SaturatingExponential,
    expected: Vector,
    true: float,
    *,
    biased: bool,
) -> None:
    """60 spectra each without a peak or an edge; the mean of one parameter is over 5 % low or not.

    The parameter is the level, the intercept or the plateau; ``true`` is its value in
    the spectra. At 5000 counts one count is a fifth of the error bar.
    """
    model = FitModel(components=(component,))
    found: list[float] = []
    warned = 0
    for seed in range(60):
        result = _fit(expected, model, axis=AXIS, seed=seed)
        found.append(_level(result, component))
        warned += _low(result)
    assert (float(np.mean(found)) / true < 0.95) == biased
    assert warned == (60 if biased else 0)


@pytest.mark.parametrize("level", [1, 3, 8, 15, 26, 27, 100, 300, 320, 600])
def test_the_shift_of_a_constant_is_the_closed_form_of_scipy(level: int) -> None:
    """Both limits are crossed where the Poisson sums of scipy cross them.

    The spectrum holds the same whole count everywhere, so the fit ends on it. The weighted mean of
    Poisson counts ends ``E[(y - mu) w] / E[w]`` away from their mean ``mu``: 4 % of the area
    between 26 and 27 counts. The error bar of a mean of 50 points is ``sqrt(mu / 50)``, so 0.4 of
    it is reached between 300 and 320 counts.
    """
    counts = np.arange(0.0, 1200.0)
    weighted = poisson.pmf(counts, level) / np.maximum(counts, 1.0)
    shift = -float((weighted * (counts - level)).sum() / weighted.sum()) / level
    flat = tuple([float(level)] * 50)
    data = FitData(
        x=tuple(range(50)),
        y=flat,
        sigma=tuple(math.sqrt(y) for y in flat),
        axis_unit="eV",
        value_unit="counts",
        noise="counts",
    )
    model = FitModel(components=(_constant(float(level)),))
    result = fit_spectrum(FitRequest(model=model, data=data))
    in_error_bars = shift * level / math.sqrt(level / 50)
    assert (shift > SHIFT_LIMIT) == (level < 27)
    assert _low(result) == (in_error_bars > ERROR_BAR_LIMIT) == (level <= 300)
    if level <= 300:
        found = _warning(result)
        assert found.shift == pytest.approx(shift, rel=1e-5)
        assert (f"shift bg by up to {shift:.0%} of its value;" in found.message) == (level < 27)
        assert "area" not in found.message


@pytest.mark.parametrize(
    ("top", "level", "named"),
    [
        (1000.0, 0.0, None),
        (1000.0, 1.0, ("bg",)),
        (1000.0, 4.0, ("bg",)),
        (1000.0, 11.0, ("bg",)),
        (1000.0, 20.0, ("bg",)),
        (1000.0, 200.0, ("bg",)),
        (1000.0, 3000.0, None),
        (20.0, 4.0, ("bg",)),
        (5.0, 1.0, ("p", "bg")),
    ],
)
def test_a_background_beside_a_peak_is_named_where_its_own_value_is_off(
    top: float, level: float, named: tuple[str, ...] | None
) -> None:
    """20 spectra each: a level that is more than 0.4 of its error bar low is named.

    Without counts the weighting shifts nothing, and at 3000 counts one count is a quarter of the
    error bar.
    """
    axis = np.linspace(-10.0, 10.0, 201)
    expected = top * np.exp(-0.5 * axis**2) + level
    for seed in range(20):
        result = _fit(expected, _model(top, level), axis=axis, seed=seed)
        assert _low(result) == (named is not None)
        if named is not None:
            found = _warning(result)
            assert found.components == named
            both = "% of the area (for a constant: of its value);" in found.message
            assert both == (named == ("p", "bg"))


@pytest.mark.parametrize("line", [_peak(5.0), LINE])
def test_the_shift_of_a_peak_or_a_line_is_a_share_of_its_area(
    line: GaussianPeak | LinearBackground,
) -> None:
    alone = FitModel(components=(line,))
    expected = 5.0 * np.exp(-0.5 * AXIS**2) if isinstance(line, GaussianPeak) else 2 + 0.4 * AXIS
    message = _warning(_fit(expected, alone, axis=AXIS)).message
    assert re.search(r"by up to \d+% of the area;", message)


def test_a_background_beside_a_fixed_peak_is_judged_as_the_whole_signal() -> None:
    """A peak the fit cannot move tells nothing about the counts, so the level of 15 is named."""
    axis = np.linspace(-10.0, 10.0, 201)
    fixed = GaussianPeak(
        id="p",
        amplitude=ParameterSpec(value=50.0, vary=False),
        center=ParameterSpec(value=0.0, vary=False),
        sigma=ParameterSpec(value=1.0, vary=False),
    )
    expected = 50.0 * np.exp(-0.5 * axis**2) + 15.0
    model = FitModel(components=(fixed, _constant(15.0)))
    assert _warning(_fit(expected, model, axis=axis)).components == ("bg",)
    beside_a_peak = _warning(_fit(expected, _model(50.0, 15.0), axis=axis))
    assert beside_a_peak.message.startswith("bg reads about one count low")


def test_the_limit_in_error_bars_follows_from_the_release_rule() -> None:
    """The 68 % interval holds the truth in at least 64 %, so at most 0.42642 error bars off."""
    off = np.linspace(0.0, 1.0, 100_001)
    holds = norm.cdf(1.0 - off) - norm.cdf(-1.0 - off)
    largest = off[holds >= 0.64].max()
    assert largest == pytest.approx(0.42642, abs=1e-5)
    assert math.floor(10 * largest) / 10 == ERROR_BAR_LIMIT


@pytest.mark.parametrize(
    ("top", "level", "warns"), [(80.0, 20.0, True), (1000.0, 100.0, True), (1000.0, 3000.0, False)]
)
def test_the_background_ladder_warns_once_in_one_line_where_the_error_bar_is_too_small(
    top: float, level: float, *, warns: bool
) -> None:
    """300 spectra each: with the warning the interval of the background fails, without it holds.

    The peak, which the warning expects to move by at most 0.4 of its error bar, keeps its 68 %
    coverage in both cases.
    """
    axis = np.linspace(-10.0, 10.0, 201)
    expected = top * np.exp(-0.5 * axis**2) + level
    truth = {"area": top * math.sqrt(2.0 * math.pi)}
    held = {"bg": 0, "area": 0}
    for seed in range(300):
        result = _fit(expected, _model(top, level), axis=axis, seed=seed)
        found = [w for w in result.warnings if isinstance(w, LowCountsWarning)]
        assert len(found) == warns
        if warns:
            assert found[0].components == ("bg",)
            assert "\n" not in found[0].message
            for words in ("reads about one count low", STEADY, NO_POISSON_FIT):
                assert words in found[0].message
        (area,) = (q for q in result.derived if q.quantity == "area")
        assert area.value is not None
        assert isinstance(area.sigma, Sigma)
        held["area"] += abs(area.value - truth["area"]) < area.sigma.value
        (row,) = (p for p in result.outcome.parameters if p.name.startswith("bg."))
        sigma = result.sigmas.of(row.name).sigma
        assert isinstance(sigma, Sigma)
        held["bg"] += abs(row.value - level) < sigma.value
    assert 0.60 <= held["area"] / 300 <= 0.76
    assert (held["bg"] / 300 >= 0.60) is not warns


@pytest.mark.parametrize(("level", "named"), [(0.0, ("s",)), (5.0, ("bg",)), (50.0, None)])
def test_two_backgrounds_without_a_peak_are_judged_one_by_one(
    level: float, named: tuple[str, ...] | None
) -> None:
    """Each is judged by its own error bar and area.

    Alone, the plateau of 1000 counts reads one count low against an error bar of about two. A level
    beside it shares the shift with it: at 5 counts it is the one that is off, at 50 neither is.
    """
    saturation = SATURATION.model_copy(
        update={"id": "s", "amplitude": ParameterSpec(value=1000.0, min=0.0)}
    )
    expected = 1000.0 * (1.0 - np.exp(-0.5 * AXIS)) + level
    model = FitModel(components=(saturation, _constant(level)))
    result = _fit(expected, model, axis=AXIS)
    assert _low(result) == (named is not None)
    if named is not None:
        assert _warning(result).components == named


def test_a_background_beside_another_one_has_the_limit_of_a_peak() -> None:
    """A level of 15 reads 4 to 10 % low: over the limit without a peak, not over the wider one."""
    saturation = SATURATION.model_copy(
        update={"id": "s", "amplitude": ParameterSpec(value=1000.0, min=0.0)}
    )
    expected = 1000.0 * (1.0 - np.exp(-0.5 * AXIS)) + 15.0
    model = FitModel(components=(saturation, _constant(15.0)))
    warning = _warning(_fit(expected, model, axis=AXIS))
    assert SHIFT_LIMIT < warning.shift < BACKGROUND_LIMIT
    assert "it is expected to shift bg by up to" in warning.message


def test_the_fit_of_one_spectrum_names_all_its_low_components_in_the_sentence() -> None:
    """Only a joint fit shortens the list; six low peaks of one spectrum are all named."""
    axis = np.linspace(0.0, 120.0, 601)
    peaks = tuple(
        _peak(5.0, center=10.0 + 20.0 * at).model_copy(update={"id": f"p{at}"}) for at in range(6)
    )
    expected = sum(5.0 * np.exp(-0.5 * (axis - 10.0 - 20.0 * at) ** 2) for at in range(6))
    warning = _warning(_fit(np.asarray(expected), FitModel(components=peaks), axis=axis))
    assert warning.components == ("p0", "p1", "p2", "p3", "p4", "p5")
    assert "shift p0, p1, p2, p3, p4, p5 by up to" in warning.message


def test_a_merge_with_undeclared_counts_is_declared_no_more_and_says_so() -> None:
    """The merged signal names the lost declaration in its metadata, and its fit does not warn."""
    axis = np.arange(30.0)
    counts = np.random.default_rng(3).poisson(6.0, 30).astype(np.float64)
    declared = _read(axis, counts)
    table = _table(axis, counts, np.sqrt(np.maximum(counts, 1.0)))
    with_sigma = PLAIN.model_copy(update={"value_indices": (1,), "sigma_indices": (2,)})
    (plain,) = read_columns(table, path="a.dat", options=with_sigma).signals
    documents: dict[str, Document] = {content_hash(s): s for s in (declared, plain)}
    merged = Merge(sources=tuple(documents)).run(documents.__getitem__).signal
    assert fit_data_from_signal(merged).noise is None
    assert [(item.key, item.value) for item in merged.metadata.items] == [
        ("noise_model[*]", "counts")
    ]


def test_a_tied_peak_moves_with_the_peak_it_follows() -> None:
    """Both peaks of a doublet with one free height are low, so both are named."""
    axis = np.linspace(-10.0, 30.0, 401)
    expected = 6.0 * np.exp(-0.5 * axis**2) + 3.0 * np.exp(-0.5 * (axis - 20.0) ** 2)
    held = ParameterSpec(value=1.0, vary=False)
    first = _peak(6.0).model_copy(
        update={"center": ParameterSpec(value=0.0, vary=False), "sigma": held}
    )
    second = GaussianPeak(
        id="q",
        amplitude=ParameterSpec(value=3.0, vary=False),
        center=ParameterSpec(value=20.0, vary=False),
        sigma=held,
    )
    tie = RatioTie(target=second.ref.amplitude, source=first.ref.amplitude, factor=0.5)
    model = FitModel(components=(first, second), ties=(tie,))
    assert _warning(_fit(expected, model, axis=axis)).components == ("p", "q")


def test_undeclared_data_with_the_same_sigma_warn_and_fixed_models_do_not() -> None:
    axis = np.linspace(-10.0, 10.0, 201)
    expected = 5.0 * np.exp(-0.5 * axis**2)
    model = FitModel(components=(_peak(5.0),))
    assert _low(_fit(expected, model, axis=axis))
    assert _low(_fit(expected, model, axis=axis, declared=False))
    fixed = GaussianPeak(
        id="p",
        amplitude=ParameterSpec(value=5.0, vary=False),
        center=ParameterSpec(value=0.0, vary=False),
        sigma=ParameterSpec(value=1.0, vary=False),
    )
    for declared in (True, False):
        still = _fit(expected, FitModel(components=(fixed,)), axis=axis, declared=declared)
        assert not _low(still)


# counts that nobody declared

LOW_AXIS: Final = np.linspace(-10.0, 10.0, 201)


def _low_counts(top: float = 5.0) -> Vector:
    expected = top * np.exp(-0.5 * LOW_AXIS**2) + 0.2
    return np.random.default_rng(1).poisson(expected).astype(np.float64)


def _undeclared(
    y: Vector, sigma: Vector, *, masked: tuple[int, ...] = (), start: float = 5.0
) -> FitResult:
    data = FitData(
        x=tuple(LOW_AXIS.tolist()),
        y=tuple(y.tolist()),
        sigma=tuple(sigma.tolist()),
        masked=masked,
        axis_unit="eV",
        value_unit="counts",
    )
    return fit_spectrum(FitRequest(model=_model(start, 0.2), data=data))


def _root(y: Vector) -> Vector:
    return np.sqrt(np.maximum(y, 1.0))


def test_undeclared_low_counts_get_a_guess_and_the_numbers_of_the_declared_fit() -> None:
    """The guess names the same components and shift; every number of the fit is the same."""
    expected = 5.0 * np.exp(-0.5 * LOW_AXIS**2) + 0.2
    model = _model(5.0, 0.2)
    declared = _fit(expected, model, axis=LOW_AXIS)
    guessed = _fit(expected, model, axis=LOW_AXIS, declared=False)
    known, guess = _warning(declared), _warning(guessed)
    assert (guess.components, guess.shift) == (known.components, known.shift)
    for words in (
        "look like raw counts with errors from the root of the count",
        "not declared as counts; if they are, the counts are too low",
        'read them with noise="counts" and without a sigma column',
        "this alone does not remove the shift",
        "count longer, or sum neighbouring points before the fit (regrid with bin_sum)",
    ):
        assert words in guess.message
        assert words not in known.message
    assert "Poisson" not in guess.message.replace("and SpectraFit has no Poisson fit", "")
    assert "do not rely" not in guess.message
    assert "\n" not in guess.message
    numbers = {"outcome", "uncertainty", "sigmas", "derived", "stationarity"}
    assert guessed.model_dump_json(include=numbers) == declared.model_dump_json(include=numbers)
    assert guessed.request.data.noise is None
    assert "noise" not in guessed.request.data.model_dump()


def test_an_undeclared_background_reads_low_and_promises_no_fit() -> None:
    result = _fit(np.full(201, 100.0), FitModel(components=(_constant(100.0),)), axis=AXIS)
    guessed = _fit(
        np.full(201, 100.0),
        FitModel(components=(_constant(100.0),)),
        axis=AXIS,
        declared=False,
    )
    assert NO_POISSON_FIT in _warning(result).message
    message = _warning(guessed).message
    assert "bg reads about one count low" in message
    assert NO_POISSON_FIT not in message


@pytest.mark.parametrize("declared", [True, False])
@pytest.mark.parametrize(
    ("top", "level", "named"), [(27.0, 6.0, ("bg",)), (5.0, 1.0, ("p", "bg")), (5.0, 0.0, ("p",))]
)
def test_a_background_off_by_a_large_part_of_its_area_is_also_said_to_read_low(
    top: float, level: float, named: tuple[str, ...], *, declared: bool
) -> None:
    """Above the limit of the area the text keeps the size in counts and the lasting remedy."""
    components = (_peak(top), _constant(level)) if level else (_peak(top),)
    expected = top * np.exp(-0.5 * LOW_AXIS**2) + level
    model = FitModel(components=components)
    warning = _warning(_fit(expected, model, axis=LOW_AXIS, declared=declared))
    assert warning.components == named
    reads = (
        r"; the background named here reads about (one count|0\.\d+ counts) low, "
        "because raw counts are weighted by themselves"
    )
    assert bool(re.search(reads, warning.message)) == bool(level)
    assert (NO_POISSON_FIT in warning.message) == (declared and bool(level))
    assert STEADY not in warning.message
    assert "error bar allows" not in warning.message


def test_the_text_names_no_release_and_promises_no_untouched_peak() -> None:
    for top, level in ((900.0, 200.0), (27.0, 6.0), (5.0, 0.2)):
        expected = top * np.exp(-0.5 * LOW_AXIS**2) + level
        for declared in (True, False):
            result = _fit(expected, _model(top, level), axis=LOW_AXIS, declared=declared)
            message = _warning(result).message
            assert not re.search(r"\d\.\d\.\d|not affected", message)


@pytest.mark.parametrize(
    ("counts", "words"),
    [
        (-0.0123, "0.012 counts low"),
        (-0.74, "0.74 counts low"),
        (-0.75, "one count low"),
        (-1.49, "one count low"),
        (-1.5, "1.5 counts low"),
        (2.0, "2 counts high"),
        (-9.96, "10 counts low"),
        (-99.4, "99 counts low"),
        (-99.6, "100 counts low"),
        (-168.0, "170 counts low"),
        (-12345.0, "12000 counts low"),
    ],
)
def test_the_size_of_a_shift_is_a_plain_number_of_counts(counts: float, words: str) -> None:
    offsets = {"bg": (0.01, counts)}
    text = _message({}, offsets, most=1, steady=False, declared=True)
    assert f"bg reads about {words}, more than its error bar allows for" in text


def test_a_result_with_the_old_sentence_opens_and_keeps_its_content_id() -> None:
    """The sentence is free text of the fit and no part of what a project stores."""
    expected = 900.0 * np.exp(-0.5 * LOW_AXIS**2) + 200.0
    result = _fit(expected, _model(900.0, 200.0), axis=LOW_AXIS)
    old = "bg reads about one count low; peak position and area are not affected"
    body = json.loads(result.model_dump_json())
    (mine,) = (w for w in body["warnings"] if w["kind"] == "low_counts")
    mine["message"] = old
    read = FitResult.model_validate_json(json.dumps(body))
    assert _warning(read).message == old
    operation = OperationRef(name="fit", digest="sha256:" + "2" * 64)
    ids = {
        content_hash(
            modelled_result(
                fit,
                parents=("sha256:" + "1" * 64,),
                operation=operation,
                parent_conditions=((),),
            )
        )
        for fit in (result, read)
    }
    assert len(ids) == 1


def test_undeclared_high_counts_do_not_warn() -> None:
    """At 1000 counts in the peak on 5000 both components stay within the limits."""
    expected = 1000.0 * np.exp(-0.5 * LOW_AXIS**2) + 5000.0
    result = _fit(expected, _model(1000.0, 5000.0), axis=LOW_AXIS, declared=False)
    assert not _low(result)


@pytest.mark.parametrize(
    ("change", "warns"),
    [
        ("root", True),
        ("power", True),
        ("last bit", False),
        ("rounded", False),
        ("single", False),
        ("zero has 0.5", False),
        ("fraction", False),
        ("negative", False),
        ("scaled", False),
        ("expected", False),
        ("constant", False),
    ],
)
def test_only_the_exact_root_of_whole_counts_is_taken_for_counts(
    change: str, *, warns: bool
) -> None:
    """One row per way to miss the rule; one point is enough.

    | values | errors | warns |
    |---|---|---|
    | whole, >= 0 | root, bit for bit, by `numpy.sqrt` or ``** 0.5`` | yes |
    | whole, >= 0 | root, one point a bit away | no |
    | whole, >= 0 | root rounded to four digits, or in single precision | no |
    | whole, >= 0 | another floor at a count of 0 | no |
    | one is a fraction, or negative | its own root | no |
    | half the counts | half the root | no |
    | whole, >= 0 | root of the expected count; or the same everywhere | no |
    """
    y = _low_counts()
    sigma = _root(y)
    if change == "power":
        sigma = np.maximum(y, 1.0) ** 0.5
    elif change == "last bit":
        sigma[100] = np.nextafter(sigma[100], 9.0)
    elif change == "rounded":
        sigma = np.round(sigma, 4)
    elif change == "single":
        sigma = sigma.astype(np.float32).astype(np.float64)
    elif change == "zero has 0.5":
        sigma[y == 0.0] = 0.5
    elif change in {"fraction", "negative"}:
        y[0] = 2.5 if change == "fraction" else -1.0
        sigma = _root(y)
    elif change == "scaled":
        y, sigma = y / 2.0, sigma / 2.0
    elif change == "expected":
        sigma = _root(5.0 * np.exp(-0.5 * LOW_AXIS**2) + 0.2)
    elif change == "constant":
        sigma = np.ones_like(y)
    assert _low(_undeclared(y, sigma)) == warns


@pytest.mark.parametrize(("most", "warns"), [(1.0, False), (2.0, True)])
def test_counts_of_0_and_1_say_nothing_about_a_sigma_of_1(most: float, *, warns: bool) -> None:
    """A sigma of 1 everywhere is the root of 0 and 1 by accident; one count of 2 settles it.

    The declared fit of the same values warns in both cases, so only the recognition differs.
    """
    y = np.minimum(_low_counts(1.0), 1.0)
    y[100] = most
    model = _model(1.0, 0.2)
    fields = dict(_undeclared(y, _root(y), start=1.0).request.data) | {"noise": "counts"}
    declared = fit_spectrum(FitRequest(model=model, data=FitData.model_validate(fields)))
    assert _low(declared)
    assert _low(_undeclared(y, _root(y), start=1.0)) == warns


def test_a_masked_point_does_not_decide_what_the_data_look_like() -> None:
    y = _low_counts()
    sigma = _root(y)
    y[0], sigma[0], y[1], sigma[1] = math.nan, math.nan, 0.5, 7.0
    assert _low(_undeclared(y, sigma, masked=(0, 1)))
    y[0], sigma[0] = 0.0, 1.0
    assert not _low(_undeclared(y, sigma, masked=(0,)))


@given(
    counts=st.lists(st.integers(min_value=0, max_value=2**53), min_size=2, max_size=20),
    place=st.integers(min_value=0, max_value=19),
)
def test_any_whole_counts_with_their_root_look_like_counts_until_one_bit_moves(
    counts: list[int], place: int
) -> None:
    """Read back from text in full precision, the root of `math.sqrt` is the root of the rule."""
    sigma = [float(repr(math.sqrt(max(count, 1)))) for count in counts]
    axis = tuple(float(i) for i in range(len(counts)))
    data = FitData(x=axis, y=tuple(counts), sigma=tuple(sigma), axis_unit="1", value_unit="1")
    assert _look_like_counts(data) == (len(set(sigma)) > 1)
    at = place % len(counts)
    sigma[at] = math.nextafter(sigma[at], math.inf)
    moved = FitData(x=axis, y=tuple(counts), sigma=tuple(sigma), axis_unit="1", value_unit="1")
    assert not _look_like_counts(moved)


@pytest.mark.parametrize(
    ("height", "level", "bias", "coverage", "warned"),
    [
        (4.75, 0.25, (-0.32, -0.24), (0.0, 0.12), 300),
        (1000.0, 5000.0, (-0.01, 0.01), (0.60, 0.76), 0),
    ],
    ids=["low", "high"],
)
def test_undeclared_counts_warn_where_the_area_misses_the_truth(
    height: float,
    level: float,
    bias: tuple[float, float],
    coverage: tuple[float, float],
    warned: int,
) -> None:
    """300 Poisson spectra of a known peak per level, fitted without a declaration.

    The interval is the estimate and its error bar; at 300 fits a coverage of 68 % scatters by
    0.027, so three of these to each side pass.
    """
    expected = height * np.exp(-0.5 * LOW_AXIS**2) + level
    truth = height * math.sqrt(2.0 * math.pi)
    areas: list[float] = []
    held = low = 0
    for seed in range(300):
        result = _fit(expected, _model(height, level), axis=LOW_AXIS, seed=seed, declared=False)
        (area,) = (q for q in result.derived if q.quantity == "area")
        assert area.value is not None
        assert isinstance(area.sigma, Sigma)
        areas.append(area.value)
        held += abs(area.value - truth) < area.sigma.value
        low += _low(result)
    assert bias[0] < float(np.mean(areas)) / truth - 1.0 < bias[1]
    assert coverage[0] <= held / 300 <= coverage[1]
    assert low == warned


def test_summing_neighbours_makes_the_shift_smaller_and_keeps_the_declaration() -> None:
    """What the message advises: read as counts and summed by 5, the bias falls below a third.

    The regrid keeps the declaration, so the sum is judged again and still warns at 5 counts.
    """
    expected = 4.75 * np.exp(-0.5 * LOW_AXIS**2) + 0.25
    truth = 4.75 * math.sqrt(2.0 * math.pi)
    biases = {1: 0.0, 5: 0.0}
    for seed in range(60):
        counts = np.random.default_rng(seed).poisson(expected).astype(np.float64)
        signal = _read(LOW_AXIS, counts)
        step = Regrid(source=content_hash(signal), method="bin_sum", target=BinFactor(factor=(5,)))
        summed, _ = regrid_signal(step, signal)
        assert fit_data_from_signal(summed).noise == "counts"
        for factor, each in ((1, signal), (5, summed)):
            result = fit_signal(each, _model(4.0 * factor, 0.25 * factor))
            assert _low(result)
            (area,) = (q.value for q in result.derived if q.quantity == "area")
            assert area is not None
            biases[factor] += (area / factor / truth - 1.0) / 60
    assert biases[1] < -0.2
    assert abs(biases[5]) < abs(biases[1]) / 3.0


def test_a_masked_point_does_not_change_the_prediction() -> None:
    """A masked point without a value leaves the warning of the other points as it is."""
    axis = np.linspace(-10.0, 10.0, 201)
    counts = np.random.default_rng(1).poisson(5.0 * np.exp(-0.5 * axis**2)).astype(np.float64)
    sigma = np.sqrt(np.maximum(counts, 1.0))
    extra = FitData(
        x=(*axis.tolist(), 10.0),
        y=(*counts.tolist(), math.nan),
        sigma=(*sigma.tolist(), math.nan),
        masked=(201,),
        axis_unit="eV",
        value_unit="counts",
        noise="counts",
    )
    model = FitModel(components=(_peak(5.0),))
    plain = _warning(_fit(5.0 * np.exp(-0.5 * axis**2), model, axis=axis))
    masked = _warning(fit_spectrum(FitRequest(model=model, data=extra)))
    assert masked.shift == pytest.approx(plain.shift, rel=1e-6)


def test_the_warning_survives_json_and_a_batch_worker() -> None:
    """A result read back holds the same typed warning, and a shard item keeps the declaration."""
    axis = np.linspace(-10.0, 10.0, 201)
    model = FitModel(components=(_peak(5.0),))
    result = _fit(5.0 * np.exp(-0.5 * axis**2), model, axis=axis)
    back = FitResult.model_validate_json(result.model_dump_json())
    assert _warning(back) == _warning(result)
    item = work_item(0, "a", new_run_id(), 0, result.request.data)
    assert WorkItem.model_validate_json(item.model_dump_json()).fit_data() == result.request.data
    plain = result.request.data.model_copy(update={"noise": None})
    assert '"noise"' not in plain.model_dump_json()
    assert '"noise"' not in work_item(0, "a", new_run_id(), 0, plain).model_dump_json()


def test_counts_without_a_sigma_are_no_fit_input() -> None:
    with pytest.raises(ValueError, match="need the sigma"):
        FitData(x=(0.0, 1.0), y=(1.0, 2.0), axis_unit="1", value_unit="1", noise="counts")


def test_a_preparation_keeps_the_declaration_only_while_the_values_are_counts() -> None:
    """Masked, merged and summed counts stay declared; a difference or a smoothed curve does not."""
    axis = np.arange(30.0)
    draws = np.random.default_rng(3).poisson(6.0, (2, 30)).astype(np.float64)
    one, two = (_read(axis, row) for row in draws)
    documents: dict[str, Document] = {content_hash(s): s for s in (one, two)}
    first, second = documents

    def fetch(content_id: str) -> Document:
        return documents[content_id]

    kept = (
        Mask(source=first, methods=(ValueRange(hi=1e9),), reason="all").run(fetch).signal,
        Merge(sources=(first, second)).run(fetch).signal,
        Combine(source=first, other=second, operation="sum", ratio_floor=0.1).run(fetch).signal,
    )
    for signal in kept:
        assert fit_data_from_signal(signal).noise == "counts"
    lost = (
        Combine(source=first, other=second, operation="difference", ratio_floor=0.1)
        .run(fetch)
        .signal,
        Combine(source=first, other=second, operation="ratio", ratio_floor=0.1).run(fetch).signal,
        Combine(source=first, other=second, operation="sum", ratio_floor=0.1, scale=2.0)
        .run(fetch)
        .signal,
        Smooth(source=first, method=MovingAverage(window=3)).run(fetch).signal,
    )
    for signal in lost:
        assert signal.metadata.declared_noise() is None


def test_counts_read_fitted_committed_and_closed_verify_in_a_replay(tmp_path: Path) -> None:
    """The declaration reaches the replay of the closed report, which reads the file again."""
    root = _project(tmp_path)
    axis = np.linspace(-10.0, 10.0, 201)
    counts = np.random.default_rng(2).poisson(50.0 * np.exp(-0.5 * axis**2) + 20.0)
    (root / "peak.dat").write_bytes(_table(axis, counts.astype(np.float64)))
    session, path = sf.open_project(root), ProjectPath.model_validate("peak.dat")
    (source,) = sf.read(path=path, options=COUNTS, project=session).content_ids
    model = _model(40.0, 20.0)
    result = sf.fit(source=source, model=model, project=session)
    assert result.request.data.noise == "counts"
    assert result.result_id is not None
    sf.commit(target=result.result_id, project=session)
    closed = sf.close_report(
        target=result.result_id,
        sources=(LonghandSource(path=path, options=COUNTS),),
        model=model,
        project=session,
    )
    script = root / closed.files[0].path
    done = subprocess.run(  # noqa: S603  # our own interpreter on the script the close wrote
        [sys.executable, str(script)], cwd=root, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stdout + done.stderr


# the doors

NOTEBOOK: Final = """
import marimo

app = marimo.App()


@app.cell
def _():
    import spectrafit as sf
    from spectrafit.notebook.marimo import notebook_project
    from spectrafit.reading.columns import ColumnsOptions
    from spectrafit.steps.paths import ProjectPath

    project = notebook_project()
    options = ColumnsOptions(axis_unit="eV", value_unit="counts", noise="counts")
    read = sf.read(
        path=ProjectPath.model_validate("counts.csv"), options=options, project=project
    )
    print("ID", *read.content_ids)
    return


if __name__ == "__main__":
    app.run()
"""


def _by_python(root: Path) -> str:
    path = ProjectPath.model_validate("counts.csv")
    (made,) = sf.read(path=path, options=COUNTS, project=sf.open_project(root)).content_ids
    return made


def _by_cli(root: Path, capsys: pytest.CaptureFixture[str]) -> str:
    options = '{"axis_unit": "eV", "value_unit": "counts", "noise": "counts"}'
    read = ("read", "read", "--project", str(root), "--path", "counts.csv")
    assert run_cli(app, [*read, "--options", options, "--yes", "--json"]) == codes.OK
    (made,) = json.loads(capsys.readouterr().out)["planned"]["documents"]
    return str(made)


def _by_notebook(root: Path) -> str:
    notebook = root / "notebook.py"
    notebook.write_text(NOTEBOOK, encoding="utf-8")
    done = subprocess.run(  # noqa: S603  # our own interpreter on the file written above
        [sys.executable, str(notebook)], cwd=root, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    (line,) = (text for text in done.stdout.splitlines() if text.startswith("ID "))
    return line.removeprefix("ID ")


async def _by_mcp(root: Path) -> str:
    session = open_project(root, policy=PathPolicy.STRICT)
    options = {"axis_unit": "eV", "value_unit": "counts", "noise": "counts"}
    step = {"path": "counts.csv", "options": options}
    file_tool_proposal(session, "read_read_commit", step)
    async with Client(
        build_server(project=session, gate=ApprovalGate(agent_commits=True))
    ) as client:
        dry = await client.call_tool("read_read_commit", {"step": step})
        assert dry.structured_content is not None
        token = dry.structured_content["confirm_token"]
        done = await client.call_tool("read_read_commit", {"step": step, "confirm_token": token})
    assert done.structured_content is not None
    (made,) = done.structured_content["planned"]["documents"]
    return str(made)


@pytest.mark.anyio
async def test_doors_of_python_command_line_notebook_and_mcp_store_one_signal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each door reads the file in a project of its own, and stores the same bytes under one id."""
    roots = {name: _project(tmp_path, name) for name in ("python", "cli", "notebook", "mcp")}
    made = {
        "python": _by_python(roots["python"]),
        "cli": _by_cli(roots["cli"], capsys),
        "notebook": _by_notebook(roots["notebook"]),
        "mcp": await _by_mcp(roots["mcp"]),
    }
    assert len(set(made.values())) == 1
    assert made["python"] != ID_BEFORE
    objects = [_objects(root) for root in roots.values()]
    assert all(stored == objects[0] for stored in objects)
    assert b'"noise_model"' in objects[0][made["python"]]


def test_an_ensemble_refused_for_low_counts_says_so() -> None:
    """Without the reason a user would look for failed fits, which there are none of."""
    axis = np.linspace(-10.0, 10.0, 101)
    model = _model(5.0, 1.0)
    items = [
        BatchItem(
            label=f"r{k}",
            data=_fit(5.0 * np.exp(-0.5 * axis**2) + 1.0, model, axis=axis, seed=k).request.data,
        )
        for k in range(5)
    ]
    table = run_batch(items, model)
    with pytest.raises(CorrelationLensError) as caught:
        ensemble_from_table(table)
    assert "only 0 row(s) of the batch are ok; 5 left out for low counts" in str(caught.value)
    assert "count longer or sum neighbouring points" in str(caught.value)
