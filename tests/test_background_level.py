"""The level of a linear background at the middle of the data, with an error that is right.

The intercept is the value at ``x = 0``, far outside a spectrum. The oracle is the same fit on an
axis moved so that 0 is the middle of the data: its intercept is the level and the error the fit
shows for it is the error of the level, with nothing of the formula under test.
"""

from collections.abc import Callable
from typing import Final

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import spectrafit as sf
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.fitting import FitData, FitRequest, FitResult, LmSettings, TrfSettings, fit_spectrum
from spectrafit.fitting.background_level import (
    LEAST_SHARE,
    BackgroundLevel,
    background_levels,
    levels_beside,
)
from spectrafit.fitting.joint import fit_joint, name_in_spectrum
from spectrafit.fitting.types import (
    JointFitResult,
    JointInput,
    JointRequest,
    ParameterSigma,
    ParameterSigmas,
)
from spectrafit.model.components import (
    ComponentModel,
    FitModel,
    GaussianPeak,
    LinearBackground,
    LinearTerm,
    LinearTie,
    ParameterSpec,
    qualified,
)
from spectrafit.notebook import mime_bundle
from spectrafit.project.session import ProjectSession, init_project, open_project
from spectrafit.project.tiers import RawSignal, SourceFile
from spectrafit.project.uncertainty import Covariance, NoSigma, Sigma
from spectrafit.steps.paths import PathPolicy

LEVEL: Final = 240.0
SLOPE: Final = 1.5
SPAN: Final = 20.0


def _values(points: int = 101) -> tuple[list[float], list[float]]:
    """Draw a line and a peak around 0 with noise of 1.

    Returns:
        tuple[list[float], list[float]]: The distance from the middle and the values.
    """
    away = np.linspace(-SPAN / 2.0, SPAN / 2.0, points)
    clean = LEVEL + SLOPE * away + 30.0 * np.exp(-0.5 * ((away - 3.0) / 1.2) ** 2)
    noise = np.random.default_rng(1).normal(0.0, 1.0, points)
    return [float(a) for a in away], [float(v) for v in clean + noise]


def _data(middle: float, *, weighted: bool = True, masked: tuple[int, ...] = ()) -> FitData:
    away, values = _values()
    return FitData(
        x=tuple(middle + a for a in away),
        y=tuple(values),
        sigma=(1.0,) * len(away) if weighted else None,
        masked=masked,
        axis_unit="eV",
        value_unit="counts",
    )


def _line(middle: float, slope: ParameterSpec | None = None) -> LinearBackground:
    return LinearBackground(
        id="bg",
        slope=slope or ParameterSpec(value=SLOPE),
        intercept=ParameterSpec(value=LEVEL - SLOPE * middle),
    )


def _peak(middle: float) -> GaussianPeak:
    return GaussianPeak(
        id="p",
        amplitude=ParameterSpec(value=30.0),
        center=ParameterSpec(value=middle + 3.0),
        sigma=ParameterSpec(value=1.2, min=0.1),
    )


def _absent(middle: float) -> GaussianPeak:
    """Give a peak outside the data.

    Returns:
        GaussianPeak: It ends at its bound and its width has no effect.
    """
    return GaussianPeak(
        id="q",
        amplitude=ParameterSpec(value=0.0, min=0.0),
        center=ParameterSpec(value=middle - 300.0, vary=False),
        sigma=ParameterSpec(value=1.0, min=0.1),
    )


def _fit(middle: float, *, weighted: bool = True, absent: bool = False) -> FitResult:
    parts: list[ComponentModel] = [_line(middle), _peak(middle)]
    parts += [_absent(middle)] if absent else []
    model = FitModel(components=tuple(parts))
    return fit_spectrum(FitRequest(model=model, data=_data(middle, weighted=weighted)))


def _only(fit: FitResult | JointFitResult) -> BackgroundLevel:
    (level,) = background_levels(fit)
    return level


def _error(level: BackgroundLevel) -> float:
    assert isinstance(level.sigma, Sigma)
    return level.sigma.value


@pytest.mark.parametrize("absent", [False, True], ids=["whole", "absent peak"])
@pytest.mark.parametrize("weighted", [True, False], ids=["sigma", "no sigma"])
@pytest.mark.parametrize("middle", [0.0, 510.0, 7010.0, -510.0])
def test_the_level_is_the_intercept_of_the_fit_on_a_centred_axis(
    middle: float, *, weighted: bool, absent: bool
) -> None:
    """Without a sigma and with an absent peak the shown errors have a factor other than 1."""
    fit = _fit(middle, weighted=weighted, absent=absent)
    centred = _fit(0.0, weighted=weighted, absent=absent)
    intercept = qualified(_line(0.0), "intercept")
    (value,) = [p.value for p in centred.outcome.parameters if p.name == intercept]
    level = _only(fit)
    assert level.x == pytest.approx(middle)
    assert level.value == pytest.approx(value, rel=1e-7)
    assert _error(level) == pytest.approx(centred.sigmas.of(intercept).shown, rel=1e-6)
    assert (level.unit, level.axis_unit) == ("counts", "eV")
    assert level.conditional_on == centred.sigmas.of(intercept).conditional_on
    factor = fit.sigmas.factor
    assert factor is not None
    assert (factor == 1.0) is (weighted or not absent)
    assert bool(level.conditional_on) is absent


def test_the_error_of_the_level_is_far_below_that_of_the_intercept() -> None:
    """The two do not add up as independent errors: that sum would be fifty times too large."""
    fit = _fit(510.0)
    level = _only(fit)
    slope, intercept = (fit.sigmas.of(name).shown for name in (level.slope, level.intercept))
    assert slope is not None
    assert intercept is not None
    assert _error(level) < intercept / 50.0
    assert level.text == "239.91 ± 0.12 counts"
    assert level.label == "bg at x = 510 eV (middle of the data)"


@settings(max_examples=25, deadline=None)
@given(st.floats(-1e4, 1e4), st.floats(1e-2, 1e2))
def test_the_level_and_its_error_do_not_depend_on_the_place_of_the_axis(
    middle: float, scale: float
) -> None:
    """A line alone, with noise of any size: moving the axis changes neither number."""
    away, values = _values()

    def at(place: float) -> BackgroundLevel:
        data = FitData(
            x=tuple(place + a for a in away),
            y=tuple(scale * v for v in values),
            axis_unit="eV",
            value_unit="counts",
        )
        return _only(fit_spectrum(FitRequest(model=FitModel(components=(_line(0.0),)), data=data)))

    here, centred = at(middle), at(0.0)
    assert here.value == pytest.approx(centred.value, rel=1e-6)
    assert _error(here) == pytest.approx(_error(centred), rel=1e-5)


def test_masked_points_do_not_move_the_middle() -> None:
    """The first 50 of 101 points are left out, so the data begin at the middle of the axis."""
    model = FitModel(components=(_line(510.0), _peak(510.0)))
    fit = fit_spectrum(FitRequest(model=model, data=_data(510.0, masked=tuple(range(50)))))
    assert _only(fit).x == pytest.approx(515.0)


def _fixed() -> FitModel:
    slope = ParameterSpec(value=SLOPE, vary=False)
    return FitModel(components=(_line(510.0, slope), _peak(510.0)))


def _at_bound() -> FitModel:
    slope = ParameterSpec(value=1.0, max=1.0)
    return FitModel(components=(_line(510.0, slope), _peak(510.0)))


def _tied() -> FitModel:
    line, peak = _line(510.0, ParameterSpec(value=SLOPE, vary=False)), _peak(510.0)
    term = LinearTerm(source=peak.ref.amplitude, factor=0.05)
    return FitModel(
        components=(line, peak), ties=(LinearTie(target=line.ref.slope, terms=(term,)),)
    )


@pytest.mark.parametrize(
    ("model", "reason"),
    [(_fixed, "fixed"), (_at_bound, "at_bound"), (_tied, "tied")],
    ids=["fixed", "at a bound", "tied"],
)
def test_a_line_whose_slope_has_no_error_gives_the_value_and_the_reason(
    model: Callable[[], FitModel], reason: str
) -> None:
    fit = fit_spectrum(FitRequest(model=model(), data=_data(510.0)))
    level = _only(fit)
    assert level.sigma == NoSigma.model_validate({"reason": reason})
    assert level.withheld_by == level.slope
    assert level.conditional_on == ()
    assert level.text.endswith(f" counts (σ not available, {level.slope}: {reason})")
    assert level.value == pytest.approx(LEVEL, abs=10.0)


def test_an_intercept_without_an_error_is_named() -> None:
    line = _line(510.0)
    fixed = line.model_copy(update={"intercept": line.intercept.model_copy(update={"vary": False})})
    model = FitModel(components=(fixed, _peak(510.0)))
    level = _only(fit_spectrum(FitRequest(model=model, data=_data(510.0))))
    assert level.withheld_by == level.intercept
    assert level.text.endswith(f"(σ not available, {level.intercept}: fixed)")


def test_a_fit_that_did_not_end_at_rest_gives_no_error() -> None:
    """The errors of slope and intercept are taken from a whole fit, so only the rest decides."""
    fit = _fit(510.0)
    check = fit.stationarity.model_copy(update={"passed": False})
    level = _only(fit.model_copy(update={"stationarity": check}))
    assert level.sigma == NoSigma(reason="non_stationary")
    assert level.withheld_by is None
    assert level.text.endswith("(σ not available: non_stationary)")


def _own_errors(fit: FitResult, *names: str) -> FitResult:
    """Return a fit that shows its own errors for some parameters, as where no factor is known."""
    entries = tuple(
        ParameterSigma(name=p.name, sigma=p.sigma) if p.name in names else fit.sigmas.of(p.name)
        for p in fit.uncertainty.parameters
    )
    policy = ParameterSigmas.model_construct(factor=2.0, held=(), parameters=entries)
    return fit.model_copy(update={"sigmas": policy})


def test_the_own_covariance_of_the_fit_is_not_scaled_a_second_time() -> None:
    """It is on the scale of the shown errors already; the planted factor of 2 must not count."""
    fit = _fit(510.0, weighted=False)
    level = _only(fit)
    own = _only(_own_errors(fit, level.slope, level.intercept))
    assert _error(own) == pytest.approx(_error(level), rel=1e-5)
    assert isinstance(own.sigma, Sigma)
    assert own.sigma.method == "t0_covariance_scaled"


def test_errors_of_two_covariances_are_not_mixed() -> None:
    fit = _fit(510.0)
    mixed = _only(_own_errors(fit, _only(fit).slope))
    assert mixed.sigma == NoSigma(reason="no_covariance")


def _missing(_covariance: Covariance) -> None:
    return None


def _without_the_line(covariance: Covariance) -> Covariance:
    return Covariance(
        names=covariance.names[1:], matrix=tuple(row[1:] for row in covariance.matrix[1:])
    )


def _with_a_gap(covariance: Covariance) -> Covariance:
    rows = [list(row) for row in covariance.matrix]
    rows[0][1] = rows[1][0] = None
    return Covariance(names=covariance.names, matrix=tuple(tuple(row) for row in rows))


def _of_other_errors(covariance: Covariance) -> Covariance:
    scaled = tuple(tuple(None if v is None else 1.01 * v for v in row) for row in covariance.matrix)
    return Covariance(names=covariance.names, matrix=scaled)


@pytest.mark.parametrize("change", [_missing, _without_the_line, _with_a_gap, _of_other_errors])
def test_a_covariance_that_is_not_the_one_of_the_errors_gives_no_error(
    change: Callable[[Covariance], Covariance | None],
) -> None:
    fit = _fit(510.0)
    covariance = fit.outcome.covariance
    assert covariance is not None
    assert covariance.names[:2] == (_only(fit).slope, _only(fit).intercept)
    outcome = fit.outcome.model_copy(update={"covariance": change(covariance)})
    level = _only(fit.model_copy(update={"outcome": outcome}))
    assert level.sigma == NoSigma(reason="no_covariance")
    assert level.withheld_by is None


@pytest.mark.parametrize(("above", "known"), [(1.5, True), (0.5, False)])
def test_too_few_digits_give_no_error(above: float, *, known: bool) -> None:
    """The covariance leaves just more, or just less, than the least share of its two terms."""
    fit = _fit(510.0)
    level, covariance = _only(fit), fit.outcome.covariance
    assert covariance is not None
    rows = [list(row) for row in covariance.matrix]
    slope, intercept = rows[0][0], rows[1][1]
    assert slope is not None
    assert intercept is not None
    positive = level.x**2 * slope + intercept
    rows[0][1] = rows[1][0] = -(1.0 - above * LEAST_SHARE) * positive / (2.0 * level.x)
    planted = Covariance(names=covariance.names, matrix=tuple(tuple(row) for row in rows))
    outcome = fit.outcome.model_copy(update={"covariance": planted})
    found = _only(fit.model_copy(update={"outcome": outcome})).sigma
    assert isinstance(found, Sigma) is known
    if not known:
        assert found == NoSigma(reason="not_estimated")


@pytest.mark.parametrize("engine_settings", [LmSettings(), TrfSettings()], ids=["lm", "trf"])
def test_a_model_without_a_line_has_no_level(engine_settings: LmSettings | TrfSettings) -> None:
    model = FitModel(components=(_peak(510.0),))
    request = FitRequest(model=model, data=_data(510.0), settings=engine_settings)
    assert background_levels(fit_spectrum(request)) == ()


def test_a_line_that_the_outcome_does_not_list_has_no_level() -> None:
    """A display never fails on a fit whose engine left a parameter out."""
    fit = _fit(510.0)
    kept = tuple(p for p in fit.outcome.parameters if p.name != _only(fit).slope)
    outcome = fit.outcome.model_copy(update={"parameters": kept})
    assert background_levels(fit.model_copy(update={"outcome": outcome})) == ()


def test_a_fit_without_a_point_in_use_has_no_level() -> None:
    fit = _fit(510.0)
    data = fit.request.data
    masked = data.model_copy(update={"masked": tuple(range(len(data.x)))})
    request = fit.request.model_copy(update={"data": masked})
    assert background_levels(fit.model_copy(update={"request": request})) == ()


def test_the_largest_numbers_do_not_break_the_display() -> None:
    """The middle of two large places is one of them; a level beyond the numbers is left out."""
    fit = _fit(510.0, weighted=True)
    places = len(fit.request.data.x)

    def at(slope: float) -> tuple[BackgroundLevel, ...]:
        data = fit.request.data.model_copy(update={"x": (1e308,) * places})
        first, *rest = fit.outcome.parameters
        cells = (first.model_copy(update={"value": slope}), *rest)
        outcome = fit.outcome.model_copy(update={"parameters": cells})
        request = fit.request.model_copy(update={"data": data})
        return background_levels(fit.model_copy(update={"outcome": outcome, "request": request}))

    (level,) = at(0.0)
    assert level.x == 1e308
    assert level.sigma == NoSigma(reason="not_estimated")
    assert at(10.0) == ()


def test_the_two_mirrored_covariances_count_alike() -> None:
    fit = _fit(7010.0)
    covariance = fit.outcome.covariance
    assert covariance is not None
    rows = [list(row) for row in covariance.matrix]
    assert rows[0][1] is not None
    rows[0][1] *= 1.0 + 5e-10
    planted = Covariance(names=covariance.names, matrix=tuple(tuple(row) for row in rows))
    turned = Covariance(names=covariance.names, matrix=tuple(zip(*rows, strict=True)))
    one, other = (
        _only(fit.model_copy(update={"outcome": fit.outcome.model_copy(update={"covariance": c})}))
        for c in (planted, turned)
    )
    assert one.sigma == other.sigma


def _joint(shared: tuple[str, ...]) -> JointFitResult:
    """Fit two spectra on one line, the second 2 eV further and without its first 20 points.

    Returns:
        JointFitResult: The fit, which ends at rest.
    """
    first, second = _data(510.0), _data(512.0, masked=tuple(range(20)))
    second = second.model_copy(update={"y": tuple(v + 2.0 * SLOPE for v in second.y)})
    spectra = tuple(
        JointInput(signal=f"sha256:{place}" + "0" * 63, data=data)
        for place, data in enumerate((first, second))
    )
    model = FitModel(components=(_line(510.0), _peak(511.0)))
    fit = fit_joint(JointRequest(model=model, spectra=spectra, shared=shared))
    assert fit.stationarity.passed
    return fit


def test_a_joint_fit_has_a_level_for_each_line_at_the_middle_of_its_points() -> None:
    line = _line(0.0)
    slope, intercept = qualified(line, "slope"), qualified(line, "intercept")
    alone = _joint(())
    own = background_levels(alone)
    assert [(level.component, level.x) for level in own] == [
        ("bg_s0", pytest.approx(510.0)),
        ("bg_s1", pytest.approx(514.0)),
    ]
    half = background_levels(_joint((intercept,)))
    assert [(level.component, level.intercept) for level in half] == [
        ("bg_s0", intercept),
        ("bg_s1", intercept),
    ]
    both = _only(_joint((slope, intercept)))
    assert (both.component, both.x) == ("bg", pytest.approx(511.0))
    values = {p.name: p.value for p in alone.outcome.parameters}
    for level in own:
        assert level.value == values[level.slope] * level.x + values[level.intercept]
        assert level.value == pytest.approx(LEVEL + SLOPE * (level.x - 510.0), abs=1.0)


def _error_from_the_derivatives(fit: JointFitResult, level: BackgroundLevel) -> float:
    """Work the error of a level out of the derivatives of the model, without any covariance.

    With the noise of 1 of the data it is the length of ``g`` solved against the triangle of the
    derivatives, ``g`` being the derivative of the level: ``x`` for the slope, 1 for the intercept.

    Returns:
        float: The standard error.
    """
    names = [p.name for p in fit.outcome.parameters]
    values = {p.name: p.value for p in fit.outcome.parameters}
    line, peak = _line(0.0), _peak(0.0)
    blocks = []
    for place, spectrum in enumerate(fit.request.spectra):
        x = np.delete(np.array(spectrum.data.x), list(spectrum.data.masked))
        a, c, s = (
            values[name_in_spectrum(peak, n, place)] for n in ("amplitude", "center", "sigma")
        )
        z = (x - c) / s
        bell = np.exp(-0.5 * z**2)
        columns = {
            (peak, "amplitude"): bell,
            (peak, "center"): a * bell * z / s,
            (peak, "sigma"): a * bell * z**2 / s,
            (line, "slope"): x,
            (line, "intercept"): np.ones_like(x),
        }
        block = np.zeros((x.size, len(names)))
        for (component, name), column in columns.items():
            own = name_in_spectrum(component, name, place)
            block[:, names.index(own if own in names else qualified(component, name))] = column
        blocks.append(block)
    triangle = np.linalg.qr(np.concatenate(blocks)).R
    slopes = np.zeros(len(names))
    slopes[names.index(level.slope)] = level.x
    slopes[names.index(level.intercept)] = 1.0
    return float(np.linalg.norm(np.linalg.solve(triangle.T, slopes)))


@pytest.mark.parametrize(
    "shared", [(), ("slope",), ("intercept",), ("slope", "intercept")], ids=" and ".join
)
def test_the_error_of_a_level_of_a_joint_fit_is_right(shared: tuple[str, ...]) -> None:
    fit = _joint(tuple(qualified(_line(0.0), name) for name in shared))
    levels = background_levels(fit)
    assert len(levels) == (1 if len(shared) == 2 else 2)
    for level in levels:
        assert _error(level) == pytest.approx(_error_from_the_derivatives(fit, level), rel=1e-4)


@pytest.fixture
def session(tmp_path_factory: pytest.TempPathFactory) -> ProjectSession:
    root = tmp_path_factory.mktemp("project")
    init_project(root)
    return open_project(root, policy=PathPolicy.STRICT)


def test_the_command_line_and_the_notebook_show_it_after_the_intercept(
    session: ProjectSession, capsys: pytest.CaptureFixture[str]
) -> None:
    """Directly after a fit and for the stored result; the JSON and the stored form hold nothing."""
    data = _data(510.0)
    signal = RawSignal(
        axis=np.array(data.x),
        values=np.array(data.y),
        sigma=np.ones(len(data.x)),
        axis_unit="eV",
        value_unit="counts",
        source=SourceFile(path="run.csv", sha256="sha256:" + "1" * 64),
    )
    source = session.store.put(signal)
    model = FitModel(components=(_line(510.0), _peak(510.0)))
    fit = sf.fit(source=source, model=model, project=session)
    level = _only(fit)
    assert levels_beside(fit) == {level.intercept: [(level.label, level.text)]}
    assert fit.result_id is not None
    sf.commit(target=fit.result_id, project=session)
    where = ["--project", str(session.project.root)]
    capsys.readouterr()
    assert run_cli(app, ["show", "result", *where, "--target", fit.result_id]) == codes.OK
    shown = [capsys.readouterr().out]
    call = ["fit", "fit", "--dry-run", *where, "--source", source, "--model"]
    assert run_cli(app, [*call, model.model_dump_json()]) == codes.OK
    shown.append(capsys.readouterr().out)
    bundle = mime_bundle(fit)
    assert bundle is not None
    for text in (*shown, bundle.plain):
        lines = text.splitlines()
        (place,) = [n for n, line in enumerate(lines) if "(middle of the data)" in line]
        assert level.intercept in lines[place - 1]
        assert level.label in lines[place]
        assert level.text in lines[place]
    assert "middle of the data" not in fit.model_dump_json()
