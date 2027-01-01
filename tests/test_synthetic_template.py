"""Templates from a measured spectrum: fit once, theta* is the truth, regenerate.

The generic tests use a G1 replicate as a stand-in for a measured curve and always run. The template
tests are optional: they read measured curves from a folder of your own, named by the environment
variable ``SPECTRAFIT_TEMPLATE_ROOT``. Without the variable they skip and name only the variable;
with a root that is not a directory, or holds no ``spectrafit-template.json``, they fail. Each
template is described by a ``spectrafit-template.json`` (a `TemplateSpec`) in a subfolder of that
root. The spec files are found at collection time in sorted path order and each is its own test
case, ``template-0``, ``template-1``, ... The curve is selected from the manifest of the same
folder by the technique prefix in the spec, masked and shifted as the spec says, and fitted at test
time from the spec's start model. theta* is never stored.

Failures are raised with ``pytest.fail(..., pytrace=False)`` as ``template-<k>: <what>`` and a
parameter is named by its index; the generic ``tmp_path`` tests pin each neutral text.

Recovery bound: on a G1 rung (Gaussian noise), the refit from the template's start model
succeeds, ends stationary, and each free parameter lies within 6 of its standard errors of
theta* (6 SE, two-sided, about 2e-9 per parameter).
"""

import json
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final, Literal, NoReturn

import numpy as np
import numpy.typing as npt
import pytest
from pydantic import BaseModel, ConfigDict, Field
from tests.oracle.engine_scipy import ScipyEngine

from spectrafit.fitting import (
    Engine,
    EngineInfo,
    EngineOutcome,
    FitData,
    FitRequest,
    TrfSettings,
    fit_spectrum,
)
from spectrafit.fitting._core import CoreEngine
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    ParameterSpec,
    free_parameter_names,
    get,
    parameter_specs,
    qualified,
)
from spectrafit.synthetic import (
    LADDER_SEED,
    AR1Noise,
    AxisGrid,
    GaussianNoise,
    HeteroNoise,
    PoissonNoise,
    Rung,
    SyntheticSignal,
    SyntheticSpec,
    TemplateFitError,
    default_ladder,
    evaluate_truth,
    fit_template,
    generate,
    ladder_specs,
    peak_height,
    replicate_seed,
    scenario,
    with_values,
)

type Vector = npt.NDArray[np.float64]

ROOT_VARIABLE: Final = "SPECTRAFIT_TEMPLATE_ROOT"
RECOVERY_SE: Final = 6.0
SPEC_FILE: Final = "spectrafit-template.json"


def _values(model: FitModel) -> dict[str, float]:
    return {name: spec.value for name, spec in parameter_specs(model)}


def _stand_in() -> tuple[Vector, Vector, FitModel]:
    """Return a G1 replicate as the 'measured' curve, and a start model away from the truth.

    Returns:
        tuple[Vector, Vector, FitModel]: Axis, values and the start model.
    """
    signal = scenario("G1", replicate=0)
    model = signal.spec.model
    bg, peak = get(model, "bg", ConstantBackground), get(model, "g", GaussianPeak)
    start = with_values(
        model,
        {
            qualified(bg, "c"): 8.0,
            qualified(peak, "amplitude"): 80.0,
            qualified(peak, "center"): 49.0,
            qualified(peak, "sigma"): 5.0,
        },
    )
    return np.array(signal.axis), np.array(signal.values), start


def test_with_values_replaces_values_and_keeps_bounds_and_flags() -> None:
    g = GaussianPeak(
        id="g",
        amplitude=ParameterSpec(value=1.0, min=0.0),
        center=ParameterSpec(value=2.0, vary=False),
        sigma=ParameterSpec(value=3.0, min=0.1, max=9.0),
    )
    model = FitModel(components=(g,))
    updated = with_values(model, {qualified(g, "amplitude"): 5.0, qualified(g, "sigma"): 4.0})
    peak = updated.components[0]
    assert isinstance(peak, GaussianPeak)
    assert (peak.amplitude.value, peak.amplitude.min) == (5.0, 0.0)
    assert (peak.center.value, peak.center.vary) == (2.0, False)
    assert (peak.sigma.value, peak.sigma.min, peak.sigma.max) == (4.0, 0.1, 9.0)


def test_peak_height_ignores_backgrounds() -> None:
    model = scenario("G1", replicate=0).spec.model
    x = np.linspace(0.0, 100.0, 401)
    assert peak_height(model, x, CoreEngine()) == pytest.approx(100.0)


def test_peak_height_needs_a_peak() -> None:
    model = FitModel(components=(ConstantBackground(id="bg", c=ParameterSpec(value=1.0)),))
    with pytest.raises(TemplateFitError) as error:
        peak_height(model, np.linspace(0.0, 1.0, 3), CoreEngine())
    assert str(error.value) == (
        "the template model has no peak component, so its height is undefined. "
        "Next step: add at least one peak to the template model."
    )


def test_fit_template_recovers_the_stand_in_truth() -> None:
    x, y, start = _stand_in()
    theta = _values(fit_template(x, y, start))
    truth = _values(scenario("G1", replicate=0).spec.model)
    # one G1 replicate, S/N 100: each value within 2 % of the truth
    assert theta == pytest.approx(truth, rel=0.02)


def test_fit_template_fits_only_the_kept_points() -> None:
    x, y, start = _stand_in()
    spiked = y.copy()
    spiked[:50] += 1e6
    keep = np.ones(x.shape, dtype=bool)
    keep[:50] = False
    assert _values(fit_template(x, spiked, start, keep=keep)) == pytest.approx(
        _values(fit_template(x[50:], y[50:], start)), rel=1e-12
    )


def test_fit_template_uses_the_engine_given() -> None:
    x, y, start = _stand_in()
    core = _values(fit_template(x, y, start))
    oracle = _values(fit_template(x, y, start, engine=ScipyEngine()))
    assert oracle == pytest.approx(core, rel=1e-6)


class _FailingEngine(BaseModel):
    """The scipy oracle, but it reports no success, or returns the start as its endpoint."""

    model_config = ConfigDict(frozen=True)

    mode: Literal["no-success", "stalled"]

    @property
    def info(self) -> EngineInfo:
        return EngineInfo(name="failing", version="0")

    def evaluate(self, model: FitModel, data: FitData, values: Mapping[str, float]) -> Vector:
        return ScipyEngine().evaluate(model, data, values)

    def solve(self, request: FitRequest) -> EngineOutcome:
        outcome = ScipyEngine().solve(request)
        if self.mode == "no-success":
            return outcome.model_copy(update={"success": False, "message": "gave up"})
        start = _values(request.model)
        parameters = tuple(
            p.model_copy(update={"value": start[p.name]}) for p in outcome.parameters
        )
        return outcome.model_copy(update={"parameters": parameters})


@pytest.mark.parametrize(
    ("mode", "text"),
    [
        (
            "no-success",
            (
                "the template fit failed: gave up. "
                "Next step: change the start values, bounds or kept points."
            ),
        ),
        (
            "stalled",
            (
                "the template fit stopped at a non-stationary point. "
                "Next step: change the start values, bounds or kept points."
            ),
        ),
    ],
)
def test_an_unusable_template_fit_is_refused(
    mode: Literal["no-success", "stalled"], text: str
) -> None:
    x, y, start = _stand_in()
    engine: Engine = _FailingEngine(mode=mode)
    with pytest.raises(TemplateFitError) as error:
        fit_template(x, y, start, engine=engine)
    assert str(error.value) == text


def _fail(label: str, text: str) -> NoReturn:
    """Fail the test with ``<label>: <text>`` and no traceback.

    A traceback or a rewritten assert would print the operands; the message names the case by label
    only.

    Args:
        label (str): ``template-<k>`` or a generic case name.
        text (str): What failed, without any value read from the files of the root.
    """
    pytest.fail(f"{label}: {text}", pytrace=False)


def _assert_recovers(
    signal: SyntheticSignal, start: FitModel, label: str, engine: Engine | None = None
) -> None:
    """Refit a signal from ``start`` and require success, stationarity and 6-SE recovery.

    Args:
        signal (SyntheticSignal): A Gaussian-noise signal with its truth.
        start (FitModel): Where the refit starts; not the truth.
        label (str): Names the case in a failure text; a parameter is named by its index
            among the free parameters, never by its component id.
        engine (Engine | None): The solver; None uses spectrafit-core.
    """
    data = FitData(
        x=signal.axis, y=signal.values, sigma=signal.sigma, axis_unit="1", value_unit="1"
    )
    result = fit_spectrum(FitRequest(model=start, data=data, settings=TrfSettings()), engine=engine)
    if not result.outcome.success:
        _fail(label, "the refit reports no success")
    if not result.stationarity.passed:
        _fail(label, "the refit is not stationary")
    truth = {t.name: t.value for t in signal.truth}
    fitted_values = {p.name: (p.value, p.engine_sigma) for p in result.outcome.parameters}
    for index, name in enumerate(free_parameter_names(start)):
        value, stderr = fitted_values[name]
        if stderr is None:
            _fail(label, f"parameter {index} has no standard error")
        if abs(value - truth[name]) > RECOVERY_SE * stderr:
            _fail(label, f"parameter {index} is off by more than {RECOVERY_SE:g} standard errors")


def test_the_recovery_check_accepts_a_real_fit_from_a_distant_start() -> None:
    _, _, start = _stand_in()
    _assert_recovers(scenario("G1", replicate=0), start, "stand-in")


@pytest.mark.parametrize(
    ("mode", "text"),
    [
        ("no-success", "stand-in: the refit reports no success"),
        ("stalled", "stand-in: the refit is not stationary"),
    ],
)
def test_the_recovery_check_refuses_a_solver_that_does_not_solve(
    mode: Literal["no-success", "stalled"], text: str
) -> None:
    _, _, start = _stand_in()
    engine: Engine = _FailingEngine(mode=mode)
    with pytest.raises(pytest.fail.Exception) as error:
        _assert_recovers(scenario("G1", replicate=0), start, "stand-in", engine)
    assert error.value.msg == text


def test_the_recovery_check_refuses_a_truth_that_is_not_the_endpoint() -> None:
    _, _, start = _stand_in()
    signal = scenario("G1", replicate=0)
    center = qualified(get(signal.spec.model, "g", GaussianPeak), "center")
    shifted = tuple(
        t.model_copy(update={"value": t.value + 0.3}) if t.name == center else t
        for t in signal.truth
    )
    with pytest.raises(pytest.fail.Exception) as error:
        _assert_recovers(signal.model_copy(update={"truth": shifted}), start, "stand-in")
    assert error.value.msg == ("stand-in: parameter 2 is off by more than 6 standard errors")


def test_the_default_ladder_has_fifteen_rungs_in_order() -> None:
    ladder = default_ladder(height=2.0, step=0.1)
    assert [r.stressor for r in ladder] == ["G1"] * 3 + ["G5"] * 3 + ["G6"] * 3 + ["G7"] * 3 + [
        "jitter"
    ] * 3
    assert [r.label for r in ladder] == [
        "snr=200",
        "snr=50",
        "snr=10",
        "counts=1000",
        "counts=100",
        "counts=20",
        "snr_at_peak=100",
        "snr_at_peak=50",
        "snr_at_peak=20",
        "rho=0.3",
        "rho=0.5",
        "rho=0.8",
        "jitter=0.25step",
        "jitter=1step",
        "jitter=0",
    ]


@pytest.mark.parametrize("top", [None, 3.0], ids=["top-is-height", "top-above-height"])
def test_ladder_strengths_scale_with_the_height_and_the_curve_top(top: float | None) -> None:
    height = 2.0
    peak = height if top is None else top
    ladder = default_ladder(height=height, step=0.1, top=top)
    assert [r.noise for r in ladder[:3]] == [
        GaussianNoise(sigma=height / snr) for snr in (200.0, 50.0, 10.0)
    ]
    assert [r.noise for r in ladder[3:6]] == [
        PoissonNoise(scale=c / peak) for c in (1000.0, 100.0, 20.0)
    ]
    floor = (height / 200.0) ** 2
    for rung, snr in zip(ladder[6:9], (100.0, 50.0, 20.0), strict=True):
        assert isinstance(rung.noise, HeteroNoise)
        assert rung.noise.a == pytest.approx(floor)
        assert rung.noise.b == pytest.approx(((height / snr) ** 2 - floor) / peak)
        assert rung.noise.b > 0.0
        assert np.sqrt(rung.noise.a + rung.noise.b * peak) == pytest.approx(height / snr)
    assert [r.noise for r in ladder[9:12]] == [
        AR1Noise(sigma=height / 50.0, rho=rho) for rho in (0.3, 0.5, 0.8)
    ]
    assert [r.x_jitter for r in ladder[12:]] == [pytest.approx(0.025), pytest.approx(0.1), 0.0]
    assert all(r.noise == GaussianNoise(sigma=height / 50.0) for r in ladder[12:])
    assert all(r.x_jitter == 0.0 for r in ladder[:12])


def test_ladder_specs_carry_the_template_and_derived_seeds() -> None:
    model = scenario("G1", replicate=0).spec.model
    axis = AxisGrid(lo=0.0, hi=100.0, n=401, unit="eV")
    ladder = default_ladder(height=100.0, step=0.25)
    specs = ladder_specs(model, axis, ladder)
    assert len(specs) == len(ladder)
    assert all(s.model == model and s.axis == axis for s in specs)
    assert [s.noise for s in specs] == [r.noise for r in ladder]
    assert [s.x_jitter for s in specs] == [r.x_jitter for r in ladder]
    assert [s.seed for s in specs] == [
        replicate_seed(LADDER_SEED, k + 1, 0) for k in range(len(ladder))
    ]
    again = ladder_specs(model, axis, ladder, replicate=1, base_seed=5)
    assert [s.seed for s in again] == [replicate_seed(5, k + 1, 1) for k in range(len(ladder))]


def test_a_rung_refuses_negative_jitter() -> None:
    with pytest.raises(ValueError, match="greater than or equal to 0"):
        Rung(stressor="jitter", label="bad", noise=GaussianNoise(sigma=1.0), x_jitter=-1.0)


class TemplateSpec(BaseModel):
    """How one measured curve is selected, masked, shifted and modelled.

    Loaded from a ``spectrafit-template.json`` next to the curve's ``manifest.json``. No
    field appears in a repr.

    Attributes:
        technique_prefix (str): The curve whose manifest technique starts with this is used.
        shift (float): Subtracted from the x column.
        window (tuple[float, float]): Shifted x range that is fitted, both ends included.
        excluded (tuple[tuple[float, float], ...]): Shifted x ranges left out of the fit.
        clip_at (float | None): Points at or above this y are left out; None keeps all.
        start (FitModel): Components, start values and bounds of the template fit.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    technique_prefix: str = Field(repr=False)
    shift: float = Field(repr=False)
    window: tuple[float, float] = Field(repr=False)
    excluded: tuple[tuple[float, float], ...] = Field(repr=False)
    clip_at: float | None = Field(repr=False)
    start: FitModel = Field(repr=False)


class Fitted(BaseModel):
    """One template after its single fit. No field appears in a repr.

    Attributes:
        label (str): ``template-<k>``, the only name used in test ids and failure texts.
        start (FitModel): The template's own start model.
        theta (FitModel): ``start`` with the fitted values: theta*.
        axis (AxisGrid): The axis of the fitted window.
    """

    model_config = ConfigDict(frozen=True)

    label: str = Field(repr=False)
    start: FitModel = Field(repr=False)
    theta: FitModel = Field(repr=False)
    axis: AxisGrid = Field(repr=False)


def _spec_paths(value: str) -> tuple[Path, ...]:
    """Find the spec files under a root, in sorted path order.

    Args:
        value (str): The value of the root variable; empty when it is not set.

    Returns:
        tuple[Path, ...]: ``<root>/*/spectrafit-template.json``; empty when ``value`` is empty
            or not a directory.
    """
    if not value or not Path(value).is_dir():
        return ()
    return tuple(sorted(Path(value).glob(f"*/{SPEC_FILE}")))


def _no_templates(value: str) -> NoReturn:
    """Skip when the root is not set; fail when it is set but gives no template.

    Args:
        value (str): The value of the root variable; empty when it is not set.
    """
    if not value:
        pytest.skip(f"{ROOT_VARIABLE} is not set; no template folder was given")
    if not Path(value).is_dir():
        pytest.fail(f"{ROOT_VARIABLE} is not a directory", pytrace=False)
    pytest.fail(f"no {SPEC_FILE} under {ROOT_VARIABLE}", pytrace=False)


def _read_spec(path: Path, label: str) -> TemplateSpec:
    """Read one spec file.

    Args:
        path (Path): The ``spectrafit-template.json``.
        label (str): Names the template in a failure text.

    Returns:
        TemplateSpec: The spec.
    """
    try:
        spec: TemplateSpec | None = TemplateSpec.model_validate_json(
            path.read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        spec = None
    if spec is None:
        _fail(label, "spec unreadable")
    return spec


def _row(line: str) -> list[float] | None:
    """Parse one CSV row of at least two numbers.

    Args:
        line (str): The row.

    Returns:
        list[float] | None: The numbers, or None when a token is not a number or fewer than
            two columns are given.
    """
    try:
        numbers = [float(token) for token in line.split(",")]
    except ValueError:
        return None
    return numbers if len(numbers) >= 2 else None


def _rows(text: str, label: str) -> Vector:
    """Read the numeric rows of a curve file.

    Args:
        text (str): The file text; ``#`` comment lines, blank lines and the ``x,`` header are
            skipped.
        label (str): Names the template in a failure text.

    Returns:
        Vector: An array of shape ``(n, columns)``.
    """
    rows: list[list[float]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip() or line.startswith(("#", "x,")):
            continue
        row = _row(line)
        if row is None:
            _fail(label, f"line {number} is not numeric")
        if rows and len(row) != len(rows[0]):
            _fail(label, f"line {number} has another column count")
        rows.append(row)
    if not rows:
        _fail(label, "curve unreadable")
    return np.array(rows, dtype=np.float64)


def _curve_entry(folder: Path, prefix: str, label: str) -> str:
    """Select the one manifest curve whose technique starts with ``prefix``.

    Args:
        folder (Path): The template folder, with its ``manifest.json``.
        prefix (str): The technique prefix from the spec.
        label (str): Names the template in a failure text.

    Returns:
        str: The curve's file name: its ``file`` entry, else ``<id>.csv``.
    """
    try:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        manifest = None
    if not isinstance(manifest, dict) or not isinstance(manifest.get("curves"), list):
        _fail(label, "manifest unreadable")
    found = [
        curve
        for curve in manifest["curves"]
        if isinstance(curve, dict) and str(curve.get("technique", "")).startswith(prefix)
    ]
    if len(found) != 1:
        _fail(label, f"{len(found)} curves match the technique prefix")
    name = found[0].get("file") or (f"{found[0]['id']}.csv" if "id" in found[0] else None)
    if not isinstance(name, str):
        _fail(label, "manifest unreadable")
    return name


def _curve(folder: Path, prefix: str, label: str) -> tuple[Vector, Vector]:
    """Find the one curve of a folder whose technique starts with ``prefix``; read x and y.

    Args:
        folder (Path): The template folder, with its ``manifest.json``.
        prefix (str): The technique prefix from the spec.
        label (str): Names the template in a failure text.

    Returns:
        tuple[Vector, Vector]: The x and y columns.
    """
    name = _curve_entry(folder, prefix, label)
    try:
        path = (folder / name).resolve()
        inside = path.is_relative_to(folder.resolve())
    except (OSError, ValueError):
        _fail(label, "manifest unreadable")
    if not inside:
        _fail(label, "the curve file lies outside the template folder")
    try:
        text: str | None = path.read_text(encoding="utf-8")
    except (OSError, ValueError):
        text = None
    if text is None:
        _fail(label, "curve unreadable")
    data = _rows(text, label)
    return data[:, 0], data[:, 1]


def _prepared(
    folder: Path, spec: TemplateSpec, label: str
) -> tuple[Vector, Vector, npt.NDArray[np.bool_]]:
    """Read, shift and mask one template curve.

    Args:
        folder (Path): The template folder.
        spec (TemplateSpec): Selection, shift, window, exclusions and clipping.
        label (str): Names the template in a failure text.

    Returns:
        tuple[Vector, Vector, npt.NDArray[np.bool_]]: Shifted x, y, and the points to fit.
    """
    x, y = _curve(folder, spec.technique_prefix, label)
    x = x - spec.shift
    keep = (x >= spec.window[0]) & (x <= spec.window[1])
    for lo, hi in spec.excluded:
        keep &= ~((x >= lo) & (x <= hi))
    if spec.clip_at is not None:
        keep &= y < spec.clip_at
    return x, y, keep


def _fit_one(path: Path, label: str) -> Fitted:
    """Read one template and fit it once, from its own start model.

    Args:
        path (Path): The ``spectrafit-template.json``.
        label (str): Names the template in a failure text.

    Returns:
        Fitted: The template with theta* and the axis of its window.
    """
    spec = _read_spec(path, label)
    x, y, keep = _prepared(path.parent, spec, label)
    if int(keep.sum()) < 2:
        _fail(label, "fewer than two points are kept")
    try:
        theta: FitModel | None = fit_template(x, y, spec.start, keep=keep)
    except TemplateFitError:
        theta = None
    if theta is None:
        _fail(label, "the template fit failed")
    window = x[keep]
    axis = AxisGrid(lo=float(window[0]), hi=float(window[-1]), n=int(window.size), unit="eV")
    return Fitted(label=label, start=spec.start, theta=theta, axis=axis)


_SPEC_PATHS: Final = _spec_paths(os.environ.get(ROOT_VARIABLE, ""))
_CASES: Final[tuple[int | None, ...]] = tuple(range(len(_SPEC_PATHS))) or (None,)


def _case_id(case: int | None) -> str:
    """Name a template case ``template-<k>``; the single case without templates is neutral.

    Args:
        case (int | None): The template index, or None when no template is available.

    Returns:
        str: The test id part.
    """
    return "no-template" if case is None else f"template-{case}"


@pytest.fixture(scope="module", params=_CASES, ids=_case_id)
def fitted(request: pytest.FixtureRequest) -> Fitted:
    """Fit one template once, or skip (no root) or fail (a root without templates).

    Args:
        request (pytest.FixtureRequest): Carries the template index.

    Returns:
        Fitted: The template with theta* and the axis of its window.
    """
    case = request.param
    if case is None:
        _no_templates(os.environ.get(ROOT_VARIABLE, ""))
    assert isinstance(case, int)
    return _fit_one(_SPEC_PATHS[case], f"template-{case}")


def _ladder(entry: Fitted) -> tuple[Rung, ...]:
    """Build the default ladder of a template from its peak height and curve top.

    Args:
        entry (Fitted): The fitted template.

    Returns:
        tuple[Rung, ...]: The ladder; ``top`` is the maximum of the full clean curve.
    """
    axis = entry.axis
    x = np.linspace(axis.lo, axis.hi, axis.n)
    top = float(evaluate_truth(entry.theta, x, CoreEngine()).max())
    height = peak_height(entry.theta, x, CoreEngine())
    return default_ladder(height, (axis.hi - axis.lo) / (axis.n - 1), top=top)


def test_a_template_fit_gives_a_positive_clean_curve(fitted: Fitted) -> None:
    spec = SyntheticSpec(
        axis=fitted.axis,
        model=fitted.theta,
        noise=GaussianNoise(sigma=1.0),
        seed=0,
        value_unit="a.u.",
    )
    if not min(generate(spec).clean) > 0.0:
        _fail(fitted.label, "the clean curve is not positive")


def test_every_rung_of_the_ladder_generates(fitted: Fitted) -> None:
    for index, spec in enumerate(ladder_specs(fitted.theta, fitted.axis, _ladder(fitted))):
        signal = generate(spec)
        if len(signal.values) != fitted.axis.n or not np.isfinite(signal.values).all():
            _fail(fitted.label, f"rung {index} does not generate a finite curve")


@pytest.mark.parametrize("rung_index", [0, 1], ids=["snr=200", "snr=50"])
def test_a_gaussian_rung_recovers_theta_star(fitted: Fitted, rung_index: int) -> None:
    spec = ladder_specs(fitted.theta, fitted.axis, _ladder(fitted))[rung_index]
    _assert_recovers(generate(spec), fitted.start, fitted.label)


_SPEC = TemplateSpec(
    technique_prefix="t",
    shift=1.0,
    window=(0.0, 2.0),
    excluded=((0.5, 0.7),),
    clip_at=None,
    start=FitModel(components=(ConstantBackground(id="bg", c=ParameterSpec(value=1.0)),)),
)
LABEL: Final = "template-0"


def _raises_failed(call: Callable[[], object]) -> str:
    """Run ``call``, require a pytest failure and return its message.

    Args:
        call (Callable[[], object]): The call that should fail the test.

    Returns:
        str: The failure message.
    """
    with pytest.raises(pytest.fail.Exception) as error:
        call()
    return str(error.value.msg)


def test_a_repr_shows_no_field_of_a_template() -> None:
    assert repr(_SPEC) == "TemplateSpec()"
    entry = Fitted(
        label="secret",
        start=_SPEC.start,
        theta=_SPEC.start,
        axis=AxisGrid(lo=0, hi=1, n=2, unit="eV"),
    )
    assert repr(entry) == "Fitted()"


def test_spec_paths_are_found_in_sorted_order_only_under_a_directory(tmp_path: Path) -> None:
    for name in ("b", "a"):
        (tmp_path / name).mkdir()
        (tmp_path / name / SPEC_FILE).write_text("{}", encoding="utf-8")
    (tmp_path / "c").mkdir()
    assert _spec_paths(str(tmp_path)) == (tmp_path / "a" / SPEC_FILE, tmp_path / "b" / SPEC_FILE)
    assert _spec_paths("") == ()
    assert _spec_paths(str(tmp_path / "absent")) == ()


def test_no_root_skips_with_the_variable_name_only() -> None:
    with pytest.raises(pytest.skip.Exception) as unset:
        _no_templates("")
    assert unset.value.msg == f"{ROOT_VARIABLE} is not set; no template folder was given"


def test_a_root_without_a_directory_or_a_spec_fails(tmp_path: Path) -> None:
    assert _raises_failed(lambda: _no_templates(str(tmp_path / "absent"))) == (
        f"{ROOT_VARIABLE} is not a directory"
    )
    assert _raises_failed(lambda: _no_templates(str(tmp_path))) == (
        f"no {SPEC_FILE} under {ROOT_VARIABLE}"
    )


def test_the_case_ids_are_neutral() -> None:
    assert [_case_id(k) for k in (0, 1, None)] == ["template-0", "template-1", "no-template"]


def test_a_spec_is_read(tmp_path: Path) -> None:
    path = tmp_path / SPEC_FILE
    path.write_text(_SPEC.model_dump_json(), encoding="utf-8")
    assert _read_spec(path, LABEL) == _SPEC


@pytest.mark.parametrize("content", [None, "{broken", '{"shift": "secret-token"}'])
def test_an_unreadable_spec_fails_with_the_label_only(tmp_path: Path, content: str | None) -> None:
    path = tmp_path / "secret-folder" / SPEC_FILE
    if content is not None:
        path.parent.mkdir()
        path.write_text(content, encoding="utf-8")
    assert _raises_failed(lambda: _read_spec(path, LABEL)) == "template-0: spec unreadable"


def test_a_non_numeric_row_is_reported_by_line_number_only() -> None:
    text = "# source\nx,y\n1.0,2.0\n\n3.0,secret-token\n"
    assert _raises_failed(lambda: _rows(text, LABEL)) == "template-0: line 5 is not numeric"


def test_a_one_column_row_is_not_a_curve_row() -> None:
    assert _raises_failed(lambda: _rows("1.0\n", LABEL)) == "template-0: line 1 is not numeric"


def test_rows_must_keep_their_column_count() -> None:
    assert _raises_failed(lambda: _rows("1,2\n3,4,5\n", LABEL)) == (
        "template-0: line 2 has another column count"
    )


def test_a_file_without_rows_is_unreadable() -> None:
    assert _raises_failed(lambda: _rows("# only\nx,y\n", LABEL)) == "template-0: curve unreadable"


def test_rows_skip_comments_blanks_and_the_header() -> None:
    assert _rows("# c\nx,y\n1.0,2.0\n\n3.0,4.0\n", LABEL).tolist() == [[1.0, 2.0], [3.0, 4.0]]


def _write_curve(folder: Path, file: str | None, *, curve_id: str | None = "c1") -> None:
    curve = {
        "technique": "t-curve",
        **({} if file is None else {"file": file}),
        **({} if curve_id is None else {"id": curve_id}),
    }
    (folder / "manifest.json").write_text(json.dumps({"curves": [curve]}), encoding="utf-8")


def test_a_curve_is_read_by_prefix_with_a_default_file_name(tmp_path: Path) -> None:
    _write_curve(tmp_path, None)
    (tmp_path / "c1.csv").write_text("# c\nx,y\n1.0,2.0\n3.0,4.0\n", encoding="utf-8")
    x, y = _curve(tmp_path, "t", LABEL)
    assert (x.tolist(), y.tolist()) == ([1.0, 3.0], [2.0, 4.0])


def test_a_curve_file_name_wins_over_the_id(tmp_path: Path) -> None:
    _write_curve(tmp_path, "named.csv")
    (tmp_path / "named.csv").write_text("1.0,2.0\n", encoding="utf-8")
    assert _curve(tmp_path, "t", LABEL)[0].tolist() == [1.0]


def test_a_curve_file_outside_its_folder_is_refused(tmp_path: Path) -> None:
    folder = tmp_path / "secret-folder"
    folder.mkdir()
    (tmp_path / "outside.csv").write_text("1.0,2.0\n", encoding="utf-8")
    _write_curve(folder, "../outside.csv")
    assert _raises_failed(lambda: _curve(folder, "t", LABEL)) == (
        "template-0: the curve file lies outside the template folder"
    )


def test_a_missing_curve_file_is_unreadable_without_naming_it(tmp_path: Path) -> None:
    _write_curve(tmp_path, "secret-file.csv")
    assert _raises_failed(lambda: _curve(tmp_path, "t", LABEL)) == "template-0: curve unreadable"


def test_a_missing_manifest_is_unreadable(tmp_path: Path) -> None:
    assert _raises_failed(lambda: _curve(tmp_path, "t", LABEL)) == "template-0: manifest unreadable"


@pytest.mark.parametrize("text", ["{broken", "[]", '{"curves": 3}'])
def test_a_malformed_manifest_is_unreadable(tmp_path: Path, text: str) -> None:
    (tmp_path / "manifest.json").write_text(text, encoding="utf-8")
    assert _raises_failed(lambda: _curve(tmp_path, "t", LABEL)) == "template-0: manifest unreadable"


def test_a_curve_without_file_and_id_is_unreadable(tmp_path: Path) -> None:
    _write_curve(tmp_path, None, curve_id=None)
    assert _raises_failed(lambda: _curve(tmp_path, "t", LABEL)) == "template-0: manifest unreadable"


def test_the_curve_count_is_checked_without_naming_the_prefix(tmp_path: Path) -> None:
    _write_curve(tmp_path, None)
    assert _raises_failed(lambda: _curve(tmp_path, "secret-prefix", LABEL)) == (
        "template-0: 0 curves match the technique prefix"
    )


def test_a_template_is_shifted_windowed_excluded_and_clipped(tmp_path: Path) -> None:
    _write_curve(tmp_path, None)
    rows = "\n".join(f"{x},{y}" for x, y in [(0.5, 0.1), (1.0, 0.2), (1.6, 0.3), (1.7, 0.9)])
    (tmp_path / "c1.csv").write_text(rows + "\n", encoding="utf-8")
    update = {"window": (0.0, 0.8), "excluded": ((0.55, 0.65),), "clip_at": 0.5}
    x, y, keep = _prepared(tmp_path, _SPEC.model_copy(update=update), LABEL)
    assert x.tolist() == pytest.approx([-0.5, 0.0, 0.6, 0.7])
    assert y.tolist() == [0.1, 0.2, 0.3, 0.9]
    assert keep.tolist() == [False, True, False, False]


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
@pytest.mark.parametrize("name", ["height", "step", "top"])
def test_the_ladder_refuses_a_scale_that_is_not_positive_and_finite(name: str, bad: float) -> None:
    scales = {"height": 2.0, "step": 0.1, "top": 3.0, name: bad}
    with pytest.raises(TemplateFitError) as error:
        default_ladder(scales["height"], scales["step"], top=scales["top"])
    assert str(error.value) == (
        f"the ladder {name} must be a positive finite number. "
        f"Next step: pass a positive finite {name}."
    )


def test_the_ladder_accepts_a_positive_scale_of_any_size() -> None:
    assert len(default_ladder(1e-3, 1e-3, top=1e-3)) == 15
    assert len(default_ladder(1e6, 1e6, top=1e6)) == 15
