"""The default lower bound of a width and the warning at or below zero.

A line of width ``-w`` is the curve of width ``w``, so an unbounded fit can end at the mirror and
report success (NIST Eckerle4 from start1, `tests/test_nist_strd.py`). A width that varies and
states no ``min`` therefore gets one where model and axis meet: its FWHM is 0.1 grid steps.

Oracles. The FWHM of each kind is measured on the engine's curve, not taken from the rule. What a
width that narrow means is computed here with numpy and scipy alone: the information matrix of the
analytic curve, and `scipy.optimize.least_squares` on data drawn from it.
"""

import math
from pathlib import Path
from typing import Final, get_args

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy.optimize import least_squares
from tests import longhand_project

from spectrafit.fitting import (
    BatchItem,
    BatchRow,
    FitData,
    FitRequest,
    FitResult,
    LmSettings,
    TrfSettings,
    default_engine,
    fit_spectrum,
    run_batch,
    values_of,
)
from spectrafit.model.components import (
    WIDTH_FLOOR_STEPS,
    ComponentModel,
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LogNormalPeak,
    LorentzianPeak,
    ParameterSpec,
    TrueVoigtPeak,
    component_parameters,
    nonpositive_widths,
    parameter_specs,
    qualified,
    tie_terms,
    width_rules,
    with_width_floors,
)
from spectrafit.notebook._render import fit_view
from spectrafit.project.hashing import content_hash
from spectrafit.report.verify import close_report
from spectrafit.synthetic.gate_cases import CASES, CaseName, case_request

type Vector = npt.NDArray[np.float64]

KINDS: Final[list[type[ComponentModel]]] = list(get_args(ComponentModel.__value__))
GAUSS_FWHM: Final = 2.3548200450309493

NO_WIDTH: Final = {
    "center": "a position",
    "e_gap": "a position",
    "offset": "a position",
    "tau": "a decay time",
    "num_lin": "a coefficient of a rational function",
    "den_lin": "a coefficient of a rational function",
}
"""Parameters measured in axis units that are no width."""

SHAPE_AT_REFERENCE: Final = {
    "pseudo_voigt": {"fraction": 1.0},
    "true_voigt": {},
    "pearson7": {"m": 3.0},
    "split_pearson7": {"m_l": 3.0, "m_r": 3.0},
    "moffat": {"beta": 1.0},
    "students_t": {"nu": 1.0},
    "skewed_gaussian": {"gamma": 0.0},
    "exp_gaussian": {"gamma": 1e4},
    "fano": {"q": 1e4},
    "breit_wigner": {"q": 1e4},
    "doniach_sunjic": {"gamma": 0.0},
    "asym_ir": {"k": 0.0},
}
"""The shape parameters at which each kind is a plain Gaussian or Lorentzian line."""

CENTER: Final = 1000.0


def _name(kind: type[ComponentModel]) -> str:
    return str(kind.model_fields["kind"].default)


def _widths(kind: type[ComponentModel]) -> tuple[str, ...]:
    """Tell the widths of a kind by its dimensions: every axis parameter not in `NO_WIDTH`.

    Returns:
        tuple[str, ...]: The names, declaration order; ``sigma`` of a log-normal is relative.
    """
    axis = tuple(name for name, of in kind.DIMENSIONS if of == "axis" and name not in NO_WIDTH)
    return ("sigma",) if kind is LogNormalPeak else axis


def _component(kind: type[ComponentModel], values: dict[str, float]) -> ComponentModel:
    """Build a component of a kind, every parameter at 1 unless given.

    Returns:
        ComponentModel: The component, with id ``p``.
    """
    names = [n for n, field in kind.model_fields.items() if field.annotation is ParameterSpec]
    specs = {name: {"value": values.get(name, 1.0)} for name in names}
    return kind.model_validate({"id": "p", **specs})


def _data(x: Vector, y: Vector, sigma: float | None = None) -> FitData:
    return FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=None if sigma is None else (sigma,) * x.size,
        axis_unit="1",
        value_unit="1",
    )


def _curve(component: ComponentModel, x: Vector) -> Vector:
    model = FitModel(components=(component,))
    values = {name: spec.value for name, spec in parameter_specs(model)}
    return default_engine().evaluate(model, _data(x, np.zeros_like(x)), values)


def _measured_fwhm(component: ComponentModel) -> float:
    """Measure the FWHM of a line, or of the derivative of a step, around `CENTER`.

    Returns:
        float: The full width at half maximum.
    """
    x = CENTER + np.linspace(-6.0, 6.0, 120001)
    y = _curve(component, x)
    y = np.abs(np.gradient(y, x)) if component.ROLE == "edge" else y
    above = x[y >= 0.5 * float(np.max(y))]
    return float(above[-1] - above[0])


BOUNDED: Final = [
    pytest.param(kind, width, id=f"{_name(kind)}-{width}")
    for kind in KINDS
    for width in _widths(kind)
]


@pytest.mark.parametrize("kind", KINDS, ids=_name)
def test_every_width_of_every_kind_has_a_rule(kind: type[ComponentModel]) -> None:
    """A new kind with an axis parameter is refused here until it is a width or in `NO_WIDTH`."""
    component = _component(kind, {})
    assert tuple(rule.parameter for rule in width_rules(component)) == _widths(kind)


@pytest.mark.parametrize(("kind", "width"), BOUNDED)
def test_the_rule_states_the_fwhm_of_the_curve(kind: type[ComponentModel], width: str) -> None:
    """The other width of a Voigt is 1e-6; the two sides of a split line are equal."""
    others = dict.fromkeys(_widths(kind), 1e-6 if kind is TrueVoigtPeak else 1.0)
    value = 1.0 / CENTER if kind is LogNormalPeak else 1.0
    shape = SHAPE_AT_REFERENCE.get(_name(kind), {})
    component = _component(kind, {"center": CENTER, **others, **shape, width: value})
    rule = next(rule for rule in width_rules(component) if rule.parameter == width)
    assert rule.fwhm == pytest.approx(_measured_fwhm(component), rel=1e-3)


@pytest.mark.parametrize(("kind", "width"), BOUNDED)
def test_an_open_width_gets_the_value_whose_fwhm_is_a_tenth_of_a_step(
    kind: type[ComponentModel], width: str
) -> None:
    step = 0.5
    component = _component(kind, {"center": CENTER})
    bounded = with_width_floors(FitModel(components=(component,)), step)
    spec = dict(component_parameters(bounded.components[0]))[width]
    rule = next(rule for rule in width_rules(component) if rule.parameter == width)
    position = CENTER if kind is LogNormalPeak else 1.0
    assert spec.min is not None
    if kind is TrueVoigtPeak and width == "gamma":
        assert spec.min == 0.0
    else:
        assert spec.min * position * rule.fwhm == pytest.approx(0.1 * step, rel=1e-12)
    assert spec.value == 1.0


FLOOR: Final = 0.05
"""The default bound of a Lorentzian on a unit grid: a half width of half a tenth."""


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        pytest.param(ParameterSpec(value=1.0), FLOOR, id="open"),
        pytest.param(ParameterSpec(value=math.nextafter(FLOOR, 1.0)), FLOOR, id="start-just-above"),
        pytest.param(ParameterSpec(value=FLOOR), None, id="start-on-the-floor"),
        pytest.param(ParameterSpec(value=math.nextafter(FLOOR, 0.0)), None, id="start-just-below"),
        pytest.param(ParameterSpec(value=-1.0), None, id="negative-start"),
        pytest.param(ParameterSpec(value=1.0, vary=False), None, id="fixed"),
        pytest.param(ParameterSpec(value=1.0, min=0.0), 0.0, id="stated-zero"),
        pytest.param(ParameterSpec(value=1.0, min=-9.0), -9.0, id="stated-negative"),
        pytest.param(ParameterSpec(value=1.0, min=1e-9), 1e-9, id="stated-lower"),
        pytest.param(ParameterSpec(value=1.0, max=2.0), FLOOR, id="open-with-a-max"),
    ],
)
def test_what_the_caller_states_stays(spec: ParameterSpec, expected: float | None) -> None:
    """One row per way to state a width; only an open, varied start above the floor is bounded."""
    one = ParameterSpec(value=1.0)
    model = FitModel(components=(LorentzianPeak(id="p", amplitude=one, center=one, sigma=spec),))
    request = FitRequest(model=model, data=_data(np.arange(5.0), np.zeros(5)))
    assert request.model.components[0] == model.components[0].model_copy(
        update={"sigma": spec.model_copy(update={"min": expected})}
    )


@pytest.mark.parametrize("center", [0.0, -5.0])
def test_a_relative_width_has_no_bound_where_its_position_is_not_positive(center: float) -> None:
    """A log-normal has no line there, so no FWHM to bound."""
    model = FitModel(components=(_component(LogNormalPeak, {"center": center}),))
    assert with_width_floors(model, 1.0) is model


def _peak(sigma: float, *, center: float = 0.0, low: float | None = None) -> GaussianPeak:
    return GaussianPeak(
        id="p",
        amplitude=ParameterSpec(value=1.0),
        center=ParameterSpec(value=center),
        sigma=ParameterSpec(value=sigma, min=low),
    )


SIGMA: Final = qualified(_peak(1.0), "sigma")


@pytest.mark.parametrize(
    ("x", "masked", "step"),
    [
        ((0.0, 1.0, 2.0, 3.0, 9.0), (), 1.0),
        ((9.0, 3.0, 2.0, 1.0, 0.0), (), 1.0),
        ((0.0, 0.0, 2.0, 2.0, 4.0), (), 2.0),
        ((0.0, 0.1, 0.2, 5.0, 10.0), (0, 1), 4.9),
        ((0.0, 3.0), (), 3.0),
        ((0.0, 3.0), (1,), None),
        ((1.0, 1.0), (), None),
    ],
)
def test_the_step_is_the_median_of_the_distinct_unmasked_positions(
    x: tuple[float, ...], masked: tuple[int, ...], step: float | None
) -> None:
    data = FitData(x=x, y=(0.0,) * len(x), masked=masked, axis_unit="1", value_unit="1")
    request = FitRequest(model=FitModel(components=(_peak(1.0),)), data=data)
    low = dict(parameter_specs(request.model))[SIGMA].min
    expected = None if step is None else pytest.approx(0.1 * step / GAUSS_FWHM)
    assert low == expected


@given(
    width=st.floats(-1e3, 1e3).filter(lambda v: v != 0.0),
    low=st.none() | st.floats(-1e3, 1e3),
    step=st.floats(1e-6, 1e3),
)
def test_a_bound_never_moves_a_start_and_is_set_once(
    width: float, low: float | None, step: float
) -> None:
    if low is not None and low > width:
        low = None
    model = FitModel(components=(_peak(width, low=low),))
    bounded = with_width_floors(model, step)
    assert with_width_floors(bounded, step) is bounded
    before, after = (dict(parameter_specs(m)) for m in (model, bounded))
    assert {n: s.value for n, s in before.items()} == {n: s.value for n, s in after.items()}
    assert {n: s for n, s in before.items() if n != SIGMA} == {
        n: s for n, s in after.items() if n != SIGMA
    }
    assert low is None or after[SIGMA].min == low


def test_a_request_read_back_from_json_has_the_same_bounds() -> None:
    model = FitModel(components=(_peak(1.0),))
    request = FitRequest(model=model, data=_data(np.arange(9.0), np.zeros(9)))
    assert FitRequest.model_validate_json(request.model_dump_json()) == request


@pytest.mark.parametrize("case", [case.name for case in CASES])
def test_the_default_bound_is_inactive_in_every_gate_case(case: CaseName) -> None:
    """The gate cases state their bounds; opened, the default lies far below every true width.

    A tied width has no bound of its own and stays as it is.
    """
    request = case_request(case, 0, "absolute")
    tied = {tie_terms(request.model, tie).target for tie in request.model.ties}
    opened = [
        component.model_copy(
            update={
                rule.parameter: ParameterSpec(
                    value=dict(component_parameters(component))[name].value
                )
                for rule in width_rules(component)
                for name in (rule.parameter,)
                if qualified(component, name) not in tied
            }
        )
        for component in request.model.components
    ]
    bounded = FitRequest(
        model=request.model.model_copy(update={"components": tuple(opened)}), data=request.data
    )
    for component in bounded.model.components:
        specs = dict(component_parameters(component))
        for rule in width_rules(component):
            if qualified(component, rule.parameter) in tied:
                continue
            low = specs[rule.parameter].min
            assert low is not None
            assert low < 0.2 * specs[rule.parameter].value


@pytest.mark.parametrize("settings", [TrfSettings(), LmSettings()], ids=["trf", "lm"])
@pytest.mark.parametrize("kind", [GaussianPeak, LorentzianPeak])
def test_an_inactive_bound_changes_no_bit_of_a_fit(
    kind: type[GaussianPeak | LorentzianPeak], settings: TrfSettings | LmSettings
) -> None:
    x = np.linspace(0.0, 20.0, 161)
    one = ParameterSpec(value=1.0)
    for seed in range(10):
        rng = np.random.default_rng(seed)
        y = 1.0 + 30.0 * np.exp(-0.5 * ((x - 9.0) / 1.2) ** 2) + rng.normal(size=x.size)
        peak = kind(
            id="p",
            amplitude=ParameterSpec(value=25.0),
            center=ParameterSpec(value=9.4),
            sigma=ParameterSpec(value=1.6),
        )
        model = FitModel(components=(ConstantBackground(id="bg", c=one), peak))
        request = FitRequest(model=model, data=_data(x, y), settings=settings)
        assert request.model != model
        unbounded = request.model_copy(update={"model": model})
        assert default_engine().solve(request) == default_engine().solve(unbounded)


def _gauss(p: Vector, x: Vector) -> Vector:
    return np.asarray(p[0] * np.exp(-0.5 * ((x - p[1]) / p[2]) ** 2))


def _lorentz(p: Vector, x: Vector) -> Vector:
    return np.asarray(p[0] / (1.0 + ((x - p[1]) / p[2]) ** 2))


def _relative_width_error(line: str, fwhm: float, center: float, snr: float) -> float:
    """Bound the relative width error of a line of height 1 on a unit grid (Cramer-Rao).

    Returns:
        float: The bound from the analytic derivatives by height, centre and width; infinity for
            a singular matrix.
    """
    x = np.arange(-20.0, 21.0)
    w = fwhm / (GAUSS_FWHM if line == "gauss" else 2.0)
    z = (x - center) / w
    if line == "gauss":
        f = np.exp(-0.5 * z**2)
        rows = [f, f * z, f * z**2]
    else:
        f = 1.0 / (1.0 + z**2)
        rows = [f, 2.0 * f**2 * z, 2.0 * f**2 * z**2]
    singular = np.linalg.svd(np.array(rows).T, full_matrices=False)
    if singular.S[-1] < 1e-14 * singular.S[0]:
        return math.inf
    inverse = (singular.Vh.T / singular.S**2) @ singular.Vh
    return math.sqrt(float(inverse[2, 2])) / snr


@pytest.mark.parametrize(
    ("line", "center", "low", "high"),
    [
        ("gauss", 0.0, math.inf, math.inf),
        ("gauss", 0.25, math.inf, math.inf),
        ("gauss", 0.5, math.inf, math.inf),
        ("lorentz", 0.0, 0.10, 0.20),
        ("lorentz", 0.25, 1.0, math.inf),
        ("lorentz", 0.5, 1.0, math.inf),
    ],
)
def test_the_data_do_not_hold_a_width_at_the_bound(
    line: str, center: float, low: float, high: float
) -> None:
    """At an FWHM of 0.1 steps and S/N 1000 only a Lorentzian on a grid point has a width."""
    assert low <= _relative_width_error(line, WIDTH_FLOOR_STEPS, center, 1000.0) <= high


@pytest.mark.parametrize("line", ["gauss", "lorentz"])
@pytest.mark.parametrize("center", [0.0, 0.25, 0.5])
def test_a_line_the_grid_resolves_keeps_its_width(line: str, center: float) -> None:
    """At one step FWHM and S/N 1000 the width is known to 4 % and the fit agrees with scipy."""
    assert _relative_width_error(line, 1.0, center, 1000.0) < 0.04
    x = np.arange(-20.0, 21.0)
    curve, kind = (_gauss, GaussianPeak) if line == "gauss" else (_lorentz, LorentzianPeak)
    width = 1.0 / (GAUSS_FWHM if line == "gauss" else 2.0)
    truth = np.array([1.0, center, width])
    y = curve(truth, x) + np.random.default_rng(4).normal(scale=1e-3, size=x.size)
    start = np.array([0.9, center + 0.05, 1.2 * width])
    oracle = least_squares(lambda p: curve(p, x) - y, start, xtol=1e-15, ftol=1e-15, gtol=1e-15)
    amplitude, position, sigma = (ParameterSpec(value=float(v)) for v in start)
    peak = kind(id="p", amplitude=amplitude, center=position, sigma=sigma)
    result = fit_spectrum(FitRequest(model=FitModel(components=(peak,)), data=_data(x, y, 1e-3)))
    fitted = values_of(result, peak).sigma.value
    assert fitted == pytest.approx(abs(float(oracle.x[2])), rel=1e-6)
    assert result.outcome.at_bound == ()


def _on_a_point(low: float | None, start: float = 0.2) -> FitResult:
    """Fit a Lorentzian of FWHM 0.04 steps, on a grid point and without noise.

    Returns:
        FitResult: The fit, with sigma 1e-6 per point.
    """
    x = np.arange(-20.0, 21.0)
    y = _lorentz(np.array([1.0, 0.0, 0.02]), x)
    peak = LorentzianPeak(
        id="p",
        amplitude=ParameterSpec(value=0.9),
        center=ParameterSpec(value=0.0, vary=False),
        sigma=ParameterSpec(value=start, min=low),
    )
    return fit_spectrum(FitRequest(model=FitModel(components=(peak,)), data=_data(x, y, 1e-6)))


def test_a_true_line_below_the_bound_ends_there_and_is_marked() -> None:
    """The cost of the bound: at S/N 1e6 this width of 0.02 is measurable, and 0.05 is returned.

    The engine names the width at its bound, so it has no standard error and is no silent answer.
    With a stated ``min`` the same data give the true width.
    """
    held = _on_a_point(None)
    width = next(p for p in held.outcome.parameters if p.name == SIGMA)
    assert (width.value, width.engine_sigma) == (FLOOR, None)
    assert [b.name for b in held.outcome.at_bound] == [SIGMA]
    assert "parameter_at_bound" in {w.kind for w in held.shown_warnings}
    free = _on_a_point(1e-6)
    assert free.outcome.parameters[2].value == pytest.approx(0.02, rel=1e-3)
    assert "parameter_at_bound" not in {w.kind for w in free.shown_warnings}


def _ended_at(component: ComponentModel, width: str, value: float) -> tuple[str, ...]:
    model = FitModel(components=(component,))
    values = {name: spec.value for name, spec in parameter_specs(model)}
    return nonpositive_widths(model, values | {qualified(component, width): value})


@pytest.mark.parametrize(("kind", "width"), BOUNDED)
def test_a_width_at_or_below_zero_is_named(kind: type[ComponentModel], width: str) -> None:
    """Zero is a line of its own only for ``gamma`` of a Voigt, which is then a Gaussian."""
    component = _component(kind, {})
    name = qualified(component, width)
    at_zero = () if kind is TrueVoigtPeak and width == "gamma" else (name,)
    assert _ended_at(component, width, math.ulp(0.0)) == ()
    assert _ended_at(component, width, 0.0) == at_zero
    assert _ended_at(component, width, -math.ulp(0.0)) == (name,)


def _open_request(low: float | None, start: float) -> FitRequest:
    """Ask for a Gaussian of width 0.7, started at ``start`` with the lower bound ``low``.

    Returns:
        FitRequest: The request; every call has the same data, with noise of 0.01.
    """
    x = np.linspace(-5.0, 5.0, 101)
    y = _gauss(np.array([2.0, 0.0, 0.7]), x) + np.random.default_rng(1).normal(scale=0.01, size=101)
    model = FitModel(components=(_peak(start, center=0.2, low=low),))
    return FitRequest(model=model, data=_data(x, y, 0.01))


MIRRORED: Final = [pytest.param(-10.0, id="bound removed"), pytest.param(None, id="none stated")]
"""The lower bounds under which a start at -1 ends at a negative width."""


@pytest.mark.parametrize("low", MIRRORED)
def test_the_notebook_view_names_a_width_below_zero(low: float | None) -> None:
    """The view adds the kind from `FitResult.shown_warnings`, the list the report shows."""
    mirrored = fit_spectrum(_open_request(low, -1.0))
    shown = fit_view(mirrored).rows
    (row,) = (r for r in shown if r.label == "nonpositive_width")
    assert SIGMA in row.text
    assert [r.text for r in shown if r.label == "warnings"] == [str(len(mirrored.warnings) + 1)]
    plain = fit_view(fit_spectrum(_open_request(None, 1.0))).rows
    assert [r.text for r in plain if r.label == "warnings"] == ["none"]
    assert "nonpositive_width" not in {r.label for r in plain}


@pytest.mark.parametrize("low", MIRRORED)
def test_a_batch_row_warns_of_a_width_below_zero(low: float | None) -> None:
    """The row is ``warning`` and quotes the message; the same data started above zero is ``ok``."""

    def row(request: FitRequest) -> BatchRow:
        item = BatchItem(label="s", data=request.data)
        (only,) = run_batch([item], request.model).rows
        return only

    mirrored, plain = row(_open_request(low, -1.0)), row(_open_request(None, 1.0))
    assert mirrored.status == "warning"
    assert mirrored.reason is not None
    assert SIGMA in mirrored.reason
    assert "width at or below zero" in mirrored.reason
    assert (plain.status, plain.reason) == ("ok", None)


def test_a_fit_with_the_bound_removed_that_ends_below_zero_warns_in_every_shown_list() -> None:
    mirrored = fit_spectrum(_open_request(-10.0, -1.0))
    plain = fit_spectrum(_open_request(None, 1.0))
    assert mirrored.outcome.success
    assert mirrored.outcome.rss == pytest.approx(plain.outcome.rss, rel=1e-9)
    (warning,) = (w for w in mirrored.shown_warnings if w.kind == "nonpositive_width")
    assert SIGMA in warning.message
    assert "positive min" in warning.message
    assert "nonpositive_width" not in {w.kind for w in plain.shown_warnings}


def test_a_stored_fit_of_an_open_width_closes_and_its_export_reproduces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The scripts in a fresh process carry the bound the fit ran with and give its digest."""
    peak, line = longhand_project.MODEL.components
    opened = peak.model_copy(update={"sigma": ParameterSpec(value=1.8)})
    monkeypatch.setattr(longhand_project, "MODEL", FitModel(components=(opened, line)))
    project = longhand_project.make_project(tmp_path)
    fit = project.fit_prepared
    low = dict(parameter_specs(fit.result.request.model))[qualified(peak, "sigma")].min
    assert low == pytest.approx(0.1 * 0.25 / GAUSS_FWHM)
    closed = close_report(
        fit.result,
        fit.stored,
        project=project.project,
        workspace=project.workspace,
        ledger=project.ledger,
        sources=project.sources,
    )
    assert len(closed.files) == 1
    text = longhand_project.export(project, content_hash(fit.stored), fit=fit.result)
    ran = longhand_project.run_file(longhand_project.save(project, text))
    assert (ran.returncode, ran.stderr) == (0, "")
    assert ran.stdout.startswith("reproduced: the ResultDigest is ")
