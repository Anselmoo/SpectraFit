"""The formula and the meanings the manual and the docstrings give each kind hold for the engine.

The formulas are read from the text itself, by `tests.formula_text`, so there is no second copy
here that could stay right while the text goes wrong. The words for the amplitude and the width are
read too: every part of a cell must be one of the statements of `STATEMENTS`, and each statement is
measured on the curve of spectrafit-core. A cell with other words fails, so a new wording needs its
own measurement. This file holds only the numbers the curves are drawn with.
"""

import math
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import ClassVar, Final

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from tests.formula_text import (
    FormulaError,
    definitions,
    evaluate,
    explicit,
    names_in,
    spans,
)

from spectrafit.fitting import FitData, FitRequest, fit_spectrum
from spectrafit.fitting._core import kernel_curves
from spectrafit.model.catalogue import COMPONENT_CLASSES
from spectrafit.model.components import (
    ComponentModel,
    ConstantBackground,
    ErfcStep,
    FitModel,
    ParameterSpec,
    width_rules,
)
from spectrafit.model.ir.components import kernel_leaf

pytestmark = [
    pytest.mark.structural,
]

PAGE: Final = Path(__file__).resolve().parents[1] / "docs" / "manual" / "model.md"
HEADING: Final = "## Formula, amplitude and width of every kind"
CLASSES: Final = {str(cls.model_fields["kind"].default): cls for cls in COMPONENT_CLASSES}
KINDS: Final = tuple(CLASSES)
STEPS: Final = ("arctan_step", "tanh_step", "generalised_logistic", "erfc_step")

type Numbers = Mapping[str, float]
type Curve = NDArray[np.float64]

_LINE: Final[Numbers] = {"amplitude": 3.0, "center": 2.0, "sigma": 0.7}
POINTS: Final[Mapping[str, Numbers]] = {
    **dict.fromkeys(KINDS, _LINE),
    "linear": {"slope": 1.3, "intercept": -0.4},
    "constant": {"c": 1.7},
    "quadratic": {"amplitude": 0.3, "center": 2.0, "offset": 0.5},
    "pseudo_voigt": {**_LINE, "fraction": 0.3},
    "true_voigt": {**_LINE, "gamma": 0.4},
    "generalised_logistic": {"amplitude": 3.0, "shift": 4.0, "rate": 2.0, "shape": 1.6},
    "tauc": {"amplitude": 3.0, "e_gap": 2.0, "exponent": 1.5},
    "double_exponential": {"A1": 2.0, "lam1": 0.9, "A2": 1.0, "lam2": 0.2},
    "kww": {"amplitude": 3.0, "tau": 1.5, "beta": 0.6},
    "exp_over_linear": {"rate": 0.4, "lin_const": 0.5, "lin_slope": 0.02},
    "power_law_offset": {"amplitude": 3.0, "offset": 11.0, "shape": 0.6},
    "pearson7": {**_LINE, "m": 2.5},
    "split_pearson7": {
        "amplitude": 3.0,
        "center": 2.0,
        "sigma_l": 0.5,
        "sigma_r": 0.9,
        "m_l": 1.5,
        "m_r": 3.0,
    },
    "moffat": {**_LINE, "beta": 2.5},
    "students_t": {**_LINE, "nu": 3.0},
    "log_normal": {"amplitude": 3.0, "center": 2.0, "sigma": 0.3},
    "split_gaussian": {"amplitude": 3.0, "center": 2.0, "sigma_l": 0.5, "sigma_r": 0.9},
    "skewed_gaussian": {**_LINE, "gamma": 2.0},
    "exp_gaussian": {**_LINE, "gamma": 1.2},
    "mgh09_rational": {"amplitude": 0.2, "num_lin": 0.2, "den_lin": 0.1, "den_const": 0.14},
    "rational_cubic": {
        "a0": 1.0,
        "a1": 0.5,
        "a2": 0.2,
        "a3": 0.1,
        "b1": 0.1,
        "b2": 0.3,
        "b3": 0.05,
    },
    "power_saturation": {"amplitude": 3.0, "rate": 0.15},
    "saturating_exponential": {"amplitude": 3.0, "rate": 0.4},
    "fano": {"amplitude": 3.0, "center": 2.0, "gamma": 0.7, "q": 2.0},
    "breit_wigner": {**_LINE, "q": 2.0},
    "doniach_sunjic": {**_LINE, "gamma": 0.2},
    "asym_ir": {**_LINE, "k": 1.1},
    "cauchy_dispersion": {"a": 1.5, "b": 0.2, "c": 0.05},
}
"""One set of parameter values for each kind, none of them 1 or equal to another one's role."""

FROM_ZERO: Final = frozenset(
    {
        "double_exponential",
        "exp_over_linear",
        "mgh09_rational",
        "power_saturation",
        "rational_cubic",
        "saturating_exponential",
    }
)
"""Kinds that are used from ``x = 0`` on; some have a pole below."""
ZERO_BELOW: Final[Mapping[str, float]] = {
    "tauc": 2.0,
    "kww": 0.0,
    "log_normal": 0.0,
    "cauchy_dispersion": 0.0,
}
"""Kinds whose docstring says in words that the value is 0 up to this ``x``."""

LARGE: Final = 1e4
SMALL: Final = 1e-4
TOLERANCE: Final = 2e-4
"""Relative tolerance of a measured width or area; it holds ``2.355`` apart from ``2.36``."""


class Row(BaseModel):
    """One row of the table of the manual.

    Attributes:
        formula (str): The formula, the first code span of its cell.
        defined (dict[str, str]): The names the row or the text above the table defines.
        amplitude (str): What the amplitude means.
        width (str): What the width means.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    formula: str
    defined: dict[str, str]
    amplitude: str
    width: str


def _rows() -> dict[str, Row]:
    """Read the table of the manual.

    Returns:
        dict[str, Row]: By kind; a kind with two rows is refused.
    """
    section = PAGE.read_text(encoding="utf-8").partition(HEADING)[2].partition("\n## ")[0]
    above = definitions(section.partition("\n|")[0])
    rows: dict[str, Row] = {}
    for line in section.splitlines():
        if not line.startswith("| `"):
            continue
        kind, formula, amplitude, width = (cell.strip() for cell in line.strip("|").split(" | "))
        (name,) = spans(kind)
        assert name not in rows, name
        rows[name] = Row(
            formula=spans(formula)[0],
            defined=above | definitions(formula),
            amplitude=amplitude,
            width=width,
        )
    return rows


ROWS: Final = _rows()


def _curve(kind: str, numbers: Numbers, x: Curve) -> Curve:
    """Draw one kind with spectrafit-core.

    Returns:
        Curve: One value per point.
    """
    values = {f"c.{name}": value for name, value in numbers.items()}
    return kernel_curves((kernel_leaf("c", kind),), np.asarray(x, dtype=np.float64), values)["c"]


def _worked_out(
    formula: str, defined: Mapping[str, str], numbers: Numbers, x: float | Curve = math.nan
) -> Curve:
    given = {name: np.asarray(value) for name, value in numbers.items()}
    with np.errstate(all="ignore"):  # the branch of a case distinction that is not taken
        worked = evaluate(formula, {**given, "x": np.asarray(x)}, defined)
    assert np.isrealobj(worked)
    return np.asarray(worked, dtype=np.float64)


def _axis(kind: str, *, docstring: bool = False) -> Curve:
    low = 0.0 if kind in FROM_ZERO else -10.0
    x = np.linspace(low, 14.0, 1201)
    return x[x > ZERO_BELOW[kind]] if docstring and kind in ZERO_BELOW else x


def _agree(kind: str, formula: str, defined: Mapping[str, str], x: Curve) -> None:
    """Compare a formula with the engine to rounding, and require that it uses every parameter."""
    engine = _curve(kind, POINTS[kind], x)
    worked = np.broadcast_to(_worked_out(formula, defined, POINTS[kind], x), x.shape)
    assert np.ptp(engine) > 0.0 or kind == "constant"
    np.testing.assert_allclose(worked, engine, rtol=1e-11, atol=1e-13 * np.abs(engine).max())


def test_the_table_has_one_row_for_every_kind() -> None:
    assert set(ROWS) == set(KINDS)
    assert len(KINDS) == 34


@pytest.mark.parametrize("kind", KINDS)
def test_the_formula_of_the_manual_gives_the_curve_of_the_engine(kind: str) -> None:
    _agree(kind, ROWS[kind].formula, ROWS[kind].defined, _axis(kind))


def _docstring_formula(kind: str) -> tuple[str, dict[str, str]]:
    """Find the formula of a docstring.

    Returns:
        tuple[str, dict[str, str]]: The first code span that works with the first parameter of the
            kind and is no bare name, or the one parameter of the kind; then the names defined.
    """
    head = (CLASSES[kind].__doc__ or "").partition("Attributes:")[0]
    first = next(iter(POINTS[kind]))
    alone = len(POINTS[kind]) == 1
    formula = next(s for s in spans(head) if first in names_in(s) and (alone or s != first))
    return formula, definitions(head)


@pytest.mark.parametrize("kind", KINDS)
def test_the_formula_of_the_docstring_gives_the_curve_of_the_engine(kind: str) -> None:
    formula, defined = _docstring_formula(kind)
    _agree(kind, formula, defined, _axis(kind, docstring=True))
    if kind in ZERO_BELOW:
        below = np.linspace(ZERO_BELOW[kind] - 5.0, ZERO_BELOW[kind] - 0.01, 50)
        assert not _curve(kind, POINTS[kind], below).any()


@pytest.mark.parametrize("kind", [kind for kind in KINDS if kind != "exp_gaussian"])
def test_the_first_line_of_the_docstring_holds_the_formula(kind: str) -> None:
    """An agent sees only that line. The formula of ``exp_gaussian`` is too long for it."""
    line = (CLASSES[kind].__doc__ or "").splitlines()[0]
    assert _docstring_formula(kind)[0] in spans(line)


def test_the_first_line_of_the_modified_gaussian_names_the_area() -> None:
    assert (CLASSES["exp_gaussian"].__doc__ or "").startswith("Gaussian of area ``amplitude`` ")


class Shape(BaseModel):
    """A curve on a fine axis around its centre, for measuring it.

    Attributes:
        kind (str): The kind.
        numbers (dict[str, float]): Its parameter values.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    kind: str
    numbers: dict[str, float]

    def drawn(self, *, slope: bool = False) -> tuple[Curve, Curve]:
        """Draw 60 widths to each side, or the size of the slope there.

        Returns:
            tuple[Curve, Curve]: The distance from the centre and the values.
        """
        center = self.numbers["center"]
        widest = max(v for k, v in self.numbers.items() if k.startswith(("sigma", "gamma")))
        if self.kind == "exp_gaussian":
            widest = max(self.numbers["sigma"], 1.0 / self.numbers["gamma"])
        reach = center if self.kind == "log_normal" else 60.0 * widest
        away = np.linspace(-reach, reach, 240_001)
        values = _curve(self.kind, self.numbers, center + away)
        return away, np.abs(np.gradient(values, away)) if slope else values


def _half_places(away: Curve, values: Curve) -> tuple[float, float]:
    """Find where a peak has half its height, by linear interpolation.

    Returns:
        tuple[float, float]: Below and above the maximum.
    """
    top = int(np.argmax(values))
    half = values[top] / 2.0
    low = top - int(np.argmax(values[top::-1] < half))
    high = top + int(np.argmax(values[top:] < half))
    assert low < top < high
    below = np.interp(half, values[low : low + 2], away[low : low + 2])
    above = np.interp(-half, -values[high - 1 : high + 1], away[high - 1 : high + 1])
    return float(below), float(above)


def _spread(away: Curve, values: Curve) -> float:
    mean = np.sum(away * values) / np.sum(values)
    return float(np.sqrt(np.sum((away - mean) ** 2 * values) / np.sum(values)))


def _measured(what: str, side: str, shape: Shape) -> float:
    """Measure a width of a curve in the words of the table.

    Returns:
        float: The standard deviation, the half or the full width at half maximum.
    """
    away, values = shape.drawn(slope=side == "of the slope")
    if side.endswith("the centre"):
        kept = away <= 0.0 if side.startswith("below") else away >= 0.0
        away, values = np.abs(away[kept]), values[kept]
        order = np.argsort(away)
        away = np.concatenate([-away[order][:0:-1], away[order]])
        values = np.concatenate([values[order][:0:-1], values[order]])
    if what == "standard deviation":
        return _spread(away, values)
    below, above = _half_places(away, values)
    if what == "half width at half maximum":
        assert above == pytest.approx(-below, rel=1e-3)
        return (above - below) / 2.0
    return above - below


def _with(shape: Shape, name: str | None, word: str | None) -> Shape:
    """Set the parameter a statement speaks of: ``when `gamma` is 0``.

    Returns:
        Shape: The same curve with that value, or the curve itself without such words.
    """
    if name is None or word is None:
        return shape
    assert name in shape.numbers
    value = {"large": LARGE, "near 0": SMALL}.get(word)
    return shape.model_copy(
        update={"numbers": {**shape.numbers, name: float(word) if value is None else value}}
    )


def _number(formula: str, shape: Shape) -> float:
    return float(_worked_out(formula, ROWS[shape.kind].defined, shape.numbers))


def _at(shape: Shape, place: float) -> float:
    return float(_curve(shape.kind, shape.numbers, np.array([place, place + 1.0]))[0])


def _is_height(found: re.Match[str], shape: Shape) -> None:
    shape = _with(shape, found["name"], found["word"])
    _, values = shape.drawn()
    assert _at(shape, shape.numbers["center"]) == pytest.approx(shape.numbers["amplitude"])
    assert values.max() == pytest.approx(shape.numbers["amplitude"])


def _is_value_beside_the_maximum(_found: re.Match[str], shape: Shape) -> None:
    _, values = shape.drawn()
    assert _at(shape, shape.numbers["center"]) == pytest.approx(shape.numbers["amplitude"])
    assert values.max() > 1.1 * shape.numbers["amplitude"]


def _is_twice_the_value(_found: re.Match[str], shape: Shape) -> None:
    assert 2.0 * _at(shape, shape.numbers["center"]) == pytest.approx(shape.numbers["amplitude"])


def _is_area(_found: re.Match[str], shape: Shape) -> None:
    away, values = shape.drawn()
    amplitude = shape.numbers["amplitude"]
    assert float(np.trapezoid(values, away)) == pytest.approx(amplitude, rel=TOLERANCE)
    assert values.max() < 0.9 * amplitude


def _is_level(_found: re.Match[str], shape: Shape) -> None:
    for side in (-1.0, 1.0):
        far = _at(shape, side * 1e8)
        assert far == pytest.approx(shape.numbers["amplitude"], rel=1e-6)


def _is_value(found: re.Match[str], shape: Shape) -> None:
    place = _number(found["place"], shape)
    assert _at(shape, place) == pytest.approx(_number(found["value"], shape))


def _is_limit(found: re.Match[str], shape: Shape) -> None:
    assert _at(shape, 1e8) == pytest.approx(_number(found["value"], shape), rel=1e-6)


def _is_step(found: re.Match[str], shape: Shape) -> None:
    values = _curve(shape.kind, shape.numbers, np.linspace(-1e3, 1e3, 4001))
    values = values if found["way"] == "rises" else values[::-1]
    assert (np.diff(values) >= 0.0).all()
    assert values[0] == pytest.approx(0.0, abs=1e-3)
    assert values[-1] == pytest.approx(shape.numbers["amplitude"], rel=1e-3)


def _is_width(found: re.Match[str], shape: Shape) -> None:
    shape = _with(shape, found["name"], found["word"])
    measured = _measured(found["what"], (found["side"] or "").strip(), shape)
    assert measured == pytest.approx(shape.numbers[found["width"]], rel=TOLERANCE)


def _is_width_formula(found: re.Match[str], shape: Shape) -> None:
    measured = _measured(found["what"], "", shape)
    assert measured == pytest.approx(_number(found["value"], shape), rel=TOLERANCE)


def _is_share(found: re.Match[str], shape: Shape) -> None:
    shape = _with(shape, found["name"], found["word"])
    share = _at(shape, _number(found["place"], shape)) / shape.numbers["amplitude"]
    assert round(100.0 * share) == int(found["share"])


def _has_no_width(_found: re.Match[str], shape: Shape) -> None:
    assert width_rules(_component(shape)) == ()


def _component(shape: Shape) -> ComponentModel:
    return CLASSES[shape.kind].model_validate(
        {"id": "c", **{k: ParameterSpec(value=v) for k, v in shape.numbers.items()}}
    )


def _counts_as_the_nearer_end(found: re.Match[str], shape: Shape) -> None:
    """Compare the curve far and just outside the range with that of the nearer end."""
    name = found["name"]
    _, inside = shape.drawn()
    for end, away in (("low", -1.0), ("high", 1.0)):
        place = float(found[end])
        _, at_end = _with(shape, name, found[end]).drawn()
        within = {**shape.numbers, name: place - 0.01 * away}
        _, before = shape.model_copy(update={"numbers": within}).drawn()
        assert np.ptp(before - at_end) > 1e-3
        outside = [place + away * far for far in (1e-9, 0.2, 0.3, 1e3)]
        assert np.ptp(at_end - inside) > 0.01
        for value in outside:
            _, values = shape.model_copy(update={"numbers": {**shape.numbers, name: value}}).drawn()
            np.testing.assert_array_equal(values, at_end)


def _has_no_sign(found: re.Match[str], shape: Shape) -> None:
    name = found["name"]
    turned = {**shape.numbers, name: -shape.numbers[name]}
    (_, values), (_, other) = (
        shape.drawn(),
        shape.model_copy(update={"numbers": turned}).drawn(),
    )
    np.testing.assert_array_equal(values, other)


def _is_pure(found: re.Match[str], shape: Shape) -> None:
    assert dict(CLASSES[shape.kind].DIMENSIONS)[found["width"]] == "dimensionless"


def _are_rates(found: re.Match[str], shape: Shape) -> None:
    dimensions = dict(CLASSES[shape.kind].DIMENSIONS)
    assert {dimensions[found["first"]], dimensions[found["second"]]} == {"inverse_axis"}


type Check = Callable[[re.Match[str], Shape], None]

_WHEN: Final = r"(?: when `(?P<name>\w+)` is (?P<word>\d+|large|near 0))?"
_WHAT: Final = r"(?P<what>standard deviation|half width at half maximum|full width at half maximum)"
_SIDE: Final = r"(?P<side> (?:below|above) the centre| of the slope)?"
STATEMENTS: Final[tuple[tuple[re.Pattern[str], Check], ...]] = tuple(
    (re.compile(pattern), check)
    for pattern, check in (
        (rf"height at the centre{_WHEN}", _is_height),
        (r"value at the centre, not the maximum", _is_value_beside_the_maximum),
        (r"twice the value at the centre", _is_twice_the_value),
        (r"area, not the height", _is_area),
        (r"level far from the centre", _is_level),
        (r"the value at `x = (?P<place>[^`]+)` is `(?P<value>[^`]+)`", _is_value),
        (r"the limit for large `x` is `(?P<value>[^`]+)`", _is_limit),
        (r"height of the step, which (?P<way>rises|falls) along the axis", _is_step),
        (rf"`(?P<width>\w+)`: {_WHAT}{_SIDE}{_WHEN}", _is_width),
        (rf"the {_WHAT}(?: of the whole peak)? is `(?P<value>[^`]+)`", _is_width_formula),
        (
            rf"(?P<share>\d+) % of the step lies below `x = (?P<place>[^`]+)`{_WHEN}",
            _is_share,
        ),
        (r"no width", _has_no_width),
        (r"`(?P<width>\w+)` is a pure number", _is_pure),
        (r"`(?P<first>\w+)` and `(?P<second>\w+)` are rates", _are_rates),
        (
            r"`(?P<name>\w+)` below (?P<low>\d) counts as 0 and above (?P<high>\d) as 1",
            _counts_as_the_nearer_end,
        ),
        (r"the sign of `(?P<name>\w+)` does not count", _has_no_sign),
    )
)
"""Every sentence a cell may be made of, with what it says about the curve."""


def _hold(text: str, shape: Shape) -> None:
    """Measure every statement of a cell; one that is not in `STATEMENTS` fails."""
    for part in text.split("; "):
        matches = [(p.fullmatch(part), check) for p, check in STATEMENTS]
        found = [(match, check) for match, check in matches if match is not None]
        assert len(found) == 1, f"{shape.kind}: no measurement for the words {part!r}"
        ((match, check),) = found
        check(match, shape)


@pytest.mark.parametrize("cell", ["amplitude", "width"])
@pytest.mark.parametrize("kind", KINDS)
def test_what_the_manual_says_of_height_and_width_holds(kind: str, cell: str) -> None:
    row, shape = ROWS[kind], Shape(kind=kind, numbers=dict(POINTS[kind]))
    _hold(row.amplitude if cell == "amplitude" else row.width, shape)


@pytest.mark.parametrize("kind", KINDS)
def test_the_width_cell_names_every_width_of_the_kind(kind: str) -> None:
    shape = Shape(kind=kind, numbers=dict(POINTS[kind]))
    said = names_in(" ".join(spans(ROWS[kind].width)))
    assert {rule.parameter for rule in width_rules(_component(shape))} <= said


def _field(kind: str, name: str) -> str:
    """Read the first sentence a docstring says of a parameter.

    Returns:
        str: On one line, with the code spans of Markdown.
    """
    section = (CLASSES[kind].__doc__ or "").partition("Attributes:")[2]
    entry = rf"^( +){name} \(ParameterSpec\): (.*(?:\n\1 +\S.*)*)"
    found = re.search(entry, section, re.MULTILINE)
    assert found is not None
    text = " ".join(found.group(2).split()).replace("``", "`")
    return text.partition(". ")[0].removesuffix(".")


@pytest.mark.parametrize(
    ("kind", "what"),
    [("gaussian", "standard deviation"), ("lorentzian", "half width at half maximum")],
)
def test_the_first_sentences_of_gaussian_and_lorentzian_say_height_and_width(
    kind: str, what: str
) -> None:
    shape = Shape(kind=kind, numbers=dict(POINTS[kind]))
    height, _, unit = _field(kind, "amplitude").partition(", ")
    assert unit == "in the unit of the values"
    _hold(height.lower(), shape)
    width, _, full = _field(kind, "sigma").partition("; ")
    assert width.lower() == f"{what}, in the unit of the axis"
    _hold(f"`sigma`: {what}; {full}", shape)


@pytest.mark.parametrize("kind", STEPS)
def test_a_step_says_first_which_way_it_goes(kind: str) -> None:
    """The class, the amplitude and the manual agree with the curve on the direction."""
    values = _curve(kind, POINTS[kind], np.array([-40.0, 40.0]))
    way = "rises" if values[1] > values[0] else "falls"
    line = (CLASSES[kind].__doc__ or "").splitlines()[0]
    assert {"rises": " step, rising: ``", "falls": " step, falling: ``"}[way] in line
    assert _field(kind, "amplitude").startswith(
        f"Height of the step, which {way} along the axis for a positive `amplitude`"
    )
    assert f"which {way} along the axis" in ROWS[kind].amplitude


def _head(kind: str) -> str:
    """Read what a docstring says before its fields.

    Returns:
        str: On one line, with the code spans of Markdown.
    """
    head = (CLASSES[kind].__doc__ or "").partition("Attributes:")[0]
    return " ".join(head.split()).replace("``", "`")


@pytest.mark.parametrize(
    "kind",
    [
        "gaussian",
        "lorentzian",
        "pseudo_voigt",
        "log_normal",
        "split_gaussian",
        "skewed_gaussian",
        "asym_ir",
    ],
)
def test_the_area_of_a_docstring_is_the_area_under_the_curve(kind: str) -> None:
    """The substitution ``x = center + tan(u)`` reaches the far tails of a Lorentzian too."""
    found = re.search(r"\barea is `([^`]+)`", _head(kind))
    assert found is not None
    shape = Shape(kind=kind, numbers=dict(POINTS[kind]))
    step = math.pi / 400_000
    u = (np.arange(400_000) + 0.5) * step - math.pi / 2.0
    values = _curve(kind, shape.numbers, shape.numbers["center"] + np.tan(u))
    area = float(np.sum(values / np.cos(u) ** 2)) * step
    assert area == pytest.approx(_number(found[1], shape), rel=TOLERANCE)


_FIELDS: Final[Mapping[str, str]] = {
    "Height at the centre": "height at the centre",
    "Height at the maximum": "height at the centre",
    "Area under the peak": "area, not the height",
    "Value at the centre": "value at the centre, not the maximum",
    "Gaussian scale, twice the value at `center`": "twice the value at the centre",
}
"""What a field may say of the amplitude of a peak, in the words of the table."""


@pytest.mark.parametrize(
    "kind",
    [
        "gaussian",
        "lorentzian",
        "pseudo_voigt",
        "true_voigt",
        "pearson7",
        "split_pearson7",
        "moffat",
        "students_t",
        "log_normal",
        "split_gaussian",
        "skewed_gaussian",
        "exp_gaussian",
        "asym_ir",
    ],
)
def test_the_field_of_the_amplitude_says_what_it_is_on_the_curve(kind: str) -> None:
    said = _field(kind, "amplitude").removesuffix(", in the unit of the values")
    _hold(_FIELDS[said], Shape(kind=kind, numbers=dict(POINTS[kind])))


@pytest.mark.parametrize("kind", ["arctan_step", "erfc_step"])
def test_the_field_of_the_width_of_a_step_is_measured_on_its_slope(kind: str) -> None:
    said = _field(kind, "sigma").removeprefix("Width: ")
    found = re.fullmatch(rf"{_WHAT} of the (?:Gaussian )?derivative", said)
    assert found is not None
    _hold(f"`sigma`: {found['what']} of the slope", Shape(kind=kind, numbers=dict(POINTS[kind])))


@pytest.mark.parametrize("kind", STEPS)
def test_the_body_of_a_step_says_from_where_to_where_it_goes(kind: str) -> None:
    """A second word on the direction in the same docstring would need its own measurement."""
    head = _head(kind).partition(". ")[2] if kind != "generalised_logistic" else _head(kind)
    found = re.findall(
        r"\b(rises|falls)(?: along the axis)? from (0|(?:a positive )?`amplitude`)"
        r" to (0|(?:a positive )?`amplitude`)",
        head,
    )
    assert len(found) == 1
    ((way, start, end),) = found
    low, high = _curve(kind, POINTS[kind], np.array([-1e7, 1e7]))
    ends = [0.0 if said == "0" else POINTS[kind]["amplitude"] for said in (start, end)]
    assert [low, high] == pytest.approx(ends, abs=1e-5)
    assert way == ("rises" if high > low else "falls")
    others = re.findall(r"\b(?:rises|falls)\b(?! when the amplitude is negative)", head)
    assert others == [way]


@pytest.mark.parametrize(
    ("rate", "shape", "is_step"),
    [(1.0, 1.0, True), (-1.0, 1.0, False), (1.0, -1.0, False), (-1.0, -1.0, False)],
)
def test_the_generalised_logistic_rises_from_0_with_a_positive_rate_and_shape(
    rate: float, shape: float, *, is_step: bool
) -> None:
    """With one of them negative it falls; with both it rises, but from its height without end."""
    numbers = {"amplitude": 3.0, "shift": 0.0, "rate": rate, "shape": shape}
    low, high = _curve("generalised_logistic", numbers, np.array([-40.0, 40.0])).tolist()
    assert (high > low) is (rate * shape > 0.0)
    assert ([low, high] == pytest.approx([0.0, 3.0], abs=1e-6)) is is_step
    field = _field("generalised_logistic", "amplitude")
    assert "for a positive `amplitude` with a positive `rate` and `shape`" in field


def _as_in_the_table(words: str) -> Callable[[str], None]:
    """Give the measurement of a remark that repeats a statement of the table.

    Returns:
        Callable[[str], None]: Takes the kind and measures it.
    """

    def check(kind: str) -> None:
        _hold(words, Shape(kind=kind, numbers=dict(POINTS[kind])))

    return check


def _is_a_full_width(kind: str) -> None:
    large = {"breit_wigner": "q", "harmonic_ir": "center"}[kind]
    _as_in_the_table(f"`sigma`: full width at half maximum when `{large}` is large")(kind)


def _is_the_line_of_fano(_kind: str) -> None:
    """The same curve with half the width, and that ``gamma`` is a half width."""
    x, wide = _axis("fano"), POINTS["breit_wigner"]
    half = {**POINTS["fano"], "q": wide["q"], "gamma": wide["sigma"] / 2.0}
    np.testing.assert_allclose(_curve("fano", half, x), _curve("breit_wigner", wide, x), atol=1e-12)
    _as_in_the_table("`gamma`: half width at half maximum when `q` is large")("fano")


def _has_no_bounds(kind: str) -> None:
    numbers = dict(POINTS[kind])
    spec = _component(Shape(kind=kind, numbers=numbers)).model_dump()["fraction"]
    assert (spec["min"], spec["max"]) == (None, None)


_ENDS: Final = _as_in_the_table("`fraction` below 0 counts as 0 and above 1 as 1")
_BESIDE: Final = _as_in_the_table("value at the centre, not the maximum")
_REMARKS: Final[Mapping[str, Callable[[str], None]]] = {
    "the amplitude is the area under the peak, not its height": _as_in_the_table(
        "area, not the height"
    ),
    "the amplitude is twice the value at the centre": _as_in_the_table(
        "twice the value at the centre"
    ),
    "the amplitude is the value at the centre": _BESIDE,
    "The maximum lies beside the centre and is higher": _BESIDE,
    "`sigma` is a full width": _is_a_full_width,
    "In `fano`, `gamma` is the half width of the same line": _is_the_line_of_fano,
    "outside 0 to 1 the curve does not change with `fraction`": _ENDS,
    "A fitted value there says nothing": _ENDS,
    "Give `fraction` the bounds 0 and 1, it has none by default": _has_no_bounds,
}
"""Every sentence of the list below the table, with its measurement."""


def _below_the_table() -> str:
    section = PAGE.read_text(encoding="utf-8").partition(HEADING)[2].partition("\n## ")[0]
    return section.partition("These kinds are easy to read wrongly:")[2]


def test_every_remark_below_the_table_is_measured() -> None:
    remarks = [line for line in _below_the_table().splitlines() if line.startswith("- ")]
    assert len(remarks) == 5
    for remark in remarks:
        kinds, _, text = remark.removeprefix("- ").partition(": ")
        for sentence in text.removesuffix(".").split(". "):
            assert sentence in _REMARKS, sentence
            for kind in spans(kinds):
                _REMARKS[sentence](kind)


def test_the_section_on_the_direction_of_a_step_holds() -> None:
    """Each sentence on a direction is read and compared with the curves; others are refused."""
    text = " ".join(_below_the_table().partition("### The direction of a step")[2].split())
    first, second, third, fitted, *rest = text.split(". ")
    rise = re.fullmatch(r"With a positive amplitude (.+) (rise|fall) along the axis", first)
    so_too = re.fullmatch(r"So does (`\w+`) if `rate` and `shape` are positive too", second)
    alone = re.fullmatch(r"(`\w+`) (rises|falls) along the axis", third)
    assert rise is not None
    assert so_too is not None
    assert alone is not None
    said = dict.fromkeys((*spans(rise[1]), *spans(so_too[1])), f"{rise[2]}s")
    said |= dict.fromkeys(spans(alone[1]), alone[2])
    seen = {}
    for kind in STEPS:
        low, high = _curve(kind, POINTS[kind], np.array([-40.0, 40.0]))
        seen[kind] = "rises" if high > low else "falls"
    assert said == seen
    assert fitted == (
        "If you fit `erfc_step` to a rising edge, its amplitude comes out negative, and the "
        "background is the level above the edge, not below it"
    )
    assert not re.search(r"\b(?:rise|fall)", " ".join(rest))


def test_erfc_step_on_a_rising_edge_has_a_negative_amplitude_and_the_level_above() -> None:
    """The docstring, the field and the manual say it; a fit of an edge from 1 to 4 shows it."""
    x = np.linspace(-10.0, 14.0, 241)
    edge = 1.0 + _curve("tanh_step", POINTS["tanh_step"], x)
    parts = (
        ConstantBackground(id="bg", c=ParameterSpec(value=3.5)),
        ErfcStep(
            id="edge",
            amplitude=ParameterSpec(value=-2.0),
            center=ParameterSpec(value=2.5),
            sigma=ParameterSpec(value=1.0, min=0.01),
        ),
    )
    data = FitData(x=tuple(x.tolist()), y=tuple(edge.tolist()), axis_unit="eV", value_unit="counts")
    fit = fit_spectrum(FitRequest(model=FitModel(components=parts), data=data))
    background, height, *_ = (p.value for p in fit.outcome.parameters)
    assert (background, height) == pytest.approx((4.0, -3.0), abs=0.05)
    assert (
        "Fitted to a rising edge it gives a negative `amplitude`, on a background that is higher "
        "by the height of the edge"
    ) in _head("erfc_step")
    assert _field("erfc_step", "amplitude").endswith("a fit to a rising edge gives a negative one")


def test_the_docstrings_say_what_the_engine_does_outside_the_range() -> None:
    """The words of the docstrings beside the measurement of the same statement of the table."""
    _ENDS("pseudo_voigt")
    assert (
        "a `fraction` below 0 gives the curve of 0 and one above 1 the curve of 1, so a fitted "
        "value there says nothing. Give it the bounds 0 and 1; it has none by default."
    ) in _head("pseudo_voigt")
    _as_in_the_table("the sign of `gamma` does not count")("true_voigt")
    assert "a negative `gamma` gives the curve of the positive one" in _head("true_voigt")


@pytest.mark.parametrize(
    ("written", "meant"),
    [
        ("2 sigma**2", "2 * sigma ** 2"),
        ("sigma sqrt 2", "sigma * sqrt(2)"),
        ("Re w(z) / 2", "Re(w(z)) / 2"),
        ("gamma (x - 1)", "gamma * (x - 1)"),
        ("(x) (x)", "(x) * (x)"),
        ("-exp(-x)", "- exp(- x)"),
        ("a if x < 2 else b", "a if x < 2 else b"),
    ],
)
def test_a_formula_is_read_as_a_reader_reads_it(written: str, meant: str) -> None:
    assert explicit(written) == meant


@pytest.mark.parametrize(
    "text",
    [
        "__import__('os')",
        "x.real",
        "x[0]",
        "eval(x)",
        "exp",
        "(x",
        "x)",
        "x +",
        "[x for x in x]",
        "lambda: x",
        "unknown + x",
        "",
    ],
)
def test_a_text_that_is_no_formula_is_refused(text: str) -> None:
    with pytest.raises(FormulaError):
        evaluate(text, {"x": np.array([1.0])}, {})


def test_a_name_defined_by_itself_is_refused() -> None:
    with pytest.raises(FormulaError):
        evaluate("z", {"x": np.array([1.0])}, {"z": "z + x"})
