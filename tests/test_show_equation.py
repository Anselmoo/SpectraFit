"""An equation text in a figure: whole names, formatter text, a digest that follows the values.

Parameters `A1` and `A10` render correctly, and every value in the
`Text` layer is `render(format_value(value, sigma))`, the text the report shows.
"""

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from spectrafit.project.numbers import Style, format_value, render
from spectrafit.project.uncertainty import NoSigma, Sigma
from spectrafit.show.build import FigureBuildError, build
from spectrafit.show.builders import EquationParameter, equation_text
from spectrafit.show.draft import NEUTRAL, AxisDraft, FigureDraft, PanelDraft, PointsDraft
from spectrafit.show.palette import REFERENCE
from spectrafit.show.spec import FigureSpec, Text, figure_digest

_SIGMA = Sigma(value=0.0987, method="engine_covariance")


def _parameter(name: str, value: float, sigma: Sigma | NoSigma = _SIGMA) -> EquationParameter:
    return EquationParameter(name=name, value=value, sigma=sigma)


def _spec(text: str) -> FigureSpec:
    layer = equation_text(text, (), x=1.0, y=1.0)
    panel = PanelDraft(
        x=AxisDraft(label="x", unit="eV"),
        y=AxisDraft(label="y", unit="a.u."),
        layers=(PointsDraft(x=(0.0, 1.0, 2.0), y=(1.0, 2.0, 3.0), label="d"), layer),
    )
    return build(FigureDraft(panels=(panel,), description="equation"), NEUTRAL)


def _shown(value: float, sigma: Sigma | NoSigma) -> str:
    return render(format_value(value, sigma), "paren")


def test_a1_and_a10_are_matched_as_whole_names() -> None:
    parameters = (_parameter("A1", 23.4567), _parameter("A10", 7113.2049))
    layer = equation_text("y = A1 + A10 * x + A1 * A10", parameters, x=0.0, y=0.0)
    a1, a10 = _shown(23.4567, _SIGMA), _shown(7113.2049, _SIGMA)
    assert layer.text == f"y = {a1} + {a10} * x + {a1} * {a10}"
    assert a1 != a10


def test_the_order_of_the_parameters_does_not_change_the_text() -> None:
    parameters = (_parameter("A1", 1.5), _parameter("A10", 2.5))
    forward = equation_text("A1 A10 A100", parameters, x=0.0, y=0.0).text
    backward = equation_text("A1 A10 A100", parameters[::-1], x=0.0, y=0.0).text
    assert forward == backward
    assert forward.endswith(" A100")


def test_text_that_is_no_parameter_stays_as_written() -> None:
    layer = equation_text("f(t) = A * exp(-t / tau)", (_parameter("A", 2.0),), x=0.0, y=0.0)
    assert layer.text == f"f(t) = {_shown(2.0, _SIGMA)} * exp(-t / tau)"


def test_a_parameter_without_sigma_shows_its_reason() -> None:
    reason = NoSigma(reason="at_bound")
    layer = equation_text("A", (_parameter("A", 2.0, reason),), x=0.0, y=0.0)
    assert layer.text == render(format_value(2.0, reason), "paren")
    assert "at_bound" in layer.text


def test_the_unit_and_the_style_reach_the_text() -> None:
    parameter = EquationParameter(name="w", value=1.2345e-7, sigma=_SIGMA, unit="s")
    layer = equation_text("w", (parameter,), x=0.0, y=0.0, style="plusminus")
    assert layer.text == render(format_value(1.2345e-7, _SIGMA, unit="s"), "plusminus")


@pytest.mark.parametrize(
    ("template", "style", "names"),
    [
        ("   ", "paren", ("A",)),
        ("A", "columns", ("A",)),
        ("A", "paren", ("A", "A")),
    ],
)
def test_an_unusable_equation_is_refused_with_the_fix(
    template: str, style: Style, names: tuple[str, ...]
) -> None:
    parameters = tuple(_parameter(name, 1.0) for name in names)
    with pytest.raises(FigureBuildError) as caught:
        equation_text(template, parameters, x=0.0, y=0.0, style=style)
    assert caught.value.next_step


@pytest.mark.parametrize("name", ["\u03bc", "A 1", "1A", "", "A-1"])
def test_a_name_no_template_could_match_is_refused(name: str) -> None:
    with pytest.raises(ValidationError):
        EquationParameter(name=name, value=1.0, sigma=_SIGMA)


def test_the_anchor_and_the_colour_reach_the_layer() -> None:
    layer = equation_text(
        "A", (_parameter("A", 1.0),), x=1.5, y=-2.0, anchor="right", color="#123abc"
    )
    assert (layer.x, layer.y, layer.anchor, layer.color) == (1.5, -2.0, "right", "#123abc")
    default = equation_text("A", (_parameter("A", 1.0),), x=0.0, y=0.0)
    assert (default.anchor, default.color) == ("left", REFERENCE)


def test_the_figure_digest_follows_the_value_in_the_text() -> None:
    one = _spec(equation_text("A1", (_parameter("A1", 23.4567),), x=0.0, y=0.0).text)
    other = _spec(equation_text("A1", (_parameter("A1", 23.4667),), x=0.0, y=0.0).text)
    same = _spec(equation_text("A1", (_parameter("A1", 23.4567),), x=0.0, y=0.0).text)
    assert figure_digest(one) != figure_digest(other)
    assert figure_digest(one) == figure_digest(same)
    (text,) = [layer for layer in one.panels[0].layers if isinstance(layer, Text)]
    assert text.text == _shown(23.4567, _SIGMA)


_NAMES = st.from_regex(r"[A-Za-z][A-Za-z0-9_]{0,5}", fullmatch=True)


@given(
    names=st.lists(_NAMES, min_size=1, max_size=6, unique=True),
    values=st.lists(
        st.floats(min_value=-1e9, max_value=1e9, allow_nan=False, allow_infinity=False),
        min_size=6,
        max_size=6,
    ),
    sigmas=st.lists(st.floats(min_value=1e-9, max_value=1e6), min_size=6, max_size=6),
)
def test_every_value_in_the_text_is_the_formatter_text(
    names: list[str], values: list[float], sigmas: list[float]
) -> None:
    """The text between the separators is `render(format_value(v, sigma))`."""
    parameters = tuple(
        _parameter(name, values[i], Sigma(value=sigmas[i], method="engine_covariance"))
        for i, name in enumerate(names)
    )
    layer = equation_text(" | ".join(names), parameters, x=0.0, y=0.0)
    expected = [render(format_value(p.value, p.sigma), "paren") for p in parameters]
    assert layer.text.split(" | ") == expected
