"""Error and finding texts: each names the problem and the next step (SpectraFitError contract).

A user or an agent reads these words, so the tests pin them (mutation testing of
`spectrafit.show`).
"""

import pytest
from pydantic import ValidationError

from spectrafit.show.build import FigureBuildError, build
from spectrafit.show.draft import (
    AxisDraft,
    FigureDraft,
    LineDraft,
    PanelDraft,
    RasterDraft,
    RuleDraft,
)
from spectrafit.show.mpl import render
from spectrafit.show.palette import contrast_ratio
from spectrafit.show.spec import (
    AxisSpec,
    Band,
    FigureError,
    Line,
    Panel,
    Points,
    Rect,
)
from spectrafit.show.validate import FigureFinding, FigureRuleError, validate


def _draft(*layers: LineDraft | RuleDraft | RasterDraft, y: AxisDraft) -> FigureDraft:
    panel = PanelDraft(x=AxisDraft(label="energy", unit="eV"), y=y, layers=layers)
    return FigureDraft(panels=(panel,), description="a test figure")


def test_the_log_guard_says_where_and_what_to_do() -> None:
    draft = _draft(
        LineDraft(x=(0.0, 1.0), y=(1.0, 0.0), label="model"),
        y=AxisDraft(label="i", unit="u", scale="log"),
    )
    with pytest.raises(FigureBuildError) as caught:
        build(draft)
    assert str(caught.value) == (
        "panel 0 layer 0 (line 'model') has a value of 0 on the logarithmic y axis, which "
        "cannot show it. Next step: remove or correct the value, or use a linear axis; values "
        "and error-bar ends are never dropped silently."
    )


def test_an_explicit_log_limit_must_be_positive() -> None:
    axis = AxisDraft(label="i", unit="u", scale="log", limits=(-2.0, 5.0))
    with pytest.raises(FigureBuildError) as caught:
        build(_draft(LineDraft(x=(0.0, 1.0), y=(1.0, 2.0)), y=axis))
    assert str(caught.value) == (
        "panel 0, y axis is logarithmic but its lower limit is -2. Next step: "
        "give a positive lower limit or use a linear axis."
    )


def test_an_axis_without_data_asks_for_a_layer_or_limits() -> None:
    with pytest.raises(FigureBuildError) as caught:
        build(_draft(RuleDraft(orientation="vertical", value=1.0), y=AxisDraft(label="i")))
    assert str(caught.value) == (
        "panel 0, y axis has no layer that puts a value on it. Next step: "
        "add a layer with data on this axis or give its limits."
    )


def test_values_too_large_for_a_margin_say_so() -> None:
    draft = _draft(LineDraft(x=(0.0, 1.0), y=(-1.7e308, 1.7e308)), y=AxisDraft(label="i"))
    with pytest.raises(FigureBuildError) as caught:
        build(draft)
    assert str(caught.value) == (
        "panel 0, y axis holds values too large to give limits with a margin. Next step: "
        "rescale the values or give explicit limits."
    )


def test_a_malformed_colour_is_named_and_the_form_given() -> None:
    with pytest.raises(FigureError) as caught:
        contrast_ratio("blue", "#ffffff")
    assert str(caught.value) == (
        "'blue' is not a colour of the form #rrggbb. Next step: "
        "write the colour as six hex digits after a #."
    )


def test_an_unknown_file_format_names_the_three_good_ones() -> None:
    spec = build(_draft(LineDraft(x=(0.0, 1.0), y=(1.0, 2.0)), y=AxisDraft(label="i", unit="u")))
    with pytest.raises(FigureError) as caught:
        render(spec, "tiff")  # ty: ignore[invalid-argument-type]  # a runtime string from a door
    assert str(caught.value) == (
        "format 'tiff' is not one of svg, pdf, png. Next step: ask for svg, pdf or png."
    )


def _spec_with(*layers: LineDraft | RasterDraft, y_unit: str | None = "u") -> object:
    return build(_draft(*layers, y=AxisDraft(label="i", unit=y_unit)))


def test_a_broken_rule_message_lists_every_finding_and_a_next_step() -> None:
    raster = RasterDraft(values=((0.0, 1.0),), x0=0.0, x1=1.0, y0=0.0, y1=1.0, cmap="jet")
    scaled = LineDraft(x=(0.0, 1.0), y=(1.0, 2.0), scale=3.0, offset=-1.0)
    draft = _draft(raster, scaled, y=AxisDraft(label="i", unit="u"))
    spec = build(draft)
    report = validate(spec)
    messages = [f.message for f in report.findings]
    first = "panel 0 layer 0: the colour map 'jet' is a rainbow map; "
    first += "use a perceptually ordered one such as 'viridis'"
    second = "panel 0 layer 1: the trace is drawn as 3 * y + -1 "
    second += "and has no transform_label that says so"
    assert messages == [first, second]
    error = FigureRuleError(report.blocking)
    assert (
        error.problem
        == f"the figure breaks 2 rule(s): colormap: {messages[0]}; scale-label: {messages[1]}"
    )
    assert (
        error.next_step
        == "fix the figure as each finding says; a rule that blocks is never overridden"
    )


def test_the_unit_warning_names_the_panel_the_axis_and_the_label() -> None:
    spec = build(
        FigureDraft(
            panels=(
                PanelDraft(
                    x=AxisDraft(label="energy"),
                    y=AxisDraft(label="intensity"),
                    layers=(LineDraft(x=(0.0, 1.0), y=(1.0, 2.0)),),
                ),
            ),
            description="d",
        )
    )
    assert [(f.rule, f.severity, f.message) for f in validate(spec).findings] == [
        ("axis-unit", "warn", "panel 0: the x axis 'energy' states no unit"),
        ("axis-unit", "warn", "panel 0: the y axis 'intensity' states no unit"),
    ]
    assert isinstance(validate(spec).findings[0], FigureFinding)


def test_array_length_errors_list_every_length() -> None:
    with pytest.raises(ValidationError, match=r"x has 2, y has 3"):
        Line(x=(0.0, 1.0), y=(0.0, 1.0, 2.0), color="#000000")
    with pytest.raises(ValidationError, match=r"x has 2, y_err has 1"):
        Points(x=(0.0, 1.0), y=(0.0, 1.0), y_err=(0.1,), color="#000000")
    with pytest.raises(ValidationError, match=r"x0 has 1, x1 has 2, y0 has 1, y1 has 1"):
        Rect(x0=(0.0,), x1=(0.0, 1.0), y0=(0.0,), y1=(1.0,), color="#000000")


def test_validator_messages_name_the_rule_that_broke() -> None:
    with pytest.raises(ValidationError, match="n_source 2 is below the 3 points kept"):
        Line(x=(0.0, 1.0, 2.0), y=(0.0, 1.0, 2.0), color="#000000", n_source=2)
    with pytest.raises(ValidationError, match="y_err must not be negative"):
        Points(x=(0.0, 1.0), y=(0.0, 1.0), y_err=(0.1, -0.1), color="#000000")
    with pytest.raises(ValidationError, match="y_low must not exceed y_high"):
        Band(x=(0.0, 1.0), y_low=(1.0, 1.0), y_high=(0.0, 0.0), color="#000000")
    with pytest.raises(ValidationError, match=r"limits need lo < hi, got 1.0 and 1.0"):
        AxisSpec(label="x", lo=1.0, hi=1.0, ticks=(), tick_labels=())
    with pytest.raises(ValidationError, match="a log axis needs a positive lower limit"):
        AxisSpec(label="x", scale="log", lo=0.0, hi=1.0, ticks=(), tick_labels=())
    with pytest.raises(ValidationError, match="1 ticks but 0 tick labels"):
        AxisSpec(label="x", lo=0.0, hi=1.0, ticks=(0.5,), tick_labels=())
    with pytest.raises(ValidationError, match="ticks must increase strictly and lie inside"):
        AxisSpec(label="x", lo=0.0, hi=1.0, ticks=(0.5, 0.2), tick_labels=("a", "b"))


def test_a_panel_needs_a_layer() -> None:
    axis = AxisSpec(label="x", lo=0.0, hi=1.0, ticks=(), tick_labels=())
    with pytest.raises(ValidationError):
        Panel(x=axis, y=axis, layers=())
