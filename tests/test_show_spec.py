"""The resolved FigureSpec: closed layer budget, validators, digest, palette.

Exactly eight layer kinds and a test that fails on a ninth. The default
palette has at least 3:1 contrast against white and stays separable under colour-vision
deficiency (the simulation is the Machado 2009 matrices, owned by this test).
"""

import itertools
import math
from typing import cast, get_args

import numpy as np
import pytest
from pydantic import BaseModel, TypeAdapter, ValidationError

from spectrafit.show.build import build
from spectrafit.show.draft import NEUTRAL, AxisDraft, FigureDraft, LineDraft, PanelDraft, TextDraft
from spectrafit.show.palette import PALETTE, REFERENCE, WHITE, contrast_ratio, luminance
from spectrafit.show.spec import (
    SECONDARY_ROUNDING,
    AxisSpec,
    Band,
    FigureError,
    FigureSpec,
    Layer,
    Line,
    Panel,
    Path,
    Points,
    Raster,
    RasterNorm,
    Rect,
    Rule,
    Text,
    figure_digest,
)

OKABE_ITO_FAILING = ("#e69f00", "#56b4e9", "#f0e442")
CVD_MATRICES = {
    "deuteranopia": (
        (0.367322, 0.860646, -0.227968),
        (0.280085, 0.672501, 0.047413),
        (-0.011820, 0.042940, 0.968881),
    ),
    "protanopia": (
        (0.152286, 1.052583, -0.204868),
        (0.114503, 0.786281, 0.099216),
        (-0.003882, -0.048116, 1.051998),
    ),
    "tritanopia": (
        (1.255528, -0.076749, -0.178779),
        (-0.078411, 0.930809, 0.147602),
        (0.004733, 0.691367, 0.303900),
    ),
}
MIN_CVD_DELTA_E = 15.0


def _axis(label: str = "x", lo: float = 0.0, hi: float = 1.0) -> AxisSpec:
    return AxisSpec(label=label, unit="eV", lo=lo, hi=hi, ticks=(lo, hi), tick_labels=("a", "b"))


def _spec(*, layers: tuple[Layer, ...] | None = None, description: str = "a figure") -> FigureSpec:
    line = Line(x=(0.0, 1.0), y=(0.0, 1.0), color="#0072b2")
    return FigureSpec(
        width_mm=120.0,
        height_mm=80.0,
        row_ratios=(1.0,),
        panels=(Panel(x=_axis("x"), y=_axis("y"), layers=layers or (line,)),),
        target_id="neutral",
        target_version="1",
        font_size_pt=8.0,
        line_width_pt=1.0,
        description=description,
    )


def _layer_classes() -> tuple[type[BaseModel], ...]:
    union = get_args(Layer.__value__)[0]
    return cast("tuple[type[BaseModel], ...]", get_args(union))


def _linear(hexcolour: str) -> np.ndarray:
    rgb = np.array([int(hexcolour[i : i + 2], 16) for i in (1, 3, 5)]) / 255.0
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _lab(linear: np.ndarray) -> np.ndarray:
    to_xyz = np.array(
        [[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]
    )
    xyz = to_xyz @ linear / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def _seen(hexcolour: str, kind: str) -> np.ndarray:
    linear = _linear(hexcolour)
    if kind != "normal":
        linear = np.clip(np.array(CVD_MATRICES[kind]) @ linear, 0.0, 1.0)
    return _lab(linear)


def test_layer_union_has_exactly_the_eight_layer_kinds() -> None:
    classes = _layer_classes()
    assert {cls.__name__ for cls in classes} == {
        "Line",
        "Points",
        "Band",
        "Rect",
        "Rule",
        "Raster",
        "Path",
        "Text",
    }
    assert len(classes) == 8
    kinds = [get_args(cls.model_fields["kind"].annotation)[0] for cls in classes]
    assert sorted(kinds) == ["band", "line", "path", "points", "raster", "rect", "rule", "text"]
    assert len(set(kinds)) == 8


def test_a_ninth_kind_does_not_validate() -> None:
    adapter = TypeAdapter(Layer)
    with pytest.raises(ValidationError):
        adapter.validate_python({"kind": "pie", "x": (0.0, 1.0)})
    assert isinstance(
        adapter.validate_python(Line(x=(0.0, 1.0), y=(1.0, 2.0), color="#000000")), Line
    )


def test_every_kind_round_trips_through_the_union() -> None:
    layers: tuple[Layer, ...] = (
        Line(x=(0.0, 1.0), y=(0.0, 1.0), color="#0072b2"),
        Points(x=(0.0, 1.0), y=(0.0, 1.0), y_err=(0.1, 0.1), color="#0072b2"),
        Band(x=(0.0, 1.0), y_low=(0.0, 0.0), y_high=(1.0, 1.0), color="#0072b2"),
        Rect(x0=(0.0,), x1=(1.0,), y0=(0.0,), y1=(1.0,), color="#0072b2"),
        Rule(orientation="horizontal", value=0.5, color="#0072b2"),
        Raster(
            values=((0.0, 1.0),), x0=0.0, x1=1.0, y0=0.0, y1=1.0, vmin=0.0, vmax=1.0, cmap="viridis"
        ),
        Path(x=(0.0, 1.0), y=(0.0, 1.0), color="#0072b2"),
        Text(x=0.0, y=0.0, text="hello", color="#0072b2"),
    )
    adapter = TypeAdapter(Layer)
    for layer in layers:
        assert adapter.validate_json(adapter.dump_json(layer)) == layer
    assert {type(layer) for layer in layers} == set(_layer_classes())


@pytest.mark.parametrize(
    "build",
    [
        lambda: Line(x=(0.0, 1.0), y=(0.0,), color="#000000"),
        lambda: Line(x=(0.0, 1.0), y=(0.0, 1.0), color="red"),
        lambda: Line(x=(0.0, float("nan")), y=(0.0, 1.0), color="#000000"),
        lambda: Line(x=(0.0, 1.0), y=(0.0, 1.0), color="#000000", n_source=1),
        lambda: Line(x=(0.0, 1.0, 2.0), y=(0.0, 1.0, 2.0), color="#000000", n_source=2),
        lambda: Points(x=(0.0, 1.0), y=(0.0, 1.0), y_err=(0.1,), color="#000000"),
        lambda: Points(x=(0.0, 1.0), y=(0.0, 1.0), x_err=(0.1, -0.1), color="#000000"),
        lambda: Band(x=(0.0, 1.0), y_low=(1.0, 1.0), y_high=(0.0, 0.0), color="#000000"),
        lambda: Band(x=(0.0, 1.0), y_low=(0.0,), y_high=(1.0, 1.0), color="#000000"),
        lambda: Rect(x0=(1.0,), x1=(0.0,), y0=(0.0,), y1=(1.0,), color="#000000"),
        lambda: Rect(x0=(0.0,), x1=(1.0,), y0=(1.0,), y1=(0.0,), color="#000000"),
        lambda: Rect(x0=(0.0,), x1=(1.0, 2.0), y0=(0.0,), y1=(1.0,), color="#000000"),
        lambda: Raster(
            values=((0.0, 1.0), (0.0,)),
            x0=0.0,
            x1=1.0,
            y0=0.0,
            y1=1.0,
            vmin=0.0,
            vmax=1.0,
            cmap="v",
        ),
        lambda: Raster(
            values=((0.0, 1.0),), x0=1.0, x1=1.0, y0=0.0, y1=1.0, vmin=0.0, vmax=1.0, cmap="v"
        ),
        lambda: Raster(
            values=((0.0, 1.0),), x0=0.0, x1=1.0, y0=0.0, y1=1.0, vmin=1.0, vmax=1.0, cmap="v"
        ),
        lambda: Raster(values=((),), x0=0.0, x1=1.0, y0=0.0, y1=1.0, vmin=0.0, vmax=1.0, cmap="v"),
        lambda: Path(x=(0.0, 1.0), y=(0.0, 1.0, 2.0), color="#000000"),
        lambda: AxisSpec(label="x", lo=1.0, hi=1.0, ticks=(), tick_labels=()),
        lambda: AxisSpec(label="x", scale="log", lo=0.0, hi=1.0, ticks=(), tick_labels=()),
        lambda: AxisSpec(label="x", lo=0.0, hi=1.0, ticks=(0.5,), tick_labels=()),
        lambda: AxisSpec(label="x", lo=0.0, hi=1.0, ticks=(0.5, 0.2), tick_labels=("a", "b")),
        lambda: AxisSpec(label="x", lo=0.0, hi=1.0, ticks=(0.5, 1.5), tick_labels=("a", "b")),
        lambda: AxisSpec(label="x", lo=0.0, hi=1.0, ticks=(0.5, 0.5), tick_labels=("a", "b")),
    ],
)
def test_models_refuse_what_a_renderer_could_not_draw(build: object) -> None:
    assert callable(build)
    with pytest.raises(ValidationError):
        build()


def test_figure_grid_is_checked() -> None:
    panel = Panel(x=_axis(), y=_axis(), layers=(Line(x=(0.0, 1.0), y=(0.0, 1.0), color="#000000"),))
    common = {
        "width_mm": 120.0,
        "height_mm": 80.0,
        "target_id": "neutral",
        "target_version": "1",
        "font_size_pt": 8.0,
        "line_width_pt": 1.0,
        "description": "d",
    }
    with pytest.raises(ValidationError, match="row_ratios"):
        FigureSpec(**common, row_ratios=(1.0, 1.0), panels=(panel,))
    with pytest.raises(ValidationError, match="share a grid cell"):
        FigureSpec(**common, row_ratios=(1.0,), panels=(panel, panel))
    outside = panel.model_copy(update={"row": 1})
    with pytest.raises(ValidationError, match="outside"):
        FigureSpec(**common, row_ratios=(1.0,), panels=(outside,))
    with pytest.raises(ValidationError):
        FigureSpec(**common, row_ratios=(math.inf,), panels=(panel,))


def test_digest_is_canonical_and_sensitive() -> None:
    spec = _spec()
    digest = figure_digest(spec)
    assert digest.startswith("sha256:")
    assert len(digest) == len("sha256:") + 64
    assert figure_digest(_spec()) == digest
    assert figure_digest(_spec(description="another figure")) != digest
    other = Line(x=(0.0, 1.0), y=(0.0, 1.0000001), color="#0072b2")
    assert figure_digest(_spec(layers=(other,))) != digest
    assert figure_digest(FigureSpec.model_validate_json(spec.model_dump_json())) == digest


def test_a_changed_text_value_changes_the_figure_digest() -> None:
    def resolved(text: str) -> FigureSpec:
        panel = PanelDraft(
            x=AxisDraft(label="x"),
            y=AxisDraft(label="y"),
            layers=(
                LineDraft(x=(0.0, 1.0), y=(0.0, 1.0)),
                TextDraft(x=0.5, y=0.5, text=text),
            ),
        )
        return build(FigureDraft(panels=(panel,), description="a figure with a text"))

    spec = resolved("A1 = 1.5, A10 = 2.5")
    text = next(layer for layer in spec.panels[0].layers if isinstance(layer, Text))
    assert text.text == "A1 = 1.5, A10 = 2.5"
    assert figure_digest(resolved("A1 = 1.5, A10 = 2.5")) == figure_digest(spec)
    assert figure_digest(resolved("A1 = 1.5, A10 = 2.6")) != figure_digest(spec)
    assert figure_digest(FigureSpec.model_validate_json(spec.model_dump_json())) == figure_digest(
        spec
    )


def test_contrast_ratio_on_known_values() -> None:
    assert contrast_ratio("#000000", "#ffffff") == pytest.approx(21.0)
    assert contrast_ratio("#ffffff", "#000000") == pytest.approx(21.0)
    assert contrast_ratio("#ffffff", "#ffffff") == pytest.approx(1.0)
    assert contrast_ratio("#777777", "#ffffff") == pytest.approx(4.48, abs=0.01)
    assert luminance("#FFFFFF") == pytest.approx(1.0)
    assert luminance("#000000") == 0.0
    with pytest.raises(FigureError, match="#rrggbb"):
        luminance("blue")


def test_okabe_ito_orange_sky_blue_and_yellow_fail_three_to_one() -> None:
    assert all(contrast_ratio(colour, WHITE) < 3.0 for colour in OKABE_ITO_FAILING)


def test_every_default_colour_has_three_to_one_against_white() -> None:
    assert len(PALETTE) == len(set(PALETTE)) >= 5
    assert NEUTRAL.palette == PALETTE
    for colour in (*PALETTE, REFERENCE):
        assert contrast_ratio(colour, WHITE) >= 3.0, colour
    assert not set(PALETTE) & set(OKABE_ITO_FAILING)


@pytest.mark.parametrize("kind", ["normal", *CVD_MATRICES])
def test_default_palette_stays_separable_under_cvd(kind: str) -> None:
    for first, second in itertools.combinations(PALETTE, 2):
        delta = float(np.linalg.norm(_seen(first, kind) - _seen(second, kind)))
        assert delta >= MIN_CVD_DELTA_E, (kind, first, second, delta)


def test_dark_colours_use_the_linear_segment_of_the_srgb_curve() -> None:
    assert luminance("#0a0a0a") == pytest.approx(10 / 255 / 12.92, rel=1e-9)
    assert luminance("#0b0b0b") == pytest.approx(((11 / 255 + 0.055) / 1.055) ** 2.4, rel=1e-9)
    assert contrast_ratio("#0a0a0a", "#000000") == pytest.approx((10 / 255 / 12.92 + 0.05) / 0.05)


def _raster(**fields: object) -> dict[str, object]:
    base: dict[str, object] = {
        "values": ((1.0, 4.0), (9.0, 16.0)),
        "x0": 0.0,
        "x1": 1.0,
        "y0": 0.0,
        "y1": 1.0,
        "vmin": 1.0,
        "vmax": 16.0,
        "cmap": "viridis",
    }
    return base | fields


def test_a_raster_norm_is_one_of_three_and_defaults_to_linear() -> None:
    assert get_args(RasterNorm.__value__) == ("linear", "log", "asinh")
    assert Raster.model_validate(_raster()).norm == "linear"
    for norm in ("linear", "log", "asinh"):
        assert Raster.model_validate(_raster(norm=norm)).norm == norm
    for bad in ("symlog", "power", "lut", "LINEAR"):
        with pytest.raises(ValidationError):
            Raster.model_validate(_raster(norm=bad))


def test_a_log_raster_needs_positive_limits_and_values() -> None:
    with pytest.raises(ValidationError, match="log norm"):
        Raster.model_validate(_raster(norm="log", vmin=0.0))
    with pytest.raises(ValidationError, match="log norm"):
        Raster.model_validate(_raster(norm="log", values=((0.0, 4.0), (9.0, 16.0))))
    assert Raster.model_validate(_raster(values=((0.0, 4.0), (9.0, 16.0)), vmin=0.0)).vmin == 0.0


def test_a_raster_spec_carries_numbers_only_never_a_limit_request() -> None:
    for missing in ("vmin", "vmax"):
        fields = _raster()
        del fields[missing]
        with pytest.raises(ValidationError):
            Raster.model_validate(fields)
    for request in ({"kind": "quantiles", "lo": 0.01, "hi": 0.99}, None, "auto"):
        with pytest.raises(ValidationError):
            Raster.model_validate(_raster(limits=request))
    with pytest.raises(ValidationError):
        Raster.model_validate(_raster(vmin="auto"))


def _top_axis(**fields: object) -> AxisSpec:
    base: dict[str, object] = {
        "label": "energy",
        "unit": "eV",
        "lo": 2.0,
        "hi": 10.0,
        "ticks": (2.0, 10.0),
        "tick_labels": ("2.0", "10.0"),
    }
    return AxisSpec.model_validate(base | fields)


def _secondary(**fields: object) -> dict[str, object]:
    base: dict[str, object] = {
        "label": "wavelength",
        "unit": "nm",
        "transform": {"kind": "reciprocal", "scale": 1000.0},
        "ticks": (2.0, 5.0, 10.0),
        "tick_labels": ("500", "200", "100"),
    }
    return base | fields


def test_a_secondary_axis_round_trips_and_checks_its_labels_against_the_transform() -> None:
    axis = _top_axis(secondary=_secondary())
    assert axis.secondary is not None
    assert axis.secondary.transform.forward(5.0) == 200.0
    assert axis.secondary.transform.inverse(200.0) == 5.0
    assert AxisSpec.model_validate_json(axis.model_dump_json()) == axis
    affine = {"kind": "affine", "scale": 2.0, "offset": 1.0}
    assert _top_axis(secondary=_secondary(transform=affine, tick_labels=("5", "11", "21")))
    wrong = ("500", "200", "99.9999")
    with pytest.raises(ValidationError, match="differs from"):
        _top_axis(secondary=_secondary(tick_labels=wrong))
    within = ("500.0000000001", "200", "100")
    assert _top_axis(secondary=_secondary(tick_labels=within)).secondary is not None
    with pytest.raises(ValidationError, match="differs from"):
        _top_axis(secondary=_secondary(tick_labels=("500.000001", "200", "100")))


@pytest.mark.parametrize(
    ("axis", "second", "fragment"),
    [
        ({"scale": "log"}, {}, "log axis is not supported"),
        ({"lo": 0.0, "ticks": (0.0, 10.0)}, {"ticks": (1.0,), "tick_labels": ("1",)}, "above zero"),
        ({}, {"tick_labels": ("500", "200")}, "3 secondary ticks but 2 labels"),
        ({}, {"ticks": (2.0, 5.0, 11.0)}, "inside the limits"),
        ({}, {"ticks": (5.0, 2.0, 10.0)}, "increase strictly"),
        ({}, {"tick_labels": ("500", "two hundred", "100")}, "not a number"),
        ({}, {"transform": {"kind": "affine", "scale": 0.0}}, "not zero"),
        ({}, {"transform": {"kind": "reciprocal", "scale": 0.0}}, "not zero"),
        ({}, {"transform": {"kind": "log", "scale": 1.0}}, "kind"),
        ({}, {"ticks": ()}, "at least 1"),
    ],
)
def test_a_secondary_axis_that_is_inconsistent_is_refused(
    axis: dict[str, object], second: dict[str, object], fragment: str
) -> None:
    with pytest.raises(ValidationError, match=fragment):
        _top_axis(**axis, secondary=_secondary(**second))


def _labelled(offset: float, label: str) -> AxisSpec:
    """Give an axis with one secondary tick at 0 whose transform puts it at ``offset``.

    Returns:
        AxisSpec: The axis.
    """
    second = _secondary(
        transform={"kind": "affine", "scale": 1.0, "offset": offset},
        ticks=(0.0,),
        tick_labels=(label,),
    )
    return _top_axis(lo=0.0, ticks=(0.0, 10.0), secondary=second)


def _at_the_allowance() -> tuple[float, float]:
    """Find a large value whose relative allowance of 1e-12 is an exact step of doubles.

    Returns:
        tuple[float, float]: The value and the value plus its allowance.
    """
    value = 2.0e9
    while (value + SECONDARY_ROUNDING * value) - value != SECONDARY_ROUNDING * value:
        value += 1.0
    return value, value + SECONDARY_ROUNDING * value


@pytest.mark.parametrize(
    ("offset", "label"),
    [
        pytest.param(0.0, "1e-9", id="exactly the absolute tolerance"),
        pytest.param(4.0e9, "4000000000.001", id="large, within the relative allowance"),
        pytest.param(
            _at_the_allowance()[0], repr(_at_the_allowance()[1]), id="large, at the allowance"
        ),
    ],
)
def test_a_secondary_label_at_the_limit_of_its_tolerance_is_taken(
    offset: float, label: str
) -> None:
    assert _labelled(offset, label).secondary is not None


@pytest.mark.parametrize(
    ("offset", "label"),
    [
        pytest.param(0.0, "1.1e-9", id="above the absolute tolerance"),
        pytest.param(4.0e9, "4000000001", id="large and wrong"),
        pytest.param(1.0e6, "1000000.0000005", id="no relative allowance at 1e6"),
    ],
)
def test_a_secondary_label_past_its_tolerance_is_refused(offset: float, label: str) -> None:
    with pytest.raises(ValidationError, match="differs from"):
        _labelled(offset, label)


@pytest.mark.parametrize(
    ("axis", "second", "message"),
    [
        ({"scale": "log"}, {}, "a secondary axis on a log axis is not supported"),
        (
            {"lo": 0.0, "ticks": (0.0, 10.0)},
            {"ticks": (1.0,), "tick_labels": ("1",)},
            "a reciprocal secondary axis needs limits above zero",
        ),
        (
            {},
            {"ticks": (2.0, 2.0, 10.0), "tick_labels": ("500", "500", "100")},
            "secondary ticks must increase strictly and lie inside the limits",
        ),
    ],
)
def test_the_refusal_of_a_secondary_axis_names_the_rule(
    axis: dict[str, object], second: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError) as raised:
        _top_axis(**axis, secondary=_secondary(**second))
    assert [error["msg"] for error in raised.value.errors()] == [f"Value error, {message}"]
