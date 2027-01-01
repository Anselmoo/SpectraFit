"""The report's plot palette checked on light and dark cards and for colour vision deficiency.

The palette values are the ones pinned here. The check is the same measure and the same thresholds
as the default palette of ``palette.py``: WCAG 2.x contrast of at least 3:1 against the plot
background (``surface-card``) and pairwise CIE76 distance of at least 15 under simulated
deuteranopia, protanopia and tritanopia (Machado et al. 2009, severity 1.0).

The tests pin the design tokens, and check both constraints for both themes
against the pinned values, so a token that drifts fails here.
"""

import itertools
import math

import pytest

from spectrafit.show.palette import (
    CARD_DARK,
    CARD_LIGHT,
    DESIGN_SYSTEM_PLOT,
    MIN_CONTRAST,
    MIN_CVD_DELTA_E,
    Deficiency,
    DesignToken,
    PaletteCheck,
    Theme,
    Vision,
    check_design_palette,
    cie_lab,
    contrast_ratio,
    delta_e76,
)
from spectrafit.show.spec import FigureError

LIGHT = ("#007aff", "#ae5fd4", "#04769b", "#ff2d55", "#59a362", "#b38f0a", "#4c4dcc", "#8e8e93")
DARK = ("#0a84ff", "#9e3ed0", "#64d2ff", "#ff375f", "#49ef6c", "#ffd60a", "#4e57f8", "#8e8e93")
VISIONS: tuple[Vision, ...] = ("normal", "deuteranopia", "protanopia", "tritanopia")


def test_the_card_backgrounds_and_thresholds_are_the_declared_ones() -> None:
    assert CARD_LIGHT == "#ffffff"
    assert CARD_DARK == "#1c1c1e"
    assert MIN_CONTRAST == 3.0
    assert MIN_CVD_DELTA_E == 15.0


def test_the_design_system_tokens_are_the_pinned_ones() -> None:
    assert [token.name for token in DESIGN_SYSTEM_PLOT] == [f"plot-{n}" for n in range(1, 9)]
    assert tuple(token.light for token in DESIGN_SYSTEM_PLOT) == LIGHT
    assert tuple(token.dark for token in DESIGN_SYSTEM_PLOT) == DARK


def test_lab_of_the_grey_axis_endpoints_and_a_mid_grey() -> None:
    """Check white, black and #808080 against hand values.

    White and black give L* = 100 and 0 with no chroma (the rows of the XYZ matrix sum to the D65
    white); the 4-digit matrix leaves a residual of about 0.01 on white (row sums 0.9505, 1,
    1.0888). For #808080: v = 128/255 = 0.50196, linear = ((v + 0.055) / 1.055)^2.4 = 0.21586,
    L* = 116 * cbrt(0.21586) - 16 = 116 * 0.59999 - 16 = 53.585.
    """
    white = cie_lab("#ffffff")
    assert white[0] == pytest.approx(100.0, abs=2e-2)
    assert white[1] == pytest.approx(0.0, abs=2e-2)
    assert white[2] == pytest.approx(0.0, abs=2e-2)
    assert cie_lab("#000000") == pytest.approx((0.0, 0.0, 0.0), abs=1e-9)
    mid = cie_lab("#808080")
    assert mid[0] == pytest.approx(53.585, abs=0.01)
    assert mid[1] == pytest.approx(0.0, abs=0.01)
    assert mid[2] == pytest.approx(0.0, abs=0.01)


def test_delta_e_of_black_and_white_is_one_hundred_and_is_symmetric() -> None:
    assert delta_e76("#000000", "#ffffff") == pytest.approx(100.0, abs=1e-2)
    assert delta_e76("#ffffff", "#000000") == pytest.approx(100.0, abs=1e-2)
    assert delta_e76("#336699", "#336699") == 0.0


@pytest.mark.parametrize("vision", ["deuteranopia", "protanopia", "tritanopia"])
def test_the_cvd_simulation_keeps_greys_grey(vision: Deficiency) -> None:
    """Check that every row of a Machado matrix sums to 1, so greys stay grey.

    An achromatic colour is unchanged: white stays white and #808080 keeps its lightness with no
    chroma.
    """
    assert cie_lab("#ffffff", vision) == pytest.approx(cie_lab("#ffffff"), abs=0.05)
    seen = cie_lab("#808080", vision)
    assert seen[0] == pytest.approx(53.585, abs=0.05)
    assert math.hypot(seen[1], seen[2]) < 0.1


def test_deuteranopia_hand_computed_for_pure_red() -> None:
    """Check pure red under deuteranopia against a hand computation.

    Linear (1, 0, 0) through the deuteranopia matrix is the first column, (0.367322, 0.280085,
    -0.011820), clipped to (0.367322, 0.280085, 0). Then X = 0.4124*0.367322 + 0.3576*0.280085
    = 0.251648, Y = 0.2126*0.367322 + 0.7152*0.280085 = 0.278385, Z = 0.0193*0.367322 +
    0.1192*0.280085 = 0.040480; Xn = 0.251648 / 0.95047 = 0.264765, Zn = 0.040480 / 1.08883 =
    0.037177; f = cbrt gives 0.641995, 0.652718 (Y) and 0.333838 (Z, above 0.008856). So
    L* = 116 * 0.652718 - 16 = 59.715, a* = 500 * (0.641995 - 0.652718) = -5.36 and
    b* = 200 * (0.652718 - 0.333838) = 63.78.
    """
    lab = cie_lab("#ff0000", "deuteranopia")
    assert lab[0] == pytest.approx(59.7, abs=0.2)
    assert lab[1] == pytest.approx(-5.4, abs=0.3)
    assert lab[2] == pytest.approx(63.8, abs=0.3)


def test_a_malformed_colour_is_refused_with_the_fix() -> None:
    with pytest.raises(FigureError, match="#rrggbb"):
        cie_lab("blue")


def test_the_check_reports_contrast_against_the_card_of_each_theme() -> None:
    check = check_design_palette()
    by_key = {(row.theme, row.token): row for row in check.contrast}
    assert len(check.contrast) == 16
    assert by_key[("light", "plot-1")].background == CARD_LIGHT
    assert by_key[("dark", "plot-1")].background == CARD_DARK
    assert by_key[("light", "plot-1")].colour == "#007aff"
    assert by_key[("dark", "plot-1")].colour == "#0a84ff"
    assert by_key[("light", "plot-6")].ratio == pytest.approx(3.07, abs=0.01)
    assert by_key[("dark", "plot-6")].ratio == pytest.approx(12.052, abs=0.002)


def test_the_design_system_palette_is_checked_on_light_and_dark_with_cvd_separation() -> None:
    """Check both constraints, both themes, against the values pinned in this file.

    The module's own tokens are not the reference; the check must also agree and report every row.
    """
    check = check_design_palette()
    assert isinstance(check, PaletteCheck)
    for theme, colours, card in (("light", LIGHT, "#ffffff"), ("dark", DARK, "#1c1c1e")):
        for token, colour in enumerate(colours, start=1):
            assert contrast_ratio(colour, card) >= 3.0, (theme, token)
        for vision in VISIONS:
            for (i, first), (j, second) in itertools.combinations(enumerate(colours, 1), 2):
                assert delta_e76(first, second, vision) >= 15.0, (theme, vision, i, j)
    assert len(check.contrast) == 2 * 8
    assert len(check.separation) == 4 * 28 * 2
    assert check.failing_contrast == ()
    assert check.failing_separation == ()
    assert check.passed


def test_the_measured_minima_match_the_recorded_ones() -> None:
    """Check the contrast and separation minima that the check reports.

    Light plot-5 and plot-6 sit at 3.07:1; the pair that sets each separation minimum is the
    measured one.
    """
    check = check_design_palette()
    light = {row.token: row.ratio for row in check.contrast if row.theme == "light"}
    dark = {row.token: row.ratio for row in check.contrast if row.theme == "dark"}
    assert min(light.values()) == pytest.approx(3.07, abs=0.01)
    assert min(dark.values()) == pytest.approx(3.28, abs=0.01)
    expected: dict[tuple[Theme, Vision], tuple[str, str, float]] = {
        ("light", "normal"): ("plot-1", "plot-7", 21.68),
        ("light", "deuteranopia"): ("plot-4", "plot-5", 15.27),
        ("light", "protanopia"): ("plot-1", "plot-2", 15.12),
        ("light", "tritanopia"): ("plot-3", "plot-5", 15.05),
        ("dark", "normal"): ("plot-2", "plot-7", 27.80),
        ("dark", "deuteranopia"): ("plot-1", "plot-7", 15.41),
        ("dark", "protanopia"): ("plot-1", "plot-2", 15.68),
        ("dark", "tritanopia"): ("plot-3", "plot-5", 15.14),
    }
    for (theme, vision), (first, second, delta) in expected.items():
        rows = [r for r in check.separation if r.theme == theme and r.vision == vision]
        worst = min(rows, key=lambda row: row.delta)
        assert (worst.first, worst.second) == (first, second), (theme, vision)
        assert worst.delta == pytest.approx(delta, abs=0.01), (theme, vision)


def test_a_drifted_token_fails_the_check() -> None:
    """Check that a drifted token fails contrast or separation in the check.

    A yellow plot-6 on the white card fails contrast in the light theme only; a plot-2 equal to
    plot-7 in the dark theme fails separation under every vision.
    """
    tokens = list(DESIGN_SYSTEM_PLOT)
    tokens[5] = DesignToken(name="plot-6", light="#ffff00", dark=tokens[5].dark)
    contrast = check_design_palette(tuple(tokens))
    assert [(row.theme, row.token) for row in contrast.failing_contrast] == [("light", "plot-6")]
    assert not contrast.passed
    tokens = list(DESIGN_SYSTEM_PLOT)
    tokens[1] = DesignToken(name="plot-2", light=tokens[1].light, dark=tokens[6].dark)
    separation = check_design_palette(tuple(tokens))
    failing = separation.failing_separation
    assert {(row.theme, row.vision) for row in failing} == {("dark", v) for v in VISIONS}
    assert all((row.first, row.second) == ("plot-2", "plot-7") for row in failing)
    assert not separation.passed


def test_the_check_does_not_pass_a_colour_by_loosening_the_threshold() -> None:
    """Check each verdict is exactly the module threshold applied to its number.

    The check takes no argument that relaxes a threshold.
    """
    check = check_design_palette()
    assert all(row.passed == (row.ratio >= MIN_CONTRAST) for row in check.contrast)
    assert all(row.passed == (row.delta >= MIN_CVD_DELTA_E) for row in check.separation)
