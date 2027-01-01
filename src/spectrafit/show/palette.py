"""The default palette and the WCAG contrast ratio that checks it.

Okabe and Ito's orange, sky blue and yellow have less than 3:1 contrast against white, the
non-text contrast the ACS asks for. The default variant keeps the three that pass (blue,
vermillion, bluish green) and the reddish purple, drops the yellow and sky blue, and replaces
the orange by a darker sienna. Black closes the row. Under simulated deuteranopia, protanopia
and tritanopia every pair stays at least 15 CIE76 units apart (checked by the tests).

The plot palette of the SpectraFit style (``plot-1`` to ``plot-8``, light and dark theme) is
checked the same way by :func:`check_design_palette`: contrast against the plot background, which
is the token ``surface-card`` (``#ffffff`` light, ``#1c1c1e`` dark), and pairwise
CIE76 distance under normal vision and simulated colour-vision deficiency. The thresholds are the
constants ``MIN_CONTRAST`` and ``MIN_CVD_DELTA_E``; the check has no argument that relaxes them and
reports every colour and pair that misses, it does not repair the palette.

Methods and sources:

- Palette of Okabe and Ito: Masataka Okabe and Kei Ito, "Color Universal Design (CUD): How to make
  figures and presentations that are friendly to Colorblind people", 2002, modified 2008,
  https://jfly.uni-koeln.de/color/
- Contrast: WCAG 2.x relative luminance and contrast ratio (W3C, "Web Content Accessibility
  Guidelines 2.2", success criterion 1.4.11 for the 3:1 non-text rule).
- Colour-vision deficiency: the linear-RGB matrices of Machado, Oliveira and Fernandes, "A
  Physiologically-based Model for Simulation of Color Vision Deficiency", IEEE Trans. Visualization
  and Computer Graphics 15(6), 1291-1298 (2009), severity 1.0 (complete dichromacy), applied to
  linear sRGB and clipped to [0, 1].
- Distance: CIE76 Delta E*ab, the Euclidean distance in CIE L*a*b* (D65 white), after the sRGB
  to XYZ matrix of IEC 61966-2-1.
"""

import itertools
import math
import re
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict

from spectrafit.show.spec import FigureError

PALETTE: Final[tuple[str, ...]] = (
    "#0072b2",
    "#d55e00",
    "#009e73",
    "#cc79a7",
    "#a0522d",
    "#000000",
)
"""Default colours in drawing order; each has at least 3:1 contrast against white.

Blue ``#0072b2``, vermillion ``#d55e00``, bluish green ``#009e73``, reddish purple ``#cc79a7`` and
black ``#000000`` are values of Okabe and Ito (source in the module docstring); the sienna
``#a0522d`` is not."""

SCIENTIFIC_INK: Final = "#111111"
"""Text, axes and measured data of the scientific style."""

SCIENTIFIC_SERIES: Final[tuple[str, ...]] = (
    "#0072b2",
    "#d55e00",
    "#008060",
    "#a8558a",
    "#b07800",
    "#2f8ac4",
)
"""``series-1`` to ``series-6`` of the scientific style, each at 3:1 or more against white.

The first two, ``#0072b2`` and ``#d55e00``, are values of Okabe and Ito (source in the module
docstring); the other four are not.

They are kept as they are: some pairs are closer than `MIN_CVD_DELTA_E`, vermilion and sand for
a red- or green-blind reader and the two blues for everyone, so a second cue has to carry them."""

REFERENCE: Final = "#595959"
"""Grey of reference lines (a zero line, a diagonal); 7:1 against white."""

WHITE: Final = "#ffffff"
"""The background the 3:1 rule is checked against."""

_HEX = re.compile(r"^#([0-9a-fA-F]{2})([0-9a-fA-F]{2})([0-9a-fA-F]{2})$")
_SRGB_KNEE = 0.04045


def _linear(channel: int) -> float:
    """Undo the sRGB transfer curve of one 8-bit channel.

    Args:
        channel (int): The channel, 0 to 255.

    Returns:
        float: The linear intensity, 0 to 1.
    """
    value = channel / 255.0
    if value <= _SRGB_KNEE:
        return value / 12.92
    return float(((value + 0.055) / 1.055) ** 2.4)


def luminance(colour: str) -> float:
    """Give the WCAG relative luminance of a colour.

    Args:
        colour (str): ``#rrggbb``, either case.

    Returns:
        float: 0 for black, 1 for white.

    Raises:
        FigureError: If ``colour`` is not ``#rrggbb``.

    Examples:
        >>> luminance("#ffffff")
        1.0
    """
    match = _HEX.fullmatch(colour)
    if match is None:
        problem = f"{colour!r} is not a colour of the form #rrggbb"
        raise FigureError(problem, "write the colour as six hex digits after a #")
    red, green, blue = (_linear(int(part, 16)) for part in match.groups())
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def contrast_ratio(first: str, second: str) -> float:
    """Give the WCAG contrast ratio of two colours.

    Args:
        first (str): ``#rrggbb``.
        second (str): ``#rrggbb``.

    Returns:
        float: ``(L1 + 0.05) / (L2 + 0.05)`` with the lighter colour as ``L1``; 1 to 21, and
            symmetric in its arguments.

    Examples:
        >>> contrast_ratio("#000000", "#ffffff")
        21.0
    """
    lighter, darker = sorted((luminance(first), luminance(second)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


CARD_LIGHT: Final = "#ffffff"
"""The token ``surface-card`` in the light theme: the background a plot sits on."""

CARD_DARK: Final = "#1c1c1e"
"""The token ``surface-card`` in the dark theme."""

MIN_CONTRAST: Final = 3.0
"""Smallest contrast ratio of a plot colour against its background (WCAG 1.4.11, ACS)."""

MIN_CVD_DELTA_E: Final = 15.0
"""Smallest CIE76 distance between two plot colours under a simulated deficiency."""

type Theme = Literal["light", "dark"]
type Vision = Literal["normal", "deuteranopia", "protanopia", "tritanopia"]
type Deficiency = Literal["deuteranopia", "protanopia", "tritanopia"]

_FROZEN = ConfigDict(frozen=True, extra="forbid")

type _Matrix = tuple[
    tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]
]

_MACHADO: Final[dict[Deficiency, _Matrix]] = {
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
_VISIONS: Final[tuple[Vision, ...]] = ("normal", "deuteranopia", "protanopia", "tritanopia")
_THEMES: Final[tuple[Theme, ...]] = ("light", "dark")
_XYZ: Final[_Matrix] = (
    (0.4124, 0.3576, 0.1805),
    (0.2126, 0.7152, 0.0722),
    (0.0193, 0.1192, 0.9505),
)
_WHITE_XYZ: Final = (0.95047, 1.0, 1.08883)
_LAB_KNEE: Final = 0.008856


class DesignToken(BaseModel):
    """One plot colour of the SpectraFit style, in both themes.

    Attributes:
        name (str): The token name, ``plot-1`` to ``plot-8``.
        light (str): ``#rrggbb`` in the light theme.
        dark (str): ``#rrggbb`` in the dark theme.
    """

    model_config = _FROZEN

    name: str
    light: str
    dark: str


DESIGN_SYSTEM_PLOT: Final[tuple[DesignToken, ...]] = (
    DesignToken(name="plot-1", light="#007aff", dark="#0a84ff"),
    DesignToken(name="plot-2", light="#ae5fd4", dark="#9e3ed0"),
    DesignToken(name="plot-3", light="#04769b", dark="#64d2ff"),
    DesignToken(name="plot-4", light="#ff2d55", dark="#ff375f"),
    DesignToken(name="plot-5", light="#59a362", dark="#49ef6c"),
    DesignToken(name="plot-6", light="#b38f0a", dark="#ffd60a"),
    DesignToken(name="plot-7", light="#4c4dcc", dark="#4e57f8"),
    DesignToken(name="plot-8", light="#8e8e93", dark="#8e8e93"),
)
"""The plot palette of the SpectraFit style. Grid, axis and residual tokens are not line colours
and are not checked here."""


class ContrastVerdict(BaseModel):
    """The contrast of one plot colour against the card of its theme.

    Attributes:
        theme (Theme): ``light`` or ``dark``.
        token (str): The token name.
        colour (str): The plot colour.
        background (str): The ``surface-card`` colour of the theme.
        ratio (float): The WCAG contrast ratio, 1 to 21.
        passed (bool): Whether ``ratio >= MIN_CONTRAST``.
    """

    model_config = _FROZEN

    theme: Theme
    token: str
    colour: str
    background: str
    ratio: float
    passed: bool


class SeparationVerdict(BaseModel):
    """The distance of two plot colours of one theme under one vision.

    Attributes:
        theme (Theme): ``light`` or ``dark``.
        vision (Vision): ``normal`` or the simulated deficiency.
        first (str): Token name of the first colour.
        second (str): Token name of the second colour.
        delta (float): The CIE76 distance of the two simulated colours.
        passed (bool): Whether ``delta >= MIN_CVD_DELTA_E``.
    """

    model_config = _FROZEN

    theme: Theme
    vision: Vision
    first: str
    second: str
    delta: float
    passed: bool


class PaletteCheck(BaseModel):
    """The verdicts of :func:`check_design_palette`, every row kept.

    Attributes:
        contrast (tuple[ContrastVerdict, ...]): One row per theme and colour.
        separation (tuple[SeparationVerdict, ...]): One row per theme, deficiency and pair.
    """

    model_config = _FROZEN

    contrast: tuple[ContrastVerdict, ...]
    separation: tuple[SeparationVerdict, ...]

    @property
    def failing_contrast(self) -> tuple[ContrastVerdict, ...]:
        """Give the colours under the contrast threshold.

        Returns:
            tuple[ContrastVerdict, ...]: The rows with ``passed`` false, in check order.
        """
        return tuple(row for row in self.contrast if not row.passed)

    @property
    def failing_separation(self) -> tuple[SeparationVerdict, ...]:
        """Give the pairs under the separation threshold.

        Returns:
            tuple[SeparationVerdict, ...]: The rows with ``passed`` false, in check order.
        """
        return tuple(row for row in self.separation if not row.passed)

    @property
    def passed(self) -> bool:
        """Tell whether every colour and every pair meets its threshold.

        Returns:
            bool: True when nothing fails.
        """
        return not self.failing_contrast and not self.failing_separation


def _rgb(colour: str) -> tuple[float, float, float]:
    """Give the linear-light channels of a colour.

    Args:
        colour (str): ``#rrggbb``, either case.

    Returns:
        tuple[float, float, float]: Linear red, green and blue, 0 to 1.

    Raises:
        FigureError: If ``colour`` is not ``#rrggbb``.
    """
    match = _HEX.fullmatch(colour)
    if match is None:
        problem = f"{colour!r} is not a colour of the form #rrggbb"
        raise FigureError(problem, "write the colour as six hex digits after a #")
    red, green, blue = (_linear(int(part, 16)) for part in match.groups())
    return red, green, blue


def _apply(matrix: _Matrix, vector: tuple[float, float, float]) -> tuple[float, float, float]:
    """Multiply a 3x3 matrix with a 3-vector.

    Args:
        matrix (_Matrix): Three rows of three.
        vector (tuple[float, float, float]): The column vector.

    Returns:
        tuple[float, float, float]: ``matrix @ vector``.
    """
    first, second, third = (
        sum(weight * value for weight, value in zip(row, vector, strict=True)) for row in matrix
    )
    return first, second, third


def _clip(value: float) -> float:
    """Clip a linear channel to the gamut.

    Args:
        value (float): The channel.

    Returns:
        float: ``value`` limited to 0 to 1.
    """
    return min(1.0, max(0.0, value))


def cie_lab(colour: str, vision: Vision = "normal") -> tuple[float, float, float]:
    """Give the CIE L*a*b* coordinates of a colour, optionally as a dichromat sees it.

    Args:
        colour (str): ``#rrggbb``.
        vision (Vision): ``normal``, or a deficiency simulated with the Machado et al. (2009)
            matrix of severity 1.0 on linear sRGB, clipped to [0, 1].

    Returns:
        tuple[float, float, float]: ``(L*, a*, b*)`` against the D65 white. A colour that is not
            ``#rrggbb`` is refused with a ``FigureError``.

    Examples:
        >>> round(cie_lab("#000000")[0], 6)
        0.0
    """
    linear = _rgb(colour)
    if vision != "normal":
        red, green, blue = _apply(_MACHADO[vision], linear)
        linear = (_clip(red), _clip(green), _clip(blue))
    xyz = _apply(_XYZ, linear)
    x, y, z = (value / white for value, white in zip(xyz, _WHITE_XYZ, strict=True))
    fx, fy, fz = (
        math.cbrt(value) if value > _LAB_KNEE else 7.787 * value + 16.0 / 116.0
        for value in (x, y, z)
    )
    return 116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)


def delta_e76(first: str, second: str, vision: Vision = "normal") -> float:
    """Give the CIE76 colour distance of two colours.

    Args:
        first (str): ``#rrggbb``.
        second (str): ``#rrggbb``.
        vision (Vision): The vision both colours are seen with.

    Returns:
        float: The Euclidean distance in CIE L*a*b*; 0 for equal colours, about 100 between
            black and white, and symmetric in its arguments.

    Examples:
        >>> delta_e76("#336699", "#336699")
        0.0
    """
    return math.dist(cie_lab(first, vision), cie_lab(second, vision))


def check_design_palette(tokens: tuple[DesignToken, ...] = DESIGN_SYSTEM_PLOT) -> PaletteCheck:
    """Check the plot palette on both cards and under colour-vision deficiency.

    Every colour of a theme is checked against that theme's ``surface-card`` for contrast, and
    every pair of colours of a theme under normal vision, deuteranopia, protanopia and tritanopia
    for distance. Nothing is repaired or hidden: all rows are returned, passing and failing.

    Args:
        tokens (tuple[DesignToken, ...]): The palette to check; the palette of the SpectraFit style
            by default. The thresholds cannot be passed.

    Returns:
        PaletteCheck: One contrast row per theme and token, and one separation row per theme,
            vision and pair (16 and 224 rows for the eight tokens).
    """
    contrast: list[ContrastVerdict] = []
    separation: list[SeparationVerdict] = []
    for theme in _THEMES:
        card = CARD_LIGHT if theme == "light" else CARD_DARK
        colours = [
            (token.name, token.light if theme == "light" else token.dark) for token in tokens
        ]
        for name, colour in colours:
            ratio = contrast_ratio(colour, card)
            contrast.append(
                ContrastVerdict(
                    theme=theme,
                    token=name,
                    colour=colour,
                    background=card,
                    ratio=ratio,
                    passed=ratio >= MIN_CONTRAST,
                )
            )
        for vision in _VISIONS:
            for (first, first_colour), (second, second_colour) in itertools.combinations(
                colours, 2
            ):
                delta = delta_e76(first_colour, second_colour, vision)
                separation.append(
                    SeparationVerdict(
                        theme=theme,
                        vision=vision,
                        first=first,
                        second=second,
                        delta=delta,
                        passed=delta >= MIN_CVD_DELTA_E,
                    )
                )
    return PaletteCheck(contrast=tuple(contrast), separation=tuple(separation))
