"""The figure rule validator: checkable rules block, style questions only warn.

`validate` reads a `FigureSpec` and returns every finding; `check` raises `FigureRuleError` if
any finding blocks, so a renderer calls it before it draws. The rules have descriptive ids:

| Rule | Severity | Meaning |
|---|---|---|
| ``colormap`` | block | A raster uses a rainbow or jet-type colour map. |
| ``scale-label`` | block | A trace is scaled or offset and has no ``transform_label``. |
| ``axis-unit`` | warn | An axis states no unit (an empty unit says dimensionless). |
| ``axis-break`` | block | An axis leaves out a range of values and carries no mark for it. |
| ``colour-alone`` | block | Two series of a panel differ in colour and in nothing else. |

A break is unmarked when its ``mark`` is None, which is also what a break gets that says nothing
about a mark. A renderer draws a marked break as a gap with two slashes on the axis line and
refuses an unmarked one. Only a declared break can be judged: a figure whose tick labels jump
without an `AxisBreak` is not found.

The series of a panel are its lines and points, and its bands, rectangles and paths that have a
legend label. The second cue of a series is its kind with its dash, its marker or the opacity of
its fill, or its name: a `Text` written at it, in its colour or with its legend text
(`spectrafit.show.cues.names_at`). ``colour-alone`` compares the series that share kind and dash,
marker or opacity: they pass only if each has a name of its own written at it. Two lines or two
point clouds of one colour count as two series when their legend labels differ; a layer without
a label goes on with the series of its colour. Reference lines (`Rule`) are not series: their
place on the axis tells them apart. Two series of one colour and without labels are not found.

`greyscale_clashes` is the check CI runs on the golden figures: series that share their kind and
dash, marker or opacity must differ by `MIN_GREY_DIFFERENCE` in relative luminance, also when
their names are written at them. With every palette colour at 3:1 or more against white, a
luminance is at most 0.30, so at most three series of one cue can pass.
"""

from collections import Counter
from itertools import combinations
from typing import Final, Literal, Self, override

from pydantic import BaseModel, ConfigDict

from spectrafit.errors import SpectraFitError
from spectrafit.show.cues import DASHES, MARKERS, Series, names_at
from spectrafit.show.palette import luminance
from spectrafit.show.spec import Band, FigureSpec, Line, Panel, Path, Points, Raster, Rect

type RuleId = Literal[
    "colormap", "scale-label", "axis-unit", "axis-break", "colour-alone", "greyscale"
]
"""Identifier of a rule."""

type Severity = Literal["block", "warn"]
"""A blocking finding stops a render; a warning does not."""

MIN_GREY_DIFFERENCE: Final = 0.15
"""Least difference in relative luminance of two series with one cue."""

_LISTED: Final = 8
"""Most series a message names; it counts the others."""

RAINBOW_COLORMAPS: Final = frozenset(
    {
        "jet",
        "rainbow",
        "hsv",
        "gist_rainbow",
        "nipy_spectral",
        "turbo",
        "gist_ncar",
        "brg",
        "gnuplot",
        "gnuplot2",
    }
)
"""Colour maps that are not perceptually ordered (lower case; a ``_r`` suffix is ignored)."""


class FigureFinding(BaseModel):
    """One thing the validator found.

    Attributes:
        rule (RuleId): The rule.
        severity (Severity): ``block`` or ``warn``.
        message (str): What is wrong and where, e.g. ``panel 0 layer 1: ...``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule: RuleId
    severity: Severity
    message: str


class FigureReport(BaseModel):
    """Everything the validator found in one figure.

    Attributes:
        findings (tuple[FigureFinding, ...]): Blocking findings and warnings, in figure order.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    findings: tuple[FigureFinding, ...] = ()

    @property
    def blocking(self) -> tuple[FigureFinding, ...]:
        """Give the findings that stop a render.

        Returns:
            tuple[FigureFinding, ...]: The ``block`` findings.
        """
        return tuple(f for f in self.findings if f.severity == "block")

    @property
    def ok(self) -> bool:
        """Say whether nothing blocks.

        Returns:
            bool: True if there is no blocking finding (warnings do not count).
        """
        return not self.blocking


class FigureRuleError(SpectraFitError, ValueError):
    """A figure breaks a blocking rule.

    Attributes:
        findings (tuple[FigureFinding, ...]): The blocking findings.
    """

    def __init__(self, findings: tuple[FigureFinding, ...]) -> None:
        """Name every broken rule with its place.

        Args:
            findings (tuple[FigureFinding, ...]): The blocking findings.
        """
        self.findings: tuple[FigureFinding, ...] = findings
        listed = "; ".join(f"{f.rule}: {f.message}" for f in findings)
        super().__init__(
            f"the figure breaks {len(findings)} rule(s): {listed}",
            "fix the figure as each finding says; a rule that blocks is never overridden",
        )

    @override
    def __reduce__(self) -> tuple[type[Self], tuple[tuple[FigureFinding, ...]]]:
        """Pickle by the findings.

        Returns:
            tuple[type[Self], tuple[tuple[FigureFinding, ...]]]: The class and its argument.
        """
        return type(self), (self.findings,)


def _panel_findings(number: int, panel: Panel) -> list[FigureFinding]:
    """Check one panel.

    Args:
        number (int): Its index, for the messages.
        panel (Panel): The panel.

    Returns:
        list[FigureFinding]: Axis findings first, then the layer findings in drawing order.
    """
    found = [
        FigureFinding(
            rule="axis-unit",
            severity="warn",
            message=f"panel {number}: the {name} axis {axis.label!r} states no unit",
        )
        for name, axis in (("x", panel.x), ("y", panel.y))
        if axis.unit is None
    ]
    found += [
        FigureFinding(
            rule="axis-break",
            severity="block",
            message=f"panel {number}: the {name} axis leaves out {cut.lo:g} to {cut.hi:g} and "
            "has no mark that says so; give the break mark='slashes'",
        )
        for name, axis in (("x", panel.x), ("y", panel.y))
        for cut in axis.breaks
        if cut.mark is None
    ]
    for index, layer in enumerate(panel.layers):
        where = f"panel {number} layer {index}"
        if isinstance(layer, Raster) and layer.cmap.lower().removesuffix("_r") in RAINBOW_COLORMAPS:
            found.append(
                FigureFinding(
                    rule="colormap",
                    severity="block",
                    message=f"{where}: the colour map {layer.cmap!r} is a rainbow map; "
                    "use a perceptually ordered one such as 'viridis'",
                )
            )
        if isinstance(layer, Line | Points) and (
            (layer.scale != 1.0 or layer.offset != 0.0) and layer.transform_label is None
        ):
            found.append(
                FigureFinding(
                    rule="scale-label",
                    severity="block",
                    message=f"{where}: the trace is drawn as {layer.scale:g} * y + "
                    f"{layer.offset:g} and has no transform_label that says so",
                )
            )
    return found


type Cue = tuple[str, str]
"""Kind of a layer, and its dash, marker or opacity."""


class _Drawn(BaseModel):
    """One series of a panel.

    Attributes:
        color (str): Its colour.
        label (str | None): Its legend label.
        layers (tuple[int, ...]): Index of each layer it is drawn with.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    color: str
    label: str | None
    layers: tuple[int, ...]

    @property
    def text(self) -> str:
        """Name the series for a message.

        Returns:
            str: Its legend label in quotes, or its colour if it has none.
        """
        return self.color if self.label is None else repr(self.label)


def _cue(layer: Series) -> Cue:
    """Give what tells a series apart besides its colour.

    Args:
        layer (Series): A layer of the series.

    Returns:
        Cue: Its kind and its dash, marker or opacity.
    """
    match layer:
        case Points():
            return layer.kind, f"marker {layer.marker!r}"
        case Band() | Rect():
            return layer.kind, f"opacity {layer.alpha:g}"
        case _:
            return layer.kind, f"dash {layer.dash!r}"


def _series(panel: Panel) -> dict[Cue, list[_Drawn]]:
    """Group the layers of a panel into series, and the series by their cue.

    Args:
        panel (Panel): The panel.

    Returns:
        dict[Cue, list[_Drawn]]: The series of each cue in drawing order.
    """
    found: dict[Cue, list[_Drawn]] = {}
    for index, layer in enumerate(panel.layers):
        trace = isinstance(layer, Line | Points)
        if not (trace or (isinstance(layer, Band | Rect | Path) and layer.label is not None)):
            continue
        group = found.setdefault(_cue(layer), [])
        place = next(
            (
                k
                for k, known in enumerate(group)
                if known.color == layer.color
                and (not trace or None in {known.label, layer.label} or known.label == layer.label)
            ),
            None,
        )
        if place is None:
            group.append(_Drawn(color=layer.color, label=layer.label, layers=(index,)))
        else:
            known = group[place]
            group[place] = _Drawn(
                color=known.color,
                label=known.label if known.label is not None else layer.label,
                layers=(*known.layers, index),
            )
    return found


def _own_names(spec: FigureSpec, panel: Panel, group: list[_Drawn]) -> bool:
    """Say whether each of several series has a name of its own written at it.

    Args:
        spec (FigureSpec): The figure.
        panel (Panel): The panel.
        group (list[_Drawn]): The series.

    Returns:
        bool: True if every series has a text at it that no other series has at it.
    """
    names = [
        frozenset(
            name
            for index in one.layers
            if isinstance(layer := panel.layers[index], Line | Points | Band | Rect | Path)
            for name in names_at(spec, panel, layer)
        )
        for one in group
    ]
    seen = Counter(name for own in names for name in own)
    return all(any(seen[name] == 1 for name in own) for own in names)


def _remedy(cue: Cue) -> str:
    """Say how to tell series of one kind apart.

    Args:
        cue (Cue): What they share.

    Returns:
        str: The shapes there are, and the name at the series if they are too few.
    """
    match cue[0]:
        case "points":
            shape = f"its own marker ({', '.join(MARKERS)})"
        case "band" | "rect":
            shape = "its own opacity"
        case _:
            shape = f"its own dash ({', '.join(DASHES)})"
    return f"give each {shape}, or write the name of each at it as a Text layer in its colour"


def _colour_findings(number: int, spec: FigureSpec) -> list[FigureFinding]:
    """Find the series of a panel that only their colour tells apart, one finding per cue.

    Args:
        number (int): The panel's index.
        spec (FigureSpec): The figure.

    Returns:
        list[FigureFinding]: A blocking finding for each cue that several series share without a
            name of their own at each.
    """
    panel = spec.panels[number]
    found: list[FigureFinding] = []
    for cue, group in _series(panel).items():
        if len(group) == 1 or _own_names(spec, panel, group):
            continue
        more = f" and {len(group) - _LISTED} more" if len(group) > _LISTED else ""
        places = ", ".join(str(one.layers[0]) for one in group[:_LISTED])
        texts = ", ".join(one.text for one in group[:_LISTED])
        found.append(
            FigureFinding(
                rule="colour-alone",
                severity="block",
                message=f"panel {number} layers {places}{more}: the {cue[0]} series {texts}{more} "
                f"share the {cue[1]}, so nothing but colour tells them apart; {_remedy(cue)}",
            )
        )
    return found


def greyscale_clashes(spec: FigureSpec) -> tuple[FigureFinding, ...]:
    """Find the series that look alike once a figure is printed in grey.

    Two series of a panel clash when they share their cue (kind and dash, marker or opacity) and
    their relative luminances differ by less than `MIN_GREY_DIFFERENCE`.

    Args:
        spec (FigureSpec): The resolved figure.

    Returns:
        tuple[FigureFinding, ...]: One blocking finding per clashing pair, in figure order.
    """
    return tuple(
        FigureFinding(
            rule="greyscale",
            severity="block",
            message=f"panel {number} layers {one.layers[0]} and {other.layers[0]}: {one.text} and "
            f"{other.text} differ by less than {MIN_GREY_DIFFERENCE:g} in grey",
        )
        for number, panel in enumerate(spec.panels)
        for group in _series(panel).values()
        for one, other in combinations(group, 2)
        if abs(luminance(one.color) - luminance(other.color)) < MIN_GREY_DIFFERENCE
    )


def validate(spec: FigureSpec) -> FigureReport:
    """Run the rules on a figure.

    Args:
        spec (FigureSpec): The resolved figure.

    Returns:
        FigureReport: All findings, blocking and warnings.
    """
    return FigureReport(
        findings=tuple(
            finding
            for number, panel in enumerate(spec.panels)
            for finding in (
                *_panel_findings(number, panel),
                *_colour_findings(number, spec),
            )
        )
    )


def check(spec: FigureSpec) -> FigureReport:
    """Run every rule and refuse a figure that breaks a blocking one.

    Args:
        spec (FigureSpec): The resolved figure.

    Returns:
        FigureReport: The report, which holds warnings only.

    Raises:
        FigureRuleError: If any finding blocks; it carries those findings.
    """
    report = validate(spec)
    if report.blocking:
        raise FigureRuleError(report.blocking)
    return report
