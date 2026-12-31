"""Spin-orbit doublet and multiplet templates, lowered to plain peaks and ties.

A multiplet is a main line and further lines at fixed offsets and fixed area ratios to it, all
of one line shape and one width. It lowers to one peak component per line and three ties per
further line: centre offset, equal width, area ratio. The engine sees the peaks it already
knows and core expressions, no new primitive. A spin-orbit doublet is the
multiplet of two lines whose area ratio is the ratio of the degeneracies ``2j + 1`` of the two
levels: 1:2 for p, 2:3 for d, 3:4 for f.

The offset sign follows the axis: the minor line ``j = l - 1/2`` lies at higher binding energy,
so its offset is positive on a binding-energy axis and negative on a kinetic-energy axis.
One width for all lines is the default; a minor line broadened by Coster-Kronig decay needs its own
width, which the area tie cannot take while the width is free (see `AreaRatioTie`).
"""

from collections.abc import Mapping
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from spectrafit.model.components import (
    AreaRatioTie,
    FitModel,
    GaussianPeak,
    LorentzianPeak,
    OffsetTie,
    ParameterSpec,
    RatioTie,
)
from spectrafit.model.templates.library import (
    ComponentOrigin,
    Origin,
    ParameterSource,
    Template,
    ValueSource,
)

type Orbital = Literal["p", "d", "f"]
"""The orbital of a spin-orbit doublet."""

type Kernel = Literal["gaussian", "lorentzian"]
"""The line shapes a multiplet can use: the kinds an area tie accepts."""

SPIN_ORBIT_DEGENERACY: Final[Mapping[Orbital, tuple[int, int]]] = {
    "p": (2, 4),
    "d": (4, 6),
    "f": (6, 8),
}
"""Degeneracy ``2j + 1`` of the minor level ``j = l - 1/2`` and the major level ``j = l + 1/2``."""

DEGENERACY_SOURCE: Final = ValueSource(
    citation=(
        "spin-orbit degeneracy 2j+1 of the levels j = l - 1/2 and j = l + 1/2: "
        "S. Huefner, Photoelectron Spectroscopy, 3rd ed., Springer, Berlin, 2003"
    ),
    locator="the rule itself: (2j+1) degeneracy of j = l - 1/2 and j = l + 1/2",
)
"""The source of the doublet area ratio ``(2j + 1)`` minor over major."""

_ID_PART: Final = r"^[A-Za-z_][A-Za-z0-9_]*$"


class SourcedSpec(BaseModel):
    """A parameter spec with the source of its values.

    Attributes:
        spec (ParameterSpec): Start value, bounds and vary flag.
        source (ValueSource): Where they come from.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    spec: ParameterSpec
    source: ValueSource


class SourcedValue(BaseModel):
    """A fixed number with its source.

    Attributes:
        value (float): The number; finite.
        source (ValueSource): Where it comes from.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: float = Field(allow_inf_nan=False)
    source: ValueSource


class MultipletLine(BaseModel):
    """One further line of a multiplet, relative to the main line.

    Attributes:
        suffix (str): Appended to the multiplet id with ``_`` to form the component id.
        offset (SourcedValue): Centre of this line minus centre of the main line.
        area_ratio (SourcedValue): Area of this line over the area of the main line; positive.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    suffix: str = Field(pattern=r"^[A-Za-z0-9_]+$")
    offset: SourcedValue
    area_ratio: SourcedValue


class Multiplet(BaseModel):
    """A main line and further lines at fixed offsets and area ratios.

    Attributes:
        name (str): Template name.
        description (str): One sentence for a listing.
        id (str): Multiplet id; the component ids are ``<id>_<suffix>``.
        kernel (Kernel): Line shape of every line.
        main_suffix (str): Suffix of the main line.
        center (SourcedSpec): Centre of the main line.
        amplitude (SourcedSpec): Amplitude (height) of the main line.
        sigma (SourcedSpec): Width of every line.
        lines (tuple[MultipletLine, ...]): The further lines; at least one.
        origin (Origin): Whether the lines are taken from the literature or from this data.
        origin_source (ValueSource | None): The publication of a literature multiplet.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    id: str = Field(pattern=_ID_PART)
    kernel: Kernel
    main_suffix: str = Field(default="main", pattern=r"^[A-Za-z0-9_]+$")
    center: SourcedSpec
    amplitude: SourcedSpec
    sigma: SourcedSpec
    lines: tuple[MultipletLine, ...] = Field(min_length=1)
    origin: Origin = "literature"
    origin_source: ValueSource | None = None


def _peak(
    kernel: Kernel,
    component_id: str,
    amplitude: ParameterSpec,
    center: ParameterSpec,
    sigma: ParameterSpec,
) -> GaussianPeak | LorentzianPeak:
    """Build one peak of a kernel.

    Args:
        kernel (Kernel): The line shape.
        component_id (str): The id.
        amplitude (ParameterSpec): Its amplitude.
        center (ParameterSpec): Its centre.
        sigma (ParameterSpec): Its width.

    Returns:
        GaussianPeak | LorentzianPeak: The peak.
    """
    if kernel == "gaussian":
        return GaussianPeak(id=component_id, amplitude=amplitude, center=center, sigma=sigma)
    return LorentzianPeak(id=component_id, amplitude=amplitude, center=center, sigma=sigma)


def _tied(value: float) -> ParameterSpec:
    """Give the spec of a tied parameter: its start value, no bounds, not varied.

    Args:
        value (float): The value the tie gives at the start values.

    Returns:
        ParameterSpec: ``vary=False``; the engine sets the value from the tie.
    """
    return ParameterSpec(value=value, vary=False)


def multiplet_template(multiplet: Multiplet) -> Template:
    """Lower a multiplet to a template of plain peaks and ties.

    Each further line gets three ties to the main line, in this order: centre offset
    (`OffsetTie`), equal width (`RatioTie` with factor 1), area ratio (`AreaRatioTie`).

    Args:
        multiplet (Multiplet): The multiplet.

    Returns:
        Template: The main peak first, then one peak per line; every value with its source.
    """
    main = _peak(
        multiplet.kernel,
        f"{multiplet.id}_{multiplet.main_suffix}",
        multiplet.amplitude.spec,
        multiplet.center.spec,
        multiplet.sigma.spec,
    )
    peaks: list[GaussianPeak | LorentzianPeak] = [main]
    ties: list[OffsetTie | RatioTie | AreaRatioTie] = []
    tie_sources: list[ValueSource] = []
    same_width = ValueSource(citation="one width for all lines of a multiplet (template rule)")
    for line in multiplet.lines:
        peak = _peak(
            multiplet.kernel,
            f"{multiplet.id}_{line.suffix}",
            _tied(line.area_ratio.value * main.amplitude.value),
            _tied(main.center.value + line.offset.value),
            _tied(main.sigma.value),
        )
        peaks.append(peak)
        ties += [
            OffsetTie(target=peak.ref.center, source=main.ref.center, delta=line.offset.value),
            RatioTie(target=peak.ref.sigma, source=main.ref.sigma, factor=1.0),
            AreaRatioTie(
                target_component=peak.id, source_component=main.id, factor=line.area_ratio.value
            ),
        ]
        tie_sources += [line.offset.source, same_width, line.area_ratio.source]
    return Template(
        name=multiplet.name,
        description=multiplet.description,
        model=FitModel(components=tuple(peaks), ties=tuple(ties)),
        parameter_sources=(
            ParameterSource(parameter=main.ref.amplitude, source=multiplet.amplitude.source),
            ParameterSource(parameter=main.ref.center, source=multiplet.center.source),
            ParameterSource(parameter=main.ref.sigma, source=multiplet.sigma.source),
        ),
        tie_sources=tuple(tie_sources),
        origins=tuple(
            ComponentOrigin(
                component=peak.id, origin=multiplet.origin, source=multiplet.origin_source
            )
            for peak in peaks
        ),
    )


def spin_orbit_doublet(  # noqa: PLR0913  # one keyword per physical input
    *,
    name: str,
    description: str,
    id: str,  # noqa: A002  # the component id, named like the component field
    kernel: Kernel,
    orbital: Orbital,
    center: SourcedSpec,
    amplitude: SourcedSpec,
    sigma: SourcedSpec,
    splitting: SourcedValue,
    origin_source: ValueSource | None,
) -> Template:
    """Build a spin-orbit doublet template: major line ``<id>_major``, minor ``<id>_minor``.

    The area ratio minor over major is the degeneracy ratio of the orbital, fixed, with
    `DEGENERACY_SOURCE` as its source.

    Args:
        name (str): Template name.
        description (str): One sentence for a listing.
        id (str): Doublet id.
        kernel (Kernel): Line shape of both lines.
        orbital (Orbital): ``"p"``, ``"d"`` or ``"f"``.
        center (SourcedSpec): Centre of the major line ``j = l + 1/2``.
        amplitude (SourcedSpec): Amplitude of the major line.
        sigma (SourcedSpec): Width of both lines.
        splitting (SourcedValue): Centre of the minor line minus centre of the major line.
        origin_source (ValueSource | None): The publication of the line positions; None marks
            the doublet as found in this data.

    Returns:
        Template: The lowered doublet.
    """
    minor, major = SPIN_ORBIT_DEGENERACY[orbital]
    return multiplet_template(
        Multiplet(
            name=name,
            description=description,
            id=id,
            kernel=kernel,
            main_suffix="major",
            center=center,
            amplitude=amplitude,
            sigma=sigma,
            lines=(
                MultipletLine(
                    suffix="minor",
                    offset=splitting,
                    area_ratio=SourcedValue(value=minor / major, source=DEGENERACY_SOURCE),
                ),
            ),
            origin="data" if origin_source is None else "literature",
            origin_source=origin_source,
        )
    )
