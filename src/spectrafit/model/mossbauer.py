r"""Moessbauer sites of 57Fe at the simple level: doublets and sextets as tied lines.

A site is a `Doublet` (isomer shift, quadrupole splitting) or a `Sextet` (isomer shift, hyperfine
field, quadrupole shift) with one line width and line depths that are tied or free.
`MossbauerModel` lowers its sites and a flat baseline to a plain `FitModel`: one Lorentzian of
negative amplitude per line, and ties between the line centres. No new line shape is needed,
because every line position is linear in the quantities of the site:

.. math::

    v_i = \delta + k_i B + s_i \varepsilon, \qquad
    k_i = \frac{c\,\mu_N}{E_\gamma}\,(g_g m_g - g_e m_e), \qquad
    s_i = +1\ (|m_e| = 3/2),\ -1\ (|m_e| = 1/2)

for a sextet (first-order Zeeman effect, lines numbered by rising velocity) and
:math:`v_{1,2} = \delta \mp \Delta E_Q / 2` for a doublet. As many line centres as the site has
varied quantities stay free parameters; every other centre is a `LinearTie` to them. `SiteMap`
holds this linear map, so that the quantities and their covariance follow exactly from the fitted
centres (`spectrafit.modules.mossbauer_sites`).

The scale of the field and the line positions of alpha-iron come from one measurement, C. E.
Violet and D. N. Pipkorn, J. Appl. Phys. 42, 4339 (1971): excited-state moment -0.1547 nuclear
magnetons and moment ratio -1.7145, and for alpha-iron at 298 K the level splittings 3.9098 and
2.2342 mm/s. A calibrated alpha-iron foil therefore reads the field of that paper, 33.04 T.
Velocities are in mm/s, fields in tesla. Full widths at half maximum are called ``linewidth``.
`FIELD_CONVERSION` states how a field follows from the measured line distance; programs differ in
it by parts in a thousand, so a field value is comparable only next to its constant.

A sextet with a ``gaussian_width`` has Voigt lines, for the sites of a disordered solid whose
fields scatter; ``linewidth`` is then the full width of the Lorentzian part.
"""

import math
from itertools import combinations
from typing import Annotated, Final, Literal, Self, assert_never

import numpy as np
import numpy.typing as npt
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    ValidationInfo,
    field_validator,
    model_validator,
)

from spectrafit.model.components import (
    AnyTie,
    ConstantBackground,
    FitModel,
    LinearTerm,
    LinearTie,
    LorentzianPeak,
    ParameterSpec,
    ParamRef,
    RatioTie,
    TrueVoigtPeak,
)

METHOD_ID: Final = "fe57-first-order-site-lines"

type Vector = npt.NDArray[np.float64]

VELOCITY_UNIT: Final = "mm/s"
"""The axis unit of a Moessbauer spectrum."""

GAMMA_ENERGY_EV: Final = 14412.497
"""Energy of the 57Fe transition in eV (Moessbauer Effect Data Center: 14.412497(3) keV)."""

LIGHT_SPEED_MM_S: Final = 2.99792458e11
"""Speed of light in mm/s; exact."""

NUCLEAR_MAGNETON_EV_T: Final = 3.15245125417e-8
"""Nuclear magneton in eV/T (CODATA 2022)."""

EXCITED_MOMENT: Final = -0.1547
"""Magnetic moment of the 14.4 keV state (I = 3/2) in nuclear magnetons (Violet and Pipkorn)."""

MOMENT_RATIO: Final = -1.7145
"""Excited over ground-state moment of 57Fe (Violet and Pipkorn)."""

GROUND_SPLITTING_IRON: Final = 3.9098
"""Splitting of the ground state per unit of m in alpha-iron at 298 K, mm/s (Violet, Pipkorn)."""

EXCITED_SPLITTING_IRON: Final = 2.2342
"""Splitting of the excited state per unit of m in alpha-iron at 298 K, mm/s (same source)."""

_TRANSITIONS: Final[tuple[tuple[float, float], ...]] = (
    (-0.5, -1.5),
    (-0.5, -0.5),
    (-0.5, 0.5),
    (0.5, -0.5),
    (0.5, 0.5),
    (0.5, 1.5),
)
"""``(m_g, m_e)`` of the six allowed lines, by rising velocity."""

EPSILON_SIGNS: Final[tuple[int, ...]] = tuple(
    1 if abs(m_e) > 1.0 else -1 for _, m_e in _TRANSITIONS
)
"""Sign of the quadrupole shift for each line: the outer two move by +1, the inner four by -1."""

FIELD_SLOPES: Final[tuple[float, ...]] = tuple(
    LIGHT_SPEED_MM_S
    * NUCLEAR_MAGNETON_EV_T
    / GAMMA_ENERGY_EV
    * (EXCITED_MOMENT / MOMENT_RATIO / 0.5 * m_g - EXCITED_MOMENT / 1.5 * m_e)
    for m_g, m_e in _TRANSITIONS
)
"""Velocity of each line per tesla, mm/s."""


class FieldConversion(BaseModel):
    """The constant that turns the distance of the outer two lines of a sextet into a field.

    Attributes:
        tesla_per_mm_s (PositiveFloat): Field over the distance of lines 1 and 6, T/(mm/s).
        source (str): Where the constant comes from.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    tesla_per_mm_s: PositiveFloat = Field(allow_inf_nan=False)
    source: str = Field(min_length=1)


FIELD_CONVERSION: Final = FieldConversion(
    tesla_per_mm_s=1.0 / (FIELD_SLOPES[-1] - FIELD_SLOPES[0]),
    source="C. E. Violet and D. N. Pipkorn, J. Appl. Phys. 42, 4339 (1971): excited-state moment "
    "-0.1547 nuclear magnetons, moment ratio -1.7145",
)
"""The constant behind every hyperfine field SpectraFit 2 gives, about 3.113 T/(mm/s)."""

ALPHA_IRON_LINES: Final[tuple[float, ...]] = tuple(
    GROUND_SPLITTING_IRON * m_g + EXCITED_SPLITTING_IRON * m_e for m_g, m_e in _TRANSITIONS
)
"""Line positions of alpha-iron at 298 K relative to its centre, mm/s: the velocity standard."""

IRON_LINE_COUNT: Final = len(ALPHA_IRON_LINES)
"""Lines of alpha-iron a full calibration resolves."""

POWDER_DEPTHS: Final[tuple[float, ...]] = (3.0, 2.0, 1.0, 1.0, 2.0, 3.0)
"""Relative line depths of a sextet of a powder without texture, thin absorber."""

WIDTH_MIN: Final = 0.01
"""Lower bound of a line's half width in mm/s; the natural half width is 0.097."""

GAUSSIAN_FWHM: Final = 2.0 * math.sqrt(2.0 * math.log(2.0))
"""Full width at half maximum of a Gaussian over its standard deviation."""

_ROUNDING: Final = 1e-12  # a weight below this is the rounding of an exact zero
_DRAW: Final = 1e-9  # two determinants within this relative distance are equal

type SiteQuantity = Literal[
    "isomer_shift", "quadrupole_splitting", "hyperfine_field", "quadrupole_shift"
]
"""A quantity of a site that moves its lines."""

type DoubletQuantity = Literal["isomer_shift", "quadrupole_splitting"]
"""A quantity of a doublet that moves its lines."""

type SextetQuantity = Literal["isomer_shift", "hyperfine_field", "quadrupole_shift"]
"""A quantity of a sextet that moves its lines."""

type LineKind = Literal["lorentzian", "true_voigt"]
"""The component kind of the lines of a site: Voigt with a Gaussian width, else Lorentzian."""

type Intensities = Literal["tied", "free"]
"""Line depths: in the ratio of a powder (1:1, 3:2:1:1:2:3), or one free depth per line."""

type HeldWidth = Literal["linewidth", "gaussian_width"]
"""A width of a sextet that a fit can hold at its start value."""

_ID: Final = r"^[A-Za-z][A-Za-z0-9_]*$"


class Doublet(BaseModel):
    """A quadrupole doublet with its start values.

    Attributes:
        kind (Literal['doublet']): Discriminator.
        id (str): Name of the site; its lines are ``<id>_1`` and ``<id>_2``.
        isomer_shift (float): Centre of the doublet, mm/s.
        quadrupole_splitting (float): Distance of its lines, mm/s; not negative.
        linewidth (PositiveFloat): Full width at half maximum of both lines, mm/s.
        depth (PositiveFloat): Depth of the first line below the baseline, in the value unit.
        intensities (Intensities): Equal depths, or one free depth per line.
        fixed (tuple[DoubletQuantity, ...]): Quantities the fit holds at their start value.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    kind: Literal["doublet"] = "doublet"
    id: str = Field(pattern=_ID)
    isomer_shift: float = Field(allow_inf_nan=False)
    quadrupole_splitting: float = Field(ge=0.0, allow_inf_nan=False)
    linewidth: PositiveFloat = Field(ge=2.0 * WIDTH_MIN, allow_inf_nan=False)
    depth: PositiveFloat = Field(allow_inf_nan=False)
    intensities: Intensities = "tied"
    fixed: tuple[DoubletQuantity, ...] = ()


class Sextet(BaseModel):
    """A magnetic sextet with its start values.

    Attributes:
        kind (Literal['sextet']): Discriminator.
        id (str): Name of the site; its lines are ``<id>_1`` to ``<id>_6`` by rising velocity.
        isomer_shift (float): Centre of the sextet, mm/s.
        hyperfine_field (PositiveFloat): Magnitude of the field at the nucleus, T. The lines of a
            field and of its opposite coincide, so a spectrum gives no sign.
        quadrupole_shift (float): Shift epsilon of the outer two lines, and minus the shift of
            the inner four, mm/s; half of what programs that give a splitting call QS.
        linewidth (PositiveFloat): Full width at half maximum of every line, mm/s; of the
            Lorentzian part where a ``gaussian_width`` is given.
        depth (PositiveFloat): Depth of the first line below the baseline, in the value unit.
        intensities (Intensities): ``3:2:1:1:2:3``, or one free depth per line.
        fixed (tuple[SextetQuantity, ...]): Quantities the fit holds at their start value.
        gaussian_width (PositiveFloat | None): Full width at half maximum of the Gaussian part of
            every line, mm/s, which makes the lines Voigt profiles; None for Lorentzian lines.
        fixed_widths (tuple[HeldWidth, ...]): Widths the fit holds at their start value.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    kind: Literal["sextet"] = "sextet"
    id: str = Field(pattern=_ID)
    isomer_shift: float = Field(allow_inf_nan=False)
    hyperfine_field: PositiveFloat = Field(allow_inf_nan=False)
    quadrupole_shift: float = Field(default=0.0, allow_inf_nan=False)
    linewidth: PositiveFloat = Field(ge=2.0 * WIDTH_MIN, allow_inf_nan=False)
    depth: PositiveFloat = Field(allow_inf_nan=False)
    intensities: Intensities = "tied"
    fixed: tuple[SextetQuantity, ...] = ()
    gaussian_width: PositiveFloat | None = Field(default=None, ge=WIDTH_MIN, allow_inf_nan=False)
    fixed_widths: tuple[HeldWidth, ...] = ()

    @model_validator(mode="after")
    def _holds_a_width_it_has(self) -> Self:
        """Refuse to hold a Gaussian width the site does not have.

        Returns:
            Self: The unchanged site.

        Raises:
            ValueError: If ``gaussian_width`` is held but None.
        """
        if self.gaussian_width is None and "gaussian_width" in self.fixed_widths:
            message = f"{self.id} holds a gaussian_width but gives none"
            raise ValueError(message)
        return self


type Site = Annotated[Doublet | Sextet, Field(discriminator="kind")]
"""One iron site."""


class SiteMap(BaseModel):
    """The linear map between the varied quantities of a site and its free line centres.

    With ``c`` the centres of the free lines, the varied quantities are
    ``inverse @ (c - constant)``.

    Attributes:
        varied (tuple[SiteQuantity, ...]): The varied quantities.
        lines (tuple[int, ...]): As many lines, counted from 0, whose centres are free.
        constant (tuple[float, ...]): Their position when every varied quantity is 0.
        inverse (tuple[tuple[float, ...], ...]): One row per quantity, one column per line.
        ties (tuple[tuple[int, float, tuple[float, ...]], ...]): For each other line its number,
            the offset and the weights of the free centres that give its centre.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    varied: tuple[SiteQuantity, ...]
    lines: tuple[int, ...]
    constant: tuple[float, ...]
    inverse: tuple[tuple[float, ...], ...]
    ties: tuple[tuple[int, float, tuple[float, ...]], ...]


def _slopes(site: Doublet | Sextet) -> dict[SiteQuantity, tuple[float, tuple[float, ...]]]:
    """Give each quantity of a site with its start value and the slope of every line in it.

    Args:
        site (Doublet | Sextet): The site.

    Returns:
        dict[SiteQuantity, tuple[float, tuple[float, ...]]]: The isomer shift first.
    """
    match site:
        case Doublet():
            return {
                "isomer_shift": (site.isomer_shift, (1.0, 1.0)),
                "quadrupole_splitting": (site.quadrupole_splitting, (-0.5, 0.5)),
            }
        case Sextet():
            return {
                "isomer_shift": (site.isomer_shift, (1.0,) * 6),
                "hyperfine_field": (site.hyperfine_field, FIELD_SLOPES),
                "quadrupole_shift": (
                    site.quadrupole_shift,
                    tuple(float(sign) for sign in EPSILON_SIGNS),
                ),
            }
        case _:
            assert_never(site)


def line_positions(site: Doublet | Sextet) -> tuple[float, ...]:
    """Give the line centres of a site at its start values.

    Args:
        site (Doublet | Sextet): The site.

    Returns:
        tuple[float, ...]: mm/s; a doublet's two or a sextet's six, in the order of their ids.

    Examples:
        >>> iron = Sextet(id="fe", isomer_shift=0.0, hyperfine_field=33.0, linewidth=0.25, depth=1)
        >>> [round(v, 2) for v in line_positions(iron)]
        [-5.3, -3.07, -0.84, 0.84, 3.07, 5.3]
    """
    slopes = _slopes(site).values()
    count = len(next(iter(slopes))[1])
    return tuple(sum(value * slope[i] for value, slope in slopes) for i in range(count))


def linear_map(design: Vector, constant: Vector) -> tuple[tuple[int, ...], Vector, Vector]:
    """Choose the lines that determine the varied quantities best and tie the others to them.

    Args:
        design (Vector): One row per line, one column per varied quantity; of full column rank.
        constant (Vector): The position of each line when every quantity is 0.

    Returns:
        tuple[tuple[int, ...], Vector, Vector]: The chosen lines, as many as quantities, with the
            largest determinant, the first choice on a draw; the inverse of their rows; and per
            line the offset followed by the weights of the chosen centres, rounding set to 0.
    """
    count = design.shape[1]
    choices = list(combinations(range(design.shape[0]), count))
    sizes = np.abs([np.linalg.det(design[list(rows)]) for rows in choices])
    lines = choices[int(np.argmax(sizes >= sizes.max() * (1.0 - _DRAW)))]
    chosen = list(lines)
    inverse = np.linalg.inv(design[chosen])
    weights = design @ inverse
    weights[np.abs(weights) < _ROUNDING] = 0.0
    offsets = constant - weights @ constant[chosen]
    return lines, inverse, np.column_stack([offsets, weights])


def site_map(site: Doublet | Sextet) -> SiteMap:
    """Build the map of a site from its varied quantities.

    Args:
        site (Doublet | Sextet): The site.

    Returns:
        SiteMap: The map; with every quantity fixed no line is free and none is tied.
    """
    slopes = _slopes(site)
    varied = tuple(name for name in slopes if name not in site.fixed)
    rows = len(next(iter(slopes.values()))[1])
    constant = np.zeros(rows)
    for name, (value, slope) in slopes.items():
        if name in site.fixed:
            constant = constant + value * np.array(slope)
    if not varied:
        return SiteMap(varied=(), lines=(), constant=(), inverse=(), ties=())
    lines, inverse, ties = linear_map(
        np.column_stack([slopes[name][1] for name in varied]), constant
    )
    return SiteMap(
        varied=varied,
        lines=lines,
        constant=tuple(constant[list(lines)].tolist()),
        inverse=tuple(tuple(row) for row in inverse.tolist()),
        ties=tuple(
            (line, float(ties[line, 0]), tuple(ties[line, 1:].tolist()))
            for line in range(rows)
            if line not in lines
        ),
    )


def center_ref(site_id: str, line: int, *, kind: LineKind = "lorentzian") -> ParamRef:
    """Name the centre of one line of a site.

    Args:
        site_id (str): Id of the site.
        line (int): The line, from 0.
        kind (LineKind): The component a line of the site is lowered to.

    Returns:
        ParamRef: The parameter of the lowered model.
    """
    return ParamRef(kind=kind, id=f"{site_id}_{line + 1}", param="center")


def absorption_lines(
    site_id: str,
    starts: tuple[tuple[float, float], ...],
    linewidth: float,
    free_centers: frozenset[int],
    *,
    tied_depths: bool,
) -> tuple[tuple[LorentzianPeak, ...], tuple[AnyTie, ...]]:
    """Build the Lorentzians of one group of lines with one width.

    Args:
        site_id (str): Id of the group.
        starts (tuple[tuple[float, float], ...]): Start centre in mm/s and depth, positive, of
            each line.
        linewidth (float): Full width at half maximum of every line.
        free_centers (frozenset[int]): The lines whose centre the fit varies.
        tied_depths (bool): Keep the ratio of the depths to the first line.

    Returns:
        tuple[tuple[LorentzianPeak, ...], tuple[AnyTie, ...]]: One peak of negative amplitude per
            line, and the ties of the widths and, if asked for, of the depths.
    """
    peaks = tuple(
        LorentzianPeak(
            id=f"{site_id}_{line + 1}",
            amplitude=ParameterSpec(value=-depth, vary=line == 0 or not tied_depths),
            center=ParameterSpec(value=center, vary=line in free_centers),
            sigma=(
                ParameterSpec(value=0.5 * linewidth, min=WIDTH_MIN)
                if line == 0
                else ParameterSpec(value=0.5 * linewidth, vary=False)
            ),
        )
        for line, (center, depth) in enumerate(starts)
    )
    first = peaks[0].ref
    ties: list[AnyTie] = []
    for peak, (_, depth) in zip(peaks[1:], starts[1:], strict=True):
        ties.append(RatioTie(target=peak.ref.sigma, source=first.sigma, factor=1.0))
        if tied_depths:
            ties.append(
                RatioTie(
                    target=peak.ref.amplitude, source=first.amplitude, factor=depth / starts[0][1]
                )
            )
    return peaks, tuple(ties)


def linear_ties(
    site_id: str,
    lines: tuple[int, ...],
    ties: tuple[tuple[int, float, tuple[float, ...]], ...],
    *,
    kind: LineKind = "lorentzian",
) -> tuple[LinearTie, ...]:
    """Write the ties of line centres of a group.

    Args:
        site_id (str): Id of the group.
        lines (tuple[int, ...]): The free lines.
        ties (tuple[tuple[int, float, tuple[float, ...]], ...]): The other lines, as in `SiteMap`.
        kind (LineKind): The component a line of the group is lowered to.

    Returns:
        tuple[LinearTie, ...]: One tie per other line; terms of weight 0 left out.
    """
    return tuple(
        LinearTie(
            target=center_ref(site_id, line, kind=kind),
            offset=offset,
            terms=tuple(
                LinearTerm(source=center_ref(site_id, source, kind=kind), factor=weight)
                for source, weight in zip(lines, weights, strict=True)
                if weight != 0.0
            ),
        )
        for line, offset, weights in ties
    )


def _held_linewidth(peaks: tuple[LorentzianPeak, ...]) -> tuple[LorentzianPeak, ...]:
    """Hold the width of the first line, which the others follow, at its start value.

    Args:
        peaks (tuple[LorentzianPeak, ...]): The lines of a site.

    Returns:
        tuple[LorentzianPeak, ...]: The same lines without a free width.
    """
    first = peaks[0]
    held = ParameterSpec(value=first.sigma.value, vary=False)
    return (first.model_copy(update={"sigma": held}), *peaks[1:])


def _broadened(
    peaks: tuple[LorentzianPeak, ...], ties: tuple[AnyTie, ...], width: float, *, held: bool
) -> tuple[tuple[TrueVoigtPeak, ...], tuple[AnyTie, ...]]:
    """Turn Lorentzian lines into Voigt lines with one common Gaussian width.

    A Voigt component calls the Lorentzian half width ``gamma`` and the Gaussian standard
    deviation ``sigma``; both kinds of peak have their depth as amplitude.

    Args:
        peaks (tuple[LorentzianPeak, ...]): The lines.
        ties (tuple[AnyTie, ...]): The ratio ties of their widths and depths.
        width (float): Full width at half maximum of the Gaussian part, mm/s.
        held (bool): Keep it at this value.

    Returns:
        tuple[tuple[TrueVoigtPeak, ...], tuple[AnyTie, ...]]: The lines, and their ties with one
            more per line for the Gaussian width.
    """
    deviation = width / GAUSSIAN_FWHM
    free = ParameterSpec(value=deviation, min=WIDTH_MIN / GAUSSIAN_FWHM)
    fixed = ParameterSpec(value=deviation, vary=False)
    lines = tuple(
        TrueVoigtPeak(
            id=peak.id,
            amplitude=peak.amplitude,
            center=peak.center,
            sigma=free if number == 0 and not held else fixed,
            gamma=peak.sigma,
        )
        for number, peak in enumerate(peaks)
    )
    renamed = {
        old: new
        for peak, line in zip(peaks, lines, strict=True)
        for old, new in (
            (peak.ref.sigma, line.ref.gamma),
            (peak.ref.amplitude, line.ref.amplitude),
        )
    }
    followed = tuple(
        RatioTie(target=renamed[tie.target], source=renamed[tie.source], factor=tie.factor)
        for tie in ties
        if isinstance(tie, RatioTie)
    )
    first = lines[0].ref.sigma
    return lines, (
        *followed,
        *(RatioTie(target=line.ref.sigma, source=first, factor=1.0) for line in lines[1:]),
    )


def line_kind(site: Doublet | Sextet) -> LineKind:
    """Name the component kind the lines of a site are lowered to.

    Args:
        site (Doublet | Sextet): The site.

    Returns:
        LineKind: ``true_voigt`` for a sextet with a Gaussian width, else ``lorentzian``.
    """
    voigt = isinstance(site, Sextet) and site.gaussian_width is not None
    return "true_voigt" if voigt else "lorentzian"


def _relative_depths(site: Doublet | Sextet) -> tuple[float, ...]:
    return (1.0, 1.0) if isinstance(site, Doublet) else POWDER_DEPTHS


def _lowered(
    site: Doublet | Sextet,
) -> tuple[tuple[LorentzianPeak | TrueVoigtPeak, ...], tuple[AnyTie, ...]]:
    """Lower one site to its lines and their ties.

    Args:
        site (Doublet | Sextet): The site.

    Returns:
        tuple[tuple[LorentzianPeak | TrueVoigtPeak, ...], tuple[AnyTie, ...]]: The peaks and the
            ties.
    """
    relative = _relative_depths(site)
    mapped = site_map(site)
    peaks, ties = absorption_lines(
        site.id,
        tuple(
            (center, site.depth * depth / relative[0])
            for center, depth in zip(line_positions(site), relative, strict=True)
        ),
        site.linewidth,
        frozenset(mapped.lines),
        tied_depths=site.intensities == "tied",
    )
    centers = linear_ties(site.id, mapped.lines, mapped.ties, kind=line_kind(site))
    if isinstance(site, Doublet):
        return peaks, (*ties, *centers)
    if "linewidth" in site.fixed_widths:
        peaks = _held_linewidth(peaks)
    if site.gaussian_width is None:
        return peaks, (*ties, *centers)
    held = "gaussian_width" in site.fixed_widths
    lines, line_ties = _broadened(peaks, ties, site.gaussian_width, held=held)
    return lines, (*line_ties, *centers)


class MossbauerModel(BaseModel):
    """Iron sites on a flat baseline, thin-absorber transmission geometry.

    Attributes:
        sites (tuple[Site, ...]): The sites, at least one; their ids are unique.
        baseline (PositiveFloat): Start value of the counts off resonance.

    Examples:
        >>> site = Doublet(
        ...     id="fe", isomer_shift=0.3, quadrupole_splitting=0.8, linewidth=0.25, depth=5e4
        ... )
        >>> model = MossbauerModel(sites=(site,), baseline=1e6).fit_model()
        >>> [component.id for component in model.components]
        ['fe_1', 'fe_2', 'baseline']
    """

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    sites: tuple[Site, ...] = Field(min_length=1)
    baseline: PositiveFloat = Field(allow_inf_nan=False)

    @model_validator(mode="after")
    def _distinct_sites(self) -> Self:
        """Require one id per site.

        Returns:
            Self: The unchanged model.

        Raises:
            ValueError: If two sites share an id.
        """
        ids = [site.id for site in self.sites]
        if len(set(ids)) != len(ids):
            message = f"every site needs its own id, got {', '.join(ids)}"
            raise ValueError(message)
        return self

    def fit_model(self) -> FitModel:
        """Lower the sites to their lines with ties, then the component ``baseline``.

        Returns:
            FitModel: What every fit door takes.
        """
        lowered = [_lowered(site) for site in self.sites]
        return FitModel(
            components=(
                *(peak for peaks, _ in lowered for peak in peaks),
                ConstantBackground(id="baseline", c=ParameterSpec(value=self.baseline)),
            ),
            ties=tuple(tie for _, ties in lowered for tie in ties),
        )


type MossbauerWarningKind = Literal[
    "unresolved_quadrupole_splitting",
    "overlapping_sextet_lines",
    "indistinct_isomer_shifts",
    "weak_line_in_free_intensities",
    "too_few_calibration_lines",
    "uncalibrated_isomer_shift",
]
"""What can make a number of a Moessbauer fit untrustworthy."""


class MossbauerWarning(BaseModel):
    """A typed warning about sites or about the velocity calibration.

    Attributes:
        kind (MossbauerWarningKind): What is wrong.
        sites (tuple[str, ...]): The sites it is about; empty for the calibration itself.
        message (str): One sentence for the report.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: MossbauerWarningKind
    sites: tuple[str, ...] = ()
    message: str = Field(min_length=1)


class VelocityCalibration(BaseModel):
    r"""The linear velocity error of a spectrometer, measured on alpha-iron.

    A true velocity :math:`v` is recorded as :math:`r = g v + o`. The line positions of the
    standard are taken as exact; their published uncertainty (2 parts in 10^4) is not in the
    sigmas.

    Attributes:
        reference (str): Content id of the alpha-iron spectrum it was measured on.
        gain (PositiveFloat): :math:`g`.
        offset (float): :math:`o`, the recorded centre of alpha-iron, mm/s.
        gain_sigma (PositiveFloat | None): Standard uncertainty of the gain; None if the fit of
            the standard gives none.
        offset_sigma (PositiveFloat | None): Standard uncertainty of the offset, or None.
        correlation (float): Correlation of the two errors.
        resolved_lines (int): Lines of the standard that are resolved, at most 6.
        warnings (tuple[MossbauerWarning, ...]): ``too_few_calibration_lines`` below 6; added
            here when it is missing, so a calibration written by hand cannot leave it out.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    reference: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    gain: PositiveFloat = Field(allow_inf_nan=False)
    offset: float = Field(allow_inf_nan=False)
    gain_sigma: PositiveFloat | None = Field(allow_inf_nan=False)
    offset_sigma: PositiveFloat | None = Field(allow_inf_nan=False)
    correlation: float = Field(ge=-1.0, le=1.0)
    resolved_lines: int = Field(ge=0, le=IRON_LINE_COUNT)
    warnings: tuple[MossbauerWarning, ...] = Field(default=(), validate_default=True)

    @field_validator("warnings")
    @classmethod
    def _with_too_few_lines(
        cls, warnings: tuple[MossbauerWarning, ...], info: ValidationInfo
    ) -> tuple[MossbauerWarning, ...]:
        """Add the warning about unresolved lines where it is due and missing.

        Args:
            warnings (tuple[MossbauerWarning, ...]): As given.
            info (ValidationInfo): Holds ``resolved_lines``, absent when that field is invalid.

        Returns:
            tuple[MossbauerWarning, ...]: The same, with ``too_few_calibration_lines`` below 6.
        """
        resolved = info.data.get("resolved_lines", IRON_LINE_COUNT)
        kind: MossbauerWarningKind = "too_few_calibration_lines"
        if resolved >= IRON_LINE_COUNT or any(warning.kind == kind for warning in warnings):
            return warnings
        message = (
            f"only {resolved} of the 6 alpha-iron lines are resolved, so gain and offset rest "
            "on fewer lines than the standard has"
        )
        return (*warnings, MossbauerWarning(kind=kind, message=message))

    def true_velocity(self, recorded: Vector) -> Vector:
        """Turn recorded velocities into true ones.

        Args:
            recorded (Vector): Recorded velocities, mm/s.

        Returns:
            Vector: ``(recorded - offset) / gain``.
        """
        return (recorded - self.offset) / self.gain
