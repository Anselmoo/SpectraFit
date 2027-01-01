"""Starting values and constraints of the XAS, XES, RIXS and Moessbauer modules.

Five templates that the technique modules of `spectrafit.modules` fill their starting-value slot
with; each also resolves by name like any shipped template. Line positions of copper
come from the X-ray Data Booklet and those of alpha-iron from Violet and Pipkorn; every other
value only starts a fit and says so in its source. A level is a constant component fitted with the
peaks.
"""

from typing import Final

from spectrafit.model.components import (
    ArctanStep,
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LinearTie,
    ParameterSpec,
    ParamRef,
    component_parameters,
    qualified,
    tie_terms,
)
from spectrafit.model.mossbauer import FIELD_CONVERSION, Doublet, MossbauerModel, Sextet
from spectrafit.model.templates.library import (
    ComponentOrigin,
    ParameterSource,
    Template,
    ValueSource,
)
from spectrafit.model.templates.multiplet import SourcedSpec, SourcedValue, spin_orbit_doublet
from spectrafit.model.templates.ti_2p import START_VALUE

_BOOKLET: Final = "A. C. Thompson et al., X-ray Data Booklet, 3rd ed., LBNL/PUB-490, 2009"

CU_K_EDGE_SOURCE: Final = ValueSource(
    citation=_BOOKLET, locator="Table 1-1, electron binding energies: Cu K 1s at 8979 eV"
)
"""The source of the copper K-edge energy."""

CU_K_ALPHA_SOURCE: Final = ValueSource(
    citation=_BOOKLET,
    locator="Table 1-2, photon energies: Cu K alpha 1 at 8047.78 eV, K alpha 2 at 8027.83 eV",
)
"""The source of the copper K alpha line positions and their distance of 19.95 eV."""

ZERO_LOSS: Final = ValueSource(
    citation="definition of energy loss: the elastic line lies at 0 eV; the bounds allow for an "
    "offset of the energy calibration"
)
"""The source of the position of the elastic line."""


ALPHA_IRON_SOURCE: Final = ValueSource(
    citation="C. E. Violet, D. N. Pipkorn, Moessbauer line positions and hyperfine interactions in "
    "alpha iron, J. Appl. Phys. 42, 4339 (1971), doi 10.1063/1.1659777",
    locator="abstract: field 330.4 kOe at 298 K, moment -0.1547 and moment ratio -1.7145",
)
"""The source of the field of alpha-iron and of the line positions per tesla."""

POWDER_RULE: Final = ValueSource(
    citation="one line width per site and line depths 1:1 or 3:2:1:1:2:3, the intensities of a "
    "thin absorber of a powder without texture"
)
"""The source of the width and depth ties of a Moessbauer site."""


def _level(value: float) -> ConstantBackground:
    """Give the constant level every template here ends with.

    Args:
        value (float): Its start value.

    Returns:
        ConstantBackground: The component ``level``.
    """
    return ConstantBackground(id="level", c=ParameterSpec(value=value))


_EDGE: Final = ArctanStep(
    id="edge",
    amplitude=ParameterSpec(value=1.0, min=0.0),
    center=ParameterSpec(value=8979.0, min=8969.0, max=8989.0),
    sigma=ParameterSpec(value=1.5, min=0.1, max=10.0),
)
_WHITE_LINE: Final = GaussianPeak(
    id="white_line",
    amplitude=ParameterSpec(value=0.5, min=0.0),
    center=ParameterSpec(value=8995.0, min=8985.0, max=9010.0),
    sigma=ParameterSpec(value=3.0, min=0.3, max=12.0),
)
_XAS_LEVEL: Final = _level(0.0)

CU_K_EDGE: Final = Template(
    name="cu_k_edge",
    description="Copper K edge: arctangent step, one Gaussian white line and the pre-edge level.",
    model=FitModel(components=(_EDGE, _WHITE_LINE, _XAS_LEVEL)),
    parameter_sources=(
        ParameterSource(parameter=_EDGE.ref.amplitude, source=START_VALUE),
        ParameterSource(parameter=_EDGE.ref.center, source=CU_K_EDGE_SOURCE),
        ParameterSource(parameter=_EDGE.ref.sigma, source=START_VALUE),
        ParameterSource(parameter=_WHITE_LINE.ref.amplitude, source=START_VALUE),
        ParameterSource(parameter=_WHITE_LINE.ref.center, source=START_VALUE),
        ParameterSource(parameter=_WHITE_LINE.ref.sigma, source=START_VALUE),
        ParameterSource(parameter=_XAS_LEVEL.ref.c, source=START_VALUE),
    ),
    tie_sources=(),
    origins=(
        ComponentOrigin(component=_EDGE.id, origin="literature", source=CU_K_EDGE_SOURCE),
        ComponentOrigin(component=_WHITE_LINE.id, origin="data"),
        ComponentOrigin(component=_XAS_LEVEL.id, origin="data"),
    ),
)
"""XAS: ``edge`` at 8979 eV within 10 eV, ``white_line`` above it, ``level`` before it."""

_DOUBLET: Final = spin_orbit_doublet(
    name="cu_k_alpha",
    description="Copper K alpha doublet of two Lorentzian lines 19.95 eV apart, areas 2:1, on a "
    "constant level.",
    id="ka",
    kernel="lorentzian",
    orbital="p",
    center=SourcedSpec(
        spec=ParameterSpec(value=8047.78, min=8042.78, max=8052.78), source=CU_K_ALPHA_SOURCE
    ),
    amplitude=SourcedSpec(spec=ParameterSpec(value=500.0, min=0.0), source=START_VALUE),
    sigma=SourcedSpec(spec=ParameterSpec(value=1.5, min=0.1, max=10.0), source=START_VALUE),
    splitting=SourcedValue(value=-19.95, source=CU_K_ALPHA_SOURCE),
    origin_source=CU_K_ALPHA_SOURCE,
)
_XES_LEVEL: Final = _level(1.0)

CU_K_ALPHA: Final = Template(
    name=_DOUBLET.name,
    description=_DOUBLET.description,
    model=FitModel(components=(*_DOUBLET.model.components, _XES_LEVEL), ties=_DOUBLET.model.ties),
    parameter_sources=(
        *_DOUBLET.parameter_sources,
        ParameterSource(parameter=_XES_LEVEL.ref.c, source=START_VALUE),
    ),
    tie_sources=_DOUBLET.tie_sources,
    origins=(*_DOUBLET.origins, ComponentOrigin(component=_XES_LEVEL.id, origin="data")),
)
"""XES: ``ka_major`` (K alpha 1), ``ka_minor`` (K alpha 2) tied to it, and ``level``."""

_ELASTIC: Final = GaussianPeak(
    id="elastic",
    amplitude=ParameterSpec(value=100.0, min=0.0),
    center=ParameterSpec(value=0.0, min=-0.2, max=0.2),
    sigma=ParameterSpec(value=0.1, min=0.005, max=0.5),
)
_LOSS: Final = GaussianPeak(
    id="loss",
    amplitude=ParameterSpec(value=50.0, min=0.0),
    center=ParameterSpec(value=1.0, min=0.3, max=3.0),
    sigma=ParameterSpec(value=0.2, min=0.005, max=1.0),
)
_RIXS_LEVEL: Final = _level(0.0)

RIXS_LOSS_CUT: Final = Template(
    name="rixs_loss_cut",
    description="Energy-loss cut of a RIXS map at one incident energy: elastic line, one loss "
    "feature between 0.3 and 3 eV and a constant level.",
    model=FitModel(components=(_ELASTIC, _LOSS, _RIXS_LEVEL)),
    parameter_sources=(
        ParameterSource(parameter=_ELASTIC.ref.amplitude, source=START_VALUE),
        ParameterSource(parameter=_ELASTIC.ref.center, source=ZERO_LOSS),
        ParameterSource(parameter=_ELASTIC.ref.sigma, source=START_VALUE),
        ParameterSource(parameter=_LOSS.ref.amplitude, source=START_VALUE),
        ParameterSource(parameter=_LOSS.ref.center, source=START_VALUE),
        ParameterSource(parameter=_LOSS.ref.sigma, source=START_VALUE),
        ParameterSource(parameter=_RIXS_LEVEL.ref.c, source=START_VALUE),
    ),
    tie_sources=(),
    origins=(
        ComponentOrigin(component=_ELASTIC.id, origin="data"),
        ComponentOrigin(component=_LOSS.id, origin="data"),
        ComponentOrigin(component=_RIXS_LEVEL.id, origin="data"),
    ),
)
"""RIXS on a 1-D cut: ``elastic`` at 0 eV within 0.2 eV, ``loss``, ``level``."""


def _site_template(
    name: str, description: str, site: Doublet | Sextet, source: ValueSource | None
) -> Template:
    """Give the template of one iron site on a baseline of 1e6 counts.

    Args:
        name (str): Template name.
        description (str): One sentence for a listing.
        site (Doublet | Sextet): The site.
        source (ValueSource | None): Where its line positions come from; None for start values.

    Returns:
        Template: The lowered site with a source for every value.
    """
    model = MossbauerModel(sites=(site,), baseline=1e6).fit_model()
    tied = {tie_terms(model, tie).target for tie in model.ties}
    positions = START_VALUE if source is None else source
    return Template(
        name=name,
        description=description,
        model=model,
        parameter_sources=tuple(
            ParameterSource(
                parameter=ParamRef(kind=component.kind, id=component.id, param=parameter),
                source=positions if parameter == "center" else START_VALUE,
            )
            for component in model.components
            for parameter, _ in component_parameters(component)
            if qualified(component, parameter) not in tied
        ),
        tie_sources=tuple(
            positions if isinstance(tie, LinearTie) else POWDER_RULE for tie in model.ties
        ),
        origins=tuple(
            ComponentOrigin(component=component.id, origin="data")
            if source is None or component.id == "baseline"
            else ComponentOrigin(component=component.id, origin="literature", source=source)
            for component in model.components
        ),
    )


FE57_DOUBLET_SITE: Final = Doublet(
    id="fe", isomer_shift=0.35, quadrupole_splitting=0.8, linewidth=0.3, depth=5e4
)
"""The site of `FE57_DOUBLET`."""

FE57_DOUBLET: Final = _site_template(
    "fe57_doublet",
    "Quadrupole doublet of 57Fe in transmission: two lines of equal depth and width, 0.8 mm/s "
    "apart, on a flat baseline.",
    FE57_DOUBLET_SITE,
    None,
)
"""Moessbauer: ``fe_1``, ``fe_2`` and ``baseline``."""

ALPHA_IRON_SITE: Final = Sextet(
    id="iron", isomer_shift=0.0, hyperfine_field=33.04, linewidth=0.3, depth=9e4
)
"""The site of `ALPHA_IRON_SEXTET`."""

ALPHA_IRON_SEXTET: Final = _site_template(
    "alpha_iron_sextet",
    "Magnetic sextet of alpha-iron at room temperature in transmission, 33.04 T "
    f"({FIELD_CONVERSION.tesla_per_mm_s:.4f} T/(mm/s)), depths 3:2:1:1:2:3, on a flat baseline.",
    ALPHA_IRON_SITE,
    ALPHA_IRON_SOURCE,
)
"""Moessbauer: ``iron_1`` to ``iron_6`` and ``baseline``."""
