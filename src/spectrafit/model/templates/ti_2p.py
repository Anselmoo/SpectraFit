"""The shipped Ti 2p doublet template of titanium oxide.

The splitting of 5.7 eV and the Ti 2p3/2 position of TiO2 at 458.5 eV come from the Thermo Fisher
XPS reference table for titanium; the 1:2 area ratio is the degeneracy ratio of the 2p1/2 and 2p3/2
levels. Both lines are Gaussians, and the background is the user's: a linear or constant component.
Amplitude and width are start values, not literature values, and say so in their source.
"""

from typing import Final

from spectrafit.model.components import ParameterSpec
from spectrafit.model.templates.library import ValueSource
from spectrafit.model.templates.multiplet import SourcedSpec, SourcedValue, spin_orbit_doublet

TI_OXIDE_SOURCE: Final = ValueSource(
    citation="Thermo Fisher Scientific, XPS reference table of elements: Titanium",
    locator=(
        "thermofisher.com, materials-science learning center, periodic table, transition "
        "metal, titanium (accessed 2026-11-23): TiO2 Ti 2p3/2 at 458.5 eV; splitting by "
        "chemical state, oxide 5.7 eV"
    ),
)
"""The source of the Ti 2p3/2 position and the spin-orbit splitting of titanium oxide."""

START_VALUE: Final = ValueSource(
    citation="start value for the fit, not a literature value; scale it to your data"
)
"""The source of a value that only starts the fit."""

TI_2P_OXIDE: Final = spin_orbit_doublet(
    name="ti_2p_oxide",
    description="Ti 2p spin-orbit doublet of titanium oxide on a binding-energy axis.",
    id="ti2p",
    kernel="gaussian",
    orbital="p",
    center=SourcedSpec(
        spec=ParameterSpec(value=458.5, min=456.5, max=460.5), source=TI_OXIDE_SOURCE
    ),
    amplitude=SourcedSpec(spec=ParameterSpec(value=1.0, min=0.0), source=START_VALUE),
    sigma=SourcedSpec(spec=ParameterSpec(value=0.6, min=0.05, max=3.0), source=START_VALUE),
    splitting=SourcedValue(value=5.7, source=TI_OXIDE_SOURCE),
    origin_source=TI_OXIDE_SOURCE,
)
"""Ti 2p doublet: ``ti2p_major`` (2p3/2) and ``ti2p_minor`` (2p1/2), 5.7 eV apart, areas 2:1."""
