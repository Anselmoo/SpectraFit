r"""The isomer shift of 57Co in Rh, a value from the literature.

This is not a value of a national laboratory. It is one measured number of a journal article, quoted
with its source and page; the numbers of a dissertation in its note are quoted the same way.

Both sources print the shift of an alpha-iron absorber against a source of 57Co in Rh,
:math:`S = E_\mathrm{Fe} - E_\mathrm{Rh}`, which is negative. The record is the value of the host
on the alpha-iron scale, :math:`E_\mathrm{Rh} - E_\mathrm{Fe} = -S`, so its sign is the opposite
one and the number is no literal quote. It is not converted to the nitroprusside scale, which
would mix it with the numbers of another laboratory.
"""

from decimal import Decimal
from typing import Final

from spectrafit.model.reference_values.records import (
    Atom,
    HostMatrix,
    ReferenceSigma,
    ReferenceSource,
    ReferenceValue,
    SignReversed,
    StatedTemperature,
)

BLACHOWSKI_2016: Final = ReferenceSource(
    citation="A. Błachowski, K. Komędera, K. Ruebenbauer, G. Cios, J. Żukrowski, R. Górnicki, "
    "Electric quadrupole interaction in cubic BCC alpha-Fe, J. Alloys Compd. 673, 420-425 "
    "(2016), doi:10.1016/j.jallcom.2016.02.260, read as arXiv:1511.04933",
    url="https://arxiv.org/abs/1511.04933",
    licence="Article under copyright; only one measured number is passed on, with source and page",
    redistribution="allowed",
)
"""The source of the rhodium value."""

LITERATURE_VALUES: Final[tuple[ReferenceValue, ...]] = (
    ReferenceValue(
        id="fe57-source-rh-vs-alpha-fe",
        version=1,
        source_class="literature",
        atom=Atom(symbol="Fe", mass_number=57),
        quantity="isomer_shift",
        subject=HostMatrix(name="Rh"),
        value=Decimal("0.10906"),
        unit="mm/s",
        uncertainty=ReferenceSigma(value=Decimal("0.00004")),
        conditions=StatedTemperature(celsius=Decimal(24)),
        relative_to="alpha-Fe",
        sign_convention="host_minus_reference",
        origin=SignReversed(printed=Decimal("-0.10906")),
        source=BLACHOWSKI_2016,
        locator="arXiv version 1511.04933, p. 7, as-rolled alpha-Fe foil: S = -0.10906(4) mm/s "
        "for alpha-Fe against the source",
        note="Source and absorber at about 24 C. The sigma is the fit uncertainty of one source "
        "and one foil, not the spread between foils: R. Subramanian, Mössbauer spectroscopy, "
        "nuclear inelastic scattering and density functional theory studies on oxobridged iron "
        "complexes and their reaction under Gif-type conditions, dissertation, Univ. Stuttgart "
        "(2010), p. 28, prints -0.109 mm/s and usually -0.102 to -0.114 mm/s for alpha-Fe "
        "against the source. This record has the opposite sign.",
    ),
)
"""The values from the literature."""
