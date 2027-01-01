"""Isomer shifts of 57Fe in source matrices, and the splitting of nitroprusside.

All numbers come from one free publication of the U.S. National Bureau of Standards. Figure 1
prints six shifts against sodium nitroprusside. The six shifts against alpha-iron are differences
of those, converted from cm/s to mm/s; they are exact in decimal arithmetic, but each input is
rounded to 0.001 cm/s, that is 0.01 mm/s.

There is no value for a rhodium host here.
The value from the literature stands apart, in `literature`, and says so in ``source_class``.
"""

from decimal import Decimal
from typing import Final

from spectrafit.model.reference_values.records import (
    Atom,
    Derived,
    HostMatrix,
    NoReferenceSigma,
    Printed,
    ReferenceSigma,
    ReferenceSource,
    ReferenceValue,
    StatedTemperature,
    TemperatureNotStated,
)

NBS_260_13: Final = ReferenceSource(
    citation="J. J. Spijkerman, D. K. Snediker, F. C. Ruegg, J. R. DeVoe, Standard Reference "
    "Materials: Mossbauer Spectroscopy Standard for the Chemical Shift of Iron Compounds, "
    "NBS Misc. Publ. 260-13 (1967)",
    url="https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nbsspecialpublication260-13.pdf",
    licence="Work of the U.S. Government (National Bureau of Standards), no copyright in the "
    "United States (17 U.S.C. 105)",
    redistribution="allowed",
)
"""The source of every value of this module."""

_FE57: Final = Atom(symbol="Fe", mass_number=57)
_ALPHA_IRON: Final = "fe57-source-alpha-fe-vs-snp"
_STEEL: Final = "Steel grade not stated."
_MORE_PRECISE: Final = (
    "A more precise measurement exists: C. E. Violet and D. N. Pipkorn, J. Appl. Phys. 42, 4339 "
    "(1971). Its numbers are not among these records."
)


def _printed_shift(key: str, host: str, value: str, note: str | None = None) -> ReferenceValue:
    """Build the record of a shift that Figure 1 prints.

    Args:
        key (str): The id of the record.
        host (str): The host matrix.
        value (str): The printed number, cm/s against sodium nitroprusside.
        note (str | None): What a user should know beyond the fields.

    Returns:
        ReferenceValue: The record.
    """
    return ReferenceValue(
        id=key,
        version=1,
        source_class="national_laboratory",
        atom=_FE57,
        quantity="isomer_shift",
        subject=HostMatrix(name=host),
        value=Decimal(value),
        unit="cm/s",
        uncertainty=NoReferenceSigma(reason="not_given_by_source"),
        conditions=TemperatureNotStated(),
        relative_to="sodium nitroprusside",
        sign_convention="host_minus_reference",
        origin=Printed(),
        source=NBS_260_13,
        locator="p. 2, Figure 1 (number printed next to the marker)",
        note=note,
    )


def _derived_shift(
    key: str, host: str, value: str, origin: Derived, note: str | None = None
) -> ReferenceValue:
    """Build the record of a shift against alpha-iron, computed from printed ones.

    Args:
        key (str): The id of the record.
        host (str): The host matrix.
        value (str): The computed number, mm/s against alpha-iron.
        origin (Derived): The rule and the ids of the inputs.
        note (str | None): What a user should know beyond the fields.

    Returns:
        ReferenceValue: The record.
    """
    return ReferenceValue(
        id=key,
        version=1,
        source_class="national_laboratory",
        atom=_FE57,
        quantity="isomer_shift",
        subject=HostMatrix(name=host),
        value=Decimal(value),
        unit="mm/s",
        uncertainty=NoReferenceSigma(reason="inputs_have_none"),
        conditions=TemperatureNotStated(),
        relative_to="alpha-Fe",
        sign_convention="host_minus_reference",
        origin=origin,
        source=NBS_260_13,
        locator="Computed, not printed in the source; the inputs are printed in Figure 1, p. 2",
        note=note,
    )


def _minus_alpha_iron(key: str) -> Derived:
    """Give the origin of a shift that changes its reference to alpha-iron.

    Args:
        key (str): The id of the shift of the host against nitroprusside.

    Returns:
        Derived: That shift minus the one of alpha-iron.
    """
    return Derived(rule="difference", inputs=(key, _ALPHA_IRON))


MOESSBAUER_VALUES: Final[tuple[ReferenceValue, ...]] = (
    _printed_shift("fe57-source-cr-vs-snp", "Cr", "0.007"),
    _printed_shift("fe57-source-stainless-vs-snp", "stainless steel", "0.018", _STEEL),
    _printed_shift(_ALPHA_IRON, "alpha-Fe", "0.025"),
    _printed_shift("fe57-source-pd-vs-snp", "Pd", "0.044"),
    _printed_shift("fe57-source-cu-vs-snp", "Cu", "0.048"),
    _printed_shift("fe57-source-pt-vs-snp", "Pt", "0.060"),
    _derived_shift(
        "fe57-source-cr-vs-alpha-fe", "Cr", "-0.18", _minus_alpha_iron("fe57-source-cr-vs-snp")
    ),
    _derived_shift(
        "fe57-source-stainless-vs-alpha-fe",
        "stainless steel",
        "-0.07",
        _minus_alpha_iron("fe57-source-stainless-vs-snp"),
        _STEEL,
    ),
    _derived_shift(
        "fe57-source-pd-vs-alpha-fe",
        "Pd",
        "0.19",
        _minus_alpha_iron("fe57-source-pd-vs-snp"),
        _MORE_PRECISE,
    ),
    _derived_shift(
        "fe57-source-cu-vs-alpha-fe", "Cu", "0.23", _minus_alpha_iron("fe57-source-cu-vs-snp")
    ),
    _derived_shift(
        "fe57-source-pt-vs-alpha-fe", "Pt", "0.35", _minus_alpha_iron("fe57-source-pt-vs-snp")
    ),
    _derived_shift(
        "fe57-snp-vs-alpha-fe",
        "sodium nitroprusside",
        "-0.25",
        Derived(rule="negation", inputs=(_ALPHA_IRON,)),
        _MORE_PRECISE,
    ),
    ReferenceValue(
        id="fe57-snp-quadrupole-298k",
        version=1,
        source_class="national_laboratory",
        atom=_FE57,
        quantity="quadrupole_splitting",
        subject=HostMatrix(name="sodium nitroprusside"),
        value=Decimal("0.1726"),
        unit="cm/s",
        uncertainty=ReferenceSigma(value=Decimal("0.0002")),
        conditions=StatedTemperature(celsius=Decimal("25.0")),
        relative_to="none",
        sign_convention="full_doublet_separation",
        origin=Printed(),
        source=NBS_260_13,
        locator="p. 11; Appendix D, p. 44",
        note="The certificate in the same publication calls the uncertainty the standard "
        "deviation of a single determination, from 10 platelets. Later work "
        "of the same laboratory, which needs no velocity scale, found a splitting between 1 and "
        "2 % smaller: L. J. Swartzendruber and L. H. Bennett, J. Res. Natl. Bur. Stand. 74A, 691 "
        "(1970). A velocity scale set with this record can be too wide by as much, which is far "
        "more than the uncertainty says.",
    ),
)
"""The values, printed ones first."""
