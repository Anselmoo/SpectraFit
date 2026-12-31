"""The physical reference values: numbers, sign, lookup and sources.

The expected numbers are typed here a second time, from Figure 1 and p. 11 of NBS Misc. Publ.
260-13 and, for the one literature value, from p. 7 of arXiv:1511.04933. A derived value is
recomputed from the records it names or from the printed number it holds, in decimal arithmetic.
"""

import re
from decimal import Decimal
from pathlib import Path
from typing import Final, Literal

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import JsonValue, TypeAdapter, ValidationError

from spectrafit.errors import SpectraFitError
from spectrafit.model.reference_values import (
    REFERENCE_VALUES,
    Derived,
    NoReferenceSigma,
    Printed,
    ReferenceSigma,
    ReferenceSource,
    ReferenceValue,
    SignReversed,
    StatedTemperature,
    TemperatureNotStated,
    UnknownReferenceValueError,
    reference_value,
)

REPO: Final = Path(__file__).resolve().parents[1]
PACKAGE: Final = REPO / "src" / "spectrafit" / "model" / "reference_values"
PAGE: Final = REPO / "docs" / "reference-values.md"
MM_PER_CM: Final = Decimal(10)

PRINTED: Final = {
    "fe57-source-cr-vs-snp": ("Cr", "0.007"),
    "fe57-source-stainless-vs-snp": ("stainless steel", "0.018"),
    "fe57-source-alpha-fe-vs-snp": ("alpha-Fe", "0.025"),
    "fe57-source-pd-vs-snp": ("Pd", "0.044"),
    "fe57-source-cu-vs-snp": ("Cu", "0.048"),
    "fe57-source-pt-vs-snp": ("Pt", "0.060"),
}
"""Host and printed text of each isomer shift against nitroprusside, cm/s."""

DERIVED: Final = {
    "fe57-source-cr-vs-alpha-fe": ("Cr", "-0.18"),
    "fe57-source-stainless-vs-alpha-fe": ("stainless steel", "-0.07"),
    "fe57-source-pd-vs-alpha-fe": ("Pd", "0.19"),
    "fe57-source-cu-vs-alpha-fe": ("Cu", "0.23"),
    "fe57-source-pt-vs-alpha-fe": ("Pt", "0.35"),
    "fe57-snp-vs-alpha-fe": ("sodium nitroprusside", "-0.25"),
}
"""Host and value of each isomer shift against alpha-iron, mm/s."""

SPLITTING: Final = "fe57-snp-quadrupole-298k"

RHODIUM: Final = "fe57-source-rh-vs-alpha-fe"
"""The one literature value."""

NATIONAL: Final = tuple(r for r in REFERENCE_VALUES if r.source_class == "national_laboratory")
"""The values of a national laboratory."""

_TABLE_ROW: Final = TypeAdapter(dict[str, JsonValue])


def _fields(record: ReferenceValue) -> dict[str, JsonValue]:
    """Give a record as the plain fields a table would hold.

    Args:
        record (ReferenceValue): The record.

    Returns:
        dict[str, JsonValue]: Its JSON form.
    """
    return _TABLE_ROW.validate_json(record.model_dump_json())


def test_the_module_holds_thirteen_national_values_and_one_literature_value() -> None:
    assert len(REFERENCE_VALUES) == 14
    assert {r.id for r in NATIONAL} == {*PRINTED, *DERIVED, SPLITTING}
    assert len(NATIONAL) == 13
    assert [r.id for r in REFERENCE_VALUES if r.source_class == "literature"] == [RHODIUM]
    assert {(r.atom.symbol, r.atom.mass_number) for r in REFERENCE_VALUES} == {("Fe", 57)}


@pytest.mark.parametrize("key", PRINTED)
def test_a_printed_shift_keeps_the_decimals_of_the_source(key: str) -> None:
    record = reference_value(key)
    host, text = PRINTED[key]
    assert (record.subject.name, str(record.value), record.unit) == (host, text, "cm/s")
    assert record.quantity == "isomer_shift"
    assert record.relative_to == "sodium nitroprusside"
    assert record.sign_convention == "host_minus_reference"
    assert record.origin == Printed()
    assert record.uncertainty == NoReferenceSigma(reason="not_given_by_source")
    assert "number printed next to the marker" in record.locator


@pytest.mark.parametrize("key", DERIVED)
def test_a_derived_shift_follows_from_the_records_it_names(key: str) -> None:
    record = reference_value(key)
    assert isinstance(record.origin, Derived)
    inputs = [reference_value(name) for name in record.origin.inputs]
    assert {(item.origin.kind, item.unit) for item in inputs} == {("printed", "cm/s")}
    host, text = DERIVED[key]
    if record.origin.rule == "difference":
        first, second = inputs
        assert first.subject.name == host
        in_cm = first.value - second.value
    else:
        (second,) = inputs
        assert second.relative_to == host
        in_cm = -second.value
    assert second.subject.name == record.relative_to == "alpha-Fe"
    assert record.value == in_cm * MM_PER_CM
    assert (record.subject.name, str(record.value), record.unit) == (host, text, "mm/s")
    assert record.uncertainty == NoReferenceSigma(reason="inputs_have_none")


def test_the_locator_of_a_derived_value_says_that_the_number_is_not_printed() -> None:
    derived = [r for r in REFERENCE_VALUES if isinstance(r.origin, Derived)]
    assert len(derived) == len(DERIVED)
    assert all("not printed" in record.locator for record in derived)


def test_the_temperature_of_the_national_shifts_is_not_stated() -> None:
    for key in (*PRINTED, *DERIVED):
        assert reference_value(key).conditions == TemperatureNotStated()


def test_the_rhodium_value_is_the_printed_line_with_host_and_reference_swapped() -> None:
    r"""The sign, derived from the source line.

    Page 7 prints :math:`S = -0.10906(4)` mm/s for an alpha-iron absorber against a source of
    57Co in Rh, so :math:`S = E_\mathrm{Fe} - E_\mathrm{Rh}`. A host value on the alpha-iron
    scale is :math:`E_\mathrm{Rh} - E_\mathrm{Fe} = -S`. The check: the shift of alpha-iron,
    measured velocity plus host value, is then zero on its own scale.
    """
    measured = Decimal("-0.10906")
    record = reference_value(RHODIUM)
    assert record.origin == SignReversed(printed=measured)
    assert (str(record.value), record.unit) == ("0.10906", "mm/s")
    assert measured + record.value == 0
    assert record.relative_to == "alpha-Fe"
    assert record.sign_convention == "host_minus_reference"
    assert (record.quantity, record.subject.name) == ("isomer_shift", "Rh")


def test_the_rhodium_record_says_what_its_uncertainty_is_and_where_it_comes_from() -> None:
    record = reference_value(RHODIUM)
    assert record.uncertainty == ReferenceSigma(value=Decimal("0.00004"))
    assert record.conditions == StatedTemperature(celsius=Decimal(24))
    assert record.note is not None
    for part in ("one source and one foil", "-0.102 to -0.114 mm/s", "opposite sign", "about 24 C"):
        assert part in record.note
    assert "p. 7" in record.locator
    assert "-0.10906(4) mm/s" in record.locator
    assert "1511.04933" in record.source.citation
    for part in ("R. Subramanian", "Gif-type", "Univ. Stuttgart (2010), p. 28"):
        assert part in record.note
    assert record.source.redistribution == "allowed"


def test_no_rhodium_value_is_converted_to_the_nitroprusside_scale() -> None:
    rhodium = [r for r in REFERENCE_VALUES if r.subject.name == "Rh"]
    assert [(r.id, r.relative_to) for r in rhodium] == [(RHODIUM, "alpha-Fe")]


@pytest.mark.parametrize(
    ("value", "outcome"),
    [
        ("0.10906", "accepted"),
        ("0.109060", "refused"),
        ("0.10907", "refused"),
        ("0.10905", "refused"),
        ("-0.10906", "refused"),
    ],
)
def test_a_sign_reversed_value_must_be_minus_the_printed_number(
    value: str, outcome: Literal["accepted", "refused"]
) -> None:
    fields = {**_fields(reference_value(RHODIUM)), "value": value}
    if outcome == "accepted":
        assert ReferenceValue.model_validate(fields).value == Decimal(value)
    else:
        with pytest.raises(ValidationError, match="minus the printed"):
            ReferenceValue.model_validate(fields)


@given(printed=st.decimals(allow_nan=False, allow_infinity=False))
def test_any_printed_number_takes_only_its_own_digits_with_the_opposite_sign(
    printed: Decimal,
) -> None:
    """Exact for any length; the next number above and one more digit are refused."""
    fields = _fields(reference_value(RHODIUM))
    fields["origin"] = {"kind": "sign_reversed", "printed": str(printed)}
    mirrored = printed.copy_negate()
    sign, digits, exponent = mirrored.as_tuple()
    assert isinstance(exponent, int)
    longer = Decimal((sign, (*digits, 0), exponent - 1))
    neighbour = Decimal((sign, (*digits, 1), exponent - 1))
    assert ReferenceValue.model_validate({**fields, "value": str(mirrored)}).value == mirrored
    for other in (longer, neighbour):
        with pytest.raises(ValidationError, match="minus the printed"):
            ReferenceValue.model_validate({**fields, "value": str(other)})


@pytest.mark.parametrize("printed", [0.5, "NaN", "Infinity"])
def test_a_printed_number_that_was_reversed_must_be_text_and_finite(printed: float | str) -> None:
    with pytest.raises(ValidationError):
        SignReversed.model_validate({"printed": printed})


@pytest.mark.parametrize("field", ["source_class", "source"])
def test_a_record_without_its_class_or_source_is_refused(field: str) -> None:
    """No record gets the class of a national laboratory by saying nothing."""
    fields = _fields(reference_value(RHODIUM))
    del fields[field]
    with pytest.raises(ValidationError, match=field):
        ReferenceValue.model_validate(fields)


def test_a_source_without_a_redistribution_answer_is_refused() -> None:
    source = reference_value(RHODIUM).source.model_dump()
    del source["redistribution"]
    with pytest.raises(ValidationError, match="redistribution"):
        ReferenceSource.model_validate(source)


def test_an_unknown_source_class_is_refused() -> None:
    with pytest.raises(ValidationError, match="source_class"):
        _changed({"source_class": "handbook"})


def test_the_table_of_the_page_shows_each_record_with_its_class_and_licence_answer() -> None:
    rows = [
        tuple(cell.strip().strip("`") for cell in line.strip().strip("|").split("|"))
        for line in PAGE.read_text(encoding="utf-8").splitlines()
        if line.startswith("| `fe57-")
    ]
    assert sorted(rows) == sorted(
        (
            r.id,
            str(r.value),
            r.unit,
            r.relative_to,
            r.source_class.replace("_", " "),
            r.source.redistribution,
        )
        for r in REFERENCE_VALUES
    )


def test_the_quadrupole_splitting_has_its_own_convention_and_no_reference() -> None:
    record = reference_value(SPLITTING)
    assert (str(record.value), record.unit) == ("0.1726", "cm/s")
    assert record.uncertainty == ReferenceSigma(value=Decimal("0.0002"))
    assert record.conditions == StatedTemperature(celsius=Decimal("25.0"))
    assert record.quantity == "quadrupole_splitting"
    assert record.relative_to == "none"
    assert record.sign_convention == "full_doublet_separation"
    assert record.origin == Printed()


def test_the_host_value_brings_an_absorber_to_the_alpha_iron_scale() -> None:
    """Nitroprusside before a Pd source: -0.44 mm/s measured, -0.25 mm/s against alpha-iron.

    The measured velocity comes from the printed Pd value alone (zero minus 0.044 cm/s), so the
    sum checks the sign and not only the arithmetic of one record.
    """
    pd = reference_value("fe57-source-pd-vs-alpha-fe")
    measured = -reference_value("fe57-source-pd-vs-snp").value * MM_PER_CM
    assert measured == Decimal("-0.44")
    assert measured + pd.value == reference_value("fe57-snp-vs-alpha-fe").value


def test_the_velocity_of_an_emission_experiment_has_the_opposite_sign() -> None:
    """A Pd sample that holds 57Co, before an alpha-iron absorber: E_absorber - E_sample."""
    alpha_iron = reference_value("fe57-source-alpha-fe-vs-snp").value
    sample = reference_value("fe57-source-pd-vs-snp").value
    measured = (alpha_iron - sample) * MM_PER_CM
    assert -measured == reference_value("fe57-source-pd-vs-alpha-fe").value


@pytest.mark.parametrize("record", REFERENCE_VALUES, ids=lambda record: record.id)
def test_a_lookup_gives_the_whole_record(record: ReferenceValue) -> None:
    assert reference_value(record.id) is record


def test_an_unknown_id_names_the_known_ones() -> None:
    with pytest.raises(UnknownReferenceValueError) as caught:
        reference_value("fe57-source-ir-vs-alpha-fe")
    assert isinstance(caught.value, SpectraFitError)
    assert isinstance(caught.value, LookupError)
    assert "'fe57-source-ir-vs-alpha-fe'" in caught.value.problem
    assert all(record.id in caught.value.next_step for record in REFERENCE_VALUES)


@given(key=st.text(max_size=300))
def test_the_message_for_any_unknown_id_is_short_and_printable(key: str) -> None:
    """No generated text is a known id: the ids are far too long to be hit by chance."""
    with pytest.raises(UnknownReferenceValueError) as caught:
        reference_value(key)
    assert caught.value.problem.isprintable()
    assert len(caught.value.problem) < 160


def test_ids_are_unique_and_versions_start_at_one() -> None:
    assert len({record.id for record in REFERENCE_VALUES}) == len(REFERENCE_VALUES)
    assert {record.version for record in REFERENCE_VALUES} == {1}


def test_every_source_has_a_licence_that_allows_redistribution() -> None:
    assert {r.source.redistribution for r in REFERENCE_VALUES} == {"allowed"}
    for record in NATIONAL:
        assert "no copyright in the United States" in record.source.licence
        assert record.source.redistribution == "allowed"
        assert record.source.url.startswith("https://nvlpubs.nist.gov/")
        assert "260-13" in record.source.citation


def test_a_record_and_its_parts_are_frozen() -> None:
    record = reference_value(SPLITTING)
    for part, name in ((record, "value"), (record.subject, "name"), (record.source, "licence")):
        with pytest.raises(ValidationError, match="frozen"):
            setattr(part, name, "x")


@pytest.mark.structural
def test_package_and_page_hold_no_decimal_number_of_another_source() -> None:
    """Only listed numbers may stand there, so a blocked number cannot slip in.

    ``0.001`` cm/s and ``0.01`` mm/s are the rounding step, ``-0.44`` is the worked example.
    The literature record brings its value and sigma and the three numbers of its note. The
    last tokens are parts of the arXiv number and the DOI in its citation.
    """
    known = {text for _, text in (*PRINTED.values(), *DERIVED.values())}
    allowed = {text.lstrip("-") for text in known} | {"0.1726", "0.0002", "25.0"}
    allowed |= {"0.001", "0.01", "0.44"}
    allowed |= {"0.10906", "0.00004", "0.109", "0.102", "0.114"}
    allowed |= {"1511.04933", "10.1016", ".2016", ".02", ".260"}
    files = [*PACKAGE.glob("*.py"), *PACKAGE.glob("*.md"), PAGE]
    assert len(files) >= 4
    for path in files:
        found = set(re.findall(r"\d*\.\d+", path.read_text(encoding="utf-8")))
        assert found <= allowed, path.name


def test_the_fields_fit_one_row_of_a_table() -> None:
    """Each field is plain text or a number, or one level of them, and joined names differ."""
    for record in REFERENCE_VALUES:
        names: list[str] = []
        for name, value in _fields(record).items():
            parts = value if isinstance(value, dict) else {"": value}
            for part, cell in parts.items():
                items = cell if isinstance(cell, list) else [cell]
                assert all(item is None or isinstance(item, str | int) for item in items)
                names.append(f"{name}_{part}".rstrip("_"))
        assert len(set(names)) == len(names)


@pytest.mark.parametrize("record", REFERENCE_VALUES, ids=lambda record: record.id)
def test_a_record_survives_json_with_its_decimals(record: ReferenceValue) -> None:
    again = ReferenceValue.model_validate_json(record.model_dump_json())
    assert again == record
    assert str(again.value) == str(record.value)


@given(value=st.decimals(allow_nan=False, allow_infinity=False, places=4))
def test_the_text_of_any_decimal_survives_json(value: Decimal) -> None:
    record = _changed({"value": str(value)})
    assert str(ReferenceValue.model_validate_json(record.model_dump_json()).value) == str(value)


def _changed(changes: dict[str, JsonValue]) -> ReferenceValue:
    """Build the record of Pt against nitroprusside again with some fields changed.

    Args:
        changes (dict[str, JsonValue]): The new field values.

    Returns:
        ReferenceValue: The checked record.
    """
    return ReferenceValue.model_validate(
        {**_fields(reference_value("fe57-source-pt-vs-snp")), **changes}
    )


@pytest.mark.parametrize("value", [0.06, float("nan"), "NaN", "Infinity"])
def test_a_float_or_a_non_finite_value_is_refused(value: float | str) -> None:
    """A float has lost the printed zeros: 0.060 and 0.06 are the same float."""
    with pytest.raises(ValidationError):
        _changed({"value": value})


@pytest.mark.parametrize("sigma", ["0", "-0.0002", "NaN", "Infinity"])
def test_a_sigma_must_be_positive_and_finite(sigma: str) -> None:
    with pytest.raises(ValidationError):
        ReferenceSigma(value=Decimal(sigma))


def test_the_smallest_positive_sigma_is_accepted() -> None:
    assert ReferenceSigma(value=Decimal("1E-9")).value == Decimal("1E-9")


@pytest.mark.parametrize("quantity", ["isomer_shift", "quadrupole_splitting"])
@pytest.mark.parametrize("convention", ["host_minus_reference", "full_doublet_separation"])
@pytest.mark.parametrize("relative_to", ["alpha-Fe", "none"])
def test_quantity_reference_and_sign_must_fit_together(
    quantity: str, convention: str, relative_to: str
) -> None:
    """Of the eight combinations two have a meaning.

    A shift is host minus reference and needs a reference; a splitting is the full separation of
    the doublet and has none. Every other row is refused.
    """
    meaningful = {
        ("isomer_shift", "host_minus_reference", "alpha-Fe"),
        ("quadrupole_splitting", "full_doublet_separation", "none"),
    }
    changes: dict[str, JsonValue] = {
        "quantity": quantity,
        "sign_convention": convention,
        "relative_to": relative_to,
    }
    if (quantity, convention, relative_to) in meaningful:
        assert _changed(changes).quantity == quantity
    else:
        with pytest.raises(ValidationError, match=quantity):
            _changed(changes)


@pytest.mark.parametrize(
    ("rule", "count", "needed"),
    [
        ("difference", 1, 2),
        ("difference", 2, 2),
        ("difference", 3, 2),
        ("negation", 0, 1),
        ("negation", 1, 1),
        ("negation", 2, 1),
    ],
)
def test_a_derivation_names_as_many_inputs_as_its_rule_needs(
    rule: Literal["difference", "negation"], count: int, needed: int
) -> None:
    inputs = tuple(PRINTED)[:count]
    if count == needed:
        assert Derived(rule=rule, inputs=inputs).inputs == inputs
    else:
        with pytest.raises(ValidationError, match=f"{rule} needs"):
            Derived(rule=rule, inputs=inputs)


@pytest.mark.parametrize("version", [0, -1])
def test_a_version_below_one_is_refused(version: int) -> None:
    with pytest.raises(ValidationError):
        _changed({"version": version})


def test_a_source_without_a_licence_is_refused() -> None:
    source = reference_value(SPLITTING).source
    with pytest.raises(ValidationError, match="licence"):
        ReferenceSource.model_validate({**source.model_dump(), "licence": ""})


def test_the_splitting_of_nitroprusside_says_that_later_work_is_smaller() -> None:
    """The later value lies many printed uncertainties away, so the record has to say so."""
    note = reference_value(SPLITTING).note
    assert note is not None
    assert "between 1 and 2 % smaller" in note
    assert "Swartzendruber" in note
    assert "between 1 and 2 % larger" in PAGE.read_text(encoding="utf-8")
