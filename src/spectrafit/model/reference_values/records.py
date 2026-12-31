r"""The record of one physical reference value.

A reference value is a published number that a user compares with or adds to a fitted one. The
number alone is not enough: it needs a unit, a zero point, a sign rule and a source. A
`ReferenceValue` holds all of them in typed fields, so none of them hides in a note.

The sign of an isomer shift is the point where mistakes happen, so it is a field,
``sign_convention``. With :math:`E` the energy of the 57Fe transition, the value of a host is

.. math::

    \delta_\mathrm{host} = E_\mathrm{host} - E_\mathrm{reference}

in units of velocity. A source in that host measures an absorber at the velocity
:math:`v = E_\mathrm{absorber} - E_\mathrm{source}`, so the shift of the absorber on the reference
scale is :math:`v + \delta_\mathrm{host}`. In an emission experiment the 57Co is in the sample and
the absorber is the reference; the sample is then the source, and its shift is :math:`-v`.

The fields are flat, or have one level of plain parts, so that a table in TOML or CSV can carry
the same names. Numbers are `Decimal`, because the last zero of ``0.060`` tells how precise the
source is, and a float loses it.
"""

from decimal import Decimal
from typing import Annotated, Final, Literal, Self

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

type Quantity = Literal["isomer_shift", "quadrupole_splitting"]
"""What the number measures. A new kind of value, such as an edge energy, adds a name here."""

type Unit = Literal["cm/s", "mm/s"]
"""The unit of the value and of its sigma."""

type RelativeTo = Literal["alpha-Fe", "sodium nitroprusside", "none"]
"""The material whose own value is zero; ``none`` for a quantity that has no zero point."""

type SignConvention = Literal["host_minus_reference", "full_doublet_separation"]
"""How to read the number and its sign.

``host_minus_reference`` is the transition energy in the host minus that in the reference, so a
positive value means more energy in the host. ``full_doublet_separation`` is the whole distance
between the two lines of a doublet, not the half of it, and says nothing about the sign of the
electric field gradient.
"""

type NoSigmaReason = Literal["not_given_by_source", "inputs_have_none"]
"""Why a value has no sigma: its source gives none, or the values it is computed from have none."""

type Redistribution = Literal["allowed", "not_allowed", "unknown"]
"""Whether the numbers of a source may be passed on."""

type SourceClass = Literal["national_laboratory", "literature"]
"""Who stands behind a number.

``national_laboratory`` is a publication of a national standards laboratory. ``literature`` is any
other publication, such as a journal article; it is no certified value.
"""

_CONVENTION: Final[dict[Quantity, SignConvention]] = {
    "isomer_shift": "host_minus_reference",
    "quadrupole_splitting": "full_doublet_separation",
}
"""The one sign convention of each quantity."""

_INPUTS_NEEDED: Final = {"difference": 2, "negation": 1}
"""How many inputs each rule of a derivation takes."""


def _refuse_float(value: object) -> object:
    """Refuse a float, which has lost the printed zeros already.

    Args:
        value (object): The value as given.

    Returns:
        object: The unchanged value.

    Raises:
        ValueError: If the value is a float.
    """
    if isinstance(value, float):
        message = "give the number as text, as the source prints it"
        raise ValueError(message)  # noqa: TRY004  # pydantic reports a ValueError as a field error
    return value


type PrintedNumber = Annotated[Decimal, BeforeValidator(_refuse_float), Field(allow_inf_nan=False)]
"""A finite decimal number that keeps the digits of its source, trailing zeros included."""


class Atom(BaseModel):
    """The nuclide or the element a value belongs to.

    Attributes:
        symbol (str): Chemical symbol, such as ``Fe``.
        mass_number (int | None): Mass number of the nuclide; None for the element.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    symbol: str = Field(pattern=r"^[A-Z][a-z]?$")
    mass_number: int | None = Field(default=None, ge=1)


class HostMatrix(BaseModel):
    """The material that holds the atom.

    Attributes:
        kind (Literal['host']): Tag of the `Subject` union.
        name (str): The material, such as ``Pd`` or ``stainless steel``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["host"] = "host"
    name: str = Field(min_length=1, max_length=100)


type Subject = HostMatrix
"""What the value is about. An orbital or an edge joins as a further class with its own ``kind``."""


class ReferenceSigma(BaseModel):
    """The standard deviation the source gives.

    Attributes:
        kind (Literal['sigma']): Tag of the `ReferenceUncertainty` union.
        value (PrintedNumber): Positive, in the unit of the record.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["sigma"] = "sigma"
    value: PrintedNumber = Field(gt=0)


class NoReferenceSigma(BaseModel):
    """No standard deviation is known, with the reason.

    Attributes:
        kind (Literal['no_sigma']): Tag of the `ReferenceUncertainty` union.
        reason (NoSigmaReason): Why there is none.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["no_sigma"] = "no_sigma"
    reason: NoSigmaReason


type ReferenceUncertainty = Annotated[
    ReferenceSigma | NoReferenceSigma, Field(discriminator="kind")
]
"""A sigma, or the reason why there is none."""


class StatedTemperature(BaseModel):
    """The temperature the source states for the value.

    Attributes:
        kind (Literal['temperature']): Tag of the `Conditions` union.
        celsius (PrintedNumber): Temperature in degrees Celsius.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["temperature"] = "temperature"
    celsius: PrintedNumber


class TemperatureNotStated(BaseModel):
    """The source states no temperature for the value.

    Attributes:
        kind (Literal['not_stated']): Tag of the `Conditions` union.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["not_stated"] = "not_stated"


type Conditions = Annotated[StatedTemperature | TemperatureNotStated, Field(discriminator="kind")]
"""The conditions of the measurement, as far as the source states them."""


class Printed(BaseModel):
    """The source prints this number.

    Attributes:
        kind (Literal['printed']): Tag of the `Origin` union.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["printed"] = "printed"


class Derived(BaseModel):
    """The number is computed from other records.

    Attributes:
        kind (Literal['derived']): Tag of the `Origin` union.
        rule (Literal['difference', 'negation']): ``difference`` is the first input minus the
            second. ``negation`` is minus the one input: it swaps host and reference.
        inputs (tuple[str, ...]): Ids of the records, in the order of the rule. They can have
            another unit than the derived record: convert them to its `unit` first.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["derived"] = "derived"
    rule: Literal["difference", "negation"]
    inputs: tuple[str, ...]

    @model_validator(mode="after")
    def _inputs_fit_the_rule(self) -> Self:
        """Require as many inputs as the rule takes.

        Returns:
            Self: The unchanged origin.

        Raises:
            ValueError: If there are more or fewer.
        """
        needed = _INPUTS_NEEDED[self.rule]
        if len(self.inputs) != needed:
            message = f"{self.rule} needs {needed} input ids, not {len(self.inputs)}"
            raise ValueError(message)
        return self


class SignReversed(BaseModel):
    """The source prints the number with host and reference swapped.

    A measurement of one material against a source in another one is printed as measured. The
    record of the source matrix is that number with the opposite sign.

    Attributes:
        kind (Literal['sign_reversed']): Tag of the `Origin` union.
        printed (PrintedNumber): The number as the source prints it, in the unit of the record.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["sign_reversed"] = "sign_reversed"
    printed: PrintedNumber


type Origin = Annotated[Printed | Derived | SignReversed, Field(discriminator="kind")]
"""Whether the number stands in the source or follows from numbers that do."""


class ReferenceSource(BaseModel):
    """A publication and what its licence allows.

    Attributes:
        citation (str): Authors, title, series and year.
        url (str): Where the publication can be read.
        licence (str): The licence or the legal status of the publication.
        redistribution (Redistribution): Whether the numbers may be passed on.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    citation: str = Field(min_length=1, max_length=500)
    url: str = Field(min_length=1, max_length=500)
    licence: str = Field(min_length=1, max_length=500)
    redistribution: Redistribution


class ReferenceValue(BaseModel):
    """One published number with everything needed to use it and to cite it.

    Attributes:
        id (str): Unique name of the record.
        version (int): Starts at 1 and rises when the number, its unit or its meaning changes.
        source_class (SourceClass): Whether a national laboratory or other literature gives the
            number. It has no default, so no record gets a class by omission.
        atom (Atom): The nuclide or element.
        quantity (Quantity): What the number measures.
        subject (Subject): What it is about, such as the host matrix.
        value (PrintedNumber): The number; ``str(value)`` gives the digits as printed.
        unit (Unit): Unit of the value and of its sigma.
        uncertainty (ReferenceUncertainty): The sigma, or why there is none.
        conditions (Conditions): The temperature, or that the source states none.
        relative_to (RelativeTo): The material whose value is zero.
        sign_convention (SignConvention): How to read the number and its sign.
        origin (Origin): Printed in the source, derived from other records, or printed with the
            opposite sign.
        source (ReferenceSource): The publication and its licence.
        locator (str): Where in the source the number stands. For a derived value it says where
            the inputs stand and that the result itself is not printed.
        note (str | None): What a user should know beyond the fields.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$", max_length=100)
    version: int = Field(ge=1)
    source_class: SourceClass
    atom: Atom
    quantity: Quantity
    subject: Subject
    value: PrintedNumber
    unit: Unit
    uncertainty: ReferenceUncertainty
    conditions: Conditions
    relative_to: RelativeTo
    sign_convention: SignConvention
    origin: Origin
    source: ReferenceSource
    locator: str = Field(min_length=1, max_length=500)
    note: str | None = Field(default=None, min_length=1, max_length=500)

    @model_validator(mode="after")
    def _reversed_value_is_minus_the_printed_one(self) -> Self:
        """Require a sign-reversed value to be minus the printed number, with the same digits.

        `Decimal.copy_negate` is exact; the unary minus would round a long number.

        Returns:
            Self: The unchanged record.

        Raises:
            ValueError: If it is another number.
        """
        if not isinstance(self.origin, SignReversed):
            return self
        expected = self.origin.printed.copy_negate()
        same_digits = self.value.as_tuple().exponent == expected.as_tuple().exponent
        if self.value != expected or not same_digits:
            message = f"the value {self.value} is not minus the printed {self.origin.printed}"
            raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _sign_fits_the_quantity(self) -> Self:
        """Require the sign convention of the quantity, and a reference exactly where it has one.

        Returns:
            Self: The unchanged record.

        Raises:
            ValueError: If the convention belongs to another quantity, if a shift has no
                reference, or if a splitting has one.
        """
        convention = _CONVENTION[self.quantity]
        if self.sign_convention != convention:
            message = f"{self.quantity} has the sign convention {convention}"
            raise ValueError(message)
        if (self.relative_to != "none") != (convention == "host_minus_reference"):
            needs = "no reference" if self.relative_to != "none" else "a reference"
            message = f"{self.quantity} needs {needs} in relative_to"
            raise ValueError(message)
        return self
