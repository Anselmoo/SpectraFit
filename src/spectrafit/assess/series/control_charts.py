"""Control charts: one scalar result followed over an ordered group key.

`control_chart` takes one row per group: the value x_g, its standard error sigma_g and the metadata
that holds the group key. It sorts the rows by that key and judges them in two ways.

- Against a declared reference x_ref: the deviate z_g = (x_g - x_ref) / sigma_g signals beyond
  +-3 (the rule set ``three_sigma``), and chi^2 = sum z_g^2 with one degree of freedom per group
  tests whether the groups agree with the reference within their errors. The reference is declared,
  not estimated: a mean of the same groups would cost a degree of freedom that is not subtracted.
- Against their own scatter, once 20 groups exist: the individuals and moving-range (I-MR) limits
  of the first groups, the baseline. The baseline is frozen, so a later group never moves them.

`signal_rate` derives the false-alarm and detection rates from the limit of the rule set; no rate
is written down anywhere. `beamtime_chart` is the preset for a reference quantity measured once per
X-ray beamtime; it is `control_chart` with the group key ``beamtime``.

Nothing is warned about by printing: each chart carries typed warnings. Nothing here is a step.

References: W. A. Shewhart, Economic Control of Quality of Manufactured Product (1931);
L. S. Nelson, "Control Charts for Individual Measurements", J. Qual. Technol. 14(3) (1982) 172-173,
doi:10.1080/00224065.1982.11978811; M. G. Cox, "The evaluation of key comparison data", Metrologia
39 (2002) 589-595, doi:10.1088/0026-1394/39/6/10.
"""

import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from itertools import pairwise
from types import MappingProxyType
from typing import ClassVar, Final, Literal, Never

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, StrictStr

from spectrafit.assess.series._matrix import SeriesError
from spectrafit.fitting.autocorrelation import chi2_tail, ljung_box
from spectrafit.project.metadata import Metadata

type GroupKey = StrictStr | StrictInt | StrictFloat
"""The value of the group key; every key of one chart is text, or every key is a number."""

type RuleSet = Literal["three_sigma"]
"""A named rule that says when a deviate signals."""

type ChartSignal = Literal["three_sigma", "individuals_limits", "moving_range_limit"]
"""The limit a group lies beyond."""

type ChartWarningKind = Literal[
    "too_few_groups",
    "unusable_sigma",
    "sigma_underestimated",
    "autocorrelated_baseline",
    "constant_baseline",
]
"""What makes a chart less trustworthy than it looks."""

RULE_LIMITS: Final[Mapping[RuleSet, float]] = MappingProxyType({"three_sigma": 3.0})
"""The limit on ``|z|`` of each rule set; the chart and `signal_rate` both read it here."""

MIN_GROUPS: Final = 5
"""Below this many groups with a usable sigma the chart warns ``too_few_groups``."""

MIN_BASELINE: Final = 20
"""Fewest groups of an I-MR baseline, and its default size."""

INDIVIDUALS_FACTOR: Final = 2.66
"""Half-width of the individuals limits in mean moving ranges: 3 / d2 with d2 = 1.128."""

MOVING_RANGE_FACTOR: Final = 3.267
"""Upper limit of a moving range in mean moving ranges: the constant D4 for two values."""

CONSISTENCY_LEVEL: Final = 0.05
"""The groups are inconsistent with the reference below this p-value (the level of Cox 2002)."""

MAX_REDUCED_CHI2: Final = 3.0
"""Above this chi^2 per degree of freedom the chart warns ``sigma_underestimated``."""

MAX_LAG1: Final = 0.5
"""Above this ``|r_1|`` of the baseline the chart warns ``autocorrelated_baseline``."""

_ROUNDING: Final = 64.0 * 2.0**-52
"""A baseline whose spread is at most this share of its largest magnitude counts as constant."""

_DIGITS: Final = re.compile(r"[0-9]+")

_PAD: Final = "pad the numbers in the keys with zeros to one length, or use number keys"
"""What to do about text keys whose numbers have no safe order."""

_SIGNS: Final = str.maketrans(
    dict.fromkeys("\u00ad\u02d7\u2043\u207b\u208b\u2212\u2796", "-")
    | dict.fromkeys("\u207a\u208a\u2795\ufe62\uff0b", "+")
)
"""Minus and plus signs that Unicode does not class as dashes, with their ASCII sign."""

_SIGN_OR_EXPONENT: Final = re.compile(
    r"(?<![^\W_])(?:[+\-][\W_]*|\.)[0-9]|[0-9]\.?\s*[eEdD]\s*[+\-]?\s*[0-9]"
)
"""A plus, minus or decimal point that leads a number, or an exponent (``D`` as Fortran writes it).

A mark directly after a letter or digit only separates: the hyphens of ``bt-01`` and ``2026-03``."""

_MINUS: Final = re.compile(r"[\u207b\u208b\u2212\u2796][\W_]*[0-9]")
"""A true minus sign before a number: unlike a hyphen, it is a sign behind a letter too."""

_OFFSET: Final = re.compile(r"\+[0-9:]*$")
"""A plus sign and what follows it up to a number, as in ``+05:`` before the minutes."""

_LARGEST_FIRST: Final = (
    re.compile(r"(?<![0-9])(?<![0-9][.,])[0-9]+[.,][0-9]+(?!\.|[\W_]*[0-9])"),
    re.compile(
        r"(?<![0-9])(?:[0-9]{4}(?:(?P<sep>[-/._])[0-9]{2}(?:(?P=sep)[0-9]{2})?"
        r"|-[0-9]{3}|-?W[0-9]{2}(?:-[0-9])?)|(?:19|20)[0-9]{2}[01][0-9][0-3][0-9])"
        r"(?:[T _][0-9]+(?::[0-9]{2}){0,2}(?:[.,][0-9]+)?|-[0-9]+(?![0-9:]))?(?![0-9])"
    ),
    re.compile(r"(?<![0-9:])[0-9]+(?::[0-9]{2}){1,2}(?:[.,][0-9]+)?(?![0-9:])"),
    re.compile(r"[0-9]+(?:[^0-9]*[A-Za-z][-_]?[0-9]+)+"),
)
"""Forms in which several numbers read from the largest unit to the smallest.

In this order: a decimal number with no point or number directly behind it; a date with the year
first (month and day, day of the year, or ISO week), with a time or a run number behind it; a clock
time; and numbers of which every later one has a Latin letter before it, such as ``s01-r02``. A form
is recognised by its look: a ratio ``02:10`` passes as a clock time."""

_FROZEN: Final = ConfigDict(frozen=True, extra="forbid")


class ChartRow(BaseModel):
    """One group of a control chart as measured.

    Attributes:
        value (float): The scalar result x_g, finite.
        sigma (float | None): Its standard error in the same unit; None where there is none. A
            sigma that is not a positive finite number is accepted here and warned about.
        metadata (Metadata): The metadata of the measurement, which holds the group key.
    """

    model_config = _FROZEN

    value: float = Field(allow_inf_nan=False)
    sigma: float | None
    metadata: Metadata


class ChartPoint(BaseModel):
    """One group of a control chart as judged.

    Attributes:
        key (GroupKey): The group key.
        value (float): The scalar result x_g.
        sigma (float | None): Its standard error; None where it is missing or unusable, and then
            ``z``, ``lower`` and ``upper`` are None too.
        z (float | None): The standardised deviate (x_g - x_ref) / sigma_g.
        lower (float | None): x_ref minus the rule's limit times sigma_g.
        upper (float | None): x_ref plus the rule's limit times sigma_g.
        moving_range (float | None): ``|x_g - x_{g-1}|``; None for the first group.
        signals (tuple[ChartSignal, ...]): The limits the group lies beyond. A constant baseline
            has no width to lie beyond, so its limits never signal.
    """

    model_config = _FROZEN

    key: GroupKey
    value: float
    sigma: float | None
    z: float | None
    lower: float | None
    upper: float | None
    moving_range: float | None
    signals: tuple[ChartSignal, ...]


class ConsistencyTest(BaseModel):
    """The chi-squared test that the groups agree with the reference within their sigmas.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        statistic (float): chi^2 = sum z_g^2 over the groups with a usable sigma.
        dof (int): The number of those groups; the declared reference costs none.
        p_value (float): The chance of a chi^2 at least this large if the groups are in control.
        consistent (bool): Whether the p-value is at least `CONSISTENCY_LEVEL`.
    """

    METHOD_ID: ClassVar[str] = "chi-squared-group-consistency"

    model_config = _FROZEN

    statistic: float
    dof: int = Field(ge=1)
    p_value: float
    consistent: bool


class IndividualsLimits(BaseModel):
    """The individuals and moving-range limits of a frozen baseline.

    Attributes:
        METHOD_ID (ClassVar[str]): The method id.
        baseline (tuple[GroupKey, ...]): The keys of the baseline, the first groups in order.
        centre (float): The mean of the baseline values.
        mean_moving_range (float): The mean of ``|x_g - x_{g-1}|`` inside the baseline.
        lower (float): centre - 2.66 * mean moving range.
        upper (float): centre + 2.66 * mean moving range.
        moving_range_upper (float): 3.267 * mean moving range.
        lag1 (float | None): The lag-1 autocorrelation of the baseline values; None for a
            constant baseline.
    """

    METHOD_ID: ClassVar[str] = "individuals-moving-range-limits"

    model_config = _FROZEN

    baseline: tuple[GroupKey, ...]
    centre: float
    mean_moving_range: float
    lower: float
    upper: float
    moving_range_upper: float
    lag1: float | None


class NoIndividualsLimits(BaseModel):
    """Why a chart has no individuals and moving-range limits.

    Attributes:
        reason (Literal['baseline_too_short']): There are fewer groups than the baseline needs.
        groups (int): The groups there are.
        needed (int): The groups the baseline needs.
    """

    model_config = _FROZEN

    reason: Literal["baseline_too_short"]
    groups: int
    needed: int


class ChartWarning(BaseModel):
    """A warning about a control chart.

    Attributes:
        kind (ChartWarningKind): Which condition holds.
        message (str): One English sentence for the report.
        groups (tuple[GroupKey, ...]): The groups it names; empty where it concerns the chart.
    """

    model_config = _FROZEN

    kind: ChartWarningKind
    message: str = Field(min_length=1)
    groups: tuple[GroupKey, ...] = ()


class ControlChart(BaseModel):
    """A control chart: the judged groups in order, the two tests and the warnings.

    Attributes:
        group_by (str): The metadata key that names and orders the groups.
        reference (float): The declared reference value x_ref.
        rule_set (RuleSet): The rule the deviates were judged by.
        limit (float): The rule's limit on ``|z|``.
        points (tuple[ChartPoint, ...]): The groups, sorted by key.
        consistency (ConsistencyTest | None): The test against the reference; None where no group
            has a usable sigma.
        individuals (IndividualsLimits | NoIndividualsLimits): The I-MR limits, or why there are
            none.
        warnings (tuple[ChartWarning, ...]): At most one per kind.
    """

    model_config = _FROZEN

    group_by: str
    reference: float
    rule_set: RuleSet
    limit: float
    points: tuple[ChartPoint, ...]
    consistency: ConsistencyTest | None
    individuals: IndividualsLimits | NoIndividualsLimits
    warnings: tuple[ChartWarning, ...]


def control_chart(
    rows: Sequence[ChartRow],
    reference: float,
    /,
    *,
    group_by: str,
    baseline_groups: int = MIN_BASELINE,
) -> ControlChart:
    """Chart a scalar result over the ordered groups of a metadata key.

    The order of the rows does not matter. Numbers sort by size, so all keys need one unit. Text
    sorts by character. Text keys with digits are accepted only if that is safe: all have the same
    shape, which means digits at the same places and the same text between them, and no number is
    written with a sign or an exponent such as ``1e3``. If more than one number differs between the
    keys, these must also read from the largest unit to the smallest: a date with the year first, a
    clock time, a decimal number, or numbers behind letters, such as ``s01-r02``. So ``bt-01`` with
    ``bt-02`` and ISO dates of one form sort, while ``bt-2`` with ``bt-10``, ``90 s`` with ``2
    min``, ``1e3`` and ``15.03.2026`` with ``02.04.2026`` raise. A hyphen directly after a letter or
    digit separates; any other hyphen or dash, every minus sign U+2212, and a plus before a number
    are signs. An offset such as ``+01:00`` passes only if all keys share it.

    Some wrong orders cannot be seen in the text. Names without digits sort by alphabet: ``Apr``
    before ``Mar``. A day and month, or a month and year, that look like a decimal number sort as
    one: ``15.03`` and ``02.04``, ``03.2026`` and ``11.2025``. Numbers behind letters count from the
    left: ``Q4Y2025`` sorts after ``Q1Y2026``. One run of digits is one number, so the day-first
    dates ``01012026`` and ``31122025`` sort wrongly. Fractions and ratios sort by their digits:
    ``1/16`` before ``1/32``, ``02:10`` before ``03:20``. Of ``01:00 PM`` and ``12:00 PM``, noon
    sorts last.

    Args:
        rows (Sequence[ChartRow]): One row per group, at least one.
        reference (float): The declared reference value x_ref, finite, in the unit of the values.
        group_by (str): The metadata key that names and orders the groups.
        baseline_groups (int): How many of the first groups form the I-MR baseline, at least 20.

    Returns:
        ControlChart: The judged groups, both tests and the warnings.

    Raises:
        SeriesError: No rows, a group key that is missing, repeated, in another unit than the
            rest or without a safe order, a reference that is not finite, a baseline below 20
            groups, or numbers too large to judge.
    """  # the key errors are raised by _ordered
    if not math.isfinite(reference):
        problem = f"the reference value is {reference!r}, not a finite number"
        raise SeriesError(problem, "declare the reference value in the unit of the results")
    if baseline_groups < MIN_BASELINE:
        problem = f"a baseline of {baseline_groups} groups is below the minimum of {MIN_BASELINE}"
        raise SeriesError(problem, f"ask for at least {MIN_BASELINE} baseline groups")
    ordered = _ordered(rows, group_by)
    individuals = _individuals(ordered, baseline_groups)
    limit = RULE_LIMITS["three_sigma"]
    points = _points(ordered, reference, limit, individuals)
    consistency = _consistency(points)
    return ControlChart(
        group_by=group_by,
        reference=reference,
        rule_set="three_sigma",
        limit=limit,
        points=points,
        consistency=consistency,
        individuals=individuals,
        warnings=(*_sigma_warnings(points, consistency), *_baseline_warnings(individuals)),
    )


def beamtime_chart(rows: Sequence[ChartRow], reference: float, /) -> ControlChart:
    """Chart a reference quantity measured once per beamtime, such as the edge of a foil.

    This is the beamtime preset: `control_chart` with the group key ``beamtime``. A text key
    sorts by character, so write a date as ``2026-03``; ``15.03.2026`` is refused next to a day
    of another month, and the wrong order of ``03.2026`` or ``15.03`` is not noticed.

    Args:
        rows (Sequence[ChartRow]): One row per beamtime.
        reference (float): The accepted value of the reference quantity.

    Returns:
        ControlChart: What `control_chart` gives with ``group_by="beamtime"``.
    """
    return control_chart(rows, reference, group_by="beamtime")


def signal_rate(shift: float, points: int, rule_set: RuleSet = "three_sigma") -> float:
    """Derive how often a rule set signals at least once within some independent points.

    With the rule's limit k and a step of delta sigma, 1 - (Phi(k - delta) - Phi(-k - delta))^n.
    A shift of 0 gives the false-alarm rate, any other the detection rate. It holds for normal
    errors with a correct sigma and the limits about the reference, not for the I-MR limits, which
    are estimated from their baseline.

    Args:
        shift (float): The step delta in units of sigma, finite.
        points (int): The number n of points after the step, at least one.
        rule_set (RuleSet): The rule.

    Returns:
        float: The rate, between 0 and 1.

    Raises:
        SeriesError: A shift that is not finite, or fewer than one point.

    Examples:
        >>> round(signal_rate(0.0, 1), 5)
        0.0027
        >>> round(signal_rate(2.0, 5), 3)
        0.578
    """
    if not math.isfinite(shift):
        problem = f"the shift is {shift!r}, not a finite number"
        raise SeriesError(problem, "give the step in units of sigma")
    if points < 1:
        problem = f"the rate within {points} points is not defined"
        raise SeriesError(problem, "ask for at least one point")
    limit = RULE_LIMITS[rule_set]
    root2 = math.sqrt(2.0)
    beyond = 0.5 * (math.erfc((limit - shift) / root2) + math.erfc((limit + shift) / root2))
    if beyond >= 1.0:
        return 1.0
    return -math.expm1(points * math.log1p(-beyond))


def _ordered(rows: Sequence[ChartRow], group_by: str) -> tuple[tuple[GroupKey, ChartRow], ...]:
    """Sort the rows by their group key, or refuse keys without one safe order.

    Text keys count as one key written twice if they differ only in how a dash is typed, in
    zero-width characters or in the blanks around the text.

    Args:
        rows (Sequence[ChartRow]): The rows in any order.
        group_by (str): The metadata key.

    Returns:
        tuple[tuple[GroupKey, ChartRow], ...]: Key and row, sorted by key.

    Raises:
        SeriesError: No rows, or a key that is missing, a boolean, repeated, in another unit than
            the rest, mixed text and number, or text without a safe order.
    """
    if not rows:
        problem = "a control chart needs at least one group, got none"
        raise SeriesError(problem, "pass one row per group")
    texts: list[tuple[str, ChartRow]] = []
    numbers: list[tuple[int | float, ChartRow]] = []
    units: set[str | None] = set()
    for row in rows:
        item = row.metadata.get(group_by)
        if item is None or isinstance(item.value, bool):
            problem = f"a row has no text or number under the metadata key {group_by!r}"
            raise SeriesError(problem, "give every row one group key, a text or a number")
        units.add(item.unit)
        if isinstance(item.value, str):
            texts.append((item.value, row))
        else:
            numbers.append((item.value, row))
    _require_one_unit(units, group_by)
    if texts and numbers:
        problem = f"the group keys under {group_by!r} mix text and numbers, which have no order"
        raise SeriesError(problem, "write every group key as text, or every one as a number")
    distinct = len({_plain(key) for key, _ in texts}) + len({key for key, _ in numbers})
    if distinct != len(rows):
        problem = f"{len(rows)} rows hold only {distinct} distinct keys under {group_by!r}"
        raise SeriesError(problem, "combine the rows of one group, and write its key in one form")
    _require_safe_text([key for key, _ in texts], group_by)
    texts.sort(key=lambda pair: pair[0])
    numbers.sort(key=lambda pair: pair[0])
    return (*texts, *numbers)


def _require_one_unit(units: set[str | None], group_by: str) -> None:
    """Refuse group keys in different units: their bare numbers have no common order.

    Nothing is converted, and a key without a unit next to one with a unit is refused too.

    Args:
        units (set[str | None]): The units found; None stands for a key without one.
        group_by (str): The metadata key.

    Raises:
        SeriesError: More than one unit.
    """
    if len(units) > 1:
        named = ", ".join(sorted("none" if unit is None else repr(unit) for unit in units))
        problem = f"the group keys under {group_by!r} have different units: {named}"
        raise SeriesError(problem, "give every group key in the same unit")


def _require_safe_text(keys: Sequence[str], group_by: str) -> None:
    """Refuse text keys whose order by character may differ from the order they mean.

    Keys without any digit are names, refused only if blanks, invisible characters or typographic
    dashes change their order. Keys with digits need one shape, numbers without a sign or an
    exponent, and a safe order of the numbers that differ (`_require_largest_first`). A single key
    is checked for signs and exponents too, so that a chart does not break when its second group
    arrives.

    Args:
        keys (Sequence[str]): The distinct text keys; empty for a chart with number keys.
        group_by (str): The metadata key.

    Raises:
        SeriesError: Keys without a safe order.
    """
    plain = [_plain(key) for key in keys]
    foreign = next((key for key in keys if any(map(_is_foreign_digit, key))), None)
    if foreign is not None:
        problem = f"text keys under {group_by!r} hold digits other than 0 to 9, such as {foreign!r}"
        raise SeriesError(problem, f"write them with the digits 0 to 9; {_PAD}")
    if not any(_DIGITS.search(key) for key in keys):
        if sorted(keys) != sorted(keys, key=_plain):
            problem = (
                f"blanks, invisible characters or typographic dashes change the order of the "
                f"text keys under {group_by!r}"
            )
            raise SeriesError(
                problem, "remove the blanks and invisible characters, and write a dash as -"
            )
        return
    pairs = zip(keys, plain, strict=True)
    signed = next(
        (key for raw, key in pairs if _MINUS.search(raw) or _SIGN_OR_EXPONENT.search(key)), None
    )
    if signed is not None:
        _refuse_sign(signed, group_by)
    shape = re.sub(r"[0-9]", "0", keys[0])
    other = next((key for key in keys if re.sub(r"[0-9]", "0", key) != shape), None)
    if other is not None:
        problem = (
            f"the text keys {keys[0]!r} and {other!r} under {group_by!r} do not have the same "
            "shape: digits at the same places and the same text between them"
        )
        raise SeriesError(problem, f"write every key in one form; {_PAD}")
    _require_largest_first(plain, group_by)


def _require_largest_first(keys: Sequence[str], group_by: str) -> None:
    """Refuse keys of one shape in which a number that counts less stands further left.

    One differing number of one length always sorts by size. Several do only where one form of
    `_LARGEST_FIRST` covers all of them. The hours and minutes behind a plus must not differ: with
    the later offset ``+02:00`` the same clock time is earlier.

    Args:
        keys (Sequence[str]): The plain text keys, all of one shape.
        group_by (str): The metadata key.

    Raises:
        SeriesError: Several numbers differ in no known order, or a number behind a plus differs.
    """
    first = keys[0]
    differing = [
        run.span()
        for run in _DIGITS.finditer(first)
        if len({key[run.start() : run.end()] for key in keys}) > 1
    ]
    if not differing:
        return
    start, end = differing[0][0], differing[-1][1]
    covered = any(
        match.start() <= start and end <= match.end()
        for form in _LARGEST_FIRST
        for match in form.finditer(first)
    )
    if len(differing) > 1 and not covered:
        other = next(key for key in keys if key[start:end] != first[start:end])
        problem = (
            f"the text keys under {group_by!r} differ in several numbers, such as {first!r} and "
            f"{other!r}, and it is not known which number counts first"
        )
        raise SeriesError(problem, f"write dates as 2026-03-15 and times in one zone; {_PAD}")
    if any(_OFFSET.search(first[:begin]) for begin, _ in differing):
        _refuse_sign(first, group_by)


def _refuse_sign(key: str, group_by: str) -> Never:
    """Refuse a text key with a signed or exponent number, which does not sort by size.

    Args:
        key (str): The plain text key.
        group_by (str): The metadata key.

    Raises:
        SeriesError: Always.
    """
    problem = (
        f"text keys under {group_by!r} hold a number with a sign, a bare decimal point or an "
        f"exponent, such as {key!r}, and do not sort by size"
    )
    raise SeriesError(problem, f"write the numbers without them; {_PAD}")


def _is_foreign_digit(char: str) -> bool:
    """Tell whether a character is a number in Unicode, but not one of the digits 0 to 9.

    Full-width and Arabic digits, superscripts, fractions and Roman numeral signs are; Chinese
    numerals are letters in Unicode and are not.

    Args:
        char (str): One character.

    Returns:
        bool: True for a digit that `_DIGITS` does not find.
    """
    return not char.isascii() and unicodedata.category(char).startswith("N")


def _plain(key: str) -> str:
    """Write a text key as it looks, so that a hidden or typographic sign is found.

    Every dash or minus becomes ``-`` and every plus ``+``. Format characters, which have no width,
    and the blanks around the text are dropped. The soft hyphen is a format character, but counts as
    a minus because it may be shown as one. This form serves to find signs and keys written twice;
    the keys are sorted and charted as they were given.

    Args:
        key (str): The text key.

    Returns:
        str: The plain text.
    """
    shown = [char for char in key.translate(_SIGNS) if unicodedata.category(char) != "Cf"]
    return "".join("-" if unicodedata.category(char) == "Pd" else char for char in shown).strip()


def _individuals(
    ordered: Sequence[tuple[GroupKey, ChartRow]], needed: int
) -> IndividualsLimits | NoIndividualsLimits:
    """Compute the I-MR limits of the first groups, once there are enough.

    Args:
        ordered (Sequence[tuple[GroupKey, ChartRow]]): The sorted groups.
        needed (int): The size of the baseline.

    Returns:
        IndividualsLimits | NoIndividualsLimits: The limits, or the typed reason for none.

    Raises:
        SeriesError: Values so large that a limit overflows.
    """  # noqa: DOC502  # raised by _require_finite
    if len(ordered) < needed:
        return NoIndividualsLimits(reason="baseline_too_short", groups=len(ordered), needed=needed)
    values = [row.value for _, row in ordered[:needed]]
    centre = sum(values) / needed
    mean_range = sum(abs(after - before) for before, after in pairwise(values)) / (needed - 1)
    half_width = INDIVIDUALS_FACTOR * mean_range
    upper_range = MOVING_RANGE_FACTOR * mean_range
    _require_finite((centre - half_width, centre + half_width, upper_range))
    return IndividualsLimits(
        baseline=tuple(key for key, _ in ordered[:needed]),
        centre=centre,
        mean_moving_range=mean_range,
        lower=centre - half_width,
        upper=centre + half_width,
        moving_range_upper=upper_range,
        lag1=_lag1(values, centre),
    )


def _lag1(values: Sequence[float], centre: float) -> float | None:
    """Compute the lag-1 autocorrelation, scaled first so that no square underflows.

    Args:
        values (Sequence[float]): The baseline values in order.
        centre (float): Their mean.

    Returns:
        float | None: The autocorrelation; None for values that are constant within rounding.
    """
    if max(values) - min(values) <= _ROUNDING * max(abs(value) for value in values):
        return None
    scale = max(abs(value - centre) for value in values)
    return ljung_box([(value - centre) / scale for value in values], 1).lag1


def _points(
    ordered: Sequence[tuple[GroupKey, ChartRow]],
    reference: float,
    limit: float,
    individuals: IndividualsLimits | NoIndividualsLimits,
) -> tuple[ChartPoint, ...]:
    """Judge each group against the reference and against the I-MR limits.

    Args:
        ordered (Sequence[tuple[GroupKey, ChartRow]]): The sorted groups.
        reference (float): The reference value.
        limit (float): The rule's limit on ``|z|``.
        individuals (IndividualsLimits | NoIndividualsLimits): The I-MR limits, if any.

    Returns:
        tuple[ChartPoint, ...]: The judged groups in order.

    Raises:
        SeriesError: Values so large, or sigmas so small, that a number overflows.
    """  # noqa: DOC502  # raised by _require_finite
    points: list[ChartPoint] = []
    previous: float | None = None
    for key, row in ordered:
        sigma = row.sigma if _usable(row.sigma) else None
        z = None if sigma is None else (row.value - reference) / sigma
        lower = None if sigma is None else reference - limit * sigma
        upper = None if sigma is None else reference + limit * sigma
        moving_range = None if previous is None else abs(row.value - previous)
        _require_finite((z, lower, upper, moving_range))
        signals: list[ChartSignal] = []
        if z is not None and abs(z) > limit:
            signals.append("three_sigma")
        if isinstance(individuals, IndividualsLimits) and individuals.lag1 is not None:
            if not individuals.lower <= row.value <= individuals.upper:
                signals.append("individuals_limits")
            if moving_range is not None and moving_range > individuals.moving_range_upper:
                signals.append("moving_range_limit")
        points.append(
            ChartPoint(
                key=key,
                value=row.value,
                sigma=sigma,
                z=z,
                lower=lower,
                upper=upper,
                moving_range=moving_range,
                signals=tuple(signals),
            )
        )
        previous = row.value
    return tuple(points)


def _usable(sigma: float | None) -> bool:
    """Tell whether a sigma is a positive finite number.

    Args:
        sigma (float | None): The sigma as given.

    Returns:
        bool: False for None, NaN, an infinity, zero or a negative number.
    """
    return sigma is not None and math.isfinite(sigma) and sigma > 0.0


def _require_finite(numbers: Sequence[float | None]) -> None:
    """Refuse a chart in which a derived number overflowed.

    Args:
        numbers (Sequence[float | None]): The derived numbers; None is skipped.

    Raises:
        SeriesError: If one is infinite or not a number.
    """
    if not all(number is None or math.isfinite(number) for number in numbers):
        problem = "the values and sigmas differ by too many orders of magnitude to be judged"
        raise SeriesError(problem, "check the values, or give them in a larger unit")


def _consistency(points: Sequence[ChartPoint]) -> ConsistencyTest | None:
    """Test whether the groups agree with the reference within their sigmas.

    Args:
        points (Sequence[ChartPoint]): The judged groups.

    Returns:
        ConsistencyTest | None: The test; None where no group has a usable sigma.

    Raises:
        SeriesError: Deviates so large that their squares overflow.
    """  # noqa: DOC502  # raised by _require_finite
    deviates = [point.z for point in points if point.z is not None]
    if not deviates:
        return None
    statistic = sum(z * z for z in deviates)
    _require_finite((statistic,))
    p_value = chi2_tail(statistic, len(deviates))
    return ConsistencyTest(
        statistic=statistic,
        dof=len(deviates),
        p_value=p_value,
        consistent=p_value >= CONSISTENCY_LEVEL,
    )


def _sigma_warnings(
    points: Sequence[ChartPoint], consistency: ConsistencyTest | None
) -> tuple[ChartWarning, ...]:
    """Collect the warnings about the judgement against the reference.

    Args:
        points (Sequence[ChartPoint]): The judged groups.
        consistency (ConsistencyTest | None): The test over the groups with a usable sigma.

    Returns:
        tuple[ChartWarning, ...]: ``too_few_groups``, ``unusable_sigma`` and
            ``sigma_underestimated``, each where it holds.
    """
    warnings: list[ChartWarning] = []
    judged = 0 if consistency is None else consistency.dof
    if judged < MIN_GROUPS:
        message = (
            f"Groups with a usable sigma: {judged}; below {MIN_GROUPS} the chart and its "
            "consistency test say little."
        )
        warnings.append(ChartWarning(kind="too_few_groups", message=message))
    left_out = tuple(point.key for point in points if point.sigma is None)
    if left_out:
        message = (
            f"Groups with a missing or non-positive sigma: {len(left_out)}; they are not judged "
            "against the reference."
        )
        warnings.append(ChartWarning(kind="unusable_sigma", message=message, groups=left_out))
    if consistency is not None and consistency.statistic / consistency.dof > MAX_REDUCED_CHI2:
        message = (
            f"chi^2 per degree of freedom is {consistency.statistic / consistency.dof:.3g}, above "
            f"{MAX_REDUCED_CHI2:g}: the sigmas are too small, or the results are off the reference."
        )
        warnings.append(ChartWarning(kind="sigma_underestimated", message=message))
    return tuple(warnings)


def _baseline_warnings(
    individuals: IndividualsLimits | NoIndividualsLimits,
) -> tuple[ChartWarning, ...]:
    """Collect the warnings about the I-MR baseline.

    Args:
        individuals (IndividualsLimits | NoIndividualsLimits): The I-MR limits, if any.

    Returns:
        tuple[ChartWarning, ...]: ``constant_baseline`` or ``autocorrelated_baseline``, or none.
    """
    if isinstance(individuals, NoIndividualsLimits):
        return ()
    if individuals.lag1 is None:
        message = (
            "The baseline values are all the same, so the individuals limits have no width and no "
            "group is judged against them."
        )
        return (ChartWarning(kind="constant_baseline", message=message),)
    if abs(individuals.lag1) > MAX_LAG1:
        message = (
            f"Neighbouring baseline groups are correlated (lag-1 {individuals.lag1:.2f}), so the "
            "moving range misstates the scatter and the individuals limits are unreliable."
        )
        return (ChartWarning(kind="autocorrelated_baseline", message=message),)
    return ()
