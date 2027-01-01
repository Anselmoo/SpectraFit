r"""The method validation section of a report: calibration, recovery and limits.

`method_validation` turns the measurements of a validation study into the characteristics ICH
Q2(R2) asks for, each with a sigma or the reason there is none. The line and the
limits are those of `spectrafit.assess.series.quantification` with its ``ich`` preset, copied
bit for bit; this module adds the recovery, the repeatability and the sigmas.

With :math:`n` calibration points, :math:`\nu = n - 2`, slope :math:`S`, intercept :math:`a`,
residual SD :math:`s` and mean concentration :math:`\bar c`:

- intercept: :math:`\sigma_a = \sqrt{s^2 / n + \bar c^2 \sigma_S^2}`, the covariance of the line;
- a replicate of response :math:`y` at the known concentration :math:`c` is found as
  :math:`x = (y - a) / S`. The recovery is the mean of :math:`100\,x / c` with the standard
  error of that mean; the repeatability is the relative SD :math:`100\,\mathrm{SD}(x)/\bar x`.
  Replicates that are equal within rounding have an SD of exactly zero, so no sigma;
- a limit :math:`L = k s / S` has the delta-method
  :math:`\sigma_L = L \sqrt{1 / (2\nu) + (\sigma_S / S)^2}`, because :math:`s` and :math:`S` are
  independent for normal noise and :math:`\mathrm{Var}(s) \approx s^2 / (2\nu)`.

A sigma is read with the Student t quantile at its degrees of freedom: :math:`\nu` for the line
and the limits, the replicates less one for a recovery. The 68 % and 95 % intervals of LOD and
LOQ meet the coverage bands 0.64 to 0.73 and 0.93 to 0.97 from 16 degrees of freedom and up to
:math:`\sigma_S / S = 0.05`; outside that range the report carries the warning
``limit_sigma_outside_band``. The standard error of a recovery leaves out the uncertainty of the
line, which all replicates share. The residual SD and the repeatability have no sigma
(``not_estimated``), and the two ends of the range are the concentrations that were set (``fixed``).
"""

import math
from collections.abc import Iterator

import numpy as np
from pydantic import ValidationError

from spectrafit.assess.series.quantification import (
    ROUNDING_FACTOR,
    calibration_curve,
    detection_limits,
    preset_constants,
)
from spectrafit.errors import describe
from spectrafit.prep.units import unit_of
from spectrafit.report.model import (
    LIMIT_SIGMA_MAX_SLOPE_RSD,
    LIMIT_SIGMA_MIN_DOF,
    LIMIT_SIGMA_OUTSIDE_BAND,
    MethodValidation,
    RecoveryLevel,
    ReportError,
    ReportWarning,
    ValidationQuantity,
    ValidationRow,
    ValidationSigmaMethod,
    ValidationStudy,
)
from spectrafit.report.numbers import NoSigma, StatedSigma, format_value, render

_PERCENT = "%"


def _row(  # noqa: PLR0913  # one keyword per field of a row
    quantity: ValidationQuantity,
    value: float,
    sigma: float | NoSigma,
    *,
    unit: str,
    method: ValidationSigmaMethod | None = None,
    name: str | None = None,
) -> ValidationRow:
    """Build one row and its text.

    Args:
        quantity (ValidationQuantity): The characteristic.
        value (float): Its value.
        sigma (float | NoSigma): Its standard uncertainty, or the reason there is none; zero
            becomes the reason ``zero_sigma``.
        unit (str): Unit of value and sigma.
        method (ValidationSigmaMethod | None): How a sigma was obtained.
        name (str | None): The row's name; None for the characteristic itself.

    Returns:
        ValidationRow: The row.
    """
    if isinstance(sigma, NoSigma):
        evidence: StatedSigma | NoSigma = sigma
    else:
        evidence = NoSigma(reason="zero_sigma") if sigma == 0.0 else StatedSigma(value=sigma)
    return ValidationRow(
        name=name or quantity,
        quantity=quantity,
        value=value,
        sigma=evidence,
        sigma_method=method if isinstance(evidence, StatedSigma) else None,
        unit=unit,
        text=render(format_value(value, evidence, unit=unit), "plusminus"),
    )


def _equal_within_rounding(responses: tuple[float, ...], intercept: float) -> bool:
    """Tell whether the replicates of a level differ by no more than rounding.

    The SD of equal floats is not always zero: their mean can be off by one ulp. So the measured
    responses decide, with the bound of `quantification`: a spread of at most `ROUNDING_FACTOR`
    ulps counts as none. The magnitude includes the intercept, because ``y - a`` is rounded at
    the larger of the two.

    Args:
        responses (tuple[float, ...]): The measured replicates.
        intercept (float): The calibration intercept.

    Returns:
        bool: True if the replicates carry no spread.
    """
    low, high = min(responses), max(responses)
    magnitude = max(abs(low), abs(high), abs(intercept))
    return high - low <= ROUNDING_FACTOR * float(np.finfo(np.float64).eps) * magnitude


def _recovery_rows(
    level: RecoveryLevel, slope: float, intercept: float, unit: str
) -> Iterator[ValidationRow]:
    """Give the recovery and the repeatability of one level.

    Args:
        level (RecoveryLevel): The known concentration and its replicates.
        slope (float): The calibration slope.
        intercept (float): The calibration intercept.
        unit (str): The concentration unit, for the row names.

    Yields:
        ValidationRow: The recovery, then the repeatability, both in percent.

    Raises:
        ReportError: If the mean concentration found is not positive, so it has no relative SD.
    """
    found = (np.asarray(level.responses, dtype=np.float64) - intercept) / slope
    mean = float(found.mean())
    equal = _equal_within_rounding(level.responses, intercept)
    spread = 0.0 if equal else float(found.std(ddof=1))
    at = f"at {level.concentration!r} {unit}"
    if not mean > 0.0:
        problem = f"the mean concentration found {at} is {mean!r}, so it has no relative SD"
        raise ReportError(problem, "take recovery levels well above the detection limit")
    scale = 100.0 / level.concentration
    yield _row(
        "recovery",
        mean * scale,
        spread / math.sqrt(found.size) * scale,
        unit=_PERCENT,
        method="replicate_standard_error",
        name=f"recovery {at}",
    )
    yield _row(
        "repeatability",
        100.0 * spread / mean,
        NoSigma(reason="not_estimated"),
        unit=_PERCENT,
        name=f"repeatability {at}",
    )


def _rows(study: ValidationStudy) -> Iterator[ValidationRow]:
    """Give every characteristic of a study, in the order of the report.

    Args:
        study (ValidationStudy): The measurements.

    Yields:
        ValidationRow: Linearity, range, accuracy and repeatability per level, then the limits.
    """
    c, y = study.concentrations, study.responses
    lod, loq, _ = detection_limits(c, y, preset="ich")
    slope, intercept, slope_sigma, s_res = calibration_curve(c, y)
    unit, response_unit = study.concentration_unit, study.response_unit
    per_unit = unit_of("value_per_axis", axis_unit=unit, value_unit=response_unit)
    intercept_sigma = math.hypot(s_res / math.sqrt(len(c)), float(np.mean(c)) * slope_sigma)
    yield _row("slope", slope, slope_sigma, unit=per_unit, method="calibration_covariance")
    yield _row(
        "intercept", intercept, intercept_sigma, unit=response_unit, method="calibration_covariance"
    )
    yield _row("residual_sd", s_res, NoSigma(reason="not_estimated"), unit=response_unit)
    yield _row("range_low", min(c), NoSigma(reason="fixed"), unit=unit)
    yield _row("range_high", max(c), NoSigma(reason="fixed"), unit=unit)
    for level in study.recovery:
        yield from _recovery_rows(level, slope, intercept, unit)
    relative = math.hypot(1.0 / math.sqrt(2.0 * (len(c) - 2)), slope_sigma / slope)
    yield _row("lod", lod, lod * relative, unit=unit, method="delta_method")
    yield _row("loq", loq, loq * relative, unit=unit, method="delta_method")


def method_validation(study: ValidationStudy) -> MethodValidation:
    """Compute the method validation of a study.

    Args:
        study (ValidationStudy): The calibration and recovery measurements.

    Returns:
        MethodValidation: Every characteristic with its sigma or the reason there is none, the
            guideline, the constants of the limits and the study itself.

    Raises:
        CalibrationError: If the calibration gives no rising line with residual scatter.
        ReportError: If a recovery level was found at zero or below, or a number overflows.

    Examples:
        >>> study = ValidationStudy(
        ...     concentrations=(1.0, 2.0, 3.0, 4.0),
        ...     responses=(2.1, 3.9, 6.1, 7.9),
        ...     recovery=tuple(
        ...         RecoveryLevel(concentration=c, responses=(2 * c, 2 * c + 0.1))
        ...         for c in (1.5, 2.5, 3.5)
        ...     ),
        ...     concentration_unit="mg/L",
        ...     response_unit="counts",
        ... )
        >>> validation = method_validation(study)
        >>> validation.guideline, validation.rows[0].text
        ('ICH Q2(R2)', '1.960 ± 0.057 counts/(mg/L)')
    """  # noqa: DOC502  # CalibrationError is raised by detection_limits
    try:
        rows = tuple(_rows(study))
        slope, _, slope_sigma, _ = calibration_curve(study.concentrations, study.responses)
        return MethodValidation(
            limits=preset_constants("ich"),
            dof=len(study.concentrations) - 2,
            slope_rsd=slope_sigma / slope,
            rows=rows,
            study=study,
        )
    except ValidationError as error:
        problem = f"the validation study gives a number that cannot be shown: {describe(error)}"
        raise ReportError(problem, "give the measurements in larger or smaller units") from error


def validation_warnings(validation: MethodValidation | None) -> tuple[ReportWarning, ...]:
    """Warn where the sigma of LOD and LOQ is outside the range its coverage was tested for.

    Args:
        validation (MethodValidation | None): The section, if the report has one.

    Returns:
        tuple[ReportWarning, ...]: One warning of kind ``limit_sigma_outside_band``, or none.
    """
    if validation is None or validation.limit_sigma_in_band:
        return ()
    message = (
        f"the sigma of LOD and LOQ is approximate: the calibration has {validation.dof} degrees of "
        f"freedom and a relative slope sigma of {validation.slope_rsd!r}; the 95 % coverage was "
        f"tested from {LIMIT_SIGMA_MIN_DOF} degrees of freedom and up to "
        f"{LIMIT_SIGMA_MAX_SLOPE_RSD}; add calibration points or widen the range"
    )
    return (ReportWarning(kind=LIMIT_SIGMA_OUTSIDE_BAND, message=message),)
