"""Quantification: the calibration line and LOD/LOQ in one form, L = k * sigma / S.

`calibration_curve` fits the ordinary least-squares line y = a + S * c with centred sums and
returns the slope S, the intercept a, the standard deviation of the slope
sigma(S) = s_res / sqrt(sum (c - cbar)^2) and the residual standard deviation s_res with n - 2
degrees of freedom. `detection_limits` turns a calibration series into the detection limit, the
quantification limit and, for the `currie` preset only, the critical level, each through the one
function `limit(k, sigma, slope)`.

The presets are data (`LimitConstants`), never a second implementation:

- ``ich``, the default: k_D = 3.3 and k_Q = 10 exactly (ICH Q2(R2)); alpha = beta = 0.05 are
  implied by the Currie equivalence, not chosen.
- ``currie``: k_C = z(1 - alpha), k_D = z(1 - alpha) + z(1 - beta) and k_Q = 10, with alpha and
  beta explicit (0.05 each by default, so k_D = 2 z(0.95), about 3.28971).

sigma is the residual standard deviation of the line by default (``residual_sd``) or a sigma the
caller takes from the declared noise model (``noise_model``). `QuantificationSpec` is the frozen
record of these choices: preset, error rates and sigma source. The functions return plain floats
and are not registered as a step.

References: L. A. Currie, "Limits for qualitative detection and quantitative determination.
Application to radiochemistry", Anal. Chem. 40(3) (1968) 586-593, doi:10.1021/ac60259a007;
ICH Q2(R2), Validation of Analytical Procedures (2023).
"""

import math
from collections.abc import Sequence
from statistics import NormalDist
from typing import Annotated, Final, Literal, Self, assert_never

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, model_validator, validate_call

from spectrafit.assess.series._matrix import _holds_a_mask
from spectrafit.errors import SpectraFitError

type Vector = npt.NDArray[np.float64]
"""A 1-D float64 array."""

type Preset = Literal["ich", "currie"]
"""A named set of limit constants."""

type SigmaSource = Literal["residual_sd", "noise_model"]
"""Where the sigma of a limit comes from: the line's residuals or the declared noise model."""

type ErrorRates = Literal["explicit", "implied"]
"""Whether alpha and beta set the multipliers (``explicit``) or fixed multipliers imply them."""

type ErrorRate = Annotated[float, Field(gt=0.0, lt=0.5, allow_inf_nan=False)]
"""A false-positive or false-negative rate, strictly between 0 and 1/2."""

DEFINITION: Final = "L = k * sigma / S"
"""The one definition every limit follows."""

MIN_POINTS: Final = 3
"""Fewest calibration points: a line and a residual standard deviation need n - 2 >= 1."""

ROUNDING_FACTOR: Final = 64.0
"""A spread or a residual of at most this many ulps of the data's magnitude counts as none."""

_EPS: Final = float(np.finfo(np.float64).eps)
_FROZEN: Final = ConfigDict(frozen=True, extra="forbid")


class CalibrationError(SpectraFitError, ValueError):
    """A calibration series or a limit input that cannot give a defensible number."""


class LimitConstants(BaseModel):
    """The constants of one LOD/LOQ preset, with the definition they plug into.

    Attributes:
        preset (Preset): The preset's name.
        definition (Literal['L = k * sigma / S']): The one definition of every limit.
        k_detection (float): Multiplier k_D of the detection limit.
        k_quantification (float): Multiplier k_Q of the quantification limit.
        k_critical (float | None): Multiplier k_C of the critical level; None where the preset
            gives none (``ich``).
        alpha (ErrorRate): False-positive rate.
        beta (ErrorRate): False-negative rate.
        error_rates (ErrorRates): ``explicit`` if alpha and beta set the multipliers,
            ``implied`` if fixed multipliers imply them.
    """

    model_config = _FROZEN

    preset: Preset
    definition: Literal["L = k * sigma / S"] = DEFINITION
    k_detection: float = Field(gt=0.0, allow_inf_nan=False)
    k_quantification: float = Field(gt=0.0, allow_inf_nan=False)
    k_critical: float | None = Field(gt=0.0, allow_inf_nan=False)
    alpha: ErrorRate
    beta: ErrorRate
    error_rates: ErrorRates


ICH: Final = LimitConstants(
    preset="ich",
    k_detection=3.3,
    k_quantification=10.0,
    k_critical=None,
    alpha=0.05,
    beta=0.05,
    error_rates="implied",
)
"""The default output: k_D = 3.3 and k_Q = 10 exactly (ICH Q2(R2)), alpha = beta = 0.05 implied."""

CURRIE_K_QUANTIFICATION: Final = 10.0
"""k_Q of the `currie` preset: L_Q = 10 sigma_Q / S."""


@validate_call
def currie(alpha: ErrorRate = 0.05, beta: ErrorRate = 0.05) -> LimitConstants:
    """Build the Currie constants from explicit error rates.

    Args:
        alpha (ErrorRate): False-positive rate; k_C = z(1 - alpha).
        beta (ErrorRate): False-negative rate; k_D = z(1 - alpha) + z(1 - beta).

    Returns:
        LimitConstants: The ``currie`` preset with k_Q = 10.

    Raises:
        ValidationError: A rate outside (0, 1/2).
    """  # noqa: DOC502  # raised by validate_call
    normal = NormalDist()
    k_critical = normal.inv_cdf(1.0 - alpha)
    return LimitConstants(
        preset="currie",
        k_detection=k_critical + normal.inv_cdf(1.0 - beta),
        k_quantification=CURRIE_K_QUANTIFICATION,
        k_critical=k_critical,
        alpha=alpha,
        beta=beta,
        error_rates="explicit",
    )


def preset_constants(preset: Preset) -> LimitConstants:
    """Give the constants of a named preset.

    Args:
        preset (Preset): ``ich`` or ``currie`` (alpha = beta = 0.05).

    Returns:
        LimitConstants: The preset's constants.
    """
    match preset:
        case "ich":
            return ICH
        case "currie":
            return currie()
        case _:
            assert_never(preset)


class QuantificationSpec(BaseModel):
    """How detection and quantification limits are to be computed.

    The choices of a quantification without its data: every field `detection_limits` leaves to
    the caller, plus the error rates of the ``currie`` preset. ``alpha`` and ``beta`` are explicit
    there and never filled in silently; the ``ich`` preset fixes its multipliers, so it takes none.

    Attributes:
        preset (Preset): The constants; ``ich`` (default) or ``currie``.
        alpha (ErrorRate | None): False-positive rate; given exactly for ``currie``.
        beta (ErrorRate | None): False-negative rate; given exactly for ``currie``.
        sigma_source (SigmaSource): ``residual_sd`` (default) or ``noise_model``.
        noise_sigma (float | None): The blank sigma of the declared noise model, positive and
            finite; given exactly for ``noise_model``.

    Examples:
        >>> QuantificationSpec().constants().k_detection
        3.3
        >>> QuantificationSpec(preset="currie", alpha=0.05, beta=0.05).constants().error_rates
        'explicit'
    """

    model_config = _FROZEN

    preset: Preset = "ich"
    alpha: ErrorRate | None = None
    beta: ErrorRate | None = None
    sigma_source: SigmaSource = "residual_sd"
    noise_sigma: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _fields_fit_the_choices(self) -> Self:
        """Require the error rates and the noise sigma exactly where they are used.

        Returns:
            Self: The unchanged spec.

        Raises:
            ValueError: If an error rate is missing for ``currie`` or given for ``ich``, or
                ``noise_sigma`` does not match ``sigma_source``.
        """
        explicit = self.preset == "currie"
        if (self.alpha is not None) != explicit or (self.beta is not None) != explicit:
            message = "currie needs both alpha and beta; ich implies them and takes neither"
            raise ValueError(message)
        if (self.noise_sigma is not None) != (self.sigma_source == "noise_model"):
            message = "noise_sigma is given exactly when sigma_source is noise_model"
            raise ValueError(message)
        return self

    def constants(self) -> LimitConstants:
        """Give the limit constants the spec stands for.

        Returns:
            LimitConstants: `ICH`, or `currie` at the spec's error rates.
        """
        if self.alpha is None or self.beta is None:
            return ICH
        return currie(alpha=self.alpha, beta=self.beta)


def limit(k: float, sigma: float, slope: float) -> float:
    """Compute one limit L = k * sigma / S, the one implementation of every preset.

    Args:
        k (float): The multiplier, positive and finite.
        sigma (float): The standard deviation of the blank or of the residuals, positive and
            finite.
        slope (float): The calibration slope S, positive and finite.

    Returns:
        float: The limit in concentration units.

    Raises:
        CalibrationError: A non-positive or non-finite multiplier, sigma or slope.
    """
    if not (math.isfinite(k) and k > 0.0):
        problem = f"the limit multiplier is {k!r}, not a positive finite number"
        raise CalibrationError(problem, "pass the k of a preset (ich or currie)")
    if not (math.isfinite(sigma) and sigma > 0.0):
        problem = f"the limit sigma is {sigma!r}, not a positive finite number"
        raise CalibrationError(problem, "give the residual or noise-model sigma of the blank")
    if not (math.isfinite(slope) and slope > 0.0):
        problem = f"the calibration slope is {slope!r}, not a positive finite number"
        raise CalibrationError(
            problem, "check that the response rises with the concentration over the levels"
        )
    return k * sigma / slope


def calibration_curve(
    concentration: Vector | Sequence[float], response: Vector | Sequence[float]
) -> tuple[float, float, float, float]:
    """Fit the calibration line y = a + S * c by ordinary least squares.

    Args:
        concentration (Vector | Sequence[float]): The known concentrations c, one per point.
        response (Vector | Sequence[float]): The measured responses y, one per point.

    Returns:
        tuple[float, float, float, float]: The slope S, the intercept a, sigma(S) =
            s_res / sqrt(sum (c - cbar)^2) and s_res = sqrt(sum r^2 / (n - 2)).

    Raises:
        CalibrationError: A masked array, also as an entry of a list, arrays that are not
            1-D, differ in length, are not finite, hold fewer
            than three points, or concentrations without spread.
    """
    c, y = _series(concentration, response)
    centred = c - c.mean()
    sxx = float(np.sum(centred**2))
    spread = float(np.ptp(c))
    if not (spread > ROUNDING_FACTOR * _EPS * float(np.max(np.abs(c))) and sxx > 0.0):
        problem = "the concentrations have no spread: every level is the same within rounding"
        raise CalibrationError(problem, "measure the standards at several distinct levels")
    slope = float(np.sum(centred * (y - y.mean()))) / sxx
    intercept = float(y.mean()) - slope * float(c.mean())
    residuals = y - (intercept + slope * c)
    s_res = math.sqrt(float(np.sum(residuals**2)) / (c.size - 2))
    return slope, intercept, s_res / math.sqrt(sxx), s_res


def detection_limits(
    concentration: Vector | Sequence[float],
    response: Vector | Sequence[float],
    /,
    *,
    preset: Preset = "ich",
    sigma_source: SigmaSource = "residual_sd",
    noise_sigma: float | None = None,
) -> tuple[float, float, float | None]:
    """Compute the detection limit, the quantification limit and the critical level.

    Every value is `limit` with the preset's multiplier, one sigma and the fitted slope.

    Args:
        concentration (Vector | Sequence[float]): The known concentrations, one per point.
        response (Vector | Sequence[float]): The measured responses, one per point.
        preset (Preset): The constants; ``ich`` (default) or ``currie``.
        sigma_source (SigmaSource): ``residual_sd`` (default) takes s_res of the line;
            ``noise_model`` takes ``noise_sigma``.
        noise_sigma (float | None): The blank sigma from the declared noise model; given exactly
            when ``sigma_source`` is ``noise_model``.

    Returns:
        tuple[float, float, float | None]: The detection limit k_D sigma / S, the
            quantification limit k_Q sigma / S and the critical level k_C sigma / S (None for
            ``ich``), in concentration units.

    Raises:
        CalibrationError: A degenerate series (see `calibration_curve`), a line that does not
            rise, an exact line without residual scatter, or a ``noise_sigma`` that does not
            match ``sigma_source``.
    """  # noqa: DOC502  # raised by calibration_curve and limit
    slope, _, _, s_res = calibration_curve(concentration, response)
    sigma = _sigma(sigma_source, s_res, noise_sigma, np.asarray(response, dtype=np.float64))
    constants = preset_constants(preset)
    detection = limit(constants.k_detection, sigma, slope)
    quantification = limit(constants.k_quantification, sigma, slope)
    if constants.k_critical is None:
        return detection, quantification, None
    return detection, quantification, limit(constants.k_critical, sigma, slope)


def _sigma(source: SigmaSource, s_res: float, noise_sigma: float | None, y: Vector) -> float:
    """Pick the sigma of the limits from its declared source.

    Args:
        source (SigmaSource): The declared source.
        s_res (float): The residual standard deviation of the line.
        noise_sigma (float | None): The caller's noise-model sigma.
        y (Vector): The responses, for the scale of a rounding-level residual.

    Returns:
        float: The sigma to use.

    Raises:
        CalibrationError: ``noise_sigma`` given or missing against the source, or a residual
            standard deviation at rounding level.
    """
    match source:
        case "residual_sd":
            if noise_sigma is not None:
                problem = "noise_sigma is given, but the sigma source is residual_sd"
                raise CalibrationError(problem, "pass sigma_source='noise_model' or drop it")
            if not s_res > ROUNDING_FACTOR * _EPS * float(np.max(np.abs(y))):
                problem = "the residual standard deviation is zero within rounding (exact line)"
                raise CalibrationError(
                    problem, "use replicate measurements or the noise-model sigma of the blank"
                )
            return s_res
        case "noise_model":
            if noise_sigma is None:
                problem = "the sigma source is noise_model, but no noise_sigma is given"
                raise CalibrationError(problem, "pass the blank sigma of the declared noise model")
            return noise_sigma
        case _:
            assert_never(source)


def _series(
    concentration: Vector | Sequence[float], response: Vector | Sequence[float]
) -> tuple[Vector, Vector]:
    """Check and convert a calibration series.

    Args:
        concentration (Vector | Sequence[float]): The concentrations.
        response (Vector | Sequence[float]): The responses.

    Returns:
        tuple[Vector, Vector]: Both as float64 arrays.

    Raises:
        CalibrationError: A masked array (also in a list), not 1-D, different lengths, not
            finite, or fewer than three points.
    """
    for name, data in (("concentrations", concentration), ("responses", response)):
        if _holds_a_mask(data):
            problem = f"the {name} are or contain a masked array, and its mask would be lost"
            raise CalibrationError(problem, "cut the masked points from both series together")
    c = np.asarray(concentration, dtype=np.float64)
    y = np.asarray(response, dtype=np.float64)
    if c.ndim != 1 or y.ndim != 1:
        problem = "the concentrations and responses must be one-dimensional"
        raise CalibrationError(problem, "pass one value per calibration point")
    if c.size != y.size:
        problem = f"{c.size} concentrations and {y.size} responses are not the same length"
        raise CalibrationError(problem, "pass one response per concentration")
    if c.size < MIN_POINTS:
        problem = f"a calibration line needs at least {MIN_POINTS} points, got {c.size}"
        raise CalibrationError(problem, "add calibration levels or replicates")
    if not (np.isfinite(c).all() and np.isfinite(y).all()):
        problem = "the calibration series is not finite everywhere"
        raise CalibrationError(problem, "drop or repair the NaN or infinite points")
    return c, y
