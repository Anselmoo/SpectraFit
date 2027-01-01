r"""Fit 2-D Gaussian peaks to an image.

.. math:: F(x, y) = \sum_k A_k \exp\left(-\frac{(x - x_k)^2}{2 a_k^2}
          - \frac{(y - y_k)^2}{2 b_k^2}\right) + B(x, y),

with :math:`x` the row coordinate and :math:`y` the axis. The least-squares fit runs in the engine
behind the `ImageSolver` port (`spectrafit.fitting.engine`); this module chooses the weights,
reads the result and says what limits it. The background :math:`B` is known before the fit: a
constant, or the `Surface` that `spectrafit.modules.image_surface` fitted next to the peaks. Its
error is not in the errors of the peaks, and a warning says so.

**Weights.** For raw counts the root of the measured count is no usable sigma, because points that
counted too little get too much weight. The first fit weights all points alike. Each further one
takes :math:`\sqrt{F}` from the fit before it, as Poisson noise has it. After a few rounds this is
the maximum-likelihood fit of the counts, and its covariance follows from the curvature.

**Energy transfer.** The features of a RIXS plane lie along the incident energy and the energy
transfer. With ``over_transfer`` the second coordinate is :math:`y = x - E_{out}` for each measured
point. The plane is not regridded, so the points stay independent.

**Rotation.** The engine has no rotated peak. For one peak the angle is searched outside: at each
angle the engine fits the four other shape parameters and the height in the turned coordinates,
and the angle with the lowest chi-squared wins. The angle is counted from the row coordinate
towards the axis and lies above -45 and at most at 45 degrees. A circular peak has no angle: if the
two widths differ by less than five standard errors, the angle has no sigma and a warning says so.

**Errors with an angle.** The covariance of all six comes from the derivatives at the end point. The
weighted columns :math:`J` are scaled to unit length, :math:`J = U S V^T D` with :math:`D` their
lengths, so that :math:`C = D^{-1} V S^{-2} V^T D^{-1}` does not depend on the units of the image.

**Missing errors.** A fit whose last covariance the engine withholds has peaks but no errors, and
the warning `errors_withheld` gives the cause. With an angle there are also none where the condition
number of the scaled columns exceeds `spectrafit.fitting.t0.CONDITION_LIMIT`. Without an angle the
engine alone judges that, so an image that hardly fixes the shape can have errors without a free
rotation and none with one.

**Exception.** Where the angle is left out because the two widths are equal within their errors,
only the five columns of the shape are judged. The errors of the height and the centre then hold for
a fixed angle, which the image does not determine: with a free angle they can be far larger if the
image hardly fixes the shape. The widths have no errors there: the search turns the peak to where
noise makes them differ most, so for a round peak they scatter more than their errors say. Their
entries are None, in the covariance too, and the warning `undetermined_rotation` says so.

**A turned peak fitted straight.** Without a rotation the fit has no angle, so a peak that lies at
one gets wrong widths with small errors. Each peak is therefore tested for a term it has only when
it is turned, :math:`z_i = F_k (x_i - x_k)(y_i - y_k) / \sigma_i`. With :math:`P` the projection on
the weighted columns of all fitted parameters and :math:`r` the weighted residuals, the score

.. math:: s = \frac{z^T (1 - P)\, r}{\lVert (1 - P)\, z \rVert}

has the mean 0 and the standard deviation 1 if the peak is straight or round. It needs no second
fit, and unlike the angle the term exists for a round peak too. The warning `turned_peak` comes
where :math:`|s|` exceeds the normal quantile that `_FALSE_ALARMS` allows for all peaks of the fit
together. It says what the test sees: the residuals fit a turned peak better. A peak that the
model misses, a wrong background, another shape or a sigma that is too small can do the same. No
fitted value and no error changes.
A small turn stays unseen: a nearly round peak at 45 degrees that is found in half of the images has
widths that are 2 of their standard errors off, and about 3 if it is found in nine of ten.
With ``over_transfer`` no fit can confirm the warning. A free rotation works on the plain axes only,
and a peak that is straight over the transfer lies at an angle there: a round one at -32 degrees.

**More left than noise.** Where the model does not describe the image, the errors are too small and
the values can be shifted; with a sigma that is too small only the errors are wrong. The warning
`model_misfit` comes where chi-squared is too large for noise by the rule `chi2_is_excessive`. That
rule takes the variance 2 per point, which holds for normal noise. Counts are judged with the
weights :math:`w_i = 1 / \max(F_i, 0.01)` of the final fitted counts :math:`F_i`, for which Poisson
noise gives :math:`X = \sum_i w_i (n_i - F_i)^2` the mean and the variance

.. math:: m = \sum_i w_i F_i - p, \qquad v = \sum_i w_i^2 (F_i + 2 F_i^2),

with :math:`p` fitted parameters. So the rule gets :math:`\nu = 2 m^2 / v` degrees of freedom and
:math:`\nu X / m`, which have that mean and variance. The last fit was made with the weights of the
round before. If they have settled, that is the same. If not, its peaks do not have the least
:math:`X`, which can only raise it, so the rule errs towards the warning. With the weights of the
round before, a misfit would raise the expectation as well and hide itself.

With ``weights="sigma"`` the rule gets chi-squared and the degrees of freedom as they are.

**Less left than noise.** Counts cannot scatter less than Poisson noise. Where :math:`X` lies more
than `_TOO_LITTLE` deviations below its mean, the values are no raw counts: a mean over scans or
points, a flat-fielded image or one on another axis. The errors do not hold then, and
`model_misfit` says so. An image whose points share noise gets the warning with
``weights="counts"`` whatever its chi-squared is, because the fit takes the points as independent.
A sum of counts is still counts and gets neither.

The limit lies between the two. In 3900 images of raw counts none lay more than 3.3 deviations
below. Means of 4 scans of 60 counts on a background of 4 lay 6.9 to 10.8 below on 12 x 12 points
and 13 to 16.5 on 20 x 20. Two kinds of means can stay unseen, because they hold little noise to
judge. One is a mean of few scans where most points expect no counts. The other is a mean of 2 scans
on a small image: of the same peak on 12 x 12 points it lay 3.0 to 6.3 below, and only a third to a
half of the images got the warning. On 20 x 20 points all did.

**A fit that failed.** Where the engine reports no success, the peaks are where it stopped. The
warning `model_misfit` gives the reason of the engine, and nothing else is judged.

**What no warning finds.** A fit without any warning can be clearly wrong. The rule judges
the whole image, so a misfit in few points stays unseen, on a strong background or where the counts
are few. `turned_peak` finds most of the missed neighbours, but none along a row or a column, which
turns nothing. On a background of 0 a neighbour of 30 % left no warning in 12 % of the images at 100
counts and in 31 % at 10, with values more than 3 errors off in all of them. A second peak in the
fit is the check; the residuals show such a neighbour at 100 counts, but seldom at 30 or fewer. A
shape with wings is found, a flat top mostly not: at 30 counts nearly every such fit had no warning
and a height more than 3 errors off, and the residuals did not show it. The centre stayed right.

The weights may not have settled when the fit ends, and no warning says so. For a right peak of 10
counts on a background of 0 one more round moved a value by more than 3 errors in 8 of 1000 images,
by 7.9 at most. More `refits` show it. From 30 counts on such a peak settles.

**A fitted surface.** Its error is not part of the expected noise. Where the region left out is
large or reaches nearly to an edge, the surface carried on into the region takes a part of the peak
with it. The warning can then come although the shape of the peak is right, in some cases in more
than half of the images, and it is true: at 100 counts on 20 or 200 with such a region at a corner,
73 to 83 % of the fits with it had a value more than 3 errors off, and 14 to 21 % of those without
it. The 68 % intervals of the widths held the true value in only 33 to 48 % of the fits without it.
A region of about three widths to each side of the peak, or a constant from a measurement of the
background alone, gave errors that are about right.

**Close to the limit.** The limit is applied to the measured difference. Of peaks whose true
difference is about five standard errors, those that noise made more oval pass it, so the widths
shown for them are too far apart on average. Any other limit would do the same at its own place.
"""

import math
from collections.abc import Callable
from statistics import NormalDist
from typing import Final, Literal, Self

import numpy as np
from pydantic import BaseModel, Field, model_validator

from spectrafit.fitting.engine import (
    PEAK_PARAMETERS,
    ImageOutcome,
    ImageProblem,
    ImageSolver,
    PeakShape,
    default_image_solver,
)
from spectrafit.fitting.t0 import CONDITION_LIMIT
from spectrafit.fitting.types import EngineInfo
from spectrafit.modules.image_common import (
    FROZEN,
    ImageWarning,
    ImageWarningKind,
    Vector,
    cell_edges,
    image_rows,
)
from spectrafit.modules.image_surface import LEAST_COUNTS, Surface, Weights, require_counts
from spectrafit.modules.loss_axis import chi2_is_excessive
from spectrafit.prep.base import PrepInputError
from spectrafit.project.arrays import FrozenArray
from spectrafit.project.hashing import ContentHash, stored_id
from spectrafit.project.maps import Plane, SignalMap

_N: Final = len(PEAK_PARAMETERS)
_WIDTHS: Final = frozenset(map(PEAK_PARAMETERS.index, ("row_width", "axis_width")))
_NARROW: Final = 1.0  # Gaussian width in points below which the points do not resolve a peak
_EDGE_WIDTHS: Final = 2.0  # a centre closer to the edge than this many widths gives a warning
_ROUND: Final = 5.0  # standard errors by which the widths must differ for an angle to exist
_TOO_LITTLE: Final = 5.0  # deviations; raw counts stay within 3.3, see 'Less left than noise'
_FALSE_ALARMS: Final = 0.005  # chance per fit that a straight peak is called turned
_QUARTER: Final = 90.0
_SCAN: Final = tuple(range(-45, 45, 15))
_ANGLE_ROUNDS: Final = 2  # of the search: with the weights of the straight peak, then its own
_ANGLE_TOLERANCE: Final = 1e-3  # degrees, far below any standard error of an angle
_NO_COVARIANCE: Final = "the engine gave no covariance, so the fit has no errors"
_UNFIXED: Final = "the points do not fix the shape, so the fit has no errors"
_BEFORE_SHARING: Final = "the image as it was before the step that made its points share noise"
_GOLDEN: Final = (math.sqrt(5.0) - 1.0) / 2.0


class ImageFit(BaseModel):
    """What is fitted to an image.

    Attributes:
        peaks (tuple[PeakShape, ...]): Start values, one per peak.
        weights (Weights): ``"counts"`` for raw counts, ``"sigma"`` for the sigma of the image.
        refits (int): Fits after the first one that take the weights from the counts expected.
        over_transfer (bool): Fit over incident energy and energy transfer. The rows must be
            incident energies and the axis emission energies in the same unit.
        rotation (Literal['none', 'free']): Whether the angle of the one peak is fitted as well.
    """

    model_config = FROZEN

    peaks: tuple[PeakShape, ...] = Field(min_length=1)
    weights: Weights = "counts"
    refits: int = Field(default=3, ge=1, le=20)
    over_transfer: bool = False
    rotation: Literal["none", "free"] = "none"

    @model_validator(mode="after")
    def _one_rotated_peak(self) -> Self:
        """Require a single peak on the plain axes for a free angle.

        Returns:
            Self: The unchanged model.

        Raises:
            ValueError: If an angle is asked for several peaks or over the energy transfer.
        """
        if self.rotation == "free" and (len(self.peaks) > 1 or self.over_transfer):
            message = "a free rotation needs one peak and over_transfer off"
            raise ValueError(message)
        return self


class ImageFitResult(BaseModel):
    """Peaks fitted to an image.

    The errors are missing exactly when the warnings hold `errors_withheld`, whose message gives the
    cause. A free rotation has one more cause than a fit without: a condition number above
    `spectrafit.fitting.t0.CONDITION_LIMIT`, which without rotation is left to the engine.

    With the warning `undetermined_rotation` the limit is applied to the shape without the angle.
    The errors then hold for a fixed angle, and the two widths have none: their entries are None.

    With the warning `turned_peak` a peak fitted without rotation may lie at an angle. Its
    numbers are shown as fitted, but the widths and their errors can be wrong. With `model_misfit`
    the fit did not converge, or more is left than the noise explains: the model does not describe
    the image, or the sigma is too small or the values are no raw counts. The errors are then too
    small, and with a wrong model the values can be shifted. It also comes where the image was
    weighted as counts and varies less than counts do, or its points share noise.

    Attributes:
        source (ContentHash): Id of the image.
        engine (EngineInfo): The engine of the fit.
        success (bool): The engine's verdict on the last fit.
        message (str): Its message.
        peaks (tuple[PeakShape, ...]): The fitted peaks.
        sigma (tuple[tuple[float | None, ...], ...] | None): Standard uncertainties of each peak in
            the order of `PEAK_PARAMETERS`; None if the errors are withheld, and None for the two
            widths alone if the peak has no angle.
        covariance (tuple[tuple[float | None, ...], ...] | None): Of all peaks, peak by peak; with
            an angle that has a sigma, its row and column in degrees come last. The rows and
            columns of widths without a sigma hold None.
        angle (float | None): Rotation of the peak in degrees; None if none was fitted.
        angle_sigma (float | None): Its standard uncertainty; None if the peak has no angle or the
            errors are withheld.
        chi2 (float): Weighted sum of squared residuals with the weights of the last fit.
        dof (int): Points minus parameters.
        warnings (tuple[ImageWarning, ...]): What limits the numbers.
    """

    model_config = FROZEN

    source: ContentHash
    engine: EngineInfo
    success: bool
    message: str
    peaks: tuple[PeakShape, ...]
    sigma: tuple[tuple[float | None, ...], ...] | None
    covariance: tuple[tuple[float | None, ...], ...] | None
    angle: float | None = None
    angle_sigma: float | None = None
    chi2: float
    dof: int = Field(ge=1)
    warnings: tuple[ImageWarning, ...] = ()


class _Points(BaseModel):
    """The usable points of an image.

    Attributes:
        x (FrozenArray): Row coordinate.
        y (FrozenArray): Axis value, or energy transfer.
        values (FrozenArray): Measured values.
        background (FrozenArray): The known background.
        fitted (bool): Whether the background is a fitted surface.
        sigma (FrozenArray | None): The sigma of the image where it gives the weights.
    """

    model_config = FROZEN

    x: FrozenArray
    y: FrozenArray
    values: FrozenArray
    background: FrozenArray
    fitted: bool = False
    sigma: FrozenArray | None = None


def _points(plane: SignalMap, step: ImageFit, background: Surface | float) -> _Points:
    # the points to fit, checked against what the step asks for
    rows, free = image_rows(plane), ~plane.masked_plane()
    x, y = np.meshgrid(rows.values, plane.axis, indexing="ij")
    if isinstance(background, Surface):
        under = background.values_on(rows.values, plane.axis)
    else:
        under = np.full_like(x, background)
    if (step.over_transfer or step.rotation == "free") and rows.unit != plane.axis_unit:
        problem = f"the rows are in {rows.unit!r} and the axis in {plane.axis_unit!r}"
        raise PrepInputError(problem, "give both in one unit, or fit without rotation or transfer")
    if step.over_transfer:
        y = x - y
    values, sigma = plane.plane()[free], plane.sigma_plane()
    if step.weights == "counts":
        require_counts(values)
        sigma = None
    elif sigma is None:
        problem = "the image has no independent uncertainties to weight the points with"
        raise PrepInputError(problem, "give the image a sigma; raw counts can use weights 'counts'")
    elif plane.sigma_correlated:
        problem = "neighbouring points share noise, so they have no independent uncertainties"
        raise PrepInputError(problem, f"fit {_BEFORE_SHARING}")
    needed = _N * len(step.peaks) + (step.rotation == "free")
    if values.size <= needed:
        problem = f"{values.size} usable points are too few for {needed} parameters"
        raise PrepInputError(problem, "fit fewer peaks, or an image with more points")
    return _Points(
        x=x[free],
        y=y[free],
        values=values,
        background=under[free],
        fitted=isinstance(background, Surface),
        sigma=None if sigma is None else sigma[free],
    )


def _expected(points: _Points, peaks: tuple[PeakShape, ...], degrees: float) -> Vector:
    # the peaks, turned by an angle about the origin, without the background
    x, y = _turned(points.x, points.y, degrees)
    return np.sum([peak.height_at(x, y) for peak in peaks], axis=0)


def _turned(x: Vector, y: Vector, degrees: float) -> tuple[Vector, Vector]:
    # coordinates along the two principal axes of a peak turned by an angle
    if degrees == 0.0:
        return x, y
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return c * x + s * y, c * y - s * x


def _solve(
    solver: ImageSolver,
    points: _Points,
    sigma: Vector,
    peaks: tuple[PeakShape, ...],
    degrees: float = 0.0,
) -> tuple[ImageOutcome, float]:
    # one fit in turned coordinates and its chi-squared
    x, y = _turned(points.x, points.y, degrees)
    outcome = solver.solve_image(
        ImageProblem(x=x, y=y, values=points.values - points.background, sigma=sigma, peaks=peaks)
    )
    left = points.values - points.background - _expected(points, outcome.peaks, degrees)
    return outcome, float(((left / sigma) ** 2).sum())


def _reweighted(points: _Points, peaks: tuple[PeakShape, ...], degrees: float) -> Vector:
    # the sigma of counts whose expectation is the fitted image
    if points.sigma is not None:
        return points.sigma
    expected = _expected(points, peaks, degrees) + points.background
    return np.sqrt(np.maximum(expected, LEAST_COUNTS))


def _best_angle(chi2_at: Callable[[float], float]) -> float:
    # golden-section search around the best angle of a coarse scan
    centre = min(_SCAN, key=chi2_at)
    lo, hi = float(centre - 15), float(centre + 15)
    left, right = hi - _GOLDEN * (hi - lo), lo + _GOLDEN * (hi - lo)
    at_left, at_right = chi2_at(left), chi2_at(right)
    while hi - lo > _ANGLE_TOLERANCE:
        if at_left < at_right:
            hi, right, at_right = right, left, at_left
            left = hi - _GOLDEN * (hi - lo)
            at_left = chi2_at(left)
        else:
            lo, left, at_left = left, right, at_right
            right = lo + _GOLDEN * (hi - lo)
            at_right = chi2_at(right)
    return (lo + hi) / 2.0


def _turned_slopes(points: _Points, sigma: Vector, peak: PeakShape, degrees: float) -> Plane:
    # derivatives of the turned peak by its five parameters, the centre on the plain axes, and by
    # the angle in degrees; one weighted column each
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    x, y = points.x - peak.row_centre, points.y - peak.axis_centre
    u, v, a, b = c * x + s * y, c * y - s * x, peak.row_width, peak.axis_width
    unit = np.exp(-0.5 * ((u / a) ** 2 + (v / b) ** 2))
    height = peak.amplitude * unit
    by_u, by_v = height * u / a**2, height * v / b**2
    slopes = [
        unit,
        c * by_u - s * by_v,
        s * by_u + c * by_v,
        height * u**2 / a**3,
        height * v**2 / b**3,
        (u * by_v - v * by_u) * math.radians(1.0),
    ]
    return np.column_stack(slopes) / sigma[:, None]


def _covariance_root(weighted: Plane) -> Plane | None:
    # a root R of the covariance R R^T of a weighted Jacobian, from its columns at unit length;
    # None where they do not fix every parameter
    sizes = np.linalg.norm(weighted, axis=0)
    if not (sizes > 0.0).all():
        return None
    _, singular, right = np.linalg.svd(np.linalg.qr(weighted / sizes, mode="r"))
    if singular[0] > CONDITION_LIMIT * singular[-1]:
        return None
    return right.T / singular / sizes[:, None]


def _moved_centre(peak: PeakShape, degrees: float) -> PeakShape:
    # the same peak with its centre in coordinates turned by an angle
    x, y = _turned(np.array([peak.row_centre]), np.array([peak.axis_centre]), degrees)
    return peak.model_copy(update={"row_centre": float(x[0]), "axis_centre": float(y[0])})


def _within_45(peak: PeakShape, degrees: float) -> tuple[PeakShape, float]:
    # the same ellipse with an angle within 45 degrees of the rows; a quarter turn swaps the widths
    half = _QUARTER / 2.0
    if -half < degrees <= half:
        return peak, degrees
    turn = _QUARTER if degrees <= -half else -_QUARTER
    swapped = peak.model_copy(update={"row_width": peak.axis_width, "axis_width": peak.row_width})
    return swapped, degrees + turn


class _TurnedFit(BaseModel):
    """The fit of a peak with its angle.

    Attributes:
        outcome (ImageOutcome): The engine's fit at the best angle.
        chi2 (float): Its chi-squared.
        peak (PeakShape): The peak, its centre on the axes of the image.
        degrees (float): The angle.
        sigma (FrozenArray): The weights of the fit.
    """

    model_config = FROZEN

    outcome: ImageOutcome
    chi2: float
    peak: PeakShape
    degrees: float
    sigma: FrozenArray


def _fit_turned(
    solver: ImageSolver, points: _Points, sigma: Vector, start: PeakShape
) -> _TurnedFit:
    # search the angle with fixed weights, then once more with the weights of the turned peak
    fit: _TurnedFit | None = None
    for _ in range(_ANGLE_ROUNDS):
        peak = start if fit is None else fit.peak
        weights = sigma if fit is None else _reweighted(points, (_turned_peak(fit),), fit.degrees)

        def solve_at(
            degrees: float, *, begin: PeakShape = peak, by: Vector = weights
        ) -> tuple[ImageOutcome, float]:
            return _solve(solver, points, by, (_moved_centre(begin, degrees),), degrees)

        best = _best_angle(lambda degrees, solve=solve_at: solve(degrees)[1])
        outcome, chi2 = solve_at(best)
        found, degrees = _within_45(_moved_centre(outcome.peaks[0], -best), best)
        fit = _TurnedFit(outcome=outcome, chi2=chi2, peak=found, degrees=degrees, sigma=weights)
    return fit


def _turned_peak(fit: _TurnedFit) -> PeakShape:
    # the peak of a fit with its centre in the turned coordinates
    return _moved_centre(fit.peak, fit.degrees)


def _shape_warnings(
    plane: SignalMap, peak: PeakShape, degrees: float, *, over_transfer: bool, which: int
) -> list[ImageWarning]:
    # what the grid and the edges of the image say about one peak
    rows, axis = image_rows(plane).values, plane.axis
    steps = float(np.median(np.diff(rows))), float(np.median(np.diff(axis)))
    found: list[tuple[ImageWarningKind, str]] = []
    if peak.row_width < _NARROW * steps[0] or peak.axis_width < _NARROW * steps[1]:
        message = (
            f"peak {which} has the widths {peak.row_width / steps[0]:.3g} and "
            f"{peak.axis_width / steps[1]:.3g} points; below 1 the points do not resolve it"
        )
        found.append(("narrow_peak", message))
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    reach = math.hypot(c * peak.row_width, s * peak.axis_width)
    along, centre = math.hypot(s * peak.row_width, c * peak.axis_width), peak.axis_centre
    if over_transfer:
        # a row beyond the edge has a warning of its own, so the transfer is judged at the last row
        row = float(np.clip(peak.row_centre, *cell_edges(rows)[[0, -1]]))
        along, centre = math.hypot(reach, along), row - peak.axis_centre
    row_name, row_unit = image_rows(plane).name, image_rows(plane).unit
    for name, unit, points, at, width in (
        (row_name, row_unit, rows, peak.row_centre, reach),
        (plane.axis_name, plane.axis_unit, axis, centre, along),
    ):
        low, high = cell_edges(points)[[0, -1]].tolist()
        if not low <= at <= high:
            where, hint = f"in {name}", "check its start value"
            if over_transfer and points is axis:
                low, high = centre + peak.axis_centre - high, centre + peak.axis_centre - low
                where = "in the energy transfer"
                hint += ", an energy transfer is incident minus emission energy"
            message = (
                f"peak {which} lies outside the image {where}, which runs from {low:.7g} to "
                f"{high:.7g} {unit}, so the points show its flank at most: {hint}"
            )
            found.append(("centre_near_edge", message))
        elif min(at - low, high - at) < _EDGE_WIDTHS * width:
            message = f"peak {which} lies within two widths of the edge of the image in {name}"
            found.append(("centre_near_edge", message))
    return [ImageWarning(kind=kind, message=message) for kind, message in found]


def _turn_scores(points: _Points, sigma: Vector, peaks: tuple[PeakShape, ...]) -> tuple[float, ...]:
    # how much better the residuals fit each peak if it is turned, in standard deviations of a
    # straight one; 0 where the points cannot tell
    straight = np.hstack([_turned_slopes(points, sigma, peak, 0.0)[:, :_N] for peak in peaks])
    root = _covariance_root(straight)
    if root is None:
        return (0.0,) * len(peaks)
    left = (points.values - points.background - _expected(points, peaks, 0.0)) / sigma
    scores = []
    for peak in peaks:
        across = (points.x - peak.row_centre) / peak.row_width
        along = (points.y - peak.axis_centre) / peak.axis_width
        term = across * along * peak.height_at(points.x, points.y) / sigma
        own = term - straight @ (root @ (root.T @ (straight.T @ term)))
        size, whole = float(np.linalg.norm(own)), float(np.linalg.norm(term))
        scores.append(float(own @ left) / size if size * CONDITION_LIMIT > whole else 0.0)
    return tuple(scores)


def _turn_advice(step: ImageFit, *, one_unit: bool) -> str:
    # what helps where a peak fitted straight seems to be turned
    several = len(step.peaks) > 1
    alone = "one peak and " if several else ""
    if step.over_transfer:
        return (
            "There is no direct check over the energy transfer: rotation='free' needs "
            f"{alone}over_transfer off. The angle and the widths of that fit refer to the plain "
            "axes, where a peak that is straight over the transfer lies at an angle too, so they "
            "do not show whether this peak is turned"
        )
    if not one_unit:
        return (
            f"rotation='free' would fit the angle, but it needs {alone}the rows and the axis in "
            "one unit"
        )
    needed = " with the other peaks masked, if they lie well apart," if several else ""
    return (
        f"rotation='free'{needed} fits the angle; if that fit finds no angle, keep it, because it "
        "withholds the errors of the widths"
    )


def _turn_warnings(
    plane: SignalMap, step: ImageFit, scores: tuple[float, ...], *, misfit: bool
) -> list[ImageWarning]:
    # the peaks whose score a straight peak hardly ever reaches
    limit = NormalDist().inv_cdf(1.0 - _FALSE_ALARMS / (2.0 * len(scores)))
    beside = " or a turned peak beside it" if len(scores) > 1 else ""
    first = "The warning model_misfit is there too, so settle that first. "
    advice = _turn_advice(step, one_unit=image_rows(plane).unit == plane.axis_unit)
    return [
        ImageWarning(
            kind="turned_peak",
            message=(
                f"peak {number} may lie at an angle: the residuals fit a turned peak better, "
                f"by {abs(score):.3g} standard deviations. Its two widths and their errors can "
                "then be wrong. Another shape of the peak, a peak that the model misses, a wrong "
                f"background or a sigma that is too small{beside} can look the same. "
                f"{first if misfit else ''}{advice}"
            ),
        )
        for number, score in enumerate(scores, start=1)
        if abs(score) > limit
    ]


def _poisson_chi2(points: _Points, expected: Vector, dof: int) -> tuple[float, float]:
    # chi-squared with the weights of the fitted counts over the mean that Poisson noise gives it,
    # and the degrees of freedom that give this ratio the variance of that noise; 0 degrees where
    # the image cannot be judged
    counts, weight = np.maximum(expected, 0.0), 1.0 / np.maximum(expected, LEAST_COUNTS)
    mean = float((counts * weight).sum()) - (points.values.size - dof)
    variance = float(((counts + 2.0 * counts**2) * weight**2).sum())
    if mean <= 0.0:
        return 0.0, 0.0
    chi2 = float(((points.values - expected) ** 2 * weight).sum())
    return chi2 / mean, 2.0 * mean**2 / variance


def _varies_too_little(ratio: float, dof: float) -> bool:
    # whether a chi-squared over its mean is too small for noise, by the Wilson-Hilferty transform
    # that `chi2_is_excessive` uses for the other side
    if dof < 1.0:
        return False
    variance = 2.0 / (9.0 * dof)
    return math.cbrt(ratio) - (1.0 - variance) < -_TOO_LITTLE * math.sqrt(variance)


def _no_count_warnings(
    plane: SignalMap, points: _Points, expected: Vector, result: ImageFitResult
) -> list[ImageWarning]:
    # whether an image weighted as counts holds something else, by its noise
    if points.sigma is not None:
        return []
    if plane.sigma_correlated:
        message = (
            "neighbouring points of the image share noise, and the fit takes them as independent "
            "counts, so the errors can be too small or too large: fit "
            f"{_BEFORE_SHARING}"
        )
        return [ImageWarning(kind="model_misfit", message=message)]
    ratio, dof = _poisson_chi2(points, expected, result.dof)
    if not _varies_too_little(ratio, dof):
        return []
    message = (
        f"chi-squared is {ratio:.3g} times what the noise of counts gives: the values vary less "
        "about the fit than counts do, so they are no raw counts and the errors do not hold. A "
        "mean over scans or points, a flat field or a new axis does this. Fit the raw counts, or "
        "the sum of the scans or points instead of their mean. Where the counts are few, a sigma "
        "with weights='sigma' can shift the widths by more than their errors"
    )
    return [ImageWarning(kind="model_misfit", message=message)]


def _failed(message: str) -> ImageWarning:
    # the warning of a fit that the engine did not finish
    text = (
        f"the fit did not converge ({message}), so its numbers are where it stopped and no result: "
        "give the background if the image has one, start closer to the peaks, and mask or add a "
        "stronger peak that the model misses"
    )
    return ImageWarning(kind="model_misfit", message=text)


def _misfit_warnings(
    points: _Points, expected: Vector, result: ImageFitResult
) -> list[ImageWarning]:
    # whether more is left than the noise
    if points.sigma is None:
        ratio, dof = _poisson_chi2(points, expected, result.dof)
        excessive = chi2_is_excessive(ratio * dof, dof)
        finding = "the noise of counts gives: the model does not describe the image, or the values "
        finding += "are no raw counts"
        way_out = "Values that are no raw counts need a sigma and weights='sigma'"
    else:
        ratio, excessive = result.chi2 / result.dof, chi2_is_excessive(result.chi2, result.dof)
        finding = "the given sigma allows: the sigma is too small, or the model does not describe "
        finding += "the image"
        way_out = "A sigma made from the measured counts is wrong where they are few: fit raw "
        way_out += "counts with weights='counts'"
    if not excessive:
        return []
    help_background = (
        "add the peak. The fitted background can be uncertain under the peak: leave out a smaller "
        "region, or give a constant"
        if points.fitted
        else "add the peak or fit the background"
    )
    message = (
        f"chi-squared is {ratio:.3g} times what {finding}. The errors are then too small, and with "
        "a wrong model the values can be shifted. A wrong model can mean a peak that the model "
        "misses, a wrong background, another shape or a turned peak: look at what the fit leaves "
        f"and {help_background}. {way_out}"
    )
    return [ImageWarning(kind="model_misfit", message=message)]


def _judged(
    plane: SignalMap, step: ImageFit, points: _Points, sigma: Vector, result: ImageFitResult
) -> list[ImageWarning]:
    # what the residuals of a good fit say about its model, the misfit first; of a failed one that
    # it failed
    if not result.success:
        return [_failed(result.message)]
    if result.covariance is None:
        return []
    degrees = result.angle or 0.0
    shapes = tuple(_moved_centre(peak, degrees) for peak in result.peaks)
    expected = _expected(points, shapes, degrees) + points.background
    found = _misfit_warnings(points, expected, result)
    if step.rotation == "none":
        scores = _turn_scores(points, sigma, result.peaks)
        found += _turn_warnings(plane, step, scores, misfit=bool(found))
    return found + _no_count_warnings(plane, points, expected, result)


def fit_image(
    plane: SignalMap,
    step: ImageFit,
    solver: ImageSolver | None = None,
    *,
    background: Surface | float = 0.0,
) -> ImageFitResult:
    """Fit 2-D Gaussian peaks on a known background to an image.

    Args:
        plane (SignalMap): The image; masked points are left out.
        step (ImageFit): Start values, weights and coordinates.
        solver (ImageSolver | None): The engine; None for spectrafit-core.
        background (Surface | float): The background under the peaks, a constant or a surface.

    Returns:
        ImageFitResult: The peaks with their uncertainty and what limits it.

    Raises:
        PrepInputError: If the map is no image, its values do not suit the weights, the units do
            not suit the step, or there are too few points.
    """  # noqa: DOC502  # raised by _points
    points = _points(plane, step, background)
    solver = default_image_solver() if solver is None else solver
    level = math.sqrt(max(float(points.values.mean()), LEAST_COUNTS))
    sigma = np.full_like(points.values, level) if points.sigma is None else points.sigma
    outcome, chi2 = _solve(solver, points, sigma, step.peaks)
    peaks = outcome.peaks
    for _ in range(step.refits if points.sigma is None else 0):
        sigma = _reweighted(points, peaks, 0.0)
        outcome, chi2 = _solve(solver, points, sigma, peaks)
        peaks = outcome.peaks
    result = ImageFitResult(
        source=stored_id(plane),
        engine=outcome.engine,
        success=outcome.success,
        message=outcome.message,
        peaks=peaks,
        sigma=_errors(outcome.covariance, len(peaks)),
        covariance=outcome.covariance,
        chi2=chi2,
        dof=points.values.size - _N * len(peaks),
        warnings=() if outcome.covariance is not None else (_withheld(_NO_COVARIANCE),),
    )
    if step.rotation == "free":
        result = _with_angle(result, points, _fit_turned(solver, points, sigma, peaks[0]))
    warnings = [
        warning
        for number, peak in enumerate(result.peaks, start=1)
        for warning in _shape_warnings(
            plane, peak, result.angle or 0.0, over_transfer=step.over_transfer, which=number
        )
    ]
    warnings += _judged(plane, step, points, sigma, result)
    warnings.sort(key=lambda warning: warning.kind != "model_misfit")
    if isinstance(background, Surface):
        message = "the error of the fitted background is not part of the errors of the peaks"
        warnings.append(ImageWarning(kind="background_error_left_out", message=message))
    return result.model_copy(update={"warnings": (*warnings, *result.warnings)})


type _Matrix = tuple[tuple[float, ...], ...]
type _Partial = tuple[tuple[float | None, ...], ...]  # None where an error is withheld


def _rows(matrix: Plane) -> _Matrix:
    # an array as plain numbers
    return tuple(tuple(float(cell) for cell in row) for row in matrix)


def _withheld(cause: str) -> ImageWarning:
    # the warning of a fit without errors
    return ImageWarning(kind="errors_withheld", message=cause)


def _without_widths(covariance: _Matrix) -> _Partial:
    # the covariance of one peak with None in the rows and columns of its widths
    return tuple(
        tuple(None if _WIDTHS & {i, j} else cell for j, cell in enumerate(row))
        for i, row in enumerate(covariance)
    )


def _errors(covariance: _Partial | None, n_peaks: int) -> _Partial | None:
    # the standard uncertainties of each peak, from the diagonal
    if covariance is None:
        return None
    variances = [covariance[k][k] for k in range(_N * n_peaks)]
    sigma = [None if variance is None else math.sqrt(variance) for variance in variances]
    return tuple(tuple(sigma[k : k + _N]) for k in range(0, len(sigma), _N))


class _TurnedErrors(BaseModel):
    """The errors of a peak with its angle.

    Attributes:
        covariance (_Partial | None): Of the peak, with the angle last if it has a sigma; None if
            there are no errors, and None in the entries of the widths if there is no angle.
        angle_sigma (float | None): Standard uncertainty of the angle.
        warnings (tuple[ImageWarning, ...]): Why the angle or the whole peak has no error; empty if
            both have one.
    """

    model_config = FROZEN

    covariance: _Partial | None = None
    angle_sigma: float | None = None
    warnings: tuple[ImageWarning, ...] = ()


def _turned_errors(points: _Points, fit: _TurnedFit) -> _TurnedErrors:
    # the errors at the end point; none where the engine withholds its own or the points do not fix
    # the parameters, and none of the angle and the widths where these are equal within their errors
    if fit.outcome.covariance is None:
        return _TurnedErrors(warnings=(_withheld(_NO_COVARIANCE),))
    weighted = _turned_slopes(points, fit.sigma, fit.peak, fit.degrees)
    shape = _covariance_root(weighted[:, :_N])
    if shape is None:
        return _TurnedErrors(warnings=(_withheld(_UNFIXED),))
    a, b = fit.peak.row_width, fit.peak.axis_width
    if abs(a - b) < _ROUND * float(np.linalg.norm(shape[3] - shape[4])):
        message = (
            f"the widths {a:.4g} and {b:.4g} are equal within {_ROUND:g} standard errors, so the "
            "peak has no angle; the errors of the widths are withheld, because they would be too "
            "small for a round peak, and the other errors hold for a fixed angle. If the peak is "
            "known to be round or to lie along the rows and the axis, rotation='none' gives errors "
            "of the widths"
        )
        undetermined = ImageWarning(kind="undetermined_rotation", message=message)
        errors = _without_widths(_rows(shape @ shape.T))
        return _TurnedErrors(covariance=errors, warnings=(undetermined,))
    whole = _covariance_root(weighted)
    if whole is None:
        return _TurnedErrors(warnings=(_withheld(_UNFIXED),))
    return _TurnedErrors(
        covariance=_rows(whole @ whole.T), angle_sigma=float(np.linalg.norm(whole[_N]))
    )


def _with_angle(result: ImageFitResult, points: _Points, fit: _TurnedFit) -> ImageFitResult:
    # put the turned peak, its angle and its errors into the result
    errors = _turned_errors(points, fit)
    return ImageFitResult(
        source=result.source,
        engine=fit.outcome.engine,
        success=fit.outcome.success,
        message=fit.outcome.message,
        peaks=(fit.peak,),
        sigma=_errors(errors.covariance, 1),
        covariance=errors.covariance,
        angle=fit.degrees,
        angle_sigma=errors.angle_sigma,
        chi2=fit.chi2,
        dof=result.dof - 1,
        warnings=errors.warnings,
    )
