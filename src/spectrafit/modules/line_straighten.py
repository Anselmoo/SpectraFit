r"""Straighten a tilted or curved line in a detector image.

A spectrometer images one emission energy as a line across the rows of the detector. Without a
perfect alignment the line is tilted, and the optics bend it. `fit_line_shape` fits the centre of
the line in every row and then

.. math:: c(v) = c_0 + c_1 (v - v_0) + c_2 (v - v_0)^2

to the centres, weighted by their uncertainty; :math:`v` is the coordinate of the row and
:math:`v_0` its mean. If the centres scatter more than their uncertainty allows, the covariance
grows by the reduced chi-squared. Where noise looks like a line in a few rows, a shape can come
out although there is none, so a shape from fewer than half of the rows has a warning.
`straighten` moves each row by :math:`c_0 - c(v)`.

**Moving a row.** A shift by a part :math:`f` of a point divides each value between two neighbours,
:math:`1 - f` to one and :math:`f` to the other. Nothing is interpolated and nothing is lost: the
axis is extended so that every share has a place, and the sum of a row stays what it was. The
outermost points of a row then hold a share only. They keep it and are masked, since their height is
too low. Neighbours share noise afterwards, and the image says so (``sigma_correlated``). The line
gets wider: at most half a point adds to its standard deviation, in quadrature.

**Precision.** With :math:`n` rows and an uncertainty :math:`s` of one centre the standard error
of :math:`c_2` is about :math:`s \sqrt{180 / n} / H^2` for an image of height :math:`H`. This limits
what can be asked of a weak line.
"""

import math
from typing import Final, Literal, Self

import numpy as np
from pydantic import BaseModel, Field, FiniteFloat, PositiveFloat, model_validator

from spectrafit.fitting.seed import PeakStart
from spectrafit.modules.image_common import FROZEN, ImageWarning, Vector, image_rows
from spectrafit.modules.loss_axis import (
    AxisError,
    LineBackground,
    chi2_is_excessive,
    fit_line,
)
from spectrafit.modules.map_definition import derived_by
from spectrafit.prep.base import PrepInputError
from spectrafit.project.conditions import Condition
from spectrafit.project.hashing import (
    ContentHash,
    content_hash,
    is_known_by,
    recorded_plan_hash,
    stored_id,
)
from spectrafit.project.maps import SignalMap, masked_rows
from spectrafit.project.tiers import OperationRef, PreparedSignal
from spectrafit.schema import canonical_json

_WINDOW_WIDTHS: Final = 4.0  # half the fit window of a row, in expected widths
_STEP_RTOL: Final = 1e-6  # spread of the steps of an axis that counts as even
_SHARE_ATOL: Final = 1e-9  # part of a point below which a shift is a whole number of points


class LineSearch(BaseModel):
    """Which line is followed through the rows; lengths are in the unit of the axis.

    Attributes:
        lo (FiniteFloat): Lower end of the part of the axis that holds the line in every row.
        hi (FiniteFloat): Upper end of it, above ``lo``.
        width (PositiveFloat): Expected Gaussian width of the line (standard deviation).
        order (Literal[1, 2]): 1 fits the tilt only, 2 the curvature as well.
        background (LineBackground): What is fitted under the line in each row.
    """

    model_config = FROZEN

    lo: FiniteFloat
    hi: FiniteFloat
    width: PositiveFloat = Field(allow_inf_nan=False)
    order: Literal[1, 2] = 2
    background: LineBackground = "constant"

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        """Require ``lo < hi``.

        Returns:
            Self: The unchanged model.

        Raises:
            ValueError: If the ends are not ordered.
        """
        if not self.lo < self.hi:
            message = "the part of the axis with the line needs lo < hi"
            raise ValueError(message)
        return self


class RowCentre(BaseModel):
    """The line in one row.

    Attributes:
        row (int): Index of the row.
        at (FiniteFloat): Its coordinate.
        centre (FiniteFloat): Centre of the line on the axis.
        sigma (PositiveFloat): Standard uncertainty of the centre.
    """

    model_config = FROZEN

    row: int = Field(ge=0)
    at: FiniteFloat
    centre: FiniteFloat
    sigma: PositiveFloat = Field(allow_inf_nan=False)


class LineShape(BaseModel):
    """The fitted shape of a line.

    Attributes:
        source (ContentHash): Id of the image.
        origin (FiniteFloat): The row coordinate :math:`v_0`.
        coefficients (tuple[FiniteFloat, ...]): :math:`c_0, c_1` and with order 2 :math:`c_2`;
            empty if there were too few rows.
        sigma (tuple[float, ...]): Their standard uncertainties, in the same order.
        reduced_chi2 (float | None): Of the fit; None without degrees of freedom.
        centres (tuple[RowCentre, ...]): The rows used, in order.
        skipped (tuple[int, ...]): Rows in which no line could be fitted.
        warnings (tuple[ImageWarning, ...]): What limits the shape.
    """

    model_config = FROZEN

    source: ContentHash
    origin: FiniteFloat
    coefficients: tuple[FiniteFloat, ...] = ()
    sigma: tuple[float, ...] = ()
    reduced_chi2: float | None = None
    centres: tuple[RowCentre, ...] = ()
    skipped: tuple[int, ...] = ()
    warnings: tuple[ImageWarning, ...] = ()

    def centre_at(self, rows: Vector) -> Vector:
        """Evaluate the shape.

        Args:
            rows (Vector): Row coordinates.

        Returns:
            Vector: The centre of the line at each of them.
        """
        return np.polynomial.polynomial.polyval(rows - self.origin, np.array(self.coefficients))


class StraightenReport(BaseModel):
    """What a straightening did.

    Attributes:
        shifts (tuple[float, ...]): Distance each row was moved, in the unit of the axis.
        sum_in (float): Sum of the usable values before.
        sum_out (float): Sum of all values after, the masked shares at the ends included.
        added_points (int): Points by which the axis became longer.
    """

    model_config = FROZEN

    shifts: tuple[float, ...]
    sum_in: float
    sum_out: float
    added_points: int = Field(ge=0)


class StraightMap(BaseModel):
    """A straightened image, not stored.

    Attributes:
        content_id (ContentHash): The id the map gets when it is stored.
        map (SignalMap): The image; its parents are the image that was straightened and, if the
            shape comes from another image, that one.
        report (StraightenReport): What was moved.
    """

    model_config = FROZEN

    content_id: ContentHash
    map: SignalMap
    report: StraightenReport


def _row_signal(plane: SignalMap, source: ContentHash, row: int, at: float) -> PreparedSignal:
    # one row of the image as a spectrum
    place = Condition(name=plane.coordinates[0].name, value=at, unit=plane.coordinates[0].unit)
    return PreparedSignal(
        parents=(source,),
        operation=OperationRef(
            name="image_row",
            digest=recorded_plan_hash("image_row", canonical_json({"row": row}).decode()),
        ),
        axis=plane.axis,
        values=plane.values[row],
        axis_unit=plane.axis_unit,
        value_unit=plane.value_unit,
        sigma=plane.sigma[row] if plane.sigma else None,
        masked=plane.masked[row] if plane.masked else (),
        conditions=(place,),
    )


def _row_centre(
    plane: SignalMap, source: ContentHash, search: LineSearch, row: int, at: float
) -> RowCentre | None:
    # the line in one row, or None where none can be fitted
    free = ~plane.masked_plane()[row]
    inside = np.flatnonzero(free & (plane.axis >= search.lo) & (plane.axis <= search.hi))
    if inside.size == 0:
        return None
    heights = plane.values[row][inside]
    top = int(np.argmax(heights))
    start = PeakStart(
        index=int(inside[top]),
        center=float(plane.axis[inside[top]]),
        height=float(heights[top] - heights.min()),
        prominence=0.0,
        sigma=search.width,
    )
    half = _WINDOW_WIDTHS * search.width
    window = (start.center - half, start.center + half)
    try:
        line = fit_line(_row_signal(plane, source, row, at), start, window, search.background)
    except AxisError:
        return None
    if line.center_sigma is None or not search.lo <= line.center <= search.hi:
        return None
    return RowCentre(row=row, at=at, centre=line.center, sigma=line.center_sigma)


def fit_line_shape(plane: SignalMap, search: LineSearch) -> LineShape:
    """Follow a line through the rows of an image and fit its tilt and curvature.

    Args:
        plane (SignalMap): The image; its points need a sigma.
        search (LineSearch): Where the line is and the order of the shape.

    Returns:
        LineShape: The coefficients with their uncertainty and the centres behind them. With
            fewer rows than coefficients there are no coefficients, only a warning; with a line
            in fewer than half of the rows there are both.

    Raises:
        PrepInputError: If the image has no sigma, or its points share noise.
    """
    rows = image_rows(plane).values
    if not plane.sigma or plane.sigma_correlated:
        problem = "the line needs points with independent uncertainties"
        raise PrepInputError(problem, "pass the image as measured, with its sigma")
    source = stored_id(plane)
    found = [_row_centre(plane, source, search, k, at) for k, at in enumerate(rows.tolist())]
    centres = tuple(centre for centre in found if centre is not None)
    skipped = tuple(k for k, centre in enumerate(found) if centre is None)
    origin, wanted = float(rows.mean()), search.order + 1
    if len(centres) < wanted:
        message = f"the line was found in {len(centres)} rows, its shape has {wanted} coefficients"
        return LineShape(
            source=source,
            origin=origin,
            centres=centres,
            skipped=skipped,
            warnings=(ImageWarning(kind="too_few_lines", message=message),),
        )
    away = np.array([centre.at for centre in centres]) - origin
    size = float(np.abs(away).max())
    weight = 1.0 / np.array([centre.sigma for centre in centres])
    design = np.vander(away / size, wanted, increasing=True) * weight[:, None]
    target = np.array([centre.centre for centre in centres]) * weight
    q, r = np.linalg.qr(design)
    inverse = np.linalg.inv(r)
    solved = inverse @ (q.T @ target)
    chi2, dof = float(((target - design @ solved) ** 2).sum()), len(centres) - wanted
    grown = chi2 / dof if chi2_is_excessive(chi2, dof) else 1.0
    scale = size ** -np.arange(float(wanted))
    errors = np.sqrt((inverse**2).sum(axis=1) * grown) * scale
    warnings: tuple[ImageWarning, ...] = ()
    if 2 * len(centres) < rows.size:
        message = (
            f"the line was found in only {len(centres)} of {rows.size} rows, so its shape may "
            "follow noise: check that lo and hi of the search hold the line"
        )
        warnings = (ImageWarning(kind="too_few_lines", message=message),)
    return LineShape(
        source=source,
        origin=origin,
        coefficients=tuple((solved * scale).tolist()),
        sigma=tuple(errors.tolist()),
        reduced_chi2=chi2 / dof if dof else None,
        centres=centres,
        skipped=skipped,
        warnings=warnings,
    )


def _even_step(axis: Vector) -> float:
    # the step of an even axis; an uneven one is refused
    steps = np.diff(axis)
    step = float((axis[-1] - axis[0]) / steps.size)
    if np.abs(steps - step).max() > _STEP_RTOL * step:
        problem = "the points of the axis are not evenly spaced"
        raise PrepInputError(problem, "straighten the image over detector points, then calibrate")
    return step


def straighten(plane: SignalMap, shape: LineShape) -> StraightMap:
    """Move the rows of an image so that a line becomes straight.

    Args:
        plane (SignalMap): The image, with an evenly spaced axis.
        shape (LineShape): The shape of the line, from this image or from a calibration image with
            the same rows.

    The image holds the whole shape as its definition, the centre of every row included.

    Returns:
        StraightMap: The image on a longer axis, every value kept; the line stands at
            :math:`c_0`.

    Raises:
        PrepInputError: If the shape has no coefficients or the axis is not evenly spaced.
    """
    rows, step = image_rows(plane).values, _even_step(plane.axis)
    if not shape.coefficients:
        problem = "the shape of the line has no coefficients, it was found in too few rows"
        raise PrepInputError(problem, "widen the search, or use an image with a stronger line")
    shifts = shape.coefficients[0] - shape.centre_at(rows)
    whole = np.floor(shifts / step + _SHARE_ATOL).astype(np.int64)
    part = np.clip(shifts / step - whole, 0.0, None)
    part[part < _SHARE_ATOL] = 0.0
    before = max(0, -int(whole.min()))
    after = max(0, int((whole + (part > 0.0)).max()))
    n_points = plane.axis.size
    free, sigma = ~plane.masked_plane(), plane.sigma_plane()
    values = np.where(free, plane.plane(), 0.0)
    out = np.zeros((rows.size, before + n_points + after))
    variance, covered = np.zeros_like(out), np.zeros_like(out)
    for row in range(rows.size):
        first = before + int(whole[row])
        for offset, share in ((0, 1.0 - part[row]), (1, part[row])):
            if share == 0.0:
                continue
            place = slice(first + offset, first + offset + n_points)
            out[row, place] += share * values[row]
            covered[row, place] += share * free[row]
            if sigma is not None:
                variance[row, place] += np.where(free[row], share * sigma[row], 0.0) ** 2
    total = math.fsum(out.ravel().tolist())
    empty = covered == 0.0
    out[empty], variance[empty] = np.nan, np.nan
    own = stored_id(plane)
    other = () if is_known_by(plane, shape.source) else (shape.source,)
    by = derived_by("straighten_line", shape, plane.metadata.without_declared_noise())
    derived = SignalMap(
        parents=(own, *other),
        operation=by.operation,
        coordinates=plane.coordinates,
        axis_name=plane.axis_name,
        axis=np.concatenate(
            [
                plane.axis[0] - step * np.arange(before, 0, -1),
                plane.axis,
                plane.axis[-1] + step * np.arange(1, after + 1),
            ]
        ),
        axis_unit=plane.axis_unit,
        value_unit=plane.value_unit,
        values=tuple(out),
        sigma=() if sigma is None else tuple(np.sqrt(variance)),
        masked=masked_rows(covered < 1.0 - _SHARE_ATOL),
        scale_sigma=plane.scale_sigma,
        sigma_correlated=plane.sigma_correlated or (sigma is not None and bool(part.any())),
        conditions=plane.conditions,
        metadata=by.metadata,
    )
    report = StraightenReport(
        shifts=tuple(shifts.tolist()),
        sum_in=math.fsum(values.ravel().tolist()),
        sum_out=total,
        added_points=before + after,
    )
    return StraightMap(content_id=content_hash(derived), map=derived, report=report)
