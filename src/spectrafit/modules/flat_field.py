r"""Dark and flat-field correction of an image.

With the raw frame :math:`R`, the dark frame :math:`D` and the flat frame :math:`F` each point
becomes

.. math:: T = \frac{R - D}{F - D}, \qquad
          \sigma_T^2 = \frac{\sigma_R^2 + T^2 \sigma_F^2 + (1 - T)^2 \sigma_D^2}{(F - D)^2}.

The dark frame stands in the numerator and in the denominator, so its noise enters once with the
weight :math:`1 - T` and not twice. The formula is of first order: it holds where :math:`F - D` is
many of its own standard uncertainties, and a warning names the points where it is not.

A point with :math:`F - D \le 0` is never divided. It is masked, and the report lists it. One dark
and one flat frame correct every row, so neighbouring images corrected with them share an error;
the sigma holds for one image.
"""

from typing import Final

import numpy as np
from pydantic import BaseModel, Field, PositiveFloat

from spectrafit.modules.image_common import FROZEN, ImageWarning
from spectrafit.modules.map_definition import derived_by
from spectrafit.modules.map_region import PolygonRegion, RectangleRegion, region_points
from spectrafit.prep.base import PrepInputError
from spectrafit.project.hashing import ContentHash, content_hash, stored_id
from spectrafit.project.maps import Flags, Plane, SignalMap, masked_rows

_NEAR_FRACTION: Final = 0.01  # of the median contrast, where no frame has a sigma


class FlatField(BaseModel):
    """How a dark and flat correction judges its flat frame.

    Attributes:
        near_sigmas (PositiveFloat): A contrast ``flat - dark`` below this many of its standard
            uncertainties counts as near 0. Without sigma it is 1 % of the median contrast.
    """

    model_config = FROZEN

    near_sigmas: PositiveFloat = Field(default=5.0, allow_inf_nan=False)


class FlatFieldDefinition(BaseModel):
    """What the corrected image says about its correction (`spectrafit.modules.map_definition`).

    The raw frame is the first parent of the image. A region changes no value and is not named.

    Attributes:
        near_sigmas (PositiveFloat): As in `FlatField`.
        dark (ContentHash): Id of the frame without light.
        flat (ContentHash): Id of the frame with even light.
    """

    model_config = FROZEN

    near_sigmas: PositiveFloat = Field(default=5.0, allow_inf_nan=False)
    dark: ContentHash
    flat: ContentHash


class FlatFieldReport(BaseModel):
    """What a dark and flat correction did not divide.

    Attributes:
        not_above_dark (tuple[tuple[int, int], ...]): Row and axis index of each point that is
            masked because ``flat - dark`` is 0 or negative.
        n_near_dark (int): Points that were divided although ``flat - dark`` is near 0.
        n_masked_before (int): Points that one of the frames had masked already.
    """

    model_config = FROZEN

    not_above_dark: tuple[tuple[int, int], ...] = ()
    n_near_dark: int = Field(ge=0)
    n_masked_before: int = Field(ge=0)


class FlatFieldMap(BaseModel):
    """A corrected image, not stored.

    Attributes:
        content_id (ContentHash): The id the map gets when it is stored.
        map (SignalMap): The dimensionless image; its parents are raw, dark and flat.
        report (FlatFieldReport): What was not divided, and why.
        warnings (tuple[ImageWarning, ...]): What limits the values.
    """

    model_config = FROZEN

    content_id: ContentHash
    map: SignalMap
    report: FlatFieldReport
    warnings: tuple[ImageWarning, ...] = ()


def _grid(frame: SignalMap) -> tuple[tuple[str, str, bytes], ...]:
    # names, units and exact positions of rows and axis, to compare two frames
    rows = tuple((c.name, c.unit, c.values.tobytes()) for c in frame.coordinates)
    return (*rows, (frame.axis_name, frame.axis_unit, frame.axis.tobytes()))


def _check_frames(raw: SignalMap, dark: SignalMap, flat: SignalMap) -> None:
    # three different frames of one grid and unit, with sigma in all or none
    if len({stored_id(frame) for frame in (raw, dark, flat)}) != len((raw, dark, flat)):
        problem = "two of the three frames are the same document"
        raise PrepInputError(problem, "pass three different frames: raw, dark, flat")
    for name, frame in (("dark", dark), ("flat", flat)):
        same = _grid(frame) == _grid(raw)
        if not (same and frame.value_unit == raw.value_unit):
            problem = f"the {name} frame has another grid or unit than the raw one"
            raise PrepInputError(problem, "pass frames of one detector in one unit")
        if bool(frame.sigma) != bool(raw.sigma):
            problem = f"only one of the raw and the {name} frame has a sigma"
            raise PrepInputError(problem, "give all three frames a sigma, or none")
    if any(f.sigma_correlated or f.scale_sigma is not None for f in (raw, dark, flat)):
        problem = "a frame was processed: its points or rows share an uncertainty"
        raise PrepInputError(problem, "correct the frames as they were measured")


def _near(contrast: Plane, positive: Flags, spread: Plane | None, limit: float) -> Flags:
    # where a positive contrast is too small for a first-order sigma
    if spread is not None:
        return positive & (contrast < limit * spread)
    known = contrast[positive]
    return positive & (contrast < _NEAR_FRACTION * (np.median(known) if known.size else 0.0))


def flat_field(
    raw: SignalMap,
    dark: SignalMap,
    flat: SignalMap,
    *,
    step: FlatField | None = None,
    region: RectangleRegion | PolygonRegion | None = None,
) -> FlatFieldMap:
    """Correct an image with a dark and a flat frame.

    The parents of the result are raw, dark and flat, in this order, and its definition names the
    dark and the flat frame by their ids.

    Args:
        raw (SignalMap): The image.
        dark (SignalMap): The frame without light, on the same grid.
        flat (SignalMap): The frame with even light, on the same grid.
        step (FlatField | None): When a contrast counts as near 0; None for the default.
        region (RectangleRegion | PolygonRegion | None): Part of the image to warn about; None
            for all of it. It changes no value.

    Returns:
        FlatFieldMap: ``(raw - dark) / (flat - dark)``, the masked points with their reason, and a
            warning if a point of the region has a contrast at or near 0.

    Raises:
        PrepInputError: If the frames differ in grid or unit, only some have a sigma, two are the
            same document, or one was processed before.
    """  # noqa: DOC502  # raised by _check_frames
    chosen = FlatField() if step is None else step
    _check_frames(raw, dark, flat)
    before = raw.masked_plane() | dark.masked_plane() | flat.masked_plane()
    signal, contrast = raw.plane() - dark.plane(), flat.plane() - dark.plane()
    positive = ~before & (contrast > 0.0)
    divisor = np.where(positive, contrast, np.nan)
    values = signal / divisor
    sigmas = [frame.sigma_plane() for frame in (raw, dark, flat)]
    sigma = spread = None
    if (
        (r := sigmas[0]) is not None
        and (d := sigmas[1]) is not None
        and (f := sigmas[2]) is not None
    ):
        sigma = np.sqrt(r**2 + (values * f) ** 2 + ((1.0 - values) * d) ** 2) / divisor
        spread = np.hypot(f, d)
    near = _near(contrast, positive, spread, chosen.near_sigmas)
    refused = ~before & ~positive
    looked_at = np.ones_like(before) if region is None else region_points(raw, region)
    zeros, close = int((refused & looked_at).sum()), int((near & looked_at).sum())
    warnings: tuple[ImageWarning, ...] = ()
    if zeros or close:
        message = f"flat - dark is not positive at {zeros} points (masked) and near 0 at {close}"
        warnings = (ImageWarning(kind="flat_near_dark", message=message),)
    parents = tuple(stored_id(frame) for frame in (raw, dark, flat))
    definition = FlatFieldDefinition(
        near_sigmas=chosen.near_sigmas, dark=parents[1], flat=parents[2]
    )
    by = derived_by("flat_field", definition, raw.metadata.without_declared_noise())
    derived = SignalMap(
        parents=parents,
        operation=by.operation,
        coordinates=raw.coordinates,
        axis_name=raw.axis_name,
        axis=raw.axis,
        axis_unit=raw.axis_unit,
        value_unit="1",
        values=tuple(values),
        sigma=() if sigma is None else tuple(sigma),
        masked=masked_rows(~positive),
        conditions=raw.conditions,
        metadata=by.metadata,
    )
    report = FlatFieldReport(
        not_above_dark=tuple((int(i), int(j)) for i, j in zip(*np.nonzero(refused), strict=True)),
        n_near_dark=int(near.sum()),
        n_masked_before=int(before.sum()),
    )
    return FlatFieldMap(
        content_id=content_hash(derived), map=derived, report=report, warnings=warnings
    )
