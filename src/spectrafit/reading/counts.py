r"""The sigma of values a user declares as raw counts.

A count :math:`y` of a Poisson process has the variance of its mean, which the count itself
estimates, so the sigma is :math:`\sqrt{\max(y, 1)}`; the floor of 1 gives a point without a
count a finite weight. This holds for raw counts only. A rate, a normalised or a
background-subtracted spectrum has another noise, and a negative or fractional value shows that
the values are one of these, so it is refused and nothing is guessed. The check sees the parsed
float64, so a fraction below its resolution passes. Where the counts are too low for this
weighting the fit says so (`spectrafit.fitting.counting`).
"""

import numpy as np
import numpy.typing as npt

from spectrafit.reading._files import ReadError


def counting_sigma(
    axis: npt.NDArray[np.float64], values: npt.NDArray[np.float64], where: str
) -> npt.NDArray[np.float64]:
    r"""Return :math:`\sqrt{\max(y, 1)}` for every point, or refuse values that are no counts.

    Args:
        axis (npt.NDArray[np.float64]): The axis, one entry per value, to name a point by.
        values (npt.NDArray[np.float64]): The values declared as counts.
        where (str): What the values are, for the message, e.g. ``"column 2 ('counts')"``.

    Returns:
        npt.NDArray[np.float64]: One sigma per value, at least 1.

    Raises:
        ReadError: If a value is negative, not a whole number or not finite; the message names
            the first such point, counted from 1, with its axis value.

    Examples:
        >>> counting_sigma(np.array([7.0, 8.0]), np.array([0.0, 4.0]), "column 2").tolist()
        [1.0, 2.0]
    """
    whole = np.isfinite(values) & (values >= 0.0) & (np.floor(values) == values)
    if not whole.all():
        index = int(np.flatnonzero(~whole)[0])
        value = float(values[index])
        if not np.isfinite(value):
            fault = "is not finite"
        else:
            fault = "is negative" if value < 0.0 else "is not a whole number"
        problem = (
            f"{where}: point {index + 1} (axis {float(axis[index])!r}) {fault}: {value!r}, so the "
            "values are not raw counts"
        )
        raise ReadError(problem, "read the raw counts, or leave out noise for other values")
    return np.sqrt(np.maximum(values, 1.0))
