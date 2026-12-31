r"""Whether spectra fitted with one noise scale differ in their noise.

A joint fit without a sigma can take one noise scale for all spectra (``common_scale``). Its error
bars then rest on the mean scatter of all spectra. What belongs to one spectrum alone, such as its
height, gets an error bar that is too small where that spectrum is noisier than the mean and too
large where it is quieter. The error bar of a shared parameter can be wrong in either direction.

**The rule.** Spectrum :math:`i` shows the variance :math:`v_i = \mathrm{rss}_i / \nu_i`, with its
spare points :math:`\nu_i`, the points less its share of the parameters. It is compared with the
variance of all other spectra together. With equal normal noise the ratio of the two follows
Fisher's F with :math:`\nu_i` and :math:`\sum_{j \ne i} \nu_j` degrees of freedom, so the limit is
wide for a short spectrum and narrow for a long one. The test is two-sided at `UNEQUAL_NOISE_ALPHA`
divided by the number of comparisons: one for two spectra, whose two ratios are the same test, and
one per spectrum for more. So at most one fit in 100 with equal noise warns.

**What it does not say.** The distribution holds for a linear model and normal, independent noise;
for a curved model it is an approximation. A spectrum the model fits worse than the others scatters
more as well, and so does one with outliers; the message says so. Noise with heavy tails gives more
false alarms than 1 in 100: about 15 with Student noise of 5 degrees of freedom. A spectrum with
less than one spare point is not judged.
"""

import math
from collections.abc import Sequence
from typing import Final

from spectrafit.fitting.types import UnequalNoiseWarning
from spectrafit.project.uncertainty import variance_ratio_tail

UNEQUAL_NOISE_ALPHA: Final = 0.01
"""Largest share of fits of spectra with equal noise that warn."""

_PAIR: Final = 2
"""Spectra of which either one against the other is the same test."""

_NAMED: Final = 5
"""Spectra the message names; it counts the others."""


def _tail(rss: Sequence[float], spare: Sequence[float], place: int) -> float:
    """Return how rarely equal noise separates one spectrum this far from all others.

    Args:
        rss (Sequence[float]): Sum of the squared residuals of each spectrum.
        spare (Sequence[float]): Spare points of each spectrum.
        place (int): The spectrum.

    Returns:
        float: The two-sided probability; 1 where the spectrum or the others have less than one
            spare point, or nothing scatters.
    """
    others = [i for i in range(len(rss)) if i != place]
    own, free = rss[place], spare[place]
    rest, rest_free = math.fsum(rss[i] for i in others), math.fsum(spare[i] for i in others)
    if min(free, rest_free) < 1.0 or own == rest == 0.0:
        return 1.0
    ratio = own / free * rest_free / rest if rest > 0.0 else math.inf
    above = variance_ratio_tail(ratio, free, rest_free)
    return min(1.0, 2.0 * min(above, 1.0 - above))


def unequal_noise_warning(
    rss: Sequence[float], spare: Sequence[float]
) -> UnequalNoiseWarning | None:
    """Warn where one noise scale does not hold for all spectra of a joint fit.

    Args:
        rss (Sequence[float]): Sum of the squared residuals of each spectrum, not weighted.
        spare (Sequence[float]): The spare points of each spectrum, in the same order.

    Returns:
        UnequalNoiseWarning | None: One warning that names every spectrum that differs from the
            others; None where the scatter agrees with one noise.

    Examples:
        >>> unequal_noise_warning((1.0, 1.4), (100.0, 100.0)) is None
        True
        >>> found = unequal_noise_warning((1.0, 4.0), (100.0, 100.0))
        >>> found.spectra, [round(ratio, 2) for ratio in found.ratios]
        ((0, 1), [0.63, 1.26])
    """
    comparisons = 1 if len(rss) == _PAIR else len(rss)
    limit = UNEQUAL_NOISE_ALPHA / comparisons
    found = [place for place in range(len(rss)) if _tail(rss, spare, place) < limit]
    if not found:
        return None
    mean = math.fsum(rss) / math.fsum(spare)
    ratios = {place: math.sqrt(rss[place] / spare[place] / mean) for place in found}
    farthest = sorted(found, key=lambda place: _tail(rss, spare, place))[:_NAMED]
    named = ", ".join(f"spectrum {place}: {ratios[place]:.2g} times" for place in sorted(farthest))
    more = f" and {len(found) - _NAMED} more" if len(found) > _NAMED else ""
    message = (
        "The noise of the spectra differs, but one noise scale was used for all. Measured by that "
        f"scale the scatter is, for {named}{more}. Where it is above 1 the error bars of that "
        "spectrum's own parameters are too small, below 1 too large, and those of shared "
        'parameters can be wrong too. Use noise_model="scale_per_spectrum", or give every spectrum '
        "a sigma. Outliers look the same, and so does a model that fits one spectrum worse than "
        "the others: check the residuals first."
    )
    return UnequalNoiseWarning(
        spectra=tuple(found), ratios=tuple(ratios[place] for place in found), message=message
    )
