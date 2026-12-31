"""The exact binomial band that the coverage tests count against."""

import math
from fractions import Fraction


def binomial_band(n: int, p: float, probability: float) -> tuple[int, int]:
    """Return the equal-tailed exact binomial band ``[lo, hi]`` holding ``probability``.

    With ``tail = (1 - probability) / 2``: ``P(K < lo) <= tail < P(K <= lo)`` and
    ``P(K > hi) <= tail < P(K >= hi)``. Computed exactly in integer arithmetic, each mass scaled
    by ``b ** n`` for ``p = a / b``, so the counts of a few thousand trials do not overflow a float
    and no tail is rounded.

    Args:
        n (int): Number of trials.
        p (float): Success probability.
        probability (float): Probability the band holds, strictly between 0 and 1.

    Returns:
        tuple[int, int]: The lowest and highest count inside the band.
    """
    success, held = Fraction(p), Fraction(probability)
    a, b = success.numerator, success.denominator
    weights = [math.comb(n, k) * a**k * (b - a) ** (n - k) for k in range(n + 1)]
    c, d = held.numerator, held.denominator
    allowed = (d - c) * b**n
    below, lo = 0, 0
    while 2 * d * (below + weights[lo]) <= allowed:
        below += weights[lo]
        lo += 1
    above, hi = 0, n
    while 2 * d * (above + weights[hi]) <= allowed:
        above += weights[hi]
        hi -= 1
    return lo, hi
