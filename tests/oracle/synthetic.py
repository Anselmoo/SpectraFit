"""Seeded synthetic spectra for the engine tests.

`bounded_set_b` is the bounded synthetic set used to calibrate the stationarity tolerance:
two Gaussians (100, 40, 4) and (60, 55, 6) on the background 10 + 0.05 x,
401 points on [0, 100], sigma = 0.2 + 0.01 f_true (S/N 74 and 65 at the peaks), and a third,
absent Gaussian at 80 with width 4 (true amplitude 0, amplitude >= 0, centre and width fixed).
Amplitudes are bounded below by 0 and widths by 0.1. The noise and the perturbed start are
drawn in a fixed order from ``numpy.random.default_rng([20261111, 1, seed])``: first the noise
vector, then one start value per parameter in the order of `SET_B_TRUE`.
"""

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict

from spectrafit.fitting import FitData
from spectrafit.model.components import FitModel, GaussianPeak, LinearBackground, ParameterSpec

type Vector = npt.NDArray[np.float64]

SET_B_X: Vector = np.linspace(0.0, 100.0, 401)
#: True values in draw order (the order of the start draws).
SET_B_TRUE: dict[str, float] = {
    "bg.intercept": 10.0,
    "bg.slope": 0.05,
    "g1.amplitude": 100.0,
    "g1.center": 40.0,
    "g1.sigma": 4.0,
    "g2.amplitude": 60.0,
    "g2.center": 55.0,
    "g2.sigma": 6.0,
    "g3.amplitude": 0.0,
}
SET_B_G3_CENTER = 80.0
SET_B_G3_SIGMA = 4.0
SET_B_BASE_SEED = 20261111


class SyntheticCase(BaseModel):
    """One seeded case: data, start values and the model built from them.

    Attributes:
        seed (int): Seed index within the set.
        start (dict[str, float]): Start value per qualified name.
        data (FitData): The noisy spectrum with sigma.
        model (FitModel): The model with start values and bounds.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int
    start: dict[str, float]
    data: FitData
    model: FitModel


def set_b_truth(x: Vector = SET_B_X) -> Vector:
    """Return the noise-free set-B spectrum.

    Args:
        x (Vector): Abscissa.

    Returns:
        Vector: Background plus the two present Gaussians.
    """
    t = SET_B_TRUE
    f = t["bg.intercept"] + t["bg.slope"] * x
    for g in ("g1", "g2"):
        z = (x - t[f"{g}.center"]) / t[f"{g}.sigma"]
        f = f + t[f"{g}.amplitude"] * np.exp(-0.5 * z * z)
    return f


def set_b_sigma() -> Vector:
    """Return the set-B standard uncertainty ``0.2 + 0.01 * f_true``.

    Returns:
        Vector: One sigma per point.
    """
    return 0.2 + 0.01 * set_b_truth()


def set_b_model(start: dict[str, float]) -> FitModel:
    """Return the bounded set-B model with the given start values.

    Args:
        start (dict[str, float]): A start value for every key of `SET_B_TRUE`.

    Returns:
        FitModel: bg, g1, g2, g3 in this order.
    """
    peaks = tuple(
        GaussianPeak(
            id=g,
            amplitude=ParameterSpec(value=start[f"{g}.amplitude"], min=0.0),
            center=ParameterSpec(value=start[f"{g}.center"]),
            sigma=ParameterSpec(value=start[f"{g}.sigma"], min=0.1),
        )
        for g in ("g1", "g2")
    )
    absent = GaussianPeak(
        id="g3",
        amplitude=ParameterSpec(value=start["g3.amplitude"], min=0.0),
        center=ParameterSpec(value=SET_B_G3_CENTER, vary=False),
        sigma=ParameterSpec(value=SET_B_G3_SIGMA, vary=False),
    )
    background = LinearBackground(
        id="bg",
        slope=ParameterSpec(value=start["bg.slope"]),
        intercept=ParameterSpec(value=start["bg.intercept"]),
    )
    return FitModel(components=(background, *peaks, absent))


def bounded_set_b(seed: int) -> SyntheticCase:
    """Return case ``seed`` of the bounded synthetic set B.

    Args:
        seed (int): Seed index.

    Returns:
        SyntheticCase: Data, start and model.
    """
    rng = np.random.default_rng([SET_B_BASE_SEED, 1, seed])
    sigma = set_b_sigma()
    y = set_b_truth() + sigma * rng.standard_normal(SET_B_X.size)
    start: dict[str, float] = {}
    for key, true in SET_B_TRUE.items():
        if key.endswith(".center"):
            start[key] = true + float(rng.uniform(-2.0, 2.0))
        elif key == "g3.amplitude":
            start[key] = float(rng.uniform(0.5, 10.0))
        elif key.startswith("bg."):
            start[key] = true * (1.0 + 0.2 * float(rng.standard_normal()))
        else:
            start[key] = true * float(np.exp(0.2 * rng.standard_normal()))
    data = FitData(
        x=tuple(SET_B_X.tolist()),
        y=tuple(y.tolist()),
        sigma=tuple(sigma.tolist()),
        axis_unit="1",
        value_unit="1",
    )
    return SyntheticCase(seed=seed, start=start, data=data, model=set_b_model(start))


WIDTH_X: Vector = np.linspace(0.0, 20.0, 201)
#: True values of the width-at-bound case; the true width 1.0 lies below the bound 1.5.
WIDTH_TRUE: dict[str, float] = {
    "g.amplitude": 50.0,
    "g.center": 10.0,
    "g.sigma": 1.0,
    "bg.slope": 0.1,
    "bg.intercept": 2.0,
}
WIDTH_SIGMA_MIN = 1.5
WIDTH_BASE_SEED = 7


def width_truth(x: Vector = WIDTH_X) -> Vector:
    """Return the noise-free width-at-bound spectrum.

    Args:
        x (Vector): Abscissa.

    Returns:
        Vector: Gaussian (50, 10, 1) on the background 2 + 0.1 x.
    """
    t = WIDTH_TRUE
    z = (x - t["g.center"]) / t["g.sigma"]
    return t["g.amplitude"] * np.exp(-0.5 * z * z) + t["bg.slope"] * x + t["bg.intercept"]


def width_model(start: dict[str, float]) -> FitModel:
    """Return the width-at-bound model: amplitude >= 0, width >= 1.5, background free.

    Args:
        start (dict[str, float]): A start value for every key of `WIDTH_TRUE`.

    Returns:
        FitModel: g, bg in this order.
    """
    return FitModel(
        components=(
            GaussianPeak(
                id="g",
                amplitude=ParameterSpec(value=start["g.amplitude"], min=0.0),
                center=ParameterSpec(value=start["g.center"]),
                sigma=ParameterSpec(value=start["g.sigma"], min=WIDTH_SIGMA_MIN),
            ),
            LinearBackground(
                id="bg",
                slope=ParameterSpec(value=start["bg.slope"]),
                intercept=ParameterSpec(value=start["bg.intercept"]),
            ),
        )
    )


def width_at_bound(seed: int) -> SyntheticCase:
    """Return a case whose least-squares optimum has the width at its lower bound.

    The data are a Gaussian of width 1.0; the model bounds the width below by 1.5, so the
    optimum sits at the bound and the other four parameters are optimal given that width.
    S/N at the peak is 50 / (0.2 + 0.01 * 53) = 68. Draw order from
    ``numpy.random.default_rng([7, seed])``: noise, amplitude factor, centre shift, width shift.

    Args:
        seed (int): Seed index.

    Returns:
        SyntheticCase: Data, start and model.
    """
    rng = np.random.default_rng([WIDTH_BASE_SEED, seed])
    sigma = 0.2 + 0.01 * width_truth()
    y = width_truth() + sigma * rng.standard_normal(WIDTH_X.size)
    start = {
        "g.amplitude": 50.0 * float(np.exp(0.2 * rng.standard_normal())),
        "g.center": 10.0 + float(rng.uniform(-1.0, 1.0)),
        "g.sigma": 2.0 + float(rng.uniform(0.0, 1.0)),
        "bg.slope": 0.1,
        "bg.intercept": 2.0,
    }
    data = FitData(
        x=tuple(WIDTH_X.tolist()),
        y=tuple(y.tolist()),
        sigma=tuple(sigma.tolist()),
        axis_unit="1",
        value_unit="1",
    )
    return SyntheticCase(seed=seed, start=start, data=data, model=width_model(start))
