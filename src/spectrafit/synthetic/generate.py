"""Generate a synthetic signal from its spec: a pure function of the spec and the engine.

The clean curve is ``engine.evaluate`` at the sampling points; independence from
the engine comes from the kernel oracle tests, which compare every kernel with an open-source
evaluation. The noise comes from ``numpy.random.Generator(PCG64(spec.seed))``,
never from global state, and is drawn in a fixed order:

1. when ``x_jitter > 0``, one standard normal per point, the shifts of the sampling points;
2. one draw per point for the noise: standard normals (Gaussian, hetero, AR(1)) or Poisson
   counts.

Same spec, same engine and same numpy: the same bytes. `SyntheticProvenance` records the
engine and the numpy version, because either can change the bytes while the spec stays the
same.
"""

import hashlib
from importlib.metadata import version
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt

from spectrafit.errors import SpectraFitError
from spectrafit.fitting import Engine, FitData
from spectrafit.model.components import FitModel, parameter_specs
from spectrafit.schema.canonical import canonical_json
from spectrafit.synthetic.spec import (
    AR1Noise,
    GaussianNoise,
    HeteroNoise,
    Noise,
    ParameterTruth,
    PoissonNoise,
    SyntheticProvenance,
    SyntheticSignal,
    SyntheticSpec,
)

if TYPE_CHECKING:
    from pydantic import JsonValue

type Vector = npt.NDArray[np.float64]
"""A 1-D float64 array."""


class SyntheticError(SpectraFitError, ValueError):
    """A spec cannot produce a signal: the clean curve does not suit the noise model."""


def generate(spec: SyntheticSpec, /, *, engine: Engine | None = None) -> SyntheticSignal:
    """Generate the signal a spec describes.

    Args:
        spec (SyntheticSpec): Axis, model with true values, noise, jitter and seed.
        engine (Engine | None): Evaluates the clean curve; None uses spectrafit-core.

    Returns:
        SyntheticSignal: Values, true sigma, clean curve, truth and provenance.

    Raises:
        SyntheticError: The clean curve is not finite, is negative under Poisson noise, or
            gives a non-positive variance under hetero noise.

    Examples:
        >>> from spectrafit.model.components import ConstantBackground, FitModel, ParameterSpec
        >>> from spectrafit.synthetic.spec import AxisGrid
        >>> spec = SyntheticSpec(
        ...     axis=AxisGrid(lo=0.0, hi=1.0, n=5, unit="eV"),
        ...     model=FitModel(
        ...         components=(ConstantBackground(id="c", c=ParameterSpec(value=2.0)),)
        ...     ),
        ...     noise=GaussianNoise(sigma=0.1),
        ...     seed=7,
        ...     value_unit="a.u.",
        ... )
        >>> signal = generate(spec)
        >>> signal.clean, signal.sigma
        ((2.0, 2.0, 2.0, 2.0, 2.0), (0.1, 0.1, 0.1, 0.1, 0.1))
        >>> generate(spec).values == signal.values
        True
    """  # noqa: DOC502  # SyntheticError is raised by _noisy
    if engine is None:
        from spectrafit.fitting._core import CoreEngine  # noqa: PLC0415  # lazy, as in fit_spectrum: no native extension at import

        engine = CoreEngine()
    axis = np.linspace(spec.axis.lo, spec.axis.hi, spec.axis.n)
    rng = np.random.Generator(np.random.PCG64(spec.seed))
    points = axis + spec.x_jitter * rng.standard_normal(axis.size) if spec.x_jitter else axis
    clean = evaluate_truth(spec.model, points, engine)
    values, sigma = _noisy(clean, spec.noise, rng)
    return SyntheticSignal(
        spec=spec,
        axis=tuple(axis.tolist()),
        values=tuple(values.tolist()),
        sigma=tuple(sigma.tolist()),
        clean=tuple(clean.tolist()),
        truth=truth_of(spec.model),
        provenance=SyntheticProvenance(
            generator_version=version("SpectraFit"),
            spec_digest=spec_digest(spec),
            engine=engine.info,
            numpy_version=np.__version__,
        ),
    )


def evaluate_truth(model: FitModel, points: Vector, engine: Engine) -> Vector:
    """Evaluate a model at its own parameter values.

    Args:
        model (FitModel): The model; every parameter's ``value`` is the truth.
        points (Vector): Where to evaluate, at least two points.
        engine (Engine): The engine whose ``evaluate`` is used.

    Returns:
        Vector: The clean curve, one value per point.

    Raises:
        SyntheticError: The curve is not finite somewhere, or an area ratio is tied to a peak of
            width zero.
    """
    values = {truth.name: truth.value for truth in truth_of(model)}
    zeros = tuple(np.zeros_like(points).tolist())
    data = FitData(x=tuple(points.tolist()), y=zeros, axis_unit="1", value_unit="1")
    try:
        clean = np.asarray(engine.evaluate(model, data, values), dtype=np.float64)
    except ZeroDivisionError as error:
        problem = "an area ratio is tied to a peak of width zero"
        raise SyntheticError(problem, "give the tied peak a width above zero") from error
    if not np.isfinite(clean).all():
        first = int(np.flatnonzero(~np.isfinite(clean))[0])
        problem = f"the model is not finite at point {first}"
        raise SyntheticError(problem, "check the true parameter values of the model")
    return clean


def truth_of(model: FitModel) -> tuple[ParameterTruth, ...]:
    """Return the true value of every parameter of a model, in component order.

    Args:
        model (FitModel): The model.

    Returns:
        tuple[ParameterTruth, ...]: One entry per qualified parameter name.
    """
    return tuple(
        ParameterTruth(name=name, value=spec.value) for name, spec in parameter_specs(model)
    )


def spec_digest(spec: SyntheticSpec) -> str:
    """Hash a spec: SHA-256 of its canonical JSON, defaults included.

    Args:
        spec (SyntheticSpec): The spec.

    Returns:
        str: ``sha256:`` plus 64 lowercase hex digits.
    """
    # mode="json" yields only JSON types, so the cast is exact.
    body = cast("dict[str, JsonValue]", spec.model_dump(mode="json"))
    return f"sha256:{hashlib.sha256(canonical_json(body)).hexdigest()}"


def _noisy(clean: Vector, noise: Noise, rng: np.random.Generator) -> tuple[Vector, Vector]:
    """Add noise to a clean curve and return the values with the true per-point sigma.

    Args:
        clean (Vector): The clean curve.
        noise (Noise): The noise model.
        rng (np.random.Generator): The stream, after any jitter draws.

    Returns:
        tuple[Vector, Vector]: The noisy values and the true sigma.

    Raises:
        SyntheticError: Poisson noise on a curve that is not positive (a point at 0 has a true
            sigma of 0, which no fit accepts), or a non-positive hetero variance.
    """
    match noise:
        case GaussianNoise(sigma=sigma):
            return clean + sigma * rng.standard_normal(clean.size), np.full_like(clean, sigma)
        case PoissonNoise(scale=scale):
            if (clean <= 0.0).any():
                first = int(np.flatnonzero(clean <= 0.0)[0])
                problem = f"Poisson noise needs a curve > 0; it is not positive at point {first}"
                raise SyntheticError(problem, "add a constant background or use hetero noise")
            counts = rng.poisson(scale * clean).astype(np.float64)
            return counts / scale, np.sqrt(clean / scale)
        case HeteroNoise(a=a, b=b):
            variance = a + b * clean
            if (variance <= 0.0).any():
                first = int(np.flatnonzero(variance <= 0.0)[0])
                problem = f"the variance a + b*f is not positive at point {first}"
                raise SyntheticError(problem, "raise a, or keep the curve above -a/b")
            sigma = np.sqrt(variance)
            return clean + sigma * rng.standard_normal(clean.size), sigma
        case AR1Noise(sigma=sigma, rho=rho):
            return clean + ar1(rng.standard_normal(clean.size), sigma, rho), np.full_like(
                clean, sigma
            )


def ar1(z: Vector, sigma: float, rho: float) -> Vector:
    """Turn standard normals into stationary AR(1) noise with marginal SD ``sigma``.

    Args:
        z (Vector): Standard normal draws, one per point.
        sigma (float): Marginal SD.
        rho (float): Lag-1 correlation, strictly between -1 and 1.

    Returns:
        Vector: ``e_0 = sigma z_0``, ``e_t = rho e_(t-1) + sigma sqrt(1 - rho^2) z_t``.

    Examples:
        >>> ar1(np.array([1.0, 0.0, 0.0]), 2.0, 0.5).tolist()
        [2.0, 1.0, 0.5]
    """
    innovation = sigma * np.sqrt(1.0 - rho * rho)
    out = np.empty_like(z)
    out[0] = sigma * z[0]
    for t in range(1, z.size):
        out[t] = rho * out[t - 1] + innovation * z[t]
    return out
