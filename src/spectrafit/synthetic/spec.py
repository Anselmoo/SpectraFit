"""What a synthetic signal is made from, and what it records.

A `SyntheticSpec` is everything that determines the generated values: the axis, the model
whose parameter values are the truth, the noise model, the x jitter and the seed. There is no
default seed and no global random state. `SyntheticSignal` carries the values together with
the per-point true sigma, the clean curve, the truth and a `SyntheticProvenance` that names
everything else the bytes depend on: generator version, engine and numpy version.

Noise models and the meaning of their parameters, with ``f`` the clean curve:

- `GaussianNoise`: ``y = f + sigma * z``.
- `PoissonNoise`: ``y = Poisson(scale * f) / scale``; ``scale`` is counts per unit of ``f``,
  so ``sigma_true = sqrt(f / scale)``. ``f`` must not be negative.
- `HeteroNoise`: ``sigma_true**2 = a + b * f``, then Gaussian; ``a + b * f`` must be positive.
- `AR1Noise`: ``e_0 = sigma * z_0``, ``e_t = rho * e_(t-1) + sigma * sqrt(1 - rho**2) * z_t``;
  stationary from the first point, marginal SD ``sigma``, lag-1 correlation ``rho``.
"""

from typing import Annotated, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, model_validator

from spectrafit.fitting.types import EngineInfo
from spectrafit.model.components import FitModel
from spectrafit.project.hashing import ContentHash

SEED_MAX: Final = 2**32 - 1
"""Largest seed: seeds are uint32, so every seed survives JSON exactly."""

type FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
"""A finite float."""


class AxisGrid(BaseModel):
    """A uniform axis from ``lo`` to ``hi`` with ``n`` points, both ends included.

    Attributes:
        lo (FiniteFloat): First point.
        hi (FiniteFloat): Last point, above ``lo``.
        n (int): Number of points, at least two.
        unit (str): Axis unit.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    lo: FiniteFloat
    hi: FiniteFloat
    n: int = Field(ge=2)
    unit: str = Field(min_length=1)

    @model_validator(mode="after")
    def _ascending(self) -> Self:
        """Require ``hi > lo``.

        Returns:
            Self: The unchanged grid.

        Raises:
            ValueError: ``hi`` is not above ``lo``.
        """
        if not self.hi > self.lo:
            message = f"hi ({self.hi}) must be above lo ({self.lo})"
            raise ValueError(message)
        return self


class GaussianNoise(BaseModel):
    """Independent Gaussian noise with constant SD.

    Attributes:
        kind (Literal['gaussian']): Discriminator.
        sigma (PositiveFloat): The SD, finite.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["gaussian"] = "gaussian"
    sigma: PositiveFloat = Field(allow_inf_nan=False)


class PoissonNoise(BaseModel):
    """Counting noise: ``Poisson(scale * f) / scale``.

    Attributes:
        kind (Literal['poisson']): Discriminator.
        scale (PositiveFloat): Counts per unit of the clean curve, finite.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["poisson"] = "poisson"
    scale: PositiveFloat = Field(allow_inf_nan=False)


class HeteroNoise(BaseModel):
    """Gaussian noise with variance ``a + b * f``.

    Attributes:
        kind (Literal['hetero']): Discriminator.
        a (FiniteFloat): Constant variance, not negative.
        b (FiniteFloat): Variance per unit of the clean curve, not negative.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["hetero"] = "hetero"
    a: FiniteFloat = Field(ge=0.0)
    b: FiniteFloat = Field(ge=0.0)

    @model_validator(mode="after")
    def _some_variance(self) -> Self:
        """Refuse ``a = b = 0``, which is no noise at all.

        Returns:
            Self: The unchanged noise model.

        Raises:
            ValueError: Both terms are zero.
        """
        if self.a == 0.0 and self.b == 0.0:
            message = "a and b are both 0: use a positive a, b or both"
            raise ValueError(message)
        return self


class AR1Noise(BaseModel):
    """Stationary first-order autoregressive Gaussian noise.

    Attributes:
        kind (Literal['ar1']): Discriminator.
        sigma (PositiveFloat): Marginal SD, finite.
        rho (FiniteFloat): Lag-1 correlation, strictly between -1 and 1.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["ar1"] = "ar1"
    sigma: PositiveFloat = Field(allow_inf_nan=False)
    rho: FiniteFloat = Field(gt=-1.0, lt=1.0)


type Noise = Annotated[
    GaussianNoise | PoissonNoise | HeteroNoise | AR1Noise, Field(discriminator="kind")
]
"""One noise model, chosen by ``kind``."""


class SyntheticSpec(BaseModel):
    """Everything that determines a synthetic signal; generating it twice gives equal bytes.

    Attributes:
        schema_version (Literal[1]): Version of this spec.
        axis (AxisGrid): Where the signal is sampled; the reported axis is exact.
        model (FitModel): The model; its parameter values are the truth.
        noise (Noise): The noise model.
        x_jitter (FiniteFloat): SD of a Gaussian shift of each sampling point, in axis units,
            not negative. The model is evaluated at the shifted points; the reported axis
            stays exact.
        seed (int): Seed of the noise stream, 0 to ``SEED_MAX``; required.
        value_unit (str): Unit of the values; required, ``"1"`` for a dimensionless signal.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    axis: AxisGrid
    model: FitModel
    noise: Noise
    x_jitter: FiniteFloat = Field(default=0.0, ge=0.0)
    seed: int = Field(ge=0, le=SEED_MAX)
    value_unit: str = Field(min_length=1)


class ParameterTruth(BaseModel):
    """The true value of one model parameter.

    Attributes:
        name (str): Qualified name ``<component>.<parameter>``.
        value (FiniteFloat): The true value.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    value: FiniteFloat


class SyntheticProvenance(BaseModel):
    """What the generated bytes depend on besides the spec.

    Attributes:
        generator (Literal['spectrafit.synthetic']): The generating module.
        generator_version (str): SpectraFit version; a change is a baseline event.
        spec_digest (ContentHash): SHA-256 of the canonical JSON of the spec.
        engine (EngineInfo): The engine whose ``evaluate`` gave the clean curve.
        numpy_version (str): numpy version; the noise stream is numpy's ``PCG64`` generator.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    generator: Literal["spectrafit.synthetic"] = "spectrafit.synthetic"
    generator_version: str = Field(min_length=1)
    spec_digest: ContentHash
    engine: EngineInfo
    numpy_version: str = Field(min_length=1)


class SyntheticSignal(BaseModel):
    """A generated signal with its truth.

    Attributes:
        spec (SyntheticSpec): What it was generated from.
        axis (tuple[float, ...]): The exact sampling axis.
        values (tuple[float, ...]): The noisy values.
        sigma (tuple[float, ...]): The true per-point SD of the noise (for Poisson: at ``f``).
        clean (tuple[float, ...]): The model at the (jittered) sampling points, without noise.
        truth (tuple[ParameterTruth, ...]): The true value of every model parameter.
        provenance (SyntheticProvenance): Generator, spec digest, engine and numpy version.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    spec: SyntheticSpec
    axis: tuple[float, ...] = Field(min_length=2)
    values: tuple[float, ...] = Field(min_length=2)
    sigma: tuple[float, ...] = Field(min_length=2)
    clean: tuple[float, ...] = Field(min_length=2)
    truth: tuple[ParameterTruth, ...] = Field(min_length=1)
    provenance: SyntheticProvenance
