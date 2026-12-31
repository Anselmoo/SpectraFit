"""Synthetic signals shaped like a measured spectrum.

A measured curve gives a realistic shape. It is fitted once; the fitted parameters theta* are
then the truth, and the template model regenerates the curve under a ladder of artefacts with
known strength. A recovery test fits each rung and compares with theta*. The measured curve
itself is never the truth: it is only where theta* comes from.

The arrays come from the caller; this module reads no files.

The default ladder applies five noise stressors, each at rising strength. They are scaled to
the height ``H`` of the template's peak curve (the model without backgrounds) and to ``T``, the
maximum of the full clean curve. ``T = H`` when the caller gives no ``top``; for a
non-negative background ``B`` and positive peaks ``T = B + H`` is larger. The ladder needs a
clean curve that is not negative: Poisson rungs refuse a negative curve, and G6 needs the
variance ``a + b f`` to be positive:

- G1: Gaussian noise at S/N 200, 50 and 10 (``sigma = H / snr``);
- G5: Poisson counting noise with 1000, 100 and 20 counts at ``T`` (``scale = counts / T``);
- G6: variance ``a + b f`` with the floor ``a = (H / 200)^2`` and ``b = ((H / snr)^2 - a) / T``
  for S/N 100, 50 and 20, so the SD at the curve top ``f = T`` is ``H / snr`` and ``b > 0``
  on every rung;
- G7: AR(1) noise with S/N 50 and rho 0.3, 0.5, 0.8;
- jitter: x jitter of 0.25 and 1 axis step, with Gaussian noise at S/N 50.

G2 (overlap), G3 (shoulder), G4 (width at a bound) and G8 (dimension) are shapes, not
artefacts: a template has the shape it has, so they stay with the fixed scenarios.
"""

import math
from collections.abc import Mapping
from typing import Final, Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field

from spectrafit.errors import SpectraFitError
from spectrafit.fitting import Engine, FitData, FitRequest, FitResult, fit_spectrum
from spectrafit.fitting.engine_words import engine_text
from spectrafit.model.components import FitModel, component_parameters, qualified, tie_terms
from spectrafit.synthetic.generate import evaluate_truth
from spectrafit.synthetic.scenarios import replicate_seed
from spectrafit.synthetic.spec import (
    AR1Noise,
    AxisGrid,
    GaussianNoise,
    HeteroNoise,
    Noise,
    PoissonNoise,
    SyntheticSpec,
)

type Vector = npt.NDArray[np.float64]
"""A 1-D float64 array."""

type Stressor = Literal["G1", "G5", "G6", "G7", "jitter"]
"""Which stressor a rung applies: Gaussian, Poisson, hetero or AR(1) noise, or x jitter."""

LADDER_SEED: Final = 20261114
"""Default base seed of the ladder rungs."""


class TemplateFitError(SpectraFitError, ValueError):
    """A template cannot give a truth: the fit failed, or its endpoint is not stationary."""


class Rung(BaseModel):
    """One artefact at one strength.

    Attributes:
        stressor (Stressor): The stressor.
        label (str): Strength, for test ids and reports, e.g. ``snr=50``.
        noise (Noise): The noise model, already scaled to the template.
        x_jitter (float): SD of the x jitter in axis units, not negative.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    stressor: Stressor
    label: str = Field(min_length=1)
    noise: Noise
    x_jitter: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)


def fit_template(
    x: Vector,
    y: Vector,
    start: FitModel,
    *,
    keep: npt.NDArray[np.bool_] | None = None,
    engine: Engine | None = None,
) -> FitModel:
    """Fit a measured curve once and return the model with theta* as its values.

    Args:
        x (Vector): The measured axis.
        y (Vector): The measured values, as long as ``x``.
        start (FitModel): Components, start values and bounds.
        keep (npt.NDArray[np.bool_] | None): Points to fit; the rest (hidden, interpolated
            or clipped spans) are left out. All points by default.
        engine (Engine | None): The solver; None uses spectrafit-core.

    Returns:
        FitModel: ``start`` with every value replaced by its fitted value; bounds and vary
            flags kept.

    Raises:
        TemplateFitError: The engine reports no success, or the stationarity check fails.
    """  # noqa: DOC502  # raised by _require_usable
    mask = np.ones(x.shape, dtype=bool) if keep is None else keep
    data = FitData(
        x=tuple(x[mask].tolist()), y=tuple(y[mask].tolist()), axis_unit="1", value_unit="1"
    )
    result = fit_spectrum(FitRequest(model=start, data=data), engine=engine)
    _require_usable(result)
    return with_values(start, {p.name: p.value for p in result.outcome.parameters})


def with_values(model: FitModel, values: Mapping[str, float]) -> FitModel:
    """Return a model with new parameter values; bounds, vary flags and ties are kept.

    Args:
        model (FitModel): The model.
        values (Mapping[str, float]): New values by qualified name; others stay.

    Returns:
        FitModel: The updated model, with the ties of ``model``.
    """
    components = []
    for component in model.components:
        update = {
            name: spec.model_copy(update={"value": values[qualified(component, name)]})
            for name, spec in component_parameters(component)
            if qualified(component, name) in values
        }
        components.append(component.model_copy(update=update))
    return FitModel(components=tuple(components), ties=model.ties)


def peak_part(model: FitModel) -> FitModel:
    """Return the model without its backgrounds and steps, keeping the ties among its peaks.

    A tie that reads or sets a component outside the peaks is left out, because the reduced
    model could not name it; every other tie stays, so a tied peak is still evaluated at its
    tied value.

    Args:
        model (FitModel): The model; at least one peak component.

    Returns:
        FitModel: The components with ``ROLE == "peak"`` and the ties that touch only them.
    """
    peaks = tuple(c for c in model.components if c.ROLE == "peak")
    ids = {c.id for c in peaks}
    ties = tuple(
        tie
        for tie in model.ties
        if {(t := tie_terms(model, tie)).target_component, *t.source_components} <= ids
    )
    return FitModel(components=peaks, ties=ties)


def peak_height(model: FitModel, x: Vector, engine: Engine) -> float:
    """Return ``H``: the largest absolute value of the model without its backgrounds.

    Args:
        model (FitModel): The model; at least one peak component.
        x (Vector): Where to evaluate.
        engine (Engine): Evaluates the curve.

    Returns:
        float: ``max |peaks(x)|``.

    Raises:
        TemplateFitError: The model has no peak component.
    """
    if not any(c.ROLE == "peak" for c in model.components):
        problem = "the template model has no peak component, so its height is undefined"
        raise TemplateFitError(problem, "add at least one peak to the template model")
    return float(np.abs(evaluate_truth(peak_part(model), x, engine)).max())


def default_ladder(height: float, step: float, *, top: float | None = None) -> tuple[Rung, ...]:
    """Return the default artefact ladder for a template of peak height ``height``.

    Args:
        height (float): ``H``, positive.
        step (float): The axis step, positive.
        top (float | None): ``T``, the maximum of the full clean curve (background included),
            positive; None means ``T = H``.

    Returns:
        tuple[Rung, ...]: Fifteen rungs, G1, G5, G6, G7 and jitter in that order. The G6 floor
            is ``a = (H / 200)^2``; the G6 slope ``b = ((H / snr)^2 - a) / T`` puts the SD at
            the curve top at ``H / snr``, and ``b > 0`` for S/N 100, 50 and 20.

    Raises:
        TemplateFitError: ``height``, ``step`` or a given ``top`` is not a positive finite
            number.
    """  # noqa: DOC502  # raised by _require_positive
    _require_positive("height", height)
    _require_positive("step", step)
    if top is not None:
        _require_positive("top", top)
    peak = height if top is None else top
    rungs: list[Rung] = [
        Rung(stressor="G1", label=f"snr={snr:g}", noise=GaussianNoise(sigma=height / snr))
        for snr in (200.0, 50.0, 10.0)
    ]
    rungs += [
        Rung(stressor="G5", label=f"counts={counts:g}", noise=PoissonNoise(scale=counts / peak))
        for counts in (1000.0, 100.0, 20.0)
    ]
    floor = (height / 200.0) ** 2
    rungs += [
        Rung(
            stressor="G6",
            label=f"snr_at_peak={snr:g}",
            noise=HeteroNoise(a=floor, b=((height / snr) ** 2 - floor) / peak),
        )
        for snr in (100.0, 50.0, 20.0)
    ]
    rungs += [
        Rung(stressor="G7", label=f"rho={rho:g}", noise=AR1Noise(sigma=height / 50.0, rho=rho))
        for rho in (0.3, 0.5, 0.8)
    ]
    rungs += [
        Rung(
            stressor="jitter",
            label=f"jitter={steps:g}step",
            noise=GaussianNoise(sigma=height / 50.0),
            x_jitter=steps * step,
        )
        for steps in (0.25, 1.0)
    ]
    rungs.append(
        Rung(stressor="jitter", label="jitter=0", noise=GaussianNoise(sigma=height / 50.0))
    )
    return tuple(rungs)


def ladder_specs(
    model: FitModel,
    axis: AxisGrid,
    rungs: tuple[Rung, ...],
    *,
    replicate: int = 0,
    base_seed: int = LADDER_SEED,
) -> tuple[SyntheticSpec, ...]:
    """Return one spec per rung: the template model under that rung's artefact.

    Args:
        model (FitModel): The template model with theta* as its values.
        axis (AxisGrid): Where to sample.
        rungs (tuple[Rung, ...]): The ladder.
        replicate (int): The replicate, not negative.
        base_seed (int): The base seed; rung k uses stream k + 1.

    Returns:
        tuple[SyntheticSpec, ...]: One spec per rung, in rung order.
    """
    return tuple(
        SyntheticSpec(
            axis=axis,
            model=model,
            noise=rung.noise,
            x_jitter=rung.x_jitter,
            seed=replicate_seed(base_seed, k + 1, replicate),
            value_unit="a.u.",
        )
        for k, rung in enumerate(rungs)
    )


def _require_positive(name: str, value: float) -> None:
    """Refuse a ladder scale that is zero, negative, infinite or not a number.

    Args:
        name (str): The argument, for the failure text.
        value (float): Its value.

    Raises:
        TemplateFitError: ``value`` is not a positive finite number.
    """
    if not (math.isfinite(value) and value > 0.0):
        problem = f"the ladder {name} must be a positive finite number"
        raise TemplateFitError(problem, f"pass a positive finite {name}")


def _require_usable(result: FitResult) -> None:
    """Refuse a template fit whose endpoint cannot serve as truth.

    Args:
        result (FitResult): The template fit.

    Raises:
        TemplateFitError: No success, or the stationarity check failed.
    """
    if not result.outcome.success:
        problem = f"the template fit failed: {engine_text(result)}"
        raise TemplateFitError(problem, "change the start values, bounds or kept points")
    if not result.stationarity.passed:
        problem = "the template fit stopped at a non-stationary point"
        raise TemplateFitError(problem, "change the start values, bounds or kept points")
