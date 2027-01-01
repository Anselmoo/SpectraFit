r"""Height, area and FWHM of the fitted peaks, each with its sigma or the reason there is none.

The numbers come from the engine (spectrafit-core derives them once after the fit):
the value at the fitted parameters and the delta-method standard error
:math:`\sqrt{\nabla q^\mathsf{T} C \nabla q}` over the engine's covariance :math:`C`. This
module computes no line-shape math of its own; it decides which of the engine's
standard errors SpectraFit 2 can defend and puts them on T0's scale.

The rule fails closed. A quantity keeps a `Sigma` (method ``engine_covariance``) only when

- the endpoint passes the SpectraFit 2 stationarity check, the rule the parameters' sigma
  follows too; a non-stationary endpoint gives ``non_stationary``, whatever the
  engine's success flag says,
- the engine gives a standard error for it, and
- every varied parameter it depends on shows a sigma in the fit's sigma policy
  (`FitResult.sigmas`, `spectrafit.fitting.sigma_policy`), the one rule the parameter
  rows of every door read, and has a T0 `Sigma` (`FitResult.uncertainty`): a dependency T0
  holds at a bound or excludes withholds the quantity here, though its own row may show the
  engine's sigma.

Otherwise it gets the `NoSigma` of the first reason that applies, in that order; a dependency
withheld passes on its reason. The
dependencies follow from the role of each parameter, not from line-shape math: ``height``
depends on the amplitude, ``fwhm`` on the shape parameters except the centre, ``area`` on both
(`quantity_dependencies`). A fixed or tied parameter is not varied and so not a dependency
here; the engine names a tied one (``tied_dependency``). A `Sigma` is conditional on the
parameters the engine put on a bound (`EngineOutcome.at_bound`): its covariance holds them
fixed, and a `Sigma` is given only where T0 holds the same ones (`noise_factor`).

Scale. With sigma given, the engine and T0 both take it as the truth and the engine's standard
error is used as it is, where both hold the same parameters. Without sigma both scale by
:math:`s^2 = \mathrm{RSS}/\nu`, but with another :math:`\nu`: T0 with :math:`n - k` (points
used minus varied parameters, the ``dof`` of `T0Diagnostics`), the engine with
:math:`n - h - r` (held parameters and the rank of the kept columns,
`EngineOutcome.covariance_dof`), so a parameter in the null space of the Jacobian (the width of
an absent peak) uses no degree of freedom there. The engine's standard error is multiplied by
:math:`\sqrt{\max(n - h - r, 1)/(n - k)}`, which puts it on T0's scale exactly: measured with
an absent peak overlapping a healthy one, unweighted, the factor is :math:`\sqrt{156/154}`
where the engine dropped two null directions and holds one parameter, and the scaled height
sigma then equals the T0 amplitude sigma to :math:`10^{-9}` relative. Where one null direction
mixes several parameters the rank is T0's (`engine_dof`); with two amplitudes of one shape the
engine divides by 119, not the 120 its diagonal suggests. An engine that states no such degrees
of freedom, an engine rank that stays ambiguous, a T0 result whose scaling was chosen
explicitly, or an engine that holds other parameters at a bound than T0 (with sigma given too:
the two covariances then invert different columns), gives ``not_estimated`` without sigma. The
report and batch parameter rows follow the same factor through the fit's sigma policy
(`spectrafit.fitting.sigma_policy`, `scaled_sigma`).

Agreement with T0 (measured, `tests/test_derived_quantities.py`): the height sigma equals the
T0 amplitude sigma and every sigma equals the finite-difference delta method on the T0
covariance to :math:`10^{-5}` relative (the finite-difference error), on clean fits of the
four kernels and beside an absent peak, weighted and unweighted.

Only the four kernels the engine derives quantities for get them: `GaussianPeak`,
`LorentzianPeak`, `PseudoVoigtPeak` and `TrueVoigtPeak` (`DERIVED_KINDS`). A component of one of
them whose quantity the engine did not derive (the value is not finite, or the engine derives
none) gets the value None and ``NoSigma("not_estimated")``, never NaN.
"""

import math
from collections.abc import Mapping
from typing import Final

from spectrafit.fitting.types import (
    DerivedKind,
    DerivedQuantity,
    EngineDerived,
    EngineOutcome,
    ParameterSigmas,
)
from spectrafit.model.components import (
    ComponentModel,
    Dimension,
    FitModel,
    component_parameters,
    qualified,
)
from spectrafit.prep.units import DIMENSIONLESS, unit_of
from spectrafit.project.numbers import format_value, render
from spectrafit.project.uncertainty import (
    NoSigma,
    ParameterUncertainty,
    Sigma,
    T0Diagnostics,
    Uncertainty,
    UncertaintyResult,
)

__all__ = [
    "DERIVED_KINDS",
    "DERIVED_QUANTITIES",
    "derived_quantities",
    "derived_text",
    "noise_factor",
    "quantity_dependencies",
]

DERIVED_KINDS: Final = frozenset({"gaussian", "lorentzian", "pseudo_voigt", "true_voigt"})
"""Component kinds whose height, area and FWHM the engine derives."""

DERIVED_QUANTITIES: Final[tuple[DerivedKind, ...]] = ("height", "area", "fwhm")
"""The derived quantities of one component, in the order a result lists them."""

_POSITION: Final = "center"
"""The parameter that moves a peak without changing its height, area or width."""

_DIMENSIONS: Final[Mapping[DerivedKind, Dimension]] = {
    "height": "value",
    "area": "value_times_axis",
    "fwhm": "axis",
}
"""The dimension of each quantity, from which its unit follows."""


def quantity_dependencies(
    component: ComponentModel, quantity: DerivedKind, *, varied_only: bool = True
) -> tuple[str, ...]:
    """Return the qualified names of the parameters a quantity depends on, by their role.

    Args:
        component (ComponentModel): A component of a kind in `DERIVED_KINDS`.
        quantity (DerivedKind): Which quantity: ``height`` the amplitude, ``fwhm`` the shape
            parameters but the centre, ``area`` both.
        varied_only (bool): Leave fixed and tied parameters out.

    Returns:
        tuple[str, ...]: Declaration order.
    """
    amplitude = type(component).AMPLITUDE
    names: list[str] = []
    for name, spec in component_parameters(component):
        if (varied_only and not spec.vary) or name == _POSITION:
            continue
        is_amplitude = name == amplitude
        if quantity == "area" or is_amplitude == (quantity == "height"):
            names.append(qualified(component, name))
    return tuple(names)


def engine_dof(outcome: EngineOutcome, diagnostics: T0Diagnostics) -> int | None:
    r"""Return the degrees of freedom the engine divided by, with its rank made exact.

    `EngineOutcome.covariance_dof` counts the rank :math:`r` off the positive diagonal of core's
    covariance, a lower bound: a parameter in a null direction keeps no variance. The bound is
    exact when at most one kept parameter (free, not on a bound) has none, since then every
    null direction is that one parameter (an absent peak's width). With two or more, one null
    direction may mix them (two amplitudes of one shape: rank 2, one positive diagonal entry,
    so the bound is one short). The rank is then T0's own (`T0Diagnostics.rank`), taken only
    where it lies between the bound and one below the kept count; otherwise the scales cannot
    be matched. Either way T0 must hold the same parameters as the engine, so both rank the same
    columns; where they differ there is no matching degrees of freedom.

    Args:
        outcome (EngineOutcome): The engine's outcome, with its ``covariance_dof``.
        diagnostics (T0Diagnostics): T0's diagnostics of the same fit.

    Returns:
        int | None: :math:`n - h - r` with the exact rank; None without ``covariance_dof``,
            where the held sets differ, or where the rank stays ambiguous.
    """
    if outcome.covariance_dof is None:
        return None
    if set(diagnostics.at_bound) != {b.name for b in outcome.at_bound}:
        return None
    varied = sum(p.vary for p in outcome.parameters)
    held = len(outcome.at_bound)
    used = outcome.dof + varied
    bound = used - held - outcome.covariance_dof
    kept = varied - held
    if kept - bound <= 1:
        return outcome.covariance_dof
    if not bound <= diagnostics.rank < kept:
        return None
    return used - held - diagnostics.rank


def noise_factor(outcome: EngineOutcome, uncertainty: UncertaintyResult) -> float | None:
    r"""Return the factor that puts the engine's standard error on T0's scale.

    Args:
        outcome (EngineOutcome): The engine's outcome, with its ``covariance_dof``.
        uncertainty (UncertaintyResult): The T0 uncertainty of the same fit.

    The engine's and T0's held sets must agree first, under either scaling. Where the engine
    keeps a parameter T0 holds (or the reverse) the two covariances invert different column
    sets, and no factor turns one into the other: an absent peak T0 holds whose columns the
    engine keeps at about 1e-72 (condition 2e73) moved the engine's error of a healthy
    background by +1.58 % against T0 and an independent NumPy oracle.

    Args:
        outcome (EngineOutcome): The engine's outcome, with its ``covariance_dof``.
        uncertainty (UncertaintyResult): The T0 uncertainty of the same fit.

    Returns:
        float | None: 1 under absolute scaling; :math:`\sqrt{\max(\nu_e, 1)/\nu_{T0}}` under
            the default scaled rule, :math:`\nu_e` from `engine_dof`; None where the two scales
            cannot be matched (no T0 diagnostics, held sets that differ, an explicit scaling, no
            or an ambiguous engine degrees of freedom, or T0 without a positive ``dof``).
    """
    diagnostics = uncertainty.diagnostics
    if not isinstance(diagnostics, T0Diagnostics):
        return None
    if set(diagnostics.at_bound) != {bound.name for bound in outcome.at_bound}:
        return None
    if diagnostics.scaling == "absolute":
        return 1.0
    if diagnostics.scaling_rule == "explicit" or diagnostics.dof < 1:
        return None
    nu = engine_dof(outcome, diagnostics)
    if nu is None:
        return None
    return math.sqrt(max(nu, 1) / diagnostics.dof)


def scaled_sigma(engine_sigma: float | None, factor: float | None) -> float | None:
    r"""Return an engine standard error on T0's scale, the rule every parameter row follows.

    The sigma policy (`spectrafit.fitting.sigma_policy`), which every door's parameter rows
    read, shows a parameter's engine standard error times `noise_factor`, as the derived
    quantities do, so that an unweighted fit with a held or rank-deficient
    parameter shows the error over T0's :math:`n - k`, not the engine's :math:`n - h - r`.
    A factor of exactly 1 (absolute scaling, or equal degrees of freedom) keeps the
    engine's number bit for bit.

    Args:
        engine_sigma (float | None): The engine's standard error; None where it gives none.
        factor (float | None): `noise_factor` of the fit; None where the scales cannot be
            matched.

    Returns:
        float | None: ``engine_sigma * factor``; None where either is None.

    Examples:
        >>> scaled_sigma(0.5, 2.0), scaled_sigma(0.5, None), scaled_sigma(None, 2.0)
        (1.0, None, None)
    """
    if engine_sigma is None or factor is None:
        return None
    return engine_sigma * factor


def _gate(
    entry: EngineDerived,
    dependencies: tuple[str, ...],
    t0: Mapping[str, ParameterUncertainty],
    outcome: EngineOutcome,
    sigmas: ParameterSigmas,
) -> tuple[Uncertainty, tuple[str, ...]]:
    """Decide the sigma of one derived quantity and what it is conditional on.

    Each dependency is read from the fit's sigma policy (`FitResult.sigmas`) first: one
    that shows no sigma there withholds the quantity's sigma with the same reason. A dependency
    T0 itself gives no sigma (held at a bound or excluded) withholds it too, a rule only the
    derived quantities keep. A shown sigma is conditional on the parameters the engine put on a
    bound, whose columns the engine's covariance holds fixed.

    Args:
        entry (EngineDerived): What the engine derived.
        dependencies (tuple[str, ...]): The varied parameters the quantity depends on.
        t0 (Mapping[str, ParameterUncertainty]): The T0 uncertainty by parameter name.
        outcome (EngineOutcome): The engine's outcome, for the parameters it held.
        sigmas (ParameterSigmas): The sigma policy of the fit.

    Returns:
        tuple[Uncertainty, tuple[str, ...]]: The sigma, and the sorted parameters it is
            conditional on (empty for a `NoSigma`).
    """
    if entry.reason is not None or entry.engine_sigma is None:
        return NoSigma(reason=entry.reason or "not_estimated"), ()
    decided = {item.name: item.sigma for item in sigmas.parameters}
    for name in dependencies:
        sigma = decided.get(name, NoSigma(reason="not_estimated"))
        if isinstance(sigma, NoSigma):
            return sigma, ()
        parameter = t0.get(name)
        if parameter is not None and isinstance(parameter.sigma, NoSigma):
            return parameter.sigma, ()
    if sigmas.factor is None:
        return NoSigma(reason="not_estimated"), ()
    held = tuple(sorted({bound.name for bound in outcome.at_bound}))
    return Sigma(value=entry.engine_sigma * sigmas.factor, method="engine_covariance"), held


def derived_quantities(  # noqa: PLR0913  # one keyword per fact the gate reads
    model: FitModel,
    outcome: EngineOutcome,
    uncertainty: UncertaintyResult,
    *,
    sigmas: ParameterSigmas,
    axis_unit: str,
    value_unit: str,
    stationary: bool = True,
) -> tuple[DerivedQuantity, ...]:
    """Give the height, area and FWHM of every peak component the engine derives them for.

    Args:
        model (FitModel): The fitted model.
        outcome (EngineOutcome): The engine's outcome with its derived quantities.
        uncertainty (UncertaintyResult): The T0 uncertainty of the same fit.
        sigmas (ParameterSigmas): The sigma policy of the same fit (`FitResult.sigmas`), from
            which each quantity reads its dependencies, the factor and the held parameters.
        axis_unit (str): Unit of the data's axis.
        value_unit (str): Unit of the data's values.
        stationary (bool): Whether the endpoint passed the SpectraFit 2 stationarity check;
            False gives every quantity ``non_stationary``.

    Returns:
        tuple[DerivedQuantity, ...]: Per component of a kind in `DERIVED_KINDS`, model order,
            its quantities in `DERIVED_QUANTITIES` order; empty for a model without one.
    """
    t0 = {parameter.name: parameter for parameter in uncertainty.parameters}
    quantities: list[DerivedQuantity] = []
    for component in model.components:
        if component.kind not in DERIVED_KINDS:
            continue
        for quantity in DERIVED_QUANTITIES:
            unit = unit_of(_DIMENSIONS[quantity], axis_unit=axis_unit, value_unit=value_unit)
            entry = outcome.derived_entry(component.id, quantity)
            sigma: Uncertainty
            confirmed_by = None
            if entry is None:
                sigma, value, held = NoSigma(reason="not_estimated"), None, ()
            elif not stationary:
                sigma, value, held = NoSigma(reason="non_stationary"), entry.value, ()
            else:
                deps = quantity_dependencies(component, quantity)
                sigma, held = _gate(entry, deps, t0, outcome, sigmas)
                value = entry.value
                if isinstance(sigma, Sigma):
                    confirmed_by = entry.confirmed_by
            quantities.append(
                DerivedQuantity(
                    component=component.id,
                    quantity=quantity,
                    value=value,
                    sigma=sigma,
                    unit=unit,
                    conditional_on=held,
                    confirmed_by=confirmed_by,
                )
            )
    return tuple(quantities)


def derived_text(quantity: DerivedQuantity) -> str:
    r"""Write a derived quantity for a reader: its value and sigma, or the reason there is none.

    The one text the report and the notebook show; a unit that is
    empty or the dimensionless ``"1"`` is not shown.

    Args:
        quantity (DerivedQuantity): The quantity.

    Returns:
        str: `format_value` in the ``plusminus`` style, then a note where the sigma came
            from a confirming solve; for a quantity without a value, ``not derived`` and the
            reason of its `NoSigma`.

    Examples:
        >>> sigma = Sigma(value=0.05, method="engine_covariance")
        >>> derived_text(
        ...     DerivedQuantity(component="g", quantity="area", value=3.5, sigma=sigma, unit="1")
        ... )
        '3.500 ± 0.050'
        >>> missing = NoSigma(reason="not_estimated")
        >>> print(
        ...     derived_text(
        ...         DerivedQuantity(
        ...             component="g", quantity="area", value=None, sigma=missing, unit="1"
        ...         )
        ...     )
        ... )
        not derived (... not available: not_estimated)
    """
    if quantity.value is None:
        reason = quantity.sigma.reason if isinstance(quantity.sigma, NoSigma) else "not_estimated"
        return f"not derived (\u03c3 not available: {reason})"
    shown = None if quantity.unit in {"", DIMENSIONLESS} else quantity.unit
    text = render(format_value(quantity.value, quantity.sigma, unit=shown), "plusminus")
    if quantity.confirmed_by is not None:
        text += " (\u03c3 from a confirming solve)"
    return text
