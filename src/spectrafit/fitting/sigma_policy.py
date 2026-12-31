"""The one rule that decides which parameter sigma every door of a fit shows.

A fit has two covariances: the engine's (spectrafit-core's standard errors) and SpectraFit 2's
own T0 (`FitResult.uncertainty`). One rule picks from them for every door, so that no two doors
show a different sigma or mark for a parameter. `parameter_sigmas` decides once per fit;
`FitResult.sigmas` stores the decision, and the report and batch rows, the stored `ModelledResult`,
the notebook view, the JSON of the MCP door and the derived-quantity gate read it.

The rule, per parameter, the first that applies:

1. a parameter that the fit did not vary shows ``tied`` where it follows another one or a condition,
   and ``fixed`` where its value was set. The engine's own number for a tied parameter is not
   shown: the error is stated once, at the parameter it follows;
2. a standard error the engine withholds shows the engine's reason (its ``missing_sigma``),
   or ``no_covariance`` where it states none;
3. a parameter T0 calls ``rank_deficient`` shows that reason, whatever the engine's number;
   one T0 does not list at all shows ``not_estimated`` (a valid `FitResult`
   lists every parameter, so this only fails a hand-built pair closed);
4. a sigma that is numerically zero at its value shows ``zero_sigma`` and no number
   (`is_zero_error`): no door shows a 0 or a sigma of 1e-300 as if it were measured; the test
   is applied to the number that would be shown, the engine's error or, under 5, T0's;
5. where the engine's scale cannot be matched to T0's (`noise_factor` is None) it shows T0's
   own sigma of the parameter, labelled with T0's method (``t0_covariance_scaled``, or
   ``t0_covariance_absolute`` where absolute scaling fails to match because the engine and T0
   hold different parameters at a bound), or T0's reason where T0 gives none;
   ``not_estimated`` where the uncertainty carries no T0 diagnostics;
6. otherwise it shows the engine's standard error times `noise_factor` (`scaled_sigma`),
   method ``engine_covariance``, on T0's degrees of freedom.

The engine's shown sigma is conditional on every parameter held at a bound but its own. It is
shown only where the engine (`EngineOutcome.at_bound`) and T0 (`T0Diagnostics.at_bound`) hold
the same parameters (where they differ the scales cannot be matched and rule 5
applies), so the union of both held sets is that one set; T0's own sigma, shown under 5, is
conditional only on those T0 holds. The policy adds no stationarity gate of its own: where the
engine gives no covariance at an end point it does not call stationary, rule 2 shows
``no_covariance``; an error the engine does give is shown as above, and the derived quantities alone
say ``non_stationary``.

For data without a sigma each entry also carries the robust (HC0) standard error T0 already
stored (`robust_error`), or the reason there is none; it never changes the
sigma beside it. `robust_text`, `with_robust` and `ROBUST_NOTE` are the one wording of the doors.
"""

import math
import sys
from typing import Final

from spectrafit.fitting.derived import noise_factor, scaled_sigma
from spectrafit.fitting.types import (
    ROBUST_LABEL,
    EngineOutcome,
    FitResult,
    JointFitResult,
    ParameterSigma,
    ParameterSigmas,
    RobustError,
)
from spectrafit.model.components import (
    FittedParameter,
    component_parameters,
    qualified,
    tie_terms,
)
from spectrafit.prep.units import DIMENSIONLESS
from spectrafit.project.numbers import Formatted, StatedSigma, format_value, render
from spectrafit.project.tiers import ParameterValue
from spectrafit.project.uncertainty import (
    NoCovariance,
    NoSigma,
    NoSigmaReason,
    Sigma,
    T0Diagnostics,
    Uncertainty,
    UncertaintyResult,
)
from spectrafit.signal.zero import EPS, is_zero

__all__ = [
    "ROBUST_NOTE",
    "is_zero_error",
    "parameter_sigmas",
    "parameter_text",
    "robust_error",
    "robust_text",
    "stored_parameter",
    "tied_parameters",
    "with_robust",
]

ROBUST_NOTE: Final = (
    f"The {ROBUST_LABEL} standard error allows for noise whose size changes along the spectrum; "
    "it does not repair correlated noise or a wrong model. For a peak sampled by only a few points "
    "it is far too small."
)
"""What a door prints once beside its robust errors.

The last sentence: a fit passes close to each of the two or three points that carry a narrow
peak, and HC0 takes the size of the noise from these residuals. With Poisson counts, a width of
0.09 and a step of 0.125, its 68 % interval of the position holds the truth in 17 % of the fits.
"""


def _t0_verdicts(uncertainty: UncertaintyResult) -> dict[str, bool]:
    """Return, for each parameter T0 lists, whether T0 calls it rank deficient.

    Args:
        uncertainty (UncertaintyResult): The T0 result of the fit.

    Returns:
        dict[str, bool]: By qualified name; True for a `NoSigma` with ``rank_deficient``.
    """
    return {
        entry.name: isinstance(entry.sigma, NoSigma) and entry.sigma.reason == "rank_deficient"
        for entry in uncertainty.parameters
    }


def is_zero_error(sigma: float, value: float) -> bool:
    r"""Tell whether a standard error is numerically zero at its parameter's value.

    The rule is the scale-aware zero test of `spectrafit.signal.zero` with the value as the
    scale, :math:`|s| \le \varepsilon\,|v|`, about one unit in the last place of :math:`v`
    (not half of one: at :math:`v = 7112` an :math:`s` of 9.1e-13 is withheld though
    :math:`v + s \ne v`), and, for a value at or near zero, the floor of the engine's derived
    errors (`spectrafit.fitting._core.derived_entries`): an error below the smallest normal
    float (zero or subnormal). It tells a numerically zero sigma, a float artefact, from a
    measured one; it does not judge the resolution of the data. Because the scale is the
    value itself, the threshold of a position parameter (a centre) depends on where the axis
    has its origin. At a value of exactly 0 only the floor applies, so a sigma such as 1e-300
    there is shown; the policy has no axis scale to judge it by.

    Args:
        sigma (float): The engine's standard error, not negative.
        value (float): The fitted value.

    Returns:
        bool: True where the error is zero to the resolution of the value.

    Examples:
        >>> is_zero_error(0.0, 3.5), is_zero_error(1e-300, 3.5), is_zero_error(1e-9, 7112.0)
        (True, True, False)
        >>> is_zero_error(5e-324, 0.0), is_zero_error(1e-300, 0.0)
        (True, False)
    """
    return sigma < sys.float_info.min or is_zero(sigma, abs(value), EPS)


def _t0_held(uncertainty: UncertaintyResult) -> tuple[str, ...]:
    """Return the parameters T0 holds at a bound, sorted.

    Args:
        uncertainty (UncertaintyResult): The T0 result of the fit.

    Returns:
        tuple[str, ...]: T0's ``at_bound``; empty without T0 diagnostics.
    """
    diagnostics = uncertainty.diagnostics
    return tuple(sorted(diagnostics.at_bound)) if isinstance(diagnostics, T0Diagnostics) else ()


def _marks(
    name: str, sigma: Uncertainty, held: tuple[str, ...], t0_held: tuple[str, ...]
) -> tuple[str, ...]:
    """Return the parameters a shown sigma is conditional on.

    The engine's covariance and T0's each hold their own bound parameters fixed. The engine's
    sigma is marked with every parameter held by either; it is shown only where both hold the same
    parameters, so the union equals either set. T0's own sigma, shown where the scales cannot be
    matched, is conditional only on what T0 holds, so a parameter only the engine holds does not
    mark it.

    Args:
        name (str): The parameter.
        sigma (Uncertainty): The sigma the policy shows for it.
        held (tuple[str, ...]): The union held set, sorted.
        t0_held (tuple[str, ...]): T0's held set, sorted.

    Returns:
        tuple[str, ...]: The marks, sorted, without the parameter itself; empty for a `NoSigma`.
    """
    if not isinstance(sigma, Sigma):
        return ()
    source = held if sigma.method == "engine_covariance" else t0_held
    return tuple(other for other in source if other != name)


def _held(outcome: EngineOutcome, uncertainty: UncertaintyResult) -> tuple[str, ...]:
    """Return the parameters held at a bound by the engine or by T0, sorted.

    Args:
        outcome (EngineOutcome): The engine's outcome.
        uncertainty (UncertaintyResult): The T0 result of the same fit.

    Returns:
        tuple[str, ...]: The union of the engine's ``at_bound`` and T0's ``at_bound``.
    """
    engine = {bound.name for bound in outcome.at_bound}
    diagnostics = uncertainty.diagnostics
    t0 = set(diagnostics.at_bound) if isinstance(diagnostics, T0Diagnostics) else set()
    return tuple(sorted(engine | t0))


def _is_tied(engine_reason: NoSigmaReason | None, t0_sigma: Uncertainty | None) -> bool:
    """Tell whether a parameter follows another one, by what the engine or T0 says of it.

    Both know the ties of the model. The engine states no reason where it gives the parameter an
    error, and an uncertainty that is not T0's says nothing, so either one is enough.

    Args:
        engine_reason (NoSigmaReason | None): The engine's reason that it has no standard error.
        t0_sigma (Uncertainty | None): T0's own sigma of the parameter, or its reason.

    Returns:
        bool: True where one of them says ``tied``.
    """
    return engine_reason == "tied" or (isinstance(t0_sigma, NoSigma) and t0_sigma.reason == "tied")


def _withheld(
    parameter: FittedParameter,
    engine_reason: NoSigmaReason | None,
    *,
    tied: bool,
    t0_rank_deficient: bool | None,
    factor: float | None,
) -> NoSigmaReason | None:
    """Return the reason a parameter shows no sigma, by the rule of the module.

    Args:
        parameter (FittedParameter): The parameter as the engine returned it.
        engine_reason (NoSigmaReason | None): The engine's reason that it has no standard
            error; None where the engine states none.
        tied (bool): Whether the parameter follows another one (`_is_tied`).
        t0_rank_deficient (bool | None): Whether T0 gives the parameter ``rank_deficient``;
            None where T0 does not list it.
        factor (float | None): `noise_factor` of the fit; None where T0's own sigma is shown,
            and then the zero floor is judged on that sigma (`_sigma`), not on the engine's.

    Returns:
        NoSigmaReason | None: ``tied``, ``fixed``, the engine's reason, ``no_covariance``,
            ``not_estimated``, ``rank_deficient`` or ``zero_sigma``; None where the parameter
            shows a sigma (`_sigma` decides which).
    """
    if not parameter.vary:
        return "tied" if tied else "fixed"
    if parameter.engine_sigma is None:
        return engine_reason or "no_covariance"
    if t0_rank_deficient is None:
        return "not_estimated"
    if t0_rank_deficient:
        return "rank_deficient"
    if factor is not None and is_zero_error(parameter.engine_sigma, parameter.value):
        return "zero_sigma"
    return None


def _sigma(
    parameter: FittedParameter,
    reason: NoSigmaReason | None,
    factor: float | None,
    t0_sigma: Uncertainty | None,
) -> Uncertainty:
    """Return the sigma a parameter shows, or the reason there is none.

    Args:
        parameter (FittedParameter): The parameter as the engine returned it.
        reason (NoSigmaReason | None): `_withheld` of the parameter.
        factor (float | None): `noise_factor` of the fit.
        t0_sigma (Uncertainty | None): T0's own sigma of the parameter; None where the
            uncertainty carries no T0 diagnostics.

    Returns:
        Uncertainty: `NoSigma` with the reason; else, with a factor, `Sigma` of the engine's
            error times the factor (`scaled_sigma`), method ``engine_covariance``; without
            one, T0's own sigma as T0 states it (``not_estimated`` without T0).
    """
    if reason is None and factor is None:
        return _t0_shown(parameter.value, t0_sigma)
    scaled = scaled_sigma(parameter.engine_sigma, factor)
    if reason is not None or scaled is None:
        return NoSigma(reason=reason or "not_estimated")
    return Sigma(value=scaled, method="engine_covariance")


def _t0_shown(value: float, t0_sigma: Uncertainty | None) -> Uncertainty:
    """Return T0's own sigma as the policy shows it, under the zero floor of rule 4.

    Args:
        value (float): The fitted value.
        t0_sigma (Uncertainty | None): T0's sigma of the parameter; None without T0.

    Returns:
        Uncertainty: ``not_estimated`` without T0; ``zero_sigma`` for a T0 sigma that is zero
            to the value (`is_zero_error`); else T0's sigma or reason as T0 states it, with
            its method.
    """
    if t0_sigma is None:
        return NoSigma(reason="not_estimated")
    if isinstance(t0_sigma, Sigma) and is_zero_error(t0_sigma.value, value):
        return NoSigma(reason="zero_sigma")
    return t0_sigma


def _t0_sigmas(uncertainty: UncertaintyResult) -> dict[str, Uncertainty]:
    """Return T0's own sigma of each parameter it lists, where the uncertainty is T0's.

    Args:
        uncertainty (UncertaintyResult): The uncertainty of the fit.

    Returns:
        dict[str, Uncertainty]: By qualified name; empty where the diagnostics are not T0's.
    """
    if not isinstance(uncertainty.diagnostics, T0Diagnostics):
        return {}
    return {entry.name: entry.sigma for entry in uncertainty.parameters}


def _without_sigma(uncertainty: UncertaintyResult) -> bool:
    """Tell whether T0 says that the data had no sigma.

    The default rule scales exactly the data without a sigma, and `fit_spectrum` always applies
    it. A scaling the caller chose says nothing about the data, so it shows no robust error.

    Args:
        uncertainty (UncertaintyResult): The uncertainty of the fit.

    Returns:
        bool: True for T0 diagnostics scaled by the default rule.
    """
    diagnostics = uncertainty.diagnostics
    return (
        isinstance(diagnostics, T0Diagnostics)
        and diagnostics.scaling == "scaled"
        and diagnostics.scaling_rule != "explicit"
    )


def _sandwich_variance(name: str, uncertainty: UncertaintyResult) -> float | NoSigmaReason:
    """Return a parameter's variance in the stored HC0 sandwich, or why there is none.

    Args:
        name (str): Qualified parameter name.
        uncertainty (UncertaintyResult): The T0 result of the fit.

    Returns:
        float | NoSigmaReason: The diagonal entry; else T0's own reason for the parameter,
            ``rank_deficient`` for an identified parameter of a rank-deficient fit (T0 forms no
            sandwich there), ``model_not_finite`` for a sandwich that overflowed, and
            ``not_estimated`` where the sandwich does not list the parameter or T0 could not
            resolve a derivative (``derivative_unresolved``), which every entry rests on.
    """
    diagnostics = uncertainty.diagnostics
    if not isinstance(diagnostics, T0Diagnostics):
        return "not_estimated"
    own = _t0_sigmas(uncertainty).get(name)
    if isinstance(own, NoSigma):
        return own.reason
    if "derivative_unresolved" in uncertainty.verdict.reasons:
        return "not_estimated"
    sandwich = diagnostics.sandwich
    if isinstance(sandwich, NoCovariance):
        return "rank_deficient" if sandwich.reason == "rank_deficient" else "model_not_finite"
    if name not in sandwich.names:
        return "not_estimated"
    at = sandwich.names.index(name)
    variance = sandwich.matrix[at][at]
    return "not_estimated" if variance is None else variance


def robust_error(
    name: str, value: float, sigma: Uncertainty, uncertainty: UncertaintyResult
) -> RobustError | None:
    """Return the robust standard error shown beside a parameter's sigma.

    Nothing is computed but the square root of the diagonal of the sandwich T0 stored. A sigma
    that is withheld withholds the robust error for the same reason, and a robust
    error that is zero at the value's resolution is ``zero_sigma``, as a sigma is.

    Args:
        name (str): Qualified parameter name.
        value (float): The fitted value.
        sigma (Uncertainty): The sigma shown for the parameter, or why none is.
        uncertainty (UncertaintyResult): The T0 result of the same fit.

    Returns:
        RobustError | None: The number or the reason there is none; None for data with a sigma.
    """
    if not _without_sigma(uncertainty):
        return None
    if isinstance(sigma, NoSigma):
        return RobustError(sigma_withheld=sigma.reason)
    variance = _sandwich_variance(name, uncertainty)
    if isinstance(variance, str):
        return RobustError(sigma_withheld=variance)
    robust = math.sqrt(variance)
    if is_zero_error(robust, value):
        return RobustError(sigma_withheld="zero_sigma")
    return RobustError(value=robust)


def parameter_sigmas(outcome: EngineOutcome, uncertainty: UncertaintyResult) -> ParameterSigmas:
    """Decide, once per fit, the sigma every door shows for each parameter, and its mark.

    Args:
        outcome (EngineOutcome): The engine's outcome.
        uncertainty (UncertaintyResult): The T0 result of the same fit.

    Returns:
        ParameterSigmas: One entry per parameter of the outcome, in its order, with the factor
            used and the held set; the engine's sigma is conditional on the held parameters but
            its own, T0's own sigma on T0's held parameters but its own (`_marks`), a withheld
            one on none; the robust error beside it for data without a sigma (`robust_error`).
    """
    factor = noise_factor(outcome, uncertainty)
    verdicts = _t0_verdicts(uncertainty)
    held = _held(outcome, uncertainty)
    t0_held = _t0_held(uncertainty)
    t0 = _t0_sigmas(uncertainty)
    entries: list[ParameterSigma] = []
    for parameter in outcome.parameters:
        engine_reason, t0_sigma = outcome.sigma_reason(parameter.name), t0.get(parameter.name)
        reason = _withheld(
            parameter,
            engine_reason,
            tied=_is_tied(engine_reason, t0_sigma),
            t0_rank_deficient=verdicts.get(parameter.name),
            factor=factor,
        )
        sigma = _sigma(parameter, reason, factor, t0_sigma)
        marks = _marks(parameter.name, sigma, held, t0_held)
        robust = robust_error(parameter.name, parameter.value, sigma, uncertainty)
        entries.append(
            ParameterSigma(name=parameter.name, sigma=sigma, conditional_on=marks, robust=robust)
        )
    return ParameterSigmas(factor=factor, held=held, parameters=tuple(entries))


def stored_parameter(
    parameter: FittedParameter, decided: ParameterSigma, unit: str
) -> ParameterValue:
    """Return the stored form of one parameter, with the sigma, reason and mark of the policy.

    Args:
        parameter (FittedParameter): The parameter as the engine returned it.
        decided (ParameterSigma): Its entry in the fit's sigma policy.
        unit (str): Its unit.

    Returns:
        ParameterValue: The shown sigma with the policy's method, or no sigma with the
            withheld reason (none for a fixed parameter, which the request already fixes); the
            conditional mark of a shown sigma.
    """
    withheld = decided.sigma_withheld
    return ParameterValue(
        name=parameter.name,
        value=parameter.value,
        sigma=decided.shown,
        unit=unit,
        sigma_method=decided.method,
        sigma_withheld=None if withheld == "fixed" else withheld,
        conditional_on=decided.conditional_on,
    )


def _told_tie(
    formatted: Formatted, withheld: NoSigmaReason | None, tied_to: str | None
) -> Formatted:
    """Say of a tied parameter what it follows, after the reason ``tied``.

    Args:
        formatted (Formatted): The value with the note that gives the reason.
        withheld (NoSigmaReason | None): The reason; None where there is a number.
        tied_to (str | None): What the parameter follows; None for one that is not tied and for one
            that follows a condition.

    Returns:
        Formatted: The same value; its note says ``tied to ...`` where the reason is ``tied`` and
            the parameter it follows is known.
    """
    if tied_to is None or withheld != "tied":
        return formatted
    return formatted.model_copy(update={"note": f"\u03c3 not available: tied to {tied_to}"})


def tied_parameters(result: FitResult | JointFitResult) -> dict[str, str]:
    """Name what each tied parameter of a fit follows, for the ties of its model.

    A parameter that a joint fit ties to a condition or shares between spectra is no tie of the
    model and is left out.

    Args:
        result (FitResult | JointFitResult): The fit.

    Returns:
        dict[str, str]: By qualified name as the fit shows it, the parameters the tie reads,
            joined by a comma; empty for a model without ties. In a joint fit a parameter that
            belongs to one spectrum has the mark of that spectrum on both sides.
    """
    from spectrafit.fitting.joint import name_in_spectrum  # noqa: PLC0415  # joint imports this module

    model = result.request.model
    terms = [tie_terms(model, tie) for tie in model.ties]
    if isinstance(result, FitResult):
        return {tie.target: ", ".join(tie.reads) for tie in terms}
    fitted = {parameter.name for parameter in result.outcome.parameters}
    found: dict[str, str] = {}
    for place in range(len(result.request.spectra)):
        own = {
            qualified(component, name): name_in_spectrum(component, name, place)
            for component in model.components
            for name, _ in component_parameters(component)
        }
        shown = {name: marked if marked in fitted else name for name, marked in own.items()}
        for tie in terms:
            found[shown[tie.target]] = ", ".join(shown[name] for name in tie.reads)
    return found


def parameter_text(
    value: float, decided: ParameterSigma, unit: str, *, tied_to: str | None = None
) -> str:
    """Write a parameter for a reader, as the report and the notebook both show it.

    Args:
        value (float): The fitted value.
        decided (ParameterSigma): Its entry in the fit's sigma policy.
        unit (str): Its unit; empty or the dimensionless ``"1"`` show none.
        tied_to (str | None): What a tied parameter follows (`tied_parameters`), None for any
            other. The text then says ``tied to ...`` instead of ``tied``. Any other reason stays.

    Returns:
        str: `format_value` of the value and the policy's sigma in the ``plusminus`` style
            (the reason where there is no sigma), then ``(conditional on ...)`` for a marked
            sigma.

    Examples:
        >>> sigma = Sigma(value=0.05, method="engine_covariance")
        >>> held = ParameterSigma(name="p1", sigma=sigma, conditional_on=("p2",))
        >>> parameter_text(3.5, held, "eV")
        '3.500 ± 0.050 eV (conditional on p2)'
        >>> follows = ParameterSigma(name="p1", sigma=NoSigma(reason="tied"))
        >>> parameter_text(3.5, follows, "eV", tied_to="p2").split(": ")[1]
        'tied to p2)'
    """
    shown = None if unit in {"", DIMENSIONLESS} else unit
    formatted = format_value(value, decided.sigma, unit=shown)
    text = render(_told_tie(formatted, decided.sigma_withheld, tied_to), "plusminus")
    if decided.conditional_on:
        text += f" (conditional on {', '.join(decided.conditional_on)})"
    return text


def robust_text(
    value: float, robust: RobustError | None, unit: str, *, tied_to: str | None = None
) -> str | None:
    """Write a robust standard error for a reader, with the digits it justifies.

    Args:
        value (float): The fitted value, which sets the exponent and the prefix of the unit as in
            `parameter_text`.
        robust (RobustError | None): The robust error or the reason there is none; None for data
            with a sigma.
        unit (str): Its unit; empty or the dimensionless ``"1"`` show none.
        tied_to (str | None): What a tied parameter follows, as in `parameter_text`.

    Returns:
        str | None: ``± <number> <unit>``, or the reason there is no number; None without a
            robust error.

    Examples:
        >>> robust_text(3.5, RobustError(value=0.0612), "eV")
        '± 0.061 eV'
        >>> robust_text(3.5, RobustError(sigma_withheld="at_bound"), "eV").split(": ")[1]
        'at_bound'
    """
    if robust is None:
        return None
    shown = None if unit in {"", DIMENSIONLESS} else unit
    if robust.value is None:
        uncertainty: StatedSigma | NoSigma = NoSigma(
            reason=robust.sigma_withheld or "not_estimated"
        )
    else:
        uncertainty = StatedSigma(value=robust.value)
    formatted = format_value(value, uncertainty, unit=shown)
    _, text = render(_told_tie(formatted, robust.sigma_withheld, tied_to), "columns").split("\t")
    return text if robust.value is None else f"\u00b1 {text}"


def with_robust(text: str, robust: str | None) -> str:
    """Put the labelled robust error after a parameter's text, for a door that shows one line.

    Args:
        text (str): The text of value and sigma.
        robust (str | None): `robust_text` of the parameter; None for data with a sigma.

    Returns:
        str: The text alone, or ``<text>; robust (HC0): <robust>``.

    Examples:
        >>> with_robust("3.500", "0.061"), with_robust("3.500", None)
        ('3.500; robust (HC0): 0.061', '3.500')
    """
    return text if robust is None else f"{text}; {ROBUST_LABEL}: {robust}"
