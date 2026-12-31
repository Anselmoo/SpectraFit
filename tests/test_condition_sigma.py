r"""The uncertainty of a measured condition that a joint fit leaves out.

Bound, worked out before the code: with equal spectra the fitted offset :math:`p` averages the
errors of :math:`m` conditions, so a condition known to :math:`u` adds :math:`u/\sqrt m` to the
error of the fit. With 0.012 and four spectra that is 0.006 beside an error of the fit of about
0.001, so an interval of the fit alone holds the truth in about 13 % of all cases, not in 68 %.
"""

import math
from typing import Final

import numpy as np
import pytest
from pydantic import TypeAdapter, ValidationError

from spectrafit.fitting.condition_sigma import condition_sigma_warnings
from spectrafit.fitting.joint import fit_joint
from spectrafit.fitting.types import (
    ConditionSigmaWarning,
    ConditionTie,
    FitData,
    FitWarning,
    JointFitResult,
    JointInput,
    JointRequest,
)
from spectrafit.model.components import (
    ComponentModel,
    ConstantBackground,
    FitModel,
    GaussianPeak,
    ParameterSpec,
    qualified,
)
from spectrafit.modules.stacked import StackedLine, StackedRequest, fit_stacked
from spectrafit.project.conditions import ELASTIC_LINE, Condition
from spectrafit.project.tiers import RawSignal, SourceFile

FIELDS: Final = (0.0, 0.5, 1.0, 1.5)
AXIS: Final = np.linspace(-4.0, 5.0, 91)
UNKNOWN: Final = 0.012
NOISE: Final = 0.01
OFFSET: Final = 0.3
SPREAD: Final = 0.8


def _peak(name: str = "p", *, vary: bool = True) -> GaussianPeak:
    return GaussianPeak(
        id=name,
        amplitude=ParameterSpec(value=1.0),
        center=ParameterSpec(value=OFFSET, vary=vary),
        sigma=ParameterSpec(value=0.9, min=0.05),
    )


PEAK: Final = _peak()
CENTER: Final = qualified(PEAK, "center")
WIDTH: Final = qualified(PEAK, "sigma")


def _spectra(
    sigma: float | None,
    *,
    seed: int = 1,
    slope: float = 1.0,
    name: str = "field",
    unit: str = "eV",
) -> tuple[JointInput, ...]:
    """Simulate a line that follows a condition, each value of it off by a normal error.

    Returns:
        tuple[JointInput, ...]: The spectra with their measured condition.
    """
    rng = np.random.default_rng(seed)
    made: list[JointInput] = []
    for place, value in enumerate(FIELDS):
        middle = OFFSET + slope * value
        y = np.exp(-0.5 * ((AXIS - middle) / SPREAD) ** 2) + NOISE * rng.standard_normal(AXIS.size)
        measured = value + (sigma or 0.0) * float(rng.standard_normal())
        made.append(
            JointInput(
                signal=f"sha256:{place + 1:064x}",
                data=FitData(
                    x=tuple(AXIS.tolist()),
                    y=tuple(y.tolist()),
                    sigma=(NOISE,) * AXIS.size,
                    axis_unit="eV",
                    value_unit="1",
                ),
                conditions=(Condition(name=name, value=measured, sigma=sigma, unit=unit),),
            )
        )
    return tuple(made)


def _fit(
    spectra: tuple[JointInput, ...],
    *,
    factor: float | None = None,
    condition: str | None = "field",
    components: tuple[ComponentModel, ...] = (PEAK,),
) -> JointFitResult:
    ties = (
        ()
        if condition is None
        else (ConditionTie(parameter=CENTER, condition=condition, factor=factor),)
    )
    return fit_joint(
        JointRequest(
            spectra=spectra,
            model=FitModel(components=components),
            shared=(WIDTH,),
            condition_ties=ties,
        )
    )


def _found(result: JointFitResult) -> list[ConditionSigmaWarning]:
    return [w for w in result.warnings if isinstance(w, ConditionSigmaWarning)]


def test_a_tied_condition_with_a_sigma_is_named_with_its_size() -> None:
    (warning,) = _found(_fit(_spectra(UNKNOWN)))
    assert warning.condition == "field"
    assert warning.parameters == (CENTER,)
    assert warning.shifts == (UNKNOWN,)
    assert f"{CENTER} by up to 0.012 eV" in warning.message
    assert "in quadrature" in warning.message
    assert "fit_stacked" not in warning.message
    adapter: TypeAdapter[FitWarning] = TypeAdapter(FitWarning)
    assert adapter.validate_json(warning.model_dump_json()) == warning


@pytest.mark.parametrize("factor", [2.0, -2.0])
def test_the_size_is_the_factor_times_the_sigma(factor: float) -> None:
    spectra = _spectra(UNKNOWN, slope=factor, unit="T")
    (warning,) = _found(_fit(spectra, factor=factor))
    assert warning.shifts == (2.0 * UNKNOWN,)


def test_the_largest_sigma_of_the_series_counts_and_one_is_enough() -> None:
    known = tuple(
        s.model_copy(update={"conditions": (s.conditions[0].model_copy(update={"sigma": sigma}),)})
        for s, sigma in zip(_spectra(0.0), (0.0, None, 0.02, 0.01), strict=True)
    )
    (warning,) = _found(_fit(known))
    assert warning.shifts == (0.02,)


@pytest.mark.parametrize(
    ("sigma", "condition", "factor"),
    [(0.0, "field", None), (None, "field", None), (UNKNOWN, None, None), (UNKNOWN, "field", 0.0)],
    ids=["exact", "not given", "no line follows it", "a factor of zero"],
)
def test_silence_where_nothing_is_left_out(
    sigma: float | None, condition: str | None, factor: float | None
) -> None:
    assert _found(_fit(_spectra(sigma), condition=condition, factor=factor)) == []


def test_the_fit_of_one_spectrum_says_nothing_new() -> None:
    assert _found(_fit(_spectra(UNKNOWN)[:1])) == []


def test_the_warning_changes_no_number() -> None:
    spectra = _spectra(UNKNOWN)
    exact = tuple(
        s.model_copy(update={"conditions": (s.conditions[0].model_copy(update={"sigma": None}),)})
        for s in spectra
    )
    warned, silent = _fit(spectra), _fit(exact)
    assert _found(warned)
    assert warned.outcome == silent.outcome
    assert warned.sigmas == silent.sigmas
    assert warned.uncertainty == silent.uncertainty


def test_on_a_loss_axis_every_position_is_measured_from_the_zero() -> None:
    """No line is tied; a position that is held does not count, and neither does a width."""
    held = _peak("held", vary=False).model_copy(
        update={"amplitude": ParameterSpec(value=0.0, vary=False)}
    )
    level = ConstantBackground(id="bg", c=ParameterSpec(value=0.0))
    spectra = _spectra(UNKNOWN, slope=0.0, name=ELASTIC_LINE)
    (warning,) = _found(_fit(spectra, condition=None, components=(PEAK, held, level)))
    assert warning.condition == ELASTIC_LINE
    assert warning.parameters == (CENTER,)
    assert warning.shifts == (UNKNOWN,)
    assert "fit_stacked" in warning.message


def test_a_zero_in_another_unit_than_the_axis_is_no_loss_axis() -> None:
    spectra = _spectra(UNKNOWN, slope=0.0, name=ELASTIC_LINE, unit="meV")
    assert _found(_fit(spectra, condition=None)) == []


def test_a_long_list_is_counted_in_the_sentence_and_complete_in_the_field() -> None:
    peaks = tuple(
        _peak(f"p{k}").model_copy(update={"center": ParameterSpec(value=-3.0 + k)})
        for k in range(7)
    )
    spectra = _spectra(UNKNOWN, slope=0.0, name=ELASTIC_LINE)
    request = JointRequest(spectra=spectra, model=FitModel(components=peaks))
    (warning,) = condition_sigma_warnings(request)
    assert len(warning.parameters) == len(warning.shifts) == 7
    assert warning.message.count("by up to") == 5
    assert " and 2 more." in warning.message


def _series(name: str, sigma: float) -> StackedRequest:
    follows = name != ELASTIC_LINE
    signals = tuple(
        RawSignal(
            axis=np.array(s.data.x),
            values=np.array(s.data.y),
            sigma=np.full(AXIS.size, NOISE),
            axis_unit="eV",
            value_unit="1",
            source=SourceFile(path=f"{i}.txt", sha256="sha256:" + "0" * 64),
            conditions=s.conditions,
        )
        for i, s in enumerate(_spectra(sigma, slope=1.0 if follows else 0.0, name=name))
    )
    line = StackedLine(
        component=PEAK.id,
        position="follows" if follows else "shared",
        condition=name if follows else None,
    )
    return StackedRequest(signals=signals, model=FitModel(components=(PEAK,)), lines=(line,))


def test_a_stacked_fit_adds_the_zeros_itself_and_does_not_warn_twice() -> None:
    fit = fit_stacked(_series(ELASTIC_LINE, UNKNOWN))
    assert _found(fit.joint) == []
    value = fit.of(CENTER)
    assert value.zero_sigma == pytest.approx(UNKNOWN / 2.0, rel=0.05)


def test_a_stacked_fit_keeps_the_warning_on_any_other_condition() -> None:
    (warning,) = _found(fit_stacked(_series("field", UNKNOWN)).joint)
    assert warning.condition == "field"


def test_a_stacked_fit_on_a_loss_axis_still_warns_of_the_other_condition() -> None:
    series = _series("field", UNKNOWN)
    zero = Condition(name=ELASTIC_LINE, value=0.0, sigma=UNKNOWN, unit="eV")
    signals = tuple(
        s.model_copy(update={"conditions": (*s.conditions, zero)})
        for s in series.signals
        if isinstance(s, RawSignal)
    )
    fit = fit_stacked(series.model_copy(update={"signals": signals}))
    assert [w.condition for w in _found(fit.joint)] == ["field"]


def _first_center(result: JointFitResult) -> tuple[float, float]:
    (value,) = [
        p.value for p in result.outcome.parameters if p.name == result.spectra[0].parameters[1]
    ]
    sigma = result.sigmas.of(result.spectra[0].parameters[1]).shown
    assert sigma is not None
    return value, sigma


def test_what_the_message_advises_gives_the_true_error() -> None:
    """The offset of the line over 60 seeds, in error bars of the fit and in the advised ones."""
    alone: list[float] = []
    advised: list[float] = []
    for seed in range(60):
        spectra = _spectra(UNKNOWN, seed=seed)

        def offset(
            moved: int | None, spectra: tuple[JointInput, ...] = spectra
        ) -> tuple[float, float]:
            shifted = list(spectra)
            if moved is not None:
                (given,) = spectra[moved].conditions
                step = given.model_copy(update={"value": given.value + UNKNOWN})
                shifted[moved] = spectra[moved].model_copy(update={"conditions": (step,)})
            value, sigma = _first_center(_fit(tuple(shifted)))
            return value - shifted[0].conditions[0].value, sigma

        base, sigma = offset(None)
        parts = [offset(place)[0] - base for place in range(len(spectra))]
        alone.append((base - OFFSET) / sigma)
        advised.append((base - OFFSET) / math.hypot(sigma, *parts))
    assert np.std(alone) > 3.0
    assert np.std(advised) == pytest.approx(1.0, abs=0.35)


def _with_moved(spectrum: JointInput, by: float, *, axis: bool) -> JointInput:
    (zero,) = spectrum.conditions
    points = tuple(x + by for x in spectrum.data.x) if axis else spectrum.data.x
    return spectrum.model_copy(
        update={
            "data": spectrum.data.model_copy(update={"x": points}),
            "conditions": (zero.model_copy(update={"value": zero.value + by}),),
        }
    )


@pytest.mark.parametrize("tied", [False, True])
def test_the_advice_for_a_loss_axis_gives_the_true_error(tied: bool) -> None:  # noqa: FBT001  a parameter of the test
    """A shared line, or one tied to the zero, on axes whose zeros are off by normal errors.

    The whole axis moves with the zero. Moving the condition alone, as the advice for any other
    condition says, leaves an untied line where it was.
    """
    ties = (ConditionTie(parameter=CENTER, condition=ELASTIC_LINE),) if tied else ()

    def position(spectra: tuple[JointInput, ...]) -> tuple[float, float]:
        result = fit_joint(
            JointRequest(
                spectra=spectra,
                model=FitModel(components=(PEAK,)),
                shared=(WIDTH,) if tied else (CENTER, WIDTH),
                condition_ties=ties,
            )
        )
        (name,) = (n for n in result.spectra[0].parameters if n.endswith(".center"))
        value = next(p.value for p in result.outcome.parameters if p.name == name)
        sigma = result.sigmas.of(name).shown
        assert sigma is not None
        assert "every point of its axis" in _found(result)[0].message
        return value, sigma

    alone: list[float] = []
    condition_only: list[float] = []
    advised: list[float] = []
    for seed in range(60):
        errors = UNKNOWN * np.random.default_rng([795, seed]).standard_normal(len(FIELDS))
        exact = _spectra(0.0, seed=seed, slope=0.0, name=ELASTIC_LINE)
        zeroed = tuple(
            s.model_copy(
                update={
                    "conditions": (
                        Condition(name=ELASTIC_LINE, value=0.0, sigma=UNKNOWN, unit="eV"),
                    )
                }
            )
            for s in exact
        )
        spectra = tuple(
            _with_moved(s, float(e), axis=True) for s, e in zip(zeroed, errors, strict=True)
        )
        base, sigma = position(spectra)
        for axis, found in ((False, condition_only), (True, advised)):
            changes = [
                position(
                    tuple(
                        _with_moved(s, UNKNOWN, axis=axis) if i == place else s
                        for i, s in enumerate(spectra)
                    )
                )[0]
                - base
                for place in range(len(spectra))
            ]
            found.append((base - OFFSET) / math.hypot(sigma, *changes))
        alone.append((base - OFFSET) / sigma)
    assert np.std(alone) > 2.5
    assert np.std(advised) == pytest.approx(1.0, abs=0.35)
    if not tied:
        assert np.std(condition_only) == pytest.approx(np.std(alone), rel=1e-6)


def test_a_warning_has_one_shift_for_each_parameter() -> None:
    with pytest.raises(ValidationError, match="one shift for each parameter"):
        ConditionSigmaWarning(condition="c", parameters=("a", "b"), shifts=(1.0,), message="m")
