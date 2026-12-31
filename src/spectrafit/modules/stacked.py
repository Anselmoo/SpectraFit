r"""Stacked spectra: a series of 1-D spectra laid over each other and fitted together.

One spectrum per incident energy (RIXS), per magnetic field (MCD) or per temperature is an ordinary
stored signal. `fit_stacked` fits the series with one model through the joint fit. This
module adds how a *line* behaves along the series, instead of single parameter names:

- its position is ``shared``, ``own`` to every spectrum, or ``follows`` a measurement condition;
- its shape, that is every parameter but position and amplitude, is ``shared`` or ``own``.

Amplitudes, and every component without a `StackedLine`, belong to their spectrum alone. No position
has to be shared.

**On an energy-loss axis** :math:`E_\mathrm{loss} = z_i - E_\mathrm{out}` spectrum :math:`i` has its
own zero :math:`z_i`, the condition `ELASTIC_LINE` on the axis it was measured on. A Raman-like
feature has one loss, so its position is shared. A fluorescence-like line has one emission energy
:math:`E_\mathrm{em}`, so on the loss axis it lies at :math:`z_i - E_\mathrm{em}` and moves with the
incident energy (`fixed_emission`). It follows the zero and not the nominal incident energy: the two
differ by the calibration errors of monochromator and detector, which cancel only in the first. The
elastic line is a component like any other, named as ``elastic``; it is not cut away, since it
overlaps the features at low loss.

**Without a loss axis**, as in MCD, nothing of that applies and the rest is the same.

The uncertainty of the zeros. An error of :math:`z_i` moves every point of spectrum :math:`i`
together, so the joint fit, which takes the axes as exact, cannot see it. `fit_stacked` therefore
fits again with each zero moved by its standard uncertainty :math:`u_i` and adds the changes of a
parameter in quadrature to the error of the fit,

.. math:: u^2(\theta) = u_\mathrm{fit}^2(\theta) + \sum_i \left[\theta(z_i + u_i) -
          \theta(z_i)\right]^2 .

This takes the errors of the zeros as independent of each other and of the noise under the features.
The second is an approximation where a feature overlaps the elastic line its zero comes from.

How well a position can be known at all: for a Gaussian line of width :math:`s` shared by spectra
with heights :math:`A_i`, points :math:`d` apart and noise of at least :math:`\sigma` per point, no
unbiased estimate has a variance below :math:`2 s \sigma^2 d / (\sqrt{\pi} \sum_i A_i^2)`.

What is stored. `stacked_step` gives the `Joint` step of the same fit. For signals that a project
can make again, such as a magnetic series read from files, ``sf.joint`` with its fields stores and
replays it. Spectra on a loss axis and cuts of a RIXS plane cannot be stored that way: no step of a
project makes them, so ``sf.commit`` refuses the fit with a `LineageError`. The fit itself stays
usable. A stored result holds the error of the fit alone; the part of the zeros is in `StackedFit`
only.
"""

import math
from collections.abc import Mapping
from typing import Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, model_validator

from spectrafit.errors import SpectraFitError, shorten
from spectrafit.fitting.joint import fit_joint, name_in_spectrum
from spectrafit.fitting.joint_step import Joint
from spectrafit.fitting.run import fit_data_from_signal
from spectrafit.fitting.types import (
    JOINT_NOISE_DEFAULT,
    ConditionSigmaWarning,
    ConditionTie,
    FitError,
    FitSettings,
    JointFitResult,
    JointInput,
    JointNoise,
    JointRequest,
    TrfSettings,
)
from spectrafit.model.components import (
    ComponentModel,
    FitModel,
    component_by_id,
    component_parameters,
    parse_qualified,
    qualified,
    width_rules,
)
from spectrafit.project.conditions import ELASTIC_LINE, Condition
from spectrafit.project.hashing import content_hash
from spectrafit.project.tiers import PreparedSignal, RawSignal
from spectrafit.project.uncertainty import NoSigma, Sigma

_POSITION: Final = "center"
_AMPLITUDE: Final = "amplitude"

type SignalDocument = RawSignal | PreparedSignal
"""A stored signal: raw or prepared."""

type LinePosition = Literal["shared", "own", "follows"]
"""How the position of a line behaves along the series."""

type LineShape = Literal["shared", "own"]
"""Whether the widths and the other shape parameters of a line have one value for all spectra."""

type StackedWarningKind = Literal[
    "elastic_not_modelled",
    "zero_without_sigma",
    "zero_not_propagated",
    "condition_does_not_vary",
]

_FROZEN: Final = ConfigDict(frozen=True, extra="forbid")


class StackedError(SpectraFitError, ValueError):
    """The series or what is asked of its lines has no defined joint fit."""


class StackedWarning(BaseModel):
    """A typed warning about a series.

    Attributes:
        kind (StackedWarningKind): What is wrong.
        message (str): One sentence for the report.
    """

    model_config = _FROZEN

    kind: StackedWarningKind
    message: str = Field(min_length=1)


class StackedLine(BaseModel):
    """How one line of the model behaves along the series.

    Attributes:
        component (str): Id of the component, a peak or a step.
        position (LinePosition): ``shared`` is one position for all spectra, ``own`` one for each,
            and ``follows`` is :math:`p + f c_i` with one fitted :math:`p`, where the start value
            and the bounds in the model are those of :math:`p`.
        shape (LineShape): Whether its widths and other shape parameters are shared.
        condition (str | None): Name of the condition :math:`c_i`; given exactly with ``follows``.
        factor (float | None): The factor :math:`f`; None is 1 and needs the condition in the unit
            of the axis.
    """

    model_config = _FROZEN

    component: str = Field(min_length=1)
    position: LinePosition = "shared"
    shape: LineShape = "shared"
    condition: str | None = Field(default=None, min_length=1)
    factor: float | None = Field(default=None, allow_inf_nan=False)

    @model_validator(mode="after")
    def _condition_if_it_follows(self) -> Self:
        """Require a condition exactly for a line that follows one.

        Returns:
            Self: The unchanged line.

        Raises:
            ValueError: If it is missing, or a condition or a factor is given for another line.
        """
        if self.position == "follows" and self.condition is None:
            message = "a line that follows a condition names it"
            raise ValueError(message)
        if self.position != "follows" and (self.condition, self.factor) != (None, None):
            message = "only a line that follows a condition has a condition and a factor"
            raise ValueError(message)
        return self


def fixed_emission(component: str, *, shape: LineShape = "shared") -> StackedLine:
    """Describe a line at one emission energy on an energy-loss axis.

    Its fitted offset is minus the emission energy, so the model starts ``center`` there.
    `StackedFit.emission_energy` gives the energy.

    Args:
        component (str): Id of the component.
        shape (LineShape): Whether its shape is shared.

    Returns:
        StackedLine: The line, following the zero of every spectrum.

    Examples:
        >>> fixed_emission("fluorescence").condition
        'elastic_line'
    """
    return StackedLine(
        component=component, position="follows", shape=shape, condition=ELASTIC_LINE, factor=1.0
    )


class StackedRequest(BaseModel):
    """A series of spectra and how to fit it.

    Attributes:
        signals (tuple[SignalDocument, ...]): The spectra, each once; all on a loss axis or none.
        model (FitModel): The model of every spectrum with one set of start values.
        lines (tuple[StackedLine, ...]): The lines tied along the series.
        shared (tuple[str, ...]): Further parameters with one value for all spectra, as
            ``<component id>.<parameter>``.
        elastic (str | None): Id of the elastic line; only for a series on a loss axis.
        noise_model (JointNoise): How the noise of spectra without a sigma is estimated, as in
            `spectrafit.fitting.types.JointRequest`.
        settings (FitSettings): Solver settings.
    """

    model_config = _FROZEN

    signals: tuple[SignalDocument, ...] = Field(min_length=1)
    model: FitModel
    lines: tuple[StackedLine, ...] = ()
    shared: tuple[str, ...] = ()
    elastic: str | None = None
    noise_model: JointNoise = JOINT_NOISE_DEFAULT
    settings: FitSettings = TrfSettings()

    @model_validator(mode="after")
    def _each_line_once(self) -> Self:
        """Require every component described at most once.

        Returns:
            Self: The unchanged request.

        Raises:
            ValueError: If a component has two lines.
        """
        named = [line.component for line in self.lines]
        if len(set(named)) != len(named):
            message = "a component is described by one line"
            raise ValueError(message)
        return self


class StackedValue(BaseModel):
    """A number of the series with both parts of its uncertainty.

    Attributes:
        name (str): The parameter, or what the number is.
        value (float): The value.
        unit (str): Unit of the value and of all uncertainties.
        fit_sigma (Sigma | NoSigma): The error of the joint fit, or why there is none.
        zero_sigma (float | None): The part of the zeros of the loss axes; None if the series has
            no loss axis or this part is not known, which a warning then says.
        sigma (PositiveFloat | None): Both parts in quadrature, the error of the fit alone where
            ``zero_sigma`` is None; None where the fit gives no error.
    """

    model_config = _FROZEN

    name: str = Field(min_length=1)
    value: float = Field(allow_inf_nan=False)
    unit: str
    fit_sigma: Sigma | NoSigma
    zero_sigma: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    sigma: PositiveFloat | None = Field(default=None, allow_inf_nan=False)


class ProfilePoint(BaseModel):
    """One spectrum of a profile along the series.

    Attributes:
        condition (Condition): The condition of the spectrum, such as its incident energy.
        value (StackedValue): The parameter in that spectrum.
    """

    model_config = _FROZEN

    condition: Condition
    value: StackedValue


class StackedFit(BaseModel):
    """The joint fit of a series.

    Attributes:
        lines (tuple[StackedLine, ...]): How the lines were tied.
        joint (JointFitResult): The fit; its spectra are ascending by content id, and ``_s<i>`` in
            a name counts them in that order.
        parameters (tuple[StackedValue, ...]): Every parameter in the order of the fit.
        offsets (tuple[StackedValue, ...]): For each line that follows a condition its fitted
            offset :math:`p`, named by the component.
        warnings (tuple[StackedWarning, ...]): What limits the numbers beside the warnings of the
            joint fit.
    """

    model_config = _FROZEN

    lines: tuple[StackedLine, ...]
    joint: JointFitResult
    parameters: tuple[StackedValue, ...]
    offsets: tuple[StackedValue, ...] = ()
    warnings: tuple[StackedWarning, ...] = ()

    def of(self, name: str, place: int | None = None) -> StackedValue:
        """Return a parameter by the name it has in the model.

        Args:
            name (str): ``<component id>.<parameter>``.
            place (int | None): The spectrum, from 0 in the order of the joint fit; may be left
                out for a shared parameter.

        Returns:
            StackedValue: The parameter.

        Raises:
            StackedError: If there is none, or it differs between spectra and none was named.
        """
        by_name = {value.name: value for value in self.parameters}
        own = name if place is None else own_name(self.joint.request.model, name, place)
        found = by_name.get(own, by_name.get(name))
        if found is None:
            problem = f"the series has no parameter {shorten(own)}"
            raise StackedError(problem, "name the spectrum of a parameter that is not shared")
        return found

    def profile(self, name: str, condition: str) -> tuple[ProfilePoint, ...]:
        """Return a parameter along the series, such as a height over the incident energy.

        Args:
            name (str): ``<component id>.<parameter>``.
            condition (str): The condition to order by.

        Returns:
            tuple[ProfilePoint, ...]: One point per spectrum, ascending by the condition.

        Raises:
            StackedError: If a spectrum lacks the condition or the parameter does not exist.
        """
        points: list[ProfilePoint] = []
        for place, spectrum in enumerate(self.joint.request.spectra):
            given = _condition(spectrum, condition)
            if given is None:
                problem = f"{spectrum.signal} has no condition {shorten(condition)}"
                raise StackedError(problem, "record it for every spectrum of the series")
            points.append(ProfilePoint(condition=given, value=self.of(name, place)))
        return tuple(sorted(points, key=lambda point: point.condition.value))

    def emission_energy(self, component: str) -> StackedValue:
        """Return the emission energy of a line made with `fixed_emission`.

        Args:
            component (str): Id of the component.

        Returns:
            StackedValue: Its energy on the axis the spectra were measured on.

        Raises:
            StackedError: If the component is not at a fixed emission energy.
        """
        for line in self.lines:
            if line == fixed_emission(component, shape=line.shape):
                offset = next(value for value in self.offsets if value.name == component)
                return offset.model_copy(update={"value": 0.0 - offset.value})
        problem = f"{shorten(component)} is not a line at a fixed emission energy"
        raise StackedError(problem, "describe it with fixed_emission")


def own_name(model: FitModel, name: str, place: int) -> str:
    """Name a parameter of one spectrum as the joint fit does.

    Args:
        model (FitModel): The model of the series.
        name (str): ``<component id>.<parameter>``, a parameter of the model.
        place (int): The spectrum, from 0.

    Returns:
        str: ``<component id>_s<place>.<parameter>``.
    """
    ref = parse_qualified(model, name)
    return name_in_spectrum(component_by_id(model, ref.id), ref.param, place)


def _condition(spectrum: JointInput, name: str) -> Condition | None:
    return next((c for c in spectrum.conditions if c.name == name), None)


def _line_component(model: FitModel, line: StackedLine) -> ComponentModel:
    """Return the component of a line.

    Args:
        model (FitModel): The model.
        line (StackedLine): The line.

    Returns:
        ComponentModel: A component with a position, an amplitude and a width.

    Raises:
        UnknownComponentError: If the model has no such component.
        StackedError: If it is no line.
    """  # noqa: DOC502  # raised by component_by_id
    component = component_by_id(model, line.component)
    names = {name for name, _ in component_parameters(component)}
    if not {_POSITION, _AMPLITUDE} <= names or not width_rules(component):
        problem = f"{shorten(line.component)} is no line: a {component.kind} has no position"
        raise StackedError(problem, "name its parameters in shared instead")
    return component


def _shared_names(request: StackedRequest) -> tuple[str, ...]:
    """Name every parameter with one value for all spectra.

    Args:
        request (StackedRequest): The request.

    Returns:
        tuple[str, ...]: Those of the lines, then those named one by one.
    """
    names: list[str] = []
    for line in request.lines:
        component = _line_component(request.model, line)
        names += [
            qualified(component, name)
            for name, _ in component_parameters(component)
            if (name == _POSITION and line.position == "shared")
            or (name not in {_POSITION, _AMPLITUDE} and line.shape == "shared")
        ]
    for name in request.shared:
        parse_qualified(request.model, name)
    return tuple(dict.fromkeys((*names, *request.shared)))


def _ties(request: StackedRequest) -> tuple[ConditionTie, ...]:
    """Give the tie of every line that follows a condition.

    Args:
        request (StackedRequest): The request.

    Returns:
        tuple[ConditionTie, ...]: One tie of the position per such line.
    """
    return tuple(
        ConditionTie(
            parameter=qualified(_line_component(request.model, line), _POSITION),
            condition=line.condition,
            factor=line.factor,
        )
        for line in request.lines
        if line.condition is not None
    )


def _on_loss_axis(request: StackedRequest) -> bool:
    """Tell whether the series is on an energy-loss axis.

    Args:
        request (StackedRequest): The request.

    Returns:
        bool: Whether every spectrum has a zero.

    Raises:
        StackedError: If only some have one, a zero is in another unit than the axis, or an elastic
            line is named without a loss axis.
        UnknownComponentError: If the model has no such elastic line.
    """  # noqa: DOC502  # raised by component_by_id
    zeros = [
        (signal, next((c for c in signal.conditions if c.name == ELASTIC_LINE), None))
        for signal in request.signals
    ]
    bare = [content_hash(signal) for signal, zero in zeros if zero is None]
    if bare and len(bare) < len(zeros):
        problem = f"only some spectra are on an energy-loss axis, not {', '.join(bare)}"
        raise StackedError(problem, "put every spectrum on the loss axis, or none")
    if any(zero is not None and zero.unit != signal.axis_unit for signal, zero in zeros):
        problem = "the zero of a loss axis has another unit than the axis"
        raise StackedError(problem, "convert the axis before the zero is taken")
    if request.elastic is not None:
        component_by_id(request.model, request.elastic)
        if bare:
            problem = "an elastic line is named, but the spectra are on no energy-loss axis"
            raise StackedError(problem, "put them on the loss axis first, or leave elastic out")
    return not bare


def joint_request(request: StackedRequest) -> JointRequest:
    """Write a series as the joint fit it is.

    Args:
        request (StackedRequest): The series.

    Returns:
        JointRequest: The same fit in parameter names.

    Raises:
        StackedError: If the series or a line has no defined joint fit.
        FitError: If a signal cannot be fitted.
    """  # noqa: DOC502  # raised by the helpers
    _on_loss_axis(request)
    return JointRequest(
        spectra=tuple(
            JointInput(
                signal=content_hash(signal),
                data=fit_data_from_signal(signal),
                conditions=signal.conditions,
            )
            for signal in request.signals
        ),
        model=request.model,
        shared=_shared_names(request),
        condition_ties=_ties(request),
        noise_model=request.noise_model,
        settings=request.settings,
    )


def stacked_step(request: StackedRequest) -> Joint:
    """Give the step that stores and replays the fit of a series.

    Args:
        request (StackedRequest): The series; its signals are stored in the project.

    Returns:
        Joint: The joint fit step with the same model, ties and settings.

    Raises:
        StackedError: If the series or a line has no defined joint fit.
    """  # noqa: DOC502  # raised by the helpers
    _on_loss_axis(request)
    return Joint(
        sources=tuple(content_hash(signal) for signal in request.signals),
        model=request.model,
        shared=_shared_names(request),
        condition_ties=_ties(request),
        noise_model=request.noise_model,
        settings=request.settings,
    )


def _with_moved_zero(request: JointRequest, place: int, by: float) -> JointRequest:
    """Move the zero of one spectrum, and with it all its losses.

    Args:
        request (JointRequest): The series on its loss axes.
        place (int): The spectrum.
        by (float): How far.

    Returns:
        JointRequest: The same series with one zero moved.
    """
    spectrum = request.spectra[place]
    moved = JointInput(
        signal=spectrum.signal,
        data=spectrum.data.model_copy(update={"x": tuple(x + by for x in spectrum.data.x)}),
        conditions=tuple(
            c.model_copy(update={"value": c.value + by}) if c.name == ELASTIC_LINE else c
            for c in spectrum.conditions
        ),
    )
    spectra = tuple(moved if i == place else s for i, s in enumerate(request.spectra))
    return request.model_copy(update={"spectra": spectra})


def _numbers(fit: JointFitResult, ties: Mapping[str, ConditionTie]) -> dict[str, float]:
    """Give every parameter of a fit and the offset of every following line.

    Args:
        fit (JointFitResult): The fit.
        ties (Mapping[str, ConditionTie]): The ties by component.

    Returns:
        dict[str, float]: The parameters by name and the offsets by component id. An id has no dot,
            so the two never meet.
    """
    values = {p.name: p.value for p in fit.outcome.parameters}
    first = fit.request.spectra[0]
    offsets: dict[str, float] = {}
    for component, tie in ties.items():
        given = _condition(first, tie.condition)
        moved = 0.0 if given is None else given.value * (1.0 if tie.factor is None else tie.factor)
        offsets[component] = values[_first_name(fit, tie.parameter)] - moved
    return values | offsets


def _first_name(fit: JointFitResult, name: str) -> str:
    # one spectrum keeps the plain names of the single fit
    return name if len(fit.request.spectra) == 1 else own_name(fit.request.model, name, 0)


def _zero_parts(
    fit: JointFitResult, ties: Mapping[str, ConditionTie]
) -> tuple[dict[str, float] | None, StackedWarning | None]:
    """Work out what the uncertainty of the zeros adds to every number.

    Args:
        fit (JointFitResult): The fit of a series on loss axes.
        ties (Mapping[str, ConditionTie]): The ties by component.

    Returns:
        tuple[dict[str, float] | None, StackedWarning | None]: The part of every number, or None
            and the reason: a zero has no sigma, or a fit with a moved zero failed.
    """
    base = _numbers(fit, ties)
    changes: dict[str, list[float]] = {name: [] for name in base}
    for place, spectrum in enumerate(fit.request.spectra):
        zero = _condition(spectrum, ELASTIC_LINE)
        if zero is None or zero.sigma is None:
            message = (
                f"the zero of {spectrum.signal} has no uncertainty, so those of the positions "
                "leave out the error of the zeros and are too small"
            )
            return None, StackedWarning(kind="zero_without_sigma", message=message)
        if zero.sigma == 0.0:
            continue
        try:
            moved = fit_joint(_with_moved_zero(fit.request, place, zero.sigma))
        except FitError:
            moved = None
        if moved is None or not (moved.outcome.success and moved.stationarity.passed):
            message = (
                f"the fit with the zero of {spectrum.signal} moved by its uncertainty did not "
                "settle, so the uncertainties leave out the error of the zeros and are too small"
            )
            return None, StackedWarning(kind="zero_not_propagated", message=message)
        for name, value in _numbers(moved, ties).items():
            changes[name].append(value - base[name])
    return {name: math.hypot(*found) for name, found in changes.items()}, None


def _without_zero_warning(fit: JointFitResult) -> JointFitResult:
    """Leave out the warning that the uncertainty of the zeros is missing.

    `fit_stacked` adds that part itself, or says in a `StackedWarning` why it cannot.

    Args:
        fit (JointFitResult): The joint fit of a series on loss axes.

    Returns:
        JointFitResult: The same fit; a warning about any other condition stays.
    """
    kept = tuple(
        w
        for w in fit.warnings
        if not (isinstance(w, ConditionSigmaWarning) and w.condition == ELASTIC_LINE)
    )
    return fit.model_copy(update={"warnings": kept})


def _series_warnings(request: StackedRequest, joint: JointRequest) -> tuple[StackedWarning, ...]:
    """List what the series itself leaves open.

    Args:
        request (StackedRequest): The series.
        joint (JointRequest): Its joint fit.

    Returns:
        tuple[StackedWarning, ...]: A loss axis without an elastic line in the model, and a line
            that follows a condition with one value only, which cannot be told from a shared one.
    """
    found: list[StackedWarning] = []
    if request.elastic is None and _on_loss_axis(request):
        message = (
            "the spectra are on an energy-loss axis, but no component is named as the elastic "
            "line; its tail then goes into the features at low loss"
        )
        found.append(StackedWarning(kind="elastic_not_modelled", message=message))
    for tie in joint.condition_ties:
        seen = {c.value for s in joint.spectra for c in s.conditions if c.name == tie.condition}
        if len(seen) == 1:
            message = (
                f"{tie.parameter} follows {shorten(tie.condition)}, which is the same in all "
                "spectra: the data cannot tell it from a line at one position"
            )
            found.append(StackedWarning(kind="condition_does_not_vary", message=message))
    return tuple(found)


def _value(
    fit: JointFitResult,
    name: str,
    shown: str,
    number: float,
    zero: float | None,
) -> StackedValue:
    """Join a number with both parts of its uncertainty.

    Args:
        fit (JointFitResult): The fit.
        name (str): The parameter whose error it has.
        shown (str): Its name in the result.
        number (float): The value.
        zero (float | None): The part of the zeros.

    Returns:
        StackedValue: The number.
    """
    found = fit.sigmas.of(name).sigma
    return StackedValue(
        name=shown,
        value=number,
        unit=fit.parameter_units[name],
        fit_sigma=found,
        zero_sigma=zero,
        sigma=math.hypot(found.value, zero or 0.0) if isinstance(found, Sigma) else None,
    )


def fit_stacked(request: StackedRequest) -> StackedFit:
    """Fit a series of spectra together.

    On a loss axis the series is fitted once more per spectrum, to carry the uncertainty of its
    zero into the parameters.

    Args:
        request (StackedRequest): The series, its model and how its lines behave.

    Returns:
        StackedFit: The joint fit with the uncertainty of the zeros added.

    Raises:
        StackedError: If only some spectra are on a loss axis, or a component is no line.
        FitError: If the joint fit is refused, for example for a missing condition.

    Examples:
        Two spectra of a field series share a line whose sign changes:

        >>> import numpy as np
        >>> from spectrafit.model.components import GaussianPeak, ParameterSpec
        >>> from spectrafit.project import RawSignal, SourceFile
        >>> x = np.linspace(-4.0, 4.0, 81)
        >>> def spectrum(height):
        ...     return RawSignal(
        ...         axis=x,
        ...         values=height * np.exp(-0.5 * ((x - 0.4) / 0.8) ** 2),
        ...         sigma=np.full(81, 0.01),
        ...         axis_unit="eV",
        ...         value_unit="1",
        ...         source=SourceFile(path="a.txt", sha256="sha256:" + "0" * 64),
        ...     )
        >>> peak = GaussianPeak(
        ...     id="band",
        ...     amplitude=ParameterSpec(value=0.1),
        ...     center=ParameterSpec(value=0.2),
        ...     sigma=ParameterSpec(value=1.0, min=0.1),
        ... )
        >>> series = StackedRequest(
        ...     signals=(spectrum(1.0), spectrum(-0.5)),
        ...     model=FitModel(components=(peak,)),
        ...     lines=(StackedLine(component="band"),),
        ... )
        >>> fit = fit_stacked(series)
        >>> round(fit.of(qualified(peak, "center")).value, 6)
        0.4
        >>> sorted(round(fit.of(qualified(peak, "amplitude"), i).value, 6) for i in (0, 1))
        [-0.5, 1.0]
    """  # noqa: DOC502  # raised by the helpers
    asked = joint_request(request)
    ties = {parse_qualified(request.model, tie.parameter).id: tie for tie in asked.condition_ties}
    fit = fit_joint(asked)
    parts, unknown = None, None
    if _on_loss_axis(request):
        fit = _without_zero_warning(fit)
        parts, unknown = _zero_parts(fit, ties)
    numbers = _numbers(fit, ties)
    known = parts or {}
    warnings = _series_warnings(request, asked)
    return StackedFit(
        lines=request.lines,
        joint=fit,
        parameters=tuple(
            _value(fit, p.name, p.name, p.value, known.get(p.name)) for p in fit.outcome.parameters
        ),
        offsets=tuple(
            _value(
                fit,
                _first_name(fit, tie.parameter),
                component,
                numbers[component],
                known.get(component),
            )
            for component, tie in ties.items()
        ),
        warnings=warnings if unknown is None else (*warnings, unknown),
    )
