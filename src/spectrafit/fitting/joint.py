r"""Fit several spectra together, with shared, tied and free parameters.

`fit_joint` solves one least-squares problem over all points of :math:`m` spectra. One model
describes every spectrum. Of its parameters

- a *shared* one has one value for all spectra;
- one that *follows a condition* is :math:`p + f c_i` in spectrum :math:`i`, with one fitted
  :math:`p` and the condition :math:`c_i` of that spectrum, such as its incident energy or its
  magnetic field (`ConditionTie`);
- every other one belongs to its spectrum alone.

Nothing here knows a technique: a RIXS cut, an MCD series over the field and a temperature series
differ only in what is shared and which condition a line follows.

The problem is written as one flat `FitModel`. Component ``c`` becomes ``c_s0``, ``c_s1``, ... and
each copy sees its spectrum only. A shared or following parameter varies in the first copy, and the
others are tied to it by a constant. That form is what the single fit already works on, so the
stationarity check, the T0 covariance, the sigma policy and the derived quantities are the same
functions, read once over the joined points. The result then has the names a user knows: a shared
parameter keeps the name of the model and its copies are left out.

The noise. With a sigma for every spectrum it is the truth. Without one, each spectrum has a scale
of its own (``scale_per_spectrum``, the default) or one scale holds for all points
(``common_scale``). With the first, the check and T0 read the residuals divided by the scale of
their spectrum. That scale is :math:`\sqrt{\mathrm{rss}_i / \nu_i}` with the spare points
:math:`\nu_i` of the spectrum, its points less its share of the parameters. It weights the spectra,
so the values depend on it too. A spectrum with fewer than two spare points or without scatter has
no scale, and the fit is refused; below ten spare points the engine warns.

The error of a shared parameter does not count that the weights are estimated. For a mean of
:math:`k` spectra with the true weights :math:`w_i`, expanding to first order in
:math:`1/\nu_i` gives a variance too small by the factor

.. math:: 1 + 4 \sum_i \frac{w_i (1 - w_i)}{\nu_i} = 1 + \frac{4 (1 - 1/k)}{\nu}

(Meier 1953), the right side for equal spectra. So short spectra are worse, and more spectra need
more points each: a 95 % interval holds the truth in at least 93 % from about 15 spare points with
two spectra, 24 with five and 30 with twenty (drawn, 200,000 each). With one scale for all,
the fit warns where the spectra scatter differently (`spectrafit.fitting.unequal_noise`). A set in
which only some spectra have a sigma is refused.

The conditions are taken as exact. Where one that a parameter follows, or the zero of an energy-loss
axis, has a sigma above zero, the fit warns that its error bars leave it out
(`spectrafit.fitting.condition_sigma`).

One spectrum is no joint fit: it goes through `fit_spectrum`, bit for bit, and is stored in the form
of the single fit.
"""

import itertools
import logging
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Final

import numpy as np
from pydantic import BaseModel, ConfigDict

from spectrafit.errors import describe, shorten
from spectrafit.fitting._core import CoreEngine
from spectrafit.fitting.autocorrelation import (
    AUTOCORRELATION_ALPHA,
    LEVEL_VERSION,
    VariedParameters,
    residual_correlation,
)
from spectrafit.fitting.condition_sigma import condition_sigma_warnings
from spectrafit.fitting.counting import low_counts_warning
from spectrafit.fitting.derived import derived_quantities, quantity_dependencies
from spectrafit.fitting.engine import Vector
from spectrafit.fitting.estimate_shift import estimate_shift_warning, with_estimate_shift
from spectrafit.fitting.linearisation import TAU_DEFAULT, Linearisation, linearise
from spectrafit.fitting.plateau import plateau_warning
from spectrafit.fitting.run import (
    agreed_conditions,
    drop_one_dchi2,
    fit_spectrum,
    settings_record,
    subtraction_record,
)
from spectrafit.fitting.sigma_policy import parameter_sigmas, stored_parameter
from spectrafit.fitting.spectrum_names import spectrum_text, with_signals
from spectrafit.fitting.stationarity import stationarity_from, stationarity_warning
from spectrafit.fitting.t0 import (
    RCOND,
    component_requirement,
    component_significance,
    t0_from,
    vertex_definition,
)
from spectrafit.fitting.types import (
    ConditionTie,
    CorrelatedResidualsWarning,
    DerivedQuantity,
    EngineInfo,
    EngineOutcome,
    EngineWarning,
    FitData,
    FitError,
    FitRequest,
    FitWarning,
    JointFitResult,
    JointOutcome,
    JointProblem,
    JointRequest,
    JointSpectrumFit,
    StationarityCheck,
)
from spectrafit.fitting.unequal_noise import unequal_noise_warning
from spectrafit.model.components import (
    AREA_TIE_KINDS,
    AnyTie,
    AreaRatioTie,
    ComponentModel,
    FitModel,
    LinearTie,
    OffsetTie,
    ParameterSpec,
    ParamRef,
    apply_ties,
    component_parameters,
    parse_qualified,
    qualified,
    tie_terms,
)
from spectrafit.prep.units import parameter_units
from spectrafit.project.tiers import (
    JointNoiseModel,
    JointSpectrum,
    ModelledResult,
    OperationRef,
    ResidualCorrelation,
)
from spectrafit.project.uncertainty import (
    Covariance,
    NoSigma,
    Sigma,
    UncertaintyResult,
)

__all__ = ["fit_joint", "name_in_spectrum", "stored_joint"]

_LOG: Final = logging.getLogger(__name__)

_MARKED: Final = re.compile(r"_s\d+$")
"""The end of a component id that names a spectrum."""

_TOKEN: Final = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?")
"""A component id or a qualified name in a message."""

_KEPT_CURVES: Final = 4
"""Curves the engine keeps per spectrum: a difference step moves the parameters of one spectrum, and
the curves of the others are read again."""


def _mark(component_id: str, place: int) -> str:
    """Name the copy of a component for one spectrum.

    Args:
        component_id (str): The component of the model.
        place (int): The spectrum, from 0.

    Returns:
        str: ``<id>_s<place>``, the name the stored result uses.
    """
    return f"{component_id}_s{place}"


def name_in_spectrum(component: ComponentModel, parameter: str, place: int) -> str:
    """Name a parameter that belongs to one spectrum of a joint fit.

    Args:
        component (ComponentModel): The component of the model.
        parameter (str): One of its parameters.
        place (int): The spectrum, from 0.

    Returns:
        str: The qualified name of the parameter in the copy ``<id>_s<place>``.
    """
    copy = component.model_copy(update={"id": _mark(component.id, place)})
    return qualified(copy, parameter)


class _Names(BaseModel):
    """How the names of the flat model read in the result.

    Attributes:
        parameters (dict[str, str]): The name in the result by flat name.
        components (dict[str, str]): The id in the result of a component that is shared as a
            whole, by flat id.
        copies (frozenset[str]): Flat names and ids the result leaves out: they repeat a shared
            one.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    parameters: dict[str, str]
    components: dict[str, str]
    copies: frozenset[str]

    def text(self, message: str) -> str:
        """Replace every flat name and id in a sentence.

        Args:
            message (str): The sentence.

        Returns:
            str: The sentence with the names of the result.
        """
        known = {**self.parameters, **self.components}
        return _TOKEN.sub(lambda found: known.get(found[0], found[0]), message)

    def apply(self, value: object) -> object:
        """Rename in the plain values of a dumped model, entries about a copy left out.

        Args:
            value (object): A mapping, a sequence or a leaf.

        Returns:
            object: The same shape in the names of the result. A list of names holds each once,
                and the names a sigma is conditional on stay sorted.
        """
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, dict):
            renamed = {key: self.apply(item) for key, item in value.items()}
            marks = renamed.get("conditional_on")
            if isinstance(marks, tuple):
                renamed["conditional_on"] = tuple(sorted(marks))
            return renamed
        if isinstance(value, tuple):
            items = tuple(self.apply(item) for item in value if not self._is_copy(item))
            names = items and all(isinstance(item, str) for item in items)
            return tuple(dict.fromkeys(items)) if names else items
        return value

    def _is_copy(self, item: object) -> bool:
        if not isinstance(item, dict):
            return False
        return item.get("name") in self.copies or item.get("component") in self.copies

    def of[M: BaseModel](self, model: M) -> M:
        """Return a model in the names of the result, validated again.

        Args:
            model (M): A model in flat names.

        Returns:
            M: The same model, renamed.
        """
        return type(model).model_validate(self.apply(model.model_dump()))


def _names(request: JointRequest, flat: FitModel) -> _Names:
    """Work out the names of the result.

    Args:
        request (JointRequest): What is fitted.
        flat (FitModel): The flat model, the copies in the order of the spectra.

    Returns:
        _Names: A shared parameter has the name of the model, every other one its flat name.
    """
    shared = set(request.shared)
    parameters: dict[str, str] = {}
    components: dict[str, str] = {}
    copies: set[str] = set()
    width = len(request.model.components)
    for at, copy in enumerate(flat.components):
        original = request.model.components[at % width]
        names = {qualified(copy, n): qualified(original, n) for n, _ in component_parameters(copy)}
        common = {name: own for name, own in names.items() if own in shared}
        parameters |= common
        repeated = set(common) if at >= width else set[str]()
        if len(common) == len(names):
            components[copy.id] = original.id
            repeated |= {copy.id} if at >= width else set()
        copies |= repeated
    return _Names(parameters=parameters, components=components, copies=frozenset(copies))


def _check(request: JointRequest) -> None:
    """Refuse a request that has no defined joint fit.

    Args:
        request (JointRequest): The request.

    Raises:
        FitError: A spectrum has no unmasked point, only some spectra have a sigma, their units
            differ, a component id ends like the mark of a spectrum, or a shared or following
            parameter is tied inside the model.
    """
    for place, spectrum in enumerate(request.spectra):
        if len(spectrum.data.masked) == len(spectrum.data.x):
            problem = f"spectrum {spectrum_text(place, spectrum.signal)} has no unmasked points"
            raise FitError(problem, "check the range of its mask, or leave this spectrum out")
    bare = [s.signal for s in request.spectra if s.data.sigma is None]
    if bare and len(bare) < len(request.spectra):
        problem = (
            f"{len(bare)} of {len(request.spectra)} spectra have no sigma, so they cannot be "
            f"weighed against the others: {', '.join(bare)}"
        )
        raise FitError(problem, "give every spectrum a sigma, or fit all of them without one")
    for kind, units in (
        ("axis", {s.data.axis_unit for s in request.spectra}),
        ("value", {s.data.value_unit for s in request.spectra}),
    ):
        if len(units) > 1:
            named = ", ".join(shorten(unit) for unit in sorted(units))
            problem = f"the spectra have different {kind} units: {named}"
            raise FitError(problem, "convert them to one unit first")
    for component in request.model.components:
        if _MARKED.search(component.id):
            problem = f"the component id {shorten(component.id)} ends like the mark of a spectrum"
            raise FitError(problem, "use an id that does not end in _s and a number")
    targets = {tie_terms(request.model, tie).target for tie in request.model.ties}
    for name in (*request.shared, *(tie.parameter for tie in request.condition_ties)):
        parse_qualified(request.model, name)
        if name in targets:
            problem = f"{name} is tied inside the model, so it follows what that tie reads"
            raise FitError(problem, "share the parameter the tie reads instead")


def _shift(request: JointRequest, tie: ConditionTie, place: int) -> float:
    """Return what a condition adds to a parameter in one spectrum.

    Args:
        request (JointRequest): The request.
        tie (ConditionTie): The tie.
        place (int): The spectrum.

    Returns:
        float: The factor times the condition.

    Raises:
        FitError: The spectrum lacks the condition, it has another unit and no factor converts
            it, or it has another unit than in the first spectrum.
    """
    spectrum, first = request.spectra[place], request.spectra[0]
    by_name = {condition.name: condition for condition in spectrum.conditions}
    condition = by_name.get(tie.condition)
    if condition is None:
        named = spectrum_text(place, spectrum.signal)
        problem = f"{named} has no condition {shorten(tie.condition)}"
        raise FitError(problem, f"record it for every spectrum, or do not tie {tie.parameter}")
    data = spectrum.data
    units = parameter_units(request.model, axis_unit=data.axis_unit, value_unit=data.value_unit)
    wanted = (
        units[tie.parameter]
        if tie.factor is None
        else next(c.unit for c in first.conditions if c.name == tie.condition)
    )
    if condition.unit != wanted:
        problem = (
            f"the condition {shorten(tie.condition)} of "
            f"{spectrum_text(place, spectrum.signal)} is in "
            f"{shorten(condition.unit)}, not in {shorten(wanted)}"
        )
        next_step = "record it in one unit, and give a factor if the parameter has another one"
        raise FitError(problem, next_step)
    return condition.value * (1.0 if tie.factor is None else tie.factor)


def _moved(spec: ParameterSpec, by: float) -> ParameterSpec:
    """Move the start value and the bounds of a parameter.

    Args:
        spec (ParameterSpec): The parameter.
        by (float): How far.

    Returns:
        ParameterSpec: The moved parameter.
    """
    return ParameterSpec(
        value=spec.value + by,
        min=None if spec.min is None else spec.min + by,
        max=None if spec.max is None else spec.max + by,
        vary=spec.vary,
    )


def _placed(tie: AnyTie, place: int) -> AnyTie:
    """Return a tie of the model between the copies of one spectrum.

    Args:
        tie (AnyTie): The tie.
        place (int): The spectrum.

    Returns:
        AnyTie: The same tie with marked ids.
    """

    def at(ref: ParamRef) -> ParamRef:
        return ref.model_copy(update={"id": _mark(ref.id, place)})

    if isinstance(tie, AreaRatioTie):
        return tie.model_copy(
            update={
                "target_component": _mark(tie.target_component, place),
                "source_component": _mark(tie.source_component, place),
            }
        )
    if isinstance(tie, LinearTie):
        terms = tuple(t.model_copy(update={"source": at(t.source)}) for t in tie.terms)
        return tie.model_copy(update={"target": at(tie.target), "terms": terms})
    return tie.model_copy(update={"target": at(tie.target), "source": at(tie.source)})


def _flat_problem(request: JointRequest) -> JointProblem:
    """Write a joint fit as one flat model with ties between its copies.

    Args:
        request (JointRequest): A checked request.

    Returns:
        JointProblem: One copy of the model per spectrum. A shared parameter, or one that follows
            a condition, varies in the first copy and is tied to it in the others.
    """
    components: list[ComponentModel] = []
    ties: list[AnyTie] = []
    places: dict[str, int] = {}
    follows = {tie.parameter: tie for tie in request.condition_ties}
    linked = {*request.shared, *follows}
    for place in range(len(request.spectra)):
        for component in request.model.components:
            marked = _mark(component.id, place)
            places[marked] = place
            specs: dict[str, ParameterSpec] = {}
            for name, spec in component_parameters(component):
                key = qualified(component, name)
                if key not in linked:
                    continue
                tie = follows.get(key)
                shift = 0.0 if tie is None else _shift(request, tie, place)
                if place == 0:
                    specs[name] = _moved(spec, shift)
                    continue
                specs[name] = ParameterSpec(value=spec.value + shift, vary=False)
                delta = 0.0 if tie is None else shift - _shift(request, tie, 0)
                first = ParamRef(kind=component.kind, id=_mark(component.id, 0), param=name)
                target = first.model_copy(update={"id": marked})
                ties.append(OffsetTie(target=target, source=first, delta=delta))
            components.append(component.model_copy(update={"id": marked, **specs}))
        ties += [_placed(tie, place) for tie in request.model.ties]
    return JointProblem(
        model=FitModel(components=tuple(components), ties=tuple(ties)),
        places=places,
        datasets=tuple(spectrum.data for spectrum in request.spectra),
        noise_model=request.noise_model,
        settings=request.settings,
    )


def _joined(datasets: Sequence[FitData]) -> FitData:
    """Join the points of the spectra, in their order.

    Args:
        datasets (Sequence[FitData]): The spectra; all have a sigma or none has.

    Returns:
        FitData: All points, the masked indices moved along; declared as counts only where every
            spectrum is.
    """
    first = datasets[0]
    masked: list[int] = []
    start = 0
    for data in datasets:
        masked += [start + index for index in data.masked]
        start += len(data.x)
    sigma = [value for data in datasets for value in data.sigma or ()]
    counts = all(data.noise == "counts" for data in datasets)
    return FitData(
        x=tuple(value for data in datasets for value in data.x),
        y=tuple(value for data in datasets for value in data.y),
        sigma=tuple(sigma) or None,
        masked=tuple(masked),
        axis_unit=first.axis_unit,
        value_unit=first.value_unit,
        noise="counts" if counts else None,
    )


def _own_points(problem: JointProblem) -> dict[str, slice]:
    """Say which of the joined points belong to the spectrum of each component.

    Args:
        problem (JointProblem): The problem.

    Returns:
        dict[str, slice]: The points of `_joined`, by flat component id.
    """
    ends = list(itertools.accumulate((len(data.x) for data in problem.datasets), initial=0))
    return {name: slice(ends[at], ends[at + 1]) for name, at in problem.places.items()}


class _JointEngine:
    """Core's joint fit behind the `Engine` port, so that what reads an engine reads this one.

    The data an engine is handed are the joined points; which point belongs to which spectrum is
    in the problem, so the abscissa and the values handed in are not read.
    """

    def __init__(self, problem: JointProblem) -> None:
        """Take the problem.

        Args:
            problem (JointProblem): The flat model and the spectra.
        """
        self._problem = problem
        self._core = CoreEngine()
        self._curves: list[dict[tuple[float, ...], Vector]] = [{} for _ in problem.datasets]
        self._parts = [problem.part(place) for place in range(len(problem.datasets))]

    @property
    def info(self) -> EngineInfo:
        """Name the engine.

        Returns:
            EngineInfo: spectrafit-core and its version.
        """
        return self._core.info

    def curve(self, place: int, resolved: Mapping[str, float]) -> Vector:
        """Evaluate one spectrum, or read the curve again where its values were just seen.

        Args:
            place (int): The spectrum.
            resolved (Mapping[str, float]): The flat values, ties applied.

        Returns:
            Vector: The model at its points; not to be changed.
        """
        part = self._parts[place]
        values = {
            name: resolved[name]
            for component in part.components
            for name in (qualified(component, n) for n, _ in component_parameters(component))
        }
        key, kept = tuple(values.values()), self._curves[place]
        if key not in kept:
            if len(kept) >= _KEPT_CURVES:
                del kept[next(iter(kept))]
            kept[key] = self._core.evaluate(part, self._problem.datasets[place], values)
        return kept[key]

    def evaluate(self, model: FitModel, data: FitData, values: Mapping[str, float]) -> Vector:
        """Evaluate the flat model, or some of its components, at all points.

        Args:
            model (FitModel): The flat model, or a model of some of its components.
            data (FitData): Not read; the points are those of the problem.
            values (Mapping[str, float]): A value for every parameter of ``model``.

        Returns:
            Vector: The curves of the spectra, one after the other; 0 for a spectrum none of the
                components belongs to.
        """
        del data
        resolved = apply_ties(model, values)
        if len(model.components) == len(self._problem.model.components):
            return np.concatenate(
                [self.curve(place, resolved) for place in range(len(self._parts))]
            )
        curves: list[Vector] = []
        for place, points in enumerate(self._problem.datasets):
            chosen = tuple(c for c in model.components if self._problem.places[c.id] == place)
            if not chosen:
                curves.append(np.zeros(len(points.x), dtype=np.float64))
                continue
            part = FitModel(components=chosen)
            own = {
                qualified(c, n): resolved[qualified(c, n)]
                for c in chosen
                for n, _ in component_parameters(c)
            }
            curves.append(self._core.evaluate(part, points, own))
        return np.concatenate(curves)

    def solve(self, request: FitRequest) -> EngineOutcome:
        """Fit the flat model of a request to the spectra of the problem.

        Args:
            request (FitRequest): The flat model with its start values; its data are the joined
                points and are not read.

        Returns:
            EngineOutcome: Core's outcome.
        """
        problem = self._problem.model_copy(
            update={"model": request.model, "settings": request.settings}
        )
        return self._core.solve_joint(problem).outcome


class _Judged(BaseModel):
    """A solved joint fit with its checks, in flat names.

    Attributes:
        lin (Linearisation): The flat model at the endpoint, over the joined points.
        check (StationarityCheck): The stationarity check.
        uncertainty (UncertaintyResult): The T0 covariance.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    lin: Linearisation
    check: StationarityCheck
    uncertainty: UncertaintyResult


def _weighted(datasets: Sequence[FitData], levels: Sequence[float | None]) -> tuple[FitData, ...]:
    """Give each spectrum its estimated noise as sigma.

    Args:
        datasets (Sequence[FitData]): The spectra, without a sigma.
        levels (Sequence[float | None]): The noise of each.

    Returns:
        tuple[FitData, ...]: The weighted spectra; as given unless every noise is known.
    """
    known = [level for level in levels if level is not None]
    if len(known) != len(datasets):
        return tuple(datasets)
    return tuple(
        data.model_copy(update={"sigma": (level,) * len(data.x)})
        for data, level in zip(datasets, known, strict=True)
    )


def _judge(problem: JointProblem, outcome: EngineOutcome, *, scaled: bool, tau: float) -> _Judged:
    """Check the endpoint of a joint fit and give its T0 uncertainty.

    Args:
        problem (JointProblem): The problem, its spectra weighted by an estimated noise if each
            has its own.
        outcome (EngineOutcome): The engine's outcome.
        scaled (bool): Whether each spectrum has an estimated scale of its own. The covariance is
            then scaled by the residuals, and there is none where a scale is missing.
        tau (float): Stationarity tolerance.

    Returns:
        _Judged: The check and the uncertainty.

    Raises:
        FitError: The model is not finite where the check evaluates it.
    """
    engine, data = _JointEngine(problem), _joined(problem.datasets)

    def evaluate(values: Mapping[str, float]) -> Vector:
        return engine.evaluate(problem.model, data, values)

    endpoint = {p.name: p.value for p in outcome.parameters}
    try:
        lin = linearise(evaluate, problem.model, data, endpoint, tau)
        check = stationarity_from(lin, tau)
    except ValueError as error:
        cause = f"the stationarity check cannot run at the engine's endpoint: {describe(error)}"
        raise FitError(
            cause, "bound the parameters away from where the model is undefined"
        ) from error
    unsettled = scaled and data.sigma is None
    found = t0_from(
        lin,
        scaling="absolute" if unsettled else None,
        stationarity=check,
        estimated=scaled,
    )
    found = vertex_definition(component_significance(found, problem.model), problem.model)
    if not unsettled:
        request = FitRequest(model=problem.model, data=data, settings=problem.settings)
        weighted = lin.rss if scaled else outcome.rss
        full = outcome.model_copy(update={"rss": weighted})
        found = component_requirement(found, drop_one_dchi2(engine, request, full, found))
    return _Judged(lin=lin, check=check, uncertainty=found)


def _spare_points(lin: Linearisation, held: Sequence[str], sizes: Sequence[int]) -> list[float]:
    r"""Return the points of each spectrum less its share of the parameters.

    The share is the sum of the leverages of its points, the diagonal of
    :math:`U U^\mathsf{T}` for the left singular vectors :math:`U` of the weighted Jacobian with
    columns of unit length. The shares add up to the rank.

    Args:
        lin (Linearisation): The model at the endpoint.
        held (Sequence[str]): Parameters held at a bound, whose columns are left out.
        sizes (Sequence[int]): The number of points of each spectrum, masked ones included.

    Returns:
        list[float]: One number per spectrum, not negative.
    """
    columns = [k for k, (name, _, _) in enumerate(lin.plan) if name not in held]
    jacobian = lin.jacobian_array()[:, columns]
    lengths = np.linalg.norm(jacobian, axis=0)
    left, singular, _ = np.linalg.svd(
        jacobian / np.where(lengths > 0.0, lengths, 1.0), full_matrices=False
    )
    kept = left[:, singular > RCOND * max(singular, default=0.0)]
    spare = 1.0 - np.sum(kept * kept, axis=1)
    spare[list(lin.data.masked)] = 0.0
    stops = np.cumsum(sizes)[:-1]
    return [max(0.0, math.fsum(part.tolist())) for part in np.split(spare, stops)]


def _reads(problem: JointProblem, place: int, free: Sequence[str]) -> tuple[str, ...]:
    """Name the varied parameters that move the curve of one spectrum directly or by a tie.

    Args:
        problem (JointProblem): The problem.
        place (int): The spectrum.
        free (Sequence[str]): The varied flat names.

    Returns:
        tuple[str, ...]: Those of its own copies, and those the ties of its copies lead back to.
    """
    reads = {t.target: t.reads for t in (tie_terms(problem.model, x) for x in problem.model.ties)}
    pending = [
        qualified(component, name)
        for component in problem.part(place).components
        for name, _ in component_parameters(component)
    ]
    seen: set[str] = set()
    while pending:
        name = pending.pop()
        if name not in seen:
            seen.add(name)
            pending += reads.get(name, ())
    return tuple(name for name in free if name in seen)


def _correlations(
    problem: JointProblem, lin: Linearisation, *, shared: bool, noise_estimated: bool
) -> tuple[tuple[ResidualCorrelation, ...], tuple[CorrelatedResidualsWarning, ...]]:
    """Test the residuals of each spectrum by themselves: neighbours are points of one spectrum.

    Each of :math:`m` spectra is judged at the level divided by :math:`m`, so the whole fit gives a
    false alarm as rarely as the fit of one spectrum.

    Args:
        problem (JointProblem): The problem.
        lin (Linearisation): The model at the endpoint.
        shared (bool): Whether the request shares a parameter, which the warning then names as a
            possible cause.
        noise_estimated (bool): Whether the user gave no errors.

    Returns:
        tuple[tuple[ResidualCorrelation, ...], tuple[CorrelatedResidualsWarning, ...]]: One verdict
            per spectrum, and a warning for each with correlated residuals.
    """
    engine, specs = _JointEngine(problem), dict(lin.specs)
    fitted = np.split(np.array(lin.f0), np.cumsum([len(d.x) for d in problem.datasets])[:-1])
    verdicts: list[ResidualCorrelation] = []
    warnings: list[CorrelatedResidualsWarning] = []
    for place, data in enumerate(problem.datasets):
        names = _reads(problem, place, lin.free)

        def curve(values: Vector, names: tuple[str, ...] = names, place: int = place) -> Vector:
            moved = {**lin.endpoint, **dict(zip(names, values.tolist(), strict=True))}
            return engine.curve(place, apply_ties(problem.model, moved))

        lower = (specs[name].min for name in names)
        upper = (specs[name].max for name in names)
        varied = VariedParameters(
            curve=curve,
            values=tuple(lin.endpoint[name] for name in names),
            lower=tuple(-math.inf if bound is None else bound for bound in lower),
            upper=tuple(math.inf if bound is None else bound for bound in upper),
        )
        verdict, warning = residual_correlation(
            data,
            fitted[place],
            parameters=varied,
            noise_estimated=noise_estimated,
            shared=shared,
        )
        if warning is not None and warning.p_value < AUTOCORRELATION_ALPHA / len(fitted):
            message = f"Spectrum {place}: {warning.message}"
            warnings.append(warning.model_copy(update={"message": message}))
        elif warning is not None:
            verdict = ResidualCorrelation(verdict="none_found", level_version=LEVEL_VERSION)
        verdicts.append(verdict)
    return tuple(verdicts), tuple(warnings)


def _overall(verdicts: Sequence[ResidualCorrelation]) -> ResidualCorrelation:
    """Return the verdict of the whole fit.

    Args:
        verdicts (Sequence[ResidualCorrelation]): The verdict of each spectrum.

    Returns:
        ResidualCorrelation: Correlated if one spectrum is, not tested if none was.
    """
    found = Counter(verdict.verdict for verdict in verdicts)
    if found["correlated_residuals"]:
        return ResidualCorrelation(verdict="correlated_residuals", level_version=LEVEL_VERSION)
    if found["none_found"]:
        return ResidualCorrelation(verdict="none_found", level_version=LEVEL_VERSION)
    return ResidualCorrelation(verdict="not_tested", level_version=LEVEL_VERSION)


def _relative_variance(
    names: Sequence[str], problem: JointProblem, lin: Linearisation, covariance: Covariance
) -> float | None:
    r"""Return the relative variance of a product of parameters.

    Args:
        names (Sequence[str]): The parameters, flat names.
        problem (JointProblem): The problem, whose ties say which parameter a copy repeats.
        lin (Linearisation): The model at the endpoint.
        covariance (Covariance): The T0 covariance of the varied parameters.

    Returns:
        float | None: :math:`\sum_{jk} C_{jk} / (p_j p_k)`; None where a parameter is 0, is tied
            by more than a shared value, or varies without an entry in the covariance.
    """
    ties = {tie_terms(problem.model, tie).target: tie for tie in problem.model.ties}
    places: list[tuple[int, float]] = []
    for name in names:
        value, tie = lin.endpoint[name], ties.get(name)
        leader = name
        if tie is not None:
            if not isinstance(tie, OffsetTie) or tie.delta != 0.0:
                return None
            leader = tie_terms(problem.model, tie).reads[0]
        if leader in covariance.names and value != 0.0:
            places.append((covariance.names.index(leader), value))
        elif leader in ties or leader in lin.free or value == 0.0:
            return None
    entries = [(covariance.matrix[j][k], p * q) for j, p in places for k, q in places]
    known = [entry / product for entry, product in entries if entry is not None]
    return math.fsum(known) if known and len(known) == len(entries) else None


def _with_copied_sigma(
    quantity: DerivedQuantity, component: ComponentModel, problem: JointProblem, judged: _Judged
) -> DerivedQuantity:
    r"""Give a derived quantity of a copy the error the engine withholds for a tied parameter.

    The engine gives the area and the width of the first copy an error and those of the others
    none, since their shared width is tied. For a Gaussian or a Lorentzian the area is a constant
    times height and width and the FWHM one times the width, so :math:`(\sigma_q / q)^2` is
    `_relative_variance` of the parameters it depends on.

    Args:
        quantity (DerivedQuantity): The quantity, in flat names.
        component (ComponentModel): Its component.
        problem (JointProblem): The problem.
        judged (_Judged): The endpoint and its covariance.

    Returns:
        DerivedQuantity: With a sigma of T0's method; unchanged where the engine gave one, for
            another line shape, and where the variance is not known.
    """
    covariance = judged.uncertainty.covariance
    withheld = quantity.sigma.reason if isinstance(quantity.sigma, NoSigma) else None
    if (
        withheld not in {"tied_dependency", "not_estimated"}
        or component.kind not in AREA_TIE_KINDS
        or not judged.check.passed
        or quantity.value is None
        or not isinstance(covariance, Covariance)
    ):
        return quantity
    names = quantity_dependencies(component, quantity.quantity, varied_only=False)
    variance = _relative_variance(names, problem, judged.lin, covariance)
    methods = [p.sigma.method for p in judged.uncertainty.parameters if isinstance(p.sigma, Sigma)]
    if variance is None or not variance > 0.0 or not methods:
        return quantity
    sigma = Sigma(value=abs(quantity.value) * math.sqrt(variance), method=methods[0])
    held = tuple(sorted(judged.check.held))
    return quantity.model_copy(update={"sigma": sigma, "conditional_on": held})


def _numbers(lin: Linearisation, sizes: Sequence[int]) -> list[float]:
    """Return the sum of the squared residuals of each spectrum, without a weight.

    Args:
        lin (Linearisation): The model at the endpoint.
        sizes (Sequence[int]): The number of points of each spectrum.

    Returns:
        list[float]: One sum per spectrum over its unmasked points.
    """
    squares = (np.array(lin.data.y, dtype=np.float64) - np.array(lin.f0)) ** 2
    squares[list(lin.data.masked)] = 0.0
    return [float(np.sum(part)) for part in np.split(squares, np.cumsum(sizes)[:-1])]


def _noise_model(request: JointRequest) -> JointNoiseModel:
    """Name where the size of the noise comes from.

    Args:
        request (JointRequest): A checked request.

    Returns:
        JointNoiseModel: ``given_sigma``, or the estimate the request asks for.
    """
    given = request.spectra[0].data.sigma is not None
    return "given_sigma" if given else request.noise_model


def _solved(problem: JointProblem, signals: Sequence[str]) -> JointOutcome:
    """Run the engine on a joint fit.

    Args:
        problem (JointProblem): The problem.
        signals (Sequence[str]): The content ids of its spectra.

    Returns:
        JointOutcome: What the engine found.

    Raises:
        FitError: The engine refuses the fit; the text names the signal of a spectrum.
    """
    try:
        return CoreEngine().solve_joint(problem)
    except FitError as error:
        raise FitError(with_signals(error.problem, signals), error.next_step) from error


def _naming(warning: FitWarning, signals: Sequence[str]) -> FitWarning:
    """Name the signal of each spectrum a warning counts.

    Args:
        warning (FitWarning): The warning.
        signals (Sequence[str]): The content ids of the spectra.

    Returns:
        FitWarning: The same warning, only its sentence changed.
    """
    message = with_signals(warning.message, signals)
    if isinstance(warning, EngineWarning):
        message = message.replace("these datasets", "these spectra")
    return warning.model_copy(update={"message": message})


def _fit_several(request: JointRequest, tau: float) -> JointFitResult:
    """Fit two or more spectra together.

    Args:
        request (JointRequest): A checked request.
        tau (float): Stationarity tolerance.

    Returns:
        JointFitResult: The result in the names a user knows.

    Raises:
        FitError: Without sigma there are no more points than free parameters, or the engine or
            the check refuses the fit.
    """
    signals = tuple(spectrum.signal for spectrum in request.spectra)
    noise = _noise_model(request)
    scaled = noise == "scale_per_spectrum"
    problem = _flat_problem(request)
    points = [len(data.x) - len(data.masked) for data in problem.datasets]
    free = sum(spec.vary for c in problem.model.components for _, spec in component_parameters(c))
    if noise != "given_sigma" and sum(points) <= free:
        cause = (
            f"{sum(points)} points for {free} free parameters without sigma: the noise scale is "
            "undefined, so the endpoint cannot be checked"
        )
        raise FitError(cause, "give sigma, add points or share more parameters")
    names = _names(request, problem.model)
    try:
        solved = _solved(problem, signals)
    except FitError as error:
        raise FitError(names.text(error.problem), names.text(error.next_step)) from error
    outcome = solved.outcome
    if scaled:
        weighted = _weighted(problem.datasets, solved.noise_levels)
        problem = problem.model_copy(update={"datasets": weighted})
    judged = _judge(problem, outcome, scaled=scaled, tau=tau)
    lin, check = judged.lin, judged.check
    sizes = [len(data.x) for data in problem.datasets]
    verdicts, correlated = _correlations(
        problem, lin, shared=bool(request.shared), noise_estimated=noise != "given_sigma"
    )
    units = request.spectra[0].data
    flat_units = parameter_units(
        problem.model, axis_unit=units.axis_unit, value_unit=units.value_unit
    )
    by_id = {component.id: component for component in problem.model.components}
    derived = derived_quantities(
        problem.model,
        outcome,
        judged.uncertainty,
        sigmas=parameter_sigmas(outcome, judged.uncertainty),
        axis_unit=units.axis_unit,
        value_unit=units.value_unit,
        stationary=check.passed,
    )
    derived = tuple(
        _with_copied_sigma(quantity, by_id[quantity.component], problem, judged)
        for quantity in derived
    )
    shown = parameter_sigmas(outcome, judged.uncertainty).with_sigma
    shifted = estimate_shift_warning(lin, judged.uncertainty, shown)
    renamed = names.of(outcome)
    uncertainty = names.of(with_estimate_shift(judged.uncertainty, shifted))
    squares, spares = _numbers(lin, sizes), _spare_points(lin, check.held, sizes)
    one_scale = noise == "common_scale" and bool(shown)
    unequal = unequal_noise_warning(squares, spares) if one_scale else None
    failed = stationarity_warning(check)
    plateau = plateau_warning(lin, tau)
    counts = low_counts_warning(
        _JointEngine(problem), lin, problem.model, names.components, _own_points(problem)
    )
    if failed is not None:
        _LOG.info("non-stationary endpoint of a joint fit: %s", failed.message)
    own: tuple[FitWarning, ...] = (
        *((names.of(failed),) if failed is not None else ()),
        *((names.of(plateau),) if plateau is not None else ()),
        *correlated,
        *((unequal,) if unequal is not None else ()),
        *condition_sigma_warnings(request),
        *((counts,) if counts is not None else ()),
        *((names.of(shifted),) if shifted is not None else ()),
    )
    order = [parameter.name for parameter in renamed.parameters]
    rows = zip(
        request.spectra,
        points,
        squares,
        solved.noise_levels,
        spares,
        verdicts,
        strict=True,
    )
    spectra = tuple(
        JointSpectrumFit(
            signal=spectrum.signal,
            parameters=_members(problem, place, names, order),
            n_points=used,
            rss=rss,
            noise_level=level,
            spare_points=spare,
            residual_correlation=verdict,
        )
        for place, (spectrum, used, rss, level, spare, verdict) in enumerate(rows)
    )
    return JointFitResult(
        request=request,
        outcome=renamed,
        stationarity=names.of(check),
        warnings=tuple(_naming(warning, signals) for warning in (*renamed.warnings, *own)),
        uncertainty=uncertainty,
        sigmas=parameter_sigmas(renamed, uncertainty),
        derived=tuple(names.of(q) for q in derived if q.component not in names.copies),
        parameter_units={
            names.parameters.get(name, name): unit
            for name, unit in flat_units.items()
            if name not in names.copies
        },
        spectra=spectra,
        noise_model=noise,
        residual_correlation=_overall(verdicts),
    )


def _members(
    problem: JointProblem, place: int, names: _Names, order: Sequence[str]
) -> tuple[str, ...]:
    """Name the parameters the model of one spectrum reads, in the order of the result.

    Args:
        problem (JointProblem): The problem.
        place (int): The spectrum.
        names (_Names): The names of the result.
        order (Sequence[str]): The parameters of the result.

    Returns:
        tuple[str, ...]: The shared ones and its own.
    """
    flat = (
        qualified(component, name)
        for component in problem.part(place).components
        for name, _ in component_parameters(component)
    )
    read = {names.parameters.get(name, name) for name in flat}
    return tuple(name for name in order if name in read)


def _shifted_model(request: JointRequest) -> FitModel:
    """Return the model of the one spectrum of a request, its following parameters moved.

    Args:
        request (JointRequest): A request of one spectrum.

    Returns:
        FitModel: The model as given unless a parameter follows a condition.
    """
    follows = {tie.parameter: tie for tie in request.condition_ties}
    if not follows:
        return request.model
    components: list[ComponentModel] = []
    for component in request.model.components:
        moved = {
            name: _moved(spec, _shift(request, follows[key], 0))
            for name, spec in component_parameters(component)
            if (key := qualified(component, name)) in follows
        }
        components.append(component.model_copy(update=moved))
    return FitModel(components=tuple(components), ties=request.model.ties)


def _fit_one(request: JointRequest, tau: float) -> JointFitResult:
    """Fit the one spectrum of a request by the single fit, whose numbers it returns unchanged.

    Args:
        request (JointRequest): A checked request.
        tau (float): Stationarity tolerance.

    Returns:
        JointFitResult: The numbers of `fit_spectrum`, with the plain names.
    """
    (spectrum,) = request.spectra
    data = spectrum.data
    model = _shifted_model(request)
    fit = fit_spectrum(FitRequest(model=model, data=data, settings=request.settings), tau=tau)
    engine, held = CoreEngine(), fit.stationarity.held

    def evaluate(values: Mapping[str, float]) -> Vector:
        return engine.evaluate(fit.request.model, data, values)

    endpoint = {p.name: p.value for p in fit.outcome.parameters}
    lin = linearise(evaluate, fit.request.model, data, endpoint, tau)
    verdict = fit.residual_correlation or _overall(())
    return JointFitResult(
        request=request,
        outcome=fit.outcome,
        stationarity=fit.stationarity,
        warnings=fit.warnings,
        uncertainty=fit.uncertainty,
        sigmas=fit.sigmas,
        derived=fit.derived,
        parameter_units=fit.parameter_units,
        spectra=(
            JointSpectrumFit(
                signal=spectrum.signal,
                parameters=tuple(endpoint),
                n_points=len(data.x) - len(data.masked),
                rss=_numbers(lin, [len(data.x)])[0],
                spare_points=_spare_points(lin, held, [len(data.x)])[0],
                residual_correlation=verdict,
            ),
        ),
        noise_model=None,
        residual_correlation=verdict,
    )


def fit_joint(request: JointRequest, *, tau: float = TAU_DEFAULT) -> JointFitResult:
    """Fit several spectra with one model whose parameters are shared, tied or free.

    Args:
        request (JointRequest): The spectra, the model, what is shared and what follows a
            condition.
        tau (float): Stationarity tolerance.

    Returns:
        JointFitResult: One fit with one covariance, which names every spectrum. One spectrum
            gives the numbers of the single fit bit for bit.

    Raises:
        FitError: A spectrum has no unmasked point, only some spectra have a sigma, their units
            differ, a condition is missing, or the fit cannot be run or checked.

    Examples:
        >>> import numpy as np
        >>> from spectrafit.fitting.types import JointInput
        >>> from spectrafit.model.components import GaussianPeak
        >>> x = np.linspace(-5.0, 5.0, 81)
        >>> def spectrum(digit, height):
        ...     y = height * np.exp(-0.5 * ((x - 0.4) / 0.8) ** 2)
        ...     data = FitData(
        ...         x=tuple(x),
        ...         y=tuple(y),
        ...         sigma=(0.01,) * 81,
        ...         axis_unit="eV",
        ...         value_unit="1",
        ...     )
        ...     return JointInput(signal="sha256:" + digit * 64, data=data)
        >>> free = ParameterSpec(value=1.0)
        >>> peak = GaussianPeak(id="p", amplitude=free, center=free, sigma=free)
        >>> request = JointRequest(
        ...     spectra=(spectrum("a", 2.0), spectrum("b", 3.0)),
        ...     model=FitModel(components=(peak,)),
        ...     shared=(qualified(peak, "center"), qualified(peak, "sigma")),
        ... )
        >>> result = fit_joint(request)
        >>> [round(p.value, 6) for p in result.outcome.parameters]
        [2.0, 0.4, 0.8, 3.0]
        >>> [len(s.parameters) for s in result.spectra]
        [3, 3]
    """  # noqa: DOC502  # raised by the helpers
    _check(request)
    if len(request.spectra) == 1:
        return _fit_one(request, tau)
    return _fit_several(request, tau)


def stored_joint(result: JointFitResult, operation: OperationRef) -> ModelledResult:
    """Return the storable form of a joint fit; that of the single fit for one spectrum.

    Args:
        result (JointFitResult): The fit.
        operation (OperationRef): The step that made it.

    Returns:
        ModelledResult: The parents are the signals, ascending by content id. The conditions and
            the static subtraction are what all spectra have in common, and each spectrum keeps
            its own beside its parameters and its noise.
    """
    request = result.request
    spectra = tuple(
        JointSpectrum(
            signal=given.signal,
            parameters=found.parameters,
            conditions=given.conditions,
            static_subtraction=subtraction_record(given.data.static_subtraction),
            rss=found.rss,
            noise_level=found.noise_level,
            spare_points=found.spare_points,
        )
        for given, found in zip(request.spectra, result.spectra, strict=True)
    )
    declared = {spectrum.static_subtraction for spectrum in spectra}
    return ModelledResult(
        parents=tuple(spectrum.signal for spectrum in request.spectra),
        parameters=tuple(
            stored_parameter(p, result.sigmas.of(p.name), result.parameter_units[p.name])
            for p in result.outcome.parameters
        ),
        operation=operation,
        covariance=result.outcome.covariance,
        conditions=agreed_conditions(tuple(s.conditions for s in request.spectra)),
        uncertainty=(result.uncertainty,),
        fit_settings=settings_record(request.settings),
        static_subtraction=next(iter(declared)) if len(declared) == 1 else None,
        residual_correlation=result.residual_correlation,
        spectra=spectra if len(spectra) > 1 else (),
        noise_model=result.noise_model,
    )
