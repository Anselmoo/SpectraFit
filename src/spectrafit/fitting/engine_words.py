"""What a refusal of the engine means, in the words of a user.

The engine counts spectra from 0 as datasets and names its reasons by keys. `EngineOutcome.message`
keeps its text as it is, since that is what a result records. The doors show the sentences made
here instead, for the two verdicts a user can act on: a joint fit whose curve describes nothing in
one of its spectra, and a fit that ends with a tied parameter outside its own limits. The engine
varies only the free parameters inside their limits, so it can only check a tied one at the end.
"""

import re
from collections.abc import Mapping, Sequence
from typing import Final

from spectrafit.fitting.sigma_policy import tied_parameters
from spectrafit.fitting.spectrum_names import spectrum_text
from spectrafit.fitting.types import FitError, FitResult, JointFitResult
from spectrafit.model.components import FitModel, parameter_specs, tie_terms

_LOST: Final = re.compile(r"^lost_dataset \([^)]*\)")
"""How the engine starts its message about spectra that the curve does not describe."""

_PLACE: Final = re.compile(r"\bdataset (\d+)")

_NOTE: Final = re.compile(
    r"; tied_outside_limits \((?P<name>\S+)=(?P<value>\S+) is outside its "
    r"(?P<side>min|max) of (?P<limit>[^\s)]+)\)"
)
"""What the engine adds to the message of a fit that failed for another reason."""

_REFUSED: Final = re.compile(
    r"ends at (?P<value>\S+), outside its (?P<side>min|max) of (?P<limit>[^\s;]+)"
)
"""The numbers in the engine's refusal of a fit that would have been a success."""

_TIED: Final = re.compile(r"the fit ended with (\S+) .*\. \1 is tied to ")
"""How the sentence of `tied_limit_error` starts."""

_FEWEST_DIGITS: Final = 6
_MOST_DIGITS: Final = 17


def _apart(value: float, limit: float) -> tuple[str, str]:
    """Write a value and the limit it breaks with enough digits to tell them apart.

    Args:
        value (float): The value.
        limit (float): The limit, another number.

    Returns:
        tuple[str, str]: Both numbers, with 6 to 17 digits.
    """
    texts = (f"{value:.{_FEWEST_DIGITS}g}", f"{limit:.{_FEWEST_DIGITS}g}")
    for digits in range(_FEWEST_DIGITS, _MOST_DIGITS + 1):
        texts = (f"{value:.{digits}g}", f"{limit:.{digits}g}")
        if texts[0] != texts[1]:
            break
    return texts


def _beyond(found: re.Match[str]) -> str:
    """Say where a parameter ended and which limit it broke.

    Args:
        found (re.Match[str]): The value, the side and the limit in the engine's text.

    Returns:
        str: Such as ``at 0.78, above its max of 0.6``.
    """
    value, limit = _apart(float(found["value"]), float(found["limit"]))
    where = "below" if found["side"] == "min" else "above"
    return f"at {value}, {where} its {found['side']} of {limit}"


def _tie_reads(model: FitModel) -> dict[str, tuple[str, ...]]:
    """List what each tied parameter of a model reads.

    Args:
        model (FitModel): The model.

    Returns:
        dict[str, tuple[str, ...]]: The parameters each tie reads, by its target.
    """
    return {terms.target: tuple(terms.reads) for terms in (tie_terms(model, t) for t in model.ties)}


def _free_behind(model: FitModel, name: str, reads: Mapping[str, Sequence[str]]) -> tuple[str, ...]:
    """Follow a tie back to the parameters the fit varies, since only their limits hold it back.

    Args:
        model (FitModel): The model.
        name (str): A tied parameter.
        reads (Mapping[str, Sequence[str]]): What each tied parameter reads.

    Returns:
        tuple[str, ...]: The varied parameters in the order the ties read them, each once.
    """
    varied = {free for free, spec in parameter_specs(model) if spec.vary}
    found: dict[str, None] = {}
    pending = list(reads[name])
    while pending:
        source = pending.pop(0)
        pending += reads.get(source, ())
        if source in varied:
            found[source] = None
    return tuple(found)


def tied_limit_error(model: FitModel, name: str, message: str) -> FitError | None:
    """Refuse a fit that ended with a tied parameter outside its limits.

    Args:
        model (FitModel): The fitted model.
        name (str): The qualified name of the parameter the engine names.
        message (str): The engine's text, for the value and the limit.

    Returns:
        FitError | None: What happened and what to do. None where the model does not tie the
            parameter, so the refusal has another cause.
    """
    reads = _tie_reads(model)
    if name not in reads:
        return None
    found = _REFUSED.search(message)
    ended = "outside its limits" if found is None else _beyond(found)
    sources = ", ".join(reads[name])
    problem = (
        f"the fit ended with {name} {ended}. {name} is tied to {sources}, and a fit keeps only "
        "the parameters it varies inside their limits"
    )
    return FitError(problem, _tied_advice(model, name, reads))


def _tied_advice(model: FitModel, name: str, reads: Mapping[str, Sequence[str]]) -> str:
    """Say what to do about a tied parameter that ends outside its limits.

    Args:
        model (FitModel): The model.
        name (str): The tied parameter.
        reads (Mapping[str, Sequence[str]]): What each tied parameter reads.

    Returns:
        str: The next step.
    """
    free = ", ".join(_free_behind(model, name, reads))
    first = (
        f"limit {free} instead, so that {name} stays inside"
        if free
        else f"change the value of {', '.join(reads[name])}"
    )
    return f"{first}, change the limit of {name}, or remove the tie and let {name} vary"


def trial_limit_advice(model: FitModel, error: FitError) -> str | None:
    """Say what to do in a fit whose trial fit broke the limit of a tied parameter.

    A trial fit holds one parameter that the fit itself varies, so the advice in its own refusal
    can miss that one.

    Args:
        model (FitModel): The model of the fit, not of the trial.
        error (FitError): Why the trial was refused.

    Returns:
        str | None: The next step; None for a refusal that `tied_limit_error` did not make.
    """
    found = _TIED.match(error.problem)
    return None if found is None else _tied_advice(model, found[1], _tie_reads(model))


def _lost_text(message: str, signals: Sequence[str], *, shared: bool) -> str | None:
    """Say which spectra a joint fit does not describe.

    Args:
        message (str): The engine's text.
        signals (Sequence[str]): The content ids of the spectra in the order of the fit.
        shared (bool): Whether the spectra have a parameter in common.

    Returns:
        str | None: The sentence; None for any other message.
    """
    found = _LOST.match(message)
    places = [] if found is None else [int(place) for place in _PLACE.findall(found[0])]
    if not places or max(places) >= len(signals):
        return None
    named = ", ".join(spectrum_text(place, signals[place]) for place in places)
    one = len(places) == 1
    text = (
        f"the joint fit does not describe {'spectrum' if one else 'the spectra'} {named}: the "
        f"curve there is no better than a constant, so the values that "
        f"belong only to {'this spectrum' if one else 'one of these spectra'} mean nothing"
    )
    every = len(places) == len(signals)
    if shared and every:
        text += ". The shared values mean nothing either, because no spectrum is described"
    elif shared:
        text += (
            f". Check the shared values too, because {'it' if one else 'they'} took part in the fit"
        )
    which = "it" if one else "them"
    advice = (
        f"{text}; fit {which} alone to see whether the model and the start values suit {which}, "
        "and look whether the curve follows the line. Then fit again with start values nearer to "
        "the lines"
    )
    return advice if every else f"{advice}, or leave {which} out"


def _verdict(message: str, lost: str | None, tied: Mapping[str, str]) -> str:
    """Put the sentences in the place of the engine's keys.

    Args:
        message (str): The engine's text.
        lost (str | None): The sentence on the lost spectra.
        tied (Mapping[str, str]): What each tied parameter follows, by its name.

    Returns:
        str: The text for a reader; any other message as it is.
    """

    def note(found: re.Match[str]) -> str:
        name = found["name"]
        follows = f", tied to {tied[name]}," if name in tied else ""
        return f"; {name}{follows} ended {_beyond(found)}"

    whole = message if lost is None else _LOST.sub(lambda _: lost, message)
    return _NOTE.sub(note, whole)


def engine_text(fit: FitResult | JointFitResult) -> str:
    """Give the engine's message about a fit as a reader sees it.

    Args:
        fit (FitResult | JointFitResult): The fit.

    Returns:
        str: The engine's text without its keys for a lost spectrum and a tied parameter.
    """
    return _verdict(fit.outcome.message, _lost(fit), tied_parameters(fit))


def reworded(fit: FitResult | JointFitResult) -> str | None:
    """Give the sentences made here, which no door cuts short.

    Args:
        fit (FitResult | JointFitResult): The fit.

    Returns:
        str | None: `engine_text` where it differs from the engine's own message, else None.
    """
    text = engine_text(fit)
    return None if text == fit.outcome.message else text


def failure_text(fit: FitResult | JointFitResult) -> str:
    """Say why a fit is no success.

    Args:
        fit (FitResult | JointFitResult): A fit whose engine reports no success.

    Returns:
        str: The sentence on lost spectra, or that the engine reports no convergence and why.
    """
    text = engine_text(fit)
    return text if _lost(fit) is not None else f"the engine reports no convergence: {text}"


def _lost(fit: FitResult | JointFitResult) -> str | None:
    """Say which spectra a fit does not describe.

    Args:
        fit (FitResult | JointFitResult): The fit.

    Returns:
        str | None: The sentence; None for a fit that lost none.
    """
    if isinstance(fit, FitResult):
        return None
    request = fit.request
    signals = [spectrum.signal for spectrum in request.spectra]
    shared = bool(request.shared or request.condition_ties)
    return _lost_text(fit.outcome.message, signals, shared=shared)
