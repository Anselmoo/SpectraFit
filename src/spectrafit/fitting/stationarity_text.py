"""The words of the stationarity check: is the fit at rest, and which shapes were not checked.

`at_rest_text` is the one label every door shows. It takes the numbers and names of a check that has
run, so a stored result gets the same text as a new one. `spectrafit.fitting.stationarity` makes the
label, the warning and the report lines of a check from these sentences.
"""

from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Final

from spectrafit.fitting.types import UnseenShape

_SHAPE_WORDS: Final[Mapping[str, str]] = MappingProxyType({"center": "position", "sigma": "width"})
"""The words of the label for the shape parameters every reader knows; others keep their name."""


def _component_of(name: str) -> str:
    """Return the component id of a qualified name.

    Args:
        name (str): ``<component id>.<parameter>``.

    Returns:
        str: The id.
    """
    return name.rpartition(".")[0]


def _unseen_sentence(shape: UnseenShape, *, alone: bool) -> str:
    """Say that shape parameters were not checked, and why.

    Args:
        shape (UnseenShape): The parameters.
        alone (bool): Whether the model has no other component, so that a parameter needs no id.

    Returns:
        str: Two sentences.
    """
    words = [_SHAPE_WORDS.get(n, n) for n in (name.rpartition(".")[2] for name in shape.names)]
    listed = " and ".join(filter(None, (", ".join(words[:-1]), words[-1])))
    owner = _component_of(shape.names[0])
    verb, them = ("was", "it") if len(words) == 1 else ("were", "them")
    if shape.why == "no_effect":
        whose = "" if alone else f" of {owner}"
        return (
            f"The {listed}{whose} {verb} not checked: the data do not see {them} at this value. "
            "Another start may fit better."
        )
    known = words[0] in _SHAPE_WORDS.values()
    subject = f"{listed[0].upper()}{listed[1:]}" if known else f"The {listed}"
    reason = (
        f"its height is zero, so the data do not see {them}"
        if shape.why == "height_zero"
        else (
            "the check leaves out the shape of a component that adds nothing noticeable while its "
            "height is at a bound"
        )
    )
    return (
        f"{subject} of {owner} {verb} not checked: {reason}. "
        "Another start may find a better place for it."
    )


def unseen_text(unseen: Iterable[UnseenShape], parameters: Iterable[str]) -> str:
    """Name the shape parameters that were not checked, for every door.

    Args:
        unseen (Iterable[UnseenShape]): What `unseen_shapes` gives.
        parameters (Iterable[str]): The qualified parameters of the fit. With a single
            component the text for a curve that is not zero leaves its id out.

    Returns:
        str: The sentences, empty where nothing is named.

    Examples:
        >>> from spectrafit.model.components import GaussianPeak, ParameterSpec, qualified
        >>> p = ParameterSpec(value=1.0)
        >>> peak = GaussianPeak(id="p2", amplitude=p, center=p, sigma=p)
        >>> names = (qualified(peak, "center"), qualified(peak, "sigma"))
        >>> unseen_text((UnseenShape(names=names, why="height_zero"),), names).split(":")[0]
        'Position and width of p2 were not checked'
    """
    alone = len({_component_of(name) for name in parameters}) <= 1
    return " ".join(_unseen_sentence(shape, alone=alone) for shape in unseen)


def still_falls(decrease: float) -> str:
    """Say how far chi-squared can still fall, for every text of a failed check.

    The number is what the check predicts for one further Gauss-Newton step, not a promise: the
    step as a whole can raise chi-squared where the model is far from linear. Its unit is the
    variance of the noise, which is the given sigma squared, or without sigma ``RSS / dof``.

    Args:
        decrease (float): The predicted decrease.

    Returns:
        str: A clause without a full stop.

    Examples:
        >>> still_falls(3.21).split("; ")[1]
        'one further step predicts about 3.2, in units of the noise variance'
    """
    return (
        "chi-squared can still fall; one further step predicts about "
        f"{decrease:.2g}, in units of the noise variance"
    )


def at_rest_text(
    decrease: float, unseen: Iterable[UnseenShape], parameters: Iterable[str], *, passed: bool
) -> str:
    """Return the label of the check, the one text of every door.

    Args:
        decrease (float): The predicted decrease.
        unseen (Iterable[UnseenShape]): What `unseen_shapes` gives.
        parameters (Iterable[str]): The qualified parameters of the fit.
        passed (bool): Whether the check passed.

    Returns:
        str: What the verdict says, then the names of the parameters that were not checked.
    """
    verdict = (
        "At rest here: no small change of the parameters lowers chi-squared noticeably. "
        "This does not say that it is the best minimum."
        if passed
        else f"Not at rest: {still_falls(decrease)}."
    )
    return " ".join(filter(None, (verdict, unseen_text(unseen, parameters))))


def _taken(realised: float) -> str:
    """Say what the predicted step does to chi-squared, taken as far as the bounds allow.

    Args:
        realised (float): The realised decrease, negative where chi-squared rises.

    Returns:
        str: One sentence.
    """
    way = "lowers" if realised >= 0.0 else "raises"
    return (
        f"Taken as far as the bounds allow, that step {way} it by {abs(realised):.2g} in that unit."
    )
