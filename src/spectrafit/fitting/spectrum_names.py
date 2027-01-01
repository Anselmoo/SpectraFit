r"""How a sentence about a joint fit names one of its spectra.

The spectra of a joint fit stand in the order of their content ids, not in the order they were
given, so a bare number leads a reader to the wrong file. `spectrum_text` gives the mark ``s2`` that
the parameters of the spectrum carry, and the first digits of the content id of its signal. A fit
knows no more than that. A door with a project puts the label and the file in the place of the id
(`with_labels`).
"""

import re
from collections.abc import Mapping, Sequence
from typing import Final

_DIGITS: Final = 12
"""Hex digits of a content id a sentence shows; two signals of one fit never share them."""

_COUNTED: Final = re.compile(r"\b([Ss]pectrum|dataset) (\d+)\b")
"""How the engine and the checks of one spectrum name a spectrum: by its place, from 0."""

_SHOWN: Final = re.compile(rf"content id ([0-9a-f]{{{_DIGITS}}})\b")


def short_id(signal: str) -> str:
    """Return the digits of a content id that a sentence shows.

    Args:
        signal (str): The content id, ``sha256:`` and 64 hex digits.

    Returns:
        str: The first 12 digits.
    """
    return signal.removeprefix("sha256:")[:_DIGITS]


def spectrum_text(place: int, signal: str) -> str:
    """Name one spectrum of a joint fit.

    Args:
        place (int): Its place in the fit, from 0.
        signal (str): The content id of its signal.

    Returns:
        str: The mark of its parameters and the start of its content id.

    Examples:
        >>> spectrum_text(2, "sha256:" + "0123456789abcdef" * 4)
        's2 (content id 0123456789ab)'
    """
    return f"s{place} (content id {short_id(signal)})"


def with_signals(message: str, signals: Sequence[str]) -> str:
    """Replace every spectrum a sentence counts by its name.

    Args:
        message (str): A sentence of the engine or of a check, which counts from 0.
        signals (Sequence[str]): The content ids of the spectra in the order of the fit.

    Returns:
        str: The sentence; a number that is no place of the fit stays.

    Examples:
        >>> with_signals("dataset 0 (9.3)", ["sha256:" + "0123456789abcdef" * 4])
        'spectrum s0 (content id 0123456789ab) (9.3)'
    """

    def named(found: re.Match[str]) -> str:
        place = int(found[2])
        if place >= len(signals):
            return found[0]
        word = "Spectrum" if found[1] == "Spectrum" else "spectrum"
        return f"{word} {spectrum_text(place, signals[place])}"

    return _COUNTED.sub(named, message)


def names_a_signal(text: str) -> bool:
    """Tell whether a sentence shows the start of a content id.

    Args:
        text (str): The sentence.

    Returns:
        bool: True where `with_labels` could name a signal better.
    """
    return _SHOWN.search(text) is not None


def with_labels(text: str, labels: Mapping[str, str]) -> str:
    """Put the name a user knows in the place of each shown content id.

    Args:
        text (str): The sentence.
        labels (Mapping[str, str]): The names by `short_id`.

    Returns:
        str: The sentence; an id without a name stays.

    Examples:
        >>> with_labels("s0 (content id 0123456789ab)", {"0123456789ab": "'Fe' from a.csv"})
        "s0 ('Fe' from a.csv)"
    """
    return _SHOWN.sub(lambda found: labels.get(found[1], found[0]), text)
