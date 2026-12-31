"""Positive twin of `seed_only_to_fit.py`: a fit-input signal passes `sf.fit`."""

import spectrafit as sf
from spectrafit.fitting.types import FitResult
from spectrafit.model.components import FitModel
from spectrafit.project.hashing import ContentHash


def fit_a_fit_input_signal(fit_input: ContentHash, model: FitModel) -> FitResult:
    """Pass a fit-input content id as the fit's source; the type checker accepts it.

    Args:
        fit_input (ContentHash): The id of a signal prepared by `fit_input` steps.
        model (FitModel): The model.

    Returns:
        FitResult: The fit.
    """
    return sf.fit(source=fit_input, model=model)
