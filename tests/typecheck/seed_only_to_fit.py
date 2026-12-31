"""Negative type test: a seed-only signal passed to `sf.fit` must not type-check.

`ty check` on this file exits non-zero with the diagnostic on the ``sf.fit`` line;
`tests/test_seed_only_typing.py` runs it. The file is excluded from the whole-tree `ty check`
(`[tool.ty.src]` in pyproject.toml) because failing is its purpose.
"""

import spectrafit as sf
from spectrafit.model.components import FitModel
from spectrafit.project.seed_only import SeedOnlyId


def fit_a_seed_only_signal(seed_only: SeedOnlyId, model: FitModel) -> None:
    """Pass a seed-only id as the fit's source; the type checker refuses it.

    Args:
        seed_only (SeedOnlyId): The id of a signal a `seed_only` step prepared.
        model (FitModel): The model.
    """
    sf.fit(source=seed_only, model=model)
