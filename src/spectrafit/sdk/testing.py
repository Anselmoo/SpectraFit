"""Test helpers for plugin authors: the sameness check of two signals.

This module is public API. It re-exports, unchanged, the names that live in
`spectrafit.project.sameness`; they are the same objects, so a plugin test and the replay gate
judge sameness with one function.

Two results of different numerics epochs are not compared. A signal does not tell its
epoch, so compare two results of a project by id with `compare_stored`, or give ``epochs``.

Attributes:
    compare_signals: Compare two signals aspect by aspect and return a `SamenessCheck`; its
        ``epoch_check`` is ``unknown`` for two results whose epochs nobody told.
    compare_stored: The same for two signals of a project by id, with the epochs of their steps.
    assert_signal_equal: Raise an `AssertionError` that lists every failing aspect.
    SamenessCheck: The typed result of a comparison, with every difference named.
    MixedEpochsError: The refusal to compare two results of different numerics epochs.
"""

from spectrafit.project.sameness import (
    MixedEpochsError,
    SamenessCheck,
    assert_signal_equal,
    compare_signals,
    compare_stored,
)

__all__ = [
    "MixedEpochsError",
    "SamenessCheck",
    "assert_signal_equal",
    "compare_signals",
    "compare_stored",
]
