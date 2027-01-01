"""Static types of the public sdk API: ty and pyright check them."""

from typing import assert_type

import numpy as np

from spectrafit.project import RawSignal, SourceFile
from spectrafit.project.sameness import EpochCheck
from spectrafit.sdk.testing import SamenessCheck, assert_signal_equal, compare_signals

pytestmark = []


def test_the_public_sdk_names_have_their_documented_types() -> None:
    signal = RawSignal(
        axis=np.array([0.0, 1.0]),
        values=np.array([1.0, 2.0]),
        axis_unit="eV",
        value_unit="a.u.",
        source=SourceFile(path="a", sha256="sha256:" + "00" * 32),
    )
    check = compare_signals(signal, signal)
    assert_type(check, SamenessCheck)
    assert_type(check.same, bool)
    assert_type(check.epoch_check, EpochCheck)
    assert_type(assert_signal_equal(signal, signal), None)
