"""Static types of the public signal helpers: ty and pyright check them."""

from typing import assert_type

import numpy as np
import numpy.typing as npt

from spectrafit.project import Metadata, MetaItem, Note, NullableArray, RawSignal, SourceFile
from spectrafit.project.sameness import SamenessCheck, Tolerance, compare_signals
from spectrafit.signal import (
    bracket,
    identical_axes,
    mask_array,
    true_runs,
    union_grid,
    window_bounds,
)


def test_the_helpers_have_the_documented_types() -> None:
    axis = np.array([0.0, 1.0, 2.0])
    lo, hi = window_bounds(axis, 1.0)
    assert_type(lo, npt.NDArray[np.intp])
    assert_type(hi, npt.NDArray[np.intp])
    lower, weight = bracket(axis, np.array([0.5]))
    assert_type(lower, npt.NDArray[np.intp])
    assert_type(weight, npt.NDArray[np.float64])
    assert_type(identical_axes(axis, axis), bool)
    assert_type(union_grid((axis,)), npt.NDArray[np.float64])
    assert_type(mask_array(3, (1,)), npt.NDArray[np.bool_])
    assert_type(true_runs(mask_array(3, (1,))), tuple[tuple[int, int], ...])


def test_the_metadata_and_sameness_types() -> None:
    meta = Metadata.of(items=(MetaItem(key="a", value=1, source="user"),))
    assert_type(meta, Metadata)
    assert_type(meta.get("a"), MetaItem | None)
    assert_type(Note(text="x", source="user").origin, str | None)
    signal = RawSignal(
        axis=np.array([0.0, 1.0]),
        values=np.array([1.0, 2.0]),
        axis_unit="eV",
        value_unit="a.u.",
        source=SourceFile(path="a", sha256="sha256:" + "00" * 32),
    )
    check = compare_signals(signal, signal, tolerance=Tolerance())
    assert_type(check, SamenessCheck)
    assert_type(check.same, bool)
    assert_type(signal.values, npt.NDArray[np.float64])
    assert NullableArray is not None
