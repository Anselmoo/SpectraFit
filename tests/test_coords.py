"""Axis uniformity and the one index rule live in `spectrafit.signal._coords`."""

import ast
import inspect
import itertools
import math
import types
from collections.abc import Callable
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given
from hypothesis import strategies as st

import spectrafit
from spectrafit import reading as read_package
from spectrafit import signal as signal_package
from spectrafit.signal import (
    MAX_GRID_POINTS,
    UNIFORM_RTOL,
    AxisError,
    CoordinateError,
    GridError,
    NonUniformAxisError,
    bracket,
    check_axis,
    check_uniform,
    identical_axes,
    mask_array,
    nearest_index,
    nearest_indices,
    require_uniform,
    true_runs,
    uniform_grid,
    union_grid,
    unmasked_runs,
    whole_distance,
    window_bounds,
    within,
)
from spectrafit.signal._coords import WINDOW_SLACK, WINDOW_ULPS

SRC = Path(spectrafit.__file__).parent
COORDS = SRC / "signal" / "_coords.py"
#: Calls that turn a coordinate into an index; only `_coords.py` may make them.
INDEX_CALLS = frozenset({"searchsorted", "round", "rint", "around", "digitize"})
#: The nearest-point idiom `argmin(abs(axis - value))`, spelled as a function or a method.
ARGMIN_CALLS = frozenset({"argmin", "nanargmin"})
ABS_CALLS = frozenset({"abs", "absolute", "fabs"})


def _jittered(jitter: float, n: int = 5000, seed: int = 0) -> npt.NDArray[np.float64]:
    rng = np.random.default_rng(seed)
    return np.sort(np.arange(n) * 0.1 + 0.1 * jitter * rng.uniform(-1.0, 1.0, n))


# --- uniformity --------------------------------------------------------------------------


@pytest.mark.parametrize(("jitter", "uniform"), [(1e-5, True), (1e-3, False)])
def test_relative_jitter_decides_uniformity(jitter: float, *, uniform: bool) -> None:
    assert check_uniform(_jittered(jitter)).uniform is uniform


def test_a_step_change_is_not_uniform() -> None:
    x = np.cumsum(np.r_[0.0, np.full(99, 0.1), np.full(100, 0.2)])
    test = check_uniform(x)
    assert not test.uniform
    assert test.rel_dev > 100 * UNIFORM_RTOL


def test_a_local_jump_in_a_long_axis_is_found() -> None:
    # Block sampling (start, middle, end) would miss this jump at 30 %; the full scan does not.
    steps = np.full(99_999, 0.01)
    steps[30_000:30_050] = 0.05
    assert not check_uniform(np.cumsum(np.r_[0.0, steps])).uniform


def test_a_large_uniform_axis_is_uniform() -> None:
    test = check_uniform(np.linspace(0.0, 1.0, 100_000))
    assert test.uniform
    assert test.n_points == 100_000


def test_a_descending_axis_is_uniform_and_flagged() -> None:
    test = check_uniform(np.linspace(10.0, 0.0, 101))
    assert test.uniform
    assert test.descending
    assert test.mean_step == pytest.approx(-0.1)


def test_two_points_are_trivially_uniform() -> None:
    test = check_uniform(np.array([1.0, 3.0]))
    assert test.uniform
    assert test.rel_dev == 0.0


def test_require_uniform_refuses_a_non_uniform_axis_with_the_deviation() -> None:
    x = np.array([0.0, 0.1, 0.3, 0.4])
    with pytest.raises(NonUniformAxisError, match=r"energy is not uniform.*Next step: regrid"):
        require_uniform(x, "energy")


def test_require_uniform_returns_the_step() -> None:
    assert require_uniform(np.linspace(0.0, 2.0, 21)).mean_step == pytest.approx(0.1)


@pytest.mark.parametrize(
    ("x", "match"),
    [
        (np.array([0.0, 2.0, 1.0]), "not strictly monotonic: it turns or repeats at index 2"),
        (np.array([0.0, 1.0, 1.0, 2.0]), "repeats at index 2"),
        (np.array([0.0, 0.0]), "repeats at index 1"),
        (np.array([0.0, np.nan, 2.0]), "not finite at index 1"),
        (np.array([0.0, np.inf]), "not finite at index 1"),
        (np.array([1.0]), "at least 2 points"),
        (np.zeros((2, 2)), "in one dimension"),
    ],
    ids=["unsorted", "repeated", "flat", "nan", "inf", "short", "2-d"],
)
def test_unusable_axes_are_refused(x: npt.NDArray[np.float64], match: str) -> None:
    with pytest.raises(AxisError, match=match):
        check_uniform(x)


# --- the index rule ----------------------------------------------------------------------


@pytest.mark.parametrize("dims", [1, 2])
def test_halfway_tie_rule_is_the_same_in_1d_and_2d(dims: int) -> None:
    axis = np.array([0.0, 1.0, 2.0])
    assert nearest_index(axis, 0.5) == 0
    assert nearest_index(axis, 1.5) == 1
    if dims == 2:
        assert nearest_indices((axis, axis), (0.5, 1.5)) == (0, 1)
        assert nearest_indices((axis, axis), (1.5, 0.5)) == (1, 0)


def test_ties_go_to_the_lower_index_for_negative_coordinates() -> None:
    # Rounding ties away from zero would give index 0 here; the rule is sign-free.
    axis = np.array([-2.0, -1.0, 0.0])
    assert nearest_index(axis, -1.5) == 0
    assert nearest_index(axis, -0.5) == 1


def test_ties_go_to_the_lower_index_on_a_descending_axis() -> None:
    axis = np.array([2.0, 1.0, 0.0])
    assert nearest_index(axis, 1.5) == 0
    assert nearest_index(axis, 0.5) == 1
    assert nearest_index(axis, 0.4) == 2


def test_exact_points_and_ends_map_to_themselves() -> None:
    axis = np.array([0.0, 0.5, 2.0, 7.0])
    assert [nearest_index(axis, float(v)) for v in axis] == [0, 1, 2, 3]


@given(
    steps=st.lists(st.floats(1e-3, 10.0), min_size=1, max_size=40),
    fraction=st.floats(0.0, 1.0),
    descending=st.booleans(),
)
def test_nearest_index_is_nearest_with_ties_lower(
    steps: list[float], fraction: float, *, descending: bool
) -> None:
    axis = np.cumsum(np.r_[0.0, steps])
    if descending:
        axis = axis[::-1].copy()
    lo, hi = float(axis.min()), float(axis.max())
    value = lo + fraction * (hi - lo)
    index = nearest_index(axis, value)
    distances = np.abs(axis - value)
    assert distances[index] == distances.min()
    assert index == int(np.flatnonzero(distances == distances.min())[0])


@pytest.mark.parametrize("value", [-0.1, 2.1, np.nan, np.inf])
def test_coordinates_outside_the_axis_are_refused_not_clamped(value: float) -> None:
    with pytest.raises(CoordinateError):
        nearest_index(np.array([0.0, 1.0, 2.0]), value)


def test_mismatched_grid_arguments_are_refused() -> None:
    axis = np.array([0.0, 1.0])
    with pytest.raises(CoordinateError, match="2 axes, 1 coordinates"):
        nearest_indices((axis, axis), (0.5,))


def test_within_includes_both_ends() -> None:
    axis = np.array([0.0, 1.0, 2.0, 3.0])
    assert within(axis, 1.0, 2.0).tolist() == [False, True, True, False]
    assert within(axis[::-1].copy(), 1.0, 2.0).tolist() == [False, True, True, False]


@pytest.mark.parametrize(("lo", "hi"), [(2.0, 1.0), (np.nan, 1.0), (0.0, np.inf)])
def test_within_refuses_a_bad_range(lo: float, hi: float) -> None:
    with pytest.raises(CoordinateError, match="not a finite range"):
        within(np.array([0.0, 1.0]), lo, hi)


# --- whole messages, names and boundaries -------------------------------------------------

SHORT = np.array([1.0])
UNIT = np.array([0.0, 1.0])
GRID = (UNIT, UNIT)


@pytest.mark.parametrize(
    ("call", "text"),
    [
        (
            lambda: check_uniform(SHORT),
            (
                "axis needs at least 2 points in one dimension, got shape (1,). "
                "Next step: pass a 1-D axis with two or more points."
            ),
        ),
        (
            lambda: check_uniform(np.array([0.0, np.nan])),
            (
                "axis is not finite at index 1. "
                "Next step: mask or drop non-finite axis points before using the axis."
            ),
        ),
        (
            lambda: check_uniform(np.array([0.0, 2.0, 1.0])),
            (
                "axis is not strictly monotonic: it turns or repeats at index 2. "
                "Next step: sort the axis (and its values) or remove repeated points."
            ),
        ),
        (
            lambda: require_uniform(SHORT),
            (
                "axis needs at least 2 points in one dimension, got shape (1,). "
                "Next step: pass a 1-D axis with two or more points."
            ),
        ),
        (
            lambda: require_uniform(np.array([0.0, 0.1, 0.3, 0.4])),
            (
                "axis is not uniform: its steps deviate by 0.333 of the mean step "
                "(tolerance 0.0001). Next step: regrid onto a uniform axis first (prep regrid)."
            ),
        ),
        (
            lambda: nearest_index(SHORT, 1.0),
            (
                "axis needs at least 2 points in one dimension, got shape (1,). "
                "Next step: pass a 1-D axis with two or more points."
            ),
        ),
        (
            lambda: nearest_index(UNIT, float("nan")),
            "the coordinate on axis is not finite. Next step: pass a finite coordinate.",
        ),
        (
            lambda: nearest_index(UNIT, 2.0),
            "2 lies outside axis [0, 1]. Next step: pass a coordinate within [0, 1].",
        ),
        (
            lambda: nearest_indices((UNIT,), (0.5, 0.2)),
            (
                "1 axes, 2 coordinates and 1 names differ. "
                "Next step: pass one coordinate and one name per axis."
            ),
        ),
        (
            lambda: nearest_indices(GRID, (0.5, 3.0)),
            "3 lies outside axis 1 [0, 1]. Next step: pass a coordinate within [0, 1].",
        ),
        (
            lambda: within(SHORT, 0.0, 1.0),
            (
                "axis needs at least 2 points in one dimension, got shape (1,). "
                "Next step: pass a 1-D axis with two or more points."
            ),
        ),
        (
            lambda: within(UNIT, 2.0, 1.0),
            "[2, 1] is not a finite range on axis. Next step: pass finite ends with lo <= hi.",
        ),
    ],
    ids=[
        "short",
        "nan",
        "unsorted",
        "require-short",
        "non-uniform",
        "index-short",
        "index-nan",
        "outside",
        "grid-mismatch",
        "grid-outside",
        "within-short",
        "within-range",
    ],
)
def test_messages_are_whole_with_the_default_axis_name(
    call: Callable[[], object], text: str
) -> None:
    with pytest.raises((AxisError, NonUniformAxisError, CoordinateError)) as error:
        call()
    assert str(error.value) == text


@pytest.mark.parametrize(
    "call",
    [
        lambda: check_uniform(SHORT, "energy"),
        lambda: require_uniform(SHORT, "energy"),
        lambda: nearest_index(SHORT, 1.0, "energy"),
        lambda: within(SHORT, 0.0, 1.0, "energy"),
        lambda: nearest_indices((SHORT, UNIT), (1.0, 0.5), ("energy", "time")),
    ],
    ids=["check_uniform", "require_uniform", "nearest_index", "within", "nearest_indices"],
)
def test_the_given_axis_name_reaches_the_message(call: Callable[[], object]) -> None:
    with pytest.raises(AxisError) as error:
        call()
    assert str(error.value).startswith("energy needs at least 2 points")


def test_check_axis_names_the_axis_axis_by_default() -> None:
    with pytest.raises(AxisError) as error:
        check_axis(SHORT)
    assert str(error.value).startswith("axis needs at least 2 points")


def test_given_grid_names_reach_the_message() -> None:
    with pytest.raises(CoordinateError) as error:
        nearest_indices(GRID, (0.5, 3.0), ("energy", "time"))
    assert str(error.value).startswith("3 lies outside time [0, 1].")


def test_require_uniform_uses_the_given_tolerance() -> None:
    x = np.array([0.0, 0.1, 0.3, 0.4])
    assert require_uniform(x, rtol=0.5).rel_dev == pytest.approx(1 / 3)


def test_an_ascending_axis_is_not_descending() -> None:
    assert check_uniform(np.linspace(0.0, 1.0, 11)).descending is False


def test_a_deviation_equal_to_the_tolerance_is_not_uniform() -> None:
    x = np.array([0.0, 0.1, 0.3, 0.4])
    rel_dev = check_uniform(x).rel_dev
    assert check_uniform(x, rtol=rel_dev).uniform is False


def test_within_accepts_a_single_point_range() -> None:
    assert within(np.array([0.0, 1.0, 2.0]), 1.0, 1.0).tolist() == [False, True, False]


@pytest.mark.parametrize(
    ("points", "whole"),
    [(0.0, 1), (0.5, 1), (1.0, 1), (1.5, 2), (2.49, 2), (2.5, 2), (2.51, 3), (3.5, 4)],
)
def test_a_distance_in_points_is_a_whole_number_of_at_least_one(points: float, whole: int) -> None:
    assert whole_distance(points) == whole


def test_a_whole_distance_of_no_finite_number_is_refused() -> None:
    with pytest.raises(ValueError, match="NaN"):
        whole_distance(math.nan)
    with pytest.raises(OverflowError):
        whole_distance(math.inf)


# --- one module only --------------------------------------------------------------------


@pytest.mark.structural
def test_no_coordinate_to_index_conversion_outside_coords() -> None:
    """Inside `mutants/` mutmut turns an `argmax` into an `argmin`, which the scan would report."""
    offenders = [
        hit
        for path in sorted(SRC.rglob("*.py"))
        if path != COORDS
        for hit in _index_calls_at(path, SRC)
    ]
    assert offenders == []


def test_the_scan_sees_a_planted_conversion(tmp_path: Path) -> None:
    planted = tmp_path / "planted.py"
    planted.write_text("import numpy as np\ni = np.searchsorted(x, 1.0)\nj = round(2.5)\n")
    hits = [hit.rsplit(": ", 1)[1] for hit in _index_calls_at(planted, tmp_path)]
    assert hits == ["searchsorted", "round"]


@pytest.mark.parametrize(
    "line",
    [
        "i = int(np.argmin(np.abs(axis - c)))",
        "i = np.argmin(abs(axis - c))",
        "i = np.abs(axis - c).argmin()",
        "i = np.nanargmin(np.absolute(c - axis))",
        "i = int(np.argmin(np.abs(axis - c) + 0.0))",
        "d = np.abs(axis - c); i = d.argmin()",
        "d = np.abs(axis - c)\ni = int(np.argmin(d))",
        "d = abs(c - axis)\ni = d.argmin()",
    ],
)
def test_the_scan_sees_the_argmin_of_an_absolute_difference(tmp_path: Path, line: str) -> None:
    planted = tmp_path / "planted.py"
    planted.write_text(f"import numpy as np\n{line}\n")
    hits = [hit.rsplit(": ", 1)[1] for hit in _index_calls_at(planted, tmp_path)]
    assert hits in (["argmin"], ["nanargmin"])


@pytest.mark.parametrize(
    "line",
    [
        "i = np.argmin(values)",
        "i = np.argmin(np.abs(values))",
        "i = np.abs(x - c).max()",
        "d = np.abs(values)\ni = d.argmin()",
    ],
)
def test_the_scan_leaves_an_argmin_that_is_no_coordinate_lookup(tmp_path: Path, line: str) -> None:
    planted = tmp_path / "planted.py"
    planted.write_text(f"import numpy as np\n{line}\n")
    assert _index_calls_at(planted, tmp_path) == []


MAX_SIGNAL_OPS = 10


def _signal_ops(package: types.ModuleType) -> list[str]:
    """Name the public functions of a package that are not defined in `_coords.py`.

    These are the `Signal.ops`: the structural functions that
    live beside the coordinate rules. A function defined in `_coords.py` is a rule, not an op.

    Args:
        package (types.ModuleType): The package whose namespace is read.

    Returns:
        list[str]: The sorted names.
    """
    return sorted(
        name
        for name, member in inspect.getmembers(package, inspect.isfunction)
        if not name.startswith("_") and member.__module__ != "spectrafit.signal._coords"
    )


def _the_ops_are_few_enough(package: types.ModuleType) -> None:
    """Fail when a package holds more than `MAX_SIGNAL_OPS` public non-coordinate functions."""
    ops = _signal_ops(package)
    assert len(ops) <= MAX_SIGNAL_OPS, f"{len(ops)} Signal.ops, at most {MAX_SIGNAL_OPS}: {ops}"


def _planted_ops(count: int, *, module: str = "spectrafit.signal.ops") -> types.ModuleType:
    """Build a module with `count` public functions that claim to be defined in `module`.

    Args:
        count (int): How many functions.
        module (str): The module the functions report as their own.

    Returns:
        types.ModuleType: The planted module.
    """
    planted = types.ModuleType("planted")
    for i in range(count):
        op = types.FunctionType(compile("None", "planted", "eval"), {}, f"op{i}")
        op.__module__ = module
        setattr(planted, op.__name__, op)
    return planted


def test_signal_ops_are_at_most_ten() -> None:
    _the_ops_are_few_enough(signal_package)


def test_the_signal_ops_gate_passes_at_ten_and_fails_above() -> None:
    _the_ops_are_few_enough(_planted_ops(MAX_SIGNAL_OPS))
    with pytest.raises(AssertionError, match=r"11 Signal\.ops, at most 10"):
        _the_ops_are_few_enough(_planted_ops(MAX_SIGNAL_OPS + 1))


def test_the_ops_count_leaves_coords_functions_and_private_ones_out() -> None:
    planted = _planted_ops(MAX_SIGNAL_OPS)
    rules = _planted_ops(2, module="spectrafit.signal._coords")
    hidden = _planted_ops(1)
    planted.__dict__.update({"rule_a": rules.op0, "rule_b": rules.op1, "_hidden": hidden.op0})
    assert len(_signal_ops(planted)) == MAX_SIGNAL_OPS
    _the_ops_are_few_enough(planted)


def test_the_readers_are_not_signal_ops() -> None:
    """`from_long` and `to_long` live in `spectrafit.reading`; moving one here fails this test."""
    assert "from_long" not in _signal_ops(signal_package)
    assert not hasattr(signal_package, "from_long")
    assert not hasattr(signal_package, "to_long")
    assert read_package.from_long.__module__.startswith("spectrafit.reading")
    assert read_package.to_long.__module__.startswith("spectrafit.reading")


def test_the_ops_count_sees_a_function_defined_outside_coords() -> None:
    assert len(_signal_ops(_planted_ops(MAX_SIGNAL_OPS + 1))) == MAX_SIGNAL_OPS + 1


def _is_abs_difference(node: ast.expr) -> bool:
    """Say whether an expression holds `abs(a - b)`: an abs call over a subtraction.

    Args:
        node (ast.expr): The expression.

    Returns:
        bool: True if some abs call in it has a subtraction in its arguments.
    """
    return any(
        isinstance(call, ast.Call)
        and _call_name(call.func) in ABS_CALLS
        and any(
            isinstance(inner, ast.BinOp) and isinstance(inner.op, ast.Sub)
            for argument in call.args
            for inner in ast.walk(argument)
        )
        for call in ast.walk(node)
    )


def _distance_names(tree: ast.AST) -> set[str]:
    """Name the variables assigned an absolute difference, `d = np.abs(axis - c)`.

    Args:
        tree (ast.AST): The module.

    Returns:
        set[str]: The names, over the whole module (a scope-free over-approximation).
    """
    return {
        target.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign) and _is_abs_difference(node.value)
        for target in node.targets
        if isinstance(target, ast.Name)
    }


def _is_nearest_lookup(node: ast.Call, distances: set[str]) -> bool:
    """Say whether a call is `argmin(abs(a - b))`, as a function or as a method.

    The two-statement spelling `d = np.abs(a - b); i = d.argmin()` counts too, when `d` is
    assigned the absolute difference in the same module. A distance built elsewhere and passed
    in, or one built by a helper function, is a known limit of this scan.

    Args:
        node (ast.Call): The call.
        distances (set[str]): The names `_distance_names` found.

    Returns:
        bool: True for the nearest-point idiom.
    """
    if _call_name(node.func) not in ARGMIN_CALLS:
        return False
    receiver = [node.func.value] if isinstance(node.func, ast.Attribute) else []
    parts = [*node.args, *receiver]
    return any(
        _is_abs_difference(part) or (isinstance(part, ast.Name) and part.id in distances)
        for part in parts
    )


def _index_calls_at(path: Path, root: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    distances = _distance_names(tree)
    return [
        f"{path.relative_to(root)}:{node.lineno}: {_call_name(node.func)}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and (_call_name(node.func) in INDEX_CALLS or _is_nearest_lookup(node, distances))
    ]


def _call_name(func: ast.expr) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


# --- window bounds, bracketing, grids and runs -------------------------------------------


def _brute_window(x: npt.NDArray[np.float64], width: float) -> tuple[list[int], list[int]]:
    half = width / 2.0
    lo = [int(np.flatnonzero(np.abs(x - xi) <= half)[0]) for xi in x]
    hi = [int(np.flatnonzero(np.abs(x - xi) <= half)[-1]) + 1 for xi in x]
    return lo, hi


@given(
    st.lists(st.integers(-1000, 1000), min_size=2, max_size=60, unique=True),
    st.integers(1, 400),
    st.booleans(),
)
def test_window_bounds_hold_exactly_the_points_within_half_the_width(
    values: list[int],
    width: int,
    descending: bool,  # noqa: FBT001
) -> None:
    x = np.array(sorted(values, reverse=descending), dtype=np.float64)
    lo, hi = window_bounds(x, float(width))
    assert (lo.tolist(), hi.tolist()) == _brute_window(x, float(width))


def test_a_window_of_ten_steps_holds_five_points_each_side_despite_rounding() -> None:
    x = np.arange(40, dtype=np.float64) * 0.1
    lo, hi = window_bounds(x, 10 * 0.1)
    assert lo[20:25].tolist() == [15, 16, 17, 18, 19]
    assert hi[20:25].tolist() == [26, 27, 28, 29, 30]
    assert (lo[0], hi[0], lo[-1], hi[-1]) == (0, 6, 34, 40)


def test_a_window_always_holds_its_own_point() -> None:
    x = np.array([0.0, 10.0, 20.0])
    lo, hi = window_bounds(x, 1.0)
    assert lo.tolist() == [0, 1, 2]
    assert hi.tolist() == [1, 2, 3]


@pytest.mark.parametrize("width", [0.0, -1.0, float("nan"), float("inf")])
def test_a_window_width_must_be_positive_and_finite(width: float) -> None:
    with pytest.raises(CoordinateError) as error:
        window_bounds(UNIT, width, "time")
    assert str(error.value) == (
        f"a window width of {width:g} on time is not finite and positive. "
        "Next step: pass a positive finite width in axis units."
    )


def test_window_bounds_refuse_a_bad_axis() -> None:
    with pytest.raises(AxisError, match="axis needs at least 2 points"):
        window_bounds(SHORT, 1.0)


def test_bracket_gives_the_lower_index_and_the_weight_of_the_upper_point() -> None:
    x = np.array([0.0, 1.0, 3.0, 4.0])
    j, w = bracket(x, np.array([0.0, 0.5, 1.0, 2.0, 3.5, 4.0]))
    assert j.tolist() == [0, 0, 1, 1, 2, 2]
    assert w.tolist() == [0.0, 0.5, 0.0, 0.5, 0.5, 1.0]


def test_bracket_on_a_descending_axis_uses_the_same_formula() -> None:
    x = np.array([4.0, 3.0, 1.0, 0.0])
    j, w = bracket(x, np.array([4.0, 3.5, 2.0, 0.0]))
    assert j.tolist() == [0, 0, 1, 2]
    assert w.tolist() == [0.0, 0.5, 0.5, 1.0]


@given(
    st.lists(st.floats(-100, 100), min_size=2, max_size=30, unique=True),
    st.floats(-5, 5),
    st.floats(-5, 5),
    st.lists(st.floats(0, 1), min_size=1, max_size=20),
)
def test_bracket_reproduces_a_straight_line(
    points: list[float], slope: float, offset: float, fractions: list[float]
) -> None:
    x = np.array(sorted(points))
    if np.diff(x).min() < 1e-6:
        return
    targets = np.clip(x[0] + np.array(fractions) * (x[-1] - x[0]), x[0], x[-1])
    j, w = bracket(x, targets)
    y = slope * x + offset
    interpolated = y[j] * (1.0 - w) + y[j + 1] * w
    assert np.allclose(interpolated, slope * targets + offset, rtol=1e-9, atol=1e-9)
    assert ((w >= 0.0) & (w <= 1.0)).all()
    assert (j >= 0).all()
    assert (j <= x.size - 2).all()


def test_bracket_refuses_a_target_outside_the_axis_and_names_the_first() -> None:
    with pytest.raises(CoordinateError) as error:
        bracket(UNIT, np.array([0.5, 1.5, -1.0]), "time")
    assert str(error.value) == (
        "2 targets lie outside time [0, 1], the first is 1.5 at index 1. "
        "Next step: ask for targets inside the axis; interpolation never extrapolates."
    )
    with pytest.raises(CoordinateError, match="1 target lies outside"):
        bracket(UNIT, np.array([0.5, 1.0000001]))


def test_bracket_refuses_non_finite_targets() -> None:
    with pytest.raises(CoordinateError) as error:
        bracket(UNIT, np.array([0.5, np.nan]), "time")
    assert str(error.value) == (
        "the target at index 1 on time is not finite. Next step: pass finite targets."
    )


def test_identical_axes_means_bit_for_bit() -> None:
    a = np.array([0.0, 0.1, 0.2])
    assert identical_axes(a, a.copy())
    assert not identical_axes(a, a + 1e-17 + np.array([0.0, 0.0, 1e-16]))
    assert not identical_axes(a, a[:2])
    assert not identical_axes(a, a[::-1].copy())


def test_the_union_grid_spans_all_axes_with_the_smallest_step() -> None:
    first = np.array([0.0, 1.0, 2.0, 3.0])
    second = np.array([2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
    grid = union_grid((first, second))
    assert grid.tolist() == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]


def test_the_union_grid_takes_a_given_step_and_never_passes_the_end() -> None:
    grid = union_grid((np.array([0.0, 1.0]), np.array([0.5, 2.1])), step=0.5)
    assert grid.tolist() == [0.0, 0.5, 1.0, 1.5, 2.0]
    assert grid[-1] <= 2.1


@given(
    st.lists(
        st.lists(st.integers(-50, 50), min_size=2, max_size=12, unique=True),
        min_size=1,
        max_size=4,
    ),
)
def test_the_union_grid_is_uniform_ascending_and_inside_the_union(
    groups: list[list[int]],
) -> None:
    axes = tuple(np.array(sorted(group), dtype=np.float64) for group in groups)
    grid = union_grid(axes)
    low = min(axis[0] for axis in axes)
    high = max(axis[-1] for axis in axes)
    assert grid[0] == low
    assert low <= grid.min()
    assert grid.max() <= high
    assert check_uniform(grid).uniform


def test_the_union_grid_refuses_a_descending_axis() -> None:
    with pytest.raises(AxisError) as error:
        union_grid((np.array([0.0, 1.0]), np.array([2.0, 1.0])), names=("a", "b"))
    assert str(error.value) == (
        "b is descending; the union grid needs ascending axes. "
        "Next step: reverse the scan before merging."
    )


def test_the_union_grid_refuses_to_pass_the_point_cap() -> None:
    axes = (np.array([0.0, 1.0]), np.array([0.0, 1.0e-3, 2.0]))
    with pytest.raises(GridError) as error:
        union_grid(axes, max_points=1000)
    assert str(error.value) == (
        "the union grid would have 2001 points, over the cap of 1000. "
        "Next step: give a coarser step or a target axis."
    )
    assert union_grid(axes, max_points=2001).size == 2001
    assert MAX_GRID_POINTS == 1_000_000


@pytest.mark.parametrize("step", [0.0, -1.0, float("nan"), float("inf")])
def test_the_union_grid_step_must_be_positive_and_finite(step: float) -> None:
    with pytest.raises(GridError) as error:
        union_grid((UNIT,), step=step)
    assert str(error.value) == (
        f"the grid step {step:g} is not finite and positive. "
        "Next step: give a positive finite step in axis units."
    )


def test_a_union_grid_of_fewer_than_two_points_is_refused() -> None:
    with pytest.raises(GridError) as error:
        union_grid((UNIT,), step=5.0)
    assert str(error.value) == (
        "the union grid of step 5 over [0, 1] has fewer than 2 points. "
        "Next step: give a step smaller than the range 1."
    )


def test_the_union_grid_needs_an_axis() -> None:
    with pytest.raises(GridError, match="needs at least one axis"):
        union_grid(())


def test_true_runs_are_the_maximal_half_open_runs() -> None:
    flags = np.array([True, True, False, True, False, False, True, True, True])
    assert true_runs(flags) == ((0, 2), (3, 4), (6, 9))
    assert true_runs(np.zeros(4, dtype=bool)) == ()
    assert true_runs(np.ones(4, dtype=bool)) == ((0, 4),)
    assert true_runs(np.array([], dtype=bool)) == ()


@given(st.lists(st.booleans(), max_size=60))
def test_true_runs_cover_exactly_the_true_points_and_are_separated(flags: list[bool]) -> None:
    array = np.array(flags, dtype=bool)
    runs = true_runs(array)
    covered = np.zeros(array.size, dtype=bool)
    for start, stop in runs:
        assert start < stop
        covered[start:stop] = True
    assert (covered == array).all()
    assert all(a[1] < b[0] for a, b in itertools.pairwise(runs))


def test_unmasked_runs_are_the_runs_between_masked_points() -> None:
    masked = mask_array(8, (2, 3, 7))
    assert masked.tolist() == [False, False, True, True, False, False, False, True]
    assert unmasked_runs(masked) == ((0, 2), (4, 7))


def test_a_mask_array_refuses_an_index_outside_the_signal() -> None:
    with pytest.raises(CoordinateError) as error:
        mask_array(3, (1, 3))
    assert str(error.value) == (
        "masked index 3 lies outside 3 points. Next step: mask indices from 0 to 2."
    )
    with pytest.raises(CoordinateError, match="masked index -1 lies outside"):
        mask_array(3, (-1,))
    assert mask_array(3, ()).tolist() == [False, False, False]


def test_window_bounds_are_index_arrays_of_the_platform_integer() -> None:
    lo, hi = window_bounds(np.array([0.0, 1.0, 2.0]), 1.0)
    assert lo.dtype == np.intp
    assert hi.dtype == np.intp


def test_window_bounds_name_the_axis_in_an_axis_error() -> None:
    with pytest.raises(AxisError) as error:
        window_bounds(SHORT, 1.0, "time")
    assert str(error.value).startswith("time needs at least 2 points")


def test_an_ascending_axis_with_fractional_steps_is_not_taken_for_descending() -> None:
    x = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    lo, hi = window_bounds(x, 0.5)
    assert lo.tolist() == [0, 0, 1, 2, 3]
    assert hi.tolist() == [2, 3, 4, 5, 5]
    j, w = bracket(x, np.array([0.1, 0.9]))
    assert j.tolist() == [0, 3]
    assert w == pytest.approx([0.4, 0.6])
    assert union_grid((x,)).tolist() == x.tolist()


def test_the_window_edge_is_kept_despite_the_rounding_of_a_large_axis() -> None:
    x = 1.0e8 + np.arange(200, dtype=np.float64) * 1.0e-3  # each point is off by up to 1e-8
    lo, hi = window_bounds(x, 1.0e-2)
    inner = np.arange(5, 195)
    assert (lo[inner] == inner - 5).all()
    assert (hi[inner] == inner + 6).all()


def test_the_window_edge_slack_is_a_billionth_of_the_width() -> None:
    x = np.array([0.0, 1.0 + 1.5e-9, 10.0, 11.0 + 3.0e-9])
    lo, hi = window_bounds(x, 2.0)
    assert (lo[0], hi[0]) == (0, 2)  # 1.5e-9 past the half width is inside 2e-9
    assert (lo[2], hi[2]) == (2, 3)  # 3e-9 past it is outside


def test_the_window_edge_is_closed_when_a_point_sits_exactly_on_it() -> None:
    x = np.array([0.0, 1.0, 2.0, 3.0])
    lo, hi = window_bounds(x, 2.0)
    assert (lo[1], hi[1]) == (0, 3)


def test_bracket_names_the_default_axis_and_a_given_one() -> None:
    with pytest.raises(AxisError) as default:
        bracket(SHORT, np.array([0.5]))
    assert str(default.value).startswith("axis needs at least 2 points")
    with pytest.raises(AxisError) as named:
        bracket(SHORT, np.array([0.5]), "energy")
    assert str(named.value).startswith("energy needs at least 2 points")
    with pytest.raises(CoordinateError) as outside:
        bracket(UNIT, np.array([2.0]))
    assert str(outside.value).startswith("1 target lies outside axis [0, 1]")
    with pytest.raises(CoordinateError, match=r"target at index 0 on axis is not finite"):
        bracket(UNIT, np.array([np.nan]))


def test_bracket_gives_indices_of_the_platform_integer() -> None:
    j, w = bracket(np.array([0.0, 1.0, 2.0]), np.array([0.5]))
    assert j.dtype == np.intp
    assert w.dtype == np.float64


def test_bracket_gives_the_last_point_weight_one_and_the_first_weight_zero_exactly() -> None:
    x = np.array([0.1, 0.2, 0.30000000000000004, 0.7])
    j, w = bracket(x, x)
    assert j.tolist() == [0, 1, 2, 2]
    assert w.tolist() == [0.0, 0.0, 0.0, 1.0]


def test_the_union_grid_refuses_no_axis_in_full() -> None:
    with pytest.raises(GridError) as error:
        union_grid(())
    assert str(error.value) == (
        "the union grid needs at least one axis. Next step: pass the axes of the scans to merge."
    )


def test_the_union_grid_needs_one_name_per_axis() -> None:
    with pytest.raises(GridError) as error:
        union_grid((UNIT, UNIT), names=("a",))
    assert str(error.value) == "1 names for 2 axes. Next step: pass one name per axis."


def test_the_union_grid_names_the_axis_that_fails() -> None:
    with pytest.raises(AxisError) as error:
        union_grid((UNIT, SHORT), names=("first", "second"))
    assert str(error.value).startswith("second needs at least 2 points")
    with pytest.raises(AxisError) as default:
        union_grid((UNIT, SHORT))
    assert str(default.value).startswith("axis 1 needs at least 2 points")


def test_a_too_coarse_grid_names_the_range_not_the_sum_of_its_ends() -> None:
    with pytest.raises(GridError) as error:
        union_grid((np.array([10.0, 11.0]),), step=5.0)
    assert str(error.value) == (
        "the union grid of step 5 over [10, 11] has fewer than 2 points. "
        "Next step: give a step smaller than the range 1."
    )


def test_a_runaway_step_count_hits_the_cap_not_an_overflow() -> None:
    with pytest.raises(GridError, match=r"would have 1000000000000000001 points"):
        union_grid((np.array([0.0, 1.0]),), step=1e-300)


def test_a_mask_array_accepts_the_first_and_refuses_beyond_the_ends() -> None:
    assert mask_array(3, (0, 2)).tolist() == [True, False, True]
    assert mask_array(3, (0,)).tolist() == [True, False, False]


def test_a_point_exactly_on_the_widened_edge_is_inside() -> None:
    reach = 1.0 + WINDOW_SLACK * 2.0 + WINDOW_ULPS * np.finfo(np.float64).eps * 1.000000002
    x = np.array([0.0, reach])
    assert x[0] + reach == x[1]  # the point sits on the edge to the last bit
    lo, hi = window_bounds(x, 2.0)
    assert (lo[0], hi[0]) == (0, 2)


def test_a_uniform_grid_steps_from_low_and_never_passes_high() -> None:
    assert uniform_grid(0.0, 1.0, 0.25).tolist() == [0.0, 0.25, 0.5, 0.75, 1.0]
    grid = uniform_grid(0.0, 1.0, 0.3)
    assert grid.tolist() == pytest.approx([0.0, 0.3, 0.6, 0.9])
    assert grid.max() <= 1.0


@given(st.integers(2, 400), st.sampled_from([0.1, 0.01, 0.05, 0.7]))
def test_a_uniform_grid_built_from_its_own_steps_keeps_its_last_point(
    count: int, step: float
) -> None:
    high = float(step * (count - 1))
    grid = uniform_grid(0.0, high, step)
    assert grid.size == count
    assert grid[-1] == high


@pytest.mark.parametrize("step", [0.0, -1.0, float("nan"), float("inf")])
def test_a_uniform_grid_step_must_be_positive_and_finite(step: float) -> None:
    with pytest.raises(GridError) as error:
        uniform_grid(0.0, 1.0, step)
    assert str(error.value) == (
        f"the grid step {step:g} is not finite and positive. "
        "Next step: give a positive finite step in axis units."
    )


@pytest.mark.parametrize(("low", "high"), [(float("nan"), 1.0), (0.0, float("inf"))])
def test_a_uniform_grid_needs_finite_ends(low: float, high: float) -> None:
    with pytest.raises(GridError) as error:
        uniform_grid(low, high, 0.1)
    assert str(error.value) == (
        f"the grid ends [{low:g}, {high:g}] are not finite. "
        "Next step: give finite ends in axis units."
    )


def test_a_uniform_grid_counts_from_its_own_low_end() -> None:
    assert uniform_grid(10.0, 11.0, 0.25).tolist() == [10.0, 10.25, 10.5, 10.75, 11.0]
    assert uniform_grid(-1.0, 1.0, 1.0).tolist() == [-1.0, 0.0, 1.0]
    with pytest.raises(GridError) as short:
        uniform_grid(10.0, 11.0, 5.0)
    assert str(short.value) == (
        "the grid of step 5 over [10, 11] has fewer than 2 points. "
        "Next step: give a step smaller than the range 1."
    )


def test_a_uniform_grid_refuses_the_cap_and_a_short_range() -> None:
    with pytest.raises(GridError) as capped:
        uniform_grid(0.0, 1.0, 1e-3, max_points=1000)
    assert str(capped.value) == (
        "the grid would have 1001 points, over the cap of 1000. "
        "Next step: give a coarser step or a smaller range."
    )
    assert uniform_grid(0.0, 1.0, 1e-3, max_points=1001).size == 1001
    with pytest.raises(GridError) as short:
        uniform_grid(0.0, 1.0, 5.0)
    assert str(short.value) == (
        "the grid of step 5 over [0, 1] has fewer than 2 points. "
        "Next step: give a step smaller than the range 1."
    )
    with pytest.raises(GridError, match="would have 1000000000000000001 points"):
        uniform_grid(0.0, 1.0, 1e-300)
