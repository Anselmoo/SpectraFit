"""Combine: difference, sum and ratio on the overlap, with sigma propagated."""

from typing import get_args

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from scipy.interpolate import interp1d
from tests.prep_signals import fetcher, prepared, raw

from spectrafit.prep.base import PrepInputError, ReportedPreview
from spectrafit.prep.combine import Combine, combine_signals
from spectrafit.prep.union import PrepStepSpec, load_step_toml
from spectrafit.prep.units import DIMENSIONLESS, MIXED_UNIT, ratio_unit
from spectrafit.project import PreparedSignal, RawSignal, content_hash
from spectrafit.signal import AxisError
from spectrafit.steps import registered_steps

FLOOR = 1e-9


def _combine(
    a: RawSignal | PreparedSignal,
    b: RawSignal | PreparedSignal,
    operation: str = "difference",
    **options: object,
) -> Combine:
    return Combine.model_validate(
        {
            "source": content_hash(a),
            "other": content_hash(b),
            "operation": operation,
            "ratio_floor": FLOOR,
            **options,
        }
    )


def _run(
    a: RawSignal | PreparedSignal,
    b: RawSignal | PreparedSignal,
    operation: str = "difference",
    **options: object,
) -> PreparedSignal:
    return combine_signals(_combine(a, b, operation, **options), a, b)[0]


def test_a_difference_of_two_helicities_on_offset_grids_equals_manual_interpolation() -> None:
    rng = np.random.default_rng(11)
    x_plus = np.linspace(7100.0, 7120.0, 201)
    x_minus = np.linspace(7100.37, 7121.0, 187)
    plus = raw(x_plus, rng.normal(1.0, 0.2, x_plus.size))
    minus = raw(x_minus, rng.normal(0.5, 0.2, x_minus.size))
    out = _run(plus, minus)
    overlap = (x_plus >= x_minus[0]) & (x_plus <= x_minus[-1])
    manual = plus.values[overlap] - np.interp(x_plus[overlap], x_minus, minus.values)
    assert out.axis.tolist() == x_plus[overlap].tolist()
    assert np.max(np.abs(out.values - manual)) < 1e-12
    assert (out.axis[0], out.axis[-1]) == (x_plus[overlap][0], x_plus[overlap][-1])
    assert out.parents == (content_hash(plus), content_hash(minus))
    assert out.operation.name == "combine"


def test_combine_never_extrapolates_and_masks_a_ratio_below_the_floor() -> None:
    a = raw(np.linspace(0.0, 10.0, 21), np.ones(21))
    b = raw(np.linspace(5.0, 20.0, 16), np.ones(16))
    summed = _run(a, b, "sum")
    assert summed.axis[0] >= 5.0
    assert summed.axis[-1] <= 10.0
    assert summed.axis.tolist() == a.axis[10:].tolist()
    c = raw([0.0, 1.0, 2.0], [4.0, 5.0, 6.0])
    divisor = raw([0.0, 1.0, 2.0], [1.0, 0.0, 2.0])
    out, report = combine_signals(_combine(c, divisor, "ratio", ratio_floor=FLOOR), c, divisor)
    flags = np.zeros(3, dtype=bool)
    flags[list(out.masked)] = True
    assert flags.tolist() == [False, True, False]
    assert np.isfinite(out.values[~flags]).all()
    assert out.values[~flags].tolist() == [4.0, 3.0]
    assert report.n_below_floor == 1
    assert report.n_masked == 1


def test_sigma_adds_in_quadrature_and_the_report_states_independence() -> None:
    a = raw(np.linspace(0.0, 4.0, 9), np.full(9, 3.0), np.full(9, 0.3))
    b = raw(np.linspace(0.0, 4.0, 9), np.full(9, 1.0), np.full(9, 0.4))
    for operation in ("difference", "sum"):
        out, report = combine_signals(_combine(a, b, operation), a, b)
        assert out.sigma is not None
        assert np.max(np.abs(out.sigma - 0.5)) < 1e-12
        assert report.covariance_note == "independent_assumed"
    scaled = _run(a, b, "difference", scale=2.0)
    assert scaled.sigma is not None
    assert np.max(np.abs(scaled.sigma - np.hypot(0.3, 0.8))) < 1e-12
    assert np.max(np.abs(scaled.values - (3.0 - 2.0 * 1.0))) < 1e-12
    assert not scaled.sigma_correlated


def test_the_ratio_sigma_equals_the_relative_form_and_is_finite_at_zero() -> None:
    rng = np.random.default_rng(5)
    a = raw(np.arange(8.0), rng.uniform(1.0, 2.0, 8), rng.uniform(0.1, 0.2, 8))
    b = raw(np.arange(8.0), rng.uniform(2.0, 3.0, 8), rng.uniform(0.1, 0.3, 8))
    out = _run(a, b, "ratio")
    assert b.sigma is not None
    assert a.sigma is not None
    r = a.values / b.values
    relative = np.abs(r) * np.sqrt((a.sigma / a.values) ** 2 + (b.sigma / b.values) ** 2)
    assert out.sigma is not None
    assert np.max(np.abs(out.sigma - relative)) < 1e-12
    zero = raw([0.0, 1.0], [0.0, 1.0], [0.1, 0.1])
    unit = raw([0.0, 1.0], [2.0, 2.0], [0.2, 0.2])
    at_zero = _run(zero, unit, "ratio")
    assert at_zero.masked == ()
    assert at_zero.sigma is not None
    assert at_zero.sigma[0] == pytest.approx(0.1 / 2.0, rel=1e-12)


def test_the_sigma_of_b_goes_through_the_interpolation_weights() -> None:
    a = raw([0.0, 0.3, 0.9, 1.4, 2.0], np.zeros(5), np.full(5, 0.1))
    b_axis = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    b = raw(b_axis, np.arange(5.0), np.array([0.1, 0.2, 0.3, 0.4, 0.5]))
    out = _run(a, b, "sum")
    operator = interp1d(b_axis, np.eye(5), axis=0)(a.axis)
    assert b.sigma is not None
    expected = np.sqrt(0.1**2 + (operator**2) @ b.sigma**2)
    assert out.sigma is not None
    assert np.max(np.abs(out.sigma - expected)) < 1e-12
    assert out.sigma_correlated


def test_a_signal_with_sigma_on_one_side_only_is_refused_naming_it() -> None:
    with_sigma = raw([0.0, 1.0, 2.0], [1.0, 2.0, 3.0], [0.1, 0.1, 0.1])
    without = raw([0.0, 1.0, 2.0], [1.0, 2.0, 3.0])
    for first, second, named in ((without, with_sigma, "source"), (with_sigma, without, "other")):
        with pytest.raises(PrepInputError, match=f"{named} has no sigma"):
            combine_signals(_combine(first, second), first, second)
    assert _run(without, raw([0.0, 1.0, 2.0], [3.0, 2.0, 1.0])).sigma is None


def test_the_unit_of_a_ratio_is_one_for_equal_units_and_a_dash_otherwise() -> None:
    assert ratio_unit("a.u.", "a.u.") == DIMENSIONLESS == "1"
    assert ratio_unit("counts", "volts") == MIXED_UNIT == "—"
    a = raw([0.0, 1.0], [1.0, 2.0], value_unit="counts")
    same = raw([0.0, 1.0], [2.0, 4.0], value_unit="counts")
    other = raw([0.0, 1.0], [2.0, 4.0], value_unit="volts")
    assert _run(a, same, "ratio").value_unit == "1"
    assert _run(a, other, "ratio").value_unit == "—"
    assert _run(a, same, "difference").value_unit == "counts"
    with pytest.raises(PrepInputError, match="disagree on the value unit"):
        _run(a, other, "difference")
    with pytest.raises(PrepInputError, match="disagree on the axis unit"):
        _run(a, raw([0.0, 1.0], [2.0, 4.0], axis_unit="keV"), "ratio")


def test_the_ratio_floor_is_required_positive_and_finite_and_a_ratio_has_no_scale() -> None:
    head = {"source": "sha256:" + "ab" * 32, "other": "sha256:" + "cd" * 32}
    with pytest.raises(ValidationError, match="ratio_floor"):
        Combine.model_validate({**head, "operation": "ratio"})
    for bad in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValidationError, match="ratio_floor"):
            Combine.model_validate({**head, "operation": "ratio", "ratio_floor": bad})
    with pytest.raises(ValidationError, match="scale"):
        Combine.model_validate({**head, "operation": "sum", "ratio_floor": 1.0, "scale": np.inf})
    with pytest.raises(ValidationError, match="a ratio has no scale"):
        Combine.model_validate({**head, "operation": "ratio", "ratio_floor": 1.0, "scale": 2.0})
    assert Combine.model_validate({**head, "operation": "sum", "ratio_floor": 1.0}).scale == 1.0
    with pytest.raises(ValidationError):
        Combine.model_validate({**head, "operation": "product", "ratio_floor": 1.0})


def test_masked_inputs_and_a_masked_neighbour_of_b_mask_the_output() -> None:
    a = prepared([0.0, 1.0, 2.0, 3.0, 4.0], [1.0, np.nan, 3.0, 4.0, 5.0], masked=(1,))
    b = prepared([0.0, 1.0, 2.0, 3.0, 4.0], [1.0, 1.0, np.nan, 1.0, 1.0], masked=(2,))
    out = _run(a, b)
    assert out.masked == (1, 2)
    assert np.isnan(out.values[[1, 2]]).all()
    assert np.isfinite(out.values[[0, 3, 4]]).all()
    inside = prepared([0.0, 1.0, 2.0, 3.0, 4.0], [1.0, 1.0, np.nan, 1.0, 1.0], masked=(2,))
    shifted = raw([0.5, 1.5, 2.5, 3.5], np.ones(4))
    leaning = _run(shifted, inside)
    assert leaning.masked == (1, 2)


def test_a_ratio_that_overflows_is_masked_not_infinite() -> None:
    a = raw([0.0, 1.0, 2.0], [1e308, 1.0, 1e308])
    b = raw([0.0, 1.0, 2.0], [1e-300, 1.0, 1.0])
    out = _run(a, b, "ratio", ratio_floor=1e-305)
    assert out.masked == (0,)
    assert np.isfinite(out.values[1:]).all()


def test_the_lineage_is_two_parents_in_field_order_and_the_preview_agrees() -> None:
    a = raw(np.arange(6.0), np.arange(6.0), np.full(6, 0.1))
    b = raw(np.arange(6.0) + 0.5, np.arange(6.0), np.full(6, 0.1))
    step = _combine(a, b, "sum")
    preview = step.run(fetcher(a, b))
    assert isinstance(preview, ReportedPreview)
    assert preview.signal.parents == (content_hash(a), content_hash(b))
    assert preview.content_id == content_hash(preview.signal)
    assert (preview.report.overlap_lo, preview.report.overlap_hi) == (0.5, 5.0)
    swapped = _combine(b, a, "sum").run(fetcher(a, b))
    assert swapped.signal.parents == (content_hash(b), content_hash(a))
    assert swapped.content_id != preview.content_id


def test_wrong_inputs_are_refused() -> None:
    a = raw([0.0, 1.0, 2.0], [1.0, 2.0, 3.0])
    b = raw([0.0, 1.0, 2.0], [3.0, 2.0, 1.0])
    with pytest.raises(PrepInputError, match="but its source 0 is"):
        combine_signals(_combine(a, b), b, a)
    with pytest.raises(PrepInputError, match="more than once"):
        combine_signals(_combine(a, a), a, a)
    far = raw([10.0, 11.0], [1.0, 2.0])
    with pytest.raises(PrepInputError, match="share 0 points of source"):
        combine_signals(_combine(a, far), a, far)
    touching = raw([2.0, 3.0], [1.0, 2.0])
    with pytest.raises(PrepInputError, match="share 1 points of source"):
        combine_signals(_combine(a, touching), a, touching)
    descending = raw([2.0, 1.0, 0.0], [1.0, 2.0, 3.0])
    with pytest.raises(AxisError, match="source is descending"):
        combine_signals(_combine(descending, b), descending, b)
    with pytest.raises(AxisError, match="other is descending"):
        combine_signals(_combine(a, descending), a, descending)


def test_combine_is_in_the_union_of_at_most_sixteen_kinds_and_bin_is_not() -> None:
    kinds = {step.kind for step in registered_steps() if step.unit == "prepare"}
    members = get_args(get_args(PrepStepSpec.__value__)[0])
    names = {member.model_fields["step"].default for member in members}
    assert "combine" in kinds
    assert "combine" in names
    assert "bin" not in names
    assert len(names) <= 16


def test_combine_loads_from_toml_with_two_input_fields() -> None:
    head = "sha256:" + "ab" * 32, "sha256:" + "cd" * 32
    text = f'step = "combine"\nsource = "{head[0]}"\nother = "{head[1]}"\n'
    step = load_step_toml(text + 'operation = "ratio"\nratio_floor = 1e-9\n')
    assert isinstance(step, Combine)
    assert (step.source, step.other, step.operation, step.ratio_floor) == (
        *head,
        "ratio",
        1e-9,
    )


_axis = st.lists(
    st.floats(min_value=-50.0, max_value=50.0, allow_nan=False), min_size=3, max_size=12
).map(lambda points: np.unique(np.round(points, 3)))
_value = st.floats(min_value=-1e3, max_value=1e3, allow_nan=False)


@st.composite
def _pair(draw: st.DrawFn) -> tuple[RawSignal, RawSignal]:
    first, second = draw(_axis), draw(_axis)
    assume(min(first.size, second.size) >= 2)
    a = raw(
        first,
        [draw(_value) for _ in first],
        [draw(st.floats(min_value=0.01, max_value=5.0)) for _ in first],
    )
    b = raw(
        second,
        [draw(_value) for _ in second],
        [draw(st.floats(min_value=0.01, max_value=5.0)) for _ in second],
    )
    return a, b


@settings(max_examples=150, deadline=None)
@given(
    pair=_pair(),
    operation=st.sampled_from(("difference", "sum", "ratio")),
    scale=st.floats(min_value=-3.0, max_value=3.0, allow_nan=False),
)
def test_the_output_axis_stays_in_the_overlap_and_the_sigma_follows_the_formula(
    pair: tuple[RawSignal, RawSignal], operation: str, scale: float
) -> None:
    a, b = pair
    assume(content_hash(a) != content_hash(b))
    lo, hi = max(a.axis[0], b.axis[0]), min(a.axis[-1], b.axis[-1])
    options: dict[str, object] = {} if operation == "ratio" else {"scale": scale}
    step = _combine(a, b, operation, **options)
    assume(int(((a.axis >= lo) & (a.axis <= hi)).sum()) >= 2)
    out, _ = combine_signals(step, a, b)
    assert out.axis.min() >= lo
    assert out.axis.max() <= hi
    assert set(out.axis.tolist()) <= set(a.axis.tolist())
    if operation != "ratio":
        assert out.masked == ()
    free = np.ones(out.axis.size, dtype=bool)
    free[list(out.masked)] = False
    b_values = np.interp(out.axis, b.axis, b.values)[free]
    operator = interp1d(b.axis, np.eye(b.axis.size), axis=0)(out.axis)
    assert a.sigma is not None
    assert b.sigma is not None
    b_sigma = np.sqrt((operator**2) @ b.sigma**2)[free]
    a_values = a.values[np.isin(a.axis, out.axis)][free]
    a_sigma = a.sigma[np.isin(a.axis, out.axis)][free]
    assert out.sigma is not None
    if operation == "ratio":
        r = a_values / b_values
        expected = np.sqrt(a_sigma**2 + (r * b_sigma) ** 2) / np.abs(b_values)
        expected_value = r
    else:
        expected = np.sqrt(a_sigma**2 + (scale * b_sigma) ** 2)
        expected_value = a_values + (-scale if operation == "difference" else scale) * b_values
    assert np.allclose(out.sigma[free], expected, rtol=1e-9, atol=1e-12)
    assert np.allclose(out.values[free], expected_value, rtol=1e-9, atol=1e-9)


@settings(max_examples=150, deadline=None)
@given(
    b=st.lists(_value, min_size=2, max_size=10),
    floor=st.floats(min_value=1e-12, max_value=10.0),
)
def test_an_unmasked_ratio_is_always_finite_and_above_the_floor(
    b: list[float], floor: float
) -> None:
    axis = np.arange(len(b), dtype=np.float64)
    a = raw(axis, np.linspace(-5.0, 5.0, len(b)))
    divisor = raw(axis, b)
    out, report = combine_signals(_combine(a, divisor, "ratio", ratio_floor=floor), a, divisor)
    free = np.ones(len(b), dtype=bool)
    free[list(out.masked)] = False
    assert np.isfinite(out.values[free]).all()
    assert (np.abs(np.asarray(b))[free] >= floor).all()
    assert report.n_below_floor == int((np.abs(np.asarray(b)) < floor).sum())


def test_a_sum_with_the_negated_scale_is_the_difference() -> None:
    rng = np.random.default_rng(3)
    a = raw(np.linspace(0.0, 9.0, 30), rng.normal(size=30), rng.uniform(0.1, 0.3, 30))
    b = raw(np.linspace(1.3, 11.0, 17), rng.normal(size=17), rng.uniform(0.1, 0.3, 17))
    negated = _run(a, b, "sum", scale=-0.7)
    plain = _run(a, b, "difference", scale=0.7)
    assert negated.values.tolist() == plain.values.tolist()
    assert negated.sigma is not None
    assert plain.sigma is not None
    assert negated.sigma.tolist() == plain.sigma.tolist()


def test_each_refusal_names_its_next_step() -> None:
    a = raw([0.0, 1.0, 2.0], [1.0, 2.0, 3.0])
    descending = raw([2.0, 1.0, 0.0], [1.0, 2.0, 3.0])
    with pytest.raises(AxisError) as turned:
        combine_signals(_combine(a, descending), a, descending)
    assert turned.value.next_step == "reverse the signal before combining"
    with_sigma = raw([0.0, 1.0, 2.0], [3.0, 2.0, 1.0], [0.1, 0.1, 0.1])
    with pytest.raises(PrepInputError) as one_sided:
        combine_signals(_combine(a, with_sigma), a, with_sigma)
    assert one_sided.value.next_step == (
        "combine two signals that both have sigma, or two that have none"
    )
    touching = raw([2.0, 3.0], [1.0, 2.0])
    with pytest.raises(PrepInputError) as apart:
        combine_signals(_combine(a, touching), a, touching)
    assert apart.value.next_step == "combine signals whose ranges overlap in two or more points"


@pytest.mark.parametrize("named", ["source", "other"])
def test_a_non_monotonic_axis_is_refused_under_its_own_name(named: str) -> None:
    good = raw([0.0, 1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0])
    turning = raw([0.0, 2.0, 1.0, 3.0], [4.0, 3.0, 2.0, 1.0])
    first, second = (turning, good) if named == "source" else (good, turning)
    with pytest.raises(AxisError) as refused:
        combine_signals(_combine(first, second), first, second)
    assert refused.value.problem == (
        f"{named} is not strictly monotonic: it turns or repeats at index 2"
    )


def test_a_masked_point_with_a_finite_value_still_masks_the_output() -> None:
    """The mask, not a NaN, decides: a masked point keeps its value and is still left out."""
    axis = [0.0, 1.0, 2.0, 3.0, 4.0]
    a = prepared(axis, [1.0, 7.0, 3.0, 4.0, 5.0], masked=(1,))
    b = raw(axis, [1.0, 1.0, 1.0, 1.0, 1.0])
    out = _run(a, b)
    assert out.masked == (1,)
    assert np.isnan(out.values[1])
    assert out.values[[0, 2, 3, 4]].tolist() == [0.0, 2.0, 3.0, 4.0]
    c = raw(axis, [1.0, 2.0, 3.0, 4.0, 5.0])
    d = prepared(axis, [1.0, 1.0, 9.0, 1.0, 1.0], masked=(2,))
    out = _run(c, d)
    assert out.masked == (2,)
    assert np.isnan(out.values[2])
    assert out.values[[0, 1, 3, 4]].tolist() == [0.0, 1.0, 3.0, 4.0]


def test_a_sigma_that_overflows_is_masked_while_its_value_stays_finite() -> None:
    a = raw([0.0, 1.0, 2.0], [1.0, 1.0, 1.0], [0.1, 0.1, 0.1])
    b = raw([0.0, 1.0, 2.0], [1.0, 1.0, 1.0], [1e10, 0.1, 0.1])
    out, report = combine_signals(_combine(a, b, "sum", scale=1e300), a, b)
    assert out.masked == (0,)
    assert report.n_masked == 1
    assert out.sigma is not None
    assert np.isnan(out.sigma[0])
    assert out.values[1:].tolist() == [1e300, 1e300]
    assert out.sigma[1:].tolist() == pytest.approx([1e299, 1e299], rel=1e-12)


def test_a_ratio_sigma_that_underflows_to_zero_is_masked() -> None:
    a = raw([0.0, 1.0, 2.0], [1.0, 1.0, 1.0], [1e-300, 0.1, 0.1])
    b = raw([0.0, 1.0, 2.0], [1e300, 1.0, 1.0], [1e-300, 0.1, 0.1])
    out, report = combine_signals(_combine(a, b, "ratio", ratio_floor=FLOOR), a, b)
    assert out.masked == (0,)
    assert report.n_masked == 1
    assert report.n_below_floor == 0
    assert out.values[1:].tolist() == [1.0, 1.0]
