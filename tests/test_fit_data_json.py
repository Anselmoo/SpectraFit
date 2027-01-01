"""`FitData` reads back the JSON it writes, also with a masked NaN.

A masked point stays in the arrays with no value: NaN in memory, ``null`` on disk.
Pydantic writes a NaN of ``y`` or ``sigma`` as ``null``; `FitData` reads a ``null`` at a masked
index back as NaN and refuses it at an unmasked index. NaN never equals NaN, so the
checks compare the values index by index and the re-written JSON byte for byte.
"""

import json
import math
from types import SimpleNamespace
from typing import get_args

import jsonschema
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError
from pydantic.json_schema import JsonSchemaMode
from tests.model_results import four_kind_model, result_for
from tests.test_profile_likelihood import _line_fit

from spectrafit.assess.profile import profile_likelihood
from spectrafit.fitting import BatchItem, FitData, FitRequest, batch_key
from spectrafit.fitting._shard import json_of
from spectrafit.fitting.types import FitResult
from spectrafit.model.background import DeclaredSubtraction, SubtractionMethod
from spectrafit.model.components import FitModel, GaussianPeak, ParameterSpec
from spectrafit.project.identities import spec_key
from spectrafit.schema import SchemaError, canonical_json

NAN = float("nan")
HOLED = FitData(
    x=(0.0, 1.0, 2.0),
    y=(1.0, NAN, 3.0),
    sigma=(0.5, NAN, 0.5),
    masked=(1,),
    axis_unit="1",
    value_unit="1",
)


def _same_values(before: tuple[float, ...], after: tuple[float, ...]) -> bool:
    """Tell whether two value tuples are equal, with NaN equal to NaN at the same index.

    Args:
        before (tuple[float, ...]): The values written.
        after (tuple[float, ...]): The values read back.

    Returns:
        bool: True if the lengths match and every index holds the same number or NaN twice.
    """
    return len(before) == len(after) and all(
        (math.isnan(b) and math.isnan(a)) or b == a for b, a in zip(before, after, strict=True)
    )


def _assert_round_trip(data: FitData) -> FitData:
    """Write ``data`` to JSON, read it back and require the same data and the same JSON.

    Args:
        data (FitData): The data to write.

    Returns:
        FitData: The data read back.
    """
    text = data.model_dump_json()
    back = FitData.model_validate_json(text)
    assert back.x == data.x
    assert back.masked == data.masked
    assert _same_values(data.y, back.y)
    assert (back.sigma is None) == (data.sigma is None)
    assert back.static_subtraction == data.static_subtraction
    if data.sigma is not None and back.sigma is not None:
        assert _same_values(data.sigma, back.sigma)
    assert back.model_dump_json() == text
    return back


def test_a_masked_nan_in_y_and_sigma_is_null_on_disk_and_nan_again_in_memory() -> None:
    data = FitData(
        x=(0.0, 1.0, 2.0, 3.0),
        y=(1.0, NAN, 2.0, NAN),
        sigma=(0.5, NAN, 0.5, 0.25),
        masked=(1, 3),
        axis_unit="1",
        value_unit="1",
    )
    dumped = json.loads(data.model_dump_json())
    assert dumped["y"] == [1.0, None, 2.0, None]
    assert dumped["sigma"] == [0.5, None, 0.5, 0.25]
    back = _assert_round_trip(data)
    assert math.isnan(back.y[1])
    assert math.isnan(back.y[3])
    assert back.sigma is not None
    assert math.isnan(back.sigma[1])
    assert back.sigma[3] == 0.25


def test_a_masked_nan_without_sigma_round_trips() -> None:
    back = _assert_round_trip(
        FitData(x=(0.0, 1.0, 2.0), y=(NAN, 1.0, 2.0), masked=(0,), axis_unit="1", value_unit="1")
    )
    assert back.sigma is None
    assert math.isnan(back.y[0])


@pytest.mark.parametrize("key", ["y", "sigma"])
def test_a_null_at_an_unmasked_index_is_refused(key: str) -> None:
    data = FitData(
        x=(0.0, 1.0, 2.0),
        y=(1.0, NAN, 2.0),
        sigma=(1.0, NAN, 1.0),
        masked=(1,),
        axis_unit="1",
        value_unit="1",
    )
    dumped = json.loads(data.model_dump_json())
    dumped[key][2] = None
    with pytest.raises(ValidationError, match="valid number") as caught:
        FitData.model_validate_json(json.dumps(dumped))
    assert caught.value.errors()[0]["loc"] == (key, 2)


def test_a_null_read_with_no_mask_is_refused() -> None:
    text = json.dumps({"x": [0.0, 1.0], "y": [1.0, None]})
    with pytest.raises(ValidationError, match="valid number"):
        FitData.model_validate_json(text)


_DECLARATIONS = st.none() | st.builds(
    DeclaredSubtraction,
    method=st.sampled_from(get_args(SubtractionMethod.__value__)),
    program=st.text(min_size=1, max_size=8),
    version=st.text(min_size=1, max_size=8),
)
"""No declaration, or any valid declared static subtraction."""


@st.composite
def _masked_data(draw: st.DrawFn) -> FitData:
    """Draw finite data of 2 to 12 points with a mask whose values may be NaN.

    Args:
        draw (st.DrawFn): Hypothesis' draw function.

    Returns:
        FitData: Data whose masked ``y`` and ``sigma`` are each NaN or a valid value, with or
            without a declared static subtraction.
    """
    n = draw(st.integers(min_value=2, max_value=12))
    finite = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False)
    positive = st.floats(min_value=1e-6, max_value=1e6)
    masked = tuple(sorted(draw(st.sets(st.integers(min_value=0, max_value=n - 1)))))
    y = [draw(finite) for _ in range(n)]
    sigma = [draw(positive) for _ in range(n)]
    for i in masked:
        if draw(st.booleans()):
            y[i] = NAN
        if draw(st.booleans()):
            sigma[i] = NAN
    with_sigma = draw(st.booleans())
    return FitData(
        x=tuple(float(i) for i in range(n)),
        y=tuple(y),
        sigma=tuple(sigma) if with_sigma else None,
        masked=masked,
        static_subtraction=draw(_DECLARATIONS),
        axis_unit="1",
        value_unit="1",
    )


@given(_masked_data())
def test_any_valid_data_reads_back_the_json_it_writes(data: FitData) -> None:
    _assert_round_trip(data)


@given(_masked_data())
def test_strict_validation_reads_back_any_valid_data_as_lax_validation_does(data: FitData) -> None:
    text = data.model_dump_json()
    strict = FitData.model_validate_json(text, strict=True)
    assert strict.model_dump_json() == FitData.model_validate_json(text).model_dump_json() == text


def _holed_result() -> FitResult:
    """Return a valid result whose request holds data with a masked NaN in y and sigma.

    Returns:
        FitResult: The result.
    """
    good = result_for(four_kind_model())
    fields = {name: getattr(good, name) for name in FitResult.model_fields}
    request = FitRequest(model=good.request.model, data=HOLED)
    return FitResult.model_validate({**fields, "request": request})


def _assert_same_result(before: FitResult, after: FitResult) -> None:
    """Require two results to be equal, NaN equal to NaN in the data.

    Args:
        before (FitResult): The result written.
        after (FitResult): The result read back.
    """
    _assert_round_trip(after.request.data)
    assert after.request.data.x == before.request.data.x
    assert _same_values(before.request.data.y, after.request.data.y)
    assert before.request.data.sigma is not None
    assert after.request.data.sigma is not None
    assert _same_values(before.request.data.sigma, after.request.data.sigma)
    assert after.request.model == before.request.model
    assert after.outcome == before.outcome
    assert after.stationarity == before.stationarity
    assert after.uncertainty == before.uncertainty


def test_a_result_with_masked_nan_data_round_trips_through_json_text() -> None:
    result = _holed_result()
    text = result.model_dump_json()
    back = FitResult.model_validate_json(text)
    _assert_same_result(result, back)
    assert back.model_dump_json() == text


def test_a_result_with_masked_nan_data_hashes_stably_through_the_library_json_path() -> None:
    result = _holed_result()
    body = json_of(result)
    key = spec_key(body)
    back = FitResult.model_validate(body)
    _assert_same_result(result, back)
    assert json_of(back) == body
    assert spec_key(json_of(back)) == key
    assert spec_key(json_of(FitResult.model_validate_json(result.model_dump_json()))) == key


def test_the_python_json_dump_keeps_the_nan_that_canonical_json_refuses() -> None:
    dumped = _holed_result().model_dump(mode="json")
    assert math.isnan(dumped["request"]["data"]["y"][1])
    with pytest.raises(SchemaError):
        canonical_json(dumped)


def test_a_batch_of_masked_nan_data_has_a_stable_key() -> None:
    model = four_kind_model()
    key = batch_key((BatchItem(label="a", data=HOLED),), template=model)
    back = FitData.model_validate_json(HOLED.model_dump_json())
    assert batch_key((BatchItem(label="a", data=back),), template=model) == key


def test_an_object_read_through_its_attributes_is_the_same_data() -> None:
    plain = SimpleNamespace(
        x=HOLED.x,
        y=(1.0, 2.0, 3.0),
        sigma=HOLED.sigma,
        masked=HOLED.masked,
        axis_unit="eV",
        value_unit="counts",
    )
    back = FitData.model_validate(plain, from_attributes=True)
    assert (back.x, back.y, back.masked) == (HOLED.x, (1.0, 2.0, 3.0), (1,))


def test_a_sigma_of_another_length_than_x_is_refused() -> None:
    with pytest.raises(ValidationError, match="x has 3 points but sigma has 2"):
        FitData(
            x=(0.0, 1.0, 2.0), y=(1.0, 2.0, 3.0), sigma=(1.0, 1.0), axis_unit="1", value_unit="1"
        )


def test_an_infinite_y_is_refused_also_at_a_masked_point() -> None:
    with pytest.raises(ValidationError, match="y must not be infinite, also at a masked point"):
        FitData(
            x=(0.0, 1.0, 2.0), y=(1.0, math.inf, 3.0), masked=(1,), axis_unit="1", value_unit="1"
        )


def test_a_fit_result_refuses_an_uncertainty_of_another_method() -> None:
    fit, _ = _line_fit()
    fields = {name: getattr(fit, name) for name in FitResult.model_fields}
    with pytest.raises(ValidationError, match="the T0 covariance, not t1_profile_likelihood"):
        FitResult.model_validate({**fields, "uncertainty": profile_likelihood(fit)})


@pytest.mark.parametrize(
    "text",
    [
        '{"x":[0.0,1.0],"y":[1.0,2.0],"axis_unit":"1","value_unit":"1"}',
        '{"x":[0,1,2],"y":[1,2,3],"sigma":[1,1,2],"axis_unit":"1","value_unit":"1"}',
        '{"x":[0.0,1.0,2.0],"y":[1.0,null,3.0],"sigma":[0.5,null,0.5],"masked":[1],"axis_unit":"1","value_unit":"1"}',
    ],
    ids=["plain-floats", "ints-with-sigma", "masked-null"],
)
def test_strict_json_validation_reads_the_same_data_as_lax(text: str) -> None:
    lax = FitData.model_validate_json(text)
    strict = FitData.model_validate_json(text, strict=True)
    assert strict.model_dump_json() == lax.model_dump_json()
    assert (strict.x, strict.masked) == (lax.x, lax.masked)
    assert _same_values(strict.y, lax.y)
    assert type(strict.y) is tuple
    assert strict.sigma is None or type(strict.sigma) is tuple


DECLARED = DeclaredSubtraction(method="shirley", program="Quillfit", version="2.3.25")
"""A declared static subtraction."""

_PEAK_MODEL = FitModel(
    components=(
        GaussianPeak(
            id="g",
            amplitude=ParameterSpec(value=1.0),
            center=ParameterSpec(value=0.5),
            sigma=ParameterSpec(value=0.2, min=0.01),
        ),
    )
)


def test_a_declared_subtraction_round_trips_through_json() -> None:
    data = FitData(
        x=(0.0, 1.0), y=(1.0, 2.0), static_subtraction=DECLARED, axis_unit="1", value_unit="1"
    )
    back = _assert_round_trip(data)
    assert back.static_subtraction == DECLARED
    assert json.loads(data.model_dump_json())["static_subtraction"] == {
        "method": "shirley",
        "program": "Quillfit",
        "version": "2.3.25",
    }
    request = FitRequest(model=_PEAK_MODEL, data=data)
    assert FitRequest.model_validate_json(request.model_dump_json()).data == data


def test_strict_json_validation_reads_the_declaration_as_lax_does() -> None:
    text = (
        '{"x":[0.0,1.0],"y":[1.0,2.0],"axis_unit":"1","value_unit":"1",'
        '"static_subtraction":{"method":"snip","program":"Athena","version":"0.9.26"}}'
    )
    lax = FitData.model_validate_json(text)
    strict = FitData.model_validate_json(text, strict=True)
    assert strict == lax
    assert strict.static_subtraction == DeclaredSubtraction(
        method="snip", program="Athena", version="0.9.26"
    )
    assert FitData.model_validate(json.loads(text), strict=True) == lax


@pytest.mark.parametrize(
    "declaration",
    [
        '{"method":"spline","program":"p","version":"1"}',
        '{"method":"snip","program":"","version":"1"}',
        '{"method":"snip","program":"p","version":""}',
        '{"method":"snip","program":"p"}',
        '{"method":"snip","program":"p","version":"1","by":"me"}',
        '"snip"',
    ],
    ids=["unlisted-method", "empty-program", "empty-version", "no-version", "extra", "text"],
)
def test_a_bad_declaration_is_refused_lax_and_strict(declaration: str) -> None:
    text = (
        '{"x":[0.0,1.0],"y":[1.0,2.0],"axis_unit":"1","value_unit":"1",'
        f'"static_subtraction":{declaration}}}'
    )
    with pytest.raises(ValidationError, match="static_subtraction"):
        FitData.model_validate_json(text)
    with pytest.raises(ValidationError, match="static_subtraction"):
        FitData.model_validate_json(text, strict=True)


def test_an_undeclared_dump_has_no_static_subtraction_key() -> None:
    """No declaration leaves the key out, so the request digest of old requests is unchanged."""
    data = FitData(x=(0.0, 1.0), y=(1.0, 2.0), axis_unit="1", value_unit="1")
    assert data.static_subtraction is None
    assert "static_subtraction" not in data.model_dump()
    assert "static_subtraction" not in json.loads(data.model_dump_json())
    request = json.loads(FitRequest(model=_PEAK_MODEL, data=data).model_dump_json())
    assert "static_subtraction" not in request["data"]
    assert data.model_dump_json() == (
        '{"x":[0.0,1.0],"y":[1.0,2.0],"sigma":null,"masked":[],"axis_unit":"1","value_unit":"1"}'
    )
    explicit = FitData.model_validate_json(
        '{"x":[0.0,1.0],"y":[1.0,2.0],"axis_unit":"1","value_unit":"1","static_subtraction":null}'
    )
    assert explicit == data


@pytest.mark.parametrize("mode", ["validation", "serialization"])
def test_stored_data_with_masked_points_validate_against_their_own_schema(
    mode: JsonSchemaMode,
) -> None:
    """The null of a masked point is part of the schema, so the stored form validates.

    A masked point is NaN in memory and ``null`` on disk; the read and
    write schemas of `FitData` both admit that ``null``, and the validated document reads back
    as the same masked data.

    Args:
        mode (JsonSchemaMode): Which schema of `FitData` the stored document is checked
            against, the read one or the written one.
    """
    stored = json.loads(HOLED.model_dump_json())
    assert stored["y"][1] is None
    assert stored["sigma"][1] is None
    jsonschema.validate(stored, FitData.model_json_schema(mode=mode))
    back = FitData.model_validate_json(json.dumps(stored))
    assert back.x == HOLED.x
    assert back.masked == HOLED.masked
    assert _same_values(HOLED.y, back.y)
    assert back.sigma is not None
    assert HOLED.sigma is not None
    assert _same_values(HOLED.sigma, back.sigma)


@given(_masked_data())
def test_any_stored_data_validate_against_their_own_schema(data: FitData) -> None:
    jsonschema.validate(json.loads(data.model_dump_json()), FitData.model_json_schema())


def test_a_stored_result_with_masked_data_validates_against_the_result_schema() -> None:
    stored = json.loads(_holed_result().model_dump_json())
    jsonschema.validate(stored, FitResult.model_json_schema(mode="serialization"))


@pytest.mark.parametrize(
    ("key", "value"),
    [("y", [1.0, "a", 3.0]), ("sigma", [0.5, "a", 0.5]), ("y", [1.0])],
    ids=["text-in-y", "text-in-sigma", "one-point-y"],
)
def test_the_schema_still_refuses_what_is_not_a_number_or_null(
    key: str, value: list[float | str]
) -> None:
    stored = json.loads(HOLED.model_dump_json())
    stored[key] = value
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(stored, FitData.model_json_schema())
