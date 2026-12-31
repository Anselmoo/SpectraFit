"""DigitizedSignal: provenance required, noise model derived, never raw."""

import ast
import inspect
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError
from tests.read_fixtures import refusal

from spectrafit.reading import digitized
from spectrafit.reading._files import ReadError
from spectrafit.reading.digitized import (
    AxisCalibration,
    Calibration,
    Crop,
    DigitizedSignal,
    from_pixels,
)
from spectrafit.schema import Document

CROP = Crop(left=120, top=80, width=520, height=410)
LINEAR_X = AxisCalibration(pixels=(100.0, 500.0), values=(700.0, 740.0))
LINEAR_Y = AxisCalibration(pixels=(400.0, 100.0), values=(0.0, 3.5))
LOG_Y = AxisCalibration(pixels=(500.0, 100.0), values=(1e-2, 1e2), scale="log")
DOI = "10.1000/xyz"
PROVENANCE = ("doi", "page", "crop", "calibration")


def gaussian(axis: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return a Gaussian peak on a positive baseline, on the x range of `LINEAR_X`.

    Args:
        axis (npt.NDArray[np.float64]): Energies in eV.

    Returns:
        npt.NDArray[np.float64]: Values between 0.5 and 3.0.
    """
    return 0.5 + 2.5 * np.exp(-0.5 * ((axis - 720.0) / 4.0) ** 2)


def digitize(y_calibration: AxisCalibration) -> tuple[DigitizedSignal, npt.NDArray[np.float64]]:
    """Digitize the Gaussian: truth on whole x pixels, y rounded to whole pixels.

    Args:
        y_calibration (AxisCalibration): The calibration of the vertical axis.

    Returns:
        tuple[DigitizedSignal, npt.NDArray[np.float64]]: The digitized signal and the true values.
    """
    calibration = Calibration(x=LINEAR_X, y=y_calibration)
    px = np.arange(100.0, 501.0, 4.0)
    truth = gaussian(LINEAR_X.to_value(px))
    py = np.round(y_calibration.to_pixel(truth))
    signal = from_pixels(
        px,
        py,
        doi=DOI,
        page=7,
        crop=CROP,
        calibration=calibration,
        axis_unit="eV",
        value_unit="a.u.",
    )
    return signal, truth


def valid_fields() -> dict[str, object]:
    """Return the constructor fields of a valid signal, to remove one at a time.

    Returns:
        dict[str, object]: Field name to value.
    """
    signal, _ = digitize(LINEAR_Y)
    return {name: getattr(signal, name) for name in type(signal).model_fields}


@pytest.mark.parametrize("missing", PROVENANCE)
def test_every_provenance_field_is_required(missing: str) -> None:
    """A signal without DOI, page, crop or calibration cannot be built."""
    fields = valid_fields()
    del fields[missing]
    with pytest.raises(ValidationError, match=missing):
        DigitizedSignal.model_validate(fields)


def test_a_digitized_signal_carries_its_provenance() -> None:
    """The built signal states where it came from."""
    signal, _ = digitize(LINEAR_Y)
    assert (signal.doi, signal.page, signal.crop) == (DOI, 7, CROP)
    assert signal.calibration.x == LINEAR_X
    assert signal.calibration.y == LINEAR_Y


@pytest.mark.parametrize(
    "doi",
    [
        "",
        "doi:10.1103/x",
        "11.1103/x",
        "10.11/x",
        "10.1103/",
        "10.1103/a b",
        "10.\u0661\u0662\u0663\u0664/x",
    ],
)
def test_a_bad_doi_is_rejected(doi: str) -> None:
    """Only ``10.<4-9 digits>/<suffix>`` is a DOI."""
    fields = valid_fields()
    fields["doi"] = doi
    with pytest.raises(ValidationError, match="doi"):
        DigitizedSignal.model_validate(fields)


@pytest.mark.parametrize("page", [0, -1])
def test_a_page_starts_at_one(page: int) -> None:
    """Page numbers are 1-based."""
    fields = valid_fields()
    fields["page"] = page
    with pytest.raises(ValidationError, match="page"):
        DigitizedSignal.model_validate(fields)


@pytest.mark.parametrize("field", ["axis_unit", "value_unit"])
def test_an_empty_unit_is_rejected(field: str) -> None:
    """A unit is stated, ``"1"`` for a dimensionless quantity."""
    fields = valid_fields()
    assert getattr(DigitizedSignal.model_validate({**fields, field: "1"}), field) == "1"
    with pytest.raises(ValidationError, match=field):
        DigitizedSignal.model_validate({**fields, field: ""})


def test_the_noise_model_is_derived() -> None:
    """The default, and the only accepted value, is ``derived``."""
    signal, _ = digitize(LINEAR_Y)
    assert signal.noise_model == "derived"
    assert DigitizedSignal.model_json_schema()["properties"]["noise_model"]["const"] == "derived"


@pytest.mark.parametrize("label", ["raw", "measured", "Derived", ""])
def test_another_noise_model_is_rejected(label: str) -> None:
    """A noise model other than ``derived`` cannot be set."""
    fields = valid_fields()
    fields["noise_model"] = label
    with pytest.raises(ValidationError, match="noise_model"):
        DigitizedSignal.model_validate(fields)


def string_constants(tree: ast.AST) -> list[str]:
    """Return the string constants of a module that are not docstrings.

    Args:
        tree (ast.AST): The parsed module.

    Returns:
        list[str]: Every string literal outside module, class and function docstrings.
    """
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef)
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in docstrings
    ]


def test_no_code_path_labels_it_raw() -> None:
    """The module never names the raw signal type or the raw label, and builds no document."""
    source = Path(inspect.getfile(digitized)).read_text(encoding="utf-8")
    tree = ast.parse(source)
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    names |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    names |= {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    assert "RawSignal" not in names
    assert "Document" not in names
    assert not [text for text in string_constants(tree) if "raw" in text.lower()]


def test_it_is_not_a_document() -> None:
    """A digitized signal is not a stored document type, so it is never an L0 raw signal."""
    assert not issubclass(DigitizedSignal, Document)
    assert not hasattr(DigitizedSignal, "DOC_TYPE")


def test_recovery_within_the_derived_sigma_linear() -> None:
    """Rounding to whole pixels moves a value by at most half a pixel, one derived sigma."""
    signal, truth = digitize(LINEAR_Y)
    assert np.all(np.abs(signal.values - truth) <= signal.sigma * (1.0 + 1e-9))
    assert np.allclose(signal.axis, LINEAR_X.to_value(np.arange(100.0, 501.0, 4.0)))
    assert np.allclose(signal.sigma, 0.5 * 3.5 / 300.0)


def test_recovery_within_the_derived_sigma_log() -> None:
    """On a log axis one pixel is worth a step proportional to the value.

    The second-order term of the exponential allows 1 % slack at 100 pixels per decade.
    """
    signal, truth = digitize(LOG_Y)
    assert np.all(np.abs(signal.values - truth) <= signal.sigma * 1.01)
    assert np.all(signal.sigma > 0.0)
    assert signal.sigma[np.argmax(signal.values)] > signal.sigma[np.argmin(signal.values)]


def test_sigma_scales_with_the_reading_resolution() -> None:
    """Doubling the pixel sigma doubles the derived uncertainty."""
    px = np.array([100.0, 200.0, 300.0])
    py = np.array([300.0, 250.0, 200.0])
    sigmas = [
        from_pixels(
            px,
            py,
            doi=DOI,
            page=1,
            crop=CROP,
            calibration=Calibration(x=LINEAR_X, y=LINEAR_Y, pixel_sigma=pixel_sigma),
            axis_unit="eV",
            value_unit="a.u.",
        ).sigma
        for pixel_sigma in (0.5, 1.0)
    ]
    assert np.allclose(sigmas[1], 2.0 * sigmas[0])


@pytest.mark.parametrize(
    ("px", "py"),
    [
        (np.array([1.0, 2.0]), np.array([1.0])),
        (np.array([1.0]), np.array([1.0])),
        (np.array([1.0, np.nan]), np.array([1.0, 2.0])),
        (np.array([[1.0, 2.0]]), np.array([[1.0, 2.0]])),
    ],
)
def test_invalid_pixels_are_a_read_error(
    px: npt.NDArray[np.float64], py: npt.NDArray[np.float64]
) -> None:
    """Mismatched, too few, non-finite or two-dimensional pixels are refused."""
    with pytest.raises(ReadError):
        from_pixels(
            px,
            py,
            doi=DOI,
            page=1,
            crop=CROP,
            calibration=Calibration(x=LINEAR_X, y=LINEAR_Y),
            axis_unit="eV",
            value_unit="a.u.",
        )


def test_a_bad_doi_through_from_pixels_is_a_read_error() -> None:
    """The reader raises its own error type for invalid provenance."""
    with pytest.raises(ReadError, match="doi"):
        from_pixels(
            np.array([1.0, 2.0]),
            np.array([1.0, 2.0]),
            doi="nonsense",
            page=1,
            crop=CROP,
            calibration=Calibration(x=LINEAR_X, y=LINEAR_Y),
            axis_unit="eV",
            value_unit="a.u.",
        )


@pytest.mark.parametrize(
    "fields",
    [
        {"pixels": (1.0, 1.0), "values": (0.0, 1.0)},
        {"pixels": (1.0, 2.0), "values": (3.0, 3.0)},
        {"pixels": (1.0, float("nan")), "values": (0.0, 1.0)},
        {"pixels": (1.0, 2.0), "values": (0.0, 1.0), "scale": "log"},
        {"pixels": (1.0, 2.0), "values": (-1.0, 1.0), "scale": "log"},
    ],
)
def test_ill_posed_calibrations_are_rejected(fields: dict[str, object]) -> None:
    """Equal reference points, non-finite numbers and non-positive log values are refused."""
    with pytest.raises(ValidationError):
        AxisCalibration.model_validate(fields)


def test_equality_and_hash_follow_the_content() -> None:
    """Two digitizations of the same points are equal; a changed point makes them differ."""
    first, _ = digitize(LINEAR_Y)
    second, _ = digitize(LINEAR_Y)
    assert first == second
    assert hash(first) == hash(second)
    changed = first.model_copy(update={"values": first.values + 1.0})
    assert changed != first
    assert first != "not a signal"


@st.composite
def calibrations(draw: st.DrawFn) -> AxisCalibration:
    """Draw a well-conditioned axis calibration, linear or logarithmic.

    Args:
        draw (st.DrawFn): The Hypothesis draw function.

    Returns:
        AxisCalibration: Two reference points at least 50 pixels and 5 % apart.
    """
    scale: Literal["linear", "log"] = "log" if draw(st.booleans()) else "linear"
    pixel = draw(st.floats(min_value=0.0, max_value=2000.0))
    span = draw(st.floats(min_value=50.0, max_value=2000.0)) * draw(st.sampled_from([-1.0, 1.0]))
    if scale == "log":
        exponent = draw(st.floats(min_value=-3.0, max_value=3.0))
        decades = draw(st.floats(min_value=0.05, max_value=4.0)) * draw(
            st.sampled_from([-1.0, 1.0])
        )
        values = (10.0**exponent, 10.0 ** (exponent + decades))
    else:
        low = draw(st.floats(min_value=-1e4, max_value=1e4))
        step = draw(st.floats(min_value=0.05, max_value=1e4)) * draw(st.sampled_from([-1.0, 1.0]))
        values = (low, low + step)
    return AxisCalibration(pixels=(pixel, pixel + span), values=values, scale=scale)


@given(
    calibration=calibrations(),
    fractions=st.lists(st.floats(min_value=-1.0, max_value=2.0), min_size=1, max_size=20),
)
def test_to_value_inverts_to_pixel(calibration: AxisCalibration, fractions: list[float]) -> None:
    """Pixels map to values and back to the same pixels, on either scale and direction."""
    pixel = calibration.pixels[0] + np.array(fractions) * (
        calibration.pixels[1] - calibration.pixels[0]
    )
    back = calibration.to_pixel(calibration.to_value(pixel))
    assert np.allclose(back, pixel, rtol=1e-9, atol=1e-6)
    assert np.all(calibration.slope_at(pixel) > 0.0)
    assert np.allclose(
        calibration.to_value(calibration.to_pixel(calibration.to_value(pixel))),
        calibration.to_value(pixel),
        rtol=1e-9,
    )


def pixels_refusal(px: npt.NDArray[np.float64], py: npt.NDArray[np.float64]) -> tuple[str, str]:
    """Digitize with a valid provenance and give what the refusal says.

    Args:
        px (npt.NDArray[np.float64]): Horizontal pixels.
        py (npt.NDArray[np.float64]): Vertical pixels.

    Returns:
        tuple[str, str]: Problem and next step of the `ReadError`.
    """
    return refusal(
        lambda: from_pixels(
            px,
            py,
            doi=DOI,
            page=1,
            crop=CROP,
            calibration=Calibration(x=LINEAR_X, y=LINEAR_Y),
            axis_unit="eV",
            value_unit="a.u.",
        )
    )


_SHAPE = (
    "pixel arrays must be one-dimensional and of equal length",
    "give one x and one y pixel per digitized point",
)
_FINITE = ("pixel positions must be finite", "remove the points the digitizer could not place")


@pytest.mark.parametrize(
    ("px", "py"),
    [
        (np.array([1.0, 2.0]), np.array([1.0])),
        (np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0])),
        (np.array([[1.0, 2.0]]), np.array([[1.0, 2.0]])),
        (np.array([[1.0], [2.0]]), np.array([[1.0], [2.0]])),
    ],
)
def test_pixel_arrays_of_the_wrong_shape_have_one_message(
    px: npt.NDArray[np.float64], py: npt.NDArray[np.float64]
) -> None:
    """Different lengths and two dimensions are each refused with the shape message."""
    assert pixels_refusal(px, py) == _SHAPE


@pytest.mark.parametrize(
    ("px", "py"),
    [
        (np.array([1.0, np.nan]), np.array([1.0, 2.0])),
        (np.array([1.0, 2.0]), np.array([1.0, np.inf])),
        (np.array([np.nan, 2.0]), np.array([1.0, -np.inf])),
    ],
)
def test_a_pixel_that_is_not_finite_in_either_array_has_one_message(
    px: npt.NDArray[np.float64], py: npt.NDArray[np.float64]
) -> None:
    """One bad pixel in x, in y or in both is refused with the finiteness message."""
    assert pixels_refusal(px, py) == _FINITE


def test_an_invalid_provenance_names_its_location_and_the_fix() -> None:
    """The first validation error and what to check are in the read error."""
    problem, next_step = refusal(
        lambda: from_pixels(
            np.array([1.0, 2.0]),
            np.array([1.0, 2.0]),
            doi="nonsense",
            page=1,
            crop=CROP,
            calibration=Calibration(x=LINEAR_X, y=LINEAR_Y),
            axis_unit="eV",
            value_unit="a.u.",
        )
    )
    assert problem.startswith("the digitized signal is invalid at ('doi',): String should match")
    assert next_step == ("check the DOI, the page, the units and that there are two or more points")


@pytest.mark.parametrize("value", [-1.0, 0.0])
def test_a_log_axis_refuses_a_value_that_is_not_positive(value: float) -> None:
    """Zero and negative values have no pixel on a log axis."""
    with pytest.raises(ValueError, match=r"^values on a log axis must be positive$"):
        LOG_Y.to_pixel(np.array([1.0, value]))


def test_the_derived_sigma_of_a_log_axis_is_ln10_times_slope_times_value() -> None:
    """One pixel on a 100 pixel per decade axis is ln(10) / 100 of the value."""
    pixel = np.array([100.0, 300.0, 500.0])
    expected = np.array([1e2, 1.0, 1e-2]) * np.log(10.0) / 100.0
    assert np.allclose(LOG_Y.slope_at(pixel), expected, rtol=1e-12, atol=0.0)


def test_a_zero_uncertainty_is_rejected() -> None:
    """A derived sigma of zero at any point cannot be built."""
    fields = valid_fields()
    sigma = np.array(fields["sigma"], dtype=np.float64)
    sigma[3] = 0.0
    with pytest.raises(ValidationError, match="sigma must be positive at every point"):
        DigitizedSignal.model_validate({**fields, "sigma": sigma})


def test_one_point_is_no_curve() -> None:
    """A single point has no curve to digitize."""
    fields = valid_fields()
    one = {
        name: np.array(fields[name], dtype=np.float64)[:1] for name in ("axis", "values", "sigma")
    }
    with pytest.raises(ValidationError, match="a digitized curve needs at least 2 points"):
        DigitizedSignal.model_validate({**fields, **one})


def test_arrays_of_different_length_are_rejected() -> None:
    """The axis, the values and the uncertainties must hold one entry per point."""
    fields = valid_fields()
    shorter = np.array(fields["values"], dtype=np.float64)[:-1]
    with pytest.raises(ValidationError, match="axis, values and sigma must have the same length"):
        DigitizedSignal.model_validate({**fields, "values": shorter})
