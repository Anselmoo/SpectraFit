"""One formatter for every door: report renderers and figure annotations.

Seen from the figure annotations: the equation text of the `show` unit and the report
renderers use the same `format_value` and `render` objects, through the re-export of
`spectrafit.report.numbers`; no second formatter exists, and the text of a value is
the same text in a figure and in a report.
"""

from hypothesis import given
from hypothesis import strategies as st

from spectrafit.project import numbers as project_numbers
from spectrafit.project.uncertainty import Sigma
from spectrafit.report import numbers as report_numbers
from spectrafit.show import builders
from spectrafit.show.builders import EquationParameter, equation_text


def test_the_report_and_the_figure_call_the_same_formatter_objects() -> None:
    assert report_numbers.format_value is project_numbers.format_value
    assert report_numbers.render is project_numbers.render
    assert builders.format_value is project_numbers.format_value
    assert builders.render is project_numbers.render


def test_the_report_module_defines_nothing_of_its_own() -> None:
    assert sorted(report_numbers.__all__) == sorted(project_numbers.__all__)
    for name in report_numbers.__all__:
        assert getattr(report_numbers, name) is getattr(project_numbers, name)


@given(
    value=st.floats(min_value=-1e9, max_value=1e9, allow_nan=False, allow_infinity=False),
    sigma=st.floats(min_value=1e-9, max_value=1e6),
)
def test_a_figure_annotation_is_the_text_the_report_formatter_makes(
    value: float, sigma: float
) -> None:
    uncertainty = Sigma(value=sigma, method="engine_covariance")
    layer = equation_text(
        "p", (EquationParameter(name="p", value=value, sigma=uncertainty),), x=0.0, y=0.0
    )
    shown = report_numbers.render(report_numbers.format_value(value, uncertainty), "paren")
    assert layer.text == shown
