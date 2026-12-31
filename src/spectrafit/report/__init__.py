"""The report unit: text for numbers that a renderer shows.

`format_value` is the one rule for the digits of a value that comes with an uncertainty;
Markdown, HTML, notebook, MCP and figure renderers call it and nothing else for fitted
values. CSV and JSON exports keep full precision and never call it. Sits above `synthetic`
and may import `project`; nothing below imports it.
"""

from spectrafit.report.numbers import (
    FormatError,
    Formatted,
    NoSigma,
    RoundingRule,
    Sigma,
    SigmaDigits,
    SigmaMethod,
    Style,
    Uncertainty,
    format_value,
    render,
)
from spectrafit.report.verify import close_report as close_report

__all__ = [
    "FormatError",
    "Formatted",
    "NoSigma",
    "RoundingRule",
    "Sigma",
    "SigmaDigits",
    "SigmaMethod",
    "Style",
    "Uncertainty",
    "close_report",
    "format_value",
    "render",
]
