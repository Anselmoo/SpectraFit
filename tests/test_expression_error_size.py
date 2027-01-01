"""The refusal of a long non-ASCII expression is short, at every door.

The character limit comes before the ASCII check, which writes one line per character: without that
order 100,000 times the letter U+00E9 would give a tool error of 12.8 MB.
"""

import re

import pytest
from pydantic import ValidationError

from spectrafit.errors import raised_in_validation
from spectrafit.model.ascii_names import NonAsciiExpressionError, find_violations, require_ascii
from spectrafit.model.expression_check import ExpressionCheckStep
from spectrafit.model.ir.limits import MAX_CHARACTERS, ExpressionLimitError
from spectrafit.model.ir.text import parse

_E: str = "\u00e9"


@pytest.mark.parametrize("length", [MAX_CHARACTERS + 1, 100_000])
def test_an_overlong_text_is_refused_by_its_length_whatever_it_holds(length: int) -> None:
    text = _E * length
    with pytest.raises(ExpressionLimitError) as read:
        parse(text, axes=("x",))
    with pytest.raises(ValidationError) as checked:
        ExpressionCheckStep(expression=text)
    limit = raised_in_validation(checked.value, ExpressionLimitError)
    assert str(limit) == str(read.value)
    assert f"{length} characters" in str(read.value)
    assert len(str(read.value)) < 300


def test_a_text_at_the_limit_still_gets_the_ascii_message() -> None:
    text = _E * MAX_CHARACTERS
    with pytest.raises(NonAsciiExpressionError) as read:
        parse(text, axes=("x",))
    assert len(str(read.value)) < 4_000
    assert len(read.value.violations) == MAX_CHARACTERS


@pytest.mark.parametrize(("count", "more"), [(1, 0), (19, 0), (20, 0), (21, 1), (500, 480)])
def test_the_message_lists_twenty_spots_and_counts_the_rest(count: int, more: int) -> None:
    with pytest.raises(NonAsciiExpressionError) as refused:
        require_ascii(_E * count)
    problem = refused.value.problem
    assert len(re.findall(r"^- U\+00E9 ", problem, re.MULTILINE)) == min(count, 20)
    assert ("more" in problem) == (more > 0)
    if more:
        assert problem.endswith(f"- and {more} more")
    assert refused.value.violations == find_violations(_E * count)
