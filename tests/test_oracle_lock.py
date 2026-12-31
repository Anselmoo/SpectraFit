"""The locked test oracles: SymPy, mpmath and array-api-strict (test group only)."""

import array_api_strict
import mpmath
from sympy.parsing.latex import parse_latex


def test_the_oracles_import_and_work() -> None:
    """SymPy parses LaTeX (lark backend), mpmath evaluates, array-api-strict takes 2023.12."""
    assert str(parse_latex(r"\frac{a}{b}", backend="lark")) == "a/b"
    assert mpmath.erf(0) == 0
    with array_api_strict.ArrayAPIStrictFlags(api_version="2023.12"):
        assert hasattr(array_api_strict, "greater_equal")
