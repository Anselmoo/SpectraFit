"""Enhanced Google docstrings, after useful-optimizer's inline-summary rule, plus type parity."""

from pathlib import Path

import pytest

from tools.check_docstrings import check_docstrings, main

REPO = Path(__file__).resolve().parents[1]

GOOD = '''
from pydantic import BaseModel


class Peak(BaseModel):
    """One fitted peak.

    Attributes:
        center (float): Peak position in eV.
        sigma (float | None): Width; None when fixed.
    """

    center: float
    sigma: float | None = None


def area(peak: Peak, *, scale: float = 1.0) -> float:
    """Integrate a peak.

    Args:
        peak (Peak): The peak to integrate.
        scale (float): Factor applied to the result. Longer explanations may
            continue on the next lines.

    Returns:
        float: The integrated area.

    Raises:
        ValueError: If the scale is negative.
    """
    if scale < 0:
        raise ValueError
    return peak.center * scale


def _helper(x: int) -> int:
    """Private helpers need no Args section."""
    return x
'''

BAD = {
    "SFD001": 'def f(x: int) -> None:\n    """Do something."""\n',
    "SFD002": (
        'def f(x: int) -> None:\n    """Do something.\n\n    Args:\n'
        '        x (int):\n            Value on the next line.\n    """\n'
    ),
    "SFD003": (
        'def f(x: int, y: int) -> None:\n    """Do something.\n\n    Args:\n'
        '        y (int): Second.\n        x (int): First.\n    """\n'
    ),
    "SFD004": (
        'def f(x: int) -> None:\n    """Do something.\n\n    Args:\n'
        '        x (float): Wrong type.\n    """\n'
    ),
    "SFD005": (
        'def f() -> int:\n    """Do something.\n\n    Returns:\n'
        '        float: Wrong return type.\n    """\n    return 1\n'
    ),
    "SFD006": (
        'def f() -> None:\n    """Do something.\n\n    Raises:\n'
        '        If anything goes wrong.\n    """\n'
    ),
    "SFD007": (
        "from pydantic import BaseModel\n\nclass A(BaseModel):\n"
        '    """A model.\n\n    Attributes:\n        x (int): Only x.\n    """\n\n'
        "    x: int\n    y: str\n"
    ),
}


def test_good_module_passes(tmp_path: Path) -> None:
    (tmp_path / "good.py").write_text(GOOD, encoding="utf-8")
    assert check_docstrings([tmp_path]) == ()


@pytest.mark.parametrize(("code", "source"), BAD.items(), ids=BAD.keys())
def test_bad_docstring_is_flagged(tmp_path: Path, code: str, source: str) -> None:
    module = tmp_path / "bad.py"
    module.write_text(source, encoding="utf-8")
    findings = check_docstrings([module])
    assert [f.code for f in findings] == [code]
    assert findings[0].path == str(module)
    assert findings[0].line >= 1


def test_main_exit_code(tmp_path: Path) -> None:
    (tmp_path / "bad.py").write_text(BAD["SFD001"], encoding="utf-8")
    assert main([str(tmp_path)]) == 1
    (tmp_path / "bad.py").write_text(GOOD, encoding="utf-8")
    assert main([str(tmp_path)]) == 0


@pytest.mark.structural
def test_repository_docstrings_pass() -> None:
    assert check_docstrings([REPO / "src", REPO / "tools"]) == ()


EDGE = '''
from pydantic import BaseModel, ConfigDict


class Undocumented(BaseModel):
    value: int


class Empty(BaseModel):
    """A model with configuration only."""

    model_config = ConfigDict(frozen=True)


class Collector:
    """Plain class; methods skip `self`."""

    def add(self, *values: float, **labels: str) -> None:
        """Add values.

        Args:
            *values (float): Values to add.
            **labels (str): Labels per value.

        Text after the sections ends them.
        """
'''


def test_edge_cases_pass(tmp_path: Path) -> None:
    (tmp_path / "edge.py").write_text(EDGE, encoding="utf-8")
    assert check_docstrings([tmp_path]) == ()


def test_malformed_returns_entry_is_flagged(tmp_path: Path) -> None:
    module = tmp_path / "bad.py"
    module.write_text(
        'def f() -> int:\n    """Do something.\n\n    Returns:\n        The value.\n    """\n'
        "    return 1\n",
        encoding="utf-8",
    )
    assert [f.code for f in check_docstrings([module])] == ["SFD002"]
