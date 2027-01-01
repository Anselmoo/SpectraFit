"""Test node ids are the same on every machine, and a test with another name fails by itself.

The rule and its reasons are in ``tests/conftest.py``, which asks it before each test. The planted
runs below use a copy of that whole file.
"""

import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Final

import pytest

from conftest import LITERAL_LONG_FLOATS, long_floats, name_fault, significant_digits

_CONFTEST: Final = Path(__file__).resolve().parent / "conftest.py"


@pytest.mark.parametrize(
    ("node_id", "found"),
    [
        ("tests/a.py::test_a", ()),
        ("tests/a.py::test_a[0.1-3]", ()),
        ("tests/a.py::test_a[1.0000000000000002]", ("1.0000000000000002",)),
        ("tests/a.py::test_a[1.7012542798525892e-06]", ("1.7012542798525892e-06",)),
        ("tests/a.py::test_a[2-0.6666666666666666]", ("0.6666666666666666",)),
        ("tests/a.py::test_a[-0.7218934911242604-x]", ("0.7218934911242604",)),
        ("tests/a.py::test_a[1000000000000.0]", ()),
        ("tests/a.py::test_a[123456789012.0]", ()),
        ("tests/a.py::test_a[1234567890123.0]", ("1234567890123.0",)),
        ("tests/a.py::test_a[9007199254740991]", ()),
        ("tests/a.py::test_a[v1.2345678901234]", ()),
        ("tests/a.py::test_a[2.0.12345678901234]", ()),
        ("tests/a.py::TestA::test_a[1e-300]", ()),
        ("tests/a.py::TestA::test_a[3.141592653589793]", ("3.141592653589793",)),
        ("tests/a_1.2345678901234.py::test_a", ()),
    ],
    ids=[
        *("no params", "short floats", "next float after 1", "long with exponent"),
        *("second of two", "after a separator", "trailing zeros", "twelve digits"),
        *("thirteen digits", "an integer", "a version", "a dotted version"),
        *("a class, short", "a class, long", "a long float in the path"),
    ],
)
def test_long_floats_finds_the_floats_that_need_more_than_twelve_digits(
    node_id: str, found: tuple[str, ...]
) -> None:
    assert long_floats(node_id) == found


@pytest.mark.parametrize(
    ("mantissa", "digits"),
    [("0.0", 0), ("1.0", 1), ("0.000120", 2), ("1000000000000.0", 1), ("12.5", 3)],
)
def test_significant_digits_skip_leading_and_trailing_zeros(mantissa: str, digits: int) -> None:
    assert significant_digits(mantissa) == digits


def test_a_listed_literal_case_has_no_fault_and_any_other_has() -> None:
    listed = "tests/test_coverage_gate.py::test_wald_z_of_each_level_matches_scipy"
    assert name_fault(f"{listed}[0.682689492137086]", ids_given=False) is None
    assert name_fault("tests/x.py::test_x[0.682689492137086]", ids_given=False) is not None


def _planted(folder: Path, parametrize: str) -> subprocess.CompletedProcess[str]:
    """Run one planted test file, twice in one process, under the hook of ``tests/conftest.py``.

    Args:
        folder (Path): An empty folder for the planted files.
        parametrize (str): The arguments of the ``parametrize`` mark.

    Returns:
        subprocess.CompletedProcess[str]: The finished run; it prints the ids of both collections.
    """
    (folder / "test_planted.py").write_text(
        f"import pytest\n@pytest.mark.parametrize({parametrize})\ndef test_planted(v): pass\n"
    )
    for name in ("conftest.py", "terminal-ratchet.toml"):
        shutil.copy(_CONFTEST.with_name(name), folder)
    return subprocess.run(  # noqa: S603  this interpreter on a planted folder
        (sys.executable, "-c", _TWICE),
        cwd=folder,
        capture_output=True,
        text=True,
        check=False,
    )


_TWICE: Final = """
import pytest

class Kept:
    def __init__(self):
        self.failed = set()
    def pytest_collection_finish(self, session):
        self.ids = {item.nodeid for item in session.items}
    def pytest_runtest_logreport(self, report):
        if report.failed:
            self.failed.add(report.nodeid)

rounds = []
for _ in range(2):
    kept = Kept()
    pytest.main(["-q", "-p", "no:cacheprovider", "test_planted.py"], plugins=[kept])
    rounds.append(kept)
first, second = rounds
print("CHANGED", len(first.ids - second.ids), "FAILED", len(first.failed), len(first.ids))
print("SAME", first.ids - second.ids == first.failed, second.ids - first.ids == second.failed)
"""


@pytest.mark.parametrize(
    ("ids", "changed"),
    [
        (", ids=str", 2),
        (", ids=['two', 'line']", 0),
        (", ids=['\\u00b2', 'line']", 1),
        (", ids=None", 2),
        ("", 0),
    ],
    ids=["a function", "a plain list", "a list with a sign", "ids=None", "no ids"],
)
def test_exactly_the_tests_whose_id_a_second_collection_changes_fail(
    tmp_path: Path, ids: str, changed: int
) -> None:
    run = _planted(tmp_path, f"'v', ['\\u00b2', 'a\\n']{ids}")
    assert f"CHANGED {changed} FAILED {changed} 2\nSAME True True" in run.stdout, (
        run.stdout + run.stderr
    )


@pytest.mark.parametrize(
    ("ids", "failed"), [("", 1), (", ids=['short', 'long']", 0)], ids=["no ids", "plain ids"]
)
def test_a_test_with_a_long_float_in_its_name_fails_by_itself(
    tmp_path: Path, ids: str, failed: int
) -> None:
    """No other test takes part, so the fault cannot hide in another part of the suite."""
    run = _planted(tmp_path, f"'v', [0.5, 0.99999999999982]{ids}")
    assert f"CHANGED 0 FAILED {failed} 2" in run.stdout, run.stdout + run.stderr
    assert ("test_planted[0.99999999999982]" in run.stdout) == bool(failed)


def test_every_listed_literal_case_names_a_test_function_that_exists() -> None:
    root = _CONFTEST.parents[1]
    missing = []
    for case in sorted(LITERAL_LONG_FLOATS):
        file, _, test = case.partition("::")
        text = (root / file).read_text(encoding="utf-8") if (root / file).is_file() else ""
        if not re.search(rf"^def {re.escape(test)}\(", text, re.MULTILINE):
            missing.append(case)
    assert missing == [], f"stale entries in _LITERAL_CASES: {missing}"
