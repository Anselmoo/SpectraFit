"""The test files dealt to parts: every file once, and no part much heavier than another."""

from pathlib import Path
from typing import Final

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tools.suite_parts import main, split, weights

pytestmark = [pytest.mark.terminal_output]

REPO: Final = Path(__file__).resolve().parents[1]
SIZES: Final = st.dictionaries(st.text("abcdef/", min_size=1), st.integers(0, 2000), max_size=40)


@given(sizes=SIZES, count=st.integers(1, 12))
def test_the_parts_together_hold_every_file_once(sizes: dict[str, int], count: int) -> None:
    parts = split(sizes, count)
    assert len(parts) == count
    assert sorted(name for part in parts for name in part) == sorted(sizes)


@given(sizes=SIZES, count=st.integers(1, 12))
def test_no_part_is_heavier_than_another_by_more_than_one_file(
    sizes: dict[str, int], count: int
) -> None:
    loads = [sum(sizes[name] for name in part) for part in split(sizes, count)]
    assert max(loads) - min(loads) <= max(sizes.values(), default=0)


@given(sizes=SIZES, count=st.integers(1, 12))
def test_the_order_of_the_files_does_not_matter(sizes: dict[str, int], count: int) -> None:
    assert split(dict(reversed(sizes.items())), count) == split(sizes, count)


def test_the_heaviest_file_is_dealt_first() -> None:
    assert split({"a": 1, "b": 2, "c": 3, "d": 4}, 2) == (("a", "d"), ("b", "c"))


def test_files_without_a_line_are_spread_too() -> None:
    assert split({"a": 0, "b": 0, "c": 0}, 3) == (("a",), ("b",), ("c",))


def _tests(folder: Path, files: dict[str, bytes]) -> Path:
    for name, text in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text)
    return folder


def test_only_test_files_count_and_the_ends_of_the_lines_do_not(tmp_path: Path) -> None:
    files = {
        "test_b.py": b"1\r\n2\r\n",
        "sub/test_a.py": b"1\n2\n",
        "conftest.py": b"1\n",
        "test_c.txt": b"1\n",
    }
    folder = _tests(tmp_path, files)
    root = folder.as_posix()
    assert weights(folder) == {f"{root}/sub/test_a.py": 2, f"{root}/test_b.py": 2}


def test_the_command_prints_each_file_in_one_part(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = _tests(tmp_path, {f"test_{n}.py": b"\n" * n for n in range(1, 4)})
    said: list[str] = []
    for part in ("1", "2", "3"):
        assert main(["3", part, "--tests", str(folder)]) == 0
        said += capsys.readouterr().out.split()
    assert sorted(said) == [f"{folder.as_posix()}/test_{n}.py" for n in range(1, 4)]


@pytest.mark.parametrize(
    ("count", "part"), [("3", "0"), ("3", "4"), ("0", "1"), ("0", "0"), ("4", "4"), ("4", "1")]
)
def test_a_part_without_files_is_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], count: str, part: str
) -> None:
    """An empty list would make pytest run the whole suite."""
    folder = _tests(tmp_path, {f"test_{n}.py": b"" for n in range(3)})
    assert main([count, part, "--tests", str(folder)]) == 2
    shown = capsys.readouterr()
    assert shown.out == ""
    assert shown.err != ""


@pytest.mark.structural
def test_the_files_of_this_repository_are_dealt_completely() -> None:
    sizes = weights(REPO / "tests")
    parts = split(sizes, 8)
    files = {path.as_posix() for path in (REPO / "tests").rglob("test_*.py")}
    assert {name for part in parts for name in part} == files
    assert sum(len(part) for part in parts) == len(files)
