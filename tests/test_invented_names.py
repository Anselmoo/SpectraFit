"""An invented person in a fixture does not carry the name of a real author of the package.

A note, a decision or a user made up for a test is example data. Under the first name of a package
author it reads as a statement of that person, and it travels with every copy of the fixture. The
name is taken from the package metadata, so this file does not repeat it.

Real authorship is not looked at: the licence, the metadata and the credit a docstring gives
are no fields of an invented person.
"""

import re
import tomllib
from pathlib import Path
from typing import Final

import pytest
from pydantic import BaseModel

pytestmark = [
    pytest.mark.structural,
]

ROOT: Final = Path(__file__).parents[1]
SCANNED: Final = ("tests", "src", "examples", "docs")
"""Folders whose text files are read, fuzz seeds and goldens with them."""

TEXT_SUFFIXES: Final = frozenset(
    {".csv", ".html", ".ipynb", ".json", ".jsonl", ".md", ".py", ".pyi", ".toml", ".txt", ".yml"}
)

PERSON_FIELDS: Final = ("author", "assignee", "name", "username", "who")
"""Fields that hold a person in a note, a decision, a verdict or a forge user."""


class _Author(BaseModel):
    """One package author.

    Attributes:
        name (str): The full name.
    """

    name: str


class _Project(BaseModel):
    """The project table of the metadata.

    Attributes:
        authors (tuple[_Author, ...]): Every package author.
    """

    authors: tuple[_Author, ...]


class _Metadata(BaseModel):
    """The part of ``pyproject.toml`` this file reads.

    Attributes:
        project (_Project): The project table.
    """

    project: _Project


def _first_names() -> tuple[str, ...]:
    """Return the first name of every package author.

    Returns:
        tuple[str, ...]: The first word of each author name in ``pyproject.toml``.
    """
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))
    authors = _Metadata.model_validate(metadata).project.authors
    return tuple(author.name.split()[0] for author in authors)


def _person_field(first_name: str) -> re.Pattern[str]:
    """Return the pattern of a person field that starts with a name.

    Args:
        first_name (str): The name, matched in any case and as a whole word.

    Returns:
        re.Pattern[str]: Matches ``author="x"``, ``"author":"x"``, its escaped form and
            ``who = "x"``.
    """
    fields = "|".join(PERSON_FIELDS)
    return re.compile(
        rf"""\b(?:{fields})\\?["']?\s*[=:]\s*\\?["']{re.escape(first_name)}\b""", re.IGNORECASE
    )


@pytest.mark.parametrize("name", _first_names())
def test_no_fixture_gives_an_invented_person_the_name_of_a_package_author(name: str) -> None:
    pattern = _person_field(name)
    files = [
        path
        for folder in SCANNED
        for path in sorted((ROOT / folder).rglob("*"))
        if path.suffix in TEXT_SUFFIXES and path.is_file()
    ]
    assert ROOT / "tests" / "golden" / "project" / "annotation.json" in files
    found = [
        f"{path.relative_to(ROOT)}:{number}"
        for path in files
        for number, line in enumerate(path.read_text("utf-8", errors="replace").splitlines(), 1)
        if pattern.search(line)
    ]
    assert found == []


@pytest.mark.parametrize(
    ("line", "found"),
    [
        ('author="ada"', True),
        ('{"author":"ada","text":"t"}', True),
        (r'"{\"author\": \"ada\"}"', True),
        ("who = 'Ada'", True),
        ('name="Ada Example"', True),
        ('author="adam"', False),
        ('author="a"', False),
        ('mode = "checked (Ada)"', False),
        ("the arithmetic Ada Example used", False),
    ],
)
def test_the_scan_finds_a_person_field_and_no_other_mention(line: str, *, found: bool) -> None:
    assert (_person_field("Ada").search(line) is not None) is found
