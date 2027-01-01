"""The version and every release tag belong to the series that leads to 2.1.0.

`tests/test_package.py` holds the installed package to a normalised version of this series; a
development or post release passes there. Here the form itself is checked, of the version in
`pyproject.toml` and of the release tags: ``2.0.0aN``, ``2.1.0bN``, ``2.1.0rcN`` or ``2.1.0``. The
semver spelling that `rrt` writes (``2.0.0-alpha.1``) is read as its PEP 440 form. A
clone without tags has nothing to check; the planted tags show what is refused.
"""

import re
import subprocess
import tomllib
from collections.abc import Iterable
from pathlib import Path
from typing import Final

import pytest
from hypothesis import given
from hypothesis import strategies as st
from packaging.version import InvalidVersion, Version

import spectrafit

REPO: Final = Path(__file__).resolve().parents[1]
SERIES: Final = re.compile(r"2\.0\.0a(?:0|[1-9][0-9]*)|2\.1\.0(?:(?:b|rc)(?:0|[1-9][0-9]*))?")
"""The four forms a version of the series may have."""
RELEASE_TAG: Final = re.compile(r"[vV]?(?P<version>[0-9].*)")
"""A tag that names a version; a tag such as ``archive/b10`` names none."""


def in_series(version: str) -> bool:
    """Tell whether a version is one of the four forms.

    Args:
        version (str): The version in any spelling PEP 440 reads.

    Returns:
        bool: True for an alpha of 2.0.0, a beta or candidate of 2.1.0, or 2.1.0 itself.
    """
    try:
        return SERIES.fullmatch(str(Version(version))) is not None
    except InvalidVersion:
        return False


def foreign_release_tags(tags: Iterable[str]) -> list[str]:
    """List the release tags that are not of the series.

    Args:
        tags (Iterable[str]): Every tag of the repository.

    Returns:
        list[str]: Those that name another version, or none that PEP 440 reads.
    """
    named = ((tag, RELEASE_TAG.fullmatch(tag)) for tag in tags)
    return [tag for tag, match in named if match is not None and not in_series(match["version"])]


def test_the_version_in_pyproject_is_of_the_series() -> None:
    document = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    version = document["project"]["version"]
    assert in_series(version)
    assert str(Version(version)) == spectrafit.__version__


@pytest.mark.structural
def test_every_release_tag_is_of_the_series() -> None:
    listed = subprocess.run(
        ["git", "tag", "--list"],  # noqa: S607  # the git of the machine, as in the other repository tests
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    assert foreign_release_tags(listed.stdout.splitlines()) == []


@pytest.mark.parametrize(
    ("version", "accepted"),
    [
        ("2.0.0a0", True),
        ("2.0.0a1", True),
        ("2.0.0-alpha.1", True),
        ("2.1.0b12", True),
        ("2.1.0rc1", True),
        ("2.1.0", True),
        ("2.0.0", False),
        ("2.0.0b12", False),
        ("2.0.0rc1", False),
        ("2.1.0a1", False),
        ("2.1.0b1.dev3", False),
        ("2.0.0.dev1", False),
        ("2.0.0a1.dev3", False),
        ("2.0.0.post1", False),
        ("2.0.0a1+local", False),
        ("1!2.0.0", False),
        ("2.0", False),
        ("2.0.1", False),
        ("2.0.1a1", False),
        ("1.5.2", False),
        ("2.1", False),
        ("2.1.1", False),
        ("next", False),
    ],
)
def test_only_the_four_forms_are_accepted(version: str, *, accepted: bool) -> None:
    assert in_series(version) is accepted


def test_a_planted_tag_of_another_form_is_named() -> None:
    tags = ["archive/b10", "v2.0.0a1", "2.1.0", "v2.1.0-rc.1", "v2.0.0.dev1", "v1.5.2", "v2-final"]
    tags += ["v2.0.0", "V2.1rc1", "V2rc1", "V2.1.0rc1+local", "V2.1.0rc1.post1"]
    assert foreign_release_tags(tags) == [
        "v2.0.0.dev1",
        "v1.5.2",
        "v2-final",
        "v2.0.0",
        "V2.1rc1",
        "V2rc1",
        "V2.1.0rc1+local",
        "V2.1.0rc1.post1",
    ]


@given(
    phase=st.sampled_from(["2.0.0a", "2.1.0b", "2.1.0rc"]),
    number=st.integers(min_value=0),
    suffix=st.sampled_from(["", ".post0", ".dev0", "+x"]),
)
def test_every_number_of_a_phase_is_accepted_and_no_suffix(
    phase: str, number: int, suffix: str
) -> None:
    assert in_series(f"{phase}{number}{suffix}") is (suffix == "")
