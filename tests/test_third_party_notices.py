"""The notice file names every foreign part that the package ships, with its own licence text.

The expected texts come from the parts themselves: the licence files beside the fonts and the
notices that the bundler wrote into the script of the interactive figure.
"""

import re
import tomllib
from importlib.metadata import distribution
from pathlib import Path
from typing import Final

import pytest
from pydantic import BaseModel, ConfigDict, Field

from spectrafit.assess.series import rotation
from spectrafit.show import _widget_esm
from spectrafit.show.widget import widget_esm

REPO: Final = Path(__file__).resolve().parents[1]
FONTS: Final = REPO / "src" / "spectrafit" / "report" / "fonts"
NOTICES: Final = (REPO / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")


class _Project(BaseModel):
    """The licence keys of the project file.

    Attributes:
        license_files (tuple[str, ...]): The files that go into the metadata.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    license_files: tuple[str, ...] = Field(alias="license-files")


class _Pyproject(BaseModel):
    """The project file, reduced to its project table.

    Attributes:
        project (_Project): The project table.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    project: _Project


def _bundled() -> dict[str, tuple[str, str]]:
    """Split the notices of the script into one version and one licence text per package.

    Returns:
        dict[str, tuple[str, str]]: The version and the text by package name.
    """
    text = "\n".join(_widget_esm.LICENSES)
    parts = re.split(r"^(\S+) (\S+) \(ISC\)$", text, flags=re.MULTILINE)[1:]
    return {
        name: (version, licence.strip())
        for name, version, licence in zip(parts[::3], parts[1::3], parts[2::3], strict=True)
    }


def _section(title: str) -> str:
    """Give the part of the notice file below one heading, up to the next one.

    Args:
        title (str): The text of the heading.

    Returns:
        str: The lines below it.
    """
    _, _, below = NOTICES.partition(f"# {title}\n")
    assert below, title
    return re.sub(r"^##.*", "", below, count=1, flags=re.MULTILINE | re.DOTALL)


def test_every_package_of_the_script_has_its_version_and_licence_text() -> None:
    bundled = _bundled()
    assert tuple(bundled) == _widget_esm.BUNDLED_PACKAGES
    for name, (version, licence) in bundled.items():
        section = _section(name)
        assert f"- Version: {version}\n" in section, name
        assert f"- {licence.splitlines()[0]}\n" in section, name
        assert f"```text\n{licence}\n```" in section, name
        assert f"| {name} | {version} | ISC |" in NOTICES, name


@pytest.mark.structural
@pytest.mark.parametrize(
    ("title", "licence"),
    [
        ("IBM Plex Sans", "IBMPlexSans-LICENSE.txt"),
        ("JetBrains Mono", "JetBrainsMono-OFL.txt"),
    ],
)
def test_every_font_family_has_its_licence_text(title: str, licence: str) -> None:
    text = (FONTS / licence).read_text(encoding="utf-8").strip()
    section = _section(title)
    assert f"- {text.splitlines()[0]}\n" in section
    assert f"```text\n{text}\n```" in section
    for font in sorted(FONTS.glob(f"{licence.partition('-')[0]}-*.woff2")):
        assert f"`{font.name}`" in section


def test_the_varimax_loop_has_the_licence_text_of_scikit_learn() -> None:
    files = distribution("scikit-learn").files or []
    copying = next(file for file in files if file.name == "COPYING")
    licence = copying.read_text(encoding="utf-8").partition("\n----\n")[0].strip()
    section = _section("scikit-learn")
    assert "Redistributions in binary form" in licence
    assert f"```text\n{licence}\n```" in section
    assert "THIRD_PARTY_NOTICES.md" in (rotation.__doc__ or "")


def test_the_subset_is_named_as_a_change() -> None:
    assert "are a subset of" in _section("JetBrains Mono")
    assert "Changes: none." in _section("IBM Plex Sans")


@pytest.mark.structural
def test_the_metadata_names_the_notice_file_and_every_font_licence() -> None:
    text = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    named = _Pyproject.model_validate(tomllib.loads(text)).project.license_files
    fonts = {path.relative_to(REPO).as_posix() for path in FONTS.glob("*.txt")}
    assert set(named) == {"LICENSE", "THIRD_PARTY_NOTICES.md", *fonts}


def test_the_script_holds_no_code_of_a_package_that_no_notice_names() -> None:
    """d3-array carries a copy of internmap, whose classes extend ``Map``; the bundler drops it."""
    code = widget_esm()
    assert "_intern" not in code
    assert "extends Map" not in code
