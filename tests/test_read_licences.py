"""Dependency-licence check: no GPL or AGPL package is a required dependency.

The check reads the installed metadata of SpectraFit and of every package it requires,
transitively, with the environment markers and requested extras evaluated.
"""

import re
import tomllib
from collections.abc import Callable
from importlib.metadata import (
    Distribution,
    PackageMetadata,
    PackageNotFoundError,
    PathDistribution,
    distribution,
)
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from pydantic import BaseModel, Field

GPL_TOKEN = re.compile(r"(?<![A-Za-z])A?GPL(?:v?[0-9]|[-\s]|$)", re.IGNORECASE)
GPL_PHRASE = re.compile(r"GNU\s+(?:Affero\s+)?General\s+Public\s+License", re.IGNORECASE)
LESSER = re.compile(r"Lesser|Library\s+General|LGPL", re.IGNORECASE)

ACCEPTED_DUAL_LICENCES: dict[str, str] = {"matplotlib": "FTL OR GPL-2.0-or-later"}
"""Named exceptions: package -> the one dual-licence notice SpectraFit takes the non-GPL branch of.

matplotlib is PSF-licensed; its legacy License field carries the notices of bundled code, and
the bundled FreeType is "FTL OR GPL-2.0-or-later". SpectraFit uses the FTL branch.
"""

SPDX_GPL_ID = re.compile(r"(?<![A-Za-z])A?GPL-[0-9]", re.IGNORECASE)
"""An SPDX GPL or AGPL identifier such as GPL-3.0-only; prose such as "the GPL" does not match."""

KNOWN_COPYLEFT_TOOLS: dict[str, str] = {"pymupdf": "AGPL-3.0"}
"""Digitizing tools known to be GPL or AGPL licensed, by canonical name -> licence.

The list covers a tool that is not installed, so
the check can judge a pyproject that declares it without its metadata.
"""

type Node = tuple[str, frozenset[str]]


def gpl_text(text: str) -> bool:
    """Tell whether a licence string names the GPL or the AGPL, but not only the LGPL.

    Args:
        text (str): An SPDX expression, a classifier or a legacy licence field.

    Returns:
        bool: True for ``GPL-3.0-only``, ``AGPL-3.0-or-later`` or the GNU (Affero) General
            Public License; False for ``LGPL-*``, the GNU Lesser or Library licences and any
            other licence.
    """
    if GPL_TOKEN.search(text):
        return True
    return bool(GPL_PHRASE.search(text)) and not LESSER.search(text)


def gpl_licensed(metadata: PackageMetadata) -> bool:
    """Tell whether a package's metadata declares a GPL or AGPL licence.

    Reads the ``License-Expression`` field, the legacy ``License`` field and every ``License ::``
    classifier. A compound expression with one GPL term counts as GPL (``MIT OR GPL-3.0`` is
    reported, so a person looks at it).

    Args:
        metadata (PackageMetadata): The package's core metadata.

    Returns:
        bool: True if any of the three names the GPL or AGPL.
    """
    fields = [metadata.get("License-Expression") or "", metadata.get("License") or ""]
    classifiers = [
        text for text in metadata.get_all("Classifier") or [] if text.startswith("License ::")
    ]
    return any(gpl_text(text) for text in (*fields, *classifiers))


def accepted_dual_licence(name: str, metadata: PackageMetadata) -> bool:
    """Tell whether a flagged package is a named exception whose only GPL term is its notice.

    The package must be named in ``ACCEPTED_DUAL_LICENCES``, its legacy ``License`` field must
    contain the accepted notice, and once that notice is removed no SPDX GPL or AGPL identifier
    may remain there; ``License-Expression`` and the ``License ::`` classifiers must not name
    the GPL at all. Any other GPL term makes the package fail again.

    Args:
        name (str): The canonical package name.
        metadata (PackageMetadata): The package's core metadata.

    Returns:
        bool: True only for the accepted dual licence of a named package.
    """
    notice = ACCEPTED_DUAL_LICENCES.get(name)
    text = metadata.get("License") or ""
    if notice is None or notice not in text:
        return False
    if SPDX_GPL_ID.search(text.replace(notice, "")):
        return False
    classifiers = [
        item for item in metadata.get_all("Classifier") or [] if item.startswith("License ::")
    ]
    others = (metadata.get("License-Expression") or "", *classifiers)
    return not any(gpl_text(item) for item in others)


def fake_dist(directory: Path, name: str, *lines: str) -> PathDistribution:
    """Write a package's METADATA file and read it back as an installed distribution.

    Args:
        directory (Path): A temporary directory.
        name (str): The package name.
        *lines (str): Header lines such as ``License-Expression: MIT``.

    Returns:
        PathDistribution: The fake distribution.
    """
    dist_info = directory / f"{name}-1.0.dist-info"
    dist_info.mkdir()
    header = ["Metadata-Version: 2.4", f"Name: {name}", "Version: 1.0", *lines]
    (dist_info / "METADATA").write_text("\n".join(header) + "\n", encoding="utf-8")
    return PathDistribution(dist_info)


def fake_metadata(directory: Path, *lines: str) -> PackageMetadata:
    """Return the metadata of a fake package with the given header lines.

    Args:
        directory (Path): A temporary directory.
        *lines (str): Header lines such as ``License-Expression: MIT``.

    Returns:
        PackageMetadata: The metadata.
    """
    return fake_dist(directory, "fake", *lines).metadata


@pytest.mark.parametrize(
    "lines",
    [
        ("License-Expression: GPL-3.0-only",),
        ("License-Expression: AGPL-3.0-or-later",),
        ("License-Expression: MIT AND GPL-2.0-or-later",),
        ("Classifier: License :: OSI Approved :: GNU General Public License v3 (GPLv3)",),
        ("Classifier: License :: OSI Approved :: GNU Affero General Public License v3",),
        ("License: GPLv2",),
        ("License: GNU General Public License, version 3",),
    ],
)
def test_gpl_and_agpl_are_found(tmp_path: Path, lines: tuple[str, ...]) -> None:
    """Planted GPL and AGPL declarations are flagged, in all three places."""
    assert gpl_licensed(fake_metadata(tmp_path, *lines))


@pytest.mark.parametrize(
    "lines",
    [
        ("License-Expression: LGPL-3.0-or-later",),
        ("License-Expression: MIT",),
        ("License-Expression: BSD-3-Clause",),
        ("License-Expression: Apache-2.0 OR MPL-2.0",),
        ("Classifier: License :: OSI Approved :: GNU Lesser General Public License v3 (LGPLv3)",),
        ("Classifier: License :: OSI Approved :: BSD License",),
        ("Classifier: License :: OSI Approved :: GNU Library or Lesser General Public (LGPL)",),
        ("License: LGPLv2.1+",),
        ("License: GNU Lesser General Public License, see the GNU General Public License",),
        ("License: MIT",),
        (),
    ],
)
def test_other_licences_pass(tmp_path: Path, lines: tuple[str, ...]) -> None:
    """LGPL, permissive licences and no declaration are not flagged."""
    assert not gpl_licensed(fake_metadata(tmp_path, *lines))


def required_nodes(
    root: Node,
    missing: list[str],
    lookup: Callable[[str], Distribution] = distribution,
) -> dict[str, Distribution]:
    """Walk the required dependencies of a package, transitively, with extras.

    Args:
        root (Node): Canonical name and requested extras of the starting package.
        missing (list[str]): Filled with the names of required packages that are not installed.
        lookup (Callable[[str], Distribution]): Finds an installed distribution by name; raises
            `PackageNotFoundError` if there is none.

    Returns:
        dict[str, Distribution]: Installed distribution of each package reached, by canonical
            name; the starting package included.
    """
    seen: set[Node] = set()
    found: dict[str, Distribution] = {}
    queue = [root]
    while queue:
        name, extras = queue.pop()
        if (name, extras) in seen:
            continue
        seen.add((name, extras))
        try:
            dist = lookup(name)
        except PackageNotFoundError:
            missing.append(name)
            continue
        found[name] = dist
        environments = [{"extra": extra} for extra in ("", *sorted(extras))]
        for text in dist.requires or []:
            requirement = Requirement(text)
            marker = requirement.marker
            if marker is None or any(marker.evaluate(env) for env in environments):
                queue.append((canonicalize_name(requirement.name), frozenset(requirement.extras)))
    return found


def test_the_walk_reaches_the_dependencies() -> None:
    """The walk finds SpectraFit's direct and transitive requirements, all installed."""
    missing: list[str] = []
    found = required_nodes((canonicalize_name("spectrafit"), frozenset()), missing)
    assert missing == []
    assert {"spectrafit", "numpy", "pydantic", "pydantic-core"} <= set(found)
    assert len(found) > 20


def test_the_walk_follows_requested_extras(tmp_path: Path) -> None:
    """A requirement under an extra is walked only through a requirement that asks for it."""
    dists = {
        "app": fake_dist(tmp_path, "app", "Requires-Dist: lib", "Requires-Dist: plain-dep"),
        "lib": fake_dist(
            tmp_path,
            "lib",
            "Provides-Extra: more",
            'Requires-Dist: gpl-extra; extra == "more"',
            'Requires-Dist: never; sys_platform == "no-such-platform"',
        ),
        "plain-dep": fake_dist(tmp_path, "plain-dep", "Requires-Dist: lib[more]"),
        "gpl-extra": fake_dist(tmp_path, "gpl-extra", "License-Expression: GPL-3.0-only"),
    }

    def lookup(name: str) -> Distribution:
        if name not in dists:
            raise PackageNotFoundError(name)
        return dists[name]

    missing: list[str] = []
    found = required_nodes(("app", frozenset()), missing, lookup)
    assert missing == []
    assert set(found) == {"app", "lib", "plain-dep", "gpl-extra"}
    assert [name for name, dist in found.items() if gpl_licensed(dist.metadata)] == ["gpl-extra"]


def test_a_required_package_that_is_not_installed_is_reported(tmp_path: Path) -> None:
    """A missing requirement is listed instead of being skipped."""
    dists = {"app": fake_dist(tmp_path, "app", "Requires-Dist: absent")}

    def lookup(name: str) -> Distribution:
        if name not in dists:
            raise PackageNotFoundError(name)
        return dists[name]

    missing: list[str] = []
    required_nodes(("app", frozenset()), missing, lookup)
    assert missing == ["absent"]


def test_no_required_dependency_is_gpl_or_agpl() -> None:
    """No package SpectraFit requires, directly or transitively, is GPL or AGPL licensed."""
    missing: list[str] = []
    found = required_nodes((canonicalize_name("spectrafit"), frozenset()), missing)
    assert missing == []
    flagged = sorted(
        name
        for name, dist in found.items()
        if gpl_licensed(dist.metadata) and not accepted_dual_licence(name, dist.metadata)
    )
    assert flagged == []


def test_every_accepted_dual_licence_is_still_flagged_for_its_reason() -> None:
    """Each exception is required, still flagged, and accepted only through its own notice."""
    missing: list[str] = []
    found = required_nodes((canonicalize_name("spectrafit"), frozenset()), missing)
    for name, notice in ACCEPTED_DUAL_LICENCES.items():
        metadata = found[name].metadata
        assert gpl_licensed(metadata)
        assert notice in (metadata.get("License") or "")
        assert accepted_dual_licence(name, metadata)


@pytest.mark.parametrize(
    "lines",
    [
        ("License-Expression: GPL-3.0-only", "License: FTL OR GPL-2.0-or-later"),
        ("License: FTL OR GPL-2.0-or-later\n License: AGPL-3.0-or-later",),
        (
            "Classifier: License :: OSI Approved :: GNU General Public License v3 (GPLv3)",
            "License: FTL OR GPL-2.0-or-later",
        ),
        ("License: GPL-3.0-only",),
    ],
)
def test_matplotlib_with_another_gpl_term_is_not_accepted(
    tmp_path: Path, lines: tuple[str, ...]
) -> None:
    """The exception covers the FreeType notice only; any other GPL or AGPL term fails."""
    dist = fake_dist(tmp_path, "matplotlib", *lines)
    assert gpl_licensed(dist.metadata)
    assert not accepted_dual_licence("matplotlib", dist.metadata)


def test_matplotlib_with_only_the_freetype_notice_is_accepted(tmp_path: Path) -> None:
    """The bundled FreeType notice beside permissive notices is the accepted case."""
    dist = fake_dist(
        tmp_path,
        "matplotlib",
        "License: MIT\n License: FTL OR GPL-2.0-or-later\n compatible with the GPL, not GPLv2",
        "Classifier: License :: OSI Approved :: Python Software Foundation License",
    )
    assert gpl_licensed(dist.metadata)
    assert accepted_dual_licence("matplotlib", dist.metadata)
    assert not accepted_dual_licence("other-package", dist.metadata)


class ProjectTable(BaseModel):
    """The two dependency lists of a ``[project]`` table; other keys are ignored."""

    dependencies: list[str] = []
    optional_dependencies: dict[str, list[str]] = Field(
        default_factory=dict, alias="optional-dependencies"
    )


def _declared_names(texts: list[str]) -> list[str]:
    """Return the canonical package names of a list of requirement strings, in order."""
    return [canonicalize_name(Requirement(text).name) for text in texts]


def copyleft_required(
    pyproject: str, lookup: Callable[[str], Distribution] = distribution
) -> tuple[list[str], list[str]]:
    """Sort the GPL or AGPL packages a pyproject declares into required and optional ones.

    A package is GPL or AGPL when ``KNOWN_COPYLEFT_TOOLS`` names it or its installed metadata
    declares that licence (``gpl_licensed``), unless it is an accepted dual licence. A required
    package that is neither installed nor in the known list has an unknown licence and is
    reported as required, so a person looks at it.

    Args:
        pyproject (str): The text of a ``pyproject.toml``.
        lookup (Callable[[str], Distribution]): Finds an installed distribution by name; raises
            `PackageNotFoundError` if there is none.

    Returns:
        tuple[list[str], list[str]]: The flagged names under ``[project] dependencies`` and,
            sorted and without repeats, under ``[project.optional-dependencies]``.
    """
    project = ProjectTable.model_validate(tomllib.loads(pyproject)["project"])

    def verdict(name: str) -> bool | None:
        if name in KNOWN_COPYLEFT_TOOLS:
            return True
        try:
            metadata = lookup(name).metadata
        except PackageNotFoundError:
            return None
        return gpl_licensed(metadata) and not accepted_dual_licence(name, metadata)

    required = [
        name for name in _declared_names(project.dependencies) if verdict(name) is not False
    ]
    optional = sorted(
        {
            name
            for texts in project.optional_dependencies.values()
            for name in _declared_names(texts)
            if verdict(name) is True
        }
    )
    return required, optional


def test_a_gpl_or_agpl_tool_appears_only_under_an_extra(tmp_path: Path) -> None:
    """No GPL or AGPL package is a required dependency of pyproject.toml; under an extra it may be.

    The planted cases show the check is not vacuous: PyMuPDF among the required dependencies is
    reported, the same tool under an extra is not.
    """
    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    required, _ = copyleft_required(pyproject)
    assert required == []

    gpl = fake_dist(tmp_path, "gpl-reader", "License-Expression: GPL-3.0-only")

    def lookup(name: str) -> Distribution:
        if name == "gpl-reader":
            return gpl
        return distribution(name)

    planted = '[project]\ndependencies = ["numpy", "PyMuPDF>=1.24", "gpl-reader"]\n'
    assert copyleft_required(planted, lookup) == (["pymupdf", "gpl-reader"], [])
    extra = (
        '[project]\ndependencies = ["numpy"]\n'
        '[project.optional-dependencies]\ndigitize = ["pymupdf>=1.24", "gpl-reader"]\n'
    )
    assert copyleft_required(extra, lookup) == ([], ["gpl-reader", "pymupdf"])


def test_a_required_package_of_unknown_licence_is_reported() -> None:
    """A required package that is neither installed nor known is reported, never passed."""

    def lookup(name: str) -> Distribution:
        raise PackageNotFoundError(name)

    pyproject = '[project]\ndependencies = ["not-installed-tool"]\n'
    assert copyleft_required(pyproject, lookup) == (["not-installed-tool"], [])
