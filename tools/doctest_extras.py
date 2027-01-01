"""Skip the docstring examples of a module whose optional extra is missing.

`poe doctest` collects every module of ``src/spectrafit`` with ``--doctest-modules``, and the
doctest collector imports each module to find its examples. A module that imports an optional
extra at module level fails that import when the extra is not installed. This pytest plugin
(loaded with ``-p tools.doctest_extras``) replaces such a module by one collector that skips with
the reason from `EXTRA_MODULES`, and only while the extra is missing. Every other import error
stays a collection error: there is no blanket ``--doctest-ignore-import-errors``.

The plugin lives in ``tools/``, outside the wheel: the wheel takes every ``.py`` file of the
package, so a ``src/spectrafit/conftest.py`` would ship, and ``rrt arch`` admits only the
``top_level_files`` there. fastmcp is a runtime dependency, not an extra, and has no row.
"""

import importlib.util
from collections.abc import Generator, Mapping
from pathlib import Path
from typing import Final, NoReturn, override

import pytest
from pydantic import BaseModel, ConfigDict


class ExtraNeed(BaseModel):
    """The optional extra a source module imports at module level.

    Attributes:
        module (str): The top-level import name that must be importable, e.g. ``pdfminer``.
        extra (str): The name of the extra in ``[project.optional-dependencies]``.
        reason (str): What the module uses the extra for; part of the skip message.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    module: str
    extra: str
    reason: str


EXTRA_MODULES: Final[Mapping[str, ExtraNeed]] = {
    "src/spectrafit/reading/_pdf_guard.py": ExtraNeed(
        module="pdfminer",
        extra="pdf",
        reason="the bounded PDF parser imports pdfminer.six at module level",
    ),
}
"""Repository-relative POSIX path of a source module to the extra it imports at module level.

tests/test_doctest_extras.py pins that every row names an existing file that imports its module
at the top level; a module whose extra is imported inside functions needs no row."""


def installed(module: str) -> bool:
    """Return whether a top-level module can be imported without importing it.

    Args:
        module (str): A top-level import name.

    Returns:
        bool: ``True`` when the import system finds a spec for it.
    """
    return importlib.util.find_spec(module) is not None


def skip_reason(path: Path, root: Path) -> str | None:
    """Return why the examples of a file are skipped, or ``None`` when they run.

    Args:
        path (Path): The collected file.
        root (Path): The pytest root directory the keys of `EXTRA_MODULES` are relative to.

    Returns:
        str | None: The skip message, which starts with the relative path (pytest reports a
        collection skip at the line that raised it), when the file has a row and its module is
        not installed; ``None`` for a file without a row, a file outside ``root``, or an
        installed extra.
    """
    if not path.is_relative_to(root):
        return None
    relative = path.relative_to(root).as_posix()
    need = EXTRA_MODULES.get(relative)
    if need is None or installed(need.module):
        return None
    return (
        f"{relative} needs the '{need.extra}' extra ({need.module} is not installed): {need.reason}"
    )


class ExtraMissing(pytest.File):
    """A source file collected as one skip because its optional extra is missing.

    Attributes:
        reason (str): The skip message from `skip_reason`, set by `pytest_collect_file`.
    """

    reason: str = ""

    @override
    def collect(self) -> NoReturn:
        """Skip the file with its reason; pytest reports a skipped collector, not an error."""
        pytest.skip(self.reason)


@pytest.hookimpl(wrapper=True)
def pytest_collect_file(
    file_path: Path, parent: pytest.Collector
) -> Generator[None, list[pytest.Collector | None], list[pytest.Collector | None]]:
    """Replace the collectors of a file whose optional extra is missing by one skip.

    Args:
        file_path (Path): The file pytest offers for collection.
        parent (pytest.Collector): Its parent node.

    Yields:
        None: Once, while the other plugins (the doctest collector) build their collectors.

    Returns:
        Generator[None, list[pytest.Collector | None], list[pytest.Collector | None]]: The
        wrapper; its value is the other plugins' collectors unchanged, or one `ExtraMissing`
        when `skip_reason` names a reason.
    """
    collected = yield
    reason = skip_reason(file_path, parent.config.rootpath)
    if reason is None:
        return collected
    skipped = ExtraMissing.from_parent(parent, path=file_path)
    skipped.reason = reason
    return [skipped]
