"""Statements the user documentation must make, and its examples, which all run.

The statements are about the Longhand page and the end of version 1. Every ``python`` and ``bash``
block of a page below ``docs/`` runs, page by page in order, in one empty folder per page; a
``bash`` block holds ``sf`` commands only, one per line, split into words with the quoting of a
POSIX shell, and no other fence language is allowed there. Of ``README.md`` the ``python`` blocks
run; its ``bash`` block installs from a checkout and is left out.

The Longhand page is the purpose README of `spectrafit.report.longhand`: it
names marimo as the recommended reactive notebook and calls a Longhand export a linear script.
"""

import re
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Final

import pytest

import spectrafit.report.longhand as longhand_package

pytestmark = pytest.mark.structural

REPO: Final = Path(__file__).resolve().parents[1]
DOCS: Final = REPO / "docs"
START_PAGES: Final = (REPO / "README.md", DOCS / "index.md")
FENCE: Final = re.compile(r"^```(\S*)\n(.*?)^```$", re.MULTILINE | re.DOTALL)
LINK: Final = re.compile(r"\]\(([^)#:]+)\)")

PAGE = Path(longhand_package.__file__).parent / "README.md"


def _text(page: Path = PAGE) -> str:
    return " ".join(page.read_text(encoding="utf-8").split())


def test_the_longhand_page_names_marimo_as_the_recommended_reactive_notebook() -> None:
    assert "marimo is the recommended tool" in _text()
    assert "For a reactive notebook" in _text()


def test_the_longhand_page_calls_the_export_a_linear_script() -> None:
    assert "A Longhand export is a linear script" in _text()


@pytest.mark.parametrize("page", START_PAGES, ids=("readme", "docs-start"))
@pytest.mark.parametrize(
    "statement",
    [
        "SpectraFit 1 is at its end of life: 1.5.3 is its last planned release.",
        "`pip install spectrafit` installs it until 2.1.0 is out.",
        "SpectraFit 2 has no v1 to v2 migration.",
    ],
)
def test_the_start_pages_say_v1_is_at_its_end_without_migration(page: Path, statement: str) -> None:
    assert statement in _text(page)


@pytest.mark.parametrize(
    "statement",
    [
        "From 2.1.0b1, the first beta, on these names are fixed:",
        "Before 2.1.0b1 every name and every stored format may still change.",
        "A project may need the version that made it",
    ],
)
def test_the_readme_says_what_an_alpha_does_not_promise(statement: str) -> None:
    assert statement in _text(REPO / "README.md")


def test_the_readme_names_the_version_of_the_project() -> None:
    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    version = pyproject["project"]["version"]
    assert f"This is an alpha version ({version})." in _text(REPO / "README.md")


def test_the_readme_shows_how_an_alpha_is_asked_for() -> None:
    """The line names the version; a plain install stays at version 1."""
    text = _text(REPO / "README.md")
    assert 'pip install "SpectraFit==2.0.0a1"' in text
    assert "Without the version number pip installs version 1" in text


def _blocks(page: Path) -> list[tuple[str, str]]:
    """List the fenced blocks of a page.

    Args:
        page (Path): A Markdown page.

    Returns:
        list[tuple[str, str]]: The language and body of each block, in order.
    """
    return [(m.group(1), m.group(2)) for m in FENCE.finditer(page.read_text(encoding="utf-8"))]


def _run_commands(block: str, folder: Path) -> None:
    """Run each ``sf`` line of a block as its own process in a folder; each must exit 0.

    Args:
        block (str): The block's lines.
        folder (Path): The working folder.
    """
    for line in block.splitlines():
        words = shlex.split(line)
        assert words[0] == "sf", line
        done = subprocess.run(  # noqa: S603  # the documentation's own sf line, no shell
            [sys.executable, "-m", "spectrafit", *words[1:]],
            cwd=folder,
            capture_output=True,
            text=True,
            check=False,
        )
        assert done.returncode == 0, f"{line}: {done.stderr}"


def _run_page(page: Path, languages: tuple[str, ...]) -> int:
    """Run the blocks of the given languages in order, Python blocks in one namespace.

    Args:
        page (Path): A Markdown page.
        languages (tuple[str, ...]): The fence languages to run.

    Returns:
        int: The number of blocks run.
    """
    namespace: dict[str, object] = {"__name__": "__main__"}
    ran = 0
    for language, body in _blocks(page):
        if language not in languages:
            continue
        ran += 1
        if language == "python":
            exec(compile(body, page.name, "exec"), namespace)  # noqa: S102  # the page's own example
        else:
            _run_commands(body, Path.cwd())
    return ran


@pytest.mark.parametrize(
    "page", sorted(DOCS.rglob("*.md")), ids=lambda page: page.relative_to(DOCS).as_posix()
)
def test_every_example_of_a_documentation_page_runs(
    page: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    languages = [language for language, _ in _blocks(page)]
    assert set(languages) <= {"python", "bash"}
    assert _run_page(page, ("python", "bash")) == len(languages)
    fences = page.read_text(encoding="utf-8").count("```")
    assert fences == 2 * len(languages)


def test_the_python_examples_of_the_readme_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The example prints nothing; tests/test_readme_examples.py compares the files it leaves."""
    monkeypatch.chdir(tmp_path)
    assert _run_page(REPO / "README.md", ("python",)) > 0
    assert capsys.readouterr().out == ""
    assert (tmp_path / "report" / "report.html").is_file()


def test_a_quoted_argument_of_a_bash_line_arrives_as_one_word(tmp_path: Path) -> None:
    """A line runs as a shell reads it, so a JSON argument with blanks can be shown."""
    _run_commands("sf config show --set 'report.author=Ada Lovelace'", tmp_path)


def test_every_link_of_a_documentation_page_leads_to_a_file() -> None:
    pages = [REPO / "README.md", *DOCS.rglob("*.md")]
    links = [(page, link) for page in pages for link in LINK.findall(_text(page))]
    assert links
    assert [link for page, link in links if not (page.parent / link).exists()] == []
