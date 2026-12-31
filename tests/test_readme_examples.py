"""The code examples of `README.md` run and show their real output.

Its ``python`` blocks run in one fresh interpreter, in order, in an empty folder. A ``text`` block
directly after one is the output that block must print, with ``...`` for a part left out (doctest's
ELLIPSIS); a block that prints and shows no output is wrong too. Another kind of block needs a
reason in `NOT_RUN`.
"""

import doctest
import hashlib
import re
import subprocess
import sys
from pathlib import Path
from typing import Final

import pytest
from pydantic import BaseModel, ConfigDict

REPO: Final = Path(__file__).resolve().parents[1]
NOT_RUN: Final = {
    "uv sync --locked --no-dev": (
        "installs the checkout, which CI does before every test job; tests/test_cli_startup.py "
        "runs `sf --help`"
    ),
    'pip install "SpectraFit==2.0.0a1"': (
        "names a version that is not published yet; tests/test_docs_statements.py holds the line"
    ),
    "uv run --no-dev --project <folder of the checkout> python first.py": (
        "starts the examples as one file; the tests run them as one script too"
    ),
    "sample.csv": (
        "the files the first steps leave; "
        "test_the_first_steps_leave_exactly_the_files_the_readme_shows compares them"
    ),
}
"""The first line of each block that is not run, with the reason."""

_FENCE: Final = re.compile(r"^ {0,3}```([^\n]*)\n(.*?)^ {0,3}```$", re.DOTALL | re.MULTILINE)
"""A fenced block; its language is the whole rest of its first line (``python x`` is refused)."""
_MARK: Final = "\x1e"


class Example(BaseModel):
    """One ``python`` block.

    Attributes:
        code (str): Its source.
        output (str | None): The ``text`` block directly after it, or None.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    code: str
    output: str | None


def examples(markdown: str) -> list[Example]:
    """Read the examples of a Markdown text.

    Args:
        markdown (str): The text.

    Returns:
        list[Example]: The ``python`` blocks in order.

    Raises:
        ValueError: A block of another kind has no reason in `NOT_RUN` and is no output.
    """
    found: list[Example] = []
    previous_end = -1
    for match in _FENCE.finditer(markdown):
        language, body = match.group(1), match.group(2)
        between = markdown[previous_end : match.start()]
        if language == "python":
            found.append(Example(code=body, output=None))
            previous_end = match.end()
        elif language == "text" and previous_end >= 0 and not between.strip():
            found[-1] = Example(code=found[-1].code, output=body)
            previous_end = -1
        elif body.partition("\n")[0] in NOT_RUN:
            previous_end = -1
        else:
            message = f"a {language or 'plain'} block is neither run nor listed in NOT_RUN"
            raise ValueError(message)
    return found


def wrong_outputs(markdown: str, folder: Path) -> list[int]:
    """Run the examples and name those whose output is not the one shown after them.

    An example that fails raises `subprocess.CalledProcessError`.

    Args:
        markdown (str): The text.
        folder (Path): The empty folder they run in.

    Returns:
        list[int]: The positions of the examples that print another output than the one shown, or
        print something and show nothing.
    """
    found = examples(markdown)
    script = "".join(f"{example.code}\nprint({_MARK!r}, end='')\n" for example in found)
    done = subprocess.run(  # noqa: S603  fixed argv, this interpreter
        [sys.executable, "-X", "utf8", "-c", script],
        cwd=folder,
        capture_output=True,
        encoding="utf-8",
        check=True,
    )
    printed = done.stdout.split(_MARK)
    matches = doctest.OutputChecker().check_output
    return [
        position
        for position, example in enumerate(found)
        if not matches(example.output or "", printed[position], doctest.ELLIPSIS)
    ]


def test_every_example_of_the_readme_runs_and_prints_what_it_shows(tmp_path: Path) -> None:
    text = (REPO / "README.md").read_text(encoding="utf-8")
    assert examples(text)
    assert wrong_outputs(text, tmp_path) == []


def _shown_files(markdown: str) -> set[str]:
    """Read the tree of files the README shows, without what it says of each.

    Args:
        markdown (str): The text.

    Returns:
        set[str]: Each file by its path, and each folder without files of its own.
    """
    (tree,) = (
        match.group(2)
        for match in _FENCE.finditer(markdown)
        if match.group(2).startswith("sample.csv\n")
    )
    shown: set[str] = set()
    folder = ""
    for line in tree.splitlines():
        name = line.split()[0]
        folder = folder if line.startswith("  ") else ""
        shown.add(folder + name)
        if name.endswith("/"):
            folder = name
    return shown


def _files_of(folder: Path) -> set[str]:
    """List what a person finds in a folder: the files, and the hidden project as one entry.

    Args:
        folder (Path): The folder.

    Returns:
        set[str]: In the form of `_shown_files`.
    """
    paths = [path.relative_to(folder) for path in folder.rglob("*")]
    return {
        f"{path.as_posix()}/" if (folder / path).is_dir() else path.as_posix()
        for path in paths
        if path.parts[0] != ".spectrafit" or len(path.parts) == 1
    }


def test_the_first_steps_leave_exactly_the_files_the_readme_shows(tmp_path: Path) -> None:
    text = (REPO / "README.md").read_text(encoding="utf-8")
    assert wrong_outputs(text, tmp_path) == []
    assert _files_of(tmp_path) == _shown_files(text)
    page = (tmp_path / "report" / "report.html").read_text(encoding="utf-8")
    assert "<h1>Fit of &#x27;counts&#x27; from sample.csv</h1>" in page
    assert '<img alt="Fit of 401 points' in page


def test_a_second_run_of_the_first_steps_needs_the_new_folder_name_the_readme_gives(
    tmp_path: Path,
) -> None:
    text = (REPO / "README.md").read_text(encoding="utf-8")
    assert wrong_outputs(text, tmp_path) == []
    first = (tmp_path / "report" / "report.json").read_bytes()
    other = text.replace("center=P(value=711.0)", "center=P(value=711.2)")
    assert other != text
    with pytest.raises(subprocess.CalledProcessError) as stopped:
        wrong_outputs(other, tmp_path)
    assert "choose another folder name, such as report-2" in stopped.value.stderr
    (again,) = re.findall(r"`(sf\.write_report\(folder=[^`]+)`", text)
    assert wrong_outputs(other.replace("sf.write_report(project=project)", again), tmp_path) == []
    assert (tmp_path / "report-2" / "report.html").is_file()
    assert (tmp_path / "report" / "report.json").read_bytes() == first


def test_the_check_the_readme_names_finds_a_changed_picture(tmp_path: Path) -> None:
    text = (REPO / "README.md").read_text(encoding="utf-8")
    assert "`sha256sum -c checksums.sha256`" in text
    assert wrong_outputs(text, tmp_path) == []
    folder = tmp_path / "report"
    listed = [line.split("  ") for line in (folder / "checksums.sha256").read_text().splitlines()]
    assert {name for _, name in listed} == {p.name for p in folder.iterdir()} - {"checksums.sha256"}
    (folder / "figure-1.png").write_bytes(b"another picture")
    digests = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}
    assert [name for digest, name in listed if digests[name] != digest] == ["figure-1.png"]


def test_the_readme_links_to_no_file_that_the_installed_package_lacks() -> None:
    """The README is the page of the package index, where a relative link leads nowhere."""
    text = (REPO / "README.md").read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)\s]+)\)", text)
    assert [link for link in links if not link.startswith("https://")] == []


@pytest.mark.parametrize(
    ("shown", "wrong"),
    [
        ("```text\n2\nend\n```\n", []),
        ("```text\n2\n...\n```\n", []),
        ("```text\n3\nend\n```\n", [1]),
        ("```text\n3\n...\n```\n", [1]),
        ("```text\n2\n```\n", [1]),
        ("", [1]),
    ],
    ids=["right", "shortened", "wrong", "shortened-wrong", "cut", "not-shown"],
)
def test_a_wrong_shown_output_is_found(tmp_path: Path, shown: str, wrong: list[int]) -> None:
    text = f"```python\nx = 1\n```\n\n```python\nprint(x + 1)\nprint('end')\n```\n\n{shown}"
    assert wrong_outputs(text, tmp_path) == wrong


@pytest.mark.parametrize(
    "text",
    ["```bash\nrm x\n```\n", "```text\nalone\n```\n", "```python title\nx = 1\n```\n"],
    ids=["command", "output", "info-string"],
)
def test_a_block_without_a_reason_is_refused(text: str) -> None:
    with pytest.raises(ValueError, match="neither run nor listed"):
        examples(text)
