"""Work out the version of a development state from the commit it is built from.

A state of the main branch carries the source mark when two things hold: its
committer is `RELEASE_COMMITTER`, and the last paragraph of its message has one
line ``Source-State: <64 hex digits>``, the SHA-256 digest of the list of its files with their
digests. Only the form of the line is checked here. Such a state goes to TestPyPI as
``<version>.dev<YYYYMMDDHHMMSS>``: the version of ``pyproject.toml``, which is always the next
release, and the time of the commit in UTC. The same commit always gives the same version.
The finished name has to pass `tools.release_names` for TestPyPI.

A state of a version that PyPI or TestPyPI knows already is refused: ``2.0.0a1.devN`` sorts before
``2.0.0a1``, so nobody would get it. The version of ``pyproject.toml`` has to be raised right after
a release. When an index cannot be asked, the run stops and nothing is guessed.

Only states of an alpha have a name today. From ``2.1.0b1`` on the version of ``pyproject.toml`` is
no alpha, so every state of it is refused until the rule for development names in
`tools.release_names` is widened; that has to happen before the version is raised to it.

A commit of another committer, or without that line, carries no source mark, so nothing is uploaded
and the run ends well. The line alone is not enough: the committer has to be the right one too. In a
commit of that committer, a line that is damaged or doubled is an error, never a silent "no".

Usage: ``python -m tools.dev_version [--pyproject FILE]`` inside the checkout. It prints lines for
``$GITHUB_OUTPUT``: ``upload=false``, or ``upload=true``, ``version=...`` and ``state=...``. The
sentence for a reader goes to standard error. It asks the two indexes over the network, but only for
a commit with the mark. Exit codes: 0 an answer, 2 an error or a refused version.
"""

import argparse
import re
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from pydantic import AwareDatetime, BaseModel, ConfigDict

from tools.index_state import INDEXES, TITLES, Ask, IndexStateError, ask_https, knows_version
from tools.release_names import DISTRIBUTION, ReleaseNameError, project_version, version_refusal

_LINE: Final = re.compile(r"Source-State: ([0-9a-f]{64})")

RELEASE_COMMITTER: Final[str] = "13209783+Anselmoo@users.noreply.github.com"
"""E-mail address of the committer of the mark. Empty: no commit carries it."""


class DevVersionError(Exception):
    """The commit or the version cannot be used; the text says why."""


class Commit(BaseModel):
    """The commit a state is built from.

    Attributes:
        time (AwareDatetime): When it was committed.
        committer (str): The e-mail address of its committer.
        marks (tuple[str, ...]): The lines ``Source-State: ...`` that git finds at the end of its
            message.
    """

    model_config = ConfigDict(frozen=True)

    time: AwareDatetime
    committer: str
    marks: tuple[str, ...]


def source_state(commit: Commit) -> str | None:
    """Read the digest from the source mark.

    Args:
        commit (Commit): The commit.

    Returns:
        str | None: The 64 hex digits; None when the commit carries no source mark.

    Raises:
        DevVersionError: If a commit of `RELEASE_COMMITTER` has such lines, but not exactly one
            well-formed one.
    """
    if not RELEASE_COMMITTER or commit.committer != RELEASE_COMMITTER or not commit.marks:
        return None
    found = _LINE.fullmatch(commit.marks[0])
    if len(commit.marks) != 1 or found is None:
        msg = "the commit needs exactly one line 'Source-State: <64 hex digits>' at its end"
        raise DevVersionError(msg)
    return str(found[1])


def dev_version(base: str, time: datetime) -> str:
    """Name the development state of a commit.

    Args:
        base (str): The version of the project, the next release.
        time (datetime): The time of the commit, with its time zone.

    Returns:
        str: The version, with the time in UTC.

    Raises:
        DevVersionError: If the name is not allowed on TestPyPI.
    """
    name = f"{base}.dev{time.astimezone(UTC):%Y%m%d%H%M%S}"
    problem = version_refusal(name, "testpypi")
    if problem is not None:
        raise DevVersionError(problem)
    return name


def refuse_released(base: str, ask: Ask) -> None:
    """Refuse a version that is no longer the next release.

    Args:
        base (str): The version of the project.
        ask (Ask): The connection to the indexes.

    Raises:
        DevVersionError: If PyPI or TestPyPI knows the version.
    """
    for index in INDEXES:
        if knows_version(index, DISTRIBUTION, base, ask):
            msg = (
                f"{base} is already on {TITLES[index]}. A development version of it would sort "
                "before that release, and nobody would get it: raise the version in "
                "pyproject.toml to the next one."
            )
            raise DevVersionError(msg)


def read_head(folder: Path, revision: str = "HEAD") -> Commit:
    """Read the checked out commit, or another one.

    Args:
        folder (Path): A folder of the checkout.
        revision (str): The commit.

    Returns:
        Commit: Its time, its committer and its marks.

    Raises:
        DevVersionError: If git cannot read it.
    """
    shape = "--format=%cI%n%ce%n%(trailers:key=Source-State)"
    done = subprocess.run(  # noqa: S603  # fixed arguments
        ["git", "-C", str(folder), "log", "-1", shape, "--end-of-options", revision],  # noqa: S607  # git from PATH
        capture_output=True,
        check=False,
    )
    if done.returncode != 0:
        msg = "git cannot read the commit"
        raise DevVersionError(msg)
    # Bytes, split at "\n" only: read as text, a carriage return in the address would become a new
    # line, and the rest of the address a mark.
    time, committer, *marks = done.stdout.decode("utf-8", errors="replace").split("\n")
    return Commit(
        time=datetime.fromisoformat(time),
        committer=committer,
        marks=tuple(line for line in marks if line),
    )


def main(argv: Sequence[str], ask: Ask = ask_https) -> int:
    """Print whether the checked out commit is uploaded, and as which version.

    Args:
        argv (Sequence[str]): The arguments; see the module docstring.
        ask (Ask): The connection to the indexes.

    Returns:
        int: 0 with an answer, 2 on an error.
    """
    parser = argparse.ArgumentParser(prog="python -m tools.dev_version", description=__doc__)
    parser.add_argument("--pyproject", type=Path, default=Path("pyproject.toml"))
    options = parser.parse_args(argv)
    try:
        commit = read_head(options.pyproject.resolve().parent)
        state = source_state(commit)
        if state is None:
            print("upload=false")
            print("this commit carries no source mark, so nothing is uploaded", file=sys.stderr)
            return 0
        base = project_version(options.pyproject)
        version = dev_version(base, commit.time)
        refuse_released(base, ask)
    except (DevVersionError, IndexStateError, ReleaseNameError) as error:
        print(error, file=sys.stderr)
        return 2
    print(f"upload=true\nversion={version}\nstate={state}")
    print(f"this commit carries the source mark: it goes to TestPyPI as {version}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
