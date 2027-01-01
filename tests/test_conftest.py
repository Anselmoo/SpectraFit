"""What a mutmut session gets from tests/conftest.py.

Its own base temp directory, and a border there that git does not cross: the directory lies inside
the checkout, so without the border git in a test's temporary folder answers for the checkout, and
the test is green or red with the state of that.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

_PROBE = """\
from pathlib import Path


def test_probe(tmp_path: Path) -> None:
    under_session_root = tmp_path.is_relative_to(Path.cwd() / ".pytest-tmp")
    assert under_session_root is {expected}
"""


_GIT_PROBE = """\
import subprocess
from pathlib import Path


def ask(folder: Path) -> str:
    argv = ["git", "rev-parse", "--show-toplevel"]
    done = subprocess.run(argv, cwd=folder, capture_output=True, text=True, check=False)
    return done.stdout.strip()


def test_git_finds_a_planted_repository_and_not_the_checkout(tmp_path: Path) -> None:
    assert ask(Path.cwd()) == str(Path.cwd()), "the session runs in a checkout"
    assert ask(tmp_path) == ""
    subprocess.run(["git", "init", "-q", "planted"], cwd=tmp_path, check=True)
    below = tmp_path / "planted" / "below"
    below.mkdir()
    assert ask(below) == str(tmp_path / "planted")
"""


def _run_probe(
    tmp_path: Path, probe: str, *, under_mutmut: bool
) -> subprocess.CompletedProcess[str]:
    """Run a planted test in a pytest of its own, with the hooks of the real conftest.

    Args:
        tmp_path: The working directory of that session.
        probe: The source of the planted test module.
        under_mutmut: Whether the session is one of mutmut's.

    Returns:
        The finished process.
    """
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (tmp_path / "test_probe.py").write_text(probe, encoding="utf-8")
    env = {key: value for key, value in os.environ.items() if key != "MUTANT_UNDER_TEST"}
    env["PYTHONPATH"] = str(REPO)
    if under_mutmut:
        env["MUTANT_UNDER_TEST"] = "probe"
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "-p",
        "tests.conftest",
    ]
    return subprocess.run(  # noqa: S603  (fixed argv, no shell)
        [*command, "test_probe.py"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("under_mutmut", [True, False])
def test_session_temp_root_only_under_mutmut(tmp_path: Path, *, under_mutmut: bool) -> None:
    probe = _PROBE.format(expected=under_mutmut)
    result = _run_probe(tmp_path, probe, under_mutmut=under_mutmut)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / ".pytest-tmp").is_dir() is under_mutmut


def test_git_in_a_temporary_folder_of_a_mutmut_session_does_not_find_the_checkout(
    tmp_path: Path,
) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)  # noqa: S607  git from PATH
    result = _run_probe(tmp_path, _GIT_PROBE, under_mutmut=True)
    assert result.returncode == 0, result.stdout + result.stderr
