"""What PyPI and TestPyPI hold, asked through a planted connection; no test needs a network."""

import hashlib
import json
from pathlib import Path
from typing import Final

import pytest

from tools.index_state import Answer, Ask, IndexStateError, core_pin, main

pytestmark = [pytest.mark.terminal_output]

CORE: Final = "0.2.0.dev20260101000000"
CORE_WHEEL: Final = f"spectrafit_core-{CORE}-cp313-abi3-manylinux_2_28_x86_64.whl"
CORE_PATH: Final = f"/pypi/spectrafit-core/{CORE}/json"
WHEEL: Final = "spectrafit-2.0.0a1.dev20261226213005-py3-none-any.whl"
SDIST: Final = "spectrafit-2.0.0a1.dev20261226213005.tar.gz"
OWN_PATH: Final = "/pypi/spectrafit/2.0.0a1.dev20261226213005/json"


def _page(files: dict[str, str], *, yanked: bool = False) -> Answer:
    urls = [
        {"filename": name, "digests": {"sha256": digest, "md5": "0"}, "yanked": yanked, "size": 1}
        for name, digest in files.items()
    ]
    return Answer(status=200, body=json.dumps({"info": {}, "urls": urls}).encode())


def _ask(pages: dict[tuple[str, str], Answer], asked: list[str] | None = None) -> Ask:
    """Answer from a table; anything else is not found.

    Returns:
        Ask: The connection.
    """

    def ask(host: str, path: str) -> Answer:
        if asked is not None:
            asked.append(host)
        return pages.get((host, path), Answer(status=404))

    return ask


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """Write a project file that needs one exact core.

    Returns:
        Path: The file.
    """
    path = tmp_path / "pyproject.toml"
    needs = f'["numpy>=2", "spectrafit-core=={CORE}", "spectrafit-core-tools>=1"]'
    path.write_text(f"[project]\ndependencies = {needs}\n", encoding="utf-8")
    return path


@pytest.fixture
def built(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """Write a wheel and an sdist.

    Returns:
        tuple[Path, dict[str, str]]: The folder and the SHA-256 by name.
    """
    folder = tmp_path / "dist"
    folder.mkdir()
    texts = {WHEEL: b"wheel", SDIST: b"sdist"}
    for name, text in texts.items():
        (folder / name).write_bytes(text)
    return folder, {name: hashlib.sha256(text).hexdigest() for name, text in texts.items()}


@pytest.mark.parametrize(
    ("host", "index", "asked"),
    [
        ("pypi.org", "pypi", ["pypi.org"]),
        ("test.pypi.org", "testpypi", ["pypi.org", "test.pypi.org"]),
    ],
)
def test_the_core_is_found_on_either_index(
    project: Path, capsys: pytest.CaptureFixture[str], host: str, index: str, asked: list[str]
) -> None:
    hosts: list[str] = []
    ask = _ask({(host, CORE_PATH): _page({CORE_WHEEL: "0"})}, hosts)
    assert main(["core", "--pyproject", str(project)], ask) == 0
    assert capsys.readouterr().out == f"core-version={CORE}\ncore-index={index}\n"
    assert hosts == asked


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param(Answer(status=404), id="unknown"),
        pytest.param(_page({}), id="no file"),
        pytest.param(_page({f"spectrafit_core-{CORE}.tar.gz": "0"}), id="no wheel"),
        pytest.param(_page({"core.whl": "0"}), id="no name of a wheel"),
        pytest.param(_page({"spectrafit_core-0.1.3-py3-none-any.whl": "0"}), id="older"),
        pytest.param(_page({f"other-{CORE}-py3-none-any.whl": "0"}), id="another package"),
        pytest.param(_page({CORE_WHEEL: "0"}, yanked=True), id="withdrawn"),
    ],
)
def test_a_core_that_nobody_can_install_stops_with_a_clear_sentence(
    project: Path, capsys: pytest.CaptureFixture[str], answer: Answer
) -> None:
    ask = _ask({("pypi.org", CORE_PATH): answer})
    assert main(["core", "--pyproject", str(project)], ask) == 1
    shown = capsys.readouterr()
    assert shown.out == ""
    assert shown.err == (
        f"This state needs spectrafit-core {CORE}, which is not on PyPI or TestPyPI. Nothing was "
        "uploaded: publish that core first, then start this run again.\n"
    )


def test_a_release_can_ask_for_pypi_alone(project: Path) -> None:
    ask = _ask({("test.pypi.org", CORE_PATH): _page({CORE_WHEEL: "0"})})
    call = ["core", "--pyproject", str(project), "--index"]
    assert main([*call, "pypi"], ask) == 1
    assert main([*call, "testpypi"], ask) == 0


@pytest.mark.parametrize(
    "answer", [Answer(status=500), Answer(status=301), Answer(status=200, body=b"<html>")]
)
def test_an_unclear_answer_is_no_no(
    project: Path, capsys: pytest.CaptureFixture[str], answer: Answer
) -> None:
    assert main(["core", "--pyproject", str(project)], _ask({("pypi.org", CORE_PATH): answer})) == 2
    assert "This state needs" not in capsys.readouterr().err


def test_a_server_that_does_not_answer_is_no_no(project: Path) -> None:
    def ask(host: str, _path: str) -> Answer:
        raise IndexStateError(host)

    assert main(["core", "--pyproject", str(project)], ask) == 2


@pytest.mark.parametrize(
    "need",
    ["spectrafit-core>=0.2", "spectrafit-core==0.2.*", "spectrafit-core", "numpy==1", "a b c"],
)
def test_a_core_without_one_exact_version_is_refused(tmp_path: Path, need: str) -> None:
    path = tmp_path / "pyproject.toml"
    path.write_text(f'[project]\ndependencies = ["{need}"]\n', encoding="utf-8")
    with pytest.raises(IndexStateError):
        core_pin(path)


def test_equal_files_compare_as_equal(
    built: tuple[Path, dict[str, str]], capsys: pytest.CaptureFixture[str]
) -> None:
    folder, files = built
    ask = _ask({("test.pypi.org", OWN_PATH): _page(files)})
    assert main(["compare", "--index", "testpypi", str(folder)], ask) == 0
    assert "holds exactly the 2 built files" in capsys.readouterr().out
    assert main(["compare", "--index", "pypi", str(folder)], ask) == 3


@pytest.mark.parametrize(
    ("change", "code"),
    [
        pytest.param({WHEEL: "0" * 64}, 1, id="another content"),
        pytest.param({"spectrafit-extra.whl": "0" * 64}, 1, id="a file nobody built"),
        pytest.param({SDIST: ""}, 3, id="one file missing"),
        pytest.param({SDIST: "", WHEEL: "0" * 64}, 1, id="one missing and one wrong"),
    ],
)
def test_other_files_never_compare_as_equal(
    built: tuple[Path, dict[str, str]], change: dict[str, str], code: int
) -> None:
    folder, files = built
    held = {name: digest for name, digest in {**files, **change}.items() if digest}
    ask = _ask({("pypi.org", OWN_PATH): _page(held)})
    assert main(["compare", "--index", "pypi", str(folder)], ask) == code


def test_the_requirement_names_the_built_wheels_only(
    built: tuple[Path, dict[str, str]], capsys: pytest.CaptureFixture[str]
) -> None:
    folder, files = built
    assert main(["requirements", str(folder)]) == 0
    line = f"spectrafit==2.0.0a1.dev20261226213005 --hash=sha256:{files[WHEEL]}\n"
    assert capsys.readouterr().out == line
    (folder / WHEEL).unlink()
    assert main(["requirements", str(folder)]) == 2


@pytest.mark.parametrize("extra", ["spectrafit-2.0.0a2.tar.gz", "notes.txt", "other-1.tar.gz"])
def test_a_folder_with_anything_else_is_refused(
    built: tuple[Path, dict[str, str]], extra: str
) -> None:
    folder, _ = built
    (folder / extra).write_bytes(b"")
    assert main(["compare", "--index", "pypi", str(folder)], _ask({})) == 2


def test_an_empty_folder_is_refused(tmp_path: Path) -> None:
    assert main(["compare", "--index", "pypi", str(tmp_path)], _ask({})) == 2
