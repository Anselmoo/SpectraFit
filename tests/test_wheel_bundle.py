"""The built wheel carries the fresh JS bundle and renders a figure without Node.

The bundle in the wheel has the sha256 of one built now from ``plotlib/`` with the locked npm
packages (`tools.check_wheel_bundle`). ``SPECTRAFIT_TEST_BUNDLE`` names the module that holds that
bundle, for a machine without Node. Without it the test builds the bundle, which needs
``npm ci --ignore-scripts``, and is skipped, with this reason, where that was not run; a runner
that sets ``SF_REQUIRE_KATEX`` to 1 promises the npm packages, and there it fails instead. The
faults planted next to it need no Node.

The wheel is installed by uv into a new virtual environment and used by that environment's
interpreter with an empty ``PATH``. The environment first gets the locked third-party packages and
nothing of this repository. Then the installer resolves the wheel's own requirements against them
without an index, so a requirement that is missing or out of range fails the installation. The
script draws a golden figure twice: as SVG, and as the notebook view whose front end is the
bundle, checked against its sha256.

``SPECTRAFIT_TEST_WHEEL`` names the wheel, or the folder that holds just one. Without it the wheel
is built here with ``uv build``.
"""

import base64
import hashlib
import os
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Final

import pytest

from spectrafit.show._widget_esm import ESM_SHA256
from tools.check_wheel_bundle import MEMBER, main, problems, read_bundle

pytestmark = [pytest.mark.structural]

REPO: Final = Path(__file__).resolve().parents[1]
FIGURE: Final = REPO / "plotlib" / "test" / "golden-log-two-panel.json"
WHEEL_VARIABLE: Final = "SPECTRAFIT_TEST_WHEEL"
BUNDLE_VARIABLE: Final = "SPECTRAFIT_TEST_BUNDLE"
RENDER: Final = """\
import hashlib, shutil, sys
from pathlib import Path

import matplotlib
matplotlib.use("svg")
import spectrafit
from spectrafit.show.mpl import draw
from spectrafit.show.spec import FigureSpec
from spectrafit.show.widget import figure_view, sent_spec

assert Path(spectrafit.__file__).is_relative_to(sys.prefix), spectrafit.__file__
assert shutil.which("node") is None
figure = FigureSpec.model_validate_json(Path(sys.argv[1]).read_text("utf-8"))
draw(figure).savefig(sys.argv[2])
view = figure_view(figure)
assert FigureSpec.model_validate_json(sent_spec(view)) == figure
print(hashlib.sha256(view.get_state("_esm")["_esm"].encode()).hexdigest())
"""


def _uv() -> str:
    uv = shutil.which("uv")
    assert uv is not None, "uv is required to build and to install the wheel"
    return uv


@pytest.fixture(scope="module")
def wheel(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Give the wheel under test: the one `WHEEL_VARIABLE` names, else a fresh build.

    Args:
        tmp_path_factory (pytest.TempPathFactory): Makes the output folder.

    Returns:
        Path: The wheel.
    """
    given = os.environ.get(WHEEL_VARIABLE)
    if given is not None and Path(given).is_file():
        return Path(given).resolve()
    out = Path(given).resolve() if given is not None else tmp_path_factory.mktemp("dist")
    if given is None:
        subprocess.run(  # noqa: S603  # fixed argv, uv resolved from PATH
            [_uv(), "build", "--quiet", "--wheel", "--out-dir", str(out), str(REPO)],
            check=True,
            capture_output=True,
        )
    (built,) = out.glob("*.whl")
    return built


@pytest.fixture(scope="module")
def environment(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Make a virtual environment with the locked third-party packages and without SpectraFit.

    Args:
        tmp_path_factory (pytest.TempPathFactory): Makes its folder.

    Returns:
        Path: The root of the environment.
    """
    root = tmp_path_factory.mktemp("fresh") / "env"
    done = subprocess.run(  # noqa: S603  # fixed argv, uv resolved from PATH
        [_uv(), "sync", "--quiet", "--locked", "--no-dev", "--no-install-project"],
        cwd=REPO,
        env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(root), "UV_LINK_MODE": "copy"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert not list(root.glob("lib/python*/site-packages/spectrafit/__init__.py"))
    return root


def _install(wheel: Path, environment: Path) -> tuple[int, str]:
    """Install a wheel with uv, which resolves its requirements without an index.

    Args:
        wheel (Path): The wheel.
        environment (Path): The environment to install into; an earlier SpectraFit is replaced.

    Returns:
        tuple[int, str]: Exit code and standard error of the installer.
    """
    python = environment / "bin" / "python"
    done = subprocess.run(  # noqa: S603  # fixed argv, uv resolved from PATH
        [
            *(_uv(), "pip", "install", "--no-index", "--reinstall-package", "spectrafit"),
            *("--link-mode", "copy", "--python", str(python), str(wheel)),
        ],
        cwd=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    return done.returncode, done.stderr


def _render(environment: Path, folder: Path) -> tuple[int, str, str]:
    """Draw the golden figure with the installed package and no program on the ``PATH``.

    Args:
        environment (Path): The environment that holds the wheel.
        folder (Path): An empty folder for the script and the figure.

    Returns:
        tuple[int, str, str]: Exit code, standard output and standard error of the script.
    """
    script = folder / "render.py"
    script.write_text(RENDER, encoding="utf-8")
    empty = folder / "empty"
    empty.mkdir()
    variables = {
        name: value for name, value in os.environ.items() if not name.startswith(("PYTHON", "COV"))
    }
    variables |= {"PATH": str(empty), "MPLCONFIGDIR": str(folder / "mpl")}
    done = subprocess.run(  # noqa: S603  # the fresh environment's interpreter, our own script
        [environment / "bin" / "python", "-I", script, FIGURE, folder / "figure.svg"],
        cwd=folder,
        env=variables,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    return done.returncode, done.stdout, done.stderr


def _planted(wheel: Path, folder: Path, member: str, text: str | None) -> Path:
    """Copy a wheel with one member replaced, or left out for None.

    Args:
        wheel (Path): The wheel.
        folder (Path): Folder of the copy.
        member (str): End of the member's path.
        text (str | None): Its new content.

    Returns:
        Path: The copy, under the same file name.
    """
    copy = folder / wheel.name
    with zipfile.ZipFile(wheel) as source, zipfile.ZipFile(copy, "w") as target:
        for name in source.namelist():
            if not name.endswith(member):
                target.writestr(name, source.read(name))
            elif text is not None:
                target.writestr(name, text)
    return copy


@pytest.mark.wheel
def test_the_wheel_renders_a_figure_in_a_fresh_environment_without_node(
    wheel: Path, environment: Path, tmp_path: Path
) -> None:
    installed = _install(wheel, environment)
    assert installed[0] == 0, installed[1]
    code, out, err = _render(environment, tmp_path)
    assert code == 0, err
    assert out.strip() == ESM_SHA256
    assert "<svg" in (tmp_path / "figure.svg").read_text(encoding="utf-8")


def test_a_wheel_without_the_bundle_does_not_render(
    wheel: Path, environment: Path, tmp_path: Path
) -> None:
    assert _install(_planted(wheel, tmp_path, MEMBER, None), environment)[0] == 0
    code, _, err = _render(environment, tmp_path)
    assert code != 0
    assert "No module named 'spectrafit.show._widget_esm'" in err


@pytest.mark.parametrize("requirement", ["not-a-package-anywhere", "numpy<1"])
def test_a_wheel_whose_requirement_is_not_met_does_not_install(
    wheel: Path, environment: Path, tmp_path: Path, requirement: str
) -> None:
    with zipfile.ZipFile(wheel) as archive:
        (name,) = (n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
        metadata = archive.read(name).decode("utf-8")
    planted = metadata.replace("Requires-Dist:", f"Requires-Dist: {requirement}\nRequires-Dist:", 1)
    assert planted != metadata
    code, err = _install(_planted(wheel, tmp_path, "/METADATA", planted), environment)
    assert code != 0
    assert "No solution found" in err


def _module(code: bytes, stated: str | None = None) -> str:
    """Write a module like the generated one around a bundle, with its digest or a wrong one.

    Returns:
        str: The text of the module.
    """
    digest = stated or hashlib.sha256(code).hexdigest()
    text = base64.b64encode(code).decode("ascii")
    return (
        f'ESM_SHA256: Final = "{digest}"\n'
        f'ESM_BASE64: Final = (\n    "{text[:4]}",\n    "{text[4:]}",\n)\n'
    )


@pytest.fixture(scope="module")
def fresh(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Give the fresh bundle's module: the one `BUNDLE_VARIABLE` names, else a build made now.

    The build uses a copy of ``plotlib/`` and the locked npm packages.

    Args:
        tmp_path_factory (pytest.TempPathFactory): Makes the folder of the copy.

    Returns:
        Path: The generated module.
    """
    given = os.environ.get(BUNDLE_VARIABLE)
    if given is not None:
        assert Path(given).is_file(), f"{BUNDLE_VARIABLE} names no file: {given}"
        return Path(given).resolve()
    node = shutil.which("node")
    packages = REPO / "node_modules"
    if node is None or not (packages / "esbuild").is_dir():
        assert os.environ.get("SF_REQUIRE_KATEX") != "1", "this runner promises the npm packages"
        pytest.skip("a fresh JS bundle needs Node and `npm ci --ignore-scripts`")
    root = tmp_path_factory.mktemp("bundle")
    shutil.copytree(REPO / "plotlib", root / "plotlib")
    shutil.copy(REPO / "package.json", root)
    (root / "node_modules").symlink_to(packages)
    module = root / "src" / MEMBER
    module.parent.mkdir(parents=True)
    done = subprocess.run(  # noqa: S603  # node from PATH, the repository's own script
        [node, "plotlib/build.mjs"], cwd=root, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    return module


@pytest.mark.wheel
def test_the_wheel_holds_the_bundle_of_a_fresh_build(wheel: Path, fresh: Path) -> None:
    assert problems(wheel, fresh) == ()


def test_a_changed_plot_library_makes_the_bundle_in_the_wheel_stale(
    wheel: Path, fresh: Path, tmp_path: Path
) -> None:
    """The committed module would still agree with itself; only the fresh build tells."""
    changed = tmp_path / "changed.py"
    changed.write_text(_module(b"export default 1;"), encoding="utf-8")
    with zipfile.ZipFile(wheel) as archive:
        shipped = read_bundle(archive.read(MEMBER).decode("utf-8"))
    stale = read_bundle(changed.read_text(encoding="utf-8"))
    assert shipped.actual == read_bundle(fresh.read_text(encoding="utf-8")).actual
    assert problems(wheel, changed) == (
        f"{wheel.name} holds bundle {shipped.actual}, a fresh build {stale.actual}",
    )


def _small_wheel(folder: Path, module: str | None) -> Path:
    path = folder / "small.whl"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("spectrafit/__init__.py", "")
        if module is not None:
            archive.writestr(MEMBER, module)
    return path


@pytest.mark.parametrize(
    ("shipped", "code", "said"),
    [
        (_module(b"let a = 1;"), 0, "the wheel holds the fresh bundle"),
        (_module(b"let a = 2;"), 1, "small.whl holds bundle"),
        (_module(b"let a = 1;", stated="0" * 64), 1, "small.whl states sha256 000"),
        (None, 2, "There is no item named"),
        ("ESM_SHA256: Final = 'x'\n", 2, "no readable bundle"),
        (_module(b""), 2, "empty bundle"),
    ],
)
def test_a_planted_bundle_is_told_from_the_fresh_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], shipped: str | None, code: int, said: str
) -> None:
    module = tmp_path / "_widget_esm.py"
    module.write_text(_module(b"let a = 1;"), encoding="utf-8")
    assert main([str(_small_wheel(tmp_path, shipped)), str(module)]) == code
    shown = capsys.readouterr()
    assert said in shown.out + shown.err


@pytest.mark.parametrize("argv", [[], ["one.whl"], ["one.whl", "--check"], ["a", "b", "c"]])
def test_a_wrong_call_exits_two(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert main(argv) == 2
    assert capsys.readouterr().err.startswith("usage:")
