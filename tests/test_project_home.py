"""The user-level folder: SPECTRAFIT_HOME, then XDG_DATA_HOME, then ~/.spectrafit."""

import ast
import importlib
import inspect
import pkgutil
import re
from collections import Counter
from pathlib import Path

import pytest

import spectrafit
from spectrafit.project.home import DEFAULT_FOLDER, HOME_ENV, XDG_ENV, user_home
from spectrafit.project.paths import ProjectPathError

SOURCE = Path(spectrafit.__file__).parent
HOME_MODULE = SOURCE / "project" / "home.py"
#: Line patterns, checked in every src file but `home.py`, for known ways to a user-level folder.
LINE_RULES: dict[str, re.Pattern[str]] = {
    "folder name .spectrafit or a .spectrafit-/_ prefixed name": re.compile(
        r"""["'/]\.spectrafit"""
    ),
    "Path.home()": re.compile(r"Path\.home\("),
    "expanduser()": re.compile(r"expanduser\("),
    "expandvars()": re.compile(r"expandvars\("),
    "HOME from the environment": re.compile(
        r"""environ\[\s*["']HOME["']|environ\.get\(\s*["']HOME["']|getenv\(\s*["']HOME["']"""
    ),
    "USERPROFILE or another Windows home variable": re.compile(
        r"\b(?:USERPROFILE|HOMEDRIVE|HOMEPATH|APPDATA|LOCALAPPDATA)\b"
    ),
    "pwd user database": re.compile(r"\bpwd\.getpw|^\s*(?:import pwd|from pwd )"),
    "platformdirs or appdirs": re.compile(r"\b(?:platformdirs|appdirs)\b"),
    "XDG base directory variable": re.compile(r"\bXDG_[A-Z]+(?:_[A-Z]+)*\b"),
    "DEFAULT_FOLDER of home.py": re.compile(r"\bDEFAULT_FOLDER\b"),
}
#: Attribute names that lead to the home directory, also when split over lines or aliased.
_HOME_ATTRIBUTES: frozenset[str] = frozenset({"home", "expanduser", "expandvars"})
_HOME_TEXT = re.compile(r"\$\{?HOME\b|%(?:HOME|USERPROFILE)%|^~/")
#: Known lines that reach no user-level folder: (file, exact line) -> count. paths.py expands a
#: user-supplied path, not the home directory; verify.py names the project-local `.spectrafit`
#: folder below a project root, where the run ledger lives; session.py names that same
#: project-local folder, the state of a bound project; snapshots.py searches the texts of a snapshot
#: for the path of the home folder and opens nothing there.
ALLOWED: dict[tuple[str, str], int] = {
    # A default value in the help of two commands: a path inside the project, no user-level folder.
    ("cli/_manifest.py", 'default=".spectrafit/runs.jsonl",'): 2,
    ("project/paths.py", "resolved = value.expanduser().resolve()"): 1,
    ("project/paths.py", "given = Path(path).expanduser()"): 1,
    ("report/verify.py", "outside ``<root>/.spectrafit``."): 1,
    ("report/verify.py", '_real_folder(project, PurePosixPath(".spectrafit"))'): 1,
    ("report/verify.py", 'own = (project.root / ".spectrafit").resolve()'): 1,
    ("project/session.py", 'STATE_FOLDER: Final[str] = ".spectrafit"'): 1,
    (
        "project/snapshots.py",
        'home = os.path.expanduser("~")  # noqa: PTH111  # Path.home raises without a home folder',
    ): 1,
}


def _call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""


def _syntax_hits(tree: ast.AST) -> list[tuple[int, str]]:
    """Return ways to a user-level folder that a line pattern misses (split lines, aliases)."""
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in _HOME_ATTRIBUTES:
            found.append((node.lineno, f"attribute {node.attr}"))
        elif isinstance(node, ast.Call):
            name = _call_name(node)
            if name == "user_home" and (node.args or node.keywords):
                found.append(
                    (node.lineno, "user_home called with an argument (environ is test-only)")
                )
            elif name == "expandvars":
                found.append((node.lineno, "expandvars call"))
            elif (
                name == "getattr"
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value in _HOME_ATTRIBUTES
            ):
                found.append((node.lineno, "getattr to a home attribute"))
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and _HOME_TEXT.search(node.value)
        ):
            found.append((node.lineno, "string that names the home directory"))
    return found


def _hits(text: str) -> dict[int, list[str]]:
    hits: dict[int, list[str]] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        for name, rule in LINE_RULES.items():
            if rule.search(line):
                hits.setdefault(number, []).append(name)
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return hits
    for number, name in _syntax_hits(tree):
        hits.setdefault(number, []).append(name)
    return hits


def _scan(
    source: Path, allowed: dict[tuple[str, str], int]
) -> tuple[list[str], Counter[tuple[str, str]]]:
    """Return the offences, and how often each allowed line was met; each occurrence counts once."""
    found: list[str] = []
    seen: Counter[tuple[str, str]] = Counter()
    for path in sorted(source.rglob("*.py")):
        if path == HOME_MODULE:
            continue
        relative = path.relative_to(source).as_posix()
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        for number, names in sorted(_hits(text).items()):
            key = (relative, lines[number - 1].strip())
            if key not in allowed:
                found.extend(f"{relative}:{number}: {name}" for name in dict.fromkeys(names))
                continue
            seen[key] += 1
            if seen[key] > allowed[key]:
                found.append(f"{relative}:{number}: allowed line occurs more than {allowed[key]}x")
    return found, seen


def _offenders(source: Path, allowed: dict[tuple[str, str], int] | None = None) -> list[str]:
    return _scan(source, ALLOWED if allowed is None else allowed)[0]


@pytest.fixture
def fake_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv(HOME_ENV, raising=False)
    monkeypatch.delenv(XDG_ENV, raising=False)
    return home


def test_without_variables_the_folder_is_dot_spectrafit_in_home(fake_home: Path) -> None:
    assert user_home() == fake_home.resolve() / DEFAULT_FOLDER
    assert DEFAULT_FOLDER == ".spectrafit"


@pytest.mark.usefixtures("fake_home")
def test_spectrafit_home_wins_over_xdg(tmp_path: Path) -> None:
    chosen = tmp_path / "chosen"
    environ = {HOME_ENV: str(chosen), XDG_ENV: str(tmp_path / "xdg")}
    assert user_home(environ=environ) == chosen.resolve()


@pytest.mark.usefixtures("fake_home")
def test_xdg_data_home_is_used_when_spectrafit_home_is_unset(tmp_path: Path) -> None:
    xdg = tmp_path / "xdg"
    assert user_home(environ={XDG_ENV: str(xdg)}) == xdg.resolve() / "spectrafit"


@pytest.mark.parametrize("value", ["", "relative/data"])
def test_an_empty_or_relative_xdg_data_home_is_ignored(fake_home: Path, value: str) -> None:
    # XDG Base Directory spec: empty means unset, a relative path is invalid and ignored.
    assert user_home(environ={XDG_ENV: value}) == fake_home.resolve() / DEFAULT_FOLDER


@pytest.mark.usefixtures("fake_home")
def test_the_process_environment_is_the_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(HOME_ENV, str(tmp_path / "env"))
    assert user_home() == (tmp_path / "env").resolve()


@pytest.mark.parametrize("value", ["", "relative/home", "~/sf", "./sf"])
def test_an_empty_or_relative_spectrafit_home_is_refused(fake_home: Path, value: str) -> None:
    with pytest.raises(ProjectPathError, match=HOME_ENV) as raised:
        user_home(environ={HOME_ENV: value})
    assert raised.value.next_step
    assert not (fake_home / DEFAULT_FOLDER).exists()


@pytest.mark.usefixtures("fake_home")
def test_a_spectrafit_home_that_is_a_file_is_refused(tmp_path: Path) -> None:
    occupied = tmp_path / "occupied"
    occupied.write_bytes(b"")
    with pytest.raises(ProjectPathError, match=HOME_ENV) as raised:
        user_home(environ={HOME_ENV: str(occupied)})
    assert str(tmp_path) not in str(raised.value)  # client-safe: names the variable, not the path


@pytest.mark.usefixtures("fake_home")
def test_dot_dot_segments_are_normalised(tmp_path: Path) -> None:
    given = f"{tmp_path}/a/../b/./c/.."
    assert user_home(environ={HOME_ENV: given}) == (tmp_path / "b").resolve()


@pytest.mark.usefixtures("fake_home")
def test_a_symbolic_link_counts_by_where_it_leads(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.mkdir()
    link = tmp_path / "link"
    link.symlink_to(target, target_is_directory=True)
    assert user_home(environ={HOME_ENV: str(link)}) == target.resolve()


@pytest.mark.usefixtures("fake_home")
def test_a_symbolic_link_to_a_file_is_refused(tmp_path: Path) -> None:
    target = tmp_path / "file"
    target.write_bytes(b"")
    link = tmp_path / "link"
    link.symlink_to(target)
    with pytest.raises(ProjectPathError, match=HOME_ENV):
        user_home(environ={HOME_ENV: str(link)})


def test_the_resolver_creates_nothing(fake_home: Path, tmp_path: Path) -> None:
    chosen = tmp_path / "not-yet"
    assert user_home(environ={HOME_ENV: str(chosen)}) == chosen.resolve()
    assert not chosen.exists()
    user_home(environ={})
    assert not (fake_home / DEFAULT_FOLDER).exists()


def test_with_spectrafit_home_set_importing_spectrafit_creates_no_dot_spectrafit(
    fake_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chosen = tmp_path / "chosen"
    monkeypatch.setenv(HOME_ENV, str(chosen))
    for module in pkgutil.walk_packages([str(SOURCE)], prefix="spectrafit."):
        if not module.name.endswith("__main__"):
            importlib.import_module(module.name)
    assert user_home() == chosen.resolve()
    assert not (fake_home / DEFAULT_FOLDER).exists()


@pytest.mark.structural
def test_no_module_but_home_py_reaches_a_user_level_folder() -> None:
    assert _offenders(SOURCE) == []


@pytest.mark.parametrize(
    "line",
    [
        'Path("~/.spectrafit")',
        'base / ".spectrafit"',
        'name = ".spectrafit-cache"',
        'name = ".spectrafit_tmp"',
        "Path.home() / 'x'",
        'Path("~").expanduser()',
        'os.path.expanduser("~")',
        'os.environ["HOME"]',
        "os.environ.get('HOME')",
        'os.getenv("HOME")',
        "pwd.getpwuid(os.getuid())",
        "import pwd",
        "platformdirs.user_data_dir('x')",
        'os.environ.get("XDG_CACHE_HOME")',
        'os.getenv("XDG_CONFIG_HOME")',
        "from spectrafit.project.home import DEFAULT_FOLDER",
        "user_home(environ=caller_env)",
        "user_home(mapping)",
        "user_home(\n    environ=caller_env,\n)",
        "user_home(\n    mapping\n)",
        "Path.home\n()",
        "home = Path.home",
        "from pathlib import Path as P\nP.home()",
        'import os\nos.path.expandvars("$HOME/x")',
        'import os\nos.path.expandvars("~/x")',
        "import os\nexpand = os.path.expandvars\nexpand(name)",
        'base = "${HOME}/x"',
        'base = "~/x"',
        'name = ".spectrafit-other"',
        'os.environ.get("XDG_STATE_HOME")',
        'os.environ["XDG_RUNTIME_DIR"]',
        'os.environ["USERPROFILE"]',
        'os.getenv("USERPROFILE")',
        'os.environ.get("APPDATA")',
        'getattr(Path, "home")()',
        'getattr(Path, "expanduser")',
        'getattr(\n    Path,\n    "home",\n)',
    ],
)
def test_the_scan_flags_each_way_to_a_user_level_folder(tmp_path: Path, line: str) -> None:
    (tmp_path / "writer.py").write_text(line + "\n", encoding="utf-8")
    assert len(_offenders(tmp_path)) >= 1


@pytest.mark.parametrize(
    "line",
    [
        "folder = user_home()",
        "folder = user_home(\n)",
        "given = Path(path).expanduser()",
    ],
)
def test_the_scan_lets_known_names_pass(tmp_path: Path, line: str) -> None:
    folder = tmp_path / "project"
    folder.mkdir()
    (folder / "paths.py").write_text(line + "\n", encoding="utf-8")
    assert _offenders(tmp_path) == []


def test_environ_is_keyword_only(fake_home: Path) -> None:
    parameter = inspect.signature(user_home).parameters["environ"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert user_home(environ={}) == fake_home.resolve() / DEFAULT_FOLDER


@pytest.mark.usefixtures("fake_home")
@pytest.mark.parametrize("variable", [HOME_ENV, XDG_ENV])
def test_a_nul_byte_in_either_variable_is_refused(variable: str) -> None:
    with pytest.raises(ProjectPathError, match=variable):
        user_home(environ={variable: "/srv/a\x00b"})


def test_an_undeterminable_home_folder_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_home() -> Path:
        message = "Could not determine home directory."
        raise RuntimeError(message)

    monkeypatch.setattr(Path, "home", staticmethod(no_home))
    with pytest.raises(ProjectPathError, match=HOME_ENV) as raised:
        user_home(environ={})
    assert raised.value.next_step


@pytest.mark.usefixtures("fake_home")
@pytest.mark.parametrize("below", ["", "x"])
def test_a_symbolic_link_loop_is_refused(tmp_path: Path, below: str) -> None:
    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    with pytest.raises(ProjectPathError, match=HOME_ENV):
        user_home(environ={HOME_ENV: str(loop / below)})
    with pytest.raises(ProjectPathError, match=XDG_ENV):
        user_home(environ={XDG_ENV: str(loop / below)})


@pytest.mark.usefixtures("fake_home")
@pytest.mark.parametrize("error", [OSError("too many levels"), RuntimeError("Symlink loop")])
def test_a_path_that_the_interpreter_cannot_resolve_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    def failing(self: Path, *, strict: bool = False) -> Path:
        del self, strict
        raise error

    monkeypatch.setattr(Path, "resolve", failing)
    with pytest.raises(ProjectPathError, match="cannot be resolved") as raised:
        user_home(environ={HOME_ENV: str(tmp_path)})
    assert raised.value.__cause__ is error


@pytest.mark.structural
def test_the_allowed_lines_occur_exactly_as_often_as_listed() -> None:
    found, seen = _scan(SOURCE, ALLOWED)
    assert found == []
    assert dict(seen) == ALLOWED


def test_a_duplicated_allowed_line_is_reported(tmp_path: Path) -> None:
    folder = tmp_path / "project"
    folder.mkdir()
    line = "given = Path(path).expanduser()"
    (folder / "paths.py").write_text(f"{line}\n{line}\n", encoding="utf-8")
    allowed = {("project/paths.py", line): 1}
    found, seen = _scan(tmp_path, allowed)
    assert len(found) == 1
    assert "paths.py:2" in found[0]
    assert seen[("project/paths.py", line)] == 2


def test_an_allowed_line_in_another_file_is_reported(tmp_path: Path) -> None:
    (tmp_path / "other.py").write_text("given = Path(path).expanduser()\n", encoding="utf-8")
    assert len(_offenders(tmp_path)) >= 1
