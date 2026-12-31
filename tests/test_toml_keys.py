"""A TOML text with a very long dotted key is refused before it is parsed.

`tomllib` keeps every prefix of a dotted key, so its memory grows with the square of the number of
parts: 64 KiB of ``a.a.a`` need more than 3 GiB, far below every byte cap. `checked_toml` counts the
parts first. The memory test runs in a child process with a limited address space.
"""

import ast
import subprocess
import sys
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Final, NoReturn

import pytest
from hypothesis import given
from hypothesis import strategies as st

from spectrafit.prep.union import load_step_toml
from spectrafit.project.external_data import ExternalDataError, load_manifest
from spectrafit.project.recipe_views import RecipeViewError, load_recipe_file
from spectrafit.project.replay_artefact import _manifest_bytes
from spectrafit.project.settings import SettingsError, _table_values
from spectrafit.project.snapshots import SnapshotError, _pins
from spectrafit.schema.io import MAX_TOML_KEY_PARTS, checked_toml

REPO: Final = Path(__file__).resolve().parents[1]
SRC: Final = REPO / "src" / "spectrafit"
_MOST: Final = ".".join("a" * MAX_TOML_KEY_PARTS)
_OVER: Final = f"{_MOST}.a"
_DOTS: Final = "x." * 200


@pytest.mark.parametrize(
    "form",
    [
        "{key} = 1",
        "[{key}]",
        "[[{key}]]",
        "t = {{ {key} = 1 }}",
        "t = [ {{ b = 1, {key} = 1 }} ]",
        'b = "x" # note\n{key} = 1',
        'b = """x\n"quoted" \\""""\n{key} = 1',
        'b = """x"""""\n{key} = 1',
        "b = '''x'''''\n{key} = 1",
        "b = '\\'\n{key} = 1",
        'b = "\\\\"\r\n{key} = 1',
        "b = 1.5\n{key} = 1",
        "b = 2026-12-22T10:00:00.5\n{key} = 1",
    ],
)
def test_a_key_at_the_limit_is_read_and_one_part_more_is_refused(form: str) -> None:
    accepted = form.format(key=_MOST)
    assert tomllib.loads(checked_toml(accepted))
    refused = form.format(key=_OVER)
    assert tomllib.loads(refused), "the refused text is valid TOML, only its key is too long"
    with pytest.raises(ValueError, match=f"more than {MAX_TOML_KEY_PARTS} parts"):
        checked_toml(refused)


@pytest.mark.parametrize(
    "key",
    [_OVER.replace(".", " . "), _OVER.replace(".", "\t."), '"a.b".' + _OVER, "'a'." * 20 + "a"],
    ids=["spaces", "tab", "basic", "literal"],
)
def test_blanks_and_quotes_do_not_hide_a_long_key(key: str) -> None:
    text = f"{key} = 1"
    assert tomllib.loads(text)
    with pytest.raises(ValueError, match="parts"):
        checked_toml(text)


@pytest.mark.parametrize(
    "text",
    [
        "",
        f'a = "{_DOTS}"',
        f"a = '{_DOTS}'",
        f'a = """\n{_DOTS}\n"{_DOTS}" """',
        f"a = '''\n{_DOTS}\n'{_DOTS}' '''",
        f'a = "\\"{_DOTS}"',
        f"# {_DOTS}\na = 1 # {_DOTS}",
        f'"{_DOTS}" = 1',
        "a = [" + "1.5, " * 200 + "]",
        "\n".join(f"k{number}.b = 1.5" for number in range(200)),
    ],
    ids=[
        "empty",
        "basic",
        "literal",
        "multi-line-basic",
        "multi-line-literal",
        "escaped-quote",
        "comment",
        "one-quoted-part",
        "numbers",
        "many-keys",
    ],
)
def test_dots_that_join_no_key_parts_are_not_counted(text: str) -> None:
    assert checked_toml(text) is text
    tomllib.loads(text)


_PART: Final = st.one_of(
    st.from_regex(r"[A-Za-z0-9_-]{1,4}", fullmatch=True),
    st.text(st.sampled_from(". #'[]=a"), max_size=4).map(lambda text: f'"{text}"'),
    st.text(st.sampled_from('. #"[]=\\'), max_size=4).map(lambda text: f"'{text}'"),
)
_VALUE: Final = st.one_of(
    st.sampled_from(["1.5", "-0.1e-3", "true", "2026-12-22T10:00:00.25Z", "[1.5, 2.5]"]),
    st.text(st.sampled_from(". #'\n\"a"), max_size=40).map(
        lambda text: '"""' + text.replace('"', '\\"') + '"""'
    ),
    st.text(st.sampled_from('. #"\n\\a'), max_size=40).map(lambda text: f"'''{text}'''"),
)


@given(
    lines=st.lists(
        st.tuples(st.lists(_PART, min_size=1, max_size=20), st.sampled_from([".", " . "]), _VALUE),
        max_size=5,
    )
)
def test_a_text_is_refused_exactly_when_a_key_has_too_many_parts(
    lines: list[tuple[list[str], str, str]],
) -> None:
    """The oracle is the list of parts each key was built from."""
    text = "\n".join(
        f"{joint.join([f'k{number}', *parts])} = {value} # .a.a"
        for number, (parts, joint, value) in enumerate(lines)
    )
    tomllib.loads(text)
    longest = max((len(parts) + 1 for parts, _, _ in lines), default=0)
    if longest <= MAX_TOML_KEY_PARTS:
        assert checked_toml(text) is text
    else:
        with pytest.raises(ValueError, match="parts"):
            checked_toml(text)


def _file(read: Callable[[Path], object]) -> Callable[[Path, str], object]:
    def reader(folder: Path, text: str) -> object:
        path = folder / "x.toml"
        path.write_text(text, encoding="utf-8")
        return read(path)

    return reader


def _nothing_stored(content_id: str) -> NoReturn:
    raise AssertionError(content_id)


@pytest.mark.parametrize(
    ("read", "refusal"),
    [
        (_file(lambda path: load_recipe_file(path, _nothing_stored)), RecipeViewError),
        (lambda _, text: _table_values(text.encode(), "spectrafit.toml", {}), SettingsError),
        (lambda _, text: _pins(text.encode()), SnapshotError),
        (_file(_manifest_bytes), ExternalDataError),
        (_file(load_manifest), ExternalDataError),
        (lambda _, text: load_step_toml(text), tomllib.TOMLDecodeError),
    ],
    ids=[
        "recipe",
        "settings",
        "lockfile",
        "replay-manifest",
        "data-manifest",
        "prep-step",
    ],
)
def test_a_reader_refuses_the_key_before_the_parser_sees_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    read: Callable[[Path, str], object],
    refusal: type[Exception],
) -> None:
    def never(text: str) -> None:
        raise AssertionError(text)

    monkeypatch.setattr(tomllib, "loads", never)
    with pytest.raises(refusal):
        read(tmp_path, f"{_OVER} = 1")


_CHILD: Final = """\
import resource

from spectrafit.project.settings import SettingsError, _table_values

data = b"a." * 32767 + b"a=1"
used = int(open("/proc/self/statm").read().split()[0]) * resource.getpagesize()
resource.setrlimit(resource.RLIMIT_AS, (used + 2**28, used + 2**28))
try:
    _table_values(data, "spectrafit.toml", {})
except SettingsError:
    print("refused")
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs /proc and RLIMIT_AS")
def test_a_64_kib_key_is_refused_within_256_mib_of_new_memory() -> None:
    """The limit is set after the import, so it bounds what the refusal itself needs."""
    done = subprocess.run(  # noqa: S603  # the interpreter of this run and a fixed script
        [sys.executable, "-c", _CHILD], capture_output=True, text=True, timeout=120, check=False
    )
    assert (done.returncode, done.stdout) == (0, "refused\n"), done.stderr[-500:]


def _unchecked(source: str) -> bool:
    """Tell whether a module parses TOML that `checked_toml` has not seen.

    Args:
        source (str): The module's text.

    Returns:
        bool: True for a ``tomllib`` parse whose argument is not a direct `checked_toml` call.
    """
    calls = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)]
    return any(
        ast.unparse(call.func) == "tomllib.load"
        or (
            ast.unparse(call.func) == "tomllib.loads"
            and not ast.unparse(call.args[0]).startswith("checked_toml(")
        )
        for call in calls
    )


@pytest.mark.structural
def test_every_module_checks_the_text_it_gives_to_tomllib() -> None:
    found = {
        path.relative_to(SRC).as_posix()
        for path in SRC.rglob("*.py")
        if _unchecked(path.read_text(encoding="utf-8"))
    }
    assert found == set()
