"""The files of ``docs/style`` hold the design values of the package, and name their sources."""

import json
import re
from pathlib import Path
from typing import Final

import pytest

from spectrafit import _design_tokens
from spectrafit._design_tokens import Token
from spectrafit.show.palette import DESIGN_SYSTEM_PLOT, SCIENTIFIC_INK, SCIENTIFIC_SERIES
from spectrafit.show.style import plot_target
from tools import design_values
from tools.design_values import APPLE, FOLDER, OKABE_ITO, main, render

CSS: Final = (FOLDER / "spectrafit.css").read_text(encoding="utf-8")
PAGE: Final = (FOLDER / "README.md").read_text(encoding="utf-8")


def _rules() -> dict[tuple[str, ...], dict[str, str]]:
    """Read the committed style sheet.

    Returns:
        dict[tuple[str, ...], dict[str, str]]: The selectors around a rule, from the outside in, to
            its declarations.
    """
    rules: dict[tuple[str, ...], dict[str, str]] = {}
    inside: list[str] = []
    text = re.sub(r"/\*.*?\*/", "", CSS, flags=re.DOTALL)
    for part in re.findall(r"[^{};]+[{;]|}", text):
        if part == "}":
            inside.pop()
        elif part.endswith("{"):
            inside.append(part[:-1].strip())
        else:
            name, _, value = part[:-1].strip().partition(": ")
            rules.setdefault(tuple(inside), {})[name] = value
    return rules


def _names(rule: dict[str, str]) -> dict[str, str]:
    """Keep the custom properties of a rule, without their prefix.

    Args:
        rule (dict[str, str]): The declarations.

    Returns:
        dict[str, str]: Name without ``--sf-`` to value.
    """
    return {k.removeprefix("--sf-"): v for k, v in rule.items() if k.startswith("--sf-")}


@pytest.mark.parametrize("name", ["README.md", "spectrafit.css", "spectrafit.json"])
def test_the_committed_file_is_the_one_the_package_gives(name: str) -> None:
    assert (FOLDER / name).read_bytes() == render()[name].encode()


@pytest.mark.structural
def test_the_style_sheet_holds_both_themes() -> None:
    rules = _rules()
    asked = (':root[data-theme="dark"]',)
    system = ("@media (prefers-color-scheme: dark)", ':root:not([data-theme="light"])')
    assert set(rules) == {(":root",), system, (':root[data-theme="light"]',), asked}
    light, dark = _names(rules[":root",]), _names(rules[asked])
    tokens = [v for v in vars(_design_tokens).values() if isinstance(v, Token)]
    themed = {t.name: (t.light, t.dark) for t in (*tokens, *DESIGN_SYSTEM_PLOT)}
    assert len(themed) == 18
    assert {name: light[name] for name in themed} == {n: v[0] for n, v in themed.items()}
    assert dark == {n: v[1] for n, v in themed.items()}
    assert _names(rules[system]) == dark
    schemes = {key[-1]: rule.get("color-scheme") for key, rule in rules.items()}
    assert schemes == {
        ":root": "light dark",
        ':root:not([data-theme="light"])': None,
        ':root[data-theme="light"]': "light",
        ':root[data-theme="dark"]': "dark",
    }


def test_the_style_sheet_holds_the_scientific_form() -> None:
    light = _names(_rules()[":root",])
    assert light["scientific-ink"] == SCIENTIFIC_INK
    assert [light[f"scientific-series-{n}"] for n in range(1, 7)] == list(SCIENTIFIC_SERIES)
    form = {key: light[f"scientific-{key}"] for key in ("width", "height", "text", "text-small")}
    assert form == {"width": "84mm", "height": "63mm", "text": "7pt", "text-small": "6pt"}
    lines = {key: light[f"scientific-{key}"] for key in ("curve", "axis", "tick")}
    assert lines == {"curve": "1pt", "axis": "0.5pt", "tick": "2pt"}


def test_the_data_file_holds_the_same_values_as_the_style_sheet() -> None:
    data = json.loads((FOLDER / "spectrafit.json").read_text(encoding="utf-8"))
    light = _names(_rules()[":root",])
    dark = _names(_rules()[':root[data-theme="dark"]',])
    themed = [*data["colours"], *data["plot"]]
    assert {row["name"]: row["dark"] for row in themed} == dark
    same = {row["name"]: row["light"] for row in [*themed, *data["scientific"]]}
    same |= {row["name"]: row["value"] for row in data["values"]}
    sizes = {"width", "height", "text", "text-small", "curve", "axis", "tick"}
    assert light.keys() - same.keys() == {f"scientific-{size}" for size in sizes}
    assert same == {name: light[name] for name in same}
    drawn = {row["name"]: tuple(row["palette"]) for row in data["figures"]}
    assert drawn == {
        "scientific": plot_target("scientific").palette,
        "scientific-spectrafit": plot_target("scientific-spectrafit").palette,
        "spectrafit": plot_target("spectrafit").palette,
    }


def test_every_named_source_marks_a_value_that_is_there() -> None:
    """Fifteen values of Apple and two of Okabe and Ito: a changed value loses its mark."""
    marked = {mark: set(re.findall(rf"`(#\w+)` \({mark}\)", PAGE)) for mark in "AO"}
    assert marked == {"A": APPLE, "O": OKABE_ITO}
    assert len(APPLE) == 15


def test_a_changed_value_is_noticed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--folder", str(tmp_path)]) == 0
    assert main(["--check", "--folder", str(tmp_path)]) == 0
    changed = Token(name="danger", light="#ff3b31", dark="#ff453a")
    monkeypatch.setattr(_design_tokens, "DANGER", changed)
    assert main(["--check", "--folder", str(tmp_path)]) == 1
    assert capsys.readouterr().err.count("differs") == 3


def test_a_missing_file_is_noticed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--check", "--folder", str(tmp_path)]) == 1
    assert "README.md: differs" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["1px", Token(name="new", light="#000000", dark="#ffffff")])
def test_a_value_without_a_purpose_is_refused(
    value: str | Token, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_design_tokens, "NEW_VALUE", value, raising=False)
    with pytest.raises(ValueError, match="without a purpose"):
        design_values.read_values()
