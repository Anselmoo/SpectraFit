"""The notebook widgets follow the front end's theme.

The promote display and the d3 figure widget render inside a host: VS Code paints notebook output
with its ``--vscode-*`` theme variables, JupyterLab with its ``--jp-*`` ones. A colour written as a
literal ignores that theme; in VS Code's dark theme the promote display showed fixed white and grey.
So every colour the widgets own is a ``var()`` whose first variable is a front end variable
(``--vscode-*`` or ``--jp-*``), each ``var()`` has a fallback, and the innermost fallback is a
design token of SpectraFit (`spectrafit._design_tokens`), so a page without theme variables still
gets SpectraFit's colours. A colour anywhere else is a violation.

The scan reads the colour properties of the promote display's CSS (`promote_display.CSS`) and the
TypeScript sources of the figure widget (``plotlib/src``), not the bundle, whose d3-color part holds
the CSS colour names as data. The colours of a figure's layers come from the spec and are not the
widget's own. Because the scan alone passes on a widget without any CSS, the promote display must
also declare a background, a text colour and a border on its root, its code block and its button: a
foreground themed without its background on the same element reads light on white. Planted
violations show that the scan can fail.
"""

import hashlib
import importlib
import re
from pathlib import Path
from typing import Final

import pytest

from spectrafit import _design_tokens
from spectrafit.project.approval import HumanApproval
from spectrafit.project.operations import commit_step
from spectrafit.project.proposals import ProposeCode
from spectrafit.project.session import ProjectSession
from spectrafit.show.widget import widget_esm

pytestmark = [pytest.mark.structural]

REPO: Final = Path(__file__).resolve().parents[1]
PLOTLIB_SRC: Final = REPO / "plotlib" / "src"
FRONT_END_PREFIXES: Final = ("--vscode-", "--jp-")
NAMED_COLOURS: Final = (
    "white",
    "black",
    "grey",
    "gray",
    "silver",
    "lightgrey",
    "lightgray",
    "darkgrey",
    "darkgray",
    "gainsboro",
    "whitesmoke",
)
COLOUR_LITERAL: Final = re.compile(
    r"#[0-9a-fA-F]{3,8}\b|\b(?:rgba?|hsla?|oklch|oklab|lab|lch)\(|\b(?:"
    + "|".join(NAMED_COLOURS)
    + r")\b",
)
"""A colour literal in a TypeScript source: hex, a colour function, a black-to-white name."""
COLOUR_PROPERTY: Final = re.compile(
    r"color|background(?:-color)?|border(?:-[a-z-]*color|-top|-right|-bottom|-left)?|"
    r"outline(?:-color)?|fill|stroke|box-shadow|text-decoration-color|caret-color"
)
"""The CSS properties that hold a colour."""
NON_COLOUR_WORDS: Final = frozenset(
    ("none", "transparent", "currentColor", "inherit", "solid", "dashed", "dotted")
)
"""Words a colour property may hold besides lengths and themed ``var()``."""
LENGTH: Final = re.compile(r"-?[0-9.]+(?:px|em|rem|%)?")
TOKEN_VALUES: Final = frozenset(
    value
    for token in vars(_design_tokens).values()
    if isinstance(token, _design_tokens.Token)
    for value in (token.light, token.dark)
)
PROMOTE_PARTS: Final = ("", "pre", "button")
"""Selectors below the promote root that must paint their own colours; ``""`` is the root."""


def _closing_paren(text: str, start: int) -> int:
    """Give the index of the parenthesis that closes the one opened at ``start``.

    Args:
        text (str): The text to walk.
        start (int): Index of an opening parenthesis.

    Returns:
        int: Index of its closing parenthesis.

    Raises:
        ValueError: If the parenthesis is never closed.
    """
    depth = 0
    for index in range(start, len(text)):
        if text[index] == "(":
            depth += 1
        elif text[index] == ")":
            depth -= 1
            if depth == 0:
                return index
    problem = f"unbalanced parenthesis at {start}"
    raise ValueError(problem)


def _split_fallback(body: str) -> tuple[str, str | None]:
    """Split the inside of a ``var()`` into its variable name and its fallback.

    Args:
        body (str): The text between ``var(`` and its closing parenthesis.

    Returns:
        tuple[str, str | None]: The stripped name and the stripped fallback; None without one.
    """
    name, comma, fallback = body.partition(",")
    return name.strip(), fallback.strip() if comma else None


def _var_problems(body: str) -> list[str]:
    """Check one colour ``var()``: a front end variable first, a fallback, a token last.

    A nested ``var()`` fallback must meet the same rule; the innermost fallback must be a token
    value of `spectrafit._design_tokens`.

    Args:
        body (str): The text between ``var(`` and its closing parenthesis.

    Returns:
        list[str]: One line per problem; empty when the ``var()`` is themed.
    """
    name, fallback = _split_fallback(body)
    problems: list[str] = []
    if not name.startswith(FRONT_END_PREFIXES):
        problems.append(f"var({body}): {name} is not a front end variable")
    if fallback is None:
        problems.append(f"var({body}): no fallback")
    elif fallback.startswith("var("):
        problems.extend(_var_problems(fallback[4 : _closing_paren(fallback, 3)]))
    elif fallback not in TOKEN_VALUES:
        problems.append(f"var({body}): fallback {fallback} is not a Design System token")
    return problems


def _checked_vars(text: str) -> tuple[list[str], str]:
    """Check every ``var()`` of a text with `_var_problems` and blank it out.

    Args:
        text (str): CSS or TypeScript source.

    Returns:
        tuple[list[str], str]: The problems and the text without its ``var()`` expressions.
    """
    problems: list[str] = []
    rest = text
    while (start := rest.find("var(")) != -1:
        end = _closing_paren(rest, start + 3)
        problems.extend(_var_problems(rest[start + 4 : end]))
        rest = f"{rest[:start]} {rest[end + 1 :]}"
    return problems, rest


def colour_violations(text: str) -> list[str]:
    """Give every colour in a TypeScript source that does not follow the front end's theme.

    Every ``var()`` there is a colour, so each one is checked; a colour literal left outside
    them is a violation.

    Args:
        text (str): TypeScript source.

    Returns:
        list[str]: One line per violation; empty when every colour is themed.
    """
    problems, rest = _checked_vars(text)
    problems.extend(f"literal {match.group(0)!r}" for match in COLOUR_LITERAL.finditer(rest))
    return problems


def _rules(css: str) -> dict[str, dict[str, str]]:
    """Give the rules of a style sheet without nested rules.

    Args:
        css (str): The style sheet.

    Returns:
        dict[str, dict[str, str]]: Selector to its declarations, property to value.
    """
    rules: dict[str, dict[str, str]] = {}
    for match in re.finditer(r"([^{}]+)\{([^{}]*)\}", css):
        pairs = (part.partition(":") for part in match.group(2).split(";") if ":" in part)
        rules[match.group(1).strip()] = {name.strip(): value.strip() for name, _, value in pairs}
    return rules


def css_colour_violations(css: str) -> list[str]:
    """Give every colour declaration of a style sheet that does not follow the front end's theme.

    Only colour properties (`COLOUR_PROPERTY`) are read, so a font stack in a ``var()`` is not
    taken for a colour. In their values every ``var()`` must pass `_var_problems`, and what is
    left may hold only lengths and `NON_COLOUR_WORDS`; any other word, a colour name or a
    literal included, is a violation.

    Args:
        css (str): The style sheet.

    Returns:
        list[str]: One line per violation; empty when every colour is themed.
    """
    problems: list[str] = []
    for selector, declarations in _rules(css).items():
        for name, value in declarations.items():
            if COLOUR_PROPERTY.fullmatch(name) is None:
                continue
            found, rest = _checked_vars(value)
            problems.extend(f"{selector} {name}: {problem}" for problem in found)
            problems.extend(
                f"{selector} {name}: literal {word!r}"
                for word in rest.split()
                if word not in NON_COLOUR_WORDS and LENGTH.fullmatch(word) is None
            )
    return problems


def _promote_css() -> str:
    """Give the promote display's CSS, or an empty text while the module has none.

    Returns:
        str: ``promote_display.CSS``.
    """
    module = importlib.import_module("spectrafit.project.promote_display")
    return str(getattr(module, "CSS", ""))


def _propose(project: ProjectSession, code: str) -> str:
    """Commit a code proposal and give its id.

    Args:
        project (ProjectSession): The bound project.
        code (str): The proposed code.

    Returns:
        str: The proposal id, the sha256 of the code.
    """
    step = ProposeCode(code=code, missing_kind="theme_reader")
    approval = HumanApproval(preview_digest=None)
    commit_step(step, approval=approval, project=project, gate=None, door="library")
    return hashlib.sha256(code.encode()).hexdigest()


@pytest.mark.parametrize(
    ("planted", "found"),
    [
        ("color: #fff;", "literal '#fff'"),
        ("color: red;", "literal 'red'"),
        ("background: white;", "literal 'white'"),
        ("border: 1px solid rgb(1, 2, 3);", "literal 'rgb(1,'"),
        ("color: var(--sf-text, #ffffff);", "not a front end variable"),
        ("color: var(--sf-x, red);", "not a front end variable"),
        ("background: var(--x, inherit);", "not a front end variable"),
        ("color: var(--vscode-foreground);", "no fallback"),
        ("color: var(--vscode-foreground, var(--jp-ui-font-color1));", "no fallback"),
        ("color: var(--vscode-foreground, #123456);", "not a Design System token"),
        ("color: var(--vscode-foreground, var(--jp-x, white));", "not a Design System token"),
    ],
)
def test_a_planted_css_colour_is_found(planted: str, found: str) -> None:
    violations = css_colour_violations(f".sf-promote {{ {planted} }}")
    assert any(found in line for line in violations), violations


@pytest.mark.parametrize(
    "themed",
    [
        "color: var(--vscode-foreground, var(--jp-ui-font-color1, #000000));",
        "border: 1px solid var(--jp-border-color1, rgba(60,60,67,.29));",
        "fill: currentColor; stroke: none; background: transparent; outline: 0;",
        "font-family: var(--vscode-editor-font-family, var(--jp-code-font-family, monospace));",
        "border-radius: 10px; padding: 0 12px;",
    ],
)
def test_a_themed_css_value_is_no_violation(themed: str) -> None:
    assert css_colour_violations(f".sf-promote {{ {themed} }}") == []


@pytest.mark.parametrize(
    ("planted", "found"),
    [
        ('const INK = "#000000";', "literal '#000000'"),
        ('fill: "grey"', "literal 'grey'"),
        ('const THEME = "color: var(--vscode-x, #123456)";', "not a Design System token"),
    ],
)
def test_a_planted_source_colour_is_found(planted: str, found: str) -> None:
    assert any(found in line for line in colour_violations(planted))


def test_a_typed_colour_field_is_no_violation() -> None:
    assert colour_violations("readonly color: string;") == []


def test_the_promote_display_has_no_unthemed_colour() -> None:
    assert css_colour_violations(_promote_css()) == []


@pytest.mark.parametrize("part", PROMOTE_PARTS)
def test_every_promote_part_paints_background_text_and_border(part: str) -> None:
    selector = f".sf-promote {part}".strip()
    declared = _rules(_promote_css()).get(selector, {})
    for name in ("background", "color", "border"):
        assert FRONT_END_PREFIXES[0] in declared.get(name, ""), (selector, name, declared)
        assert FRONT_END_PREFIXES[1] in declared.get(name, ""), (selector, name, declared)


def test_the_promote_widget_carries_the_css_and_the_root_class(
    mcp_project: ProjectSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = importlib.import_module("spectrafit.project.promote_display")
    monkeypatch.setattr(module, "_in_kernel", lambda: True)
    monkeypatch.setattr(module, "_REGISTRY", {})
    proposal_id = _propose(mcp_project, "x = 1\n")
    widget = module.promote_display(mcp_project, proposal_id, "theme_helper").widget
    assert _promote_css() != ""
    assert widget.get_state("_css") == {"_css": _promote_css()}
    assert '"sf-promote"' in module.ESM


@pytest.mark.parametrize("source", sorted(PLOTLIB_SRC.glob("*.ts")), ids=lambda path: path.name)
def test_the_figure_widget_source_has_no_unthemed_colour(source: Path) -> None:
    assert colour_violations(source.read_text(encoding="utf-8")) == []


def test_the_shipped_figure_widget_paints_axes_and_background_from_the_theme() -> None:
    bundle = widget_esm()
    for variable in (
        "--vscode-editor-foreground",
        "--vscode-editor-background",
        "--jp-ui-font-color1",
        "--jp-layout-color0",
    ):
        assert variable in bundle, variable
    assert "currentColor" in bundle
