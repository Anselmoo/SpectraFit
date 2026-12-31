"""The report style sheets use the design tokens of `spectrafit._design_tokens`."""

import hashlib
import re
from base64 import b64decode
from pathlib import Path
from typing import Final

import pytest
from hypothesis import given
from hypothesis import strategies as st

from spectrafit import _design_tokens
from spectrafit._design_tokens import Token
from spectrafit.report import _style
from spectrafit.report._style import (
    FONT_FACES,
    SURFACE_CARD,
    SURFACE_PAGE,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    TOKENS,
    Theme,
    document_css,
    flatten_colour,
    fragment_css,
)
from spectrafit.show.palette import contrast_ratio

ARTIFACT: Final = {
    "surface-page": ("#f2f2f7", "#000000"),
    "surface-card": ("#ffffff", "#1c1c1e"),
    "border-subtle": ("rgba(60,60,67,.29)", "rgba(84,84,88,.65)"),
    "border-strong": ("#c7c7cc", "#48484a"),
    "text-primary": ("#000000", "#ffffff"),
    "text-secondary": ("rgba(60,60,67,.60)", "rgba(235,235,245,.60)"),
    "warning": ("#7f5c1d", "#cda76b"),
    "warning-soft": ("rgba(127,92,29,.10)", "rgba(205,167,107,.16)"),
}
"""Light and dark value of each design token; ``warning`` is a sand colour, not orange."""

SCALES: Final = {
    "SPACE_2": "8px",
    "SPACE_3": "12px",
    "SPACE_4": "16px",
    "SPACE_5": "24px",
    "SPACE_6": "32px",
    "RADIUS_MD": "10px",
    "RADIUS_LG": "16px",
    "RADIUS_FULL": "999px",
    "TEXT_XS": "0.75rem",
    "TEXT_SM": "0.8125rem",
    "TEXT_BASE": "1rem",
    "TEXT_2XL": "1.875rem",
    "LEADING_TIGHT": "1.1",
    "LEADING_NORMAL": "1.55",
    "TRACKING_TIGHT": "-0.02em",
    "TRACKING_WIDE": "0.04em",
    "WEIGHT_REGULAR": "400",
    "WEIGHT_SEMIBOLD": "600",
    "LAYOUT_CONTENT": "1120px",
    "SHADOW_SM": "0 1px 3px hsl(0 0% 0% / 0.08),0 1px 2px hsl(0 0% 0% / 0.05)",
}
"""The scale tokens: spacing, radii, text, layout width and shadow."""

CARD_RATIOS: Final = {
    ("text-primary", "light"): 18.8,
    ("text-primary", "dark"): 21.0,
    ("text-secondary", "light"): 3.3,
    ("text-secondary", "dark"): 6.4,
}
"""Contrast ratio of the text colours on ``surface-page``."""

FONTS: Final = Path(_style.__file__).parent / "fonts"
THEMES: Final[tuple[Theme, ...]] = ("light", "dark")
FRAGMENT_ROOT: Final = ".sf-report"


def _rules(css: str) -> list[tuple[list[str], dict[str, str]]]:
    """Parse one-rule-per-line CSS into selectors and declarations.

    Args:
        css (str): The sheet, one ``selectors{declarations}`` rule per line.

    Returns:
        list[tuple[list[str], dict[str, str]]]: The selectors and the property map of each rule.
    """
    rules: list[tuple[list[str], dict[str, str]]] = []
    for line in css.splitlines():
        match = re.fullmatch(r"(.+?)\{(.*)\}", line)
        assert match is not None, line
        declarations = dict(d.split(":", 1) for d in match[2].split(";") if d)
        rules.append(([s.strip() for s in match[1].split(",")], declarations))
    return rules


def _declarations(css: str, selector: str) -> dict[str, str]:
    """Find the declarations of the one rule whose selector list is exactly ``selector``.

    Args:
        css (str): The sheet, one rule per line, without at-rules.
        selector (str): The selector.

    Returns:
        dict[str, str]: Its property map.
    """
    (found,) = [d for selectors, d in _rules(css) if selectors == [selector]]
    return found


def _components(css: str) -> str:
    """Drop the at-rules and custom-property blocks of the document sheet.

    Args:
        css (str): The document sheet.

    Returns:
        str: Only the component rules, one per line.
    """
    return "\n".join(line for line in css.splitlines() if not line.startswith(("@", ":root")))


def _ratio(text: Token, surface: Token, theme: Theme) -> float:
    """Measure a text token on an opaque surface token in one theme.

    Args:
        text (Token): The text colour.
        surface (Token): The surface.
        theme (Theme): The theme.

    Returns:
        float: The WCAG contrast ratio.
    """
    background = surface.value(theme)
    return contrast_ratio(flatten_colour(text.value(theme), background), background)


def test_every_token_equals_its_artifact_value() -> None:
    assert {t.name: (t.light, t.dark) for t in TOKENS} == ARTIFACT


@pytest.mark.parametrize(("name", "value"), sorted(SCALES.items()))
def test_every_scale_value_equals_the_artifact(name: str, value: str) -> None:
    assert getattr(_design_tokens, name) == value


@pytest.mark.parametrize(("key", "stated"), sorted(CARD_RATIOS.items()))
def test_the_text_contrast_is_the_one_the_artifact_states(
    key: tuple[str, Theme], stated: float
) -> None:
    name, theme = key
    text = TEXT_PRIMARY if name == "text-primary" else TEXT_SECONDARY
    assert round(_ratio(text, SURFACE_PAGE, theme), 1) == stated


@pytest.mark.parametrize("theme", THEMES)
@pytest.mark.parametrize("surface", [SURFACE_PAGE, SURFACE_CARD], ids=lambda s: s.name)
def test_primary_text_clears_aa_and_secondary_text_clears_aa_large(
    surface: Token, theme: Theme
) -> None:
    assert _ratio(TEXT_PRIMARY, surface, theme) >= 4.5
    assert _ratio(TEXT_SECONDARY, surface, theme) >= 3.0


@pytest.mark.parametrize("theme", THEMES)
def test_the_sand_badge_text_clears_aa_on_its_tint(theme: Theme) -> None:
    tint = flatten_colour(_style.WARNING_SOFT.value(theme), SURFACE_PAGE.value(theme))
    assert contrast_ratio(_style.WARNING.value(theme), tint) >= 4.5


def _colour_lines(css: str) -> list[str]:
    """Drop the embedded font faces of the document sheet.

    Args:
        css (str): The document sheet.

    Returns:
        list[str]: Its lines after the ``@font-face`` rules.
    """
    return [line for line in css.splitlines() if not line.startswith("@font-face")]


def test_the_document_is_light_by_default_dark_on_request_and_light_in_print() -> None:
    lines = _colour_lines(document_css())
    root, dark, *_ = lines
    assert "--sf-surface-page:#f2f2f7" in root
    assert dark.startswith("@media (prefers-color-scheme:dark)")
    assert "--sf-surface-page:#000000" in dark
    printed = lines[-1]
    assert printed.startswith("@media print{:root{--sf-surface-page:#f2f2f7")
    assert "background:none" in printed


def test_the_document_loads_nothing_from_outside() -> None:
    css = document_css() + fragment_css()
    for external in ("@import", "url(http", "url(//", "url('", 'url("'):
        assert external not in css
    sources = re.findall(r"url\(([^)]*)\)", css)
    assert len(sources) == len(FONT_FACES)
    assert all(source.startswith("data:font/woff2;base64,") for source in sources)


@pytest.mark.structural
def test_the_document_embeds_the_four_faces_of_the_design_system() -> None:
    faces = document_css().splitlines()[: len(FONT_FACES)]
    for face, rule in zip(FONT_FACES, faces, strict=True):
        assert rule.startswith(f"@font-face{{font-family:'{face.family}';")
        assert f"font-weight:{face.weight};" in rule
        data = re.search(r"base64,([A-Za-z0-9+/=]+)\)", rule)
        assert data is not None
        assert b64decode(data[1]) == (FONTS / face.file).read_bytes()
    assert {face.family for face in FONT_FACES} == {"IBM Plex Sans", "JetBrains Mono"}
    assert all(face.family in _style.FONT_BODY + _style.FONT_MONO for face in FONT_FACES)


@pytest.mark.structural
@pytest.mark.parametrize("face", FONT_FACES, ids=lambda face: face.file)
def test_every_font_file_is_a_pinned_woff2_with_its_licence(face: _style.FontFace) -> None:
    payload = (FONTS / face.file).read_bytes()
    assert payload[:4] == b"wOF2"
    assert hashlib.sha256(payload).hexdigest() in (FONTS / "README.md").read_text("utf-8")
    licence = "IBMPlexSans-LICENSE.txt" if "Plex" in face.file else "JetBrainsMono-OFL.txt"
    assert "SIL Open Font License, Version 1.1" in (FONTS / licence).read_text("utf-8")


def test_the_notebook_fragment_embeds_no_font() -> None:
    assert "@font-face" not in fragment_css()


def test_the_title_is_the_display_type_without_a_rule() -> None:
    title = _declarations(_components(document_css()), "h1")
    assert title["font-weight"] == "600"
    assert title["letter-spacing"] == "-0.02em"
    assert title["line-height"] == "1.1"
    assert not any(p.startswith("border") for p in title)


def test_a_section_heading_is_the_dashboard_label() -> None:
    label = _declarations(_components(document_css()), "h2")
    assert label["font-family"] == _style.FONT_MONO
    assert label["font-size"] == "11px"
    assert label["letter-spacing"] == "0.08em"
    assert label["text-transform"] == "uppercase"
    assert label["color"] == "var(--sf-text-secondary)"
    assert label["border-bottom"] == "1px solid var(--sf-border-subtle)"


def test_a_table_is_the_table_component() -> None:
    css = _components(document_css())
    table = _declarations(css, "table")
    assert (table["font-family"], table["font-size"]) == (_style.FONT_MONO, "0.75rem")
    header = _declarations(css, "th")
    assert header["font-size"] == "10.5px"
    assert header["text-transform"] == "uppercase"
    assert header["letter-spacing"] == "0.04em"
    assert header["padding"] == "9px 12px"
    assert header["border-bottom"] == "1px solid var(--sf-border-strong)"
    assert _declarations(css, "tbody tr") == {"border-bottom": "1px solid var(--sf-border-subtle)"}
    assert _declarations(css, "td")["padding"] == "9px 12px"


def test_numbers_are_right_aligned_with_tabular_digits() -> None:
    css = _components(document_css()).replace("td.num,th.num", "NUMBERS", 1)
    assert _declarations(css, "NUMBERS") == {
        "text-align": "right",
        "font-variant-numeric": "tabular-nums",
    }
    statistics = _declarations(css, '[data-section="statistics"] td+td')
    assert statistics == {"font-variant-numeric": "tabular-nums"}


def test_a_warning_is_a_badge_never_a_tinted_row_or_a_stripe() -> None:
    css = document_css() + "\n" + fragment_css()
    assert "border-left" not in css
    assert "warnings" not in css
    badge = _declarations(_components(document_css()), ".sf-badge")
    assert badge["border-radius"] == "999px"
    assert badge["background"] == "var(--sf-warning-soft)"
    assert badge["color"] == "var(--sf-warning)"
    assert badge["font-size"] == "10.5px"


def test_a_note_is_the_card_component_at_size_md() -> None:
    card = _declarations(_components(document_css()), "pre")
    assert card["background"] == "var(--sf-surface-card)"
    assert card["border"] == "1px solid var(--sf-border-subtle)"
    assert card["border-radius"] == "16px"
    assert card["padding"] == "20px"
    assert card["box-shadow"] == _design_tokens.SHADOW_SM
    assert "pre{background:none;box-shadow:none}" in document_css()


def test_a_note_in_the_fragment_has_no_card_surface_or_shadow() -> None:
    card = _declarations(fragment_css(), f"{FRAGMENT_ROOT} pre")
    assert "background" not in card
    assert "box-shadow" not in card
    assert card["border-radius"] == "16px"


def test_tertiary_text_is_never_used() -> None:
    assert "tertiary" not in document_css() + fragment_css()


def test_the_fragment_has_only_scoped_selectors() -> None:
    rules = _rules(fragment_css())
    assert rules
    for selectors, _ in rules:
        assert all(s == FRAGMENT_ROOT or s.startswith(FRAGMENT_ROOT + " ") for s in selectors)
    assert "@" not in fragment_css()


def test_the_fragment_sets_no_text_or_page_colour_outside_the_badge() -> None:
    for selectors, declarations in _rules(fragment_css()):
        if selectors == [f"{FRAGMENT_ROOT} .sf-badge"]:
            continue
        assert "color" not in declarations or "currentColor" in declarations["color"]
        assert not any(p == "background" for p in declarations)
    assert "var(--sf-text" not in fragment_css()
    assert "var(--sf-surface" not in fragment_css()
    assert "--sf-warning:currentColor;" in fragment_css().splitlines()[0]


def test_the_fragment_draws_its_greys_from_the_inherited_colour() -> None:
    label = _declarations(fragment_css(), f"{FRAGMENT_ROOT} h2")
    assert label["color"] == "color-mix(in srgb,currentColor 60%,transparent)"
    assert label["border-bottom"] == "1px solid color-mix(in srgb,currentColor 29%,transparent)"


@given(
    channels=st.tuples(*[st.integers(0, 255)] * 3),
    alpha=st.floats(0, 1),
    base=st.tuples(*[st.integers(0, 255)] * 3),
)
def test_flatten_colour_stays_between_the_two_colours(
    channels: tuple[int, int, int], alpha: float, base: tuple[int, int, int]
) -> None:
    under = "#{:02x}{:02x}{:02x}".format(*base)
    mixed = flatten_colour(f"rgba({channels[0]},{channels[1]},{channels[2]},{alpha:.3f})", under)
    got = tuple(int(mixed[i : i + 2], 16) for i in (1, 3, 5))
    for value, above, below in zip(got, channels, base, strict=True):
        assert min(above, below) <= value <= max(above, below)


def test_flatten_colour_leaves_an_opaque_colour_and_reads_rgb() -> None:
    assert flatten_colour("#0a84ff", "#000000") == "#0a84ff"
    assert flatten_colour("rgb(108,108,114)", "#ffffff") == "#6c6c72"
    assert flatten_colour("rgba(255,255,255,0)", "#102030") == "#102030"
    assert flatten_colour("rgba(255,255,255,1)", "#102030") == "#ffffff"


def test_the_statistics_values_are_numbers_without_a_marker_in_the_cells() -> None:
    assert '[data-section="statistics"] td+td' in document_css()
    assert '.sf-report [data-section="statistics"] td+td' in fragment_css()
