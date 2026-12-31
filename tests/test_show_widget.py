"""The notebook and report widget draws the limits and ticks of the CLI.

Python and the d3 front end meet in the golden figures under ``plotlib/test/``: this file checks
that the matplotlib axes of the CLI, the ``spec`` trait the widget sends and the committed golden
JSON hold the same limits and tick values as equal arrays; ``plotlib/test/scene.test.ts``
(``npm test``) checks that the widget draws exactly the limits and ticks of the same golden JSON.
A golden file that drifts from the spec fails here; rewrite it with the snippet in
`_golden_text`. The bundle is checked for its sha256, for code that could reach the network,
and for coming from the npm lockfile only.
"""

import json
import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from pydantic import JsonValue, TypeAdapter
from tests.test_show_mpl import _all_kinds, _log_two_panel

from spectrafit.prep.mask import XRange
from spectrafit.show import _widget_esm, widget
from spectrafit.show.build import build, span
from spectrafit.show.cues import DASHES, MARKERS, SeriesName, build_named, shapes
from spectrafit.show.draft import AxisDraft, FigureDraft, LineDraft, PanelDraft, PointsDraft
from spectrafit.show.mpl import draw
from spectrafit.show.palette import PALETTE
from spectrafit.show.spec import FigureError, FigureSpec
from spectrafit.show.widget import figure_view, sent_spec, widget_esm


def _span_figure() -> FigureSpec:
    """Build points on a logarithmic y axis with a marked range.

    Returns:
        FigureSpec: 41 points, of which 11 to 17 lie in the range; no point is near its ends.
    """
    x = [100.0 + 0.5 * k for k in range(41)]
    panel = PanelDraft(
        x=AxisDraft(label="energy", unit="eV"),
        y=AxisDraft(label="intensity", unit="counts", scale="log"),
        layers=(PointsDraft(x=tuple(x), y=tuple(1000.0 / (1.0 + (v - 110.0) ** 2) for v in x)),),
    )
    figure = build(FigureDraft(panels=(panel,), description="a marked range"))
    return span(figure, XRange(lo=105.2, hi=108.9), label="roi")


REPO: Final = Path(__file__).resolve().parents[1]
PLOTLIB: Final = REPO / "plotlib"


def _series_cues() -> FigureSpec:
    """Build three curves and two point clouds, each with its own second cue.

    Returns:
        FigureSpec: The curves differ in dash, the clouds in marker, and each of the five has its
            name written at it.
    """
    names = ("cold", "warm", "hot", "first run", "second run")
    x = tuple(float(k) for k in range(9))
    dashes = shapes(3, DASHES, 1)
    markers = shapes(2, MARKERS, 1)
    layers = (
        *(
            LineDraft(x=x, y=tuple(4.0 * k + v / 4.0 for v in x), color=PALETTE[k], dash=dash)
            for k, dash in enumerate(dashes)
        ),
        *(
            PointsDraft(x=x, y=tuple(4.0 * k + v / 4.0 for v in x), color=PALETTE[k], marker=marker)
            for k, marker in enumerate(markers, start=3)
        ),
    )
    panel = PanelDraft(
        x=AxisDraft(label="energy", unit="eV"),
        y=AxisDraft(label="intensity", unit="counts"),
        layers=layers,
    )
    draft = FigureDraft(panels=(panel,), description="five series told apart without colour")
    return build_named(
        draft, {0: tuple(SeriesName(layers=(k,), name=name) for k, name in enumerate(names))}
    )


GOLDEN: Final[dict[str, Callable[[], FigureSpec]]] = {
    "log-two-panel": _log_two_panel,
    "all-kinds": _all_kinds,
    "span": _span_figure,
    "series-cues": _series_cues,
}
WIDGET_LINE_BUDGET: Final = 1500
"""Own widget code is at most 1 500 lines."""

JSON: Final = TypeAdapter[JsonValue](JsonValue)


def _golden_text(spec: FigureSpec) -> str:
    """Give the text of a golden file: the spec's JSON, indented.

    Rewrite a golden file with ``uv run python -c "from pathlib import Path; from
    tests.test_show_widget import GOLDEN, _golden_text; [Path(f'plotlib/test/golden-{n}.json')
    .write_text(_golden_text(m())) for n, m in GOLDEN.items()]"``.

    Args:
        spec (FigureSpec): The golden figure.

    Returns:
        str: The JSON the widget receives, indented by two, with a final newline.
    """
    return json.dumps(json.loads(spec.model_dump_json()), indent=2) + "\n"


DATA_RTOL: Final = 1e-12
"""Relative tolerance of a golden data value: libm differs in the last bit between macOS and
Linux; limits, ticks and labels stay exact."""


def _same(sent: JsonValue, golden: JsonValue) -> bool:
    """Tell whether two golden figures agree: floats to `DATA_RTOL`, everything else exactly.

    Args:
        sent (JsonValue): The spec the widget sends.
        golden (JsonValue): The committed golden figure.

    Returns:
        bool: True when they agree.
    """
    match sent, golden:
        case dict(), dict():
            return sent.keys() == golden.keys() and all(_same(sent[k], golden[k]) for k in sent)
        case list(), list():
            return len(sent) == len(golden) and all(map(_same, sent, golden))
        case float(), float():
            return math.isclose(sent, golden, rel_tol=DATA_RTOL, abs_tol=DATA_RTOL)
        case _:
            return sent == golden


def _axis(panel: JsonValue, name: str) -> dict[str, JsonValue]:
    assert isinstance(panel, dict)
    axis = panel[name]
    assert isinstance(axis, dict)
    return axis


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_the_golden_figure_has_the_ticks_and_limits_of_the_cli(name: str) -> None:
    spec = GOLDEN[name]()
    figure = draw(spec)
    figure.canvas.draw()
    sent = JSON.validate_json(sent_spec(figure_view(spec)))
    golden = JSON.validate_json((PLOTLIB / "test" / f"golden-{name}.json").read_text("utf-8"))
    assert _same(sent, golden), f"plotlib/test/golden-{name}.json drifted; see _golden_text"
    assert isinstance(sent, dict)
    assert isinstance(golden, dict)
    panels = sent["panels"]
    golden_panels = golden["panels"]
    assert isinstance(panels, list)
    assert isinstance(golden_panels, list)
    for panel, kept in zip(panels, golden_panels, strict=True):
        for name_ in ("x", "y"):
            assert _axis(panel, name_) == _axis(kept, name_), "limits and ticks are exact"
    assert isinstance(panels, list)
    assert len(panels) == len(spec.panels)
    for ax, panel in zip(figure.axes[: len(panels)], panels, strict=True):
        x, y = _axis(panel, "x"), _axis(panel, "y")
        np.testing.assert_array_equal(ax.get_xlim(), [x["lo"], x["hi"]])
        np.testing.assert_array_equal(ax.get_ylim(), [y["lo"], y["hi"]])
        np.testing.assert_array_equal(ax.get_xticks(), x["ticks"])
        np.testing.assert_array_equal(ax.get_yticks(), y["ticks"])
        assert [t.get_text() for t in ax.get_xticklabels()] == x["tick_labels"]
        assert [t.get_text() for t in ax.get_yticklabels()] == y["tick_labels"]


def test_the_view_sends_the_spec_and_runs_the_bundle() -> None:
    spec = _log_two_panel()
    view = figure_view(spec)
    assert FigureSpec.model_validate_json(sent_spec(view)) == spec
    assert view.get_state("spec")["spec"] == spec.model_dump_json()
    assert view.get_state("_esm")["_esm"] == widget_esm()
    assert widget_esm().startswith(("var ", "function ", "const ", "let "))


def test_a_bundle_that_does_not_match_its_sha256_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(widget, "ESM_SHA256", "0" * 64)
    with pytest.raises(FigureError, match="npm run bundle"):
        widget_esm()


def test_the_bundle_loads_nothing_over_the_network() -> None:
    code = widget_esm()
    urls = set(re.findall(r"[a-z][a-z0-9+.-]*://[^\s\"'`)]*", code))
    assert urls <= {"http://www.w3.org/2000/svg"}
    assert re.search(r"\bimport\s*[(\"'{*]|\bimport\s+[\w$]+\s+from\b", code) is None
    for name in ("fetch", "XMLHttpRequest", "WebSocket", "EventSource", "importScripts"):
        assert re.search(rf"\b{name}\b", code) is None, name
    assert "sendBeacon" not in code


def test_every_npm_package_is_locked_to_the_registry_with_a_hash() -> None:
    lock = json.loads((REPO / "package-lock.json").read_text("utf-8"))
    packages = {path: entry for path, entry in lock["packages"].items() if path}
    assert packages
    for path, entry in packages.items():
        assert entry["resolved"].startswith("https://registry.npmjs.org/"), path
        assert entry["integrity"].startswith("sha512-"), path


def test_every_bundled_package_is_locked_and_ships_its_licence() -> None:
    lock = json.loads((REPO / "package-lock.json").read_text("utf-8"))["packages"]
    licences = "\n".join(_widget_esm.LICENSES)
    assert "d3-scale" in _widget_esm.BUNDLED_PACKAGES
    for name in _widget_esm.BUNDLED_PACKAGES:
        assert name.startswith("d3-"), name
        version = lock[f"node_modules/{name}"]["version"]
        assert f"{name} {version} (ISC)" in licences
    assert licences.count("Permission to use, copy, modify") == len(_widget_esm.BUNDLED_PACKAGES)


@pytest.mark.structural
def test_the_widget_never_asks_d3_for_ticks_or_rounded_limits() -> None:
    sources = sorted((PLOTLIB / "src").glob("*.ts"))
    assert sources
    for path in sources:
        text = path.read_text("utf-8")
        for call in (".ticks(", ".nice(", ".tickFormat(", "axisBottom", "axisLeft", "d3-axis"):
            assert call not in text, f"{path.name}: {call}"


@pytest.mark.structural
def test_own_widget_code_is_within_the_line_budget() -> None:
    own = [*sorted((PLOTLIB / "src").glob("*.ts")), REPO / "src/spectrafit/show/widget.py"]
    lines = sum(len(path.read_text("utf-8").splitlines()) for path in own)
    assert 0 < lines <= WIDGET_LINE_BUDGET
