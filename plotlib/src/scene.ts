/**
 * A `FigureSpec` as one SVG element tree: panel grid, axes with the spec's ticks, and layers.
 *
 * The figure has the spec's physical size at 96 CSS pixels per inch. Columns share the width
 * equally and rows follow `row_ratios`, as in the matplotlib path. Each panel reserves fixed
 * margins in units of the font size for tick labels and titles. Every axis group carries its
 * limits as `data-lo`/`data-hi` and every tick its value as `data-value`, written with
 * `String(number)`, the shortest text that reads back as the same double, so a test compares
 * the drawn values with the spec as equal arrays.
 */

import { axisTitle, drawnAxis, type DrawnAxis } from "./axis.js";
import { visibleLayers } from "./breaks.js";
import { drawLayer, px, PX_PER_PT, type PanelFrame } from "./layers.js";
import { el, SVG_NS, textNode, type SvgNode } from "./node.js";
import type { FigureSpec, Panel } from "./spec.js";

/** Pixels per millimetre at the CSS resolution of 96 per inch. */
export const PX_PER_MM = 96 / 25.4;

/** Panel margins in multiples of the font size: room for tick labels and axis titles. */
export const MARGIN_EM = { left: 4.5, right: 1, top: 1, bottom: 3.2 } as const;

/** Tick length in multiples of the font size. */
const TICK_EM = 0.35;

/**
 * Colour of axis lines, ticks and labels: the text colour of the root `svg`, set by `THEME`.
 */
const INK = "currentColor";

/**
 * Text and background colour of the figure from the front end's theme.
 *
 * VS Code sets `--vscode-*` and JupyterLab `--jp-*` variables in the notebook output; a page with
 * neither gets SpectraFit's light text and card colours. Both are set on the same
 * element, so the axes never take a dark theme's light ink onto a light background. The colours
 * of the layers stay the spec's.
 */
const THEME =
  "color: var(--vscode-editor-foreground, var(--jp-ui-font-color1, #000000)); " +
  "background: var(--vscode-editor-background, var(--jp-layout-color0, #ffffff))";

/** Half length of a break slash along and across the axis, in multiples of the font size. */
const SLASH_EM = { along: 0.175, across: 0.5 } as const;

/** The pixel box of one panel. */
export interface PanelBox {
  readonly left: number;
  readonly right: number;
  readonly top: number;
  readonly bottom: number;
}

/**
 * Give the plot box of a panel in figure pixels.
 *
 * @param spec - The figure: size, grid and row ratios.
 * @param panel - The panel; its row and column pick the cell.
 * @param fontPx - Font size in pixels; margins scale with it.
 * @returns The box inside the cell's margins.
 */
export function panelBox(spec: FigureSpec, panel: Panel, fontPx: number): PanelBox {
  const width = spec.width_mm * PX_PER_MM;
  const height = spec.height_mm * PX_PER_MM;
  const cellWidth = width / spec.cols;
  const total = spec.row_ratios.reduce((sum, ratio) => sum + ratio, 0);
  const above = spec.row_ratios.slice(0, panel.row).reduce((sum, ratio) => sum + ratio, 0);
  const rowTop = (height * above) / total;
  const rowHeight = (height * (spec.row_ratios[panel.row] ?? 0)) / total;
  return {
    left: panel.col * cellWidth + MARGIN_EM.left * fontPx,
    right: (panel.col + 1) * cellWidth - MARGIN_EM.right * fontPx,
    top: rowTop + MARGIN_EM.top * fontPx,
    bottom: rowTop + rowHeight - MARGIN_EM.bottom * fontPx,
  };
}

/** The axis line in its parts and a slash at both ends of every gap, for either axis. */
function axisLineNodes(axis: DrawnAxis, name: "x" | "y", box: PanelBox, fontPx: number): SvgNode[] {
  const stroke = (from: readonly [number, number], to: readonly [number, number], kind: string): SvgNode => {
    const [a, b] = name === "x" ? [from, to] : [[from[1], from[0]] as const, [to[1], to[0]] as const];
    return el("line", { class: kind, x1: px(a[0]), x2: px(b[0]), y1: px(a[1]), y2: px(b[1]), stroke: INK });
  };
  const side = name === "x" ? box.bottom : box.left;
  const [along, across] = [SLASH_EM.along * fontPx, SLASH_EM.across * fontPx];
  const ends = axis.parts.flat().slice(1, -1);
  return [
    ...axis.parts.map(([from, to]) => stroke([from, side], [to, side], "sf-axis-line")),
    ...ends.map((end) => stroke([end - along, side + across], [end + along, side - across], "sf-axis-break")),
  ];
}

function xAxisNode(axis: DrawnAxis, box: PanelBox, title: string, fontPx: number): SvgNode {
  const tick = TICK_EM * fontPx;
  const ticks = axis.ticks.map((t) =>
    el("g", { class: "sf-tick", "data-value": String(t.value), transform: `translate(${px(t.px)},${px(box.bottom)})` }, [
      el("line", { y2: px(tick), stroke: INK }),
      textNode({ y: px(tick + fontPx), "text-anchor": "middle" }, t.label),
    ]),
  );
  return el("g", { class: "sf-axis", "data-axis": "x", "data-lo": String(axis.lo), "data-hi": String(axis.hi) }, [
    ...axisLineNodes(axis, "x", box, fontPx),
    ...ticks,
    textNode(
      { class: "sf-title", x: px((box.left + box.right) / 2), y: px(box.bottom + 2.6 * fontPx), "text-anchor": "middle" },
      title,
    ),
  ]);
}

function yAxisNode(axis: DrawnAxis, box: PanelBox, title: string, fontPx: number): SvgNode {
  const tick = TICK_EM * fontPx;
  const ticks = axis.ticks.map((t) =>
    el("g", { class: "sf-tick", "data-value": String(t.value), transform: `translate(${px(box.left)},${px(t.px)})` }, [
      el("line", { x2: px(-tick), stroke: INK }),
      textNode({ x: px(-tick - 0.2 * fontPx), dy: "0.32em", "text-anchor": "end" }, t.label),
    ]),
  );
  const middle = (box.top + box.bottom) / 2;
  const across = box.left - 3.9 * fontPx;
  return el("g", { class: "sf-axis", "data-axis": "y", "data-lo": String(axis.lo), "data-hi": String(axis.hi) }, [
    ...axisLineNodes(axis, "y", box, fontPx),
    ...ticks,
    textNode(
      { class: "sf-title", transform: `translate(${px(across)},${px(middle)}) rotate(-90)`, "text-anchor": "middle", dy: "0.71em" },
      title,
    ),
  ]);
}

/**
 * Draw one panel: layers clipped to the parts of the axes that show values, then the two axes.
 *
 * @param spec - The figure.
 * @param panel - The panel.
 * @param index - Panel index, for a unique clip id.
 * @param idPrefix - Prefix that keeps clip ids unique on a page with several figures.
 * @returns The panel group.
 */
export function panelNode(spec: FigureSpec, panel: Panel, index: number, idPrefix: string): SvgNode {
  const fontPx = spec.font_size_pt * PX_PER_PT;
  const box = panelBox(spec, panel, fontPx);
  const x = drawnAxis(panel.x, [box.left, box.right]);
  const y = drawnAxis(panel.y, [box.bottom, box.top]);
  const frame: PanelFrame = { ...box, x: x.position, y: y.position, strokePx: spec.line_width_pt * PX_PER_PT };
  const clipId = `${idPrefix}-clip-${index}`;
  const clipRects = x.parts.flatMap(([left, right]) =>
    y.parts.map(([bottom, top]) =>
      el("rect", { x: px(left), y: px(top), width: px(right - left), height: px(bottom - top) }),
    ),
  );
  return el("g", { class: "sf-panel", "data-row": String(panel.row), "data-col": String(panel.col) }, [
    el("clipPath", { id: clipId }, clipRects),
    el("g", { class: "sf-layers", "clip-path": `url(#${clipId})` }, visibleLayers(panel).map((layer) => drawLayer(layer, frame))),
    xAxisNode(x, box, axisTitle(panel.x), fontPx),
    yAxisNode(y, box, axisTitle(panel.y), fontPx),
  ]);
}

/**
 * Draw a whole figure as one `svg` element tree.
 *
 * @param spec - The resolved figure.
 * @param idPrefix - Prefix of the clip ids, unique per figure on a page.
 * @returns The root `svg` element with the spec's size and its description as accessible name.
 */
export function figureScene(spec: FigureSpec, idPrefix: string): SvgNode {
  const width = px(spec.width_mm * PX_PER_MM);
  const height = px(spec.height_mm * PX_PER_MM);
  return el(
    "svg",
    {
      xmlns: SVG_NS,
      width,
      height,
      viewBox: `0 0 ${width} ${height}`,
      role: "img",
      "aria-label": spec.description,
      "font-family": "sans-serif",
      "font-size": px(spec.font_size_pt * PX_PER_PT),
      fill: INK,
      style: THEME,
    },
    spec.panels.map((panel, index) => panelNode(spec, panel, index, idPrefix)),
  );
}
