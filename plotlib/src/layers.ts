/**
 * The layer kinds of a panel as SVG elements.
 *
 * Each layer is placed with the panel's two position maps and nothing else: no limit, tick or
 * colour is derived from the data. A `Line` or `Points` layer is drawn at `scale * y + offset`,
 * the display transform its spec carries. A `Raster` is drawn as its extent, since
 * its colour mapping is not part of this widget.
 */

import { area, line } from "d3-shape";
import type { Position } from "./axis.js";
import { el, textNode, type SvgNode } from "./node.js";
import type {
  BandLayer,
  Dash,
  Layer,
  LineLayer,
  Marker,
  PathLayer,
  PointsLayer,
  RectLayer,
  RuleLayer,
  TextLayer,
} from "./spec.js";

/** Pixels per typographic point at the CSS resolution of 96 per inch. */
export const PX_PER_PT = 96 / 72;

/** Digits kept in a pixel coordinate. */
const DIGITS = 2;

/** Where a panel draws: its two position maps, pixel box and stroke width. */
export interface PanelFrame {
  readonly x: Position;
  readonly y: Position;
  readonly left: number;
  readonly right: number;
  readonly top: number;
  readonly bottom: number;
  readonly strokePx: number;
}

/**
 * Format a pixel coordinate.
 *
 * @param value - A coordinate in pixels.
 * @returns The value rounded to `DIGITS` decimals, without trailing zeros.
 */
export function px(value: number): string {
  return String(Number(value.toFixed(DIGITS)));
}

/**
 * Give the SVG dash pattern of a line style.
 *
 * @param dash - The style.
 * @param strokePx - Stroke width in pixels; the pattern scales with it.
 * @returns A `stroke-dasharray` value, or `none` for a solid line.
 */
export function dashArray(dash: Dash, strokePx: number): string {
  if (dash === "dashed") {
    return `${px(4 * strokePx)} ${px(2 * strokePx)}`;
  }
  return dash === "dotted" ? `${px(strokePx)} ${px(2 * strokePx)}` : "none";
}

/**
 * Give the drawn values of a trace after its display transform.
 *
 * @param layer - A line or points layer.
 * @returns `scale * y + offset` per point.
 */
export function drawnY(layer: LineLayer | PointsLayer): number[] {
  return layer.y.map((value) => layer.scale * value + layer.offset);
}

function pairs(xs: readonly number[], ys: readonly number[]): [number, number][] {
  return xs.map((x, index) => [x, ys[index] ?? Number.NaN]);
}

function stroke(color: string, dash: Dash, frame: PanelFrame): Record<string, string> {
  return {
    fill: "none",
    stroke: color,
    "stroke-width": px(frame.strokePx),
    "stroke-dasharray": dashArray(dash, frame.strokePx),
  };
}

function polyline(xs: readonly number[], ys: readonly number[], frame: PanelFrame): string {
  const path = line<[number, number]>()
    .defined(([x, y]) => Number.isFinite(frame.x(x)) && Number.isFinite(frame.y(y)))
    .x(([x]) => frame.x(x))
    .y(([, y]) => frame.y(y))
    .digits(DIGITS);
  return path(pairs(xs, ys)) ?? "";
}

function drawLine(layer: LineLayer, frame: PanelFrame): SvgNode {
  return el("path", {
    class: "sf-line",
    d: polyline(layer.x, drawnY(layer), frame),
    ...stroke(layer.color, layer.dash, frame),
  });
}

/**
 * Give the SVG element of one marker centred at a pixel position.
 *
 * @param marker - The shape.
 * @param cx - Centre, horizontal pixels.
 * @param cy - Centre, vertical pixels.
 * @param radius - Half the marker diameter in pixels.
 * @param color - Fill colour.
 * @returns A `circle`, `rect` or `path` element.
 */
export function markerNode(
  marker: Marker,
  cx: number,
  cy: number,
  radius: number,
  color: string,
): SvgNode {
  if (marker === "circle") {
    return el("circle", { cx: px(cx), cy: px(cy), r: px(radius), fill: color });
  }
  if (marker === "square") {
    const side = px(2 * radius);
    return el("rect", { x: px(cx - radius), y: px(cy - radius), width: side, height: side, fill: color });
  }
  const corners: [number, number][] = marker === "triangle"
    ? [[cx, cy - radius], [cx + radius, cy + radius], [cx - radius, cy + radius]]
    : [[cx, cy - radius], [cx + radius, cy], [cx, cy + radius], [cx - radius, cy]];
  const d = `M${corners.map(([x, y]) => `${px(x)},${px(y)}`).join("L")}Z`;
  return el("path", { d, fill: color });
}

function errorBar(x0: number, y0: number, x1: number, y1: number, color: string, frame: PanelFrame): SvgNode {
  return el("line", {
    x1: px(x0),
    y1: px(y0),
    x2: px(x1),
    y2: px(y1),
    stroke: color,
    "stroke-width": px(frame.strokePx / 2),
  });
}

function drawPoints(layer: PointsLayer, frame: PanelFrame): SvgNode {
  const ys = drawnY(layer);
  const radius = (layer.size * PX_PER_PT) / 2;
  const children: SvgNode[] = [];
  layer.x.forEach((x, index) => {
    const y = ys[index] ?? Number.NaN;
    const cx = frame.x(x);
    const cy = frame.y(y);
    const xErr = layer.x_err?.[index];
    const yErr = layer.y_err?.[index];
    if (xErr !== undefined) {
      children.push(errorBar(frame.x(x - xErr), cy, frame.x(x + xErr), cy, layer.color, frame));
    }
    if (yErr !== undefined) {
      const half = Math.abs(layer.scale) * yErr;
      children.push(errorBar(cx, frame.y(y - half), cx, frame.y(y + half), layer.color, frame));
    }
    children.push(markerNode(layer.marker, cx, cy, radius, layer.color));
  });
  return el("g", { class: "sf-points" }, children);
}

function drawBand(layer: BandLayer, frame: PanelFrame): SvgNode {
  const shape = area<number>()
    .x((index) => frame.x(layer.x[index] ?? Number.NaN))
    .y0((index) => frame.y(layer.y_low[index] ?? Number.NaN))
    .y1((index) => frame.y(layer.y_high[index] ?? Number.NaN))
    .digits(DIGITS);
  const d = shape(layer.x.map((_, index) => index)) ?? "";
  return el("path", { class: "sf-band", d, fill: layer.color, "fill-opacity": String(layer.alpha), stroke: "none" });
}

function drawRect(layer: RectLayer, frame: PanelFrame): SvgNode {
  const children = layer.x0.map((x0, index) => {
    const left = frame.x(x0);
    const right = frame.x(layer.x1[index] ?? x0);
    const low = frame.y(layer.y0[index] ?? 0);
    const high = frame.y(layer.y1[index] ?? 0);
    return el("rect", {
      x: px(Math.min(left, right)),
      y: px(Math.min(low, high)),
      width: px(Math.abs(right - left)),
      height: px(Math.abs(high - low)),
    });
  });
  return el("g", { class: "sf-rect", fill: layer.color, "fill-opacity": String(layer.alpha) }, children);
}

function drawRule(layer: RuleLayer, frame: PanelFrame): SvgNode {
  const horizontal = layer.orientation === "horizontal";
  const at = horizontal ? frame.y(layer.value) : frame.x(layer.value);
  return el("line", {
    class: "sf-rule",
    x1: px(horizontal ? frame.left : at),
    x2: px(horizontal ? frame.right : at),
    y1: px(horizontal ? at : frame.top),
    y2: px(horizontal ? at : frame.bottom),
    ...stroke(layer.color, layer.dash, frame),
  });
}

function drawPath(layer: PathLayer, frame: PanelFrame): SvgNode {
  const d = polyline(layer.x, layer.y, frame) + (layer.closed ? "Z" : "");
  return el("path", {
    class: "sf-path",
    d,
    ...stroke(layer.color, layer.dash, frame),
    fill: layer.fill ?? "none",
  });
}

const TEXT_ANCHOR = { left: "start", center: "middle", right: "end" } as const;

function drawText(layer: TextLayer, frame: PanelFrame): SvgNode {
  return textNode(
    {
      class: "sf-text",
      x: px(frame.x(layer.x)),
      y: px(frame.y(layer.y)),
      fill: layer.color,
      "text-anchor": TEXT_ANCHOR[layer.anchor],
    },
    layer.text,
  );
}

/**
 * Draw one layer of a panel.
 *
 * A raster is drawn as its bounding box in the text colour of the axes at 20 % opacity, so it
 * follows the front end's theme.
 *
 * @param layer - Any of the eight kinds.
 * @param frame - The panel's position maps and box.
 * @returns The layer's SVG element.
 */
export function drawLayer(layer: Layer, frame: PanelFrame): SvgNode {
  switch (layer.kind) {
    case "line":
      return drawLine(layer, frame);
    case "points":
      return drawPoints(layer, frame);
    case "band":
      return drawBand(layer, frame);
    case "rect":
      return drawRect(layer, frame);
    case "rule":
      return drawRule(layer, frame);
    case "path":
      return drawPath(layer, frame);
    case "text":
      return drawText(layer, frame);
    case "raster":
      return drawRect(
        { kind: "rect", label: layer.label, x0: [layer.x0], x1: [layer.x1], y0: [layer.y0], y1: [layer.y1], color: "currentColor", alpha: 0.2 },
        frame,
      );
  }
}
