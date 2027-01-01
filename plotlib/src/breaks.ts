/**
 * The layers of a panel without what lies in an axis break, by the rules of
 * `spectrafit.show.breaks`.
 *
 * A break is narrow on the page, so the markers and steep lines of the values it leaves out would
 * spill over its edges and look like data; they are taken out and not only clipped.
 */

import type { AxisSpec, Layer, LineLayer, Panel, PointsLayer, RectLayer } from "./spec.js";

/** Index of the break with `lo < value < hi`, or -1; the ends of a break are shown. */
function cutOf(value: number, axis: AxisSpec): number {
  return (axis.breaks ?? []).findIndex((cut) => cut.lo < value && value < cut.hi);
}

/** Whether a break holds a whole range of values, its ends included. */
function within(axis: AxisSpec, one: number, other: number): boolean {
  const [low, high] = [Math.min(one, other), Math.max(one, other)];
  return (axis.breaks ?? []).some((cut) => cut.lo <= low && high <= cut.hi);
}

/** The points of a trace as drawn, after its display transform. */
function drawnPoints(layer: LineLayer | PointsLayer): [number, number][] {
  return layer.x.map((x, i) => [x, layer.scale * (layer.y[i] as number) + layer.offset]);
}

/** A line cut at every segment that a break holds from end to end; the first piece keeps the label. */
function linePieces(panel: Panel, layer: LineLayer): Layer[] {
  const points = drawnPoints(layer);
  const starts = [0];
  points.forEach(([x, y], i) => {
    const before = points[i - 1];
    if (before && (within(panel.x, before[0], x) || within(panel.y, before[1], y))) starts.push(i);
  });
  return starts
    .map((start, k): [number, number] => [start, starts[k + 1] ?? points.length])
    .filter(([start, stop]) => stop - start > 1)
    .map(([start, stop], k) => ({
      ...layer,
      label: k === 0 ? layer.label : null,
      x: layer.x.slice(start, stop),
      y: layer.y.slice(start, stop),
    }));
}

/** The points outside every break, with their error bars. */
function pointsLeft(panel: Panel, layer: PointsLayer): Layer[] {
  const shown = drawnPoints(layer).map(([x, y]) => cutOf(x, panel.x) === -1 && cutOf(y, panel.y) === -1);
  const keep = (values: readonly number[]): number[] => values.filter((_, i) => shown[i]);
  if (!shown.includes(true)) return [];
  const bars = { x_err: layer.x_err && keep(layer.x_err), y_err: layer.y_err && keep(layer.y_err) };
  return [{ ...layer, x: keep(layer.x), y: keep(layer.y), ...bars }];
}

/** The rectangles that no break holds with their whole width or height. */
function rectsLeft(panel: Panel, layer: RectLayer): Layer[] {
  const at = (values: readonly number[], i: number): number => values[i] as number;
  const shown = layer.x0.map(
    (_, i) =>
      !within(panel.x, at(layer.x0, i), at(layer.x1, i)) && !within(panel.y, at(layer.y0, i), at(layer.y1, i)),
  );
  const keep = (values: readonly number[]): number[] => values.filter((_, i) => shown[i]);
  if (!shown.includes(true)) return [];
  return [{ ...layer, x0: keep(layer.x0), x1: keep(layer.x1), y0: keep(layer.y0), y1: keep(layer.y1) }];
}

/**
 * Give what is drawn of the layers of a panel.
 *
 * @param panel - The panel.
 * @returns The layers themselves without a break; otherwise lines in pieces, and without the
 *   points, rectangles, rules and texts that lie in a break. Bands and paths stay whole.
 */
export function visibleLayers(panel: Panel): readonly Layer[] {
  if (!panel.x.breaks?.length && !panel.y.breaks?.length) return panel.layers;
  return panel.layers.flatMap((layer): Layer[] => {
    switch (layer.kind) {
      case "line":
        return linePieces(panel, layer);
      case "points":
        return pointsLeft(panel, layer);
      case "rect":
        return rectsLeft(panel, layer);
      case "rule":
        return cutOf(layer.value, layer.orientation === "horizontal" ? panel.y : panel.x) === -1 ? [layer] : [];
      case "text":
        return cutOf(layer.x, panel.x) === -1 && cutOf(layer.y, panel.y) === -1 ? [layer] : [];
      default:
        return [layer];
    }
  });
}
