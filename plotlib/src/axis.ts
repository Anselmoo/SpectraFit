/**
 * Axis drawing from resolved numbers: the widget draws exactly the limits and ticks of the spec.
 *
 * Python resolves every limit, tick value and tick label once and carries them in the spec.
 * Here a d3 scale is only a position map from `[lo, hi]` to the panel's pixel range:
 * the domain is set to the two limits as given and the ticks are the spec's values with the
 * spec's labels. The scale's own tick generator and domain rounding are never called, so the
 * drawn axis has the limits and ticks of the matplotlib path exactly. An axis with breaks is
 * drawn in parts of one scale with a gap for each break, by the rule of `page_knots` in
 * `spectrafit.show.breaks`.
 */

import { scaleLinear, scaleLog } from "d3-scale";
import type { AxisSpec } from "./spec.js";

/** Part of the axis length a break keeps, as `BREAK_GAP` in `spectrafit.show.breaks`. */
const BREAK_GAP = 0.02;

/** A pixel position for a data value on one axis. */
export type Position = (value: number) => number;

/** One drawn tick: the spec's value and label at its pixel position. */
export interface DrawnTick {
  readonly value: number;
  readonly label: string;
  readonly px: number;
}

/** What the widget draws for one axis: the spec's limits and ticks, each placed in pixels. */
export interface DrawnAxis {
  readonly lo: number;
  readonly hi: number;
  readonly ticks: readonly DrawnTick[];
  readonly position: Position;
  /** Pixel positions of the ends of each part that shows values; one part without a break. */
  readonly parts: readonly (readonly [number, number])[];
}

/** The limits and break ends of an axis, and the place of each as a fraction of its length. */
function pageKnots(axis: AxisSpec): { knots: number[]; places: number[] } {
  const breaks = axis.breaks ?? [];
  for (const cut of breaks) {
    if (cut.mark === null) throw new Error(`the axis leaves out ${cut.lo} to ${cut.hi} and has no mark`);
  }
  const knots = [axis.lo, ...breaks.flatMap((cut) => [cut.lo, cut.hi]), axis.hi];
  const width = (part: number): number => (knots[2 * part + 1] as number) - (knots[2 * part] as number);
  const parts = Array.from({ length: breaks.length + 1 }, (_, part) => part);
  const share = (1 - BREAK_GAP * breaks.length) / parts.reduce((sum, part) => sum + width(part), 0);
  const places = [0];
  for (const part of parts) {
    const end = (places[places.length - 1] as number) + share * width(part);
    places.push(end, end + BREAK_GAP);
  }
  return { knots, places: [...places.slice(0, -2), 1] };
}

/**
 * Map an axis onto a pixel range, with the spec's limits as the ends of the domain, unchanged.
 *
 * @param axis - The resolved axis.
 * @param range - Pixel positions of `lo` and `hi`; for a vertical axis the first is the bottom.
 * @returns The position map of a linear or log scale, linear in parts when the axis has breaks.
 * @throws Error if a break has no mark.
 */
export function axisPosition(axis: AxisSpec, range: readonly [number, number]): Position {
  const scale = axis.scale === "log" ? scaleLog() : scaleLinear();
  const { knots, places } = pageKnots(axis);
  const last = places.length - 1;
  const at = (place: number, index: number): number =>
    index === 0 ? range[0] : index === last ? range[1] : range[0] + place * (range[1] - range[0]);
  scale.domain(knots).range(places.map(at));
  return (value: number): number => scale(value);
}

/**
 * Give the axis the widget draws: the spec's limits and every spec tick with its label.
 *
 * @param axis - The resolved axis.
 * @param range - Pixel positions of `lo` and `hi`.
 * @returns The limits as given, one tick per spec tick in spec order, and the position map.
 * @throws Error if the spec has a different number of ticks and labels, or a break has no mark.
 */
export function drawnAxis(axis: AxisSpec, range: readonly [number, number]): DrawnAxis {
  if (axis.ticks.length !== axis.tick_labels.length) {
    throw new Error(`${axis.ticks.length} ticks but ${axis.tick_labels.length} tick labels`);
  }
  const position = axisPosition(axis, range);
  const ticks = axis.ticks.map((value, index) => ({
    value,
    label: axis.tick_labels[index] ?? "",
    px: position(value),
  }));
  const knots = pageKnots(axis).knots.map(position);
  const parts = Array.from({ length: knots.length / 2 }, (_, part): [number, number] => [
    knots[2 * part] as number,
    knots[2 * part + 1] as number,
  ]);
  return { lo: axis.lo, hi: axis.hi, ticks, position, parts };
}

/**
 * Give an axis title: the label, then the unit in parentheses if it has one.
 *
 * @param axis - The resolved axis.
 * @returns `label (unit)`, or the label alone for a missing or empty unit, as the CLI draws it.
 */
export function axisTitle(axis: AxisSpec): string {
  return axis.unit === null || axis.unit === "" ? axis.label : `${axis.label} (${axis.unit})`;
}
