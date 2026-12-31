/**
 * The resolved figure the widget draws: a TypeScript mirror of `spectrafit.show.spec`.
 *
 * The Python models are the truth; these types only name the JSON that
 * `FigureSpec.model_dump_json()` writes. Limits, tick values, tick labels and colours are
 * numbers and text here, so the widget never computes one. The types are written by hand and
 * kept to the fields the widget reads.
 */

/** Line style, a second cue next to colour. */
export type Dash = "solid" | "dashed" | "dotted";

/** Point shape, a second cue next to colour. */
export type Marker = "circle" | "square" | "triangle" | "diamond";

/** A polyline through `(x, y)`; the drawn value is `scale * y + offset`. */
export interface LineLayer {
  readonly kind: "line";
  readonly label: string | null;
  readonly x: readonly number[];
  readonly y: readonly number[];
  readonly color: string;
  readonly dash: Dash;
  readonly scale: number;
  readonly offset: number;
}

/** Markers at `(x, y)` with optional symmetric error bars in data units. */
export interface PointsLayer {
  readonly kind: "points";
  readonly label: string | null;
  readonly x: readonly number[];
  readonly y: readonly number[];
  readonly color: string;
  readonly marker: Marker;
  readonly size: number;
  readonly scale: number;
  readonly offset: number;
  readonly x_err: readonly number[] | null;
  readonly y_err: readonly number[] | null;
}

/** The area between two curves. */
export interface BandLayer {
  readonly kind: "band";
  readonly label: string | null;
  readonly x: readonly number[];
  readonly y_low: readonly number[];
  readonly y_high: readonly number[];
  readonly color: string;
  readonly alpha: number;
}

/** Axis-aligned rectangles in data coordinates. */
export interface RectLayer {
  readonly kind: "rect";
  readonly label: string | null;
  readonly x0: readonly number[];
  readonly x1: readonly number[];
  readonly y0: readonly number[];
  readonly y1: readonly number[];
  readonly color: string;
  readonly alpha: number;
}

/** A reference line across the whole panel. */
export interface RuleLayer {
  readonly kind: "rule";
  readonly label: string | null;
  readonly orientation: "horizontal" | "vertical";
  readonly value: number;
  readonly color: string;
  readonly dash: Dash;
}

/** A 2-D grid drawn as an image; only its extent is used by this widget so far. */
export interface RasterLayer {
  readonly kind: "raster";
  readonly label: string | null;
  readonly x0: number;
  readonly x1: number;
  readonly y0: number;
  readonly y1: number;
  readonly cmap: string;
}

/** A polyline or polygon in data coordinates. */
export interface PathLayer {
  readonly kind: "path";
  readonly label: string | null;
  readonly x: readonly number[];
  readonly y: readonly number[];
  readonly closed: boolean;
  readonly color: string;
  readonly fill: string | null;
  readonly dash: Dash;
}

/** A text at a data position, already formatted. */
export interface TextLayer {
  readonly kind: "text";
  readonly label: string | null;
  readonly x: number;
  readonly y: number;
  readonly text: string;
  readonly color: string;
  readonly anchor: "left" | "center" | "right";
}

/** The closed union of the eight layer kinds. */
export type Layer =
  | LineLayer
  | PointsLayer
  | BandLayer
  | RectLayer
  | RuleLayer
  | RasterLayer
  | PathLayer
  | TextLayer;

/** A range of values an axis leaves out; without a mark the figure is refused. */
export interface AxisBreak {
  readonly lo: number;
  readonly hi: number;
  readonly mark: "slashes" | null;
}

/** One resolved axis: limits, ticks and tick labels as Python resolved them. */
export interface AxisSpec {
  readonly label: string;
  readonly unit: string | null;
  readonly scale: "linear" | "log";
  readonly lo: number;
  readonly hi: number;
  readonly ticks: readonly number[];
  readonly tick_labels: readonly string[];
  /** Python leaves the field out when the axis has no break. */
  readonly breaks?: readonly AxisBreak[] | undefined;
}

/** One plot area in a grid cell, its layers drawn bottom first. */
export interface Panel {
  readonly x: AxisSpec;
  readonly y: AxisSpec;
  readonly layers: readonly Layer[];
  readonly row: number;
  readonly col: number;
}

/** The resolved figure. */
export interface FigureSpec {
  readonly width_mm: number;
  readonly height_mm: number;
  readonly rows: number;
  readonly cols: number;
  readonly row_ratios: readonly number[];
  readonly panels: readonly Panel[];
  readonly font_size_pt: number;
  readonly line_width_pt: number;
  readonly description: string;
}
