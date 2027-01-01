/**
 * The anywidget front end of `spectrafit.show.widget.figure_view`.
 *
 * The model holds one trait, `spec`: the JSON of a resolved `FigureSpec`. `render` draws it as
 * SVG into the widget's element and draws again when the trait changes. Everything the widget
 * needs is bundled into this module; it loads nothing over the network at render.
 */

import { mount } from "./node.js";
import { figureScene } from "./scene.js";
import type { FigureSpec } from "./spec.js";

/** The part of the anywidget model this widget uses. */
export interface SpecModel {
  get(name: "spec"): string;
  on(event: "change:spec", callback: () => void): void;
  off(event: "change:spec", callback: () => void): void;
}

/** What anywidget passes to `render`. */
export interface RenderProps {
  readonly model: SpecModel;
  readonly el: HTMLElement;
}

let figures = 0;

/**
 * Read a spec from its JSON text.
 *
 * @param text - `FigureSpec.model_dump_json()` output.
 * @returns The figure.
 * @throws Error if the text is not an object with a `panels` list.
 */
export function parseSpec(text: string): FigureSpec {
  const parsed: unknown = JSON.parse(text);
  if (typeof parsed !== "object" || parsed === null || !Array.isArray((parsed as { panels?: unknown }).panels)) {
    throw new Error("the widget needs a FigureSpec with a panels list");
  }
  return parsed as FigureSpec;
}

/**
 * Draw the model's figure into the element, and again on every change of the spec.
 *
 * @param props - The anywidget model and the element to draw into.
 * @returns A cleanup that stops listening to the model.
 */
export function render({ model, el }: RenderProps): () => void {
  const draw = (): void => {
    figures += 1;
    const scene = figureScene(parseSpec(model.get("spec")), `sf-figure-${figures}`);
    el.replaceChildren(mount(scene, el.ownerDocument));
  };
  draw();
  model.on("change:spec", draw);
  return () => model.off("change:spec", draw);
}

export default { render };
