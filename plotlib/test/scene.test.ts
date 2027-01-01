/**
 * The widget draws exactly the limits and ticks of the spec.
 *
 * The golden JSON files beside this test are the `spec` trait the Python widget sends for the
 * golden figures; `tests/test_show_widget.py` checks that the matplotlib axes of the CLI hold
 * the same limits and ticks. Here the drawn scene is read back: every axis's `data-lo`/`data-hi`,
 * every tick's `data-value` and label, and each tick's pixel position.
 */

import { execFileSync } from "node:child_process";
import { readdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { axisPosition, axisTitle, drawnAxis } from "../src/axis.js";
import { visibleLayers } from "../src/breaks.js";
import { dashArray, drawLayer, markerNode, px, PX_PER_PT } from "../src/layers.js";
import { mount, toMarkup, type SvgNode } from "../src/node.js";
import { figureScene, panelBox, PX_PER_MM } from "../src/scene.js";
import type { AxisSpec, FigureSpec, Layer } from "../src/spec.js";
import { parseSpec, render, type SpecModel } from "../src/widget.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const GOLDEN = readdirSync(HERE).filter((name) => /^golden-.*\.json$/.test(name)).sort();

function golden(name: string): FigureSpec {
  return parseSpec(readFileSync(join(HERE, name), "utf8"));
}

function find(node: SvgNode, test: (n: SvgNode) => boolean): SvgNode[] {
  return [...(test(node) ? [node] : []), ...node.children.flatMap((child) => find(child, test))];
}

function byClass(node: SvgNode, name: string): SvgNode[] {
  return find(node, (n) => n.attrs["class"] === name);
}

function axisSpec(scale: "linear" | "log", lo: number, hi: number, ticks: number[]): AxisSpec {
  return { label: "energy", unit: "eV", scale, lo, hi, ticks, tick_labels: ticks.map(String) };
}

describe("golden figures", () => {
  it("are present", () => {
    expect(GOLDEN).toEqual(["golden-all-kinds.json", "golden-log-two-panel.json", "golden-series-cues.json", "golden-span.json"]);
  });

  for (const name of GOLDEN) {
    it(`${name}: draws the spec's limits and ticks as equal arrays`, () => {
      const spec = golden(name);
      const panels = byClass(figureScene(spec, "t"), "sf-panel");
      expect(panels).toHaveLength(spec.panels.length);
      spec.panels.forEach((panel, index) => {
        const axes = byClass(panels[index] as SvgNode, "sf-axis");
        expect(axes.map((a) => a.attrs["data-axis"])).toEqual(["x", "y"]);
        [panel.x, panel.y].forEach((axis, which) => {
          const drawn = axes[which] as SvgNode;
          expect([Number(drawn.attrs["data-lo"]), Number(drawn.attrs["data-hi"])]).toEqual([axis.lo, axis.hi]);
          const ticks = byClass(drawn, "sf-tick");
          expect(ticks.map((t) => Number(t.attrs["data-value"]))).toEqual([...axis.ticks]);
          expect(ticks.map((t) => find(t, (n) => n.tag === "text")[0]?.text)).toEqual([...axis.tick_labels]);
        });
      });
    });

    it(`${name}: places each tick where the limits put it`, () => {
      const spec = golden(name);
      const fontPx = spec.font_size_pt * (96 / 72);
      const panels = byClass(figureScene(spec, "t"), "sf-panel");
      spec.panels.forEach((panel, index) => {
        const box = panelBox(spec, panel, fontPx);
        const [xAxis, yAxis] = byClass(panels[index] as SvgNode, "sf-axis") as [SvgNode, SvgNode];
        const x = axisPosition(panel.x, [box.left, box.right]);
        const y = axisPosition(panel.y, [box.bottom, box.top]);
        expect(x(panel.x.lo)).toBe(box.left);
        expect(x(panel.x.hi)).toBe(box.right);
        expect(y(panel.y.lo)).toBe(box.bottom);
        expect(y(panel.y.hi)).toBe(box.top);
        expect(byClass(xAxis, "sf-tick").map((t) => t.attrs["transform"])).toEqual(
          panel.x.ticks.map((v) => `translate(${px(x(v))},${px(box.bottom)})`),
        );
        expect(byClass(yAxis, "sf-tick").map((t) => t.attrs["transform"])).toEqual(
          panel.y.ticks.map((v) => `translate(${px(box.left)},${px(y(v))})`),
        );
      });
    });
  }
});

describe("axes", () => {
  it("map the limits to the range ends and a log decade to equal steps", () => {
    const log = drawnAxis(axisSpec("log", 1, 100, [1, 10, 100]), [0, 200]);
    expect(log.ticks.map((t) => t.px)).toEqual([0, 100, 200]);
    expect([log.lo, log.hi]).toEqual([1, 100]);
    const linear = drawnAxis(axisSpec("linear", -3.95, 104.95, [0, 50, 100]), [10, 110]);
    expect(linear.position(-3.95)).toBe(10);
    expect(linear.position(104.95)).toBe(110);
    expect(linear.ticks.map((t) => t.value)).toEqual([0, 50, 100]);
    expect(linear.ticks.map((t) => t.label)).toEqual(["0", "50", "100"]);
  });

  it("refuses ticks without one label each", () => {
    const axis = { ...axisSpec("linear", 0, 1, [0, 1]), tick_labels: ["0"] };
    expect(() => drawnAxis(axis, [0, 1])).toThrow("2 ticks but 1 tick labels");
  });

  it("title the unit in parentheses, none for an empty or missing unit", () => {
    expect(axisTitle(axisSpec("linear", 0, 1, []))).toBe("energy (eV)");
    expect(axisTitle({ ...axisSpec("linear", 0, 1, []), unit: "" })).toBe("energy");
    expect(axisTitle({ ...axisSpec("linear", 0, 1, []), unit: null })).toBe("energy");
  });
});

describe("figure", () => {
  it("has the physical size of the spec and its description as accessible name", () => {
    const spec = golden("golden-log-two-panel.json");
    const root = figureScene(spec, "t");
    expect(root.attrs["width"]).toBe(px(spec.width_mm * PX_PER_MM));
    expect(root.attrs["height"]).toBe(px(spec.height_mm * PX_PER_MM));
    expect(root.attrs["aria-label"]).toBe(spec.description);
    expect(root.attrs["role"]).toBe("img");
  });

  it("follows the row ratios and clips each panel with its own id", () => {
    const spec = golden("golden-log-two-panel.json");
    const fontPx = spec.font_size_pt * (96 / 72);
    const [top, bottom] = spec.panels.map((p) => panelBox(spec, p, fontPx)) as [
      ReturnType<typeof panelBox>,
      ReturnType<typeof panelBox>,
    ];
    const height = spec.height_mm * PX_PER_MM;
    expect(bottom.top - top.top).toBeCloseTo((height * 3) / 4, 9);
    const clips = find(figureScene(spec, "fig"), (n) => n.tag === "clipPath").map((n) => n.attrs["id"]);
    expect(clips).toEqual(["fig-clip-0", "fig-clip-1"]);
  });

  it("draws a marked x range at the place matplotlib draws it, over the whole panel height", () => {
    // tests/test_prep_slice.py checks the drawing of matplotlib against the same file
    const spec = golden("golden-span.json");
    const panel = spec.panels[0] as FigureSpec["panels"][number];
    const [points, marked] = panel.layers;
    if (points?.kind !== "points" || marked?.kind !== "rect") throw new Error("points, then a rect");
    const box = panelBox(spec, panel, spec.font_size_pt * (96 / 72));
    const fraction = (value: number) => (value - panel.x.lo) / (panel.x.hi - panel.x.lo);
    const at = (value: number) => box.left + fraction(value) * (box.right - box.left);
    const drawn = byClass(figureScene(spec, "t"), "sf-rect")[0]?.children[0]?.attrs ?? {};
    const [left, width] = [Number(drawn["x"]), Number(drawn["width"])];
    const [top, height] = [Number(drawn["y"]), Number(drawn["height"])];
    const [x0, x1] = [marked.x0[0] as number, marked.x1[0] as number];
    expect(Math.abs(left - at(x0))).toBeLessThan(0.02);
    expect(Math.abs(left + width - at(x1))).toBeLessThan(0.02);
    expect(Math.abs(top - box.top)).toBeLessThan(0.02);
    expect(Math.abs(top + height - box.bottom)).toBeLessThan(0.02);
    const inside = points.x.flatMap((x, i) => (at(x) >= left && at(x) <= left + width ? [i] : []));
    expect(inside).toEqual([11, 12, 13, 14, 15, 16, 17]);
  });

  it("draws every layer kind of the all-kinds figure", () => {
    const root = figureScene(golden("golden-all-kinds.json"), "t");
    for (const name of ["sf-line", "sf-points", "sf-band", "sf-rect", "sf-rule", "sf-path", "sf-text"]) {
      expect(byClass(root, name).length, name).toBeGreaterThan(0);
    }
  });
});

describe("a second cue beside colour", () => {
  it("is drawn as the spec gives it: dash, marker and the name in the colour of its trace", () => {
    const spec = golden("golden-series-cues.json");
    const root = figureScene(spec, "t");
    const dashes = byClass(root, "sf-line").flatMap((n) => find(n, (m) => "stroke-dasharray" in m.attrs));
    expect(dashes.map((n) => n.attrs["stroke-dasharray"])).toEqual(
      (["solid", "dashed", "dotted"] as const).map((dash) => dashArray(dash, spec.line_width_pt * PX_PER_PT)),
    );
    const [circles, squares] = byClass(root, "sf-points") as [SvgNode, SvgNode];
    expect(find(circles, (n) => n.tag === "circle").length).toBe(9);
    expect(find(squares, (n) => n.tag === "rect").length).toBe(9);
    expect(find(squares, (n) => n.tag === "circle").length).toBe(0);
    const layers = spec.panels[0]?.layers ?? [];
    const traces = layers.flatMap((layer) => (layer.kind === "line" || layer.kind === "points" ? [layer.color] : []));
    const names = byClass(root, "sf-text");
    expect(names.map((n) => toMarkup(n).replace(/<[^>]*>/g, ""))).toEqual(["cold", "warm", "hot", "first run", "second run"]);
    expect(names.map((n) => n.attrs["fill"])).toEqual(traces);
  });
});

describe("a broken axis", () => {
  const cut = { lo: 20, hi: 80, mark: "slashes" } as const;
  const broken = (axis: "x" | "y", breaks: AxisSpec["breaks"]): FigureSpec => {
    const spec = golden("golden-span.json");
    const panel = spec.panels[0] as FigureSpec["panels"][number];
    const whole = axisSpec("linear", 0, 100, [0, 100]);
    const axes = { x: whole, y: whole, [axis]: { ...whole, breaks } };
    return { ...spec, panels: [{ ...panel, ...axes, layers: [] }] };
  };

  it("places values as matplotlib does and shows what is left out as a gap of 2 %", () => {
    const axis = drawnAxis({ ...axisSpec("linear", 0, 100, [0, 100]), breaks: [cut] }, [0, 1]);
    [-10, 0, 10, 50, 90, 100, 110].forEach((value, i) => {
      expect(axis.position(value)).toBeCloseTo([-0.245, 0, 0.245, 0.5, 0.755, 1, 1.245][i] as number, 12);
    });
    expect(axis.parts.flat().map((v) => Number(v.toFixed(12)))).toEqual([0, 0.49, 0.51, 1]);
    expect(drawnAxis(axisSpec("linear", 0, 100, []), [0, 1]).parts).toEqual([[0, 1]]);
  });

  it.each(["x", "y"] as const)("draws the %s axis in two parts with two slashes and clips the gap", (name) => {
    const root = figureScene(broken(name, [cut]), "t");
    const axis = byClass(root, "sf-axis").find((n) => n.attrs["data-axis"] === name) as SvgNode;
    expect(axis.children.filter((n) => n.attrs["class"] === "sf-axis-line")).toHaveLength(2);
    expect(byClass(axis, "sf-axis-break")).toHaveLength(2);
    expect(find(root, (n) => n.tag === "clipPath")[0]?.children).toHaveLength(2);
    const plain = figureScene(broken(name, undefined), "t");
    expect(byClass(plain, "sf-axis-break")).toHaveLength(0);
    expect(find(plain, (n) => n.tag === "clipPath")[0]?.children).toHaveLength(1);
  });

  it("leaves out what lies in the break, as matplotlib does", () => {
    // tests/test_show_axis_break.py::test_what_is_left_of_each_layer_kind has the same layers
    const trace = { color: "#000000", scale: 1, offset: 0 };
    const rule = { kind: "rule", label: null, color: "#000000", dash: "dashed" } as const;
    const text = { kind: "text", label: null, y: 1, color: "#000000", anchor: "left" } as const;
    const layers: Layer[] = [
      { ...trace, kind: "line", label: "a", x: [10, 30, 40, 70, 90], y: [1, 2, 3, 4, 5], dash: "solid" },
      { ...trace, kind: "points", label: null, x: [20, 50, 80], y: [1, 2, 3], x_err: [0.1, 0.2, 0.3], y_err: [1, 2, 3], marker: "circle", size: 3 },
      { ...trace, kind: "points", label: null, x: [30, 40], y: [1, 2], x_err: null, y_err: null, marker: "circle", size: 3 },
      { kind: "rect", label: null, x0: [0, 20, 70], x1: [20, 80, 90], y0: [0, 0, 0], y1: [5, 5, 5], color: "#000000", alpha: 1 },
      { ...rule, orientation: "vertical", value: 50 },
      { ...rule, orientation: "vertical", value: 80 },
      { ...rule, orientation: "horizontal", value: 50 },
      { ...text, x: 50, text: "in" },
      { ...text, x: 20, text: "out" },
      { kind: "band", label: null, x: [0, 50, 100], y_low: [0, 0, 0], y_high: [1, 1, 1], color: "#000000", alpha: 1 },
    ];
    const panel = { ...(broken("x", [cut]).panels[0] as FigureSpec["panels"][number]), layers };
    const left = visibleLayers(panel);
    expect(left.map((l) => l.kind)).toEqual(["line", "line", "points", "rect", "rule", "rule", "text", "band"]);
    expect(left[0]).toMatchObject({ x: [10, 30], y: [1, 2], label: "a" });
    expect(left[1]).toMatchObject({ x: [70, 90], y: [4, 5], label: null });
    expect(left[2]).toMatchObject({ x: [20, 80], y: [1, 3], x_err: [0.1, 0.3], y_err: [1, 3] });
    expect(left[3]).toMatchObject({ x0: [0, 70], x1: [20, 90] });
    const whole = { ...(broken("x", undefined).panels[0] as FigureSpec["panels"][number]), layers };
    expect(visibleLayers(whole)).toBe(layers);
  });

  it("refuses a break without a mark", () => {
    expect(() => figureScene(broken("x", [{ ...cut, mark: null }]), "t")).toThrow("20 to 80 and has no mark");
  });
});

describe("layers", () => {
  const frame = { x: (v: number) => v * 2, y: (v: number) => 100 - v, left: 0, right: 200, top: 0, bottom: 100, strokePx: 1 };

  it("draw a trace at scale * y + offset", () => {
    const layer: Layer = {
      kind: "line", label: null, x: [0, 10], y: [1, 2], color: "#000000", dash: "solid", scale: 2, offset: 5,
    };
    expect(drawLayer(layer, frame).attrs["d"]).toBe("M0,93L20,91");
  });

  it("draw error bars scaled by abs(scale)", () => {
    const layer: Layer = {
      kind: "points", label: null, x: [10, 20], y: [10, 20], color: "#123456", marker: "circle", size: 3,
      scale: -1, offset: 0, x_err: [1, 1], y_err: [2, 2],
    };
    const lines = find(drawLayer(layer, frame), (n) => n.tag === "line");
    expect(lines.map((l) => [l.attrs["x1"], l.attrs["x2"], l.attrs["y1"], l.attrs["y2"]])).toEqual([
      ["18", "22", "110", "110"],
      ["20", "20", "112", "108"],
      ["38", "42", "120", "120"],
      ["40", "40", "122", "118"],
    ]);
  });

  it("draw rules across the panel and rectangles with ordered edges", () => {
    const rule = drawLayer({ kind: "rule", label: null, orientation: "vertical", value: 30, color: "#000000", dash: "dashed" }, frame);
    expect([rule.attrs["x1"], rule.attrs["x2"], rule.attrs["y1"], rule.attrs["y2"]]).toEqual(["60", "60", "0", "100"]);
    expect(rule.attrs["stroke-dasharray"]).toBe("4 2");
    const rect = drawLayer({ kind: "rect", label: null, x0: [10], x1: [20], y0: [0], y1: [30], color: "#000000", alpha: 1 }, frame);
    expect(rect.children[0]?.attrs).toEqual({ x: "20", y: "70", width: "20", height: "30" });
  });

  it("give each marker shape and dash style", () => {
    expect(markerNode("circle", 1, 2, 3, "#000000").tag).toBe("circle");
    expect(markerNode("square", 1, 2, 3, "#000000").attrs["width"]).toBe("6");
    expect(markerNode("triangle", 0, 0, 1, "#000000").attrs["d"]).toBe("M0,-1L1,1L-1,1Z");
    expect(markerNode("diamond", 0, 0, 1, "#000000").attrs["d"]).toBe("M0,-1L1,0L0,1L-1,0Z");
    expect([dashArray("solid", 2), dashArray("dashed", 2), dashArray("dotted", 2)]).toEqual(["none", "8 4", "2 4"]);
  });
});

describe("output", () => {
  it("escapes text from the spec in markup", () => {
    const layer: Layer = { kind: "text", label: null, x: 0, y: 0, text: "<b>A&B</b>", color: "#000000", anchor: "center" };
    const markup = toMarkup(drawLayer(layer, { x: (v) => v, y: (v) => v, left: 0, right: 1, top: 0, bottom: 1, strokePx: 1 }));
    expect(markup).toContain("&lt;b&gt;A&amp;B&lt;/b&gt;");
    expect(markup).toContain('text-anchor="middle"');
  });

  it("sets text with textContent on live elements", () => {
    const made: { tag: string; attrs: Record<string, string>; textContent: string; kids: unknown[] }[] = [];
    const doc = {
      createElementNS: (_ns: string, tag: string) => {
        const element = {
          tag, attrs: {} as Record<string, string>, textContent: "", kids: [] as unknown[],
          setAttribute(name: string, value: string) { this.attrs[name] = value; },
          appendChild(child: unknown) { this.kids.push(child); return child; },
        };
        made.push(element);
        return element;
      },
    } as unknown as Document;
    mount({ tag: "g", attrs: { class: "a" }, children: [{ tag: "text", attrs: {}, text: "<i>", children: [] }] }, doc);
    expect(made.map((m) => [m.tag, m.textContent])).toEqual([["g", ""], ["text", "<i>"]]);
    expect(made[0]?.attrs).toEqual({ class: "a" });
  });

  it("renders the model's spec and again on change, and stops on cleanup", () => {
    const listeners: (() => void)[] = [];
    let text = readFileSync(join(HERE, "golden-log-two-panel.json"), "utf8");
    const model: SpecModel = {
      get: () => text,
      on: (_event, callback) => { listeners.push(callback); },
      off: (_event, callback) => { listeners.splice(listeners.indexOf(callback), 1); },
    };
    const drawn: unknown[] = [];
    const el = {
      ownerDocument: { createElementNS: () => ({ setAttribute() {}, appendChild() {}, textContent: "" }) },
      replaceChildren: (child: unknown) => { drawn.push(child); },
    } as unknown as HTMLElement;
    const cleanup = render({ model, el });
    expect(drawn).toHaveLength(1);
    text = readFileSync(join(HERE, "golden-all-kinds.json"), "utf8");
    listeners[0]?.();
    expect(drawn).toHaveLength(2);
    cleanup();
    expect(listeners).toHaveLength(0);
    expect(() => parseSpec("[]")).toThrow("panels");
  });
});

describe("bundle", () => {
  it("is the committed Python module", () => {
    const root = join(HERE, "..", "..");
    expect(() => execFileSync("node", [join(root, "plotlib", "build.mjs"), "--check"], { stdio: "pipe" })).not.toThrow();
  });
});
