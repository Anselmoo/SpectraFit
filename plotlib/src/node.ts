/**
 * A plain SVG element tree and its two outputs: DOM nodes for the notebook and markup for tests
 * or a static page.
 *
 * The scene is built as data first, so a test reads exactly what would be drawn without a
 * browser, and the same tree becomes either text (`toMarkup`) or live elements (`mount`).
 * Text from the spec (tick labels, axis titles, `Text` layers) only ever enters as a text node
 * or as escaped character data, never as markup.
 */

/** The SVG namespace; a name, not a resource the widget loads. */
export const SVG_NS = "http://www.w3.org/2000/svg";

/** One SVG element: tag, attributes in insertion order, an optional text and children. */
export interface SvgNode {
  readonly tag: string;
  readonly attrs: Readonly<Record<string, string>>;
  readonly text?: string;
  readonly children: readonly SvgNode[];
}

/**
 * Build an element.
 *
 * @param tag - SVG tag name.
 * @param attrs - Attribute values, already formatted.
 * @param children - Child elements, drawn in order.
 * @returns The element.
 */
export function el(
  tag: string,
  attrs: Readonly<Record<string, string>>,
  children: readonly SvgNode[] = [],
): SvgNode {
  return { tag, attrs, children };
}

/**
 * Build an element that holds text.
 *
 * @param attrs - Attribute values.
 * @param text - The text, shown as given.
 * @returns A `text` element.
 */
export function textNode(attrs: Readonly<Record<string, string>>, text: string): SvgNode {
  return { tag: "text", attrs, text, children: [] };
}

/**
 * Escape text for XML character data and attribute values.
 *
 * @param value - Raw text.
 * @returns The text with `& < > " '` replaced by entities.
 */
export function escapeXml(value: string): string {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&apos;");
}

/**
 * Serialise a tree as SVG markup, for a test or a static page.
 *
 * @param node - The root element.
 * @returns The markup; every attribute and text escaped.
 */
export function toMarkup(node: SvgNode): string {
  const attrs = Object.entries(node.attrs)
    .map(([name, value]) => ` ${name}="${escapeXml(value)}"`)
    .join("");
  const inner = (node.text === undefined ? "" : escapeXml(node.text)) +
    node.children.map(toMarkup).join("");
  return `<${node.tag}${attrs}>${inner}</${node.tag}>`;
}

/**
 * Create live SVG elements for a tree, text set with `textContent` only.
 *
 * @param node - The root element.
 * @param doc - The document that owns the new elements.
 * @returns The created root element, not yet attached.
 */
export function mount(node: SvgNode, doc: Document): Element {
  const element = doc.createElementNS(SVG_NS, node.tag);
  for (const [name, value] of Object.entries(node.attrs)) {
    element.setAttribute(name, value);
  }
  if (node.text !== undefined) {
    element.textContent = node.text;
  }
  for (const child of node.children) {
    element.appendChild(mount(child, doc));
  }
  return element;
}
