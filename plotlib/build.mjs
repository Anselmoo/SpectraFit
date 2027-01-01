/**
 * Bundle the widget front end into the Python module that ships it.
 *
 * esbuild bundles `plotlib/src/widget.ts` and the d3 modules it imports, from `node_modules`
 * as `package-lock.json` pins them, into one minified ES module with no import left in it.
 * The result is written to `src/spectrafit/show/_widget_esm.py` as base64 lines, with its
 * sha256 and the licence text of every bundled package, so that the bundle is an importable
 * module. `--check` writes nothing and exits 1 when the committed module differs from a fresh
 * bundle. Usage: `npm run bundle` or `npm run bundle -- --check`.
 */

import { readFileSync, writeFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const ENTRY = join(ROOT, "plotlib", "src", "widget.ts");
const TARGET = join(ROOT, "src", "spectrafit", "show", "_widget_esm.py");
const CHUNK = 76;

/** Bundle the entry; give the code and the names of the bundled npm packages. */
async function bundle() {
  const result = await build({
    entryPoints: [ENTRY],
    bundle: true,
    format: "esm",
    minify: true,
    target: "es2022",
    platform: "browser",
    legalComments: "none",
    charset: "utf8",
    metafile: true,
    write: false,
  });
  const packages = new Set();
  for (const input of Object.keys(result.metafile.inputs)) {
    const match = /node_modules\/((?:@[^/]+\/)?[^/]+)\//.exec(input);
    if (match) packages.add(match[1]);
  }
  return { code: result.outputFiles[0].text, packages: [...packages].sort() };
}

/** A Python string literal of ASCII text, in the quotes ruff's formatter prefers. */
function pyString(text) {
  if (text.includes('"') && !text.includes("'")) {
    return `'${text.replaceAll("\\", "\\\\")}'`;
  }
  return JSON.stringify(text);
}

/** One Python string literal per line of text. */
function literals(lines) {
  return lines.map((line) => `    ${pyString(line)},`).join("\n");
}

/** The licence notices of the bundled packages, one block per package. */
function notices(packages) {
  const lines = [];
  for (const name of packages) {
    const meta = JSON.parse(readFileSync(join(ROOT, "node_modules", name, "package.json"), "utf8"));
    lines.push(`${name} ${meta.version} (${meta.license})`, "");
    lines.push(...readFileSync(join(ROOT, "node_modules", name, "LICENSE"), "utf8").trimEnd().split("\n"));
    lines.push("");
  }
  return lines;
}

/** The text of the generated Python module. */
function pythonModule(code, packages) {
  const sha = createHash("sha256").update(code, "utf8").digest("hex");
  const encoded = Buffer.from(code, "utf8").toString("base64");
  const chunks = [];
  for (let at = 0; at < encoded.length; at += CHUNK) chunks.push(encoded.slice(at, at + CHUNK));
  return `"""The bundled front end of \`spectrafit.show.widget\`; generated, never edit by hand.

\`npm run bundle\` writes this file from \`plotlib/\` (\`plotlib/build.mjs\`): esbuild bundles
\`plotlib/src/widget.ts\` with the d3 modules that \`package-lock.json\` pins into one ES module
with no import left in it, so the widget loads nothing at render. The module is stored as base64
lines, so that this file is an importable module; \`ESM_SHA256\` is the sha256 of the decoded
text. \`BUNDLED_PACKAGES\` and \`LICENSES\` name every npm package inside the bundle and carry
their licence texts.
"""

from typing import Final

ESM_SHA256: Final = "${sha}"
"""sha256 of the UTF-8 text of the bundled ES module."""

BUNDLED_PACKAGES: Final = (
${literals(packages)}
)
"""The npm packages inside the bundle, by name."""

LICENSES: Final = (
${literals(notices(packages))}
)
"""Licence text of every bundled package, one line per entry."""

ESM_BASE64: Final = (
${literals(chunks)}
)
"""The bundled ES module, base64 of its UTF-8 text, in lines of ${CHUNK} characters."""
`;
}

const { code, packages } = await bundle();
const text = pythonModule(code, packages);
if (process.argv.includes("--check")) {
  const committed = readFileSync(TARGET, "utf8");
  if (committed !== text) {
    console.error(`${TARGET} is stale: run \`npm run bundle\``);
    process.exit(1);
  }
  console.log(`bundle current: ${Buffer.byteLength(code, "utf8")} bytes, ${packages.length} packages`);
} else {
  writeFileSync(TARGET, text);
  console.log(`wrote ${TARGET}: ${Buffer.byteLength(code, "utf8")} bytes, ${packages.length} packages`);
}
