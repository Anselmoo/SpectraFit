<!-- rrt:auto:start:rrt-docs-map -->
## Purpose

The own minimal expression IR `sf-ir`: the four node kinds as frozen value models whose identity is their Merkle key, with the rules construction checks (`nodes.py`), the op table of the 17 v0.1 algebra ops with Array API names, `erf` marked as extension (`ops.py`), and the kernel table: a component is an opaque kernel `op` leaf named after its core kind, with `kernel_partial` for its partial derivative (`kernels.py`). The string door parses ASCII text into nodes and renders nodes in display order (`text.py`); every door refuses an expression over the limits (depth, characters, DAG nodes, flattened terms, constant exponent), judged on the canonical form it is stored in (`limits.py`); `canonical.py` rewrites a tree into its canonical form; `hashing.py` is the expression hash, SHA-256 of the IR version salt and the Merkle key of the canonical root; `document.py` is the JSON form, a hash-consed node list in a fixed order whose hashes are checked on load. The Python door traces a function written with the expression namespace `spectrafit.expr` (alias `sx`) into the same tree and canonicalises it once (`trace.py`); that namespace is `src/spectrafit/expr.py`, a subset of the Array API 2023.12 plus listed extras, classified in a generated table. Components enter both doors through one model context, component id to kernel kind: a bare id such as `peak1` is its kernel leaf, `peak1.center` a scalar parameter leaf (`components.py`). `evaluate.py` evaluates the algebra with numpy by IEEE-754 rules and takes the curve of every kernel leaf from an injected function, spectrafit-core's `evaluate_components` behind `spectrafit.fitting._core.kernel_curves`, and the value of `kernel_partial` from core's analytic kernel Jacobian behind `spectrafit.fitting._core.kernel_partials`, so sf-ir writes no kernel body and no kernel derivative. `derivative.py` differentiates the algebra symbolically on a hash-consed DAG, one interned node per Merkle key, and chains through `kernel_partial` at every kernel leaf. `latex.py` renders a tree as math-mode LaTeX for reports, methods text and SI; no door reads LaTeX. It has no runtime dependency on a computer algebra system.

## Tree

<!-- rrt:auto:start:rrt-docs-map-tree -->
```text
ir/
├── README.md
├── __init__.py
├── canonical.py
├── components.py
├── derivative.py
├── document.py
├── evaluate.py
├── hashing.py
├── kernels.py
├── latex.py
├── limits.py
├── nodes.py
├── ops.py
├── text.py
└── trace.py
```
<!-- rrt:auto:end:rrt-docs-map-tree -->
<!-- rrt:auto:end:rrt-docs-map -->
