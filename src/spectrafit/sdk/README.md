# `spectrafit.sdk`

Public API for plugin authors. It is a place for the helpers a plugin
needs to test itself; it adds no plugin contract. A contract, such as a base class or a registry
hook, comes with its reference plugin, not here.

## `spectrafit.sdk.testing`

Sameness of two signals by named aspects, for the tests of a plugin that reads, prepares or writes
signals. The five names are re-exported unchanged from `spectrafit.project.sameness`: they are the
same objects, so a plugin test judges sameness exactly as the replay gate does.

```python
from spectrafit.sdk.testing import SamenessCheck, assert_signal_equal, compare_signals

check: SamenessCheck = compare_signals(left, right)  # every failing aspect, field named
assert_signal_equal(left, right)  # AssertionError listing all of them
```

- `compare_signals(left, right, ...)` returns a `SamenessCheck`. Each aspect (shape, axis, values,
  units, sigma, mask, metadata) is checked on its own and every difference is reported with
  the field named. A shape mismatch short-circuits: the element-wise aspects are then listed in
  `not_compared`.
- `assert_signal_equal(left, right, ...)` raises an `AssertionError` that lists every failing
  aspect, not only the first.
- `compare_stored(left_id, right_id, workspace)` compares two signals of a project by id and reads the
  numerics epoch of each from the step that made it. Use it for results that may come from two
  versions of SpectraFit.
- `MixedEpochsError` is raised instead of a result when the two epochs are known and differ: a
  difference could then come from the calculation alone.
- `SamenessCheck` is the typed result. Read `diffs` and `not_compared` to see what failed.
  `epoch_check` is `unknown` when a step made both signals and nobody told their epochs; pass
  `epochs=(left, right)` to the first two functions, or use `compare_stored`.

See `spectrafit.project.sameness` for the full signature, the tolerance and the aspect list. Import
only from `spectrafit.sdk.testing`; the home module may move, this path will not.

<!-- rrt:auto:start:rrt-docs-map -->
## Purpose

Provisional public API for plugin authors, a unit without steps; it is not an activity unit and adds no plugin contract. `testing.py` re-exports `compare_signals`, `compare_stored`, `assert_signal_equal`, `SamenessCheck` and `MixedEpochsError` unchanged from `project/sameness.py`, so a plugin test judges the sameness of two signals as the replay gate does. Imports only `project.sameness`.

## Tree

<!-- rrt:auto:start:rrt-docs-map-tree -->
```text
sdk/
├── README.md
├── __init__.py
└── testing.py
```
<!-- rrt:auto:end:rrt-docs-map-tree -->
<!-- rrt:auto:end:rrt-docs-map -->
