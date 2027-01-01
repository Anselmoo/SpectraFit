# SDK

`spectrafit.sdk` is for people who write their own code on top of SpectraFit. It is provisional: any name in it may change in any release. No plugin contract is promised yet, so there is no base class to derive from and no registry to sign up to.

Today it holds one module, `spectrafit.sdk.testing`, with helpers that compare two signals:

- `compare_signals(left, right)` checks shape, axis, values, units, uncertainties, mask and metadata, and returns every difference.
- `assert_signal_equal(left, right)` raises an `AssertionError` that lists every difference.
- `compare_stored(left_id, right_id, workspace)` compares two signals of a project by their ids.
- `SamenessCheck` is the result of a comparison.
- `MixedEpochsError` is raised when the two signals were calculated by versions of SpectraFit whose numbers are not comparable.

## Example

```python
from spectrafit.reading import ColumnsOptions, TableFormat, read_columns
from spectrafit.sdk.testing import assert_signal_equal, compare_signals

table = TableFormat(delimiter=",", header_rows=1)
options = ColumnsOptions(table=table, axis_unit="eV", value_unit="1")
first = b"energy,signal\n1.0,2.0\n2.0,3.0\n3.0,2.5\n"
second = first.replace(b"2.5", b"2.6")
left = read_columns(first, path="a.csv", options=options).signals[0]
right = read_columns(second, path="b.csv", options=options).signals[0]

assert_signal_equal(left, left)
check = compare_signals(left, right)
assert not check.same
assert check.diffs
```

[Back to the start page](index.md)
