# Read

The read unit turns a data file into raw signals. A project stores them. Each signal has a content id, and the next steps use this id.

## Example

This example writes a small spectrum, makes a project in the current folder and reads the file.

```python
import numpy as np

x = np.linspace(0.0, 10.0, 101)
y = 1.0 + 2.0 * np.exp(-0.5 * ((x - 5.0) / 0.5) ** 2)
y += np.random.default_rng(7).normal(0.0, 0.02, x.size)
np.savetxt(
    "spectrum.csv", np.column_stack([x, y]), delimiter=",", header="energy,signal", comments=""
)

from pathlib import Path

import spectrafit as sf

sf.init_project(Path("."))
project = sf.open_project(Path("."))

options = {"axis_unit": "eV", "value_unit": "a.u.", "table": {"delimiter": ",", "header_rows": 1}}
signals = sf.read(path="spectrum.csv", options=options, project=project)
source = signals.content_ids[0]

assert len(signals.content_ids) == 1
```

## A file from elsewhere goes into the project folder first

`sf.read` takes only a path that starts in the project folder, so that the project still finds the file when you move or share it. A path to another place, such as `../spectrum.csv` or a full path, is refused with "the path is not a portable project-relative path". Copy the file into the project folder and give its path from there:

```python
import shutil
import tempfile

elsewhere = Path(tempfile.mkdtemp()) / "measured.csv"  # stands for your own file
shutil.copy("spectrum.csv", elsewhere)

Path("data").mkdir(exist_ok=True)
shutil.copy(elsewhere, "data/measured.csv")
copied = sf.read(path="data/measured.csv", options=options, project=project)
assert len(copied.content_ids) == 1
```

## Columns are taken by position

The reader takes columns by their position, not by their name. Positions count from 0. `axis_index` is the column of the axis, and it is 0 unless you give another number. Each other column holds values, unless `value_indices` names the ones you want. A header only gives the signals their labels.

So a file whose header says `intensity,energy_eV` is read with the intensity as the axis, and a warning tells you. Give `"axis_index": 1` for such a file.

```python
swapped = np.column_stack([y, x])
np.savetxt("swapped.csv", swapped, delimiter=",", header="intensity,energy_eV", comments="")

wrong = sf.read(path="swapped.csv", options=options, project=project)
assert wrong.axis_warnings[0].candidates == (1,)

right = sf.read(path="swapped.csv", options={**options, "axis_index": 1}, project=project)
assert right.axis_warnings == ()
```

The warning comes when the axis goes up and down and a value column runs in one direction. It only tells you. The file is read as you asked, and nothing is swapped or sorted. If you read many files in a loop, look at `axis_warnings` of each read, because a fit does not show the warning again.

No warning is no proof that the columns are right. The numbers do not show every wrong column: in our tests with exchanged columns more than half of the files gave no warning. So look at the order of the columns before you read. There is no warning in these cases:

- The values also run in one direction, such as a decay or a smooth edge without noise, or they turn back by no more than 1 % of their range.
- The true axis turns back itself, as in a file with several scans or with a trembling readback.
- The true axis repeats its number in half of its steps or more.
- You left the true axis out of `value_indices`.

The warning can also come for a file that is right: the axis is a loop or holds several scans, and another column only rises or falls, such as the time, a counter or the ring current. It also comes for a readback that trembles by more than 1 % of its range beside its set point, and for points in no order whose values happen to rise or fall. Leave that other column out of `value_indices`, and the warning goes.

## Header lines

A header line is skipped by itself only in a file whose name ends in `.csv`, when its first line holds a comma and at least one text, and you name no delimiter. Every other file needs `table.header_rows`, the number of header lines. An empty cell, `nan` and `inf` are no text: a first line of these and numbers is a row with a missing value, and the file is refused. So a header of numbers alone, such as `,10,300`, needs `table.header_rows` too. This example reads a file with tabs.

```python
Path("tabs.dat").write_text("energy\tcounts\n700\t10\n701\t14\n702\t11\n", encoding="utf-8")

tab_options = {"axis_unit": "eV", "value_unit": "counts", "table": {"header_rows": 1}}
tabs = sf.read(path="tabs.dat", options=tab_options, project=project)
assert tabs.labels == ("counts",)
```

The header names the signals: `source` takes the name of a column. A signal of a file without a header line is named by its file, such as `--source scan.txt`, by the name alone or by the path in the project. If several stored signals are from a file of that name, the command stops and lists the id of each.

## Names and units

A unit or a condition name must not start with `=`, `+`, `-`, `@`, a tab or a return character. A spreadsheet would run such a text as a formula when it opens a CSV export. The read is refused. For values without a unit, write for example `a.u.`.

## Cells that are not read

`nan`, `inf` and empty cells are not read: the file is refused, and the message names the line. This holds for the first row too. Remove the row, or repair the cell. Some programs write `nan` for a missing point.

## A condition for each spectrum

A table can hold a condition of each spectrum, such as the temperature or the field, in a row of its own. `label_index` is the number of that row, counted from 0 below the header. `label_name` and `label_unit` name the condition. Give all three or none. The first cell of the row must hold a number, for example 0. The number is not used. An empty cell or a text there is refused.

```python
rows = ["energy,cold,warm", "0,10,300", "700,10,11", "701,14,13", "702,11,12"]
Path("series.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

labelled = {**options, "label_index": 0, "label_name": "temperature", "label_unit": "K"}
series = sf.read(path="series.csv", options=labelled, project=project)
conditions = [signal.conditions[0] for signal in series.signals]
assert [(c.name, c.value, c.unit) for c in conditions] == [
    ("temperature", 10.0, "K"),
    ("temperature", 300.0, "K"),
]
```

A joint fit can use such a condition. The [fit chapter](fit.md) has an example.

## The command line

`--options` takes the same options as JSON, or `@` and the name of a file that holds the JSON. This command reads `spectrum.csv` in the project of the current folder. `--yes` approves the write.

```bash
sf read read --project . --path spectrum.csv --options '{"axis_unit": "eV", "value_unit": "a.u.", "table": {"delimiter": ",", "header_rows": 1}}' --json --yes
```

The answer lists the content id of each signal under `planned.signals`.

## Commands

- `sf read explain-hdf5`: show what an HDF5 or NeXus file holds. It needs the `hdf5` extra.
- `sf read read`: read a data file of the project into raw signals. With `--json`, `planned.signals` names the label, the units and the number of points of each content id. The MCP tool `read_read` answers with the same facts, see [the MCP page](../mcp.md).

The MCP tools of this unit start with `read_`.

[Back to the start page](../index.md)
