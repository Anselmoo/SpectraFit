# Report

The report unit writes reports and works with synthetic data. Synthetic data come from a seed, so you can make the same data again.

## Example

`sf.simulate` makes a signal. `sf.save_synthetic` keeps it in the project, and `sf.verify` makes it again and compares it bit for bit.

```python
from pathlib import Path

import spectrafit as sf

sf.init_project(Path("."))
project = sf.open_project(Path("."))

from spectrafit.model.components import ConstantBackground, FitModel, GaussianPeak
from spectrafit.model.components import ParameterSpec as P

model = FitModel(
    components=(
        ConstantBackground(id="bg", c=P(value=1.0)),
        GaussianPeak(id="peak", amplitude=P(value=1.5), center=P(value=4.8), sigma=P(value=0.6)),
    )
)

from spectrafit.synthetic.spec import AxisGrid, GaussianNoise, SyntheticSpec

spec = SyntheticSpec(
    axis=AxisGrid(lo=0.0, hi=10.0, n=101, unit="eV"),
    model=model,
    noise=GaussianNoise(sigma=0.02),
    seed=7,
    value_unit="a.u.",
)

from spectrafit.fitting import FitData, FitRequest

signal = sf.simulate(spec=spec)
assert sf.simulate(spec=spec).values == signal.values
sf.save_synthetic(name="one-peak", spec=spec, project=project)
assert sf.verify(project=project).exit_code == 0

data = FitData(
    x=tuple(signal.axis),
    y=tuple(signal.values),
    sigma=tuple(signal.sigma),
    axis_unit="eV",
    value_unit="a.u.",
)
report = sf.build_report(request=FitRequest(model=model, data=data), title="One peak")
assert "One peak" in str(report)
```

From the command line, in the folder of the example above (`sf verify` is the same command):

```bash
sf report verify --project .
sf verify --project .
```

## The report folder with the plot

`sf.write_report` writes the report of a stored fit into a new folder of the project: as HTML, Markdown and notebook with the plot in them, with the tables, the figure files and a list of checksums. This goes on from the example above. It writes the spectrum to a file first, so that the fit is one of the project:

```python
import numpy as np

np.savetxt(
    "spectrum.csv",
    np.column_stack([signal.axis, signal.values]),
    delimiter=",",
    header="energy,signal",
    comments="",
)
options = {"axis_unit": "eV", "value_unit": "a.u.", "table": {"delimiter": ",", "header_rows": 1}}
source = sf.read(path="spectrum.csv", options=options, project=project).content_ids[0]
result = sf.fit(source=source, model=model, project=project)
sf.commit(target=result.result_id, project=project)

written = sf.write_report(project=project)
assert "report/report.html" in [file.path for file in written.files]
```

Without a `target` it takes the newest stored result. A `target` is the label of a signal, a file it was read from or the id of a result, as for `sf show result`. The folder is called `report` if you give no other name with `folder`. It lies directly in the project folder and must be new or empty, so an earlier report is never overwritten. Without a `title` the report is named after the signal and its file.

If you run a notebook a second time, the folder of the first run is still there, and `sf.write_report` stops with "report already exists and is not an empty folder". Give the new report a name of its own:

```python
second = sf.write_report(folder="report-2", project=project)
assert "report-2/report.html" in [file.path for file in second.files]
```

You can also move the earlier folder away first. On the command line:

```bash
sf report write-report --folder report-3 --title "One peak" --project . --yes
```

To see later whether a file of the folder was changed, a picture included, run `sha256sum -c checksums.sha256` in it (`shasum -a 256 -c checksums.sha256` on a Mac), or `verify_bundle` in Python as below. `sf report verify` does not look at report folders: it checks the synthetic signals of the project.

If the plot would break a rule that keeps figures readable, for example because many components lie on top of each other, the report is written without it. The warnings of the report and the output of the command then say why.

HTML and notebook hold the plot themselves. The Markdown file links to `figure-1.png` beside it, so keep the two together. The plot takes its units and the name of the values from the data. No file keeps the name of its axis in the project, so the plot calls the axis `x`.

## A report bundle with your own figures

`write_bundle` writes the same files anywhere, from a report you made. Make the report with `build_report` of `spectrafit.report.build`, because `sf.build_report` takes no figures:

```python
from spectrafit.report.build import build_report
from spectrafit.report.bundle import verify_bundle, write_bundle
from spectrafit.show.builders import fit_figure

figure = fit_figure(result, x_unit="eV", y_unit="a.u.")
report = build_report(result, title="One peak", figures=(figure,))
write_bundle(report, Path("bundle"), annotations=project.annotations)
assert verify_bundle(Path("bundle")) == ()
assert Path("bundle/figure-1.png").read_bytes().startswith(b"\x89PNG")
```

The warnings stand directly after the plot, before the numbers. The report of a stored fit, as `sf.write_report` makes it, also has the table "Data and model" with the data files and the line shape of each component. Look at the file names before you pass such a report on. A sentence above each table says what it shows. The parameter table shows for each parameter its value with the error, the `dependency` on the other parameters, the unit and whether it sits at a bound. The page [Fit](fit.md#how-strongly-a-parameter-depends-on-the-others) says what the dependency means. `parameters.csv` and `report.xlsx` have the number in the column `dependency`, or the reason why there is none in `dependency_withheld`.

The folder must be new or empty. `verify_bundle` returns the names of the files that are missing or were changed.

A joint fit (`sf.joint`) has no report and no longhand script: read it with `sf show result`, draw it with `stacked_figure`, and write its steps as Python calls with `sf recipe export --target RESULT_ID --to python`.

## A script that repeats the fit

`export_longhand` writes a committed fit as a Python script. It needs `model`, the model of that fit, and `sources`: one object for each data file, with its `path` and the `options` it was read with. If you fitted with your own `settings`, give them too. Save the script under its `file_name` in a folder directly below the project folder. Elsewhere it does not find the data.

```python
import json
import subprocess
import sys

sources = ({"path": "spectrum.csv", "options": options},)
script = sf.export_longhand(target=result.result_id, sources=sources, model=model, project=project)
Path("longhand").mkdir()
saved = Path("longhand") / script.file_name
saved.write_text(script.text, encoding="utf-8")

done = subprocess.run([sys.executable, str(saved)], capture_output=True, text=True)
assert done.returncode == 0
assert done.stdout.startswith("reproduced")

Path("sources.json").write_text(json.dumps(sources), encoding="utf-8")
Path("model.json").write_text(model.model_dump_json(), encoding="utf-8")
```

The last two lines write the files for the command line: `sf report export-longhand --target RESULT_ID --sources @sources.json --model @model.json --project .`. There `RESULT_ID` is the value of `result.result_id`.

## Commands

- `sf report build-report`: build the report of a fit. Name the fit in one of three ways: `--target '"RESULT_ID"'` for a result of the project, `--source '"SIGNAL_ID"' --model @model.json` for a stored signal, or `--request @request.json` with the numbers themselves. An id is written in double quotes inside single quotes. If the result also has profile-likelihood intervals, the report does not show them; a warning in the report names the parameters.
- `sf report close-report`: write and run the verification script of a committed fit.
- `sf report export-longhand`: write a committed result as a Python script or notebook.
- `sf report save-synthetic`: make a synthetic signal and keep it in the project.
- `sf report simulate`: make a synthetic signal from its spec.
- `sf report synthetic-scenario`: make one replicate of a built-in test scenario.
- `sf report verify`: check every synthetic signal that was saved; no report folder.
- `sf report write-report`: write the report of a stored fit with its plot into a new folder of the project.

The MCP tools of this unit start with `report_`.

[Back to the start page](../index.md)
